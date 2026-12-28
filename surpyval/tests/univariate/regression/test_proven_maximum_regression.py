"""The regressions whose likelihood is concave are "verified" where they
are proven to be at its maximum, to within 1e-6, over every parameter value
there is (``fitters.concave``, ``utils.maximum_proof``)."""

import json
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln

import surpyval as surv
import surpyval.univariate.regression._fit_skeleton as skeleton
from surpyval.univariate.regression import _likelihood
from surpyval.univariate.regression._likelihood import tail_is_known
from surpyval.univariate.regression.proportional_hazards.cox_separation import (  # noqa: E501
    runoff_direction,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

#: Each regression that is proven: the density its standardised age
#: follows, and whether that age is the time's log.
PROVEN = {
    "WeibullPH": (stats.gumbel_l, True),
    "WeibullAFT": (stats.gumbel_l, True),
    "ExponentialPH": (stats.gumbel_l, True),
    "ExponentialAFT": (stats.gumbel_l, True),
    "LogNormalAFT": (stats.norm, True),
    "GumbelPH": (stats.gumbel_l, False),
    "LogisticPO": (stats.logistic, False),
}


def quiet_fit(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


def _sample(rng, n, p, codes):
    Z = np.where(
        rng.random(p) < 0.5,
        rng.normal(size=(n, p)).round(2),
        rng.integers(0, 2, (n, p)),
    )
    t = np.ceil(20 * rng.weibull(1.5, n) * np.exp(-0.3 * Z.sum(axis=1)) + 1)
    c = rng.choice(codes, size=n)
    right = np.where(c == 2, t + rng.integers(1, 9, n), t)
    return np.c_[t, right], Z, c


def _coordinates(name, params):
    """``(a, b, *g)`` with ``z = a + b y + g'Z`` of the parameters."""
    p = np.asarray(params, dtype=float)
    if name.startswith("Exponential"):
        return np.r_[np.log(p[0]), 1.0, p[1:]]
    if name.startswith("Weibull"):
        a, b = -p[1] * np.log(p[0]), p[1]
    else:
        a, b = -p[0] / p[1], 1.0 / p[1]
    return np.r_[a, b, p[2:] * (b if name.endswith("AFT") else 1.0)]


def _negative(name, x, Z, c):
    g, log = PROVEN[name]
    y = np.log(x) if log else x
    held = name.startswith("Exponential")

    def fun(t):
        a, b = t[0], 1.0 if held else t[1]
        if not b > 0:
            return np.inf
        z = (a + Z @ t[2:])[:, None] + b * y
        o, i = c == 0, c == 2
        out = np.sum(np.log(b) + g.logpdf(z[o, 0]) - (y[o, 0] if log else 0))
        out += np.sum(g.logsf(z[c == 1, 0])) + np.sum(g.logcdf(z[c == -1, 0]))
        if i.any():
            low, high = z[i].T
            by_sf, by_ff = g.sf(low) - g.sf(high), g.cdf(high) - g.cdf(low)
            out += np.sum(np.log(np.where(low > 0, by_sf, by_ff)))
        return -float(out)

    return fun


@pytest.mark.parametrize("name", PROVEN)
def test_no_search_goes_above_the_ceiling(name):
    rng = np.random.default_rng([20261225, list(PROVEN).index(name)])
    fitter = getattr(surv, name)
    proven = 0
    for k in range(8):
        codes = [(0, 1), (0, 1, -1), (0, 1, -1, 2)][k % 3]
        x, Z, c = _sample(rng, 30, 1 + k % 3, codes)
        m = quiet_fit(fitter, x if np.any(c == 2) else x[:, 0], Z, c=c)
        if m.maximum == "no finite maximum":
            continue
        proven += 1
        assert m.maximum == "verified"
        assert 0 <= m.maximum_gap <= PROVEN_WITHIN
        fun = _negative(name, x, Z, c)
        at = _coordinates(name, m.params)
        with np.errstate(all="ignore"):
            # (LogNormalAFT and LogisticPO take the covariates with the
            # other sign)
            if name in ("LogisticPO",) and fun(at) > m.neg_ll() + 1e-6:
                at[2:] *= -1
            assert fun(at) == pytest.approx(m.neg_ll(), abs=1e-8)
            found = minimize(
                fun,
                0.8 * at,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
            )
            found = minimize(fun, found.x, method="BFGS")
        assert m.neg_ll() - found.fun <= m.maximum_gap + 1e-9
    assert proven >= 6


def test_a_unit_watched_from_age_0_does_not_stop_the_proof():
    """Autograd has no second derivative of its likelihood; the slopes
    give it."""
    rng = np.random.default_rng(0)
    x, Z, c = _sample(rng, 40, 1, (0, 1))
    tl = np.floor(x[:, 0] * rng.uniform(0, 0.8, 40))
    tl[0] = 0.0
    for name in ("WeibullPH", "WeibullAFT", "ExponentialPH", "GumbelPH"):
        m = getattr(surv, name).fit(x[:, 0], Z, c=c, tl=tl)
        assert m.maximum == "verified"
        assert m.maximum_gap <= PROVEN_WITHIN, name


@pytest.mark.parametrize(
    "name, fixed",
    [
        ("WeibullPH", {"beta": 1.4}),
        ("WeibullPH", {"coef_0": 0.2}),
        ("WeibullAFT", {"coef_0": 0.2}),
        ("WeibullAFT", {"beta": 1.4, "coef_1": -0.1}),
        ("LogNormalAFT", {"sigma": 0.8}),
        ("ExponentialPH", {"failure_rate": 0.05}),
        ("GumbelPH", {"mu": 20.0}),
        # (any censoring, once the shape is held)
        ("GammaAFT", {"alpha": 1.4}),
        ("GammaAFT", {"alpha": 1.4, "coef_1": -0.1}),
    ],
)
def test_a_fit_with_a_fixed_parameter_is_proven_in_the_others(name, fixed):
    x, Z, c = _sample(np.random.default_rng(8), 40, 2, (0, 1))
    m = getattr(surv, name).fit(x[:, 0], Z, c=c, fixed=fixed)
    assert m.maximum == "verified"
    assert m.maximum_gap <= PROVEN_WITHIN


@pytest.mark.parametrize(
    "fit",
    [
        lambda x, Z, c: surv.WeibullPO.fit(x, Z, c=c),
        lambda x, Z, c: surv.GammaAFT.fit(x, Z, c=c, tl=0.1 * x),
        lambda x, Z, c: surv.LogNormalPH.fit(x, Z, c=c),
        lambda x, Z, c: surv.LogNormalAFT.fit(x, Z, c=c, tl=0.1 * x),
        lambda x, Z, c: surv.WeibullPH.fit(x, Z, c=c, tr=500.0),
        lambda x, Z, c: surv.WeibullPH._fit_penalised(x, Z, c=c),
    ],
)
def test_nothing_is_claimed_where_nothing_is_proven(fit):
    x, Z, c = _sample(np.random.default_rng(3), 40, 1, (0, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert getattr(fit(x[:, 0], Z, c), "maximum_gap", None) is None


@pytest.mark.parametrize("fixed", [{}, {"coef_0": 0.2}])
def test_a_gammas_failures_are_proven(fixed):
    """Against the likelihood written out in 40 digits, by Newton's method
    from the fit, and searches from elsewhere."""
    mp = pytest.importorskip("mpmath")
    from surpyval.tests.univariate.regression._exact_rise import rise_near

    rng = np.random.default_rng([20261225, 77, len(fixed)])
    for shape in (0.4, 1.0, 5.0, 60.0):
        Z = np.c_[rng.normal(size=14).round(2), rng.integers(0, 2, 14)]
        x = rng.gamma(shape, 10.0 / shape, 14) * np.exp(-0.4 * Z[:, 0])
        m = surv.GammaAFT.fit(x, Z, fixed=fixed)
        assert m.maximum == "verified"
        assert 0 <= m.maximum_gap <= PROVEN_WITHIN
        free = [i for i in range(4) if not (fixed and i == 2)]

        def value(q, lib, log_gamma):
            out = 0
            for age, row in zip(x, Z):
                age = lib.mpf(age) if lib is mp else age
                eta = lib.log(q[1]) + row[0] * q[2] + row[1] * q[3]
                out += q[0] * eta + (q[0] - 1) * lib.log(age)
                out -= age * lib.exp(eta) + log_gamma(q[0])
            return out

        assert value(m.params, np, gammaln) == pytest.approx(-m.neg_ll())

        def moved(u, lib, root):
            """The parameters ``u`` standard errors away."""
            q = [lib.mpf(float(v)) if lib is mp else v for v in m.params]
            for i, row in zip(free, root):
                step = sum(a * b for a, b in zip(row, u))
                q[i] = q[i] * lib.exp(step) if i < 2 else q[i] + step
            return q

        logs = np.r_[1 / m.params[:2], 1.0, 1.0][free]
        V = np.asarray(m.covariance())[np.ix_(free, free)]
        root = np.linalg.cholesky(V * np.outer(logs, logs)).tolist()
        with mp.workdps(40):
            short = rise_near(
                lambda u: value(moved(u, mp, root), mp, mp.loggamma),
                len(free),
            )
        assert 0 <= short <= m.maximum_gap
        for start in 3 * rng.normal(size=(3, len(free))):
            with np.errstate(all="ignore"):
                found = minimize(
                    lambda u: -value(moved(u, np, root), np, gammaln),
                    start,
                    method="Nelder-Mead",
                    options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000},
                )
            assert m.neg_ll() - found.fun <= m.maximum_gap + 1e-9


def test_the_gap_is_saved():
    x, Z, c = _sample(np.random.default_rng(5), 40, 2, (0, 1))
    for fitter in (surv.WeibullPH, surv.CoxPH):
        m = fitter.fit(x[:, 0], Z, c=c)
        d = json.loads(json.dumps(m.to_dict()))
        assert surv.from_dict(d).maximum_gap == m.maximum_gap
        del d["maximum_gap"]
        assert surv.from_dict(d).maximum_gap is None


# -- CoxPH -------------------------------------------------------------------


def _cox_sample(rng):
    n, p = int(rng.integers(4, 13)), int(rng.integers(1, 4))
    Z = np.where(
        rng.random(p) < 0.5,
        rng.normal(size=(n, p)).round(1),
        rng.integers(0, 3, (n, p)),
    ).astype(float)
    Z *= rng.choice([1.0, 1e-3, 1e4])
    x = rng.integers(1, 9, n).astype(float)
    c = (rng.random(n) < 0.35).astype(int)
    c[0] = 0
    return x, Z, c


@pytest.mark.parametrize("ties", ["efron", "breslow", "exact", "kp", "w"])
def test_a_cox_fit_is_proven_exactly_where_it_does_not_run_off(ties):
    """Against the test on the data themselves (Jacobsen 1989), on small
    samples of which one in four runs off."""
    rng = np.random.default_rng([2, ["w", "efron", "breslow"].count(ties)])
    seen = {True: 0, False: 0}
    for k in range(60):
        x, Z, c = _cox_sample(rng)
        kwargs = {"tie_method": ties}
        if ties == "w":
            kwargs = {"w": rng.uniform(0.2, 4.0, len(x))}
        tl = np.full(len(x), -np.inf)
        if k % 3 == 0:
            tl = np.floor(x * rng.uniform(0, 0.9, len(x))) - 0.5
            kwargs["tl"] = tl
        try:
            quiet_fit(surv.CoxPH, x, Z, c=c, **kwargs)
            refused = False
        except NoFiniteMaximumError:
            refused = True
        with fit_anyway():
            m = quiet_fit(surv.CoxPH, x, Z, c=c, **kwargs)
        assert refused == (m.maximum == "no finite maximum")
        runs_off = m.maximum == "no finite maximum"
        keep = np.flatnonzero(np.isfinite(m.beta) | runs_off)
        found = None
        if keep.size:
            found = runoff_direction(
                x,
                Z[:, keep],
                c,
                np.ones(len(x)),
                tl,
                None,
                "efron" if ties == "w" else ties,
            )
        assert runs_off == (found is not None)
        assert (m.maximum_gap is not None) == (not runs_off)
        assert m.maximum == ("no finite maximum" if runs_off else "verified")
        if not runs_off:
            assert 0 <= m.maximum_gap <= PROVEN_WITHIN
        seen[runs_off] += 1
    assert seen[False] >= 20 and seen[True] >= 5


def test_a_rise_too_small_for_floating_point_is_still_a_run_off():
    """The last 5e-12 of the way to the limit: the score is rounding, and
    the bound made of it put the fit within 3e-13 of a maximum that is not
    there."""
    x = np.array([3.0, 1.0, 3.0, 7.0])
    Z = np.array([[-0.0009], [0.0004], [0.0016], [0.0]])
    data = {"c": [1, 0, 0, 0], "tl": [1.5, -0.5, 1.5, 3.5]}
    with pytest.raises(NoFiniteMaximumError):
        surv.CoxPH.fit(x, Z, **data)
    with (
        pytest.warns(UserWarning, match="No finite maximum|monotone"),
        fit_anyway(),
    ):
        m = surv.CoxPH.fit(x, Z, c=[1, 0, 0, 0], tl=[1.5, -0.5, 1.5, 3.5])
    assert m.maximum == "no finite maximum"
    assert m.maximum_gap is None


def test_no_search_goes_above_a_cox_ceiling_with_many_covariates():
    rng = np.random.default_rng(12)
    Z = rng.normal(size=(300, 20))
    x = rng.weibull(1.3, 300) * np.exp(-Z[:, 0] * 0.5)
    m = surv.CoxPH.fit(x, Z, c=(rng.random(300) < 0.4).astype(int))
    assert m.maximum == "verified"
    assert m.maximum_gap <= PROVEN_WITHIN
    S = np.linalg.cholesky(m.covariance())
    for _ in range(20):
        other = m.beta + S @ rng.normal(size=20) * rng.choice([1e-5, 0.1, 2])
        rise = m.neg_ll() - float(m.neg_ll_of(other))
        assert rise <= m.maximum_gap + 1e-10


def test_a_large_fit_is_finished_to_the_same_figure():
    """At 1e-11 for each row, Newton's method stopped 3e-6 short of the
    maximum at 300,000 rows, and more at a million."""
    from scipy.optimize import OptimizeResult

    from surpyval.univariate.regression._fit_skeleton import (
        newton_finish,
        search_derivatives,
    )

    def fun(t):
        return 0.5 * (t[0] ** 2 + t[1] ** 2)

    for short in (2e-6, 9e-6):
        at = np.array([np.sqrt(2 * short), 0.0])
        res = OptimizeResult(x=at, fun=fun(at), success=True)
        finished, _ = newton_finish(
            fun, res, search_derivatives(fun, at), n_obs=1e6
        )
        assert fun(finished.x) < 1e-12


#: Lives close together near 1,000 and a unit known only to have failed
#: between 0.5 and 1: a law as narrow as the 20 gives that unit a chance
#: too small for floating point.
CLOSE = {
    "WeibullPH": [1000.0, 1000.0, 0.1],
    "LogNormalAFT": [6.9, 0.005, 0.0],
    "GumbelPH": [1000.0, 1.0, 0.1],
    # (nothing is proven of this one: it passed the checks there)
    "GumbelAFT": [1000.0, 1.0, 0.0],
}


def close_lives_and_an_early_one():
    """The data of ``CLOSE``."""
    u = (np.arange(20) + 0.5) / 20
    z = np.resize([0.0, 1.0, 1.0, 0.0, 1.0], 20)
    lives = 1000.0 * np.exp(0.001 * np.log(-np.log(1 - u)))
    x = [[0.5, 1.0], *lives.tolist()]
    return {"x": x, "Z": np.append(0.0, z)[:, None], "c": [2] + [0] * 20}


@pytest.fixture
def no_far_tail(monkeypatch):
    """The regressions without their distribution's own ``log F`` where
    ``F`` underflows, as one whose distribution has none is."""
    monkeypatch.setattr(_likelihood, "_has_far", lambda functions: False)


@pytest.mark.parametrize("name", sorted(CLOSE))
def test_a_row_too_unlikely_for_floating_point_is_still_known(name):
    """From its distribution's own log: a poor start may stop short, but
    says "verified" at the maximum alone."""
    data = close_lives_and_an_early_one()
    fitter = getattr(surv, name)
    best = quiet_fit(fitter, **data)
    started = quiet_fit(fitter, **data, init=CLOSE[name])
    if started.maximum == "verified":
        assert started.neg_ll() == pytest.approx(best.neg_ll(), abs=2e-6)
    else:
        assert started.neg_ll() >= best.neg_ll() - 1e-6
    if name in PROVEN:
        assert best.maximum == started.maximum == "verified"


@pytest.mark.usefixtures("no_far_tail")
@pytest.mark.parametrize("name", sorted(CLOSE))
def test_a_row_too_unlikely_for_floating_point_proves_nothing(
    name, monkeypatch
):
    """An interval row far down the lower tail stands at the log of the
    smallest float, -708, with a slope of 0. A search started at a law
    that narrow stops there, and the fit was "verified" hundreds below
    the maximum. (A Weibull is solved without a search, from any start.)"""
    monkeypatch.setattr(skeleton, "_without_a_search", lambda *_: None)
    data = close_lives_and_an_early_one()
    fitter = getattr(surv, name)
    best = quiet_fit(fitter, **data)
    # (GumbelAFT: the covariate names two groups)
    proven = name in PROVEN or name == "GumbelAFT"
    assert best.maximum == ("verified" if proven else "not proven")
    with pytest.warns(UserWarning, match="too small for floating point"):
        short = fitter.fit(**data, init=CLOSE[name])
    assert short.maximum == "unverified"
    assert short.neg_ll() > best.neg_ll() + 400


@pytest.mark.parametrize(
    "name", ["LogisticPO", "NormalPO", "GumbelPO", "LogNormalPO", "WeibullPO"]
)
def test_a_proportional_odds_model_finds_its_way_from_there(name):
    """Its log of ``F`` is right that far down, so the search is not left
    without a slope: these stopped 560 to 620 below the maximum."""
    start = {
        "LogNormalPO": [6.9, 0.005, 0.1],
        "WeibullPO": [1000.0, 1000.0, 0.1],
    }.get(name, [1000.0, 1.0, 0.1])
    data = close_lives_and_an_early_one()
    fitter = getattr(surv, name)
    best = quiet_fit(fitter, **data)
    found = fitter.fit(**data, init=start)
    assert found.maximum == best.maximum != "unverified"
    assert found.neg_ll() == pytest.approx(best.neg_ll(), abs=1e-6)


def test_a_start_too_low_to_search_from_is_not_used():
    """Here the log-likelihood is -3.4e44, and the search stopped 11,500
    below the maximum."""
    data = close_lives_and_an_early_one()
    best = quiet_fit(surv.WeibullAFT, **data)
    with pytest.warns(UserWarning, match="is -3.39e.44 at the supplied"):
        found = surv.WeibullAFT.fit(**data, init=[1000.0, 1000.0, 0.1])
    assert found.maximum == best.maximum == "verified"
    assert found.neg_ll() == pytest.approx(best.neg_ll(), abs=1e-6)


@pytest.mark.parametrize("far", [False, True])
def test_which_rows_have_a_probability_that_is_known(far, monkeypatch):
    """A Weibull of scale 1 and shape 100 has ``F(x) = x ** 100`` far down
    its tail: known in full down to 2.2e-308, to a few digits below that
    and not at all below 4.9e-324, for each kind of row that ends in the
    tail; and all the way (``far``) from the distribution's own log."""
    if not far:
        monkeypatch.setattr(_likelihood, "_has_far", lambda functions: False)
    Z = np.zeros((6, 1))
    Z[::2] = 1.0
    others = [1.0, 2.0, 0.7, 1.4, 1.2]
    never = [np.inf] * 5
    for tenth, known in ((-300, True), (-322, False), (-400, False)):
        end = 10.0 ** (tenth / 100)
        for rows in (
            {"x": [end, *others], "c": [-1, 0, 0, 0, 0, 0]},
            {"x": [[end / 4, end], *others], "c": [2, 0, 0, 0, 0, 0]},
            {"x": [end / 2, *others], "tr": [end, *never]},
            {"x": [end / 2, *others], "tl": end / 4, "tr": [end, *never]},
        ):
            data = surv.SurpyvalData(**rows)
            data.add_covariates(Z)
            at = (1.0, 100.0, 0.0)
            fitter = surv.WeibullPH
            assert tail_is_known(fitter, data, 1e-6, *at) is (known or far)


@pytest.mark.parametrize("kind", ["AFT", "PH"])
@pytest.mark.parametrize(
    "name",
    ["Exponential", "ExpoWeibull", "LogLogistic", "LogNormal", "Weibull"],
)
def test_windows_that_all_open_at_the_start_are_known(name, kind):
    # ``tl = 0`` with a ``tr`` on every unit: no row has a probability to
    # take off, and an accelerated life was asked for that of no rows
    rng = np.random.default_rng(8)
    Z = rng.normal(size=(40, 1))
    x = np.minimum(10 * rng.weibull(1.2, 40) + 0.1, 40.0)
    fitter = getattr(surv, kind)(getattr(surv, name))
    model = quiet_fit(fitter, x, Z=Z, tl=0.0, tr=50.0)
    own = quiet_fit(fitter, x, Z=Z, tr=50.0)
    assert tail_is_known(fitter, model.data, PROVEN_WITHIN, *model.params)
    assert model.maximum == own.maximum
    np.testing.assert_allclose(model.neg_ll(), own.neg_ll(), rtol=1e-9)


@pytest.mark.parametrize("name", ["NormalPH", "NormalAFT", "LogNormalPH"])
@pytest.mark.parametrize("window", [(-37.6775, -37.677), (-37.68, -37.51)])
def test_a_window_across_the_last_float_of_a_normal_tail(name, window):
    """The normal ``F`` is exactly 0 from -37.68 down, where it is still
    5e-311: a window from there to -37.677 was 3.98 too likely in the log,
    and one to -37.51 was 1.7e-3, with a slope to match. Both are the
    distribution's own logs now, and against 60 digits."""

    mp = pytest.importorskip("mpmath")
    low, high = window
    # (two standard deviations to a unit, so that -37.7 is a mean of 100)
    lives = np.array([1000.0 + 20.0 * low, 1000.0 + 20.0 * high])
    params = (1000.0, 20.0, 0.0)
    if name == "LogNormalPH":
        lives, params = np.exp(lives / 100.0), (10.0, 0.2, 0.0)

    def at(x):
        x = mp.mpf(float(x))
        x = mp.log(x) if name == "LogNormalPH" else x
        return mp.ncdf((x - mp.mpf(params[0])) / mp.mpf(params[1]))

    fitter = getattr(surv, name) if hasattr(surv, name) else None
    if fitter is None:
        fitter = getattr(surv, name[-3:])(getattr(surv, name[:-3]))
    with mp.workdps(60):
        true = float(mp.log(at(lives[1]) - at(lives[0])))
    Z = np.zeros((1, 1))
    got = _likelihood.model_log_window(
        fitter, lives[:1], lives[1:], Z, *params
    )
    assert got[0] == pytest.approx(true, abs=1e-7)
    off = _likelihood.model_log_window_error(
        fitter, lives[:1], lives[1:], Z, *params
    )
    assert off[0] < 1e-6


def test_a_lost_lower_end_is_not_called_known(no_far_tail):
    """Without the distribution's own log the same window is off by as much
    as what lies below it, and says so."""
    fitter = surv.AFT(surv.Normal)
    ends = 1000.0 + 20.0 * np.array([[-37.68], [-37.51]])
    off = _likelihood.model_log_window_error(
        fitter, *ends, np.zeros((1, 1)), 1000.0, 20.0, 0.0
    )
    assert off[0] > 1e-3


@pytest.mark.usefixtures("no_far_tail")
@pytest.mark.parametrize("kind", ["life", "penalised"])
def test_no_fit_passes_with_a_row_at_the_floor(kind):
    """Each fit that sets its own ``maximum`` asks whether the rows are
    known where it stopped."""
    data = close_lives_and_an_early_one()
    if kind == "life":
        fitter = surv.AcceleratedLife(surv.Normal, surv.life_models.Linear)
        fit, init = fitter.fit, [1.0, 1.0, 1000.0, 0.0]
    elif kind == "penalised":
        # (it takes no init, and its own start is near the maximum: the
        # state is what is asked for at an answer made to be there)
        from surpyval.univariate.regression._fit_skeleton import below_floats

        m = surv.WeibullPH.fit(**data, penalizer=0.1)
        assert m.maximum == "not proven"
        assert below_floats(m.model, m.data, m.params) is None
        assert "too small" in below_floats(m.model, m.data, CLOSE["WeibullPH"])
        return
    with pytest.warns(UserWarning, match="too small for floating point"):
        m = fit(**data, init=init)
    assert m.maximum == "unverified"


def test_a_distributional_fit_knows_a_row_far_down_the_tail():
    """It reads the distribution's own log F, however far down."""
    from surpyval.univariate.regression._fit_skeleton import below_floats

    data = close_lives_and_an_early_one()
    m = quiet_fit(surv.WeibullDistributional, **data)
    far = np.zeros(len(m.params))
    far[:2] = 1000.0, 1000.0
    assert below_floats(m.model, m.data, far) is None
    row = m.model._log_window(
        np.array([0.5]), np.array([1.0]), np.zeros((1, 1)), *far
    )
    assert row[0] == pytest.approx(-1000 * np.log(1000), rel=1e-12)


@pytest.mark.parametrize("name", ["LogNormalAFT", "LogNormalPH", "WeibullAFT"])
def test_a_narrow_window_far_down_the_tail_is_known(name):
    """Its probability is the density times its width, and the density had
    underflowed: the window's log was -inf, and called known."""

    mp = pytest.importorskip("mpmath")
    low, high = 0.4825523405161177, 0.4825523405219458
    Z = np.array([[-1.0]])
    shape = 0.006731958574397218
    params = {
        "LogNormalAFT": (1.0, shape, -1.45),
        "LogNormalPH": (-0.45, shape, 0.3),
        "WeibullAFT": (2.0, 700.0, -0.1),
    }[name]
    a, b, g = map(mp.mpf, params)
    with mp.workdps(60):

        def share(x):
            x = mp.mpf(x)
            if name == "WeibullAFT":
                return -mp.expm1(-((mp.exp(-g) * x / a) ** b))
            if name == "LogNormalAFT":
                return mp.ncdf((mp.log(x) - g - a) / b)
            F = mp.ncdf((mp.log(x) - a) / b)
            return -mp.expm1(mp.exp(-g) * mp.log1p(-F))

        with mp.workdps(900):
            true = float(mp.log(share(high) - share(low)))
    assert true < -745
    fitter = getattr(surv, name)
    ends = np.array([low]), np.array([high]), Z, *params
    got = _likelihood.model_log_window(fitter, *ends)
    assert got[0] == pytest.approx(true, abs=1e-6)
    assert _likelihood.model_log_window_error(fitter, *ends)[0] < 1e-6
