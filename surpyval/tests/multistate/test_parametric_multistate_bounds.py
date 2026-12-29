"""The likelihood-ratio and bootstrap bounds of the parametric multi-state
models on the state occupation probability and the expected length of
stay (#1635), against their textbook definitions:

- the likelihood-ratio bound is the set of values whose profile deviance
  over every transition's parameters is within the chi-squared critical
  value (Cox & Hinkley 1974 §9.3). In a two-state model with an
  exponential hazard the occupation probability is ``exp(-lambda t)`` and
  the length of stay ``(1 - exp(-lambda t)) / lambda``, both monotone in
  the one rate, so the bounds are the rate's, whose deviance
  ``2d(r - 1 - log r)`` (``r`` the rate over its estimate) is solved by
  the Lambert W function. In an illness-death model with constant
  hazards the likelihood is ``sum_k d_k log(l_k) - l_k T_k`` (Andersen et
  al. 1993 §VI.2), written out here, and the occupation probabilities
  are closed forms; the deviance at each end, found by an independent
  constrained maximisation, is the critical value;
- the bootstrap is the percentile interval of the model refitted to the
  subjects drawn with replacement (Efron & Tibshirani 1993 ch. 13), a
  transition no drawn subject makes at its limit (left out).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import lambertw
from scipy.stats import chi2

from surpyval import Exponential
from surpyval._bootstrap import percentile_interval
from surpyval.multistate import ParametricMultiState, TransitionMatrix
from surpyval.utils.rng import as_generator

CRIT = float(chi2.ppf(0.95, 1))
ID = TransitionMatrix.illness_death()  # healthy, ill, dead


def _fit(x, e, state, tl=None, i=None, n=None, transitions=ID):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ParametricMultiState.fit(
            x, e, state, tl=tl, i=i, n=n, transitions=transitions,
            dist=Exponential,
        )  # fmt: skip


# -- two states: the exponential closed form --------------------------------
TWO = TransitionMatrix([("alive", "dead")])
X2 = np.array([0.5, 1.2, 2.0, 2.5, 3.1, 4.0, 4.4, 5.0, 6.3, 7.0, 8.0, 9.5])
E2 = np.array(
    ["dead", "dead", None, "dead", "dead", None, "dead", "dead", None,
     "dead", None, "dead"],
    dtype=object,
)  # fmt: skip


def test_two_states_are_the_exponential_rates_lambert_w_bound():
    model = _fit(X2, E2, ["alive"] * X2.size, transitions=TWO)
    d, T = float(np.sum(E2 != None)), float(X2.sum())  # noqa: E711
    arg = -np.exp(-1.0 - CRIT / (2.0 * d))
    r = np.array([-lambertw(arg, 0).real, -lambertw(arg, -1).real])
    rates = d / T * r
    t = np.array([2.0, 6.0])
    occ = np.exp(-np.outer(t, rates))
    np.testing.assert_allclose(
        model.cb(t, "alive", method="lr"), occ[:, ::-1], rtol=1e-6
    )
    los = -np.expm1(-np.outer(t, rates)) / rates
    np.testing.assert_allclose(
        model.length_of_stay_cb(t, "alive", method="lr"),
        los[:, ::-1],
        rtol=1e-6,
    )
    # One side at alpha is the end of the two-sided bound at 2 alpha.
    np.testing.assert_allclose(
        model.cb(t, "alive", bound="upper", method="lr"),
        model.cb(t, "alive", alpha_ci=0.1, method="lr")[:, 1],
        rtol=1e-6,
    )


# -- illness-death: an independent profile ----------------------------------
def _illness_death(n=60, seed=3):
    rng = np.random.default_rng(seed)
    a, b, c = 0.15, 0.05, 0.2
    cens = rng.uniform(4, 15, n)
    x, e, state, tl, ids = [], [], [], [], []
    for k in range(n):
        t1 = rng.exponential(1 / (a + b))
        if t1 >= cens[k]:
            x.append(cens[k]), e.append(None), state.append("healthy")
            tl.append(0.0), ids.append(k)
            continue
        ill = rng.uniform() < a / (a + b)
        x.append(t1), e.append("ill" if ill else "dead")
        state.append("healthy"), tl.append(0.0), ids.append(k)
        if ill:
            t2 = t1 + rng.exponential(1 / c)
            dead = t2 < cens[k]
            x.append(min(t2, cens[k])), e.append("dead" if dead else None)
            state.append("ill"), tl.append(t1), ids.append(k)
    return (
        np.round(np.array(x), 4),
        np.array(e, dtype=object),
        np.array(state, dtype=object),
        np.round(np.array(tl), 4),
        np.array(ids),
    )


XI, EI, SI, TLI, II = _illness_death()


@pytest.fixture(scope="module")
def illness():
    return _fit(XI, EI, SI, tl=TLI, i=II)


def _counts():
    """Each transition's moves and time at risk (healthy -> ill,
    healthy -> dead, ill -> dead)."""
    at = {"healthy": 0.0, "ill": 0.0}
    for x, s, t in zip(XI, SI, TLI):
        at[s] += x - t
    d = [
        np.sum((SI == "healthy") & (EI == "ill")),
        np.sum((SI == "healthy") & (EI == "dead")),
        np.sum((SI == "ill") & (EI == "dead")),
    ]
    return np.array(d, float), np.array(
        [at["healthy"], at["healthy"], at["ill"]]
    )


def _nll(v):
    d, T = _counts()
    return float(-np.sum(d * v - np.exp(v) * T))


def _p_ill(v, t):
    a, b, c = np.exp(v)
    return a / (a + b - c) * (np.exp(-c * t) - np.exp(-(a + b) * t))


def test_illness_death_occupancy_bound_is_where_the_deviance_is_crit(illness):
    d, T = _counts()
    v_hat = np.log(d / T)
    np.testing.assert_allclose(np.exp(v_hat), illness.params, rtol=1e-6)
    nll_hat = _nll(v_hat)
    t = 6.0
    assert _p_ill(v_hat, t) == pytest.approx(
        float(illness.occupancy(t, "ill", 0.0, "healthy")), rel=1e-6
    )
    lo, hi = illness.cb(t, "ill", s=0.0, from_state="healthy", method="lr")
    for end in (lo, hi):
        res = minimize(
            _nll,
            v_hat,
            method="SLSQP",
            constraints=[
                {"type": "eq", "fun": lambda v: _p_ill(v, t) / end - 1.0}
            ],
            options={"ftol": 1e-13, "maxiter": 500},
        )
        assert res.success, res.message
        assert 2 * (res.fun - nll_hat) == pytest.approx(CRIT, abs=1e-3)


# -- the bootstrap ----------------------------------------------------------
def _by_hand(x, e, state, tl, ids, n_boot, seed, value):
    """``value`` of the model refitted to each resample of the subjects,
    drawn as ``surpyval._bootstrap`` draws them: ``K`` subjects of ``K``
    with replacement, each with every row it has. A transition no drawn
    subject makes is left out of the refit (its hazard at 0)."""
    codes = np.unique(ids, return_inverse=True)[1]
    k = int(codes.max()) + 1
    rng = as_generator(seed)
    out = []
    for _ in range(n_boot):
        drawn = rng.integers(0, k, size=k)
        counts = np.bincount(drawn, minlength=k)[codes]
        keep = counts > 0
        made = [p for p in ID.transitions if np.any(
            (state[keep] == p[0]) & (e[keep] == p[1])
        )]  # fmt: skip
        tm = TransitionMatrix(made, states=ID.states)
        m = _fit(
            x[keep], e[keep], state[keep], tl=tl[keep], i=ids[keep],
            n=counts[keep], transitions=tm,
        )  # fmt: skip
        out.append(value(m))
    return np.array(out)


def test_bootstrap_is_the_percentile_interval_of_subject_refits(illness):
    t = np.array([3.0, 8.0])

    def occ(m):
        return m.occupancy(t, "dead", 0.0, "healthy")

    draws = _by_hand(XI, EI, SI, TLI, II, 30, 4, occ)
    band = illness.cb(
        t,
        "dead",
        s=0.0,
        from_state="healthy",
        method="bootstrap",
        n_boot=30,
        random_state=4,
    )
    np.testing.assert_allclose(
        band,
        percentile_interval(draws, 0.05),
        rtol=1e-6,
    )


def test_a_transition_no_drawn_subject_makes_is_at_its_limit():
    # One subject falls ill: about a third of the resamples have no
    # healthy -> ill move, and refit without it (no one is ill there).
    keep = (SI == "healthy") | (II == II[SI == "ill"][0])
    x, e, s, tl, ids = XI[keep], EI[keep], SI[keep], TLI[keep], II[keep]
    first = np.flatnonzero(s == "healthy")
    ill_ids = set(ids[s == "ill"])
    e = e.copy()
    for j in first:
        if e[j] == "ill" and ids[j] not in ill_ids:
            e[j] = None
    model = _fit(x, e, s, tl=tl, i=ids)
    t = np.array([5.0])

    def occ(m):
        return m.occupancy(t, "ill", 0.0, "healthy")

    draws = _by_hand(x, e, s, tl, ids, 40, 1, occ)
    assert 5 < np.sum(draws == 0.0) < 30
    with pytest.warns(UserWarning, match="no finite maximum"):
        band = model.cb(
            t, "ill", s=0.0, from_state="healthy", method="bootstrap",
            n_boot=40, random_state=1,
        )  # fmt: skip
    np.testing.assert_allclose(band, percentile_interval(draws, 0.05))
    assert band[0, 0] == 0.0


# -- refusals and edges -----------------------------------------------------
def test_a_restored_model_refuses_the_bootstrap(illness):
    back = ParametricMultiState.from_dict(illness.to_dict())
    with pytest.raises(ValueError, match="method='bootstrap'.*from_dict"):
        back.cb(5.0, "ill", method="bootstrap")


def test_where_the_probability_is_certain_the_bound_is_it(illness):
    # At the start, a unit in "healthy" is there for sure.
    band = illness.cb(
        [0.0], "healthy", s=0.0, from_state="healthy", method="lr"
    )
    np.testing.assert_array_equal(band, [[1.0, 1.0]])


def _staggered(n=30, seed=7):
    rng = np.random.default_rng(seed)
    tl = np.round(rng.uniform(0, 2, n), 3)
    x = np.round(tl + rng.exponential(4.0, n), 3)
    cens = x > tl + 6.0
    x = np.where(cens, tl + 6.0, x)
    e = np.where(cens, None, "dead").astype(object)
    return x, e, tl


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_bootstrap_reads_every_refit_from_the_fits_own_start(clock):
    # Staggered entry: a resample without the earliest subject has no one
    # under observation at the fit's start, but each refit's prediction is
    # from the fit's own start and starting distribution (taken as known,
    # as the Wald and likelihood-ratio bounds take them).
    x, e, tl = _staggered()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricMultiState.fit(
            x, e, ["alive"] * x.size, tl=tl, i=np.arange(x.size),
            transitions=TWO, dist=Exponential, clock=clock,
        )  # fmt: skip
    t = np.array([3.0, 6.0])
    band = model.cb(t, "alive", method="bootstrap", n_boot=40, random_state=1)
    est = model.occupancy(t, "alive")
    assert np.all((band[:, 0] <= est) & (est <= band[:, 1]))


def test_without_ids_each_of_a_rows_n_is_a_unit():
    # Six rows of ten identical units and the sixty rows written out are
    # the same units, drawn one by one from the same stream: the same
    # bootstrap.
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e = np.array(["dead", "dead", None, "dead", "dead", None], dtype=object)
    s = ["alive"] * 6
    n = np.full(6, 10)
    short = _fit(x, e, s, n=n, transitions=TWO)
    long = _fit(
        np.repeat(x, 10), np.repeat(e, 10), ["alive"] * 60, transitions=TWO
    )
    kw = dict(method="bootstrap", n_boot=30, random_state=2)
    np.testing.assert_allclose(
        short.cb([3.0], "alive", **kw), long.cb([3.0], "alive", **kw)
    )


def test_interval_censored_moves_profile_the_joint_likelihood():
    # Two states, deaths found between visits: the likelihood is
    # sum log(exp(-l xl) - exp(-l x)) - l * (censored times), written out
    # here; the occupation exp(-l t) is monotone in the one rate, so each
    # end of its bound is a rate whose deviance is the critical value.
    from scipy.optimize import minimize_scalar

    xl = np.array([0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 6.0, 0.0, 0.0])
    xr = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 5.0, 9.0])
    dead = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=bool)
    x = np.column_stack([np.where(dead, xl, xr), xr])
    e = np.where(dead, "dead", None).astype(object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricMultiState.fit(
            x, e, ["alive"] * 10, transitions=TWO, dist=Exponential
        )

    def nll(rate):
        inside = np.exp(-rate * xl[dead]) - np.exp(-rate * xr[dead])
        return -np.sum(np.log(inside)) + rate * xr[~dead].sum()

    best = minimize_scalar(nll, bounds=(1e-6, 5), method="bounded")
    assert best.x == pytest.approx(float(model.params[0]), rel=1e-4)
    t = 3.0
    lo, hi = model.cb(t, "alive", method="lr")
    for end in (lo, hi):
        rate = -np.log(end) / t
        assert 2 * (nll(rate) - best.fun) == pytest.approx(CRIT, abs=1e-3)


def test_regression_occupancy_bound_is_where_the_deviance_is_crit():
    # Two states, an exponential proportional-hazards death rate
    # l exp(b z): occupation exp(-l exp(b z) t); the log-likelihood
    # written out, maximised by SLSQP with the occupation held at each end.
    from surpyval import ExponentialPH
    from surpyval.multistate import ParametricMultiStateRegression

    rng = np.random.default_rng(11)
    z = rng.binomial(1, 0.5, 40).astype(float)
    t_ev = rng.exponential(5.0, 40) * np.exp(-0.7 * z)
    x = np.round(np.minimum(t_ev, 8.0), 4)
    e = np.where(t_ev < 8.0, "dead", None).astype(object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricMultiStateRegression.fit(
            x, z[:, None], e, ["alive"] * 40, transitions=TWO,
            model=ExponentialPH,
        )  # fmt: skip
    died = e == "dead"

    def nll(v):
        eta = v[0] + v[1] * z
        return -np.sum(eta[died]) + np.sum(np.exp(eta) * x)

    v_hat = np.array([np.log(model.params[0]), model.params[1]])
    nll_hat = nll(v_hat)
    assert nll_hat == pytest.approx(model.neg_ll(), rel=1e-8)
    t, zq = 4.0, 1.0
    lo, hi = model.cb(t, [zq], "alive", method="lr")

    def occ(v):
        return np.exp(-np.exp(v[0] + v[1] * zq) * t)

    for end in (lo, hi):
        res = minimize(
            nll,
            v_hat,
            method="SLSQP",
            constraints=[{"type": "eq", "fun": lambda v: occ(v) / end - 1}],
            options={"ftol": 1e-13, "maxiter": 500},
        )
        assert 2 * (res.fun - nll_hat) == pytest.approx(CRIT, abs=1e-3)


def test_regression_length_of_stay_is_its_groups_lambert_w_bound():
    # An exponential proportional-hazards death rate with one 0/1 covariate
    # is a rate of its own for each group: at z = 1 the profile is that of
    # the group's rate alone, d log(r) - r T, whose ends are Lambert's W, and
    # the length of stay (1 - exp(-r t)) / r falls with the rate.
    from surpyval import ExponentialPH
    from surpyval.multistate import ParametricMultiStateRegression

    z = np.repeat([0.0, 1.0], X2.size)
    x = np.concatenate([X2, 0.6 * X2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricMultiStateRegression.fit(
            x, z[:, None], np.concatenate([E2, E2]), ["alive"] * x.size,
            transitions=TWO, model=ExponentialPH,
        )  # fmt: skip
    d, T = float(np.sum(E2 != None)), 0.6 * float(X2.sum())  # noqa: E711
    arg = -np.exp(-1.0 - CRIT / (2.0 * d))
    r = np.array([-lambertw(arg, 0).real, -lambertw(arg, -1).real])
    rates = d / T * r
    t = 4.0
    los = -np.expm1(-rates * t) / rates
    got = model.length_of_stay_cb(t, [1.0], "alive", method="lr")
    np.testing.assert_allclose(np.ravel(got), los[::-1], rtol=1e-6)


# -- the BCa interval of the bootstrap --------------------------------------
def _jackknife_by_hand(x, e, state, tl, ids, value):
    """``value`` of the model refitted with each subject left out in turn
    (a transition no remaining subject makes left out of the refit)."""
    out = []
    for j in np.unique(ids):
        keep = ids != j
        made = [p for p in ID.transitions if np.any(
            (state[keep] == p[0]) & (e[keep] == p[1])
        )]  # fmt: skip
        tm = TransitionMatrix(made, states=ID.states)
        m = _fit(
            x[keep], e[keep], state[keep], tl=tl[keep], i=ids[keep],
            transitions=tm,
        )  # fmt: skip
        out.append(value(m))
    return np.array(out)


def test_bca_is_the_textbook_interval_of_subject_refits(illness):
    # Efron's BCa interval (_helpers.textbook_bca), from the model refitted
    # here to the engine's resamples of the subjects and to the subjects
    # with each left out, is method="bca"'s: on an occupation probability
    # and a length of stay.
    from surpyval.tests._helpers import textbook_bca

    t = 6.0
    kw = dict(s=0.0, from_state="healthy", method="bca", n_boot=40)
    checks = (
        (
            lambda m: float(m.occupancy([t], "ill", 0.0, "healthy")[0]),
            lambda: illness.cb([t], "ill", random_state=8, **kw)[0],
        ),
        (
            lambda m: float(m.length_of_stay([t], "ill", 0.0, "healthy")[0]),
            lambda: illness.length_of_stay_cb(
                [t], "ill", random_state=8, **kw
            )[0],
        ),
    )
    for value, got in checks:
        expected = textbook_bca(
            _by_hand(XI, EI, SI, TLI, II, 40, 8, value),
            value(illness),
            _jackknife_by_hand(XI, EI, SI, TLI, II, value),
        )
        np.testing.assert_allclose(got(), expected, rtol=1e-6)


def test_bca_contract(illness):
    kw = dict(s=0.0, from_state="healthy", method="bca", n_boot=40)
    t = np.array([2.0, 6.0, 10.0])
    two = illness.cb(t, "ill", alpha_ci=0.2, random_state=3, **kw)
    lower = illness.cb(
        t, "ill", alpha_ci=0.1, bound="lower", random_state=3, **kw
    )
    upper = illness.cb(
        t, "ill", alpha_ci=0.1, bound="upper", random_state=3, **kw
    )
    assert two.shape == (3, 2) and lower.shape == (3,)
    np.testing.assert_array_equal(two, np.column_stack([lower, upper]))
    np.testing.assert_array_equal(
        two, illness.cb(t, "ill", alpha_ci=0.2, random_state=3, **kw)
    )
    occ = illness.occupancy(t, "ill", 0.0, "healthy")
    assert np.all((two[:, 0] <= occ) & (occ <= two[:, 1]))
    back = ParametricMultiState.from_dict(illness.to_dict())
    with pytest.raises(ValueError, match="method='bca'.*from_dict"):
        back.cb(5.0, "ill", method="bca")
    with pytest.raises(ValueError, match="n_boot"):
        illness.cb(5.0, "ill", method="bca", n_boot=1)


def test_regression_bca_is_the_textbook_interval_of_subject_refits():
    # The regression's BCa interval, as the textbook forms it from the
    # model refitted here to the engine's resamples of the units (no
    # subject ids: each row its own unit) and to each unit left out.
    from surpyval import ExponentialPH
    from surpyval.multistate import ParametricMultiStateRegression
    from surpyval.tests._helpers import textbook_bca

    rng = np.random.default_rng(11)
    z = rng.binomial(1, 0.5, 40).astype(float)
    t_ev = rng.exponential(5.0, 40) * np.exp(-0.7 * z)
    x = np.round(np.minimum(t_ev, 8.0), 4)
    e = np.where(t_ev < 8.0, "dead", None).astype(object)

    def fit(keep, n=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ParametricMultiStateRegression.fit(
                x[keep], z[keep, None], e[keep], ["alive"] * int(keep.sum()),
                n=None if n is None else n[keep], transitions=TWO,
                model=ExponentialPH,
            )  # fmt: skip

    every = np.ones(40, bool)
    model = fit(every)

    def value(m):
        return float(np.ravel(m.occupancy([4.0], [1.0], "alive"))[0])

    rng = as_generator(12)
    draws = []
    for _ in range(40):
        rows = rng.integers(0, 40, size=40)
        n = np.bincount(rows, minlength=40)
        draws.append(value(fit(n > 0, n)))
    jack = [value(fit(np.arange(40) != j)) for j in range(40)]
    got = model.cb(4.0, [1.0], "alive", method="bca", n_boot=40,
                   random_state=12)  # fmt: skip
    np.testing.assert_allclose(
        np.ravel(got), textbook_bca(draws, value(model), jack), rtol=1e-6
    )


def test_a_regressions_refits_are_not_searched_for_a_higher_peak(monkeypatch):
    # A state entered later is delayed entry, truncated data, on which a fit
    # looks for a higher peak (#2101), unless it is proven to be the maximum,
    # as a WeibullPH's is here. Only a warning comes of it, which a bootstrap
    # holds back, and it doubled the time of the bounds.
    from surpyval import LogNormalPH
    from surpyval.multistate import ParametricMultiStateRegression
    from surpyval.univariate.regression import _fit_skeleton

    looks = []
    look = _fit_skeleton.higher_peak

    def counted(*args):
        looks.append(1)
        return look(*args)

    monkeypatch.setattr(_fit_skeleton, "higher_peak", counted)
    rng = np.random.default_rng(5)
    n = 30
    z = np.repeat([0.0, 1.0], n // 2)
    ill = 4 * rng.weibull(1.5, n) * np.exp(-z / 2)
    dead = ill + 3 * rng.weibull(1.5, n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricMultiStateRegression.fit(
            np.r_[ill, dead],
            np.r_[z, z][:, None],
            ["ill"] * n + ["dead"] * n,
            ["well"] * n + ["ill"] * n,
            tl=np.r_[np.zeros(n), ill],
            i=np.r_[np.arange(n), np.arange(n)],
            transitions=[("well", "ill"), ("ill", "dead")],
            model=LogNormalPH,
        )
        assert looks
        looks.clear()
        ask = dict(n_boot=4, random_state=1)
        ends = model.cb(4.0, [0.5], "ill", method="bca", **ask)
    assert np.all(np.isfinite(ends)) and ends[0] < ends[1]
    assert not looks
