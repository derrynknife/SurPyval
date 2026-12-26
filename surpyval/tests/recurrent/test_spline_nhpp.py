"""``SplineNHPP``: a Poisson process whose log cumulative intensity is a
restricted cubic spline in log time.

What it is checked against:

- with no interior knots, ``CrowAMSAA``, the same process in other
  parameters;
- flexsurv 2.3.2's ``Hsurvspline`` and ``hsurvspline`` at given knots and
  coefficients (the values of ``test_royston_parmar_with_params.py``, from
  ``scripts/reference/reference_r_royston_parmar_given.R``): the same spline;
- ``RoystonParmar``, whose likelihood is this one where each system is
  watched to its first failure or its end;
- a likelihood and a search written here, which share no code with the fit;
- the truth, on many systems drawn from a spline that falls and rises.
"""

import json
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import poisson

import surpyval as surv
from surpyval.datasets import load_rossi_static
from surpyval.recurrent import (
    CauseSpecificNHPP,
    ChangePoint,
    CrowAMSAA,
    ProportionalIntensityNHPP,
    SplineNHPP,
)
from surpyval.tests._helpers import no_warnings
from surpyval.tests.calibration._montecarlo import simulate_nhpp
from surpyval.univariate.parametric.royston_parmar import (
    FallingCurveError,
    falls,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn
from surpyval.utils.splines import lowest_slopes

# Six machines watched for 1,000 hours, with failures early and late
X = np.array(
    [5, 21, 402, 811, 958, 1000, 12, 95, 733, 902, 1000]
    + [2, 48, 640, 871, 989, 1000, 31, 150, 780, 940, 1000]
    + [9, 60, 550, 850, 1000, 17, 270, 700, 925, 975, 1000],
    dtype=float,
)
I = np.repeat([1, 2, 3, 4, 5, 6], [6, 5, 6, 5, 5, 6])  # noqa: E741
C = (X == 1000).astype(int)
Z = (I % 2).astype(float)

# A bathtub: early faults that thin out, and wear
KNOTS = np.log([2.0, 8.0, 20.0, 60.0])


def _bathtub(t):
    return 3.0 * (t / 50.0) ** 0.5 + 5.0 * (t / 50.0) ** 4


_GRID = np.r_[0.0, np.geomspace(1e-12, 60.0, 400_000)]
_AT_GRID = _bathtub(_GRID)


def _inverse_bathtub(n):
    return np.interp(n, _AT_GRID, _GRID)


# -- the functions ---------------------------------------------------------


def _basis(u, knots):
    """The restricted cubic basis from its definition (Royston and Parmar
    2002), and its derivative."""
    lo, hi = knots[0], knots[-1]
    out, slope = [1.0, u], [0.0, 1.0]
    for k in knots[1:-1]:
        lam = (hi - k) / (hi - lo)
        out.append(
            max(u - k, 0.0) ** 3
            - lam * max(u - lo, 0.0) ** 3
            - (1 - lam) * max(u - hi, 0.0) ** 3
        )
        slope.append(
            3 * max(u - k, 0.0) ** 2
            - 3 * lam * max(u - lo, 0.0) ** 2
            - 3 * (1 - lam) * max(u - hi, 0.0) ** 2
        )
    return np.array(out), np.array(slope)


def test_the_functions_are_flexsurvs():
    from surpyval.tests.univariate.parametric import (
        test_royston_parmar_with_params as given,
    )

    model = SplineNHPP(KNOTS).from_params([-4, 1.3, 0.05, -0.02])
    values = given.FLEXSURV["hazard"]
    assert_allclose(model.cif(given.T), values["Hf"], rtol=1e-12)
    assert_allclose(model.iif(given.T), values["hf"], rtol=1e-12)


def test_the_functions_agree_with_one_another():
    model = SplineNHPP(KNOTS).from_params([-4, 1.3, 0.05, -0.02])
    t = np.array([0.3, 2.0, 5.0, 20.0, 59.0, 60.0, 300.0])
    for a, b in zip(t[:-1], t[1:]):
        gained, _ = quad(lambda s: float(model.iif(s)), a, b, epsabs=0)
        assert_allclose(np.diff(model.cif([a, b]))[0], gained, rtol=1e-8)
    dist = model.dist
    assert_allclose(dist.inv_cif(model.cif(t), *model.params), t, rtol=1e-12)
    assert_allclose(
        dist.log_iif(t, *model.params), np.log(model.iif(t)), atol=1e-12
    )
    assert model.cif(0.0) == 0.0
    assert np.isnan(model.cif(np.nan)) and np.isnan(model.iif(np.nan))


@pytest.mark.parametrize("shape", [0.7, 1.0, 1.6])
def test_the_intensity_at_time_0_is_its_limit(shape):
    model = SplineNHPP(KNOTS).from_params([-1.0, shape, 0.0, 0.0])
    limit = {0.7: np.inf, 1.0: np.exp(-1.0), 1.6: 0.0}[shape]
    assert_allclose(model.iif(0.0), limit)


# -- the fit ---------------------------------------------------------------


def test_with_no_knots_it_is_the_power_law():
    spline = no_warnings(lambda: SplineNHPP(knots=0).fit(X, I, C))
    crow = CrowAMSAA.fit(X, I, C)
    g0, g1 = spline.params
    assert_allclose([np.exp(-g0 / g1), g1], crow.params, rtol=1e-8)
    assert_allclose(spline.log_likelihood, crow.log_likelihood, rtol=1e-12)
    t = np.array([1.0, 50.0, 400.0, 1000.0])
    assert_allclose(spline.cif(t), crow.cif(t), rtol=1e-8)
    assert_allclose(spline.cif_cb(t), crow.cif_cb(t), rtol=1e-6)
    assert_allclose(spline.iif_cb(t), crow.iif_cb(t), rtol=1e-6)
    assert spline.maximum == "verified"


def _by_hand(gamma, knots):
    """The log-likelihood of ``X`` at ``gamma``: the log intensity at each
    failure, less the cumulative intensity to the end, for each system."""
    out = 0.0
    for t, c in zip(X, C):
        row, slope = _basis(np.log(t), knots)
        if c:
            out -= np.exp(row @ gamma)
        elif slope @ gamma <= 0:
            return -np.inf
        else:
            out += row @ gamma + np.log(slope @ gamma) - np.log(t)
    return out


@pytest.mark.parametrize("count", [1, 2, 3])
def test_a_direct_search_finds_no_higher_likelihood(count):
    model = no_warnings(lambda: SplineNHPP(knots=count).fit(X, I, C))
    knots = model.dist.knots
    seen = np.log(X[C == 0])
    assert_allclose(knots, np.quantile(seen, np.linspace(0, 1, count + 2)))
    assert_allclose(
        model.log_likelihood, _by_hand(model.params, knots), rtol=1e-10
    )
    assert model.maximum == "verified"
    rng = np.random.default_rng(1)
    best = -np.inf
    for _ in range(5):
        start = model.params * rng.uniform(0.6, 1.4, model.params.size)
        found = minimize(
            lambda g: -max(_by_hand(g, knots), -1e10),
            start,
            method="Nelder-Mead",
            options={"maxiter": 20_000, "xatol": 1e-10, "fatol": 1e-12},
        )
        best = max(best, -found.fun)
    # nothing above the fit, and the searches come to it
    assert best <= model.log_likelihood + 1e-8
    assert_allclose(best, model.log_likelihood, atol=1e-4)


def test_the_gap_the_proof_gives_holds_the_true_one():
    # At coefficients off the maximum, the proof's bound on how far below it
    # they are is at least the distance a direct computation gives
    model = SplineNHPP(knots=2).fit(X, I, C)
    dist, data = model.dist, handle_xicn(X, I, C)
    rng = np.random.default_rng(2)
    checked = 0
    for size in (1e-6, 1e-5, 1e-4):
        for _ in range(5):
            step = size * rng.standard_normal(4)
            at = model.params * (1 + step)
            short = dist._prove(data, at)
            if short is None:
                continue
            true = model.log_likelihood - _by_hand(at, dist.knots)
            assert true <= short + 1e-9
            checked += 1
    assert checked >= 5


def test_one_failure_a_system_is_royston_and_parmars_model():
    df = load_rossi_static()
    x, c = df["week"].to_numpy(float), 1 - df["arrest"].to_numpy()
    knots = np.log([1.0, 20.0, 37.0, 52.0])
    survival = surv.RoystonParmar.fit(x, c=c, knots=knots, scale="hazard")
    model = SplineNHPP(knots).fit(x, np.arange(x.size), c)
    assert_allclose(model.params, survival.params, rtol=1e-4)
    t = [2.0, 10.0, 30.0, 52.0]
    assert_allclose(model.cif(t), survival.Hf(t), rtol=1e-5)
    assert_allclose(model.cif_cb(t), survival.cb(t, on="Hf"), rtol=1e-3)


def test_the_coefficients_of_a_known_spline_are_recovered():
    # 400 systems, about 3 failures each, from a spline that falls and
    # rises, on its own knots: each coefficient, and the curve, within 4 of
    # its standard errors of the truth
    truth = SplineNHPP(KNOTS).from_params([-0.7, 0.5, 0.2, -0.25])
    assert truth.iif(2.0) > truth.iif(15.0) < truth.iif(50.0)
    rng = np.random.default_rng(20261226)
    x, i, c = simulate_nhpp(
        rng,
        lambda t: float(truth.cif(t)),
        lambda n: truth.dist.inv_cif(n, *truth.params),
        400,
        50.0,
    )
    model = SplineNHPP(KNOTS).fit(x, i, c)
    assert model.maximum == "verified"
    error = np.sqrt(np.diag(model.covariance()))
    assert np.all(np.abs(model.params - truth.params) < 4 * error)
    t = np.array([1.0, 5.0, 15.0, 30.0, 50.0])
    low, high = model.cif_cb(t, alpha_ci=6.3e-5).T
    assert np.all((low < truth.cif(t)) & (truth.cif(t) < high))


def test_more_knots_follow_a_bathtub_closer():
    # No draws: the expected counts of 1,000 systems between 200
    # inspections, of a bathtub that is no spline
    edges = np.linspace(0.0, 50.0, 201)
    n = np.round(1e3 * np.diff(_bathtub(edges))).astype(int)
    x, c = np.column_stack([edges[:-1], edges[1:]]), np.full(200, 2)
    worst, aic = [], []
    for count in (0, 1, 2, 3, 5):
        model = no_warnings(lambda: SplineNHPP(count).fit(x, c=c, n=n))
        assert model.maximum == "verified"
        at = edges[1:]
        worst.append(np.abs(model.cif(at) / (1e3 * _bathtub(at)) - 1).max())
        aic.append(model.aic())
    assert np.all(np.diff(worst) < 0) and np.all(np.diff(aic) < 0)


def test_late_entry_is_fitted_and_said_not_to_be_proven():
    keep = X > 10
    entry = np.where(I[keep] % 2 == 0, 10.0, 0.0)
    x, i, c = X[keep], I[keep], C[keep]
    model = SplineNHPP(knots=1).fit(x, i, c, tl=entry)
    assert model.maximum == "not proven"
    gamma, knots = model.params, model.dist.knots
    value = 0.0
    for t, done in zip(x, c):
        row, slope = _basis(np.log(t), knots)
        if done:
            value -= np.exp(row @ gamma)
        else:
            value += row @ gamma + np.log(slope @ gamma) - np.log(t)
    row, _ = _basis(np.log(10.0), knots)
    value += np.unique(i[entry > 0]).size * np.exp(row @ gamma)
    assert_allclose(model.log_likelihood, value, rtol=1e-10)


def test_counts_between_inspections():
    x = [[0, 50], [50, 200], [200, 600], [600, 1000]] * 4
    n = np.array([4, 2, 3, 7, 3, 3, 2, 6, 5, 1, 4, 8, 3, 2, 3, 6])
    i = np.repeat([1, 2, 3, 4], 4)
    c = np.full(16, 2)
    model = SplineNHPP(knots=1).fit(x, i, c, n)
    assert model.maximum == "verified"
    edges = np.array(x, dtype=float)
    mean = np.diff(model.cif(edges), axis=1)[:, 0]
    assert_allclose(
        model.log_likelihood, poisson.logpmf(n, mean).sum(), rtol=1e-10
    )

    def by_hand(gamma):
        at = [np.exp(_basis(np.log(t), knots)[0] @ gamma) for t in ends]
        gained = np.diff(np.r_[0.0, at])
        if not np.all(gained > 0):
            return 1e10
        return -poisson.logpmf(n.reshape(4, 4), gained).sum()

    ends, knots = [50.0, 200.0, 600.0, 1000.0], model.dist.knots
    found = minimize(
        by_hand,
        [-5.0, 1.0, 0.0],
        method="Nelder-Mead",
        options={"maxiter": 20_000, "xatol": 1e-10, "fatol": 1e-12},
    )
    assert_allclose(-found.fun, model.log_likelihood, atol=1e-6)


# -- covariates and frailty ------------------------------------------------


def test_as_the_baseline_of_a_covariate_model():
    plain = ProportionalIntensityNHPP.fit(X, Z, I, C, baseline=CrowAMSAA)
    same = ProportionalIntensityNHPP.fit(X, Z, I, C, baseline=SplineNHPP(0))
    assert_allclose(same.coeffs, plain.coeffs, rtol=1e-4)
    assert_allclose(same.log_likelihood, plain.log_likelihood, rtol=1e-9)
    model = ProportionalIntensityNHPP.fit(X, Z, I, C, baseline=SplineNHPP(2))
    assert model.log_likelihood > plain.log_likelihood
    assert model.dist.knots.size == 4
    assert np.isfinite(model.cif_cb([100.0], [1.0])).all()


def test_start_stop_rows_give_the_fit_of_whole_histories():
    whole = ProportionalIntensityNHPP.fit(X, Z, I, C, baseline=SplineNHPP(1))
    start = np.where(np.r_[True, I[1:] != I[:-1]], 0.0, np.r_[0.0, X[:-1]])
    rows = ProportionalIntensityNHPP.fit_tvc(
        I, start, X, C, Z, baseline=SplineNHPP(1)
    )
    assert_allclose(rows.dist.knots, whole.dist.knots, rtol=1e-12)
    assert_allclose(rows.params, whole.params, rtol=1e-3, atol=1e-4)


def test_with_a_frailty():
    rng = np.random.default_rng(3)
    xs, ids, cs = [], [], []
    for k, w in enumerate(rng.gamma(2.0, 0.5, 60)):
        x, _, c = simulate_nhpp(
            rng,
            lambda t: w * _bathtub(t),
            lambda n: _inverse_bathtub(n / w),
            1,
            50.0,
        )
        xs, ids, cs = xs + [*x], ids + [k] * x.size, cs + [*c]
    model = SplineNHPP(knots=2).fit(xs, ids, cs, frailty="gamma")
    crow = CrowAMSAA.fit(xs, ids, cs, frailty="gamma")
    assert model.log_likelihood > crow.log_likelihood + 10
    assert_allclose(model.theta, 0.5, atol=0.3)
    assert "Knots (in time)" in repr(model)


# -- bounds, saving and forecasts ------------------------------------------


def test_the_bounds_of_every_kind():
    model = SplineNHPP(knots=1).fit(X, I, C)
    at = 300.0
    here = float(model.cif(at))
    for how in ("wald", "lr"):
        low, high = np.ravel(model.cif_cb(at, method=how))
        assert low < here < high
        assert_allclose([low, high], [here / 1.6, here * 1.6], rtol=0.3)


def test_refits_that_fall_are_counted_in_one_warning():
    model = SplineNHPP(knots=2).fit(X, I, C)
    with pytest.warns(match="the best spline falls somewhere") as seen:
        model.cif_cb([300.0], method="bootstrap", n_boot=50, random_state=1)
    assert len(seen) == 1
    # more than a tenth left out: what is left is a selection
    assert seen[0].message.failed > 5
    assert "a selection" in str(seen[0].message)
    assert "use bounds that need no refits" in str(seen[0].message)


def test_saved_and_read_back():
    for model in (
        SplineNHPP(2).fit(X, I, C),
        ProportionalIntensityNHPP.fit(X, Z, I, C, baseline=SplineNHPP(1)),
    ):
        args = ([[1.0]],) if hasattr(model, "coeffs") else ()
        for again in (
            surv.from_dict(json.loads(json.dumps(model.to_dict()))),
            pickle.loads(pickle.dumps(model)),
        ):
            assert_allclose(again.dist.knots, model.dist.knots, rtol=0)
            t = [100.0]
            assert_allclose(again.cif(t, *args), model.cif(t, *args), rtol=0)


def test_a_forecast_past_the_last_knot_says_so():
    model = SplineNHPP(knots=2).fit(X, I, C)
    no_warnings(lambda: model.expected_events(0, 900))
    no_warnings(lambda: surv.forecast(model, age=[100.0], horizon=50.0))
    for ahead in (
        lambda: model.expected_events(1000, 1500),
        lambda: model.expected_events_cb(1000, 1500),
        lambda: surv.forecast(model, horizon=100.0),
    ):
        with pytest.warns(match="past the last knot of the spline, 989"):
            ahead()


def test_compare_lists_the_fits():
    table = SplineNHPP.compare(X, I, C)
    assert table.index.tolist() == [0, 1, 2, 3, 4, 5]
    for count, row in table.iterrows():
        if row["note"]:
            assert "Fit with fewer knots" in row["note"]
            continue
        assert_allclose(row["aic"], SplineNHPP(count).fit(X, I, C).aic())
    # a number of knots the data refuse is a row that says why
    few = SplineNHPP.compare([3.0, 9.0, 20.0], knots=(0, 4))
    assert np.isnan(few.loc[4, "aic"])
    assert "distinct failure times" in few.loc[4, "note"]


# -- refusals --------------------------------------------------------------


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: SplineNHPP(-1), "0 or more; got -1"),
        (lambda: SplineNHPP(2.5), "whole number"),
        (lambda: SplineNHPP(True), "whole number"),
        (lambda: SplineNHPP(2).from_params([0, 1, 0, 0]), "has no knots"),
        (
            lambda: SplineNHPP(KNOTS).from_params([0, 1, 0]),
            "params must have 4 values",
        ),
        (
            lambda: SplineNHPP(KNOTS).from_params([0, 0.1, 3, -3]),
            "not a cumulative intensity",
        ),
        (lambda: SplineNHPP(2).fit(X, I, C, how="MSE"), "MSE"),
        (lambda: SplineNHPP(2).fit_bayes(X, I, C), "CrowAMSAA.fit_bayes"),
        (
            lambda: ProportionalIntensityNHPP.fit_bayes(
                X, Z, I, C, baseline=SplineNHPP(2)
            ),
            "fit_bayes does not take SplineNHPP",
        ),
        (
            lambda: CauseSpecificNHPP.fit(
                X,
                I,
                C,
                e=[None if done else "a" for done in C],
                dist=SplineNHPP(1),
            ),
            "does not take SplineNHPP",
        ),
        (lambda: ChangePoint(SplineNHPP(1), 5.0), "does not take SplineNHPP"),
        (
            lambda: SplineNHPP(3).fit([1.0, 5.0, 9.0]),
            "at least 5 distinct failure times",
        ),
    ],
)
def test_what_it_does_not_do_is_refused_by_name(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("method", ["time_to_intensity"])
def test_the_time_to_a_target_is_refused(method):
    model = SplineNHPP(knots=2).fit(X, I, C)
    for name in (method, method + "_cb"):
        with pytest.raises(ValueError, match="more than once"):
            getattr(model, name)(0.01)


def _gap():
    """Failures in two clusters far apart, where 3 knots let the best
    spline fall between them."""
    rng = np.random.default_rng(0)
    early, late = rng.weibull(1.5, 8) * 2, 60 + rng.weibull(2, 8) * 10
    return np.sort(np.r_[early, late])


def test_a_spline_that_falls_is_refused():
    x = _gap()
    with pytest.raises(FallingCurveError, match="fewer knots") as error:
        SplineNHPP(knots=3).fit(x)
    assert "SplineNHPP(knots=2)" in str(error.value)
    assert np.isfinite(error.value.neg_ll)
    with pytest.raises(ValueError, match="Fit with fewer knots"):
        ProportionalIntensityNHPP.fit(
            np.r_[x, x * 1.01],
            np.repeat([0.0, 1.0], 16),
            np.repeat([1, 2], 16),
            baseline=SplineNHPP(3),
        )


@pytest.mark.parametrize("knots", [KNOTS[[0, 3]], KNOTS[:3], KNOTS])
def test_the_rule_for_a_falling_spline_is_royston_parmars(knots):
    # One rule, written twice: this one is asked at every step of a search
    spline = SplineNHPP(knots)
    rng = np.random.default_rng(20261227)
    fallen = 0
    for g in rng.normal([0, 1, *[0] * (knots.size - 2)], 1, (300, knots.size)):
        lowest, time = spline._lowest_slope(g)
        found = falls(knots, g)
        assert spline._rises(g) == (found is None)
        assert_allclose(lowest_slopes(knots, g)[0], lowest, atol=1e-12)
        if found is not None:
            fallen += 1
            assert_allclose(found[0], lowest, atol=1e-12)
            assert found[2] in spline._said_to_fall(g)
            # (a straight line is as low everywhere)
            if knots.size > 2 and lowest < g[1] - 1e-9:
                assert_allclose(found[1], time, rtol=1e-7)
            with pytest.raises(FallingCurveError):
                spline.from_params(g)
    assert 20 < fallen < 280


def _watched_late(rng, scale):
    """Three systems watched from 10 to 30, six failures each, sooner after
    the start the smaller ``scale`` is."""
    x, i, c = [], [], []
    for k in range(3):
        t = 10 + 20 * rng.beta(1.0, 1 / scale, 6)
        x, i, c = x + [*np.sort(t), 30.0], i + [k] * 7, c + [0] * 6 + [1]
    return np.array(x), np.array(i), np.array(c)


def test_data_with_no_best_spline_are_refused():
    # Nothing watched from time 0: with no knots the refusal is
    # CrowAMSAA's, whose own test for it is another
    rng = np.random.default_rng(4)
    refused = 0
    for scale in np.linspace(0.3, 1.0, 40):
        x, i, c = _watched_late(rng, scale)
        try:
            crow = CrowAMSAA.fit(x, i, c, tl=10.0)
        except NoFiniteMaximumError:
            refused += 1
            with pytest.raises(NoFiniteMaximumError, match="from time 0"):
                SplineNHPP(0).fit(x, i, c, tl=10.0)
        else:
            model = SplineNHPP(0).fit(x, i, c, tl=10.0)
            assert_allclose(
                model.log_likelihood, crow.log_likelihood, atol=1e-6
            )
    assert 5 < refused < 35


def test_a_search_that_runs_off_warns_and_is_not_refused():
    # With knots it is not proven that there is no maximum
    x, i, c = _watched_late(np.random.default_rng(6), 0.2)
    for fit in (
        lambda: SplineNHPP(1).fit(x, i, c, tl=10.0),
        lambda: SplineNHPP(1).fit(x, i, c, tl=10.0, frailty="gamma"),
        lambda: ProportionalIntensityNHPP.fit(
            x, i % 2, i, c, tl=10.0, baseline=SplineNHPP(1)
        ),
    ):
        with pytest.warns(match="no spline likelier than a limit") as seen:
            model = fit()
        assert "from time 0" in str(seen[-1].message)
        assert not any("did not reach" in str(w.message) for w in seen)
        assert model.maximum == "no finite maximum"


@pytest.mark.parametrize(
    "x, ends, knots",
    [
        (
            [11.0, 14.8, 18.7, 19.6, 23.9, 27.6, 28.5],
            [4.4, 2.9, 4.6],
            [2.696, 3.046, 6.287, 30.0],
        ),
        (
            [8.4, 8.9, 13.9, 20.0, 21.3, 24.0, 25.9, 28.1],
            [5.9, 1.0, 6.1],
            [0.718, 1.642, 5.243, 30.0],
        ),
    ],
)
def test_knots_outside_the_failures_are_named(x, ends, knots):
    # From time 0, one system with every failure and three watched to ages
    # among the knots before the first: the spline can fall without bound
    # there
    i = [0] * (len(x) + 1) + [1, 2, 3]
    c = [0] * len(x) + [1] * 4
    with pytest.warns(match="the knots given are not at the first"):
        model = SplineNHPP(np.log(knots)).fit([*x, 30.0, *ends], i, c)
    assert model.maximum == "unverified"
    # with the knots left to the fit there is a maximum, and a proof of it
    placed = SplineNHPP(1).fit([*x, 30.0, *ends], i, c)
    assert placed.maximum == "verified"


def test_a_peak_away_from_the_limit_is_found():
    # Every system watched late: from one start the search slid to the
    # limit of a flat spline (log-likelihood -13.2144) and the data were
    # refused, where a steep one is likelier
    x = [7.336, 9.639, 12.86, 36.096, 5.08, 6.616, 6.625, 6.683, 6.756]
    x += [9.051, 9.518, 9.562, 10.028]
    i, c = [0, 0, 1, 1] + [2] * 9, [0, 1, 0, 1] + [0] * 8 + [1]
    entry = [6.843] * 2 + [10.677] * 2 + [4.015] * 9
    model = no_warnings(lambda: SplineNHPP(2).fit(x, i, c, tl=entry))
    assert_allclose(model.log_likelihood, -12.3697, atol=1e-4)
    assert model.maximum == "not proven"
    # a start given is followed as well, and the better answer kept
    told = SplineNHPP(2).fit(x, i, c, tl=entry, init=[1.0, 0.5, 0.0, 0.0])
    assert_allclose(told.params, model.params, rtol=1e-6)


def test_a_search_that_overflows_ends():
    knots = [-1.191336047381148, -0.8818706578478361]
    knots += [0.04220842874069852, 0.6795624110247944]
    x = [2.37, 2.49, 2.55, 2.68, 2.7, 2.72, 2.75, 0.63, 1.91]
    with pytest.raises(ValueError, match="Fit with fewer knots"):
        SplineNHPP(knots).fit(
            x,
            [0] * 7 + [1] * 2,
            [0] * 6 + [1, 0, 1],
            tl=[1.45] * 7 + [0.3] * 2,
        )
