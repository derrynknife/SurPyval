"""The Gompertz on right-truncated data: whether its likelihood has a
maximum, and that a fit finds it.

With every failure in a window that ends, the likelihood has a finite limit
as the rate falls to 0: the density in a window tends to one of
``exp(a x)``. A search that crossed to that edge stopped there and said that
there was no finite maximum: false in 20 of 200 random samples, by up to 1.4
in log-likelihood. With ``a`` negative there always is one, as the limit is
the exponential of rate ``|a|`` in the windows, which is a Gompertz.

The likelihood and the search here are written out from the definition.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize, minimize_scalar

from surpyval import PH, Exponential, Gompertz, SurpyvalData
from surpyval.utils.no_maximum import PASSED_CHECKS

#: Fourteen lives with a maximum, 0.49 above the limit
LOST = dict(
    x=[2.45, 5.57, 3.72, 1.48, 4.5, 2.56, 10.75, 6.83, 8.03, 0.88, 3.46, 1.25,
       0.78, 5.22],
    tr=[13.25, 12.14, 13.02, 12.89, 14.48, 12.37, 13.16, 14.55, 17.68, 13.78,
        12.96, 14.18, 12.58, 12.03],
)  # fmt: skip
#: Eleven with none: the limit's shape is positive
NONE = dict(
    x=[1.98, 7.64, 13.02, 12.36, 13.5, 9.93, 14.78, 0.43, 2.02, 0.82, 8.62],
    tr=[13.51, 15.01, 17.25, 14.56, 16.14, 10.83, 17.61, 12.47, 10.83, 13.02,
        17.12],
)  # fmt: skip
#: Eighteen with a peak 0.0005 lower than the limit
LOWER_PEAK = dict(
    x=[12.98, 7.87, 1.37, 9.13, 12.04, 7.2, 4.88, 0.04, 1.48, 3.66, 8.99,
       6.88, 14.62, 11.24, 0.65, 4.97, 9.56, 9.0],
    tr=[17.92, 12.99, 13.81, 10.23, 12.59, 11.2, 17.32, 16.82, 11.64, 9.93,
        13.91, 10.38, 17.42, 14.47, 12.3, 10.68, 16.74, 13.72],
)  # fmt: skip


def _cumulative_hazard(x, a, b):
    y = a * x
    small = np.abs(y) < 1e-8
    return b * x * np.where(small, 1 + y / 2, np.expm1(y) / (y + small))


def _log_likelihood(a, b, x, tr):
    """Each life's density over its chance of ending inside its window."""
    with np.errstate(all="ignore"):
        value = np.sum(
            np.log(b)
            + a * x
            - _cumulative_hazard(x, a, b)
            - np.log(-np.expm1(-_cumulative_hazard(tr, a, b)))
        )
    return value if np.isfinite(value) else -1e10


def _limit(x, tr):
    """``(log-likelihood, a)`` of the best density of ``exp(a x)`` on the
    windows, in ``exp(a (x - tr))`` or ``exp(a x)``, whichever is below 1."""

    def neg_ll(a):
        size = abs(a) + 1e-300
        length = np.log(-np.expm1(-size * tr)) - np.log(size)
        return -np.sum(a * (x - tr * (a > 0)) - length)

    best = minimize_scalar(
        neg_ll, bounds=(-2.0, 2.0), method="bounded", options={"xatol": 1e-12}
    )
    return -best.fun, best.x


def _best_member(x, tr):
    """The highest log-likelihood found from the best places of a grid."""
    scale = 1 / np.mean(x)

    def neg_ll(u):
        return -_log_likelihood(u[0], np.exp(u[1]), x, tr)

    grid = [
        (neg_ll((a, b)), a, b)
        for a in scale * np.linspace(-4, 4, 25)
        for b in np.log(scale) + np.linspace(-4, 4, 17)
    ]
    grid.sort()
    return -min(
        minimize(
            neg_ll,
            place[1:],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000},
        ).fun
        for place in grid[:3]
    )


def _fit(data):
    x, tr = (np.array(data[k], dtype=float) for k in ("x", "tr"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Gompertz.fit(x=x, tr=tr)
    return model, x, tr, [str(w.message) for w in caught]


def test_the_limit_with_a_falling_density_is_the_exponential():
    x, tr = (np.array(LOST[k]) for k in ("x", "tr"))
    limit, shape = _limit(x, tr)
    exponential = Exponential.fit(x=x, tr=tr)
    assert shape < 0
    assert_allclose(exponential.params, [-shape], rtol=1e-6)
    assert_allclose(-exponential.neg_ll(), limit, rtol=1e-12)
    assert_allclose(_log_likelihood(0.0, -shape, x, tr), limit, rtol=1e-12)
    # and the Gompertz only nears it as its rate falls
    near = [_log_likelihood(shape, b, x, tr) for b in (1e-3, 1e-5, 1e-7)]
    assert near[0] < near[1] < near[2] < limit


def test_the_maximum_is_found():
    model, x, tr, said = _fit(LOST)
    assert model.maximum in PASSED_CHECKS and not said
    # (the best answer of 40 random starts, evaluated at 30 digits)
    assert_allclose(model.neg_ll(), 32.525927404908, atol=1e-9)
    assert_allclose(
        model.params, [0.13960124193221712, 0.14602423513966667], rtol=1e-5
    )
    assert_allclose(-model.neg_ll(), _log_likelihood(*model.params, x, tr))
    assert -model.neg_ll() > _limit(x, tr)[0] + 0.48


def test_there_is_none_where_no_member_reaches_the_limit():
    model, x, tr, said = _fit(NONE)
    limit, shape = _limit(x, tr)
    assert shape > 0
    # (a member next to the edge is the limit, to rounding)
    assert _best_member(x, tr) < limit + 1e-10
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and "exp(shape x)" in said[0]
    assert_allclose(model.params[0], shape, rtol=1e-4)
    assert_allclose(-model.neg_ll(), limit, atol=1e-5)


def test_a_peak_below_the_limit_is_a_local_maximum():
    model, x, tr, said = _fit(LOWER_PEAK)
    limit, shape = _limit(x, tr)
    assert limit > -model.neg_ll() + 1e-4
    assert _best_member(x, tr) < limit
    assert model.maximum == "local maximum"
    assert len(said) == 1 and said[0].startswith("A local maximum: ")
    assert f"shape = {shape:.4g}" in said[0]


def test_random_samples_against_the_likelihood_itself():
    """Seeds fixed first. The verdict is that of the likelihood: a maximum
    where some member is above the limit, and none where none is."""
    for seed in range(40):
        rng = np.random.default_rng([20261225, 40, seed])
        n = int(rng.integers(8, 30))
        a, b = rng.uniform(-0.1, 0.4), np.exp(rng.uniform(-3.9, -1.2))
        with np.errstate(invalid="ignore"):
            t = np.log1p(a * rng.exponential(size=40 * n) / b) / a
        w = rng.uniform(8, 18, 40 * n).round(2)
        t = np.where(np.isnan(t), np.inf, t).round(2)
        seen = np.flatnonzero((t > 0) & (t < w))[:n]
        model, x, tr, _ = _fit(dict(x=t[seen], tr=w[seen]))
        limit, shape = _limit(x, tr)
        best = _best_member(x, tr)
        assert -model.neg_ll() > max(best, limit) - 1e-5, seed
        there_is_one = best > limit + 1e-7
        assert there_is_one or shape > 0, seed
        assert (model.maximum in PASSED_CHECKS) == there_is_one, seed


def test_a_failure_in_a_window_without_end_leaves_no_such_limit():
    """The second start is made all the same: a hazard that falls can still
    be a higher peak (``test_windowed_proof``). Without a window that ends
    there is none."""
    x, tr = (np.array(LOST[k]) for k in ("x", "tr"))
    tr[3] = np.inf
    model = Gompertz.fit(x=x, tr=tr)
    assert model.maximum in PASSED_CHECKS
    assert not Gompertz._has_limit_at_0(model.surv_data)
    assert len(Gompertz._alternative_base_starts(model.surv_data, False)) == 1
    without = SurpyvalData(x=x, c=np.r_[1, 0 * x[1:]])
    assert Gompertz._alternative_base_starts(without, False) == []
    # (a unit still running in one has a chance of 1 there, so the limit
    # stands)
    x, tr, c = np.r_[x, 9.0], np.r_[tr, np.inf], np.r_[0 * x, 1]
    tr[3] = LOST["tr"][3]
    data = SurpyvalData(x=x, c=c, tr=tr)
    starts = Gompertz._alternative_base_starts(data, False)
    assert len(starts) == 1 and starts[0][0] == 0


@pytest.mark.parametrize("lower", [0.0, 1e-10])
def test_a_member_as_likely_as_the_limit_is_kept(lower):
    """It shows that some member reaches it."""

    class Model:
        fitting_info = "edge"

    edge = {"_neg_ll": 30.0, "_verified": True, "_falling_to_0": ["rate"]}
    member = {"_neg_ll": 30.0 + lower, "_verified": True, "_falling_to_0": []}
    kept = Gompertz._better_fit(Model, edge, member, "member")
    assert kept is member and Model.fitting_info == "member"
    assert Gompertz._better_fit(Model, member, edge, "edge") is member
    worse = {**member, "_neg_ll": 30.001}
    assert Gompertz._better_fit(Model, edge, worse, "worse") is edge


@pytest.mark.parametrize("unit", [1e-3, 0.01, 1.0, 7.0, 1e3])
@pytest.mark.parametrize(
    "x, higher, lower",
    [
        # the peak with a falling hazard is the higher one, and not
        ([1, 2, 2, 6, 19, 21, 28, 50], (-30.1722, -0.0515), -30.2426),
        ([2, 3, 3, 4, 6, 17, 26, 30, 32], (-32.3875, 0.0200), -32.5346),
        ([1, 1, 2, 4, 5, 7, 14, 19, 24], (-28.2828, 0.0140), -28.3120),
    ],
)
def test_the_higher_of_two_peaks(x, higher, lower, unit):
    """#2385: which one was found depended on the unit. (Both found by a
    search from 36 places in the likelihood written out.)"""
    model = Gompertz.fit(np.array(x, dtype=float) * unit, tr=200 * unit)
    level = -model.neg_ll() + len(x) * np.log(unit)
    assert level == pytest.approx(higher[0], abs=1e-3) and level > lower
    assert model.params[0] * unit == pytest.approx(higher[1], abs=1e-3)
    assert model.maximum == "not proven"


INTERVALS = dict(
    x=[[1, 2], [2, 4], [3, 3], [5, 7], [6, 9], [8, 8]],
    tr=[12, 14, 13, 15, 11, 20],
)


@pytest.mark.parametrize(
    "options, level, shape",
    [
        ({}, 11.08167, 0.3544),
        ({"lfp": True}, 11.08167, 0.3544),
        ({"tl": 0.5}, 10.89451, 0.3219),
        ({"n": [3, 1, 2, 1, 4, 1]}, 21.82533, 0.3176),
    ],
)
def test_intervals_have_their_starts_too(options, level, shape):
    """The start with a falling hazard read an interval's two ends as two
    ages, and the fit ended in an error."""
    model = Gompertz.fit(**INTERVALS, **options)
    assert model.maximum in PASSED_CHECKS
    assert model.neg_ll() == pytest.approx(level, abs=1e-4)
    assert model.params[0] == pytest.approx(shape, abs=1e-3)


def test_a_regression_starts_from_intervals():
    Z = [[0], [1], [0], [1], [0], [1]]
    model = PH(Gompertz).fit(Z=Z, **INTERVALS)
    assert model.maximum in PASSED_CHECKS
    assert model.neg_ll() == pytest.approx(10.84109, abs=1e-4)


def test_a_search_that_runs_off_does_not_take_an_ordinary_peak():
    """One unit still runs, in a window without an end. The likelihood is
    higher at the limit as the rate falls to 0, where a search in the ages'
    own unit ended; the ordinary peak is what is reported."""
    x, tr = np.array([2.0, 36.0, 15.0, 32.4]), np.array([20, 48, np.inf, 38])
    with pytest.warns(UserWarning, match="limit"):
        model = Gompertz.fit(x * 1000, c=[0, 0, 1, 0], tr=tr * 1000)
    assert model.maximum == "local maximum"
    assert model.params[0] * 1000 == pytest.approx(0.1186, abs=1e-3)
    assert -model.neg_ll() + 3 * np.log(1000) == pytest.approx(
        -10.11565, abs=1e-3
    )
