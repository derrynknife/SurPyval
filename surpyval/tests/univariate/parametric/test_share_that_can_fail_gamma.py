"""Which data have a best Gamma, Beta or Gompertz with a limited share
(``docs/proofs/gamma_beta_gompertz.rst``, Theorem 18), where no failed unit has
an exact age, against a search over the likelihood written by hand. Seeds were
fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _edge_laws
from surpyval.univariate.parametric._maximum_exists import (
    failure_ranges,
    read_data,
)
from surpyval.univariate.parametric.fitters.ordinary_peak import (
    is_ordinary_peak,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

FAMILIES = ["Gamma", "Beta", "Gompertz"]
#: Units looked at once each: at 9 and 15 some were found failed, others were
#: running at 5, 9, 20 and 30
LOOKED = dict(
    x=np.array([5, 7, 9, 12, 15, 20, 30]),
    c=[1, -1, 1, -1, -1, 1, 1],
    n=[9, 1, 8, 4, 6, 3, 2],
)


def failed_by(family, q, x):
    if family == "Gamma":
        return special.gammainc(np.exp(q[0]), np.exp(q[0] + q[1]) * x)
    if family == "Beta":
        return special.betainc(np.exp(q[0]), np.exp(q[1]), x)
    return -np.expm1(-np.exp(q[1]) * np.expm1(q[0] * x) / q[0])


def by_hand(family, q, x, c, n):
    """The log-likelihood; ``q`` has the logit of the share last. (At shapes
    next to 0 scipy's incomplete beta function loses its digits.)"""
    if family == "Beta" and np.max(np.abs(q[:2])) > 9:
        return -1e9
    with np.errstate(all="ignore"):
        G = special.expit(q[2]) * failed_by(family, q, x)
        value = np.sum(n * np.where(c == -1, np.log(G), np.log1p(-G)))
    return value if np.isfinite(value) else -1e9


def searched(family, x, c, n, rng):
    best = -np.inf
    for _ in range(10):
        start = np.append(rng.normal(0.5, 1.8, 2), rng.normal(0, 1.5))
        if family == "Gamma":
            start[1] = -np.log(rng.choice(x))
        found = minimize(
            lambda q: -by_hand(family, q, x, c, n),
            start,
            method="Nelder-Mead",
            options=dict(maxiter=900, xatol=1e-7, fatol=1e-10),
        )
        best = max(best, -found.fun)
    return best


@pytest.mark.parametrize("family", FAMILIES)
def test_data_that_one_age_explains_but_for_the_running_units(family):
    """An age of 7 or less explains every unit found failed, and those
    running may never fail. That was refused (#2348)."""
    scale = 40 if family == "Beta" else 1
    x = LOOKED["x"] / scale
    c, n = np.array(LOOKED["c"]), np.array(LOOKED["n"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, family).fit(x, c, n, lfp=True)
    assert model.maximum_exists is True
    ranges = failure_ranges(getattr(sp, family), sp.SurpyvalData(x, c, n))
    step = _edge_laws.one_step(ranges, 1e-12)
    assert step.log_likelihood == pytest.approx(-16.552, abs=1e-3)
    assert -model.neg_ll() > step.log_likelihood + 1
    found = searched(family, x, c, n, np.random.default_rng([20261226, 17]))
    assert -model.neg_ll() >= found - 1e-6


@pytest.mark.parametrize("family", FAMILIES)
def test_refused_only_where_no_member_beats_the_best_step(family):
    rng = np.random.default_rng([20261226, 18, FAMILIES.index(family)])
    said = {"refused": 0, "open": 0}
    for _ in range(14):
        size = int(rng.integers(3, 6))
        x = np.sort(rng.choice(np.arange(1, 20), size, replace=False)) / 21
        c, n = rng.choice([-1, 1], size), rng.integers(1, 12, size)
        data = sp.SurpyvalData(x, c, n)
        answer = read_data(getattr(sp, family), data, lfp=True)
        assert answer is not None
        if not (np.any(c == -1) and np.any(c == 1)):
            continue
        step = _edge_laws.one_step(
            failure_ranges(getattr(sp, family), data), 1e-12
        )
        best = searched(family, x, c, n, rng)
        if answer.refusal is not None:
            said["refused"] += 1
            assert best <= step.log_likelihood + 1e-6
        else:
            said["open"] += answer.limit is not None
            assert answer.limit is None or (
                answer.limit.log_likelihood
                == pytest.approx(step.log_likelihood)
            )
    assert min(said.values()) > 0


@pytest.mark.parametrize(
    "x, c, n",
    [
        ([[0.2, 0.5], [0.7, 1.0], [0.4, 0.4]], [2, 2, 1], [1, 1, 1]),
        # (a unit that failed by 1: it adds the log of the share)
        ([1, 0.2, 0.3, 0.6], [-1, 1, -1, 1], [100, 9, 5, 3]),
    ],
)
def test_a_beta_that_failed_by_its_end(x, c, n):
    """Its law can split between the two ends: nothing is refused, and there
    is a best answer if the fit is above every limit."""
    answer = read_data(sp.Beta, sp.SurpyvalData(x, c, n), lfp=True)
    assert answer.refusal is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Beta.fit(x, c, n, lfp=True)
    if len(x) == 3:
        # (every law with one step gives one of the first two no chance)
        assert answer.limit is None and model.maximum_exists
        return
    # Five of the 17 units that say something of the ages inside
    level = 5 * np.log(5 / 17) + 12 * np.log(12 / 17)
    assert answer.limit.log_likelihood == pytest.approx(level)
    assert -model.neg_ll() == pytest.approx(-10.263, abs=1e-3)
    assert model.maximum_exists is True


def test_a_beta_that_failed_by_its_end_is_not_refused():
    """By a search too: where a member is above that limit the fit is."""
    rng = np.random.default_rng([20261226, 21])
    above = 0
    for _ in range(12):
        size = int(rng.integers(3, 6))
        x = np.append(rng.choice(np.arange(1, 20), size, False) / 21, 1.0)
        c = np.append(rng.choice([-1, 1], size), -1)
        n = rng.integers(1, 12, size + 1)
        answer = read_data(sp.Beta, sp.SurpyvalData(x, c, n), lfp=True)
        assert answer.refusal is None
        if answer.limit is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.Beta.fit(x, c, n, lfp=True)
        best = searched("Beta", x, c, n, rng)
        if best > answer.limit.log_likelihood + 1e-4:
            above += 1
            assert model.maximum_exists is True
        elif best < answer.limit.log_likelihood - 1e-4:
            assert model.maximum_exists is None
    assert above > 1


@pytest.mark.parametrize("dist", ["BirnbaumSaunders", "InverseGaussian"])
def test_other_families_are_not_refused_either(dist):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, dist).fit(**LOOKED, lfp=True)
    assert model.maximum_exists is None
    assert -model.neg_ll() > -16.552 + 0.5


def inspected(ages, failed, running):
    """``x``, ``c`` and ``n`` of units each looked at once."""
    rows = [(a, -1, n) for a, n in zip(ages, failed) if n]
    rows += [(a, 1, n) for a, n in zip(ages, running) if n]
    return tuple(np.array(column) for column in zip(*rows))


@pytest.mark.parametrize(
    "ages, failed, running, peak, share",
    [
        ([3, 4, 5, 8, 19], [0, 1, 6, 2, 7], [12, 51, 29, 16, 26], 47.724, 1),
        ([1, 2, 7, 21], [5, 58, 19, 47], [26, 7, 28, 15], 130.479, 1),
        (
            [4, 6, 14, 15, 20],
            [2, 12, 31, 32, 55],
            [38, 1, 51, 53, 46],
            209.738,
            0.9028,
        ),
    ],
)
def test_a_peak_below_the_limit_is_kept_as_a_local_maximum(
    ages, failed, running, peak, share
):
    """A law that no Gompertz reaches is more likely, by 3 to 12: the peak is
    kept, and no search that runs to that law is given."""
    x, c, n = inspected(ages, failed, running)
    with pytest.warns(UserWarning, match="A local maximum: .* which no Gomp"):
        model = sp.Gompertz.fit(x, c, n, lfp=True)
    assert model.maximum == "local maximum"
    assert model.lfp_p == pytest.approx(share, abs=1e-3)
    assert model.neg_ll() == pytest.approx(peak, abs=1e-3)
    # Nothing near it is more likely
    data = model.surv_data
    for shape in model.params[0] + np.linspace(-0.05, 0.05, 11):
        for rate in model.params[1] * np.exp(np.linspace(-0.5, 0.5, 11)):
            for p in model.lfp_p * np.array([1, 0.999, 0.99, 0.9]):
                near = sp.Gompertz._neg_ll_func(data, shape, rate, 0, 0, p)
                assert near > model.neg_ll() - 1e-9


@pytest.mark.parametrize(
    "ages, failed, running, shape",
    [
        ([5, 9, 10], [8, 9, 5], [32, 32, 21], -0.6209),
        ([10, 14, 17], [21, 26, 4], [29, 24, 6], -0.1194),
        # (steep falling hazards, where the fit's own starts do not go)
        ([2, 5, 12, 19, 21], [37, 53, 38, 8, 8], [53, 33, 19, 37, 47], -1.386),
        ([2, 9, 13, 17, 20], [6, 6, 2, 0, 6], [7, 2, 4, 0, 5], -0.7187),
    ],
)
def test_data_without_a_maximum_are_fitted_at_an_ordinary_peak(
    ages, failed, running, shape
):
    """A limit law is proven to be the best of any kind, and there is a peak
    without a share, which the search is sent to before it is refused."""
    data = inspected(ages, failed, running)
    with pytest.warns(UserWarning, match="A local maximum"):
        model = sp.Gompertz.fit(*data, lfp=True)
    assert model.maximum == "local maximum"
    assert model.maximum_exists is False
    assert model.params[0] == pytest.approx(shape, abs=1e-3)


@pytest.mark.parametrize("name", ["Gamma", "Beta", "Gompertz"])
def test_data_without_a_maximum_or_a_peak_are_refused(name):
    """The same share failed at every age: the likelihood only rises towards
    that law, and a search that stops next to it is at no peak."""
    x, c, n = inspected([12, 13, 16], [12, 6, 4], [16, 18, 10])
    x = x / 20 if name == "Beta" else x
    with pytest.raises(NoFiniteMaximumError, match="at every age"):
        getattr(sp, name).fit(x, c, n, lfp=True)


def test_a_slope_far_below_the_limit_is_no_peak():
    """Slopes of up to 0.01 there, by the logs of the shapes, and the limit
    1.6 above: a step promises little beside that, and more than at a peak."""
    ages, failed = np.array([0.04, 0.08, 0.32, 0.64, 0.68]), [
        24,
        27,
        32,
        7,
        41,
    ]
    data = sp.SurpyvalData(*inspected(ages, failed, [51, 32, 22, 32, 53]))
    params = np.array([0.00915, 0.0239])
    assert not is_ordinary_peak(sp.Beta, data, params, 0.0, 0.570, 1.58)


def test_a_plateau_is_no_peak():
    """Every member whose failures all come between 2 and 14 is as likely."""
    ages, failed = [2, 14, 15, 18], [0, 16, 8, 8]
    data = sp.SurpyvalData(*inspected(ages, failed, [41, 43, 21, 19]))
    params, p = np.array([1.4927, 4.483e-7]), 0.27826
    at = sp.Gompertz._neg_ll_func(data, *params, 0, 0, p)
    other = sp.Gompertz._neg_ll_func(data, 1.8, 1e-8, 0, 0, p)
    assert other == pytest.approx(at, abs=1e-3)
    assert not is_ordinary_peak(sp.Gompertz, data, params, 0.0, p, 0.015)
