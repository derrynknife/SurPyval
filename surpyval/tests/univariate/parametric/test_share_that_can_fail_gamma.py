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
    """The log-likelihood; ``q`` has the logit of the share last."""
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


def test_a_beta_that_failed_after_an_age_is_not_read():
    """Its law can split between the two ends: the fit is made, and nothing is
    said of a best answer in advance."""
    x = [[0.2, 0.5], [0.7, 1.0], [0.4, 0.4]]
    data = sp.SurpyvalData(x, [2, 2, 1])
    assert read_data(sp.Beta, data, lfp=True) is None


@pytest.mark.parametrize("dist", ["BirnbaumSaunders", "InverseGaussian"])
def test_other_families_are_not_refused_either(dist):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, dist).fit(**LOOKED, lfp=True)
    assert model.maximum_exists is None
    assert -model.neg_ll() > -16.552 + 0.5
