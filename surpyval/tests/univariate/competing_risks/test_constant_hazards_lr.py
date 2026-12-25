"""Likelihood-ratio bounds of a competing-risks regression whose causes are
all additive on an Exponential baseline (``ExponentialAH``).

A cause that never failed in a group has its hazard at 0 there, on the limit of
its support. The search for a bound could not leave it: with 15 lives in each
of two groups the upper bound on an incidence was the estimate, 0.181, for
0.310. The likelihood region is convex, and its extremes are now found on its
edge."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.competing_risks.regression._constant_hazards import (
    constant_hazards,
)

fit = sp.ParametricCompetingRisksRegression.fit
HALF = 0.05


def _two_groups(unit=1.0):
    """Fifteen lives in each of two groups, the second with no failure of
    cause 2."""
    rng = np.random.default_rng(4)
    x = np.round(rng.exponential(10, 30), 2) + 0.01
    e = np.where(rng.random(30) < 0.5, 1, 2)
    e[15:] = 1
    Z = np.repeat([0.0, 1.0], 15)[:, None]
    return x * unit, Z, e


def _incidence(a, b, t):
    rate = a + b
    if rate * min(t, 1e9) < 1e-12:
        return a * t
    return a / rate * -np.expm1(-rate * t)


# ---------------------------------------------------------------------------
# Two groups, in closed form
# ---------------------------------------------------------------------------
def _reach(d, T, spent, up):
    """The hazard at which a group with ``d`` failures of a cause, and the
    time ``T`` at risk, has twice its log-likelihood ``spent`` below its
    highest, above the estimate ``d / T`` or below it."""
    at = d / T
    if spent <= 0 or (d == 0 and not up):
        return at

    def drop(a):
        return 2 * (a * T - d - (d * np.log(a / at) if d else 0.0)) - spent

    return brentq(drop, at, (d + spent + 40) / T) if up else brentq(
        drop, 1e-300, at
    )  # fmt: skip


def _closed(d, T, t, upper, alpha_ci=HALF):
    """A bound on the incidence of the first of two causes with ``d[0]`` and
    ``d[1]`` failures in a group: each cause's hazard there is a parameter of
    its own, so the drop is shared out between the two, the best way."""
    crit = chi2.ppf(1 - alpha_ci, 1)

    def bound(spent):
        a = _reach(d[0], T, spent, upper)
        b = _reach(d[1], T, crit - spent, not upper)
        return _incidence(a, b, t) * (-1 if upper else 1)

    shares = np.linspace(0, crit, 101)
    i = int(np.argmin([bound(s) for s in shares]))
    near = shares[max(i - 1, 0)], shares[min(i + 1, 100)]
    found = minimize_scalar(
        bound, bounds=near, method="bounded", options={"xatol": 1e-12}
    )
    return abs(min(found.fun, bound(shares[i])))


@pytest.mark.parametrize("unit", [1e-5, 1.0, 1e4])
@pytest.mark.parametrize("t", [2.0, 6.0, np.inf])
def test_the_incidence_in_two_groups_in_closed_form(t, unit):
    x, Z, e = _two_groups(unit)
    model = quietly(fit, x, Z, e, model=sp.ExponentialAH)
    for group in (0, 1):
        here = Z[:, 0] == group
        d = [int(np.sum(e[here] == k)) for k in (1, 2)]
        assert (d[1] == 0) == (group == 1)
        for k, order in ((1, d), (2, d[::-1])):
            got = quietly(
                model.cb, t * unit, [[group]], k, method="lr"
            )  # fmt: skip
            T = float(np.sum(x[here])) / unit
            want = [_closed(order, T, t, upper) for upper in (False, True)]
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
            assert (got[0] == 0) == (order[0] == 0)


@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_the_all_cause_functions_in_closed_form(on):
    # In the group with failures of one cause, d in the time T, the sum of the
    # two hazards is highest with the whole drop shared: at the same slope,
    # d / a = T - s for the first and s = T for the second (none failed)
    x, Z, e = _two_groups()
    model = quietly(fit, x, Z, e, model=sp.ExponentialAH)
    d, T = 15, float(np.sum(x[15:]))
    crit = chi2.ppf(1 - HALF, 1)
    low, high = _reach(d, T, crit, False), _reach(d, T, crit, True)
    # (the cost of raising the second is T for each unit, more than the
    # first's T - d / a: all of it goes to the first)
    H = np.array([low, high]) * 6.0
    want = {"sf": np.exp(-H[::-1]), "ff": -np.expm1(-H), "Hf": H}[on]
    got = quietly(model.cb, 6.0, [[1.0]], on=on, method="lr")
    np.testing.assert_allclose(got, want, rtol=1e-6)


# ---------------------------------------------------------------------------
# Any covariates, against a constrained search
# ---------------------------------------------------------------------------
def _random(seed, causes):
    rng = np.random.default_rng(seed)
    n = 25
    Z = np.column_stack([rng.integers(0, 2, n), rng.uniform(0, 2, n).round(2)])
    h = [0.04 + 0.03 * k + 0.02 * Z @ [(-1.0) ** k, 1] for k in range(causes)]
    x = rng.exponential(1 / np.sum(h, axis=0)).round(3) + 0.001
    share = np.cumsum(h, axis=0) / np.sum(h, axis=0)
    e = 1 + np.sum(rng.random(n) > share, axis=0)
    return x, Z, np.minimum(e, causes), (rng.random(n) < 0.2).astype(int)


@pytest.mark.parametrize("causes, seed", [(1, 5), (2, 6), (2, 7), (3, 8)])
def test_any_covariates_against_a_search(causes, seed):
    x, Z, e, c = _random(seed, causes)
    model = quietly(fit, x, Z, e, c=c, model=sp.ExponentialAH)
    X = np.column_stack([np.ones(len(x)), Z])
    row, t = np.array([1.0, 1.0, 0.7]), 8.0
    best = np.concatenate([m.params for m in model.models.values()])
    crit = chi2.ppf(1 - HALF, 1)

    def hazards(v, rows):
        return v.reshape(causes, 3) @ rows.T

    def neg_ll(v):
        h = hazards(v, X)
        failed = np.array([(e == k + 1) & (c == 0) for k in range(causes)])
        if np.any(h[failed] <= 0):
            return 1e10
        return np.sum(h * x) - np.sum(np.log(h[failed]))

    def inside(v):
        h = hazards(v, np.vstack([X, row, [1.0, 0.0, 0.0]]))
        return np.append(10 * h.ravel(), neg_ll(best) + crit / 2 - neg_ll(v))

    def incidence(v):
        a = np.maximum(hazards(v, row[None]).ravel(), 0.0)
        return _incidence(a[0], a[1:].sum(), t)

    got = quietly(model.cb, t, [row[1:]], 1, method="lr")
    rng = np.random.default_rng(seed)
    for way, bound in ((1, got[0]), (-1, got[1])):
        reached = []
        for _ in range(5):
            start = best + 0.01 * np.tile([1.0, 0, 0], causes) * rng.random()
            res = minimize(
                lambda v, way=way: way * incidence(v),
                start + rng.normal(0, 1e-3, best.size),
                constraints={"type": "ineq", "fun": inside},
                method="SLSQP",
                options={"maxiter": 400, "ftol": 1e-13},
            )
            if np.min(inside(res.x)) > -1e-7:
                reached.append(way * incidence(res.x))
        assert min(reached) == pytest.approx(way * bound, abs=1e-6)


def test_one_side_is_that_of_the_interval_at_twice_the_level():
    x, Z, e = _two_groups()
    model = quietly(fit, x, Z, e, model=sp.ExponentialAH)
    t, rows = [2.0, 9.0], [[1.0], [0.0]]
    both = quietly(model.cb, t, rows, 1, alpha_ci=0.1, method="lr")
    for i, bound in enumerate(("lower", "upper")):
        one = quietly(model.cb, t, rows, 1, bound=bound, method="lr")
        np.testing.assert_allclose(one, both[:, i], rtol=1e-9)
    # At one half it is the estimate
    half = quietly(
        model.cb, t, rows, 1, alpha_ci=0.5, bound="upper", method="lr"
    )
    np.testing.assert_allclose(half, model.cif(t, rows, 1), rtol=1e-9)


def test_what_it_says():
    x, Z, e = _two_groups()
    model = quietly(fit, x, Z, e, model=sp.ExponentialAH)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model.cb([2.0, 6.0], [[0.0], [1.0]], 1, method="lr")
    (only,) = [str(w.message) for w in said]
    assert "held by the observation of cause 2" in only
    # A row at which the hazard of a cause is below 0 is outside the support
    with pytest.warns(RuntimeWarning, match="outside the model's") as said:
        assert np.all(np.isnan(model.cb(6.0, [[3.0]], 1, method="lr")))
    assert len(said) == 1


# ---------------------------------------------------------------------------
# Where the search over every parameter is all there is
# ---------------------------------------------------------------------------
def _mixed(e, flip=False):
    x, Z, _ = _two_groups()
    Z = 1.0 - Z if flip else Z
    fitters = {1: sp.ExponentialPH, 2: sp.ExponentialAH}
    model = quietly(fit, x, Z, e, model=fitters)
    assert constant_hazards(model) is None
    return model


def test_a_mixed_model_off_the_boundary_in_closed_form():
    # Each cause has a hazard of its own in each group, whichever way they are
    # written: with a failure of each cause in each group the search is right
    x, _, e = _two_groups()
    e[[18, 24]] = 2
    got = quietly(_mixed(e).cb, 6.0, [[1.0]], 2, method="lr")
    T = float(np.sum(x[15:]))
    want = [_closed([2, 13], T, 6.0, upper) for upper in (False, True)]
    np.testing.assert_allclose(got, want, rtol=1e-4)


@pytest.mark.parametrize("bound", ["two-sided", "upper"])
def test_a_mixed_model_on_the_boundary_has_no_bound(bound):
    # (the search stopped at the estimate, 0.181, for an upper bound of 0.310)
    _, _, e = _two_groups()
    model = _mixed(e)
    ask = {"event": 1, "bound": bound, "method": "lr"}
    with pytest.warns(RuntimeWarning, match="cannot leave it") as said:
        got = model.cb([2.0, 6.0], [[0.0], [1.0]], **ask)
    assert got.shape == ((2, 2) if bound == "two-sided" else (2,))
    assert np.all(np.isnan(got)) and len(said) == 1
    text = str(said[0].message)
    at = model.models[2].held_at
    assert at in _two_groups()[0][15:]
    assert f"of cause 2 at x = {at:.4g}" in text
    assert "with ExponentialAH" in text
    # (nobody in the second group failed of cause 2: no Wald bound either)
    assert "method='bootstrap'." in text and "wald" not in text


def test_a_mixed_model_with_a_baseline_at_0_has_no_bound():
    # The groups the other way round: the hazard of cause 2 is 0 where the
    # covariate is, and the search stopped in an error
    _, _, e = _two_groups()
    model = _mixed(e, flip=True)
    with pytest.warns(RuntimeWarning, match="cannot leave it") as said:
        got = model.cb(6.0, [[1.0]], 1, method="lr")
    assert np.all(np.isnan(got)) and len(said) == 1
    assert "the baseline hazard of cause 2 is estimated at 0" in str(
        said[0].message
    )


def test_a_multi_state_model_on_the_boundary_has_no_bound():
    x, Z, e = _two_groups()
    model = quietly(
        sp.ParametricMultiStateRegression.fit,
        x,
        Z,
        e,
        np.zeros(30, dtype=int),
        model=sp.ExponentialAH,
    )
    with pytest.warns(RuntimeWarning, match="cannot leave it") as said:
        got = model.cb([2.0, 6.0], [0.0], 1, method="lr")
    assert got.shape == (2, 2) and np.all(np.isnan(got)) and len(said) == 1
    assert "every transition" in str(said[0].message)
