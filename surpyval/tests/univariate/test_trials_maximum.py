"""Whether a regression on trials is at its maximum, or has none: the two
proofs of ``surpyval.univariate.trials_maximum``, on random small data,
against each other, against a linear programme over every coefficient and
against derivatives worked out at many digits."""

import numpy as np
import pytest

from surpyval import DiscreteTimeCompetingRisks, DiscreteTimeRegression
from surpyval.univariate import trial_newton as tn
from surpyval.univariate import trials_maximum as tm
from surpyval.univariate.binomial_regression import fit_glm
from surpyval.univariate.competing_risks.regression._discrete_time_engine import (  # noqa: E501
    Design,
)
from surpyval.univariate.discrete_time_regression import _Design, _undetermined
from surpyval.utils.no_maximum import NoFiniteMaximumError

mpmath = pytest.importorskip("mpmath")

BASELINES = ("free", "constant", "log")


def _random_design(rng, causes, baseline):
    """A small data set's design, or ``None`` where it has nothing to
    estimate."""
    n, p = int(rng.integers(4, 14)), int(rng.integers(0, 4))
    Z = rng.integers(0, 3, (n, p)) * float(rng.choice([1.0, 0.1, 0.37]))
    x = rng.integers(1, 5, n).astype(float)
    cause = rng.integers(-1, causes, n)
    tl = np.minimum(rng.integers(0, 3, n), x - 1)
    count = rng.integers(1, 3, n).astype(float)
    if len(set(cause.tolist()) - {-1}) < causes:
        return None
    if causes > 1:
        d = Design(x, cause, count, tl, Z, causes, baseline)
        return d if d.k.size else None
    c = (cause < 0).astype(float)
    kept = np.arange(p)
    kept = np.setdiff1d(kept, _undetermined(Z, x, c, count, tl, baseline))
    d = _Design(x, c, count, tl, Z, baseline, kept)
    return (
        d if d.y.size and np.linalg.matrix_rank(d.X) == d.X.shape[1] else None
    )


def _separated(y, m, X):
    """Whether the likelihood has no finite maximum: some direction
    ``d`` of the coefficients moves no row with failures and successes
    (``x'd = 0``), no row of all successes up (``x'd <= 0``) and no row
    of all failures down (``x'd >= 0``), and moves at least one of them
    (Albert and Anderson 1984's separation, for grouped rows). A linear
    programme finds it; ``X`` is to be standardised, so its tolerance
    is in the columns' own spread."""
    from scipy.optimize import linprog

    none = y == 0
    every = y == m
    both = ~none & ~every
    if not (none.any() or every.any()):
        return False
    k = X.shape[1]
    c = X[none].sum(axis=0) - X[every].sum(axis=0)
    A_ub = np.vstack([X[none], -X[every]])
    res = linprog(
        c,
        A_ub=A_ub,
        b_ub=np.zeros(A_ub.shape[0]),
        A_eq=X[both] if both.any() else None,
        b_eq=np.zeros(int(both.sum())) if both.any() else None,
        bounds=[(-1.0, 1.0)] * k,
        method="highs",
    )
    return bool(res.status == 0 and -res.fun > 1e-6)


@pytest.mark.parametrize("baseline", BASELINES)
@pytest.mark.parametrize("causes", [1, 2, 3])
def test_each_fit_is_proven_or_separated(causes, baseline):
    """On every data set exactly one of the two holds: the fit is proven
    to be the maximum, or a linear programme finds the outcomes separated;
    and what is refused by exact arithmetic is separated. (With several
    log baselines a direction can need the ratio of two logs, which is not a
    fraction: those few are not refused, but warned of.)"""
    rng = np.random.default_rng(20 + causes)
    links = ["cloglog", "logit"] + (["probit"] if causes == 1 else [])
    seen = {"proven": 0, "refused": 0, "missed": 0}
    while sum(seen.values()) < 80:
        d = _random_design(rng, causes, baseline)
        if d is None:
            continue
        link = links[int(rng.integers(len(links)))]
        if causes == 1:
            bs = fit_glm(d.y, d.m, d.X, link)[0]
            apart = _separated(d.y, d.m, d.X)
        else:
            bs = d.maximise(link)[0]
            apart = d.separated().size > 0
        proven = tm.is_proven(d.shortfall(link, bs))
        refused = d.run_off() is not None
        assert proven != apart
        assert apart or not refused
        name = "proven" if proven else "refused" if refused else "missed"
        seen[name] += 1
    assert min(seen["proven"], seen["refused"]) > 10
    if baseline != "log" or causes == 1:
        assert seen["missed"] == 0


def test_the_gap_covers_a_point_off_the_maximum():
    """A point a little off the maximum is below it by no more than its
    gap, and nearly by that; far off, nothing is proven."""
    rng = np.random.default_rng(5)
    n = 200
    Z = rng.normal(size=(n, 2))
    x = rng.integers(1, 9, n).astype(float)
    d = _Design(
        x,
        (rng.random(n) < 0.3).astype(float),
        np.ones(n),
        np.zeros(n),
        Z,
        "free",
        np.arange(2),
    )
    from surpyval.univariate.binomial_regression import _log_likelihood

    for link in ("cloglog", "logit", "probit"):
        best = fit_glm(d.y, d.m, d.X, link)[0]
        top = _log_likelihood(d.y, d.m, link, d.X @ best)
        for step in (1e-5, 1e-4):
            at = best + step * rng.normal(size=best.size)
            short = top - _log_likelihood(d.y, d.m, link, d.X @ at)
            gap = d.shortfall(link, at)
            assert short - 1e-10 <= gap <= 1.2 * short + 1e-10
        assert d.shortfall(link, best + 0.5) is None


def _log_chance(link, failed):
    """A trial's log-likelihood in ``eta``, by mpmath."""
    if link == "cloglog":
        chance = lambda e: 1 - mpmath.exp(-mpmath.exp(e))  # noqa: E731
    elif link == "logit":
        chance = lambda e: 1 / (1 + mpmath.exp(-e))  # noqa: E731
    else:
        chance = mpmath.ncdf
    if failed:
        return lambda e: mpmath.log(chance(e))
    if link == "cloglog":
        return lambda e: -mpmath.exp(e)
    return lambda e: mpmath.log(chance(-e))


@pytest.mark.parametrize("link", ["cloglog", "logit", "probit"])
@pytest.mark.parametrize("failed", [True, False])
def test_the_rows_derivatives_are_what_the_proof_takes_them_for(link, failed):
    """The second derivative, and the bound on the third over it, against
    differences at 400 digits (the log chance of a survival at -20 is
    3e-89 from 0)."""
    y, m = np.array([float(failed)]), np.ones(1)
    with mpmath.workdps(400):
        f = _log_chance(link, failed)
        for eta in (-20.0, -9.0, -3.0, -0.5, 0.0, 0.7, 2.0, 3.5, 5.0):
            at = np.array([eta])
            first = float(mpmath.diff(f, mpmath.mpf(eta)))
            slope = tn.trial_score(y, m, link, at)[0]
            assert slope == pytest.approx(first, rel=1e-9, abs=1e-300)
            second = float(mpmath.diff(f, mpmath.mpf(eta), 2))
            third = float(mpmath.diff(f, mpmath.mpf(eta), 3))
            found = tn.trial_curvature(y, m, link, at)[0]
            assert found == pytest.approx(-second, rel=1e-6, abs=1e-300)
            most, rest = tm.trial_sharpness(y, link, at, np.zeros(1))
            bound = most[0] * abs(second) + rest[0]
            assert abs(third) <= bound * (1 + 1e-9)


def test_the_bound_for_several_causes_holds_along_lines():
    """Of a failure from one of two causes, cloglog: along random lines the
    third derivative is within the bound times the fastest predictor."""
    rng = np.random.default_rng(8)
    with mpmath.workdps(400):
        for _ in range(40):
            a, b = rng.normal(0, 3, 2), rng.normal(0, 1, 2)

            def f(t):
                s = [mpmath.exp(p + q * t) for p, q in zip(a, b)]
                total = sum(s)
                return mpmath.log(s[0] / total * (1 - mpmath.exp(-total)))

            second = float(mpmath.diff(f, 0, 2))
            third = float(mpmath.diff(f, 0, 3))
            u, one = np.array([np.logaddexp(*a)]), np.ones(1)
            most, rest = tm.causes_sharpness(one, "cloglog", u, 0 * one, 2)
            fast = np.max(np.abs(b))
            assert second <= 0
            assert (
                abs(third) <= most[0] * fast * abs(second) + rest[0] * fast**3
            )


def test_the_covariate_that_separates_is_the_one_named():
    """Of three covariates the one whose level has no failure, and only it;
    and two that separate the units only together."""
    rng = np.random.default_rng(2)
    n = 60
    Z = rng.normal(size=(n, 3)).round(2)
    Z[:, 1] = rng.integers(0, 2, n)
    x, c = rng.integers(1, 9, n), rng.integers(0, 2, n)
    c[Z[:, 1] == 1] = 1
    e = np.where(c == 1, None, rng.choice(["a", "b"], n))
    for baseline in BASELINES:
        with pytest.raises(NoFiniteMaximumError, match="'coef_1' separate"):
            DiscreteTimeRegression.fit(x, Z, c, baseline=baseline)
        with pytest.raises(NoFiniteMaximumError, match="'coef_1' of cause"):
            DiscreteTimeCompetingRisks.fit(x, Z, e, baseline=baseline)
    c = np.where(Z[:, 0] - Z[:, 2] > 0.2, 0, 1)
    with pytest.raises(NoFiniteMaximumError, match="'coef_0', 'coef_2'"):
        DiscreteTimeRegression.fit(
            np.ones(n), Z[:, [0, 1, 2]] * [1, 0.1, 1], c
        )


def test_a_covariate_constant_on_each_count_is_aliased():
    """With a free baseline a covariate that is one number among the units
    at risk on each count is the baseline's own, though it varies over the
    counts. It came back as an estimate with a standard error of 1e8."""
    with pytest.warns(UserWarning, match="Covariate column.s. 0 of Z cannot"):
        m = DiscreteTimeRegression.fit(
            [2, 2, 2, 5, 5, 5],
            [1, 1, 1, 0, 0, 0],
            [0, 1, 0, 0, 1, 0],
            tl=[0, 0, 0, 2, 2, 2],
        )
    assert np.isnan(m.beta[0]) and m.maximum == "verified"
    np.testing.assert_allclose(m.hf([2, 5], [[1], [0]]), [2 / 3, 2 / 3])


@pytest.mark.parametrize("baseline", ["constant", "log"])
def test_every_unit_failed_on_its_first_count(baseline):
    with pytest.raises(NoFiniteMaximumError, match="first"):
        DiscreteTimeRegression.fit([1, 1, 1], baseline=baseline)


def test_what_a_fit_reached_is_kept():
    """The word and the gap, by ``fit`` and from a dictionary."""
    from surpyval import from_dict

    x, z = [1, 2, 2, 3, 4, 4, 1, 3], [0, 1, 0, 1, 0, 1, 1, 0]
    e = ["a", "b", "a", None, "b", "a", "b", None]
    for m in (
        DiscreteTimeRegression.fit(x, z, [0, 0, 1, 0, 1, 1, 0, 1]),
        DiscreteTimeCompetingRisks.fit(x, z, e, baseline="constant"),
    ):
        back = from_dict(m.to_dict())
        assert m.maximum == back.maximum == "verified"
        assert 0 <= m.maximum_gap < 1e-15
        assert back.maximum_gap == pytest.approx(m.maximum_gap, abs=1e-15)


@pytest.mark.parametrize("name", ["c", "n", "tl"])
def test_a_column_that_is_not_numbers_is_named(name):
    with pytest.raises(ValueError, match=name):
        DiscreteTimeRegression.fit([1, 2, 3], **{name: ["a", "b", "c"]})
