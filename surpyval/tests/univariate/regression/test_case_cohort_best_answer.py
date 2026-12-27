"""A case-cohort fit that compares the cases with the subcohort alone
(Self-Prentice's, Borgan I's and the variance of Prentice's): one case can
gain what another loses, and the sum over the cases decides whether there is
a best answer (:mod:`.._case_cohort_exists`)."""

import warnings
from math import atan2, gcd

import numpy as np
import pytest

from surpyval import CoxPH
from surpyval.univariate.regression.proportional_hazards import (
    _case_cohort_exists as exists,
)
from surpyval.univariate.regression.proportional_hazards import case_cohort
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: The first five the subcohort. Each case less the highest of the subcohort
#: at risk: 0, 0, -2, 0, 1 and 1, which is 0 together.
X = np.array([4, 7, 2, 8, 1, 6, 3, 5])
ONE = np.array([0, 2, 2, 2, 0, 2, 3, 3])
C = np.array([1, 1, 0, 0, 0, 0, 0, 0])
SUB = np.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=bool)


def fit(x, Z, sub, c, method, **keywords):
    if method == "borgan-i":
        keywords["sampling_strata"] = np.zeros(len(x), dtype=int)
        return CoxPH.fit_case_cohort(
            x, Z, sub, {0: 60}, c=c, **keywords, method=method
        )
    return CoxPH.fit_case_cohort(x, Z, sub, 60, c=c, method=method, **keywords)


@pytest.mark.parametrize("method", ["self-prentice", "borgan-i"])
def test_what_one_case_gains_another_loses(method):
    """A fit of 18.6 with a standard error of 48 million was "not proven",
    and nothing was said."""
    with pytest.raises(NoFiniteMaximumError, match="infinity") as said:
        fit(X, ONE, SUB, C, method)
    assert "out of its own risk set" in str(said.value)
    assert "method='barlow'" in str(said.value)
    with pytest.raises(NoFiniteMaximumError, match="-infinity"):
        fit(X, -ONE, SUB, C, method)
    # One case a little lower, and there is a best answer
    lower = ONE - 0.05 * (X == 6)
    assert fit(X, lower, SUB, C, method).maximum == "verified"


def test_prentice_has_an_estimate_and_no_standard_error():
    """Its variance is taken where there is nothing."""
    with pytest.warns(UserWarning, match="no standard error"):
        model = fit(X, ONE, SUB, C, "prentice")
    assert model.maximum == "verified"
    assert model.params == pytest.approx([0.46710874], abs=1e-6)
    assert np.isnan(model.standard_errors()).all()


def test_a_combination_in_decimals():
    """Neither column does it alone, and the sum is 0 only of the decimals
    as written."""
    other = np.array([0.7, 0.1, 0.4, 0.9, 0.2, 0.3, 0.6, 0.5])
    Z = np.column_stack([0.1 * ONE + 0.3 * other, other])
    for method in ("self-prentice", "borgan-i"):
        with pytest.raises(NoFiniteMaximumError, match="together") as said:
            fit(X, np.round(Z, 6), SUB, C, method)
        assert "1 : -0.3" in str(said.value)


def test_a_sum_of_0_that_moves_nothing_is_no_run_off():
    """The second covariate is one number in the subcohort, and what one
    case is above it another is below: the likelihood does not move with it.
    There is a best answer of the first, and none is refused for having
    none: the second cannot be told, which is another refusal."""
    flat = 1.0 * (X == 6) - 1.0 * (X == 3)
    first = ONE - 0.05 * (X == 6)
    for Z in (flat, np.column_stack([first, flat])):
        with pytest.raises(ValueError, match="singular") as said:
            fit(X, Z, SUB, C, "self-prentice")
        assert not isinstance(said.value, NoFiniteMaximumError)
    # (with a sum above 0 it is a run-off)
    with pytest.raises(NoFiniteMaximumError):
        fit(X, flat + (X == 5), SUB, C, "self-prentice")


def sample(s, p):
    """A few units with whole-number covariates; a third of the samples have
    late entries and half have ties."""
    r = np.random.default_rng([1403, s])
    n = int(r.integers(6, 13))
    x = r.permutation(n) + 1.0
    if s % 2 == 0:
        x = r.integers(1, 7, n) * 1.0
    Z = r.integers(0, int(r.integers(2, 6)), (n, p))
    c = (r.random(n) < 0.4).astype(int)
    c[0] = 0
    sub = (r.random(n) < 0.6) | (c == 1)
    tl = np.zeros(n)
    if s % 3 == 0:
        tl = np.where(r.random(n) < 0.3, np.floor((x - 1) * r.random(n)), 0)
    last = np.argmax(x)
    sub[last], tl[last] = True, 0
    return x, Z, c, sub, tl


def directions(Z, risk):
    """Every direction on which two units compared with one case are level,
    those at right angles, and one between each two neighbours."""
    if Z.shape[1] == 1:
        return [np.array([1]), np.array([-1])]
    found = {(1, 0), (-1, 0), (0, 1), (0, -1)}
    for rows in risk:
        for i in rows:
            for j in rows:
                a, b = (int(value) for value in Z[i] - Z[j])
                if a or b:
                    g = gcd(a, b)
                    a, b = a // g, b // g
                    found |= {(-b, a), (b, -a), (a, b), (-a, -b)}
    found = sorted(found, key=lambda d: atan2(d[1], d[0]))
    between = [
        (p[0] + q[0], p[1] + q[1])
        for p, q in zip(found, found[1:] + found[:1])
    ]
    return [np.array(d) for d in found + between if any(d)]


@pytest.mark.parametrize("columns", [1, 2])
def test_exactly_the_samples_without_a_best_answer_are_refused(columns):
    """Against every direction that matters, in whole numbers."""
    none, single = 0, 0
    for s in range(150):
        x, Z, c, sub, tl = sample(s, columns)
        cases = np.flatnonzero(c == 0)
        risk = [np.flatnonzero(sub & (tl < x[i]) & (x >= x[i])) for i in cases]
        if not all(rows.size for rows in risk):
            continue
        rises = moves_none = False
        for d in directions(Z, risk):
            v = Z @ d
            short = [int(v[i] - v[rows].max()) for i, rows in zip(cases, risk)]
            level = all(np.ptp(v[rows]) == 0 for rows in risk)
            rises |= sum(short) > 0 or (sum(short) == 0 and not level)
            moves_none |= sum(short) == 0 and level
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if rises:
                none += 1
                for method in ("self-prentice", "borgan-i"):
                    with pytest.raises(NoFiniteMaximumError):
                        fit(x, Z, sub, c, method, tl=tl)
                try:
                    model = fit(x, Z, sub, c, "prentice", tl=tl)
                except ValueError:
                    continue
                assert np.isnan(model.standard_errors()).all(), s
            elif not moves_none:
                single += 1
                model = fit(x, Z, sub, c, "self-prentice", tl=tl)
                assert model.maximum == "verified", s
                assert np.isfinite(model.standard_errors()).all(), s
    assert none > 20 and single > 50


def test_the_data_are_asked_only_where_the_fit_is_not_proven(monkeypatch):
    """The ceiling of a proven fit says already that there is a best
    answer."""

    def asked(rows):
        raise AssertionError("asked")

    monkeypatch.setattr(case_cohort, "runoff_of_the_sum", asked)
    lower = ONE - 0.05 * (X == 6)
    assert fit(X, lower, SUB, C, "self-prentice").maximum == "verified"
    monkeypatch.undo()
    rows = {
        "x": np.r_[X[C == 0], X[SUB]],
        "tl": np.zeros(11),
        "Z": np.r_[lower[C == 0], lower[SUB]][:, None],
        "w": np.ones(11),
        "rho": np.r_[np.zeros(6), np.ones(5)],
    }
    assert exists.runoff_of_the_sum(rows) is None
