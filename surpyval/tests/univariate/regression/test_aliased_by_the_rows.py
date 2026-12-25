"""A covariate is aliased where the rows say that it is a combination of the
others, to the last digits of the numbers it is found from, and not where
their squares only look like it: from some 8,000 rows on the cube of a year
was dropped as a combination of the year and its square."""

import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression._aliasing import (
    Rows,
    aliased_columns,
    constant_columns,
)


def _aliased(Z, groups=None):
    """As a fit with an intercept (in each group) asks."""
    Z = np.asarray(Z, dtype=float)
    centred = Z - Z.mean(axis=0)
    if groups is not None:
        for g in np.unique(groups):
            centred[groups == g] = Z[groups == g] - Z[groups == g].mean(axis=0)
    found = aliased_columns(
        centred.T @ centred, Rows(Z, groups), constant_columns(Z, groups)
    )
    return found.tolist()


def _aliased_exactly(Z):
    """The same in fractions, of the numbers as they are."""
    rows = [[Fraction(1), *map(Fraction, row)] for row in Z.tolist()]
    pivots, out = [], []
    for j in range(len(rows[0])):
        at = next(
            (
                i
                for i in range(len(rows))
                if i not in pivots and rows[i][j] != 0
            ),
            None,
        )
        if at is None:
            out.append(j - 1)
            continue
        pivots.append(at)
        for i in range(len(rows)):
            if i not in pivots and rows[i][j] != 0:
                share = rows[i][j] / rows[at][j]
                rows[i] = [a - share * b for a, b in zip(rows[i], rows[at])]
    return out


def _years(n, decimals):
    rng = np.random.default_rng([20261227, n, decimals])
    if decimals:
        return rng.uniform(1990, 2020, n).round(decimals)
    return rng.integers(1990, 2021, n).astype(float)


@pytest.mark.parametrize("decimals", [0, 3])
@pytest.mark.parametrize("n", [100, 1000, 8000, 30_000, 100_000])
def test_the_cube_of_a_year_is_no_combination(n, decimals):
    year = _years(n, decimals)
    Z = np.column_stack([year, year**2, year**3])
    assert _aliased(Z) == []
    # nor beside a combination, which is one at every number of rows
    Z = np.column_stack([Z, 3 * year - 0.5 * year**2])
    assert _aliased(Z) == [3]


@pytest.mark.parametrize("n", [40, 1000, 100_000])
@pytest.mark.parametrize("size", [1e-6, 1.0, 1e6])
def test_a_combination_is_one_at_every_number_of_rows(n, size):
    rng = np.random.default_rng([20261228, n, int(np.log10(size)) + 9])
    # a time in seconds, whose last digit is 2e-7 beside a spread of 1e7
    a = size * (1.7e9 + rng.uniform(0, 3e7, n))
    b, group = rng.normal(size=n), rng.integers(0, 4, n)
    noise = 1 + 1e-16 * rng.normal(size=n)
    for third in (a, 7.3 * a, a * noise, a + b, 5 - 0.1 * a + 1e3 * size * b):
        assert _aliased(np.column_stack([a, b, third])) == [2]
    dummies = np.eye(4)[group]
    assert _aliased(np.column_stack([a, dummies])) == [4]
    assert _aliased(np.column_stack([a, np.full(n, 3.3 * size), b])) == [1]
    # a digit more than rounding is something
    assert _aliased(np.column_stack([a, b, a + 1e-3 * size * b])) == [2]
    assert _aliased(np.column_stack([b, a, b + 1e-6 * group])) == []


def test_small_tables_as_exact_arithmetic_has_them():
    rng = np.random.default_rng(20261229)
    seen = set()
    for _ in range(300):
        n, p = int(rng.integers(3, 9)), int(rng.integers(1, 6))
        Z = rng.integers(0, 4, (n, p)) * 2.0 ** rng.integers(-3, 9, p)
        want = _aliased_exactly(Z)
        assert _aliased(Z) == want
        seen.add(len(want))
    assert {0, 1, 2} <= seen


def test_a_column_that_only_moves_a_stratum_is_aliased_within_strata():
    rng = np.random.default_rng(5)
    stratum, a = rng.integers(0, 3, 20_000), rng.normal(size=20_000)
    Z = np.column_stack([a, a + 10.0 * stratum])
    assert _aliased(Z) == []
    assert _aliased(Z, stratum) == [1]


@pytest.mark.parametrize("fitter", [sp.CoxPH, sp.WeibullPH, sp.WeibullAFT])
def test_the_fits_keep_it(fitter):
    """The fit is that of the year about 2005, whose powers are apart."""
    n = 12_000
    year, rng = _years(n, 0), np.random.default_rng(6)
    u = (year - 2005) / 15
    x = 10 * rng.weibull(1.5, n) * np.exp(0.3 * u - 0.4 * u**3)
    c = (rng.random(n) < 0.2).astype(int)
    kwargs = {} if fitter is sp.CoxPH else {"center": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        about = fitter.fit(x, np.column_stack([u, u**2, u**3]), c=c, **kwargs)
        Z = np.column_stack([year, year**2, year**3])
        try:
            raw = fitter.fit(x, Z, c=c, **kwargs)
        except ValueError as refusal:
            # (the baseline at a year of 0 is past what a number can be)
            assert fitter is sp.CoxPH and "at Z = 0" in str(refusal)
            return
    assert raw.aliased is None or len(raw.aliased) == 0
    assert raw.neg_ll() == pytest.approx(about.neg_ll(), abs=1e-3)
    cubed = raw.params[-1] * 15**3
    assert cubed == pytest.approx(about.params[-1], rel=1e-2)
