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


@pytest.mark.parametrize("n", [100, 2000])
def test_a_copy_in_other_units_in_single_precision(n):
    # (each reading rounded to a single, so that the copy is one to 1e-7)
    i = np.arange(n)
    celsius = (20 + 4 * np.sin(i * 1.7)).astype("f4")
    scaled = np.float32(1.8) * celsius + np.float32(32)
    Z = np.column_stack([celsius, scaled.astype("f4")])
    assert _aliased(Z) == [1]
    u = ((i * 0.6180339887498949) % 1) * 0.998 + 0.001
    life = 10 * (-np.log(u)) ** (1 / 1.5)
    x = np.round(life * np.exp(-0.05 * (celsius.astype(float) - 20) / 1.5), 3)
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = sp.LogNormalAFT.fit(x, Z)
    assert np.isnan(model.params[-1])
    assert abs(model.params[-2]) < 0.1


@pytest.mark.parametrize("step", [0.5, 0.25])
@pytest.mark.parametrize("window", [3, 5, 10])
def test_the_square_of_a_year_in_parts_is_exact(step, window):
    # (in halves both columns fit in singles, and neither was rounded to one)
    rng = np.random.default_rng([20261226, window])
    year = 2000 + step * rng.integers(0, int(window / step), 400)
    Z = np.column_stack([year, year**2])
    assert step < 0.5 or np.all(Z == Z.astype(np.float32))
    assert _aliased(Z) == [] == _aliased_exactly(Z)


@pytest.mark.parametrize(
    "level, half, per", [(293, 0.5, 128), (100, 0.5, 32), (2, 0.1, 64)]
)
def test_the_square_of_a_reading_on_a_binary_grid_is_exact(level, half, per):
    # (kelvin from a sensor, a price, a drawing's inches)
    rng = np.random.default_rng([20261228, level])
    steps = rng.integers(-int(half * per), int(half * per) + 1, 400)
    reading = level + steps / per
    Z = np.column_stack([reading, reading**2])
    assert _aliased(Z) == [] == _aliased_exactly(Z)


@pytest.mark.parametrize("spread", [0.003, 0.02])
def test_strata_at_very_different_levels(spread):
    # The spread over all the data is far more than that within the strata,
    # which is all that the fit sees
    group = np.arange(200) % 3
    level = np.array([10.0, 30.0, 80.0])[group]
    for seed in range(20):
        rng = np.random.default_rng([7, seed])
        celsius = level + spread * 28 * rng.normal(size=200)
        Z = np.column_stack([celsius, 1.8 * celsius + 32])
        x = 10 * rng.weibull(1.5, 200)
        with pytest.warns(UserWarning, match="cannot be estimated"):
            model = sp.CoxPH.fit(x, Z, strata=group)
        assert np.isnan(model.beta).tolist() == [False, True]


@pytest.mark.parametrize("seed", [41, 58, 102, 126])
def test_a_treatment_is_not_blamed_for_the_years_before_it(seed):
    # A year, its square and its cube over 11 years are at the limit of what
    # the fit can solve with: any column after them can take it below. (Within
    # 4% of it, where rounding moves them by 3%: the cube itself is kept or
    # not as the processor has it.)
    rng = np.random.default_rng([12, 11, seed])
    n = int(rng.choice([100, 400, 2000]))
    year = float(rng.integers(1950, 2015)) + rng.integers(0, 11, n)
    treated, age = rng.integers(0, 2, n), rng.normal(50, 10, n)
    Z = np.column_stack([year, year**2, year**3, treated, age])
    assert set(_aliased(Z)) <= {2}
    # A copy of either is a copy all the same
    copies = _aliased(np.column_stack([Z, 3 - treated, 2 * age]))
    assert set(copies) & {3, 4, 5, 6} == {5, 6}
