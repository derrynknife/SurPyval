"""The ceiling along the one curve of a truncated regression
(``surpyval.univariate.regression._curve_ceiling``)."""

import warnings
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import _curve_ceiling as sample
from surpyval.univariate.regression import _curve_ceiling as ceiling
from surpyval.univariate.regression._covering import (
    _in_cells,
    _log_linear,
    _Share,
    maximum_of,
)
from surpyval.univariate.regression._every_peak import climb_of
from surpyval.utils.theorems import is_read

INF = np.inf
MODELS = [sp.WeibullPH, sp.WeibullAFT, sp.GumbelPH]


def fitted(model, seed, units, covariates, ends=False):
    """A fit to rows of every sort that entered late, on numbers for
    covariates or (``ends``, with windows that end) on groups."""
    rng = np.random.default_rng([seed, 88])
    if ends:
        group = np.arange(units) % (covariates + 1)
        Z = (group[:, None] == np.arange(1, covariates + 1)).astype(float)
    else:
        Z = np.round(rng.normal(size=(units, covariates)), 1)
    x = 10 * np.exp(
        0.3 * Z.sum(axis=1) + 0.5 * np.log(rng.exponential(size=units))
    )
    late = rng.random(units) < 0.7
    shut = ends & (rng.random(units) < 0.5)
    tl = np.where(late, x * rng.uniform(0.3, 0.95, units), -INF)
    tr = np.where(shut, x * rng.uniform(1.05, 3.0, units), INF)
    c = rng.choice([0, 1, -1, 2], units, p=[0.55, 0.25, 0.1, 0.1])
    low = np.where(late, (x + tl) / 2, 0.6 * x)
    high = np.where(shut, (x + np.where(shut, tr, x)) / 2, 1.4 * x)
    rows = [
        [a, b] if k == 2 else b if k == -1 else y
        for y, a, b, k in zip(x, low, high, c)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(rows, Z=Z, c=c, tl=tl, tr=tr)


def climb(model):
    return climb_of(model.kind, model, _log_linear(model))[0]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ends", [False, True])
def test_no_member_is_above_a_strip(model, ends):
    along = climb(fitted(model, 1, 24, 2, ends))
    found = ceiling._ceilings(along)
    near, k = next(iter(along.first.items()))
    edges = near * np.exp(np.array([-0.6, -0.3, -0.1, 0.0, 0.02, 0.1, 0.4]))
    tops = found.strips(edges[:-1], edges[1:])
    rng = np.random.default_rng([2, 88])
    for lo, hi, top in zip(edges[:-1], edges[1:], tops):
        b = np.linspace(lo, hi, 9)
        assert np.all(along(along.curve, b).value <= top)
        # members about the best, and the best itself close to the ceiling
        for one in b.tolist():
            at = along.best[one]
            for far in (1e-3, 0.1, 1.0):
                other = at + far * rng.normal(size=len(at))
                assert ceiling._value_at(along, one, other) <= top
    assert tops[3] - ceiling._value_at(along, near, k) < 0.05


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ends", [False, True])
def test_no_member_is_above_an_end(model, ends):
    along = climb(fitted(model, 3, 24, 2, ends))
    found = ceiling._ceilings(along)
    b = np.geomspace(1e-9, 1e-2, 15)
    most = np.max(along(along.curve, b).value)
    assert most <= found.below(1e-2)
    for B in (50.0, 400.0):
        b = np.geomspace(B, 30 * B, 15)
        assert np.max(along(along.curve, b).value) <= found.above(B)
    assert np.isfinite(found.above(400.0))


@pytest.mark.parametrize(
    "model, units, covariates, ends",
    [
        (sp.WeibullPH, 60, 5, False),
        (sp.WeibullAFT, 100, 10, False),
        (sp.GumbelPH, 60, 4, False),
        (sp.WeibullPH, 60, 4, True),
    ],
)
def test_many_covariates_are_proven(model, units, covariates, ends):
    fit = fitted(model, 2, units, covariates, ends)
    found = maximum_of(fit)
    assert found.exists and found.verified and found.gap <= 1e-6
    said = fit.maximum_check()
    assert said.status == "proven" and said.maximum_exists
    name = ceiling._BY_GROUP if ends else ceiling._BY_STEPS
    assert said.theorem == (name if is_read(name) else "")


@pytest.mark.parametrize("seed", range(6))
def test_it_agrees_with_the_cells(seed):
    fit = fitted(MODELS[seed % 3], seed, 18, 1, seed > 2)
    terms = _log_linear(fit)
    found = ceiling.ceiling_above(fit.kind, fit, terms)
    cells = _in_cells(fit, terms, _Share(0.0, 0.0), 1e6)
    assert found.gap <= 1e-6 and found.exists
    assert cells.exists and cells.verified


def test_a_fit_that_is_not_the_highest():
    fit = fitted(sp.WeibullPH, 2, 60, 5)
    terms = _log_linear(fit)
    lower = terms._replace(b=1.02 * terms.b)
    found = ceiling.ceiling_above(fit.kind, fit, lower)
    assert found.gap is None and not found.exists
    # what is named instead is the fit that was moved
    np.testing.assert_allclose(found.params, fit.params, rtol=1e-3)
    assert found.value == pytest.approx(-fit.neg_ll(), abs=1e-6)
    assert found.value > found.level


def test_what_no_rule_misses_by_less_than():
    along = climb(fitted(sp.WeibullPH, 4, 30, 3))
    curve, X = along.curve, along.X
    missed = ceiling.missed_by(along)
    assert missed == pytest.approx(along._missed(), abs=1e-6)
    begins, ends = curve.start > curve.opens, curve.end < curve.closes
    rng = np.random.default_rng([5, 88])
    ages = np.where(curve.exact, curve.start, 0.0)
    near = np.linalg.lstsq(X[curve.exact], ages[curve.exact], rcond=None)[0]
    for far in np.geomspace(1e-3, 1.0, 40):
        rule = X @ (near + far * rng.normal(size=X.shape[1]))
        by = max(
            np.max((curve.start - rule)[begins]),
            np.max((rule - curve.end)[ends]),
        )
        assert by >= missed


def test_the_shares_that_cancel():
    cancel = ceiling._that_cancel
    # three on a line, exactly: the middle one is a third of the way
    rows = np.array([[-1.0, -0.0], [1.0, 1.0], [-1.0, -3.0]])
    assert cancel(rows) == [2, 3, 1]
    assert cancel(rows * 0.1) is None or all(
        isinstance(v, Fraction) for v in cancel(rows * 0.1)
    )
    # none, and more than one choice
    assert cancel(np.array([[1.0, 0.0], [1.0, 1.0]])) is None
    assert cancel(np.array([[1.0], [-1.0], [1.0]])) is None


def test_a_group_with_no_best_rate_has_no_best_answer_shown():
    # the last group has only units that lived: its rate goes to 0
    fit = fitted(sp.WeibullPH, 2, 30, 1, True)
    group = climb(fit).groups[0]
    assert ceiling._has_a_best_rate(group)
    none = np.zeros(len(group.n), dtype=bool)
    lived = group._replace(exact=none, end=group.closes)
    assert not ceiling._has_a_best_rate(lived)


def test_what_it_does_not_look_at():
    # a normal law, and windows that end with numbers for covariates
    fit = fitted(sp.LogNormalAFT, 2, 30, 2)
    found = ceiling.ceiling_above(fit.kind, fit, _log_linear(fit))
    assert found.gap is None and "law" in found.why
    fit = fitted(sp.WeibullPH, 2, 30, 1, True)
    along = climb(fit)
    along.by_group = False
    assert "windows" in ceiling.prove(along).why
    # no unit of work
    along = climb(fitted(sp.WeibullPH, 2, 30, 2))
    assert "ran out" in ceiling.prove(along, most=10).why


def test_it_is_not_said_where_numpy_is_less_exact(monkeypatch):
    monkeypatch.setattr(ceiling, "trusted", lambda: False)
    along = climb(fitted(sp.WeibullPH, 2, 30, 2))
    assert ceiling.prove(along).gap is None
    assert sample.trusted is not ceiling.trusted


def test_what_one_group_gains_another_loses():
    # (the ceiling of a sum is not the sum of the ceilings)
    along = climb(fitted(sp.WeibullPH, 2, 60, 4, True))
    sides = [sample.side_of(one) for one in along.groups]
    near = next(iter(along.first))
    lo, hi = np.array([0.99 * near]), np.array([1.01 * near])
    whole = sample.over_strips(sides, lo, hi)
    parts = sum(sample.over_strips(one, lo, hi) for one in sides)
    most = np.max(along(along.curve, np.linspace(lo[0], hi[0], 9)).value)
    most -= along.curve.density
    assert most <= whole[0] < parts[0]
    assert whole[0] - most < 0.1 * (parts[0] - most)
    assert ceiling.prove(along).work < 100 * 60


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ends", [False, True])
def test_a_fit_proves_itself_where_that_is_quick(model, ends):
    fit = fitted(model, 2, 40, 2, ends)
    name = ceiling._BY_GROUP if ends else ceiling._BY_STEPS
    # (once somebody has read what it rests on)
    if is_read(name) and is_read(ceiling._BY_STEPS):
        assert fit.maximum == "verified" and fit.maximum_exists
        assert fit.maximum_gap <= 1e-6
    else:
        assert fit.maximum == "not proven" and fit.maximum_gap is None


def test_a_fit_of_many_rows_is_left_to_the_check(monkeypatch):
    fit = fitted(sp.WeibullPH, 2, 30, 1)
    asked = []
    monkeypatch.setattr(ceiling, "climb_of", lambda *args: asked.append(1))
    ask = (fit.kind, fit.model, fit.data, fit.params, [], fit.neg_ll())
    monkeypatch.setattr(ceiling, "_WORK_AT_FIT", 29 * ceiling._LEAST_STRIPS)
    assert ceiling.gap_at_a_fit(*ask) is None and not asked
