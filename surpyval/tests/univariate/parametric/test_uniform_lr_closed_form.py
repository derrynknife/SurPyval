"""The ``Uniform``'s likelihood-ratio bounds on exact data, computed from its
region, against a grid of that region.

The likelihood of ``n`` exact times is ``(b - a) ** -n`` for ``a`` up to the
least and ``b`` from the greatest, so the region is a triangle in ``(a, b)``.
The reference below takes no corner and no formula of the package's: it is
the extreme of the function over a grid of the triangle, laid again and again
around its best point.
"""

import numpy as np
import pytest
from scipy.stats import norm

import surpyval as sp
from surpyval.tests._helpers import no_warnings
from surpyval.univariate.parametric._likelihood_ratio import (
    ParametricSearches,
)

LEVELS = [0.2, 0.05, 0.01]
SIDES = {"two-sided": (-1, 1), "lower": (-1,), "upper": (1,)}
FUNCTIONS = ("sf", "ff", "Hf", "hf", "df")

_rng = np.random.default_rng(20261222)
DATA = {
    "two times": (np.array([1.0, 4.0]), None),
    "12 times": (_rng.uniform(2, 9, 12), None),
    "counts": (_rng.uniform(2, 9, 6), np.arange(1, 7)),
    "either side of 0": (_rng.uniform(-3, 5, 200), None),
    # a range that is small beside the times, and one that is small
    # altogether: the search left the ends open on both, with a warning
    "far from 0": (1e4 + _rng.uniform(0, 1, 30), None),
    "in millionths": (1e-6 * _rng.uniform(0, 1, 20), None),
}


def _value(what, at, a, b):
    """What is bounded, at each ``(a, b)`` of a grid."""
    if what in ("a", "b"):
        return a if what == "a" else b
    if what in ("mean", "qf"):
        return a + (0.5 if what == "mean" else at) * (b - a)
    inside = (at >= a) & (at <= b)
    if what == "df":
        return np.where(inside, 1 / (b - a), 0.0)
    left = np.maximum(b - at, 0.0)
    if what == "hf":
        with np.errstate(divide="ignore"):
            return np.where(at < a, 0.0, 1 / left)
    F = np.clip((at - a) / (b - a), 0, 1)
    S = np.clip(left / (b - a), 0, 1)
    if what == "Hf":
        with np.errstate(divide="ignore"):
            return np.where(F < 0.5, -np.log1p(-F), -np.log(S))
    return S if what == "sf" else F


def _extreme(what, at, lo, hi, reach, sign):
    """The extreme on the side ``sign`` over ``a = lo - u``, ``b = hi + v``,
    ``u, v >= 0`` and ``u + v <= reach``."""
    centre, half, best = (reach / 2, reach / 2), reach / 2, -np.inf
    for _ in range(14):
        step = half * np.linspace(-1, 1, 61)
        u, v = np.meshgrid(*(np.clip(c + step, 0, reach) for c in centre))
        within = u + v <= reach * (1 + 1e-15)
        grid = np.where(
            within, sign * _value(what, at, lo - u, hi + v), -np.inf
        )
        k = np.unravel_index(np.argmax(grid), grid.shape)
        if grid[k] > best:
            best, centre = grid[k], (u[k], v[k])
        half /= 6
    return sign * best


def _reach(x, n, alpha_ci, bound):
    tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci
    size = x.size if n is None else n.sum()
    return np.ptp(x) * np.expm1(norm.isf(tail) ** 2 / (2 * size))


def _over_the_grid(what, ats, x, n, alpha_ci, bound):
    reach = _reach(x, n, alpha_ci, bound)
    out = [
        [_extreme(what, at, x.min(), x.max(), reach, s) for s in SIDES[bound]]
        for at in ats
    ]
    return np.array(out) if bound == "two-sided" else np.ravel(out)


@pytest.fixture
def no_search(monkeypatch):
    """The search fails the test if it is asked."""

    def asked(*args, **kwargs):
        raise AssertionError("the search was asked")

    for name in ("_param_cb_lr", "_cb_lr", "_summary_cb_lr"):
        monkeypatch.setattr(ParametricSearches, name, asked)


@pytest.mark.parametrize("bound", SIDES)
@pytest.mark.parametrize("alpha_ci", LEVELS)
@pytest.mark.parametrize("name", DATA)
def test_the_bounds_are_the_extremes_over_a_grid(
    no_search, name, alpha_ci, bound
):
    x, n = DATA[name]
    model = sp.Uniform.fit(x, n=n)
    lo, hi, width = x.min(), x.max(), np.ptp(x)
    reach = _reach(x, n, alpha_ci, bound)
    ask = {"alpha_ci": alpha_ci, "bound": bound, "method": "lr"}

    def check(got, what, ats=(None,)):
        want = _over_the_grid(what, ats, x, n, alpha_ci, bound)
        np.testing.assert_allclose(
            np.reshape(got, want.shape), want, rtol=1e-9, err_msg=what
        )

    # among the data, past each end inside the region, and past the region
    t = np.concatenate(
        [
            lo + width * np.array([0, 0.01, 0.5, 0.999, 1]),
            lo - reach * np.array([0.1, 0.6, 3]),
            hi + reach * np.array([0.1, 0.6, 3]),
        ]
    )
    t[4] = hi
    for on in FUNCTIONS:
        check(no_warnings(model.cb, t, on=on, **ask), on, t)
    p = np.array([0.001, 0.1, 0.5, 0.999])
    check(no_warnings(model.quantile_cb, p, **ask), "qf", p)
    check(no_warnings(model.mean_cb, **ask), "mean")
    for end in ("a", "b"):
        check(no_warnings(model.param_cb, end, **ask), end)


@pytest.mark.parametrize(
    "how",
    [{"tl": -1e3, "tr": 1e3}, {"tr": 1e3}, {"fixed": {"a": 0.0}}],
    ids=["truncated", "truncated above", "an end fixed"],
)
def test_the_search_answers_where_the_formula_does_not_hold(monkeypatch, how):
    x = DATA["12 times"][0]
    model = sp.Uniform.fit(x, **how)
    asked = []
    for name in ("_param_cb_lr", "_cb_lr", "_summary_cb_lr"):
        search = getattr(ParametricSearches, name)

        def spy(self, *args, _name=name, _search=search, **kwargs):
            asked.append(_name)
            return _search(self, *args, **kwargs)

        monkeypatch.setattr(ParametricSearches, name, spy)
    a_or_b = [e for e in ("a", "b") if e not in how.get("fixed", {})]
    ends = model.param_cb(a_or_b[-1], bound="upper", method="lr")
    band = model.cb([4.0, 6.0], method="lr")
    quantile = model.quantile_cb(0.3, method="lr")
    mean = model.mean_cb(method="lr")
    searched = {"_param_cb_lr", "_cb_lr", "_summary_cb_lr"}
    if "fixed" in how:
        # (the other end has a formula of its own, _lr_other_end_fixed)
        assert set(asked) == searched - {"_param_cb_lr"}
    else:
        assert set(asked) == searched
        # a window this wide leaves the region the triangle it is without
        # one, so the search and the formula are to give the same bounds
        exact = sp.Uniform.fit(x)
        for got, want in (
            (ends, exact.param_cb("b", bound="upper", method="lr")),
            (band, exact.cb([4.0, 6.0], method="lr")),
            (quantile, exact.quantile_cb(0.3, method="lr")),
            (mean, exact.mean_cb(method="lr")),
        ):
            np.testing.assert_allclose(got, want, rtol=1e-6)


def test_a_level_that_rounds_to_1_has_its_bound():
    # 1 - 1e-17 is 1 in double precision, and the critical value was
    # infinite. (The numbers are from 340 digits.)
    model = sp.Uniform.fit(DATA["12 times"][0])
    for alpha_ci, want in (
        (1e-16, -96.03570147614913),
        (1e-17, -117.7514069761356),
        (1e-30, -1480.9678177884882),
    ):
        got = model.param_cb("a", alpha_ci, method="lr")[0]
        np.testing.assert_allclose(got, want, rtol=1e-13)


def test_a_level_too_near_1_to_be_told_from_it_is_searched():
    # half of the smallest number there is is 0, and the critical value
    # infinite
    model = sp.Uniform.fit(DATA["12 times"][0])
    assert model.dist._lr_triangle(model, np.inf) is None
    assert model.param_cb("a", 5e-324, method="lr")[0] == -np.inf


def test_at_one_half_a_one_sided_bound_is_the_estimate(no_search):
    # and above it, the other side's at the level that is left
    x = DATA["12 times"][0]
    model = sp.Uniform.fit(x)
    t = [x.min(), 4.0, x.max()]
    for bound, other in (("lower", "upper"), ("upper", "lower")):
        half = {"alpha_ci": 0.5, "bound": bound, "method": "lr"}
        for on in FUNCTIONS:
            np.testing.assert_allclose(
                model.cb(t, on=on, **half), getattr(model, on)(t), rtol=1e-14
            )
        for end in ("a", "b"):
            assert model.param_cb(end, **half) == getattr(model, end)
        assert model.mean_cb(**half) == model.mean()
        with pytest.warns(UserWarning, match="significance level"):
            above = model.cb(t, alpha_ci=0.7, bound=bound, method="lr")
        left = model.cb(t, alpha_ci=0.3, bound=other, method="lr")
        np.testing.assert_allclose(above, left, rtol=1e-12)


def test_shapes_names_and_missing_times(no_search):
    x = DATA["12 times"][0]
    model = sp.Uniform.fit(x)
    assert model.param_cb("a", method="lr").shape == (2,)
    assert model.param_cb("a", bound="lower", method="lr").shape == (1,)
    assert model.cb(5.0, method="lr").shape == (2,)
    assert np.ndim(model.cb(5.0, bound="lower", method="lr")) == 0
    assert model.cb([[4.0, 5.0], [6.0, 7.0]], method="lr").shape == (2, 2, 2)
    assert model.quantile_cb([0.1, 0.2, 0.3], method="lr").shape == (3, 2)
    assert np.ndim(model.mean_cb(bound="upper", method="lr")) == 0
    for alias, on in (("R", "sf"), ("F", "ff")):
        np.testing.assert_array_equal(
            model.cb([4.0], on=alias, method="lr"),
            model.cb([4.0], on=on, method="lr"),
        )
    for on in FUNCTIONS:
        band = no_warnings(model.cb, [np.nan, 4.0], on=on, method="lr")
        assert np.isnan(band[0]).all() and np.isfinite(band[1]).all()


def test_what_is_not_a_bound_is_refused_as_before():
    model = sp.Uniform.fit(DATA["12 times"][0])
    for on in ("mean", "qf", "param", "mrl"):
        with pytest.raises(ValueError, match="on"):
            model.cb(4.0, on=on, method="lr")
    with pytest.raises(ValueError, match="bound"):
        model.param_cb("a", bound="both", method="lr")
    with pytest.raises(ValueError, match="gamma"):
        model.param_cb("gamma", method="lr")


def test_a_restored_model_gives_the_same_bounds(no_search):
    model = sp.Uniform.fit(DATA["counts"][0], n=DATA["counts"][1])
    again = type(model).from_dict(model.to_dict(with_data=True))
    np.testing.assert_array_equal(
        again.cb([4.0, 9.5], method="lr"), model.cb([4.0, 9.5], method="lr")
    )
