"""A least-squares fit is the best over all of its sum of squares' valleys
(``fitters._least_squares_starts``).

On few points the sum has more than one, and a fit ended in the one that
its start was in, mostly in silence: 2 to 5 fits in 100 of 3 to 15 units.
The judge is a dense grid over the family, which knows nothing of the fit.
"""

import warnings

import numpy as np
import pytest
from scipy import special

import surpyval as sp
from surpyval.univariate.nonparametric.fleming_harrington import (
    fleming_harrington,
)
from surpyval.univariate.parametric.fitters import (
    Gradient,
    _least_squares_starts,
    identity,
    mse,
)
from surpyval.utils import xcnt_to_xrd


def _points(x, c):
    x, r, d = xcnt_to_xrd(np.asarray(x, dtype=float), np.asarray(c))
    return x, 1 - fleming_harrington(r, d)


def _fit(dist, x, c=None, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(x, c=c, how="MSE", **options)


def _first_valley(dist, x, c=None, **options):
    """The fit without the looks for a lower valley."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mse, "deeper_start", lambda *args: None)
        patch.setattr(mse, "least_squares_ceiling", lambda *args: None)
        return _fit(dist, x, c, **options)


#: The chance of failure by ``z = b (y - m)``, and whether ``y`` is a log
_CHANCE = {
    "Weibull": (lambda z: -np.expm1(-np.exp(z)), True),
    "LogNormal": (special.ndtr, True),
    "LogLogistic": (special.expit, True),
    "Normal": (special.ndtr, False),
    "Gumbel": (lambda z: -np.expm1(-np.exp(z)), False),
    "GumbelLEV": (lambda z: np.exp(-np.exp(-z)), False),
}


def _least_on_a_grid(family, x, chances):
    """The lowest sum of squares of 60,000 laws of ``family``."""
    chance, logs = _CHANCE[family]
    y = np.log(x) if logs else x
    wide = np.ptp(y)
    b = np.geomspace(0.05, 200, 200)[:, None, None] / wide
    m = y.min() - 4 / b + (wide + 8 / b) * np.linspace(0, 1, 300)[:, None]
    with np.errstate(all="ignore"):
        squares = np.sum((chance(b * (y - m)) - chances) ** 2, axis=2)
    return float(np.nanmin(squares))


@pytest.mark.parametrize("family", sorted(_CHANCE))
def test_no_law_of_a_dense_grid_is_below_the_fit(family):
    dist = getattr(sp, family)
    rng = np.random.default_rng(20270113)
    for _ in range(60):
        size = int(rng.integers(3, 16))
        x = np.round(8 * rng.weibull(1.6, size) + 0.1, 1)
        c = (rng.random(size) < 0.3).astype(int)
        if np.unique(x[c == 0]).size < 2:
            continue
        least = _least_on_a_grid(family, *_points(x, c))
        squares = _fit(dist, x, c).res.fun
        assert squares <= least + 1e-7, (x, c)
        assert squares <= _first_valley(dist, x, c).res.fun, (x, c)


@pytest.mark.parametrize(
    "family, x, c, options, first, squares, params",
    [
        ("Gumbel", [3, 4, 5, 19], None, {}, 0.07289, 0.01624, [4.853, 1.416]),
        (
            "Gamma",
            [1, 3, 20, 22, 25],
            [0, 1, 0, 0, 0],
            {},
            0.08359,
            0.06578,
            [35.21, 1.682],
        ),
        # Hazard that falls: a share of the units never fails
        (
            "Gompertz",
            [8, 8, 9, 9, 26],
            [0, 0, 0, 0, 1],
            {},
            0.07679,
            0.05532,
            [-0.0856, 0.1279],
        ),
        # One parameter can have two valleys
        ("Rayleigh", [5, 5, 23, 29], None, {}, 0.15056, 0.13006, [4.6295]),
        (
            "Poisson",
            [2, 3, 5, 6, 22, 24, 28],
            [1, 0, 1, 0, 0, 0, 0],
            {},
            0.33067,
            0.16375,
            [22.209],
        ),
        # Three
        (
            "GeneralizedGamma",
            [1, 3, 20, 22, 25],
            [0, 1, 0, 0, 0],
            {},
            0.07444,
            0.06572,
            None,
        ),
        # One held at a value
        (
            "Gumbel",
            [2, 4, 8, 18],
            None,
            dict(fixed={"sigma": 1.0}),
            0.24099,
            0.15011,
            [4.441, 1.0],
        ),
        # An offset
        (
            "LogNormal",
            [3, 4, 5, 19],
            None,
            dict(offset=True),
            0.01550,
            0.00597,
            [0.2996, 1.968],
        ),
    ],
)
def test_a_lower_valley_is_found(
    family, x, c, options, first, squares, params
):
    dist = getattr(sp, family)
    before = _first_valley(dist, x, c, **options)
    model = _fit(dist, x, c, **options)
    assert before.res.fun == pytest.approx(first, abs=2e-5)
    assert model.res.fun == pytest.approx(squares, abs=2e-5)
    if params is not None:
        assert model.params == pytest.approx(params, rel=2e-3)


def test_a_weibull_with_an_offset_has_no_poor_valley_to_leave():
    """Every offset, scale and shape is looked at: the search for a lower
    valley is not needed for the lower one."""
    first = _first_valley(sp.Weibull, [3, 4, 5, 19], None, offset=True)
    model = _fit(sp.Weibull, [3, 4, 5, 19], None, offset=True)
    assert model.maximum_check().status == "proven"
    for one in (first, model):
        assert one.res.fun == pytest.approx(0.00732, abs=2e-5)
        assert one.params == pytest.approx([2.585, 0.4472], rel=2e-3)


def test_an_ordinary_fit_is_not_touched():
    x = sp.Weibull.random(40, 50.0, 2.0, random_state=1)
    for dist in (sp.Weibull, sp.LogNormal, sp.Gamma, sp.Normal):
        assert _fit(dist, x).params.tolist() == (
            _first_valley(dist, x).params.tolist()
        )


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_the_valley_does_not_depend_on_the_unit(unit):
    x = np.array([3.0, 4.0, 5.0, 19.0])
    model = _fit(sp.Gumbel, x * unit)
    assert model.params / unit == pytest.approx([4.8527, 1.4159], rel=1e-3)


def test_the_valley_does_not_depend_on_where_the_ages_lie():
    # Nanoseconds since 1970, where doubles are 256 apart
    now, unit = 1.7e18, 256e6
    model = _fit(sp.Gumbel, now + unit * np.array([3.0, 4.0, 5.0, 19.0]))
    assert (model.mu - now) / unit == pytest.approx(4.8527, rel=1e-3)
    assert model.sigma / unit == pytest.approx(1.4159, rel=1e-3)


def test_a_parameter_too_small_to_hold_is_not_a_law():
    # A Gamma of rate 5e-324 seemed to have no failure by 0.12, where the
    # product of the two rounded to 0, and the least sum, 0.0528
    x, c = [0.12, 1.04, 1.52, 12.9], [1, 0, 0, 1]
    model = _fit(sp.Gamma, x, c)
    assert model.res.fun == pytest.approx(0.0799234, abs=1e-6)
    assert model.params == pytest.approx([0.294598, 0.0129947], rel=1e-3)


@pytest.mark.parametrize(
    "family, params",
    [
        ("Weibull", (4.0, 1.7)),
        ("LogNormal", (1.0, 0.6)),
        ("Gamma", (2.0, 0.4)),
        ("Gompertz", (0.1, 0.1)),
        ("Exponential", (0.3,)),
        ("Rayleigh", (4.0,)),
    ],
)
@pytest.mark.parametrize("gamma", [0.5, 1.5, 3.0])
def test_the_slope_with_an_offset_above_a_running_unit(family, params, gamma):
    # Its chance of failure is 0. The search was given the slope, and an
    # Exponential's the value, of the formula carried on below 0
    x = np.array([1.0, 2.0, 4.5, 6.0, 9.0])
    chances = np.array([0.0, 0.0, 0.3, 0.5, 0.8])
    dist = getattr(sp, family)

    def squares(at):
        ages = x - at[0]
        ff = np.where(ages > 0, dist.ff(np.maximum(ages, 1e-9), *at[1:]), 0.0)
        return float(np.sum((ff - chances) ** 2))

    at = np.array([gamma, *params])
    args = (dist, x, chances, identity, identity, True)
    value, slope = Gradient(mse.mse_fun).value_and_grad(at, *args)
    assert value == pytest.approx(squares(at), abs=1e-12)
    steps = 1e-6 * np.eye(at.size)
    differences = [(squares(at + h) - squares(at - h)) / 2e-6 for h in steps]
    assert slope == pytest.approx(differences, abs=1e-6)


def test_an_offset_above_a_running_unit():
    # F is 0, 1 - exp(-1/2) and 1 - exp(-3/2): it fits exactly, from 3
    model = _fit(sp.Exponential, [2, 4, 6], [1, 0, 0], offset=True)
    assert model.res.fun < 1e-12
    assert model.gamma == pytest.approx(3.0, abs=1e-5)
    assert model.params == pytest.approx([0.5], abs=1e-5)


@pytest.mark.parametrize(
    "family, x, options, limit, advice",
    [
        ("LogNormal", [4, 9, 10, 11], dict(offset=True), "Normal", "Normal"),
        ("Gamma", [4, 9, 10, 11], dict(offset=True), "Normal", "Normal"),
        (
            "InverseGaussian",
            [4, 9, 10, 11],
            dict(offset=True),
            "Normal",
            "Normal",
        ),
        (
            "BirnbaumSaunders",
            [4, 9, 10, 11],
            dict(offset=True),
            "Normal",
            "Normal",
        ),
        ("Gompertz", [4, 9, 10, 11], dict(offset=True), "Gumbel", "Gumbel"),
        (
            "Weibull",
            [3, 4, 7, 8, 9, 11],
            dict(offset=True),
            "Gumbel",
            "Gumbel",
        ),
        (
            "LogLogistic",
            [3, 4, 7, 8, 9, 11],
            dict(offset=True),
            "Logistic",
            "Logistic",
        ),
        (
            "ExpoWeibull",
            [2, 3, 3.5, 4, 6, 15],
            {},
            "GumbelLEV",
            "GumbelLEV to the logs",
        ),
    ],
)
def test_a_family_that_turns_into_another_warns(
    family, x, options, limit, advice
):
    dist = getattr(sp, family)
    x = np.array(x, dtype=float)
    says = f"it is a {limit} |log of the age is a {limit} "
    with pytest.warns(UserWarning, match=says) as caught:
        model = dist.fit(x, how="MSE", **options)
    assert f"fit surpyval.{advice}" in str(caught[0].message)
    # The limit's own fit is no higher (by the margin of the fit's check: a
    # Gompertz comes within 1e-12 of its limit)
    y = np.log(x) if family == "ExpoWeibull" else x
    own = _fit(getattr(sp, limit), y).res.fun
    assert own <= model.res.fun * (1 + 1e-9)
    quoted = _least_squares_starts.limit_family(
        dist, bool(options), *_points(x, np.zeros(x.size, dtype=int))
    )
    assert quoted[0] == pytest.approx(own, rel=1e-6)


def test_an_offset_fit_below_its_limit_is_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit([3, 4, 5, 19], how="MSE", offset=True)
    assert model.gamma == pytest.approx(2.888, abs=1e-3)


@pytest.mark.parametrize(
    "dist, x, options",
    [
        # Fewer points than parameters: no system of theirs is regular
        (sp.ExpoWeibull, [3.0, 8.0], dict(fixed={"mu": 2.0})),
        (sp.Weibull, [3.0, 8.0], {}),
        (sp.Weibull, [3.0, 3.0, 3.0], dict(fixed={"beta": 2.0})),
        (sp.Weibull, [3.0, 5.0, 8.0], dict(offset=True)),
    ],
)
def test_the_look_never_ends_a_fit(dist, x, options):
    model = _fit(dist, x, **options)
    before = _first_valley(dist, x, **options)
    assert np.isfinite(model.params).all()
    assert model.res.fun <= before.res.fun


def test_a_distribution_whose_laws_are_not_known_keeps_its_fit():
    from autograd import numpy as anp

    custom = sp.CustomDistribution(
        "Weibull",
        lambda x, a, b: anp.power(x / a, b),
        ["a", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    model = _fit(custom, [1, 3, 20, 22, 25], [0, 1, 0, 0, 0])
    assert np.isfinite(model.params).all()


def test_many_points_are_thinned_for_the_look():
    x = sp.Weibull.random(1500, 50.0, 2.0, random_state=3)
    model = _fit(sp.Weibull, x)
    points = _points(np.sort(x), np.zeros(x.size, dtype=int))
    seen = []
    real = _least_squares_starts._down

    def down(chance, ff, *args):
        seen.append(ff.size)
        return real(chance, ff, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_least_squares_starts, "_down", down)
        again = _fit(sp.Weibull, x)
    assert seen == [200]
    assert again.params.tolist() == model.params.tolist()
    # From a higher sum than the valley's, it finds the valley all the same
    start = _least_squares_starts.deeper_start(model, *points, [9.0, 9.0], 9.0)
    assert start == pytest.approx(model.params, rel=0.02)
