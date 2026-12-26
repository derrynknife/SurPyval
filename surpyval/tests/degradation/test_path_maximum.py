"""Whether a unit's readings have a best path and the path fitted is it
(``degradation/_path_proof.py``), against searches of their own."""

import numpy as np
import pytest

import surpyval.degradation as dg
from surpyval.degradation._path_proof import (
    _Curve,
    path_answer,
    paths_of,
    population_exists,
)

_CURVED = {
    "ExponentialPath": lambda x: 2 * np.exp(0.3 * x),
    "PowerPath": lambda x: 2 * x**0.7,
    "MichaelisMentenPath": lambda x: 5 * x / (3 + x),
    "OffsetExponentialPath": lambda x: 1 + 0.5 * np.exp(0.3 * x),
}


def _least(name, x, y, c):
    """The sum of squares of the best path with each ``c``, by a linear
    least squares of its own."""
    out = []
    for each in c:
        if name == "ExponentialPath":
            columns = [np.exp(each * (x - x.max()))]
        elif name == "PowerPath":
            columns = [(x / x.max()) ** each]
        elif name == "MichaelisMentenPath":
            columns = [x / (1 + x / np.exp(each))]
        else:
            columns = [np.ones_like(x), np.expm1(each * (x - x.max()))]
        design = np.column_stack(columns)
        theta = np.linalg.lstsq(design, y, rcond=None)[0]
        out.append(np.sum((y - design @ theta) ** 2))
    return np.array(out)


@pytest.mark.parametrize("name", list(_CURVED))
def test_the_path_found_is_the_best(name):
    model = getattr(dg, name)
    rng = np.random.default_rng(1)
    x = np.array([0.5, 1.0, 2.0, 3.0, 4.5, 7.0, 8.0])
    for noise in (1e-4, 0.01, 0.1):
        for _ in range(4):
            y = _CURVED[name](x) * np.exp(rng.normal(0, noise, x.size))
            params = model.fit(x, y)
            found = path_answer(model, x, y, params)
            assert found.exists is True and found.reached, found
            assert 0 <= found.short_by <= 1e-6
            here = np.sum((y - model.path(x, *params)) ** 2)
            others = _least(name, x, y, np.linspace(-6, 6, 1201))
            assert others.min() >= here * np.exp(-2e-6 / x.size)


@pytest.mark.parametrize("name", list(_CURVED))
def test_no_direction_turns_faster_than_is_said(name):
    model = getattr(dg, name)
    rng = np.random.default_rng(2)
    for _ in range(50):
        x = np.sort(rng.uniform(0.1, 10, int(rng.integers(3, 9))))
        curve = _Curve(model, x, rng.normal(size=x.size))
        c = np.sort(rng.normal(scale=3.0 / np.ptp(curve.u), size=400))
        if name == "MichaelisMentenPath":
            c = np.linspace(-6, 6, 400)
        v = curve.directions(c)
        # (a line has no sign)
        turn = np.sign(np.sum(v[1:] * v[:-1], axis=1))
        v = v * np.r_[1.0, np.cumprod(turn)][:, None]
        turned = np.linalg.norm(np.diff(v, axis=0), axis=1)
        # (a chord is shorter than its arc)
        assert np.all(turned <= curve.speed * np.diff(c) + 1e-9)


def test_a_path_that_is_not_the_best_is_not_said_to_be():
    x, y = np.arange(1.0, 7.0), np.array([1.0, 1.4, 1.7, 2.9, 3.6, 5.5])
    a, b = dg.ExponentialPath.fit(x, y)
    found = path_answer(dg.ExponentialPath, x, y, [a, b])
    assert found.reached
    found = path_answer(dg.ExponentialPath, x, y, [a, 1.01 * b])
    # there is one, always, but this is not it
    assert found.exists is True and not found.reached


def test_readings_with_no_best_path():
    # a peak: an offset exponential rises or falls all the way, and tends to
    # a step without reaching it
    x, y = np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 1.0])
    c = np.r_[np.linspace(-20, -0.1, 100), np.linspace(0.1, 20, 100)]
    squares = _least("OffsetExponentialPath", x, y, c)
    assert np.all(squares > 2.0) and squares.min() < 2.0 + 1e-6
    model = dg.OffsetExponentialPath
    found = path_answer(model, x, y, [1.0, 1.0, 5.0])
    assert found.exists is None and not found.reached
    # a line through 0 is the limit of Michaelis-Menten paths
    y = np.array([1.0, 2.1, 3.3])
    squares = _least("MichaelisMentenPath", x, y, np.linspace(-5, 20, 200))
    assert np.all(np.diff(squares) < 0)
    found = path_answer(dg.MichaelisMentenPath, x, y, [1e6, 1e6])
    assert found.exists is None and not found.reached


def test_two_points_and_two_parameters():
    # exactly through both: the only such path, and nothing is nearer
    x, y = [1.0, 4.0], [2.0, 5.0]
    for name in ("LinearPath", "LogarithmicPath", "LloydLipowPath"):
        model = getattr(dg, name)
        found = path_answer(model, x, y, model.fit(x, y))
        assert found.exists and found.unique and found.short_by == 0.0
    for name in ("ExponentialPath", "PowerPath"):
        model = getattr(dg, name)
        found = path_answer(model, x, y, model.fit(x, y))
        assert found.exists and found.short_by <= 1e-6
    # (a quadratic needs a third)
    found = path_answer(dg.QuadraticPath, x, y, [1.0, 1.0, 0.0])
    assert found.exists and found.unique is False


def test_a_spline_without_readings_about_a_knot_is_not_unique():
    path = dg.SplinePath(knots=[4.0, 6.0], boundary=(0.0, 10.0))
    # five times, all before the first knot: the bends are not determined
    x = np.array([0.0, 1.0, 2.0, 3.0, 3.5])
    y = np.array([0.0, 1.0, 1.5, 3.2, 3.0])
    assert path_answer(path, x, y, path.fit(x, y)).unique is False
    x = np.array([0.0, 2.0, 5.0, 7.0, 10.0])
    assert path_answer(path, x, y, path.fit(x, y)).unique is True


def test_the_paths_of_a_fitted_model():
    rng = np.random.default_rng(5)
    x = np.tile(np.arange(1.0, 9.0), 4)
    i = np.repeat(np.arange(4), 8)
    y = np.exp(0.2 * x + 0.1 * i) * np.exp(rng.normal(0, 0.02, x.size))
    for path in ("linear", "exponential"):
        model = dg.DegradationAnalysis.fit(x, y, i, threshold=20.0, path=path)
        found = paths_of(model)
        assert len(found) == 4 and all(a.exists and a.reached for a in found)
    model = dg.DegradationAnalysis.fit(
        x, y, i, threshold=20.0, path="linear", population_method="reml"
    )
    assert population_exists(model) == (True, "")
    s = 10 * np.exp(-3 * np.exp(-0.5 * x)) * np.exp(rng.normal(0, 0.02, 32))
    model = dg.DegradationAnalysis.fit(x, s, i, threshold=9.0, path="gompertz")
    assert paths_of(model)[0].exists is None


def test_a_saturating_path_with_b_below_0_is_not_said_to_be_the_best():
    # through every reading, but rising ever faster to a pole at 5
    x = np.array([1.0, 2.0, 3.0])
    y = -4.0 * x / (-5.0 + x)
    found = path_answer(dg.MichaelisMentenPath, x, y, [-4.0, -5.0])
    assert found.exists is None and not found.reached


def test_a_path_that_falls_can_be_as_good_as_one_that_rises():
    # docs/proofs/degradation_joint.rst, Theorem 14: the same in reverse
    x = np.arange(1.0, 6.0)
    y = np.array([1.0, 0.05, 0.05, 0.05, 1.0])

    def explained(c):
        v = np.exp(c * (x - 3.0))
        return (y @ v) ** 2 / (v @ v)

    up = max(explained(c) for c in np.linspace(0.5, 6.0, 200))
    down = max(explained(c) for c in np.linspace(-6.0, -0.5, 200))
    assert up == pytest.approx(down, rel=1e-12)
    assert up > 1.0 > explained(0.0)


@pytest.mark.parametrize(
    "path, y, exists",
    [
        # on a line through 0, and level: the limits of the path
        (dg.MichaelisMentenPath, [2.0, 4.0, 6.0], None),
        (dg.MichaelisMentenPath, [2.0, 2.0, 2.0], None),
        # on 3 x / (2 + x)
        (dg.MichaelisMentenPath, [1.0, 1.5, 1.8], True),
        (dg.OffsetExponentialPath, [1.0, 2.0, 3.0, 4.0], None),
        # on 1 + 2^(x - 1)
        (dg.OffsetExponentialPath, [2.0, 3.0, 5.0, 9.0], True),
    ],
)
def test_readings_on_a_limit_of_the_path_are_on_no_path(path, y, exists):
    x, y = np.arange(1.0, len(y) + 1), np.array(y)
    assert path_answer(path, x, y, path.fit(x, y)).exists is exists


def test_a_path_of_the_users_own_is_not_judged():
    class Mine(type(dg.LinearPath)):
        """One of the package's, of which nothing else is known."""

    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.1, 2.9, 4.2])
    own = "a path of the user's own"
    found = path_answer(Mine(), x, y, Mine().fit(x, y))
    assert (found.exists, found.why) == (None, own)
    rng = np.random.default_rng(1)
    slopes = np.repeat(rng.normal(1.0, 0.2, 6), 4)
    readings = slopes * np.tile(x, 6) + rng.normal(0, 0.1, 24)
    model = dg.DegradationAnalysis.fit(
        np.tile(x, 6),
        readings,
        np.repeat(range(6), 4),
        threshold=20.0,
        path=Mine(),
        population_method="reml",
    )
    assert population_exists(model) == (None, own)
    assert model.maximum_exists is None


def test_times_that_a_double_cannot_square_are_not_judged():
    x, y = np.array([1e200, 2e200, 3e200, 4e200]), np.array([1.0, 2.0, 2.5, 3])
    with np.errstate(all="ignore"):
        found = path_answer(dg.QuadraticPath, x, y, np.array([1.0, 0.0, 0.0]))
    assert (found.exists, found.why) == (None, "times too large to work with")


def test_the_law_of_the_life_has_no_part_in_the_paths_likelihood():
    from surpyval import Weibull

    class Mine(type(Weibull)):
        """The package's, of which nothing else is known."""

    mine = Mine.__new__(Mine)
    mine.__dict__.update(vars(Weibull))
    rng = np.random.default_rng(1)
    x, i = np.tile([1.0, 2.0, 3.0, 4.0], 6), np.repeat(range(6), 4)
    slopes = np.repeat(rng.normal(1.0, 0.2, 6), 4)
    for law in (Weibull, mine):
        model = dg.DegradationAnalysis.fit(
            x,
            slopes * x + rng.normal(0, 0.1, 24),
            i,
            threshold=20.0,
            path="linear",
            distribution=law,
            population_method="reml",
        )
        assert model.maximum_exists is True
