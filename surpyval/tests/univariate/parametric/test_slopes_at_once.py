"""The likelihood-ratio searches' slopes by differences, worked out at once
(``_likelihood_ratio.ahead``): what the likelihood gives at many parameter
vectors together, the points and the differences taken, and the bounds are
those of one likelihood after the other, to the bit."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval._likelihood_ratio.ahead import (
    SlopesAtOnce,
    central_gradient_at_once,
    three_point_steps,
)
from surpyval._likelihood_ratio.search import central_gradient
from surpyval.univariate.parametric import _likelihood_ratio as lr


def hexes(values):
    return [float(v).hex() for v in np.ravel(values)]


def draws(dist, rng):
    """Parameters inside their bounds, near 1 or far from it, and times
    inside the support."""
    size, spread = int(rng.integers(2, 16)), rng.choice([0.1, 1.0, 4.0])
    away = np.exp(spread * rng.normal(size=(size, len(dist.bounds))))
    for j, (low, high) in enumerate(dist.bounds):
        if low is None:
            away[:, j] *= rng.choice([-1, 1], size)
        elif high is None:
            away[:, j] += low
        else:
            away[:, j] = low + (high - low) / (1 + away[:, j])
    low, high = dist.support
    n = int(rng.choice([1, 2, 3, 7, 8, 9, 30, 200]))
    x = np.exp(rng.choice([0.5, 3.0]) * rng.normal(size=n))
    if np.isfinite(high):
        x = low + (high - low) / (1 + x)
    elif np.isfinite(low):
        x = low + x
    else:
        x *= rng.choice([-1, 1], n)
    return away, x


@pytest.mark.parametrize("name", sorted(lr._MANY_AT_ONCE))
def test_many_parameters_together_give_what_each_gives_alone(name):
    dist = getattr(sp, name)
    assert lr.gives_many_at_once(dist)
    rng = np.random.default_rng(20261228)
    for _ in range(40):
        thetas, x = draws(dist, rng)
        n = rng.integers(1, 4, x.size)
        lean = ((x, n), (x[::-1], n), (x[::2], n[::2]), None, None, (), None)
        with np.errstate(all="ignore"):
            many = lr._lean_neg_ll_many(dist, lean, thetas)
            alone = [lr._lean_neg_ll(dist, lean, theta) for theta in thetas]
            assert hexes(many) == hexes(alone)
            for fn in ("sf", "ff", "df", "hf"):
                f = lr._unguarded(dist, fn)
                together = f(dist, x[:1], *thetas.T[:, :, None])[:, 0]
                each = [f(dist, x[:1], *theta)[0] for theta in thetas]
                assert hexes(together) == hexes(each), fn


def test_a_parameter_of_whole_quarters_is_asked_for_alone():
    # (numpy squares a time for the exponent 2 alone)
    thetas = np.array([[10.0, 2.1], [10.1, 2.0], [10.1, 0.5], [10.1, 2.1]])
    assert lr._exponent_apart(thetas).tolist() == [True, True, True, False]
    searches = sp.Weibull.fit([3.0, 5.0, 8.0, 12.0])._lr_searches()
    found = searches._lr_problem().neg_ll_many(thetas)
    assert found[:3] == [None, None, None]
    assert found[3].hex() == searches._lr_raw_neg_ll(thetas[3]).hex()


def test_a_family_made_from_one_of_the_packages_own_is_asked_one_by_one():
    class Mine(type(sp.Weibull)):
        pass

    mine = Mine.__new__(Mine)
    mine.__dict__.update(sp.Weibull.__dict__)
    assert not lr.gives_many_at_once(mine)
    assert lr.gives_many_at_once(sp.Weibull)


BOXES = [
    None,
    [(None, None), (0.0, None), (None, 1.0)],
    # (at a bound, less than a step from one, and between two close ones)
    [(0.3, None), (None, 0.7 + 1e-7), (-0.2 - 1e-7, -0.2 + 3e-7)],
    [(0.3 - 2e-6, 0.3 + 5e-6), (0.7 - 9e-6, 0.7), (-0.2, -0.2 + 1e-6)],
]


@pytest.mark.parametrize("box", BOXES)
def test_the_points_of_a_slope_are_scipys(box):
    at = np.array([0.3, 0.7, -0.2])
    asked = []

    def f(z):
        asked.append(z.copy())
        return float(np.sum((z - 3.0) ** 2))

    minimize(
        f,
        at,
        method="L-BFGS-B",
        jac="3-point",
        bounds=box,
        options={"maxiter": 0},
    )
    steps, _ = three_point_steps(asked[0], box)
    theirs = np.array(asked[1 : 1 + 2 * len(at)])
    ours = np.tile(asked[0], (2 * len(at), 1))
    for j, (first, second) in enumerate(steps):
        ours[2 * j, j], ours[2 * j + 1, j] = first, second
    assert ours.tobytes() == theirs.tobytes()


def valley(z):
    x, y, w = z
    out = 100 * (y - x**2) ** 2 + (1 - x) ** 2 + (w - x) ** 4
    return float(out) if x > -1.5 else np.inf


@pytest.mark.parametrize("box", BOXES)
@pytest.mark.parametrize("start", [(0.3, 0.7, -0.2), (-1.2, 1.0, 40.0)])
def test_a_search_takes_the_same_path(box, start):
    def values(z, steps):
        near = np.empty_like(steps)
        for (j, k), step in np.ndenumerate(steps):
            moved = z.copy()
            moved[j] = step
            near[j, k] = valley(moved)
        return valley(z), near

    options = {"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000}
    at_once = SlopesAtOnce(values, box, 3)
    ours, theirs = [], []
    for fun, jac, path, more in (
        (at_once.objective, at_once.gradient, ours, at_once.maxfun),
        (valley, "3-point", theirs, 15000),
    ):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(
                fun,
                np.array(start),
                method="L-BFGS-B",
                jac=jac,
                bounds=box,
                callback=lambda z, path=path: path.append(hexes(z)),
                options={**options, "maxfun": more},
            )
        path.append(hexes([*res.x, res.fun, *res.jac, res.nit]))
    assert ours == theirs


def test_central_slopes_are_the_same():
    at = np.array([0.3, -170.0, 0.0])
    asked = []

    def many(points):
        asked.extend(points)
        return np.array([valley(p) for p in points])

    alone = []

    def one(point):
        alone.append(point)
        return valley(point)

    for step in (1e-6, 1e-8):
        together = central_gradient_at_once(many, at, step)
        assert hexes(together) == hexes(central_gradient(one, at, step))
    assert hexes(asked) == hexes(alone)


@pytest.mark.parametrize(
    "name, params",
    [("ExpoWeibull", (10.0, 1.5, 0.8)), ("Gamma", (2.0, 0.2))],
)
def test_the_bounds_are_those_of_one_after_the_other(
    name, params, monkeypatch
):
    dist = getattr(sp, name)
    u = np.random.default_rng(0).random(40)
    x, c = np.sort(dist.qf(u, *params)), (np.arange(40) % 3 == 0).astype(int)
    problem = lr.ParametricProblem
    plain = problem.neg_ll_many
    asked = []

    def counted(self, thetas):
        asked.append(len(thetas))
        return plain(self, thetas)

    def bounds():
        model = dist.fit(x, c)
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            found = [
                model.param_cb(dist.parameter_names[0], method="lr"),
                model.cb([x[5]], on="sf", method="lr"),
                model.cb([x[20]], on="hf", method="lr"),
            ]
        return [hexes(v) for v in found], [str(w.message) for w in told]

    monkeypatch.setattr(problem, "neg_ll_many", counted)
    together = bounds()
    # (a search over every parameter's slope: two points for each)
    assert max(asked) == 2 * len(params)
    asked.clear()
    monkeypatch.setattr(problem, "gives_many", lambda self: False)
    monkeypatch.setattr(problem, "functions_many", lambda self, names: None)
    assert bounds() == together
    assert not asked


def test_a_search_within_a_budget_counts_each_likelihood():
    model = sp.Weibull.fit([3.0, 5.0, 8.0, 12.0])
    searches = lr.InsideSearches(model, None)
    thetas = np.array([[7.1, 1.9], [7.2, 1.9], [7.3, 1.9]])
    plain = searches._lr_neg_ll_many(thetas)
    counted = []
    token = lr.ON_STEP.set(lambda: counted.append(1))
    try:
        assert hexes(searches._lr_neg_ll_many(thetas)) == hexes(plain)
    finally:
        lr.ON_STEP.reset(token)
    assert len(counted) == len(thetas)
