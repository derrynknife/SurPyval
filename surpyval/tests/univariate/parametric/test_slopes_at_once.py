"""The likelihood-ratio searches' slopes by differences, worked out at once
(``_likelihood_ratio.ahead``): what the likelihood gives at many parameter
vectors together, the points and the differences taken, and the bounds are
those of one likelihood after the other, to the bit."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval._likelihood_ratio import ahead, engine
from surpyval._likelihood_ratio.ahead import (
    SlopesAtOnce,
    central_gradient_at_once,
    three_point_steps,
)
from surpyval._likelihood_ratio.search import central_gradient
from surpyval.univariate.parametric import _at_many as many_at
from surpyval.univariate.parametric import _likelihood_ratio as lr
from surpyval.univariate.parametric import (
    _likelihood_ratio_extended as extended,
)


def hexes(values):
    return [float(v).hex() for v in np.ravel(values)]


NAMES = ("log_df", "log_sf", "log_ff", "sf", "ff", "df", "hf", "Hf")


def draws(dist, rng):
    """Parameter vectors near one that is near 1 or far from it, and times
    inside the support."""
    k, (low, high) = len(dist.bounds), dist.support
    base = np.exp(rng.choice([0.1, 1, 3, 10, 60]) * rng.normal(size=k))
    for j, (least, most) in enumerate(dist.bounds):
        if least is None:
            base[j] *= rng.choice([-1, 1])
        elif most is not None:
            base[j] = least + (most - least) / (1 + base[j])
    size, spread = int(rng.integers(2, 14)), rng.choice([1e-8, 6e-6, 0.01, 1])
    thetas = base * np.exp(spread * rng.normal(size=(size, k)))
    n = int(rng.choice([1, 2, 3, 7, 8, 9, 30, 64]))
    x = np.exp(rng.choice([0.5, 3.0]) * rng.normal(size=n))
    if np.isfinite(high):
        x = low + (high - low) / (1 + x)
    elif np.isfinite(low):
        x = low + x * rng.choice([1.0, abs(base[0])])
    else:
        x *= rng.choice([-1, 1], n)
    return thetas, x[(x > low) & (x < high) & np.isfinite(x)]


@pytest.mark.parametrize("name", sorted(many_at.MANY_AT_ONCE))
def test_many_parameters_together_give_what_each_gives_alone(name):
    dist = getattr(sp, name)
    assert many_at.gives_many_at_once(dist)
    rng = np.random.default_rng(20261228)
    fns = [many_at.unguarded(dist, fn) for fn in NAMES]
    asked = 0
    for _ in range(120):
        thetas, x = draws(dist, rng)
        if not x.size:
            continue
        columns = tuple(thetas.T[:, :, None])
        for fn, f in zip(NAMES, fns):
            with np.errstate(all="ignore"):
                (many,), known = many_at.at_many(dist, (fn,), x, columns)
                asked += known.sum()
                for i in np.flatnonzero(known):
                    alone = hexes(f(dist, x, *thetas[i]))
                    assert hexes(many[i]) == alone, (fn, thetas[i])
    assert asked > 1000


def test_what_would_differ_is_asked_for_alone():
    def known(dist, fn, x, *thetas):
        columns = tuple(np.array(thetas, dtype=float).T[:, :, None])
        return many_at.at_many(dist, (fn,), np.array(x), columns)[1].tolist()

    # (numpy squares a time for the exponent 2 alone; the square of a scale
    # of 1e-160 is no double; a Weibull's 1e-20 - 1 is -1)
    odd = [(10.1, 2.0), (1e-160, 2.1), (10.1, 1e-20), (10.1, 2.1)]
    alone = [False, False, False, True]
    assert known(sp.Weibull, "log_sf", [3.0, 5.0], *odd) == alone
    # (series and fractions taken until every number has converged)
    shapes = [(99.1, 0.31), (100.1, 0.31)]
    assert known(sp.Gamma, "log_sf", [3.0, 95.0], *shapes) == [True, False]
    assert known(sp.Gamma, "hf", [3.0, 95.0], *shapes) == [True, False]
    assert known(sp.Gamma, "hf", [3.0, 99.0], *shapes) == [False, False]


def test_a_vector_asked_for_alone_leaves_the_others_as_they_are():
    searches = sp.Weibull.fit([3.0, 5.0, 8.0, 12.0])._lr_searches()
    thetas = np.array([[1e-160, 2.1], [10.1, 2.0], [10.1, 2.1]])
    found = searches._lr_problem().neg_ll_many(thetas)
    assert found[:2] == [None, None]
    each = [searches._lr_raw_neg_ll(theta) for theta in thetas]
    assert found[2].hex() == each[2].hex()
    assert hexes(searches._lr_neg_ll_many(thetas)) == hexes(
        [searches._lr_neg_ll(theta) for theta in thetas]
    )


def with_more(dist, **kwargs):
    """A fit with an offset or a limited share, or both, to exact, right-
    and left-censored times, the first of them censored."""
    rng = np.random.default_rng(5)
    x = 3.0 + np.sort(10.0 * rng.weibull(1.8, 45))
    c = np.zeros(45, dtype=int)
    c[::4], c[7::9] = 1, -1
    if "lfp" in kwargs:
        x[4::4] = 40.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(x, c, **kwargs)


@pytest.mark.parametrize("name", ["Weibull", "Gamma", "LogNormal"])
@pytest.mark.parametrize(
    "kwargs",
    [{"offset": True}, {"lfp": True}, {"offset": True, "lfp": True}],
    ids=["offset", "lfp", "both"],
)
def test_an_offset_and_a_limited_share_as_well(name, kwargs):
    searches = with_more(getattr(sp, name), **kwargs)._lr_extended()
    problem = searches._lr_problem()
    assert problem.gives_many()
    rng = np.random.default_rng(20261228)
    best = np.asarray(searches.params, dtype=float)
    given = 0
    for spread in (1e-6, 0.05, 1.0, 5.0):
        away = spread * rng.normal(size=(80, best.size))
        thetas = best * np.exp(away)
        if searches._p_idx is not None:
            share = thetas[:, searches._p_idx]
            thetas[:, searches._p_idx] = np.minimum(share, 1.0)
        for i in range(0, 80, 8):
            found = problem.neg_ll_many(thetas[i : i + 8])
            for theta, value in zip(thetas[i : i + 8], found):
                if value is not None:
                    given += 1
                    with np.errstate(all="ignore"):
                        alone = problem.full_neg_ll(theta)
                    assert value.hex() == alone.hex(), theta
    assert given >= 160


def test_a_family_made_from_one_of_the_packages_own_is_asked_one_by_one():
    class Mine(type(sp.Weibull)):
        pass

    mine = Mine.__new__(Mine)
    mine.__dict__.update(sp.Weibull.__dict__)
    assert not many_at.gives_many_at_once(mine)
    assert many_at.gives_many_at_once(sp.Weibull)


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


@pytest.mark.parametrize("most", [20, 21, 22, 60, 200])
def test_a_search_stops_after_as_many_likelihoods(most, monkeypatch):
    # (SciPy counts those of its own slopes, seven a point here)
    asked = []

    def values(z, steps):
        asked.append(1 + steps.size)
        near = np.empty_like(steps)
        for (j, k), step in np.ndenumerate(steps):
            moved = z.copy()
            moved[j] = step
            near[j, k] = valley(moved)
        return valley(z), near

    monkeypatch.setattr(ahead, "_MAXFUN", most)
    at_once = SlopesAtOnce(values, None, 3)
    start = np.array([-1.2, 1.0, 40.0])
    ours = minimize(
        at_once.objective,
        start,
        method="L-BFGS-B",
        jac=at_once.gradient,
        options={"maxfun": at_once.maxfun},
    )
    theirs = minimize(
        valley,
        start,
        method="L-BFGS-B",
        jac="3-point",
        options={"maxfun": most},
    )
    assert hexes(ours.x) == hexes(theirs.x)
    assert sum(asked) == theirs.nfev
    assert not theirs.success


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


@pytest.mark.parametrize(
    "name, kwargs",
    [("LogNormal", {"offset": True}), ("Weibull", {"lfp": True})],
    ids=["offset", "lfp"],
)
def test_so_are_those_with_an_offset_or_a_limited_share(
    name, kwargs, monkeypatch
):
    # (two whose bounds are searched for: beside an offset, those on the
    # hazard are, whatever the data)
    dist = getattr(sp, name)

    def bounds():
        model = with_more(dist, **kwargs)
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            found = [
                model.param_cb(dist.parameter_names[1], method="lr"),
                model.cb([8.0], on="hf", method="lr"),
            ]
        return [hexes(v) for v in found], [str(w.message) for w in told]

    asked = []
    plain = extended.ExtendedProblem.neg_ll_many

    def counted(self, thetas):
        found = plain(self, thetas)
        asked.append(sum(v is not None for v in found))
        return found

    monkeypatch.setattr(extended.ExtendedProblem, "neg_ll_many", counted)
    together = bounds()
    assert sum(asked) > 100
    monkeypatch.setattr(
        extended.ExtendedProblem, "gives_many", lambda self: False
    )
    assert bounds() == together


def test_a_likelihood_above_the_fits_is_refused_together_as_it_is_alone():
    searches = sp.Weibull.fit([3.0, 5.0, 8.0, 12.0])._lr_searches()
    thetas = np.array([[7.1, 1.9], [7.2, 1.9], [np.nan, 1.9], [7.3, 1.9]])
    kept, _ = searches._lr_nll_kept()
    kept[thetas[1].tobytes()] = searches._lr_reference_nll() - 1.0
    found = searches._lr_neg_ll_many(thetas)
    assert np.isnan(found).tolist() == [False, True, True, False]
    assert hexes(found) == hexes([searches._lr_neg_ll(t) for t in thetas])
    # (without the vector that is not finite none is asked for alone)
    found = searches._lr_neg_ll_many(thetas[[0, 1, 3]])
    assert np.isnan(found).tolist() == [False, True, False]


def test_a_search_that_counts_its_looks_counts_each_likelihood():
    searches = sp.Weibull.fit([3.0, 5.0, 8.0, 12.0])._lr_searches()
    # (far from the estimate, where each look is counted)
    thetas = np.array([[7e40, 1.9], [7.1e40, 1.9], [7.2e40, 1.9]])
    plain = searches._lr_neg_ll_many(thetas)
    left = searches.__dict__["_lr_looks_left"] = [10, 10]
    assert hexes(searches._lr_neg_ll_many(thetas)) == hexes(plain)
    assert left == [7, 10]


def test_a_search_that_meets_no_likelihood_goes_on_as_it_did(monkeypatch):
    # (a likelihood of 0 past a wall beside the minimum: L-BFGS-B stops at
    # it and the derivative-free search goes on)
    problem = lr.ParametricProblem
    lean, many = problem.lean_neg_ll, problem.neg_ll_many

    def wall(theta):
        return theta[1] < 2.6

    def walled(self, data, theta):
        return np.inf if wall(theta) else lean(self, data, theta)

    def walled_many(self, thetas):
        found = many(self, thetas)
        return [np.inf if wall(t) else v for t, v in zip(thetas, found)]

    went_on = []
    plain = engine.minimize

    def counted(*args, **kwargs):
        went_on.append(kwargs.get("method"))
        return plain(*args, **kwargs)

    monkeypatch.setattr(problem, "lean_neg_ll", walled)
    monkeypatch.setattr(problem, "neg_ll_many", walled_many)
    monkeypatch.setattr(engine, "minimize", counted)

    def profile():
        searches = sp.Weibull.fit([6.0, 7.0, 8.0, 9.5])._lr_searches()
        went_on.clear()
        found = searches._profile_neg_ll(0, 5.0)
        return float(found).hex(), list(went_on)

    together = profile()
    assert together[1] == ["L-BFGS-B", "Nelder-Mead"]
    monkeypatch.setattr(problem, "gives_many", lambda self: False)
    assert profile() == together
