"""The likelihood-ratio bounds of ``cb_tvc`` of truncated regressions whose
region is looked at in coordinates in which it is straight
(``regression/_linear_region.py``, #2043): along covariates that change in
steps an end is taken from there, and along others a bound that is short says
so.

A path that does not change has the bounds of ``cb``, which are checked on
their own (``test_linear_region.py``); the ends of the others here were worked
out by a search of the region on a likelihood written separately.
"""

import warnings

import numpy as np
import pytest
from mpmath import mp
from scipy.special import ndtr

import surpyval as sp
from surpyval.tests.univariate.regression.test_linear_region import (
    _SERVED,
    _drawn,
    _every_kind_of_row,
    _narrow_windows,
)
from surpyval.univariate.regression import _likelihood_ratio as lr
from surpyval.univariate.regression._linear_region import (
    _FALLS_FROM,
    LinearRegion,
    Steps,
    _Path,
    _rise,
    _Threshold,
)


def _fitted(name):
    """A model of every kind of row, its search and its region."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(**_every_kind_of_row())
        search = lr.lr_search(model, reported=False)
    return model, search, LinearRegion.of(search)


def _held_path(model, search, region, t, given):
    """The survival at ``t`` along three steps, two of them one after the
    other to the same covariates, as the region holds it."""
    Z = np.array([[0.4, 0.3], [-0.5, 0.9], [-0.5, 0.9], [1.2, 0.1]])
    start = -np.inf if model._tvc_real_line() else 0.0
    xl = np.array([start, 3.0, 4.0, 6.0])
    H = float(np.ravel(model.Hf_tvc(t, Z, xl, start=given))[0])
    steps, exact = model._tvc_steps(np.array([t]), Z, xl, given, search.center)
    assert exact
    time = float(region.f.time(np.array([t]))[0])
    return region.path(time, region.steps(t, *steps, given), "ff"), H


@pytest.mark.parametrize("name", " ".join(_SERVED).split())
@pytest.mark.parametrize(
    "t, given", [(2.0, None), (7.5, None), (7.5, 1.0), (7.5, 3.5)]
)
def test_a_survival_along_steps_is_the_models(name, t, given):
    model, search, region = _fitted(name)
    held, H = _held_path(model, search, region, t, given)
    assert region.f.cumulative(held.hat) == pytest.approx(H, rel=1e-10)
    assert held.deviance(held.hat, held.x_hat[None]) == pytest.approx(
        0, abs=1e-9
    )


@pytest.mark.parametrize("name", " ".join(_SERVED).split())
@pytest.mark.parametrize("given", [None, 1.0])
def test_a_survival_along_steps_is_held_at_a_value(name, given):
    # In each of its coordinates, those of a threshold included
    model, search, region = _fitted(name)
    path, _ = _held_path(model, search, region, 7.5, given)
    assert isinstance(path, _Path)
    rng, found = np.random.default_rng(5), 0
    for held in path.charts:
        for v in path.hat + np.array([-3.0, -0.5, 0.5, 3.0]):
            x = path.x_hat + rng.normal(size=(10, len(path.x_hat)))
            if isinstance(held, _Threshold):
                x[:, 0] = rng.normal(0, 2, 10)
            s0, L0, lam, g = held.place(v, x)
            W = region.f.scale.back(L0 - g @ held.z0)
            W = W + np.exp(lam) * (path.time - s0)
            some = np.isfinite(W) & np.isfinite(lam)
            level = path.level_at(W[some], lam[some], g[some])
            assert level == pytest.approx(v, rel=1e-6, abs=1e-6)
            found += np.sum(some)
    assert found >= 20


#: The log of the survival of each standard law, and of its odds of failure,
#: at 100 digits
_SURVIVAL = {
    "sev": lambda w: -mp.exp(w),
    "logistic": lambda w: -mp.log1p(mp.exp(w)),
    "normal": lambda w: (
        mp.log1p(-mp.ncdf(w)) if w < 0 else mp.log(mp.ncdf(-w))
    ),
}


def _hazard_at_100_digits(kind, law, W, ways):
    """The log of the cumulative hazard over the steps from ``W + start`` to
    ``W + end`` on the ``law``, from the formulas: ``ways`` has the start, the
    end, how far apart they are and the coefficients' share for each."""

    def log_survival(w, u):
        if w == -mp.inf:
            return mp.mpf(0)
        out = _SURVIVAL[law](w)
        if kind != "PO":
            return mp.exp(u) * out
        return -mp.log1p(mp.exp(u) * mp.expm1(-out))

    total = mp.mpf(0)
    for start, end, long, u in ways:
        never = start == -np.inf
        a = -mp.inf if never else mp.mpf(W) + mp.mpf(start)
        b = mp.mpf(W) + mp.mpf(end) if never else a + mp.mpf(long)
        total += log_survival(a, mp.mpf(u)) - log_survival(b, mp.mpf(u))
    return float(mp.log(total))


@pytest.mark.parametrize("name", " ".join(_SERVED).split())
def test_a_hazard_along_steps_keeps_its_digits(name):
    # With next to no slope, a hazard over a step is far less than its level
    # at either end; with a steep one, the place is far out, and next to
    # nothing is left at the end of the step. (Without digits a point that
    # is not in the region was taken for one that is.)
    _, _, region = _fitted(name)
    f, rng = region.f, np.random.default_rng(3)
    steps = Steps(np.array([1.0]), np.array([2.0]), np.zeros((1, 2)))
    path = _Path(region, 2.0, steps, "sf")
    kind = "AFT" if name.endswith("AFT") else name[-2:]
    with mp.workdps(100):
        for n in range(60):
            many = int(rng.integers(1, 4)) if kind != "AFT" else 1
            long = np.exp(rng.choice([-90.0, -41.0, -12.0, -3.0, 0.0, 3.0]))
            long = long * rng.uniform(0.2, 1.0, many)
            u = rng.normal(size=many) * rng.choice([0.0, 1.0, 30.0])
            u = u if kind != "AFT" else 0.0 * u
            W = float(rng.normal() * rng.choice([1.0, 7.0, 60.0]))
            start = -np.cumsum(long[::-1])[::-1]
            if n % 3 == 0 and long[0] > 1e-3:
                start[0], long[0] = -np.inf, np.inf
            end = np.r_[start[1:], 0.0]
            right = _hazard_at_100_digits(
                kind, f.base.law, W, zip(start, end, long, u)
            )
            with np.errstate(all="ignore"):
                found = path.log_hazard(
                    np.array([W]), [v[None, :] for v in (start, end, long, u)]
                )[0]
            if abs(right) < 600:
                assert found == pytest.approx(right, rel=1e-8, abs=1e-8)


@pytest.mark.parametrize("name", " ".join(_SERVED).split())
def test_the_parameters_at_a_point_of_the_region(name):
    _, search, region = _fitted(name)
    theta = np.array(search.params) * 1.3
    mu, lam, g = region.f.split(theta)
    L0 = float(region.f.scale.of(np.array([0.7]))[0]) + g @ [0.2, 0.5]
    s0 = mu + 0.7 * np.exp(-lam)
    found = region.f.params(s0, L0, lam, g, np.array([0.2, 0.5]))
    assert found == pytest.approx(theta, rel=1e-9)


@pytest.mark.parametrize("name", " ".join(_SERVED).split())
@pytest.mark.parametrize("given", [None, 1.0])
def test_a_place_far_out_is_right_or_not_there(name, given):
    # (a search for it that was left on its way gave where it had come to)
    model, search, region = _fitted(name)
    held, _ = _held_path(model, search, region, 7.5, given)
    rng, back = np.random.default_rng(6), region.f.scale.back
    found = 0
    for v in (-30.0, held.hat, 2.5, 30.0):
        for far in (1.0, 30.0, 3e3):
            slopes = [-160.0, -40.0, -8.0, 0.0, 3.0]
            lam = rng.choice(slopes, 40) if region.sloped else 0.0
            lam = lam + region.lam * np.ones(40)
            g = far * rng.normal(size=(40, 2))
            with np.errstate(all="ignore"):
                W = held.places(v, lam, g)[:, 0]
                some = np.isfinite(W)
                level = held.level_at(W[some], lam[some], g[some])
                size = 1.0 + np.abs(back(np.array([v]))) + np.abs(W[some])
                off = np.abs(back(level) - back(np.array([v]))) / size
            assert np.all((off < 1e-6) | (level == v))
            found += np.sum(some)
    assert found >= 150


def test_where_functions_rise_through_0():
    at = np.array([-3e5, -2.0, 0.1, 40.0, 7e6])
    found = _rise(lambda x, i: np.arcsinh(x) - np.arcsinh(at[i]), np.zeros(5))
    assert found == pytest.approx(at, rel=1e-9)
    # (one that never comes to 0)
    assert np.isnan(_rise(lambda x, i: np.tanh(x) - 2.0, np.zeros(1)))[0]


def test_from_where_on_the_hazard_of_a_normal_on_the_odds_falls():
    # The slope of the hazard rate has the sign of l'' + l'^2 / (1 + e^(l + u))
    # with l the log of a standard normal's odds and u the share of the
    # covariates
    W = np.linspace(-3.0, 3.0, 60001)
    F, S, f = ndtr(W), ndtr(-W), np.exp(-(W**2) / 2) / np.sqrt(2 * np.pi)
    slope = f / (F * S)
    bend = slope * (f / S - f / F - W)
    for u, falls in ((_FALLS_FROM, False), (_FALLS_FROM + 0.01, True)):
        rate = bend + slope**2 / (1.0 + np.exp(u) * F / S)
        assert np.any(rate < 0) == falls


@pytest.mark.parametrize("name", ["NormalPO", "LogNormalPO"])
def test_every_place_at_which_a_survival_along_steps_is_at_a_value(name):
    # The highest three, against a search on a dense grid
    model, search, region = _fitted(name)
    held, _ = _held_path(model, search, region, 7.5, None)
    rng, several = np.random.default_rng(8), 0
    lam = held.x_hat[0] + rng.normal(size=150)
    g = 12.0 * rng.normal(size=(150, 2))
    v = held.hat + 1.0
    start, end, _, u = held.ways(lam, g)
    turn = region.f.scale.back(-u)
    for i, found in enumerate(held.places(v, lam, g)):
        near = np.r_[turn[i] - end[i], turn[i, 1:] - start[i, 1:], -start[i]]
        near = near[np.isfinite(near)]
        W = np.linspace(near.min() - 1.0, near.max() + 1.0, 40001)
        W = np.sort(np.r_[W, (near + np.sinh(np.arange(-8, 9))[:, None]).flat])
        level = held.level_at(
            W, np.full(W.size, lam[i]), np.tile(g[i], (W.size, 1))
        )
        at = np.flatnonzero((level[:-1] < v) != (level[1:] < v))[::-1][:3]
        found = found[np.isfinite(found)]
        assert len(found) == len(at)
        assert np.all((W[at] <= found) & (found <= W[at + 1]))
        several += len(at) > 1
    assert several >= 10


def _along(model, t, Z, xl=None, alpha=0.05, bound="two-sided", **more):
    """The bound on the survival, where any warning is an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = model.cb_tvc(
            t, Z, xl, alpha_ci=alpha, bound=bound, method="lr", **more
        )
    return np.squeeze(out)


@pytest.mark.parametrize(
    "fitter, seed, t, alpha, bound",
    [
        # The lower ends were short with no warning, at 0.464, 0.301, 0.452
        # and 0.259, for 0, 0, 0.398 and 0.2515
        (sp.LogNormalPH, 45, 6.86, 0.05, "two-sided"),
        (sp.LogNormalAFT, 30, 5.39, 0.05, "two-sided"),
        (sp.WeibullPO, 82, 10.82, 0.2, "two-sided"),
        (sp.LogNormalPO, 32, 14.94, 0.05, "lower"),
    ],
)
def test_a_path_that_does_not_change_has_the_bounds_of_cb(
    fitter, seed, t, alpha, bound
):
    data, z, _ = _drawn([2043, 79, seed])
    model = fitter.fit(**data)
    right = np.squeeze(
        model.cb(t, z[None], alpha_ci=alpha, bound=bound, method="lr")
    )
    asked = {"alpha": alpha, "bound": bound}
    found = _along(model, t, np.vstack([z, z]), [0.0, t / 2], **asked)
    assert found == pytest.approx(right, rel=1e-9)
    flat = sp.CovariatePath.from_points([0.0], [z])
    assert _along(model, t, flat, **asked) == pytest.approx(right, rel=1e-9)


@pytest.mark.parametrize(
    "fitter, seed, Z, xl, t, given, alpha, bound, right",
    [
        # Short with no warning before, at 0.9429 and 0.7359
        (
            sp.WeibullPH,
            67,
            [[-0.184], [-0.469], [-0.624]],
            [0.0, 3.998, 12.279],
            10.064,
            3.906,
            0.05,
            "two-sided",
            [0.437792, 0.955223],
        ),
        (
            sp.ExponentialPH,
            78,
            [[-0.069, 0.508], [0.0, 0.459]],
            [0.0, 4.719],
            12.865,
            None,
            0.05,
            "lower",
            0.724446,
        ),
        # Right before. (It was taken to 0 where the search for a place gave
        # one that it had not come to.)
        (
            sp.LogNormalPH,
            73,
            [[0.529], [1.066], [-0.147]],
            [0.0, 8.486, 11.701],
            13.764,
            4.802,
            0.05,
            "two-sided",
            [0.0715575, 1.0],
        ),
    ],
)
def test_the_ends_along_steps(
    fitter, seed, Z, xl, t, given, alpha, bound, right
):
    data, _, _ = _drawn([2043, 79, seed])
    asked = {"alpha": alpha, "bound": bound, "given": given}
    found = _along(fitter.fit(**data), t, np.array(Z), xl, **asked)
    assert found == pytest.approx(right, rel=2e-6)


def test_a_bound_after_others_does_not_step_over_a_gap():
    # The least deviance is 2.80 at a survival of 0.98 to 0.985, and 2.62 to
    # 2.70 from there to 1, of 2.7055: 1.0 came out where the others had been
    # asked for before.
    data, _, _ = _drawn([2043, 79, 99])
    model = sp.WeibullPO.fit(**data)
    Z = np.array([[0.35], [-0.399], [0.139]])
    asked = 5.252, Z, [0.0, 1.83, 3.843]
    past = _along(model, *asked, alpha=0.05, bound="two-sided", given=3.209)
    assert past[1] == 1
    found = _along(model, *asked, alpha=0.05, bound="upper", given=3.209)
    assert found == pytest.approx(0.978577, rel=1e-6)


def test_a_survival_that_no_place_shows_is_the_searches():
    # So far out the odds of a logistic life grow evenly, and the survival
    # from an age does not depend on where the life is: no valley is followed
    # by its place (that took minutes)
    x = [4.3946, 14.7384, 10.3304, 9.0855, 13.3812, 25.7523, 19.9678]
    z = [0.577, 0.813, -0.697, -0.562, -0.372, -1.06, -0.317, 0.32, -0.398]
    tl = [2.327, 10.385, 4.912, 3.771, 5.999, 10.506, 13.616, 10.98, 7.516]
    model = sp.LogisticPO.fit(
        x=[*x, 14.4483, 9.6322, 12.9189, 7.2836, 26.4024, 15.7692, 1.698]
        + [6.423, 4.0492, 6.9419, 9.3894, 4.3538, 8.3419, 10.1687, 4.3669]
        + [7.9315, 9.3497, 6.7029, 11.1359],
        Z=np.c_[
            [*z, 0.474, -0.032, -0.637, 0.301, 0.545, 0.027, -0.458, -0.736]
            + [-0.772, 0.707, 0.372, 0.366, 2.958, -0.648, 0.396, 0.183]
            + [-0.911]
        ],
        tl=[*tl, 5.346, 4.462, 21.31, 4.933, 1.144, 4.289, 1.755, 5.71]
        + [4.575, 2.097, 6.704, 6.727, 1.997, 4.683, 3.614, 4.012, 8.304],
    )
    Z, xl = np.array([[0.545], [0.577]]), [-np.inf, 7.105]
    with pytest.warns(RuntimeWarning, match="not confirmed as the region's"):
        found = model.cb_tvc(
            10.169, Z, xl, given=4.388, alpha_ci=0.2, method="lr"
        )
    assert np.squeeze(found) == pytest.approx([0.140332, 0.308969], rel=1e-5)


def test_a_bound_along_steps_is_the_same_in_any_units():
    data, _, _ = _drawn([2043, 79, 78])
    units = np.array([1e3, 1e-2])
    data["Z"] = data["Z"] * units
    Z = np.array([[-0.069, 0.508], [0.0, 0.459]]) * units
    asked = {"alpha": 0.05, "bound": "lower"}
    model = sp.ExponentialPH.fit(**data)
    found = _along(model, 12.865, Z, [0.0, 4.719], **asked)
    assert found == pytest.approx(0.724446, rel=2e-6)


def test_a_bound_along_steps_that_was_right_is_the_same(monkeypatch):
    data = _narrow_windows(11002)
    Z, t = data["Z"][:3], float(np.median(data["x"]))
    asked = Z, [0.0, 0.3 * t, 0.7 * t], 0.2
    found = _along(sp.WeibullPO.fit(**data), t, *asked)
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio, "_straight_region", lambda *_: None
    )
    assert found.tolist() == (
        _along(sp.WeibullPO.fit(**data), t, *asked).tolist()
    )


def test_a_short_bound_along_a_path_that_is_no_steps_says_so(monkeypatch):
    # The searches are made to stop 0.01 short, and nothing is said of the
    # bounds that they come to by themselves
    data = _narrow_windows(11002)
    model, t = sp.WeibullPO.fit(**data), float(np.median(data["x"]))
    ramp = sp.CovariatePath.from_points([0.0, t], data["Z"][:2])
    right = _along(model, t, ramp, alpha=0.2)
    near = _along(model, t, ramp.to_steps(t, steps=30), alpha=0.2)
    assert right == pytest.approx(near, rel=1e-3)
    for short in ([0.01, 0.0], [0.0, -0.01]):
        ends = right + np.array(short)
        monkeypatch.setattr(
            lr.RegressionLikelihoodRatio,
            "_side_by_side",
            lambda *_, ends=ends, **__: (ends[:1], ends[1:], [], []),
        )
        with pytest.warns(RuntimeWarning, match="found a point further out"):
            found = model.cb_tvc(t, ramp, alpha_ci=0.2, method="lr")
        assert np.ravel(found).tolist() == ends.tolist()


def test_a_function_of_time_that_does_not_change_is_compared():
    # (it could change between the times that it is asked at)
    data = _narrow_windows(11002)
    model, t = sp.WeibullPO.fit(**data), float(np.median(data["x"]))
    z = data["Z"][0]
    path = sp.CovariatePath.from_callable(
        lambda t: np.broadcast_to(z, (len(t), len(z)))
    )
    right = _along(model, t, np.vstack([z, z]), [0.0, t / 2], 0.2)
    assert _along(model, t, path, alpha=0.2) == pytest.approx(right, rel=1e-6)
