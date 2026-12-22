"""The crossing of the threshold that counts as a unit's failure, for a
path that can cross it more than once (#1794): its first passage into the
failed side after age 0, or after its first reading where it is on the
good side there. The references are the roots of the fitted parabola
from ``numpy.roots`` on a centred time, and of the spline from SciPy's
``CubicSpline``, chosen here by that rule."""

import warnings

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from surpyval import Weibull
from surpyval.degradation import (
    DegradationAnalysis,
    LinkedPathModel,
    PathModel,
    SplinePath,
    get_path_model,
)
from surpyval.degradation._bounds import pseudo_time_variances
from surpyval.degradation.path_models import first_passage

GRID = np.arange(100.0, 1100.0, 100.0)


def _issue_data():
    """The issue's 8 units, falling through 400."""
    rng = np.random.default_rng(3)
    x = np.tile(GRID, 8)
    i = np.repeat(np.arange(8), 10)
    a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    c = np.repeat(rng.normal(2e-4, 5e-5, 8), 10)
    y = 1000.0 - (a + b * x) - c * x**2 + rng.normal(0, 3.0, x.size)
    return x, y, i


def _fit(x, y, i, threshold=400.0, path="quadratic", **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DegradationAnalysis.fit(
            x, y, i, threshold=threshold, path=path, **kwargs
        )


def _parabola_passage(coefs, threshold, start):
    """The first real root from ``start`` on of ``c u^2 + b u + a =
    threshold`` (``coefs`` = a, b, c), or ``inf``."""
    a, b, c = coefs
    roots = np.roots([c, b, a - threshold])
    roots = roots[np.isreal(roots)].real
    return min(roots[roots >= start], default=np.inf)


def _unit_passages(x, y, i, threshold):
    out = []
    for unit in np.unique(i):
        t, v = x[i == unit], y[i == unit]
        c, b, a = np.polyfit(t - t.mean(), v, 2)
        start = t.min() - t.mean()
        out.append(_parabola_passage((a, b, c), threshold, start) + t.mean())
    return np.array(out)


@pytest.mark.parametrize("t0", [0.0, 1e4])
def test_the_issues_example(t0):
    x, y, i = _issue_data()
    model = _fit(x + t0, y, i)
    want = _unit_passages(x, y, i, 400.0)
    np.testing.assert_allclose(want[:3], [1142.4, 930.2, 1036.5], atol=0.05)
    np.testing.assert_allclose(
        model.pseudo_failure_times - t0, want, rtol=0, atol=1e-5
    )
    assert model._failure_side == -1.0
    assert np.all(model.c == 0)
    np.testing.assert_allclose(model.induced_ff(1300 + t0), 0.976, atol=5e-4)
    assert model.ff(1300 + t0) > 0.9999
    unit = i == 0
    got = model.predict_failure_time(x[unit] + t0, y[unit]) - t0
    np.testing.assert_allclose(got, want[0], atol=1e-5)


@pytest.mark.parametrize("t0", [0.0, 1e4])
def test_a_spline_path(t0):
    x, y, i = _issue_data()
    model = _fit(x + t0, y, i, path=SplinePath.natural(df=3))
    path = model.path_model
    lo, hi = path.boundary
    knots = np.array([lo, *path.knots, hi])
    for theta, got in zip(model.path_params, model.pseudo_failure_times):
        # The natural cubic through the path's values at its knots, then
        # its end tangent: the crossing is after the last reading or
        # inside, never the one before the readings
        curve = CubicSpline(knots, path.path(knots, *theta), bc_type="natural")
        inside = curve.solve(400.0, extrapolate=False)
        inside = inside[inside >= 100 + t0]
        want = (
            inside.min()
            if inside.size
            else hi + (400.0 - curve(hi)) / curve(hi, 1)
        )
        np.testing.assert_allclose(got, want, rtol=1e-8)
    assert model._failure_side == -1.0
    shifted = model.pseudo_failure_times[:2] - t0
    np.testing.assert_allclose(shifted, [1166.458, 928.987], atol=1e-2)


@pytest.mark.parametrize("t0", [0.0, 1e4])
def test_the_variance_of_a_failure_time(t0):
    # The implicit function: dt / dtheta = -(dD / dtheta) / (dD / dt) at
    # the crossing, on a time centred on the unit's readings
    x, y, i = _issue_data()
    model = _fit(x + t0, y, i)
    want = []
    for unit, t in zip(range(8), model.pseudo_failure_times - t0):
        u = x[i == unit]
        mid = u.mean()
        J = np.column_stack([np.ones(10), u - mid, (u - mid) ** 2])
        cov = model.measurement_var * np.linalg.inv(J.T @ J)
        c, b, _ = np.polyfit(u - mid, y[i == unit], 2)
        at = t - mid
        g = -np.array([1.0, at, at**2]) / (b + 2 * c * at)
        want.append(g @ cov @ g)
    # (the parabola's coefficients about age 0 hold six digits of it at
    # t0 = 1e4)
    rtol = 1e-5 if t0 == 0 else 1e-3
    np.testing.assert_allclose(pseudo_time_variances(model), want, rtol=rtol)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lower, upper = model.cb(1100.0 + t0, on="ff").ravel()
    assert 0 < lower < model.ff(1100.0 + t0) < upper < 1


@pytest.mark.parametrize("t0", [0.0, 1e4])
def test_the_induced_life_and_the_remaining_life(t0):
    x, y, i = _issue_data()
    model = _fit(x + t0, y, i)

    def share_failed(mean, cov, at):
        draws = np.random.default_rng(11).multivariate_normal(
            mean, cov, 4000, method="eigh"
        )
        times = [_parabola_passage(d, 400.0, 100.0 + t0) for d in draws]
        return np.mean(np.array(times) <= at + t0)

    # 4 standard errors of the difference of two shares, of 10,000 and
    # 4,000 draws
    def close(got, want):
        assert abs(got - want) <= 4 * np.sqrt(0.25 * (1 / 1e4 + 1 / 4e3))

    life = model.induced_life(n_samples=10_000, random_state=1)
    for at in (1000.0, 1150.0):
        want = share_failed(model.path_param_mean, model.path_param_cov, at)
        close(float(life.ff(at + t0)), want)
    pred = model.predict_rul(x[:5] + t0, y[:5], random_state=1)
    want = share_failed(pred.posterior_mean, pred.posterior_cov, 1150.0)
    close(np.mean(pred.samples <= 1150.0 + t0), want)
    assert 500.0 < pred.rul < 800.0


@pytest.mark.parametrize("t0", [0.0, 1e4])
def test_an_accelerated_fit(t0):
    # Every unit's path falls faster at the higher stress
    x, y, i = _issue_data()
    Z = np.where(i < 4, 1.0, 2.0)
    y = 1000.0 - (1000.0 - y) * Z
    model = _fit(x + t0, y, i, Z=Z)
    np.testing.assert_allclose(
        model.pseudo_failure_times - t0,
        _unit_passages(x, y, i, 400.0),
        atol=1e-5,
    )
    assert model._failure_side == -1.0
    linked = LinkedPathModel(get_path_model("quadratic"), {"a": "log"})
    # 100 - (u - 5)^2 with u = t - 20 crosses 84 at t = 21 and 29
    theta = np.array([100.0 - 625.0, 50.0, -1.0])
    linked = LinkedPathModel(get_path_model("quadratic"), {"b": "log"})
    eta = linked.to_link(theta)
    times = np.sort(linked._crossings(84.0, *eta))
    np.testing.assert_allclose(times, [21.0, 29.0], rtol=1e-12)


def _parabolas(units, noise=0.0):
    """Readings of ``level + curve (t - vertex)^2`` at each unit's own
    times: ``units`` are ``(times, level, curve, vertex)``."""
    rng = np.random.default_rng(0)
    x = np.concatenate([np.asarray(t, float) for t, *_ in units])
    i = np.repeat(np.arange(len(units)), [len(t) for t, *_ in units])
    y = np.concatenate(
        [lv + c * (np.asarray(t, float) - v) ** 2 for t, lv, c, v in units]
    )
    return x, y + rng.normal(0, 1, y.size) * noise, i


def test_a_path_that_crosses_twice_after_the_start():
    # 5 + (t - v)^2 / 10 falls through 10 at v - sqrt(50) and climbs back
    # at v + sqrt(50): the first counts
    times = np.arange(1.0, 11.0)
    vertices = [12.0, 13.0, 14.5, 16.0]
    x, y, i = _parabolas([(times, 5.0, 0.1, v) for v in vertices])
    model = _fit(x, y, i, threshold=10.0)
    want = np.array(vertices) - np.sqrt(50)
    np.testing.assert_allclose(model.pseudo_failure_times, want, rtol=1e-8)
    assert model._failure_side == -1.0


def test_units_with_starts_of_their_own():
    # 100 - (t - v)^2 / 10 is at 90 at v - 10 and v + 10, and falls: each
    # unit is first read between its two crossings
    starts = [55.0, 80.0, 120.0, 200.0]
    x, y, i = _parabolas(
        [(s + np.arange(8.0), 100.0, -0.1, s - 2.0) for s in starts]
    )
    model = _fit(x, y, i, threshold=90.0)
    np.testing.assert_allclose(
        model.pseudo_failure_times, np.array(starts) + 8.0, rtol=1e-7
    )


def test_units_past_the_threshold_at_their_first_reading():
    # Falling through 90 at v + 10. The third unit got there at 34, before
    # its first reading at 40 (and was last above 90 from 14 on): it
    # failed at 34, as a straight path would have. The fourth got there
    # before age 0, so it had failed by its first reading.
    units = [
        (40 + np.arange(8.0), 100.0, -0.1, 36.0),
        (40 + np.arange(8.0), 100.0, -0.1, 38.0),
        (40 + np.arange(8.0), 100.0, -0.1, 24.0),
        (40 + np.arange(8.0), 100.0, -0.1, -12.0),
    ]
    x, y, i = _parabolas(units)
    with pytest.warns(UserWarning, match="already past the threshold"):
        model = DegradationAnalysis.fit(
            x, y, i, threshold=90.0, path="quadratic"
        )
    np.testing.assert_allclose(
        model.pseudo_failure_times, [46.0, 48.0, 34.0, 40.0], rtol=1e-7
    )
    np.testing.assert_array_equal(model.c, [0, 0, 0, -1])


def test_a_path_that_climbs_back_after_failing_before_age_0():
    # 85 + (t - 20)^2 / 100: under 90 from before age 0 until 42.4, where
    # it climbs back. The crossing out is no failure time.
    falling = [
        (np.arange(1.0, 9.0), 85.0, 0.01, 20.0 + 25.0 + k) for k in range(3)
    ]
    x, y, i = _parabolas([*falling, (np.arange(1.0, 9.0), 85.0, 0.01, 20.0)])
    model = _fit(x, y, i, threshold=90.0)
    want = 45.0 + np.arange(3) - np.sqrt(500)
    np.testing.assert_allclose(model.pseudo_failure_times[:3], want, rtol=1e-6)
    assert model.pseudo_failure_times[3] == 1.0
    np.testing.assert_array_equal(model.c, [0, 0, 0, -1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.predict_failure_time(x[i == 3], y[i == 3])
    assert got == 0.0


def test_a_spline_that_failed_twice_before_its_first_reading():
    # Over 10 at ages 1 to 3, back under it, and over it again from 6 on;
    # first read at 7, on the failed side: it failed at its first passage
    knots = np.array([0.0, 2.0, 4.5, 7.0, 12.0])
    curve = CubicSpline(knots, [6.0, 14.0, 6.0, 13.0, 40.0], bc_type="natural")
    path = SplinePath(knots=knots[1:-1], boundary=(0.0, 12.0))
    grid = np.linspace(0, 12, 40)
    theta = path.fit(grid, curve(grid))
    entry, out, again = curve.solve(10.0, extrapolate=False)
    assert 0 < entry < out < again < 7.0
    get = {
        "at 7": first_passage(path, 10.0, 7.0, lambda: 1.0, *theta),
        "at 0": first_passage(path, 10.0, 0.0, lambda: 1.0, *theta),
        "good at 4": first_passage(path, 10.0, 4.0, lambda: 1.0, *theta),
        "falling, at 4": first_passage(path, 10.0, 4.0, lambda: -1.0, *theta),
    }
    want = {"at 7": entry, "at 0": entry, "good at 4": again}
    # (a falling unit under 10 at age 4 failed on its way out at ``out``)
    want["falling, at 4"] = out
    for key, value in want.items():
        np.testing.assert_allclose(get[key], value, rtol=1e-8, err_msg=key)


def test_units_yet_to_turn_back_are_not_outvoted_by_fewer_that_fell():
    # Two units fall through 90 at v - 10 and climb back at v + 10, so
    # their readings, falling, say which way they vote. Three are first
    # read under 90, go down, and climb through it at v + sqrt(500), once:
    # most of the units start under the threshold, and failure is above it
    times = np.arange(1.0, 9.0)
    falls = [(times, 85.0, 0.05, 15.0 + k) for k in range(2)]
    climb = [(times, 80.0, 0.02, 15.0 + k) for k in range(3)]
    x, y, i = _parabolas([*falls, *climb])
    model = _fit(x, y, i, threshold=90.0)
    want = 15.0 + np.arange(3) + np.sqrt(500)
    np.testing.assert_allclose(model.pseudo_failure_times[2:], want, rtol=1e-6)
    np.testing.assert_array_equal(model.pseudo_failure_times[:2], [1.0, 1.0])
    np.testing.assert_array_equal(model.c, [-1, -1, 0, 0, 0])
    assert model._failure_side == 1.0


def _dipping(high):
    """Ten units that dip and rise through 100 after their last reading:
    the first ``high`` are read at 107 at age 0, the others at 92."""
    t, n = np.arange(0, 41, 5.0), 10
    rng = np.random.default_rng(1)
    x, i = np.tile(t, n), np.repeat(np.arange(n), t.size)
    level = np.full(n, 65.0)
    level[:high] = 80.0
    y = level[i] + 0.04 * (x - 26) ** 2 + rng.normal(0, 0.3, x.size)
    return x, y, i


@pytest.mark.parametrize("high", [0, 1, 2])
def test_a_few_units_do_not_outvote_the_rest(high):
    x, y, i = _dipping(high)
    model = _fit(x, y, i, threshold=100.0)
    # the later root of each unit's own parabola
    want = []
    for unit in range(high, 10):
        coefs = np.polyfit(x[i == unit], y[i == unit], 2)
        want.append(np.roots(coefs - np.array([0, 0, 100.0])).max())
    assert 55.3 < min(want) and max(want) < 56.2
    assert model._failure_side == 1.0
    np.testing.assert_allclose(
        model.pseudo_failure_times[high:], want, rtol=1e-8
    )
    c = np.r_[-np.ones(high), np.zeros(10 - high)]
    np.testing.assert_array_equal(model.c, c)
    # those over 100 since age 0 had failed by their first reading after
    # it, at 5
    life = Weibull.fit(np.r_[np.full(high, 5.0), want], c=c)
    np.testing.assert_allclose(model.ff(20.0), life.ff(20.0), rtol=1e-4)
    unit = i == 5
    got = model.predict_failure_time(x[unit], y[unit])
    np.testing.assert_allclose(got, want[5 - high], rtol=1e-8)


@pytest.mark.parametrize("way", [1.0, -1.0], ids=["rising", "falling"])
def test_units_that_fail_and_recover_within_their_readings(way):
    # Six units pass 100 at about age 9, turn back at 30 to 36 and end at
    # about 52, below the 85 they began at; and their mirror image in the
    # threshold, which falls to failure
    t, n = np.arange(0, 81, 10.0), 6
    rng = np.random.default_rng(1)
    x, i = np.tile(t, n), np.repeat(np.arange(n), t.size)
    vertex = rng.uniform(30, 36, n)
    y = 118 - 0.03 * (x - vertex[i]) ** 2 + rng.normal(0, 0.5, x.size)
    # the earlier root of each unit's own parabola
    want = []
    for unit in range(n):
        coefs = np.polyfit(x[i == unit], y[i == unit], 2)
        want.append(np.roots(coefs - np.array([0, 0, 100.0])).min())
    assert 6.9 < min(want) and max(want) < 11.3
    model = _fit(x, 100.0 + way * (y - 100.0), i, threshold=100.0)
    assert model._failure_side == way
    np.testing.assert_allclose(model.pseudo_failure_times, want, rtol=1e-8)
    np.testing.assert_array_equal(model.c, np.zeros(n))


def test_units_all_first_read_after_they_failed():
    # Each fell through 90 at v - 10, after age 0, before its first reading
    # at 12, and climbs back out at v + 10: it failed on the way in
    times = 12.0 + np.arange(6.0)
    vertices = np.array([18.0, 19.0, 20.0, 21.0])
    x, y, i = _parabolas([(times, 80.0, 0.1, v) for v in vertices])
    model = _fit(x, y, i, threshold=90.0)
    np.testing.assert_allclose(
        model.pseudo_failure_times, vertices - 10.0, rtol=1e-6
    )
    assert model._failure_side == -1.0


class _Mine(PathModel):
    """A user's path, with only the methods the base class asks for."""

    name = "Mine"
    parameter_names = ["a", "b"]

    def path(self, x, *params):
        a, b = params
        return a + b * np.asarray(x, dtype=float) ** 2

    def inv_path(self, y, *params):
        a, b = params
        return np.sqrt((y - a) / b)

    def _initial_guess(self, x, y):
        return [y[0], 1.0]


def test_a_path_of_the_users_own():
    x, y, i = _parabolas(
        [(np.arange(1.0, 9.0), 2.0 + k, 0.5, 0.0) for k in range(4)], 0.01
    )
    model = _fit(x, y, i, threshold=60.0, path=_Mine())
    want = np.sqrt((60.0 - 2.0 - np.arange(4)) / 0.5)
    np.testing.assert_allclose(model.pseudo_failure_times, want, rtol=1e-2)
    pred = model.predict_rul(x[:5], y[:5], n_samples=200, random_state=0)
    np.testing.assert_allclose(pred.failure_time, want[0], rtol=0.05)


def test_inv_path_answers_as_it_did():
    # The first positive crossing, whatever the readings
    parabola = get_path_model("quadratic")
    theta = (100.0 - 62.5, 5.0, -0.1)  # 100 - (t - 25)^2 / 10
    np.testing.assert_allclose(parabola.inv_path(90.0, *theta), 15.0)
    assert np.isnan(parabola.inv_path(101.0, *theta))
    path = SplinePath(knots=[4.0], boundary=(0.0, 10.0))
    knots = np.array([0.0, 4.0, 10.0])
    curve = CubicSpline(
        knots, path.path(knots, 2.0, 0.0, 5.0), bc_type="natural"
    )
    np.testing.assert_allclose(
        path.inv_path(3.0, 2.0, 0.0, 5.0),
        curve.solve(3.0, extrapolate=False),
        rtol=1e-12,
    )
    assert np.isnan(path.inv_path(1.0, 2.0, 0.0, 5.0))
