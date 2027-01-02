"""The least sum of squares: whether there is one, and the proof that a fit
is it (``fitters.squares_proof``).

The bounds are compared with random members, and the answers with a dense grid
that knows nothing of them. Seeds were fixed before the first run.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit, gammainc, gammaincinv, ndtr

import surpyval as sp
from surpyval.univariate.parametric.fitters import mse, squares_proof
from surpyval.univariate.parametric.fitters.squares_proof import (
    best_exists,
    least_squares_ceiling,
)

mpmath = pytest.importorskip("mpmath")

FAMILIES = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
]
LOGS = ("Weibull", "LogNormal", "LogLogistic")
CHANCE = {
    "Weibull": lambda z: -np.expm1(-np.exp(z)),
    "Gumbel": lambda z: -np.expm1(-np.exp(z)),
    "LogNormal": ndtr,
    "Normal": ndtr,
    "LogLogistic": expit,
    "Logistic": expit,
    "GumbelLEV": lambda z: np.exp(-np.exp(-z)),
}


def _points(seed, first=None):
    """Ages, and chances that rise with them."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 9))
    x = np.sort(rng.lognormal(1.0, rng.choice([0.3, 1.0]), n))
    p = np.sort(rng.random(n)) * 0.98 + 0.01
    if first is not None:
        p[0] = first
    return x, p


def _params(name, m, b):
    """The parameters of the law with ``z = b (y - m)``."""
    if name in ("Weibull", "LogLogistic"):
        return [np.exp(m), b]
    return [m, 1.0 / b]


def _by_grid(name, x, p):
    """The least sum of squares on a grid of positions and slopes, made finer
    around its best."""
    y = np.log(x) if name in LOGS else x
    wide = np.ptp(y)
    m = np.linspace(y[0] - 6 * wide, y[-1] + 6 * wide, 700)
    logs = np.linspace(np.log(0.02 / wide), np.log(300 / wide), 400)
    for _ in range(14):
        b = np.exp(logs)
        with np.errstate(all="ignore"):
            z = b[:, None, None] * (y - m[:, None])
            squares = np.sum((CHANCE[name](z) - p) ** 2, axis=2)
        i, j = np.unravel_index(np.argmin(squares), squares.shape)
        dm, db = m[1] - m[0], logs[1] - logs[0]
        m = np.linspace(m[j] - 3 * dm, m[j] + 3 * dm, 41)
        logs = np.linspace(logs[i] - 3 * db, logs[i] + 3 * db, 41)
    return float(squares.min())


def _squares(name, x, p, params):
    dist = getattr(sp, name)
    return float(np.sum((dist.ff(x, *params) - p) ** 2))


@pytest.mark.parametrize("name", FAMILIES)
def test_the_least_against_a_grid(name):
    dist = getattr(sp, name)
    for seed in range(12):
        x, p = _points(seed)
        assert best_exists(dist, x, p) == (True, "")
        # From a poor member: the look has to find the best itself
        y = np.log(x) if name in LOGS else x
        start = _params(name, y[-1], 1.0 / np.ptp(y))
        found = least_squares_ceiling(dist, x, p, start)
        best = start if found.better is None else found.better
        here = _squares(name, x, p, best)
        again = least_squares_ceiling(dist, x, p, best)
        assert again.better is None
        assert again.short_by <= max(2e-6 * here, 2e-12)
        assert _by_grid(name, x, p) >= here - again.short_by


@pytest.mark.parametrize("name", FAMILIES)
def test_the_bounds_lie_below_the_members(name):
    rng = np.random.default_rng(8)
    dist = getattr(sp, name)
    for seed in range(6):
        x, p = _points(40 + seed)
        line, points = squares_proof._plotted(dist, x, p)
        plane = squares_proof._Plane(line.law, points)
        at = rng.normal(0, 3, (200, 2))
        half = 10.0 ** rng.uniform(-3, 0, (200, 2))
        value, bound = plane.parabolas(at, half)
        inside = at + half * rng.uniform(-1, 1, (200, 2))
        z = plane.z(*inside.T)
        members = plane.least(z, z)
        assert np.all(bound <= members + 1e-13)
        rough = plane.least(plane.z(*(at - half).T), plane.z(*(at + half).T))
        assert np.all(rough <= members + 1e-13)
        # The two agree with the squares worked out by hand
        want = np.sum((CHANCE[name](at @ plane.J.T) - points.p) ** 2, axis=1)
        assert value == pytest.approx(want + points.rest, rel=1e-9)


@pytest.mark.parametrize("law, most", squares_proof._CHANGE)
def test_how_fast_the_second_derivative_changes(law, most):
    z = np.linspace(-30.0, 6.0, 200_001)
    z = np.r_[z, -z]
    with np.errstate(all="ignore"):
        g, s = np.exp(law.log_g(z)), law.score(z)
        change = 3 * g * g * np.abs(s) + g * np.abs(s * s - law.bend(z))
    assert np.nanmax(change) < most
    # In a range it is at most what the plane says
    plane = squares_proof._Plane.__new__(squares_proof._Plane)
    plane.law, plane.most = law, most
    low, high = z[1000:100_000:997], z[1500:100_500:997]
    top = plane.change(low, high)
    for a, b, bound in zip(low, high, top):
        inside = (z >= a) & (z <= b)
        assert np.nanmax(change[inside]) <= bound * (1 + 1e-12)


@pytest.mark.parametrize("name", [*FAMILIES, "Exponential", "Rayleigh"])
def test_a_fit_is_proven(name):
    dist = getattr(sp, name)
    params = {"Exponential": (0.1,), "Rayleigh": (8.0,)}.get(name, (10.0, 2.0))
    if name == "LogNormal":
        params = (2.0, 0.5)
    for seed, n in ((1, 4), (2, 15), (3, 60)):
        x = dist.random(n, *params, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = dist.fit(x, how="MSE")
        assert model._proof.gap <= 1e-6


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
def test_one_parameter_against_a_grid(name):
    dist = getattr(sp, name)
    for seed in range(12):
        x, p = _points(70 + seed)
        assert best_exists(dist, x, p) == (True, "")
        found = least_squares_ceiling(dist, x, p, [50.0])
        best = [50.0] if found.better is None else found.better
        again = least_squares_ceiling(dist, x, p, best)
        here = _squares(name, x, p, best)
        assert again.better is None
        assert again.short_by <= max(2e-6 * here, 2e-12)
        grid = np.geomspace(1e-4, 1e4, 20_001)
        with np.errstate(all="ignore"):
            values = np.sum((dist.ff(x, grid[:, None]) - p) ** 2, axis=1)
        assert values.min() >= here * (1 - 1e-6) - 1e-12


@pytest.mark.parametrize("name", FAMILIES)
def test_the_same_chance_at_every_age_has_no_best_member(name):
    dist = getattr(sp, name)
    x, p = [2.0, 5.0, 9.0], [0.4, 0.4, 0.4]
    exists, law = best_exists(dist, x, p)
    assert exists is False
    assert "0.4, at every age" in law
    assert least_squares_ceiling(dist, x, p, [3.0, 1.0]) is None
    y = np.log(x) if name in LOGS else np.array(x)
    zero = {"Weibull": np.log(-np.log(0.6)), "Gumbel": np.log(-np.log(0.6))}
    zero["GumbelLEV"] = -np.log(-np.log(0.4))
    zero["LogNormal"] = zero["Normal"] = -0.2533471031357997
    z = zero.get(name, np.log(0.4 / 0.6))
    values = [
        _squares(name, np.array(x), p, _params(name, y[1] - z / b, b))
        for b in (1e-1, 1e-2, 1e-3)
    ]
    assert values[0] > values[1] > values[2] > 0


def test_a_gamma_beats_its_limits_where_the_first_point_is_above_0():
    for seed in range(8):
        x, p = _points(seed)
        assert best_exists(sp.Gamma, x, p) == (True, "")
        limit = squares_proof_limit(x, p)
        shapes, medians = np.meshgrid(
            np.geomspace(0.01, 3000, 120),
            np.geomspace(x[0] / 30, 30 * x[-1], 300),
        )
        shapes, medians = shapes.ravel()[:, None], medians.ravel()[:, None]
        scaled = gammaincinv(shapes, 0.5) * x / medians
        values = np.sum((gammainc(shapes, scaled) - p) ** 2, axis=1)
        assert values.min() < limit
    assert best_exists(sp.Gamma, [1.0, 2.0, 3.0], [0.3] * 3)[0] is False
    assert best_exists(sp.Gamma, [1.0, 2.0, 4.0], [0.0, 0.5, 0.8])[0] is None


def squares_proof_limit(x, p):
    """The least sum of squares of a flat law and of the steps."""
    steps = [
        np.sum(p[:k] ** 2) + np.sum((1 - p[k + 1 :]) ** 2)
        for k in range(len(p))
    ]
    return min(np.sum((p - p.mean()) ** 2), *steps)


def test_a_unit_withdrawn_first_can_leave_no_best_member():
    # A step at 2 leaves only the point at 4. A GumbelLEV has so thin a lower
    # tail that some member beats it; a Weibull's upper tail is the thinner
    x, p = np.array([1.0, 2.0, 4.0]), np.array([0.0, 0.565402, 0.840126])
    step = (1 - p[2]) ** 2
    assert best_exists(sp.GumbelLEV, x, p) == (True, "")
    exists, why = best_exists(sp.Weibull, x, p)
    assert exists is None
    assert "all of its mass at 2" in why
    assert _by_grid("GumbelLEV", x, p) < step
    assert _by_grid("Weibull", x, p) >= step * (1 - 1e-9)
    # A member below the step settles it
    x, p = np.array([1.0, 2.0, 4.0, 9.0]), np.array([0.0, 0.1, 0.2, 0.9])
    found = least_squares_ceiling(sp.Weibull, x, p, [5.0, 2.0])
    here = _squares("Weibull", x, p, found.better)
    assert best_exists(sp.Weibull, x, p, here) == (True, "")


@pytest.mark.parametrize("name", FAMILIES)
def test_one_point_above_0_is_fitted_only_by_a_step(name):
    # Withdrawn at 1, failed at 2: a step at 2 has no error, a member some
    dist, x, p = getattr(sp, name), np.array([1.0, 2.0]), [0.0, 0.632121]
    exists, law = best_exists(dist, x, p)
    assert exists is False
    assert "all of its mass at 2" in law
    y = np.log(x) if name in LOGS else x
    values = []
    for b in (2.0, 4.0, 8.0, 16.0):
        # (z at the last age such that the chance there is p)
        z = brentq(lambda v: CHANCE[name](v) - p[1], -5, 5, xtol=1e-15)
        values.append(_squares(name, x, p, _params(name, y[1] - z / b, b)))
    assert values == sorted(values, reverse=True)


def test_what_it_is_not_known_for():
    x, p = _points(5)
    assert least_squares_ceiling(sp.Gamma, x, p, [1.0, 1.0]) is None
    assert best_exists(sp.ExpoWeibull, x, p)[0] is None
    # Chances that fall are no plotted points
    assert best_exists(sp.Weibull, [1.0, 2.0, 3.0], [0.5, 0.4, 0.6])[0] is None
    assert sp.Gamma.fit([1, 2, 5, 9], how="MSE")._proof is None
    assert sp.LogNormal.fit([4, 5, 7], how="MSE", offset=True)._proof is None


@pytest.mark.parametrize("name", FAMILIES)
def test_the_member_through_two_points(name):
    # Any fit of two ages that is off both points is beaten by the one
    # through them, and was called proven with a sum of 0.13
    dist = getattr(sp, name)
    x, p = np.array([1.21e7, 3.46e7]), np.array([0.53, 0.88])
    if name not in LOGS:
        x = x / 1e6
    off = _params(name, 1.2, 0.8) if name not in LOGS else [2e7, 0.5]
    found = least_squares_ceiling(dist, x, p, off)
    assert found.better is not None
    assert dist.ff(x, *found.better) == pytest.approx(p, abs=1e-12)
    at = least_squares_ceiling(dist, x, p, found.better)
    assert at.better is None
    assert at.short_by <= 1e-11


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "LogLogistic"])
def test_a_fit_to_two_tied_ages_passes_through_both(name):
    x, n = [1.21e7, 3.46e7], [3, 1]
    model = getattr(sp, name).fit(x, n=n, how="MSE")
    points = mse.plotted_points(
        *(getattr(model.surv_data, k) for k in ("x", "c", "n", "t"))
    )
    assert model.ff(points[0]) == pytest.approx(points[1], abs=1e-6)
    assert model.maximum_check().status == "proven"


def test_points_level_or_at_0_but_for_rounding_are_not_judged():
    x = [1.0, 2.0, 5.0]
    for p in ([0.4, 0.4, 0.4 + 1e-13], [1e-13, 0.2, 0.4]):
        assert best_exists(sp.Weibull, x, p)[0] is None


@pytest.mark.parametrize(
    "name, times", [("Normal", 2**0.5), ("Logistic", 2.0)]
)
def test_how_near_the_next_age_has_to_be_to_beat_a_step(name, times):
    # Points at 0, 1 and later, with chances of 0, 0.4 and 0.7. The member with
    # the chance 0.4 at 1 and a slope b, less the step there, in 400 digits
    logs = {"Normal": "LogNormal", "Logistic": "LogLogistic"}[name]

    def chance(z):
        return mpmath.ncdf(z) if name == "Normal" else 1 / (1 + mpmath.exp(-z))

    with mpmath.workdps(400):
        p, q = mpmath.mpf("0.4"), mpmath.mpf("0.7")
        level = mpmath.log(p / (1 - p))
        if name == "Normal":
            level = mpmath.sqrt(2) * mpmath.erfinv(2 * p - 1)
        for share, beats in ((0.5, True), (0.95, True), (1.05, False)):
            up = share * times
            off = chance(level + 30 * mpmath.mpf(up)) - q
            change = chance(level - 30) ** 2 + off**2 - (1 - q) ** 2
            assert (change < 0) is beats
            x = np.array([0.0, 1.0, 1.0 + up])
            for dist, ages in (
                (getattr(sp, name), x),
                (getattr(sp, logs), np.exp(x)),
            ):
                found = best_exists(dist, ages, [0.0, 0.4, 0.7])[0]
                assert found is (True if beats else None)


@pytest.mark.parametrize("name", ["Normal", "LogNormal", "LogLogistic"])
def test_a_best_answer_that_the_fit_only_comes_near(name):
    # Withdrawn at 10, failed from 20 on
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = getattr(sp, name).fit(
            [10, 20, 25, 26, 27], c=[1, 0, 0, 0, 0], how="MSE"
        )
    assert model.maximum_exists is True
    said = any("No best least-squares" in str(w.message) for w in caught)
    assert model.maximum_check().status == ("exists" if said else "proven")


def test_the_gap_counts_how_far_the_fit_is_off_its_valley():
    # What is left open below the best met, and the way from it to the fit
    x, p = np.array([3.0, 5.0, 8.0, 13.0]), np.array([0.22, 0.44, 0.67, 0.86])
    best = least_squares_ceiling(sp.Weibull, x, p, [8.0, 1.3]).better
    at = least_squares_ceiling(sp.Weibull, x, p, best)
    least = _squares("Weibull", x, p, best)
    checked = 0
    for off in np.geomspace(1e-6, 1e-3, 40):
        params = best * np.array([1 + off, 1.0])
        above = _squares("Weibull", x, p, params) - least
        found = least_squares_ceiling(sp.Weibull, x, p, params)
        if found.better is None and above > 0.2 * at.short_by:
            assert found.short_by == pytest.approx(
                at.short_by + above, rel=1e-3
            )
            checked += 1
    assert checked
