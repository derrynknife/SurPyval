"""The likelihood-ratio bounds of an ExponentialAH against their own
profile, and the density and units of an AH(Gompertz).

At a covariate row the model's hazard is a constant ``h = rate +
beta'(Z - center)``, so ``sf``, ``ff``, ``Hf``, ``hf`` and ``df`` at a time
are functions of ``h`` alone, and each bound is that function's extreme
over the interval of ``h`` whose profile deviance is within the critical
value. That interval is a convex problem, solved here apart from the
package.

``df = h exp(-h x)`` is low at both ends of it. A search on ``df`` itself
could stop at the wrong one: a centred fit's 99% lower bound on ``df(8)``
at ``Z = [0, 1.8]`` was 0.031088, above its own 98% bound, where the
other end is 0.024104. The centred model is not the uncentred one
everywhere: its rate at ``Z = 0`` may be negative, so each is checked
against its own profile.

The searches' tolerance is absolute below 1, so a hazard per hour, a
cumulative hazard soon after 0 and a density far out were bounded short
of the region too: each bound is checked at such a size, and in several
units of time.
"""

import functools
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit, quietly

FUNCTIONS = {
    "sf": lambda h, x: np.exp(-h * x),
    "ff": lambda h, x: -np.expm1(-h * x),
    "Hf": lambda h, x: h * x,
    "hf": lambda h, x: h,
    "df": lambda h, x: h * np.exp(-h * x),
}
X = 8.0
#: Rows on each side of the centre, [0.53, 1.03]
ROWS = [(0.0, 1.8), (1.0, 0.7)]
OTHER_ROWS = [("45 rows", (0.0, 0.3)), ("45 rows", (1.0, 1.5))]


@functools.lru_cache(maxsize=None)
def _data(name="conformance"):
    if name == "conformance":
        d = fresh_conformance_fit("ExponentialAH").data
        x, c, n = (np.ravel(v).astype(float) for v in (d.x, d.c, d.n))
        return x, np.asarray(d.Z, float), c, n
    # 45 rows censored at uniform times
    rng = np.random.default_rng(1)
    Z = np.column_stack([rng.integers(0, 2, 45) + 0.0, rng.uniform(0, 2, 45)])
    t = rng.exponential(1 / (0.05 + Z @ [0.06, 0.03]))
    end = rng.uniform(5, 40, 45)
    x = np.minimum(t, end).round(3) + 0.001
    return x, Z, (t > end).astype(float), np.ones(45)


@functools.lru_cache(maxsize=None)
def _fit(center, name="conformance", baseline="Exponential", unit=1.0):
    x, Z, c, n = _data(name)
    fitter = sp.AH(getattr(sp, baseline))
    return quietly(fitter.fit, x * unit, Z, c=c, n=n, center=center)


@functools.lru_cache(maxsize=None)
def _interval(center, row, alpha_ci, name="conformance"):
    """The likelihood-ratio interval of ``h`` at ``row``, from the
    likelihood written out; the rate at ``Z = 0`` is positive on the
    uncentred fit, and free on the centred one."""
    x, Z, c, n = _data(name)
    row = np.asarray(row)
    model = _fit(center, name)
    mid = np.asarray(model.center) if center else np.zeros(2)
    p = np.asarray(model.params, float)
    rate = p[0] - p[1:] @ mid

    def nll(h, b):
        r = h - row @ b
        hz = r + Z @ b
        if np.any(hz <= 0) or (not center and r <= 0):
            return np.inf
        return float(n @ (hz * x) - np.sum(n[c == 0] * np.log(hz[c == 0])))

    h_hat = rate + row @ p[1:]
    best = nll(h_hat, p[1:])
    crit = chi2.ppf(1 - alpha_ci, 1)

    def excess(h):
        b = p[1:] * h / h_hat
        for _ in range(3):
            res = minimize(
                lambda v: nll(h, v),
                b,
                method="Nelder-Mead",
                options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 4000},
            )
            b = res.x
        return 2 * (res.fun - best) - crit

    return (
        brentq(excess, 0.02 * h_hat, h_hat, xtol=1e-11),
        brentq(excess, h_hat, 6.0 * h_hat, xtol=1e-11),
    )


def _exact(on, x, center, row, alpha_ci, name="conformance"):
    """The bounds on ``on`` at ``x``: its extremes over ``_interval``."""
    f = FUNCTIONS[on]
    ends = _interval(center, tuple(row), alpha_ci, name)
    values = [f(h, x) for h in ends]
    if on == "df" and ends[0] < 1 / x < ends[1]:
        values.append(f(1 / x, x))  # df's peak
    return [min(values), max(values)]


def _silently(method, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return np.ravel(method(*args, method="lr", **kwargs))


@pytest.mark.parametrize("on", sorted(FUNCTIONS))
@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("center", [False, True])
def test_each_bound_is_its_profiles(center, row, alpha_ci, on):
    got = _silently(_fit(center).cb, X, [row], on=on, alpha_ci=alpha_ci)
    exact = _exact(on, X, center, row, alpha_ci)
    np.testing.assert_allclose(got, exact, rtol=2e-6)


@pytest.mark.parametrize("alpha_ci", [0.05, 0.01])
@pytest.mark.parametrize("name, row", [("conformance", ROWS[0]), *OTHER_ROWS])
@pytest.mark.parametrize("center", [False, True])
def test_the_density_on_both_sides_of_its_peak(center, name, row, alpha_ci):
    # Times from a third to 6 times 1 / h, where df is at its peak at the
    # estimate. A search on df itself gave 0.014984 for the 95% lower
    # bound at 17.533 of the uncentred 45 rows at Z = [0, 0.3], where the
    # low end of h has 0.013335.
    model = _fit(center, name)
    h = float(np.ravel(model.hf(1.0, [row]))[0])
    for x in np.array([1 / 3, 0.9, 1.5, 2.2, 3.0, 4.0, 6.0]) / h:
        got = _silently(model.cb, x, [row], on="df", alpha_ci=alpha_ci)
        exact = _exact("df", x, center, row, alpha_ci, name)
        np.testing.assert_allclose(got, exact, rtol=2e-6, err_msg=f"x={x}")


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize("alpha_ci", [0.05, 0.01])
@pytest.mark.parametrize("on", ["hf", "df"])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("baseline", ["Exponential", "Gompertz"])
def test_the_bounds_do_not_depend_on_the_unit_of_time(
    baseline, center, on, alpha_ci, bound
):
    # At 1e5 a hazard's bound was up to 9% off. On the 45 rows, whose fits
    # are inside their support: a Gompertz fit of the conformance data
    # ends on the edge of its support with center=True, at a different
    # point in each unit. The lower bound on a Gompertz's df is left out: it
    # warns that it can be off, and in these data it is, in one unit or
    # another (0.0104 or 0.0076 at 99%, one-sided).
    upper_only = baseline == "Gompertz" and on == "df"
    if upper_only and bound != "upper":
        pytest.skip("the lower bound warns: test_a_low_density_that_varies")

    def in_unit(unit):
        model = _fit(center, "45 rows", baseline, unit)
        out = [
            _silently(
                model.cb,
                X * unit,
                [row],
                on=on,
                alpha_ci=alpha_ci,
                bound=bound,
            )
            for _, row in OTHER_ROWS
        ]
        return np.ravel(out) * unit

    at_1 = in_unit(1.0)
    for unit in (1e-3, 1e3, 1e5):
        np.testing.assert_allclose(
            in_unit(unit), at_1, rtol=1e-4, err_msg=f"unit {unit}"
        )


@pytest.mark.parametrize("alpha_ci", [0.05, 0.01])
@pytest.mark.parametrize("center", [False, True])
def test_a_small_function_is_bounded_as_a_large_one(center, alpha_ci):
    # Soon after 0, along a path and over a window as at a time: the
    # lower bound on Hf(0.001) was 0.5% off.
    model, row = _fit(center), ROWS[0]
    kwargs = {"alpha_ci": alpha_ci}
    for x in (1e-2, 1e-3, 1e-5):
        exact = _exact("Hf", x, center, row, alpha_ci)
        for got in (
            _silently(model.cb, x, [row], on="Hf", **kwargs),
            _silently(model.cs_cb, x, 4.0, [row], on="Hf", **kwargs),
            _silently(model.cb_tvc, [x], [row], xl=[0.0], on="Hf", **kwargs),
        ):
            np.testing.assert_allclose(got, exact, rtol=2e-6)
        got = _silently(model.cb, x, [row], on="ff", **kwargs)
        exact = _exact("ff", x, center, row, alpha_ci)
        np.testing.assert_allclose(got, exact, rtol=2e-6)


def test_a_bound_at_the_end_of_its_range_is_not_searched_again():
    # The region reaches a cumulative hazard of 0 (and below) at 2, so sf
    # is bounded by 1 there: there is nothing to doubt.
    model = _fit(False, baseline="Gompertz")
    for on, bound, end in (("sf", "upper", 1.0), ("Hf", "lower", 0.0)):
        got = _silently(
            model.cb, 2.0, [ROWS[0]], on=on, bound=bound, alpha_ci=0.01
        )
        assert got == end


def test_a_hazard_estimated_next_to_0_has_a_size():
    # At a row where the centred fit's hazard is 0, and where it is 7e-11,
    # which is no size to search in.
    model = _fit(True)
    p, mid = np.asarray(model.params), np.asarray(model.center)
    z = -(p[0] - p[1:] @ mid) / p[1]
    rows = [[z, 0.0], [z + 1e-9, 0.0]]
    at_0, next_to = (_silently(model.cb, X, [row], on="hf") for row in rows)
    assert at_0[0] < -0.09 < 0.12 < at_0[1]
    np.testing.assert_allclose(next_to, at_0, rtol=1e-6)


def _gompertz_low_density(x, row, alpha_ci):
    """The lowest ``df(x)`` at ``row`` over the region of an uncentred
    ``AH(Gompertz)`` on the conformance data, from the likelihood written
    out: the lowest a constrained minimisation reaches from starts all
    along the growth rate ``b`` of ``h_0(t) = A exp(b (t - T))``, ``T`` the
    last failure. ``b`` is kept below 2: its profile deviance is over 10
    from there to 5, which parts the estimate's region from a ridge where
    ``b`` and ``A`` go to infinity and the likelihood with them."""
    t, Z, c, n = _data()
    row, died = np.asarray(row), c == 0
    last = t[died].max()
    model = _fit(False, baseline="Gompertz")
    # The fitted baseline, from its hazard at two times
    h1, h5 = (
        float(np.ravel(model.model.hf_dist(v, *model.params[:2]))[0])
        for v in (1.0, 5.0)
    )
    b = np.log(h5 / h1) / 4
    q0 = np.r_[b, h1 * np.exp(b * (last - 1)), model.params[2:]]

    def hazards(q, x, Z):
        h0 = q[1] * np.exp(q[0] * (x - last))
        H0 = (h0 - q[1] * np.exp(-q[0] * last)) / q[0]
        return h0 + Z @ q[2:], H0 + x * (Z @ q[2:])

    def nll(q):
        h, H = hazards(q, t, Z)
        if np.any(h[died] <= 0):
            return np.inf
        return float(n @ H - n[died] @ np.log(h[died]))

    def density(q):
        h, H = hazards(q, x, row)
        return h * np.exp(-H)

    def supported(q):
        return np.concatenate(hazards(q, t, Z))

    def within(q):
        return max(crit - 2 * (nll(q) - best), -1e3)

    best, crit, size = nll(q0), chi2.ppf(1 - alpha_ci, 1), density(q0)
    assert best == pytest.approx(model.neg_ll(), rel=1e-9)
    found = []
    for growth in np.linspace(0.1, 1.6, 16):
        with np.errstate(all="ignore"):
            res = minimize(
                lambda q: density(q) / size,
                np.r_[growth, 3.0 * growth, q0[2:]],
                method="SLSQP",
                constraints=[
                    {"type": "ineq", "fun": within},
                    {"type": "ineq", "fun": supported},
                ],
                bounds=[(1e-3, 2.0), (1e-9, None), *[(None, None)] * 2],
                options={"ftol": 1e-13, "maxiter": 400},
            )
            if within(res.x) > -1e-7 and np.all(supported(res.x) > -1e-9):
                found.append(density(res.x))
    return min(found)


@pytest.mark.parametrize("unit", [1.0, 1e3])
@pytest.mark.parametrize("alpha_ci", [0.05, 0.01])
def test_a_low_density_that_varies(alpha_ci, unit):
    # The search on df stopped at 0.0525 (95%) and 0.0422 (99%), the wrong
    # one of the density's two low ends, with no warning.
    row, x = (0.0, 0.3), 12.272
    exact = _gompertz_low_density(x, row, alpha_ci)
    assert exact == pytest.approx(
        {0.05: 0.03604, 0.01: 0.02062}[alpha_ci], 1e-3
    )
    with pytest.warns(RuntimeWarning, match="may not be the end") as caught:
        got = _fit(False, baseline="Gompertz", unit=unit).cb(
            x * unit, [row], on="df", alpha_ci=alpha_ci, method="lr"
        )
    assert len(caught) == 1
    assert np.ravel(got)[0] * unit == pytest.approx(exact, rel=1e-4)
    # The upper bound alone reads nothing of it
    _silently(
        _fit(False, baseline="Gompertz", unit=unit).cb,
        x * unit,
        [row],
        on="df",
        alpha_ci=alpha_ci,
        bound="upper",
    )


def test_the_lower_of_two_low_densities_is_taken():
    from surpyval.univariate.regression._likelihood_ratio import _low_density

    # A region that is the curve H = 2 h, 0.1 <= h <= 3: df = h exp(-2 h)
    # is 0.0819 at the low end and 0.0074 at the high one.
    curve = np.linspace(0.1, 3.0, 2901)

    def tangent(s, unsure=False):
        k = np.argmax(2 * curve - curve / s)
        h = curve[k]
        return (2 * h - h / s, unsure, ["search"] if unsure else []), h

    ends = {0: (0.1, False, []), 1: (3.0, False, [])}
    low, high = (h * np.exp(-2 * h) for h in (0.1, 3.0))
    wrong = (low, True, ["witness"])
    value, unsure, found = _low_density(wrong, 0.1, ends.get, tangent)
    assert value == pytest.approx(high) and not unsure and found == []
    # Where the search was, or its doubt, is the answer's own
    value, unsure, found = _low_density(
        (low, False, []), None, ends.get, lambda s: tangent(s, True)
    )
    assert value == pytest.approx(high) and unsure and found == ["search"]
    right = (high, True, ["witness"])
    assert _low_density(right, 3.0, ends.get, tangent) == right
    # A hazard that can be 0: a lowest density above 0 is short
    zero = {0: (-0.1, False, []), 1: (3.0, False, [])}
    assert _low_density((low, False, []), 0.1, zero.get, tangent) == (
        low,
        True,
        ["witness"],
    )
    # An answer still moving at the last tangent is in doubt
    value, unsure, found = _low_density(
        (0.5, False, []),
        None,
        ends.get,
        lambda s: ((np.log(1.5 * s / 0.4) - 1.5, False, []), 1.5 * s),
    )
    assert value == pytest.approx(0.4) and unsure and "search" in found
    below = (-0.2, False, [])
    assert _low_density(below, -0.1, zero.get, tangent) == below


def test_the_lower_end_of_the_density_moves_out_with_the_level():
    # 0.031088 at 99% was above the 98% bound, 0.027735.
    lower = [
        float(
            np.ravel(
                _fit(True).cb(
                    X, [[0.0, 1.8]], on="df", alpha_ci=a, method="lr"
                )
            )[0]
        )
        for a in (0.2, 0.05, 0.02, 0.01, 0.005)
    ]
    assert np.all(np.diff(lower) < 0)
    assert lower[3] == pytest.approx(0.0241036, rel=1e-5)


def _stub(monkeypatch, sides):
    """``cb`` with the sides of ``h``'s interval given: ``sides[k]`` is the
    answer (0 lower, 1 upper), and what was found where it is in doubt."""
    from surpyval.univariate.regression import _likelihood_ratio as lr

    def side(self, i, k, psi_of, key_of, kind, crit, ends):
        assert kind == "hf"
        value, found = sides[k]
        return value, found is not None, [found] if found else []

    monkeypatch.setattr(lr.RegressionLikelihoodRatio, "_own_size_side", side)


@pytest.mark.parametrize(
    "doubt, x, bound, warned",
    [
        # h is 0.126 at the estimate and its interval [0.05, 0.4]. The
        # lower bound on df can come from either end; the upper is the
        # peak, whatever the ends, where 1 / x is between them, and the
        # end nearer to it elsewhere.
        (0, 8.0, "lower", True),
        (1, 8.0, "lower", True),
        (0, 8.0, "upper", False),
        (1, 8.0, "upper", False),
        (0, 1.0, "upper", False),
        (1, 1.0, "upper", True),
        (0, 40.0, "upper", True),
        (1, 40.0, "upper", False),
    ],
)
def test_the_density_is_warned_of_as_the_hazard(
    monkeypatch, doubt, x, bound, warned
):
    from surpyval._likelihood_ratio import check

    ends = [0.05, 0.4]
    _stub(
        monkeypatch,
        [(h, "witness" if k == doubt else None) for k, h in enumerate(ends)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _fit(True).cb(x, [ROWS[0]], on="df", method="lr", bound=bound)
    f = FUNCTIONS["df"]
    low, high = (f(h, x) for h in ends)
    peak = f(1 / x, x) if 0.05 < 1 / x < 0.4 else max(low, high)
    expected = min(low, high) if bound == "lower" else peak
    np.testing.assert_allclose(got, [expected], rtol=1e-12)
    said = [str(w.message) for w in caught]
    assert len(said) == warned
    assert all(check.FOUND["witness"] in text for text in said)


@pytest.mark.parametrize("on", ["hf", "df"])
def test_a_search_that_stops_says_why(monkeypatch, on):
    # Stopped at parameters with no likelihood, the search leaves the
    # bound not found, and the warning says why.
    from surpyval.univariate.regression import _likelihood_ratio as lr

    def stopping(self, *args):
        raise ValueError(
            "The function value at x=0.1 is NaN; solver cannot continue."
        )

    monkeypatch.setattr(lr.RegressionLikelihoodRatio, "_lr_band", stopping)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _fit(True).cb(X, [ROWS[0]], on=on, method="lr", alpha_ci=0.03)
    assert np.all(np.isnan(got))
    (lost,) = [str(w.message) for w in caught]
    assert "at x = [8.0] (a search stopped at parameters" in lost
