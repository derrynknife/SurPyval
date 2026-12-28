"""The joint frailty model of recurrent and terminal events
(``surpyval.recurrent.JointFrailty``): its frailty integral, likelihood,
fits, predictions, simulation and refusals."""

import warnings

import numpy as np
import pandas as pd
import pytest
from autograd import grad
from scipy.integrate import quad
from scipy.special import gammaln
from scipy.stats import gamma as gamma_dist

from surpyval.recurrent import (
    JointFrailty,
    JointFrailtyModel,
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.joint_frailty import log_frailty_integral
from surpyval.tests._helpers import fresh_conformance_fit


def _truth():
    return JointFrailty.from_params(
        (10.0, 1.2), (20.0, 1.5), 0.5, 1.0, beta=[0.5], gamma=[0.3]
    )


def _rows(seed=1, size=150, theta=0.5, alpha=1.0, time_scale="calendar"):
    truth = JointFrailty.from_params(
        (10.0, 1.2),
        (20.0, 1.5),
        theta,
        alpha,
        beta=[0.5],
        gamma=[0.3],
        time_scale=time_scale,
    )
    Z = (np.arange(size) % 2)[:, None].astype(float)
    return truth.random(size, end=15.0, Z=Z, random_state=seed)


@pytest.fixture(scope="module")
def fitted():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return JointFrailty.fit(**_rows())


# ---------------------------------------------------------------------------
# The frailty integral
# ---------------------------------------------------------------------------
def _peaked(h, lo, hi):
    """``log int_lo^hi exp(h(w)) dw`` by scipy's adaptive quadrature on
    either side of the peak (scaled by it). The gamma frailty's left tail
    falls as ``exp((D + 1/theta) w)``, slowly for a large theta, hence the
    wide range."""
    with np.errstate(all="ignore"):
        grid = np.linspace(-60, 8, 68001)
        values = h(grid)
        peak = grid[np.nanargmax(values)]
        top = np.nanmax(values)
        total = 0.0
        for a, b in ((lo, peak), (peak, hi)):
            value, _ = quad(
                lambda w: np.exp(h(w) - top),
                a,
                b,
                epsabs=0,
                epsrel=1e-13,
                limit=4000,
            )
            total += value
    return top + np.log(total)


def _gamma_quad(D, A, B, alpha, theta):
    k = 1.0 / theta

    # in w = log u, scaled by the peak to avoid underflow
    def h(w):
        return (
            (D + k) * w
            - (A + k) * np.exp(w)
            - B * np.exp(alpha * w)
            + k * np.log(k)
            - gammaln(k)
        )

    return _peaked(h, -1000.0, 10.0)


def _lognormal_quad(D, A, B, alpha, theta):
    def h(w):
        return (
            D * w
            - A * np.exp(w)
            - B * np.exp(alpha * w)
            - w**2 / (2 * theta)
            - 0.5 * np.log(2 * np.pi * theta)
        )

    return _peaked(h, -60.0, 30.0)


CASES = [
    (0.0, 0.0, 1.0, 1.0),
    (3.0, 2.0, 0.5, 1.5),
    (10.0, 4.0, 1.0, -0.5),
    (1.0, 0.01, 3.0, 2.0),
    (40.0, 30.0, 2.0, 3.0),
    (0.0, 1e-4, 1e-3, 0.5),
]


@pytest.mark.parametrize("theta", [0.05, 0.5, 2.0, 5.0])
@pytest.mark.parametrize("D, A, B, alpha", CASES)
def test_integral_matches_adaptive_quadrature(D, A, B, alpha, theta):
    got = log_frailty_integral(D, A, B, alpha, theta, "gamma")
    assert got == pytest.approx(_gamma_quad(D, A, B, alpha, theta), abs=1e-10)
    got = log_frailty_integral(D, A, B, alpha, theta, "lognormal")
    want = _lognormal_quad(D, A, B, alpha, theta)
    assert got == pytest.approx(want, abs=1e-10)


def _mp_log_integral(D, A, B, alpha, theta, family):
    """``log int exp(h(w)) dw`` at 50 digits, split about the peak out to
    where the integrand has fallen by ``e^-80`` (the adaptive quadrature
    above starts at -1000 and is 6e-9 off for a peak only 0.009 wide)."""
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(50):
        D, A, B = mpmath.mpf(D), mpmath.mpf(A), mpmath.mpf(B)
        alpha, theta = mpmath.mpf(alpha), mpmath.mpf(theta)
        k = 1 / theta if family == "gamma" else 0

        if family == "gamma":

            def h(w):
                return (
                    (D + k) * w
                    - (A + k) * mpmath.exp(w)
                    - B * mpmath.exp(alpha * w)
                    + k * mpmath.log(k)
                    - mpmath.loggamma(k)
                )

        else:

            def h(w):
                return (
                    D * w
                    - A * mpmath.exp(w)
                    - B * mpmath.exp(alpha * w)
                    - w**2 / (2 * theta)
                    - mpmath.log(2 * mpmath.pi * theta) / 2
                )

        def slope(w):
            if family == "gamma":
                return (
                    D
                    + k
                    - (A + k) * mpmath.exp(w)
                    - alpha * B * mpmath.exp(alpha * w)
                )
            return (
                D
                - A * mpmath.exp(w)
                - alpha * B * mpmath.exp(alpha * w)
                - w / theta
            )

        # (the slope falls strictly: its root by bisection)
        lo, hi = mpmath.mpf(-40), mpmath.mpf(40)
        for _ in range(220):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
        peak = (lo + hi) / 2
        top = h(peak)

        # (h is concave: out on each side to where it has fallen by 80,
        # by doubling then bisection, with cuts at the peak's widths)
        def end(sign):
            near, far = mpmath.mpf(0), mpmath.mpf("1e-3")
            while h(peak + sign * far) > top - 80:
                near, far = far, 2 * far
            for _ in range(100):
                mid = (near + far) / 2
                near, far = (
                    (mid, far)
                    if h(peak + sign * mid) > top - 80
                    else (near, mid)
                )
            return far

        left, right = end(-1), end(1)
        cuts = [peak - left, peak, peak + right]
        for f in (1e-3, 1e-2, 0.1, 0.3, 0.6):
            cuts += [peak - f * left, peak + f * right]
        value = mpmath.quad(lambda w: mpmath.exp(h(w) - top), sorted(cuts))
        return float(top + mpmath.log(value))


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
@pytest.mark.parametrize(
    "alpha", [100.0, 108.0, 109.0, 109.5, 110.0, 115.0, 120.0, 130.0, 217.0]
)
def test_integral_of_a_unit_with_a_large_count_and_a_small_hazard(
    alpha, family
):
    # #1798: a unit with D = 113 and B = 4.8e-8 (the conformance fit's, at
    # a terminal shape of 16), whose integrand's peak is narrow and far
    # from the old Newton start for the mode: 200 steps of about 1 / alpha
    # fell short from alpha near 109, the nodes missed the peak, and the
    # gamma log-integral was 11.9603 at 109, -5578 at 110 and -3.3e20 at
    # 125, where it is 11.9618, 11.80 and 9.74 (the log-normal's, from
    # 115). Against the integral at 50 digits.
    D, A, B, theta = 113.0, 0.8960384143886208, 4.788646417085572e-08, 0.068856
    got = log_frailty_integral(D, A, B, alpha, theta, family)
    want = _mp_log_integral(D, A, B, alpha, theta, family)
    assert got == pytest.approx(want, abs=1e-10)


# (D, A, B, alpha, theta, family): a large negative alpha, whose
# curvature overflows at the old start and made Newton's step zero; a
# log-normal at alpha of 500 and 1000, whose steps of about 1 / alpha
# need bisection; a log-normal with no events and a tiny alpha, where
# the terminal term's bound on the mode does not hold
_HARD_UNITS = [
    # (D + 1 / theta below 0: a terminal event and alpha far below 0)
    (-3.0, 1.0, 0.5, -3.0, 0.5, "gamma"),
    (-100.0, 3.0, 0.2, -100.0, 1.0, "gamma"),
    (0.0, 7744.556906384349, 5.463847826622987, -100.0, 1.0, "gamma"),
    (1.0, 9356.992453187118, 1.920851120283252, -1000.0, 0.07, "gamma"),
    (3.0, 2.0, 1.0, -300.0, 0.5, "lognormal"),
    (
        113.0,
        0.8960384143886208,
        4.788646417085572e-08,
        500.0,
        0.07,
        "lognormal",
    ),
    (5.0, 1.0, 1e-3, 1000.0, 0.01, "lognormal"),
    (0.0, 0.0, 5.0, 1e-30, 1.0, "lognormal"),
    (0.0, 2.0, 50.0, 1e-6, 2.0, "lognormal"),
]


@pytest.mark.parametrize("unit", _HARD_UNITS)
def test_integral_where_the_mode_is_hard_to_find(unit):
    # #1798's review: each against the integral at 50 digits
    *args, family = unit
    got = log_frailty_integral(*args, family=family)
    want = _mp_log_integral(*args, family)
    assert got == pytest.approx(want, abs=1e-9, rel=1e-12)


def test_integral_of_units_together_is_each_alone():
    # Units of every kind in one array, each its own value: one unit's
    # mode found late (or not at all) does not change another's
    for alpha in (-100.0, 110.0):
        D = np.array([2.0, 0.0, 113.0, 3.0])
        A = np.array([1.0, 7744.556906384349, 0.8960384143886208, 0.5])
        B = np.array([0.5, 5.463847826622987, 4.788646417085572e-08, 0.2])
        together = log_frailty_integral(D, A, B, alpha, 1.0)
        alone = [
            log_frailty_integral(d, a, b, alpha, 1.0)
            for d, a, b in zip(D, A, B)
        ]
        np.testing.assert_allclose(together, alone, rtol=1e-14, atol=0)


def test_integral_of_units_with_d_plus_k_below_zero_beside_others():
    # #1798's review: a unit with D + 1 / theta below 0 made every unit
    # in its array nan. Each against the integral at 50 digits
    D, A, B = [2.0, -3.0, 1.0], [1.0, 1.0, 0.3], [0.5, 0.5, 0.2]
    got = log_frailty_integral(
        np.array(D), np.array(A), np.array(B), -3.0, 0.5
    )
    want = [
        _mp_log_integral(d, a, b, -3.0, 0.5, "gamma")
        for d, a, b in zip(D, A, B)
    ]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)


# (D, A, B, alpha, theta, family): integrands the uniform rule needs more
# than its 4000 nodes for (#1800), where it was off by up to 4e-3: the
# fuzz of #1799's review (alpha of -470 to 490, theta to 27), a log-normal
# at alpha 1000, and one that was nan before #1798 (alpha 1000, B 50)
_WIDE_UNITS = [
    (
        1.0,
        0.0,
        2.434937280572968e-07,
        -231.11921066648418,
        2.063259238971474,
        "lognormal",
    ),
    (
        0.0,
        7.945318073732046e-07,
        5.80780637397094e-06,
        -472.51679313770705,
        9.593756068002714,
        "lognormal",
    ),
    (
        0.0,
        0.0,
        0.38661071449041123,
        367.82549023413935,
        1.3720137478446108,
        "gamma",
    ),
    (
        1.0,
        0.0,
        0.0003853940397052828,
        155.82697899482812,
        7.548406002295406,
        "gamma",
    ),
    (
        0.0,
        0.0,
        0.21608600965604477,
        171.55348308845916,
        3.9889133768918192,
        "gamma",
    ),
    (
        0.0,
        0.0,
        17.516418821086734,
        489.89067975331216,
        0.39736954484515924,
        "gamma",
    ),
    (
        0.0,
        0.0,
        1.1072074022932592e-10,
        7.964619564621354,
        12.688543010256756,
        "gamma",
    ),
    (
        0.0,
        1.028349194066947,
        1.9012177982000653,
        268.2891638936836,
        27.0585043337483,
        "gamma",
    ),
    (
        0.0,
        0.0,
        5.8807216399723186e-12,
        174.47235850899713,
        27.74644170281503,
        "gamma",
    ),
    (
        0.0,
        0.0,
        3.4177341983979777e-06,
        162.78284189029128,
        11.61505426392571,
        "lognormal",
    ),
    (
        0.0,
        0.0,
        0.00018750995916252977,
        48.245044862397265,
        1.2382065630188184,
        "gamma",
    ),
    (
        2.0,
        0.0,
        0.7218254602897782,
        490.07926367786206,
        12.927978142720441,
        "lognormal",
    ),
    (
        0.0,
        0.0,
        4.855711661851454e-09,
        235.79437327993102,
        21.265964020828,
        "lognormal",
    ),
    (
        2.0,
        0.0,
        0.012794233437852843,
        466.36926401645474,
        14.074225301429644,
        "lognormal",
    ),
    (
        2.0,
        0.0,
        106.16506128046069,
        294.9489753941226,
        1.586842630668224,
        "lognormal",
    ),
    (5.0, 1.0, 1e-3, 1000.0, 1.0, "lognormal"),
    (1.0, 1e-8, 50.0, 1000.0, 1.0, "gamma"),
]


@pytest.mark.parametrize("unit", _WIDE_UNITS)
def test_integral_the_uniform_rule_cannot_resolve(unit):
    # #1800: the adaptive rule's stated tolerance, a relative error of
    # 1e-13 (``_QUAD_TOL``), met with room against the integral at 50
    # digits, and said by no warning
    *args, family = unit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = log_frailty_integral(*args, family=family)
    want = _mp_log_integral(*args, family)
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


# Integrands with the terminal term's cliff between a panel's edge and its
# first node: every node past it, an integral and an error of 0, the
# panel accepted and the sliver before the cliff lost (#1801's review: by
# up to 6e-3)
_CLIFF_UNITS = [
    (
        0.0,
        0.0,
        3.5372244900555357e-08,
        -606.9767310441232,
        182.89335379170529,
        "gamma",
    ),
    (
        0.0,
        0.062747182043006,
        0.015168096304639118,
        4285.7559634815179,
        0.22064843301957388,
        "gamma",
    ),
    (
        1.0,
        0.13164412113657809,
        8.68122924217498e-06,
        -622.07962745913881,
        122.31834875447963,
        "gamma",
    ),
    (0.0, 0.004202065260719074, 1e-08, 10000.0, 1000.0, "lognormal"),
]


@pytest.mark.parametrize("unit", _CLIFF_UNITS)
def test_integral_of_a_panel_beside_the_cliff(unit):
    *args, family = unit
    got = log_frailty_integral(*args, family=family)
    want = _mp_log_integral(*args, family)
    assert got == pytest.approx(want, rel=1e-12, abs=1e-12)


def test_integral_at_alpha_near_ten_thousand():
    # The cliff 1e-4 wide in a range of tens: units at alpha of 9800 to
    # 10200, either sign, against the integral at 50 digits
    rng = np.random.default_rng(1801)
    for k in range(16):
        family = ("gamma", "lognormal")[k % 2]
        D = float(rng.choice([0.0, 1.0, 2.0, 5.0]))
        A = float(rng.choice([0.0, 10 ** rng.uniform(-4, 1)]))
        B = float(10 ** rng.uniform(-10, 1))
        alpha = float(rng.choice([1.0, -1.0]) * rng.uniform(9800, 10200))
        theta = float(10 ** rng.uniform(-1.5, 3))
        got = log_frailty_integral(D, A, B, alpha, theta, family)
        want = _mp_log_integral(D, A, B, alpha, theta, family)
        assert got == pytest.approx(want, rel=1e-12, abs=1e-12), (
            D,
            A,
            B,
            alpha,
            theta,
            family,
        )


@pytest.mark.parametrize(
    "unit",
    [
        # Long gamma tails, the e^w term's onset in a panel's corner where
        # no node reached (#1801's review: 3.5e-10 and 7.4e-11 off)
        (
            0.0,
            2.6714242844850534e-07,
            7.0904288105940128e-08,
            2.8221156927856419,
            818.79963664323009,
        ),
        (
            0.0,
            0.004449358974548632,
            2.1413899754054197e-05,
            2.6144860879223892,
            1000.0,
        ),
    ],
)
def test_integral_of_a_long_gamma_tail(unit):
    got = log_frailty_integral(*unit)
    want = _mp_log_integral(*unit, "gamma")
    assert got == pytest.approx(want, rel=1e-12, abs=1e-14)


def test_integral_whose_range_has_no_width():
    # #1801's review: a peak narrower than the doubles at its mode (B of
    # 1e234) left the adaptive rule no panel: an error alone, -inf in an
    # array. It is the Laplace value, -2.2858991807547342e48 at 60 digits
    # (the reviewer's), alone and beside units of the uniform kind
    alpha, theta = -3.643479114650241, 769.52114932984523
    big = 1.0460558095027779e234
    alone = log_frailty_integral(0.0, 0.0, big, alpha, theta)
    assert alone == pytest.approx(-2.2858991807547342e48, rel=1e-14)
    D, A, B = [0.0, 1.0, 2.0], [0.0, 0.5, 0.3], [big, 1.0, 2.0]
    got = log_frailty_integral(
        np.array(D), np.array(A), np.array(B), alpha, theta
    )
    assert got[0] == pytest.approx(-2.2858991807547342e48, rel=1e-14)
    for k in (1, 2):
        want = _mp_log_integral(D[k], A[k], B[k], alpha, theta, "gamma")
        assert got[k] == pytest.approx(want, rel=1e-12, abs=1e-12)


def test_an_integral_not_resolved_is_said(monkeypatch):
    # #1800: where the adaptive rule meets its most panels the value is
    # computed, and said to be short of the tolerance, with what to do
    from surpyval.recurrent import joint_frailty as jf

    monkeypatch.setattr(jf, "_MAX_PANELS", 3)
    with pytest.warns(
        jf.FrailtyIntegralWarning, match="could not be resolved"
    ):
        got = log_frailty_integral(5.0, 1.0, 1e-3, 1000.0, 1.0, "lognormal")
    assert np.isfinite(got)


def test_gradient_where_the_uniform_rule_cannot_resolve():
    # The adaptive rule's nodes are held, as the uniform rule's: autograd's
    # derivative is the rule's, against finite differences
    D, A, B, family = 2.0, 0.0, 0.7218254602897782, "lognormal"

    def f(v):
        return log_frailty_integral(D, A * v[2], B * v[2], v[1], v[0], family)

    v = np.array([12.927978142720441, 490.07926367786206, 1.0])
    g = grad(f)(v)
    h = 1e-5 * np.abs(v)
    fd = [
        (f(v + h[i] * e) - f(v - h[i] * e)) / (2 * h[i])
        for i, e in enumerate(np.eye(3))
    ]
    np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("theta", [1e-9, 0.3, 4.0])
def test_gamma_integral_closed_form_at_alpha_one(theta):
    # E[u^D e^{-c u}] for a gamma frailty of mean 1, variance theta:
    # prod_{j < D} (1 + j theta) (1 + c theta)^-(1/theta + D), in a form
    # free of the cancellation of its gamma functions
    for D, c in [(0, 2.0), (3, 0.5), (12, 7.0)]:
        exact = np.sum(np.log1p(np.arange(D) * theta)) - (
            1.0 / theta + D
        ) * np.log1p(c * theta)
        got = log_frailty_integral(D, c / 2, c / 2, 1.0, theta)
        assert got == pytest.approx(exact, abs=1e-11, rel=1e-12)


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_integral_with_a_tiny_terminal_term_past_the_exponent_cap(family):
    # A unit of the conformance case where its terminal_shape profile
    # reached a shape of 141 and alpha of 961: B of 5.7e-310 (a subnormal),
    # and alpha w past 700 at the peak. B times e^(alpha w) capped at e^700
    # lost the terminal term (a gamma log-integral of 3114.1 for 700.3),
    # and the profile read a likelihood far above the fit's. The term is
    # e^(log B + alpha w); given as log_B, a B that underflows keeps it.
    mpmath = pytest.importorskip("mpmath")
    D, A, B = 961.2947285446154, 0.007762290046936185, 5.7198822288722e-310
    alpha, theta = 961.2947285446154, 0.06676425828382171
    want = _mp_log_integral(D, A, B, alpha, theta, family)
    got = log_frailty_integral(D, A, B, alpha, theta, family)
    assert got == pytest.approx(want, rel=1e-12)
    got = log_frailty_integral(
        D, A, None, alpha, theta, family, log_B=np.log(B)
    )
    assert got == pytest.approx(want, rel=1e-12)
    with mpmath.workdps(50):
        tiny = mpmath.exp(-800)
    want = _mp_log_integral(D, A, tiny, alpha, theta, family)
    got = log_frailty_integral(D, A, None, alpha, theta, family, log_B=-800.0)
    assert got == pytest.approx(want, rel=1e-12)


def test_integral_from_the_log_of_b_is_that_from_b():
    # The likelihood's form (log_B) and the plain one agree, values and
    # autograd's derivatives (log_B's chained to B's)
    import autograd.numpy as anp

    D, A = np.array([0.0, 2.0, 9.0]), np.array([0.3, 1.0, 5.0])
    B = np.array([0.2, 0.4, 1.5])
    for family in ("gamma", "lognormal"):
        for theta, alpha in [(0.7, 1.3), (2.0, -0.5)]:
            plain = log_frailty_integral(D, A, B, alpha, theta, family)
            logged = log_frailty_integral(
                D, A, None, alpha, theta, family, log_B=np.log(B)
            )
            np.testing.assert_allclose(logged, plain, rtol=1e-13)

            def f(v):
                return anp.sum(
                    log_frailty_integral(D, A, B * v[0], v[1], theta, family)
                )

            def g(v):
                return anp.sum(
                    log_frailty_integral(
                        D,
                        A,
                        None,
                        v[1],
                        theta,
                        family,
                        log_B=np.log(B) + anp.log(v[0]),
                    )
                )

            v = np.array([1.0, alpha])
            np.testing.assert_allclose(grad(g)(v), grad(f)(v), rtol=1e-10)


def test_integral_tends_to_no_frailty():
    for family in ("gamma", "lognormal"):
        small = log_frailty_integral(4.0, 1.5, 0.7, 1.3, 1e-10, family)
        assert small == pytest.approx(-2.2, abs=1e-8)
        assert log_frailty_integral(4.0, 1.5, 0.7, 1.3, 0.0, family) == -2.2


def test_integral_gradient_matches_finite_differences():
    import autograd.numpy as anp

    D = np.array([0.0, 2.0, 9.0])
    A = np.array([0.3, 1.0, 5.0])
    B = np.array([0.2, 0.4, 1.5])

    for family in ("gamma", "lognormal"):

        def f(v):
            return anp.sum(
                log_frailty_integral(D, A * v[2], B, v[1], v[0], family)
            )

        v = np.array([0.7, 1.3, 1.1])
        g = grad(f)(v)
        h = 1e-6
        fd = [(f(v + h * e) - f(v - h * e)) / (2 * h) for e in np.eye(3)]
        np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------------------
# The likelihood
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("at", [None, -1.9, -2.5])
def test_likelihood_by_direct_integration(fitted, at):
    # At the fit, and at alpha of -1.9 and -2.5, where units with a
    # terminal event have D + 1 / theta below 0 and the mode's old start
    # was nan (#1798's review: every unit nan, with no warning)
    rows = _rows()
    params = np.array(fitted.params, dtype=float)
    if at is not None:
        params[5] = at
    rs, rk, ts, tk, theta, alpha, b, g = params
    total = 0.0
    for unit in np.unique(rows["i"]):
        mine = rows["i"] == unit
        x, c, term = rows["x"][mine], rows["c"][mine], rows["terminal"][mine]
        z = rows["Z"][mine][0, 0]
        ev = x[c == 0]
        end = x[c == 1][0]
        delta = term[c == 1][0]
        er, et = np.exp(b * z), np.exp(g * z)

        def integrand(u):
            log_rec = np.sum(np.log(u * er * rk / rs * (ev / rs) ** (rk - 1)))
            log_rec -= u * er * (end / rs) ** rk
            haz = u**alpha * et * tk / ts * (end / ts) ** (tk - 1)
            log_term = delta * np.log(haz) - u**alpha * et * (end / ts) ** tk
            dens = gamma_dist.pdf(u, 1 / theta, scale=theta)
            return np.exp(log_rec + log_term) * dens

        value, _ = quad(integrand, 0, 60, epsabs=0, epsrel=1e-12, limit=500)
        total += np.log(value)
    got = fitted.log_likelihood if at is None else -fitted._neg_ll(params)
    assert got == pytest.approx(total, abs=1e-7)


def test_left_truncation_conditions_on_survival_to_entry():
    # Units seen from age 2: the events before it are not seen, nor the
    # units whose observation ended by then.
    rows = _rows(seed=4, size=60)
    ends = {k: x for k, x, c in zip(rows["i"], rows["x"], rows["c"]) if c}
    keep = (rows["x"] > 2.0) & np.array([ends[k] > 2.0 for k in rows["i"]])
    rows = {k: v[keep] for k, v in rows.items()}
    ids = np.unique(rows["i"])
    entry = np.full(ids.size, 2.0)
    model = JointFrailty.fit(**rows, tl=entry)
    rs, rk, ts, tk, theta, alpha, b, g = model.params
    total = 0.0
    for k, unit in enumerate(ids):
        mine = rows["i"] == unit
        x, c, term = rows["x"][mine], rows["c"][mine], rows["terminal"][mine]
        z = rows["Z"][mine][0, 0]
        ev = x[c == 0]
        end = x[c == 1][0]
        delta = term[c == 1][0]
        e = entry[k]
        er, et = np.exp(b * z), np.exp(g * z)

        def integrand(u):
            log_rec = np.sum(np.log(u * er * rk / rs * (ev / rs) ** (rk - 1)))
            log_rec -= u * er * ((end / rs) ** rk - (e / rs) ** rk)
            haz = u**alpha * et * tk / ts * (end / ts) ** (tk - 1)
            # from age 0: the division by the chance of reaching the
            # entry age below leaves the window's hazard
            log_term = delta * np.log(haz) - u**alpha * et * (end / ts) ** tk
            return np.exp(log_rec + log_term) * gamma_dist.pdf(
                u, 1 / theta, scale=theta
            )

        def reached(u):
            return np.exp(
                -(u**alpha) * et * (e / ts) ** tk
            ) * gamma_dist.pdf(u, 1 / theta, scale=theta)

        num, _ = quad(integrand, 0, 60, epsabs=0, epsrel=1e-12, limit=500)
        den, _ = quad(reached, 0, 60, epsabs=0, epsrel=1e-12, limit=500)
        total += np.log(num) - np.log(den)
    assert model.log_likelihood == pytest.approx(total, abs=1e-7)


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------
def test_fit_recovers_and_is_verified(fitted):
    assert fitted.maximum == "not proven"
    assert fitted.parameter_names == [
        "recurrent_scale",
        "recurrent_shape",
        "terminal_scale",
        "terminal_shape",
        "theta",
        "alpha",
        "recurrent: coef_0",
        "terminal: coef_0",
    ]
    se = fitted.standard_errors()
    z = (fitted.params - _truth().params) / se
    assert np.all(np.abs(z) < 3.5)


def test_gap_time_scale_and_lognormal():
    rows = _rows(seed=2, time_scale="gap")
    model = JointFrailty.fit(**rows, time_scale="gap")
    assert model.maximum == "not proven"
    assert model.time_scale == "gap"
    z = (model.params - _truth().params) / model.standard_errors()
    assert np.all(np.abs(z) < 3.5)
    with pytest.raises(ValueError, match="gap"):
        model.mcf(5.0, [1.0])
    ln = JointFrailty.fit(**_rows(seed=3), family="lognormal")
    assert ln.maximum == "not proven" and ln.family == "lognormal"


def test_ignoring_the_terminal_event_biases_the_rate(fitted):
    rows = _rows()
    naive = ProportionalIntensityNHPP.fit(
        rows["x"], rows["Z"], i=rows["i"], c=rows["c"]
    )
    # The joint model's marginal recurrent rate at z = 1 against the
    # model that treats the terminal event as independent censoring: the
    # frail units leave early, so the naive fit sees too few events.
    joint = float(fitted.cif(15.0, [1.0]))
    assert float(naive.cif(15.0, [1.0])) < joint
    assert float(_truth().cif(15.0, [1.0])) == pytest.approx(joint, rel=0.25)


def test_units_and_covariate_origin(fitted):
    rows = _rows()
    scaled = JointFrailty.fit(**{**rows, "x": rows["x"] * 24.0})
    np.testing.assert_allclose(
        scaled.params[[0, 2]], fitted.params[[0, 2]] * 24.0, rtol=1e-5
    )
    np.testing.assert_allclose(
        np.delete(scaled.params, [0, 2]),
        np.delete(fitted.params, [0, 2]),
        rtol=1e-5,
        atol=1e-7,
    )
    moved = JointFrailty.fit(**{**rows, "Z": rows["Z"] + 100.0})
    np.testing.assert_allclose(
        moved.params[4:], fitted.params[4:], rtol=1e-5, atol=1e-7
    )
    assert moved.log_likelihood == pytest.approx(
        fitted.log_likelihood, abs=1e-6
    )


def test_aliased_column():
    rows = _rows(seed=5, size=80)
    Z = np.c_[rows["Z"], rows["Z"] * 2]
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = JointFrailty.fit(**{**rows, "Z": Z})
    assert np.isnan(model.beta[1]) and np.isnan(model.gamma[1])
    np.testing.assert_array_equal(model.aliased, [1])
    assert np.isnan(model.standard_errors()[[7, 9]]).all()


def test_fit_from_df_names_coefficients(fitted):
    rows = _rows()
    df = pd.DataFrame(
        {
            "age": rows["x"],
            "unit": rows["i"],
            "c": rows["c"],
            "died": rows["terminal"],
            "load": rows["Z"][:, 0],
        }
    )
    model = JointFrailty.fit_from_df(
        df, "age", "unit", "c", "died", Z_cols="load"
    )
    assert model.parameter_names[-2:] == ["recurrent: load", "terminal: load"]
    np.testing.assert_allclose(model.params, fitted.params, rtol=1e-6)


def test_init_far_away_still_reaches_maximum(fitted):
    start = fitted.params.copy()
    start[0] *= 1e6
    model = JointFrailty.fit(**_rows(), init=start)
    np.testing.assert_allclose(model.params, fitted.params, rtol=1e-5)


def test_no_frailty_boundary():
    rows = _rows(seed=11, size=60, theta=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = JointFrailty.fit(**rows)
    if model.theta == 0.0:
        assert any("boundary" in str(w.message) for w in caught)
        assert np.isnan(model.alpha)
        tests = model.frailty_tests()
        assert tests.loc["theta = 0", "p"] == 1.0
    else:
        assert model.frailty_tests().loc["theta = 0", "p"] > 0.01


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def test_marginal_survival_closed_form():
    model = JointFrailty.from_params((10.0, 1.2), (20.0, 1.0), 0.5, 1.0)
    x = np.array([0.0, 5.0, 20.0, 60.0])
    H = x / 20.0
    np.testing.assert_allclose(model.sf(x), (1 + 0.5 * H) ** -2, rtol=1e-12)
    np.testing.assert_allclose(model.hf(x), 0.05 / (1 + 0.5 * H), rtol=1e-12)
    np.testing.assert_allclose(model.Hf(x), -np.log(model.sf(x)), rtol=1e-12)
    np.testing.assert_allclose(
        model.df(x), model.hf(x) * model.sf(x), rtol=1e-12
    )
    np.testing.assert_allclose(model.sf(x, frailty=2.0), np.exp(-2 * H))


def test_mcf_by_simulation():
    model = JointFrailty.from_params(
        (10.0, 1.2), (20.0, 1.5), 0.8, 1.5, beta=[0.4], gamma=[0.2]
    )
    sims = model.random(40000, end=12.0, Z=[1.0], random_state=7)
    events = sims["c"] == 0
    for t in (4.0, 8.0, 12.0):
        mean = np.sum(sims["x"][events] <= t) / 40000
        assert float(model.mcf(t, [1.0])) == pytest.approx(mean, rel=0.03)
    # The terminal event stops recurrences: the mcf is below the cif
    assert model.mcf(12.0, [1.0]) < model.cif(12.0, [1.0])
    died = sims["terminal"][sims["c"] == 1]
    assert float(model.ff(12.0, [1.0])) == pytest.approx(died.mean(), abs=0.01)


def _log_moment(D, H, alpha, theta, family):
    """``log E[u^D exp(-u^alpha H)]`` by scipy's adaptive quadrature over
    ``w = log u`` either side of the peak, found on a grid wide enough for
    the peak far out at a large ``H`` (``_peaked``'s ends at -60 and 8 are
    not)."""
    if family == "gamma":
        k = 1.0 / theta

        def log_g(w):
            return k * np.log(k) - gammaln(k) + k * w - k * np.exp(w)

    else:

        def log_g(w):
            return -(w**2) / (2 * theta) - 0.5 * np.log(2 * np.pi * theta)

    def h(w):
        with np.errstate(all="ignore"):
            return D * w + log_g(w) - np.exp(np.clip(alpha * w, -700, 700)) * H

    grid = np.linspace(-500.0, 30.0, 53001)
    values = h(grid)
    peak, top = grid[np.nanargmax(values)], np.nanmax(values)
    total = 0.0
    for a, b in ((-np.inf, peak), (peak, np.inf)):
        total += quad(
            lambda w: np.exp(h(w) - top),
            a,
            b,
            epsabs=0,
            epsrel=1e-13,
            limit=400,
        )[0]
    return top + np.log(total)


def _mcf_by_quadrature(model, x, frailty=None):
    """``E[N(x)]`` by scipy's adaptive quadrature over the log of age, with
    the inner expectation ``E[u exp(-u^alpha H)]`` by ``_log_moment`` (in
    log space): independent of ``model._mcf``."""
    rs, rk, ts, tk, theta, alpha = model.params[:6]

    def log_g(H):
        if frailty is not None:
            return np.log(frailty) - frailty**alpha * H
        return _log_moment(1.0, max(H, 1e-300), alpha, theta, model.family)

    def f(z):
        H = np.exp(tk * (z - np.log(ts)))
        return np.exp(np.log(rk) + rk * (z - np.log(rs)) + log_g(H))

    # where the integrand matters: up to the terminal scale and well past
    # it (it falls as a power of age, or faster, beyond)
    top = min(np.log(x), np.log(ts) + 40.0 / tk)
    cuts = [c for c in np.log(ts) + np.array([-3.0, 0.0, 3.0]) if c < top]
    total, lo = 0.0, -np.inf
    for hi in cuts + [top]:
        total += quad(f, lo, hi, epsabs=0, epsrel=1e-12, limit=400)[0]
        lo = hi
    return total


_MCF_MODELS = [
    ((10.0, 1.2), (20.0, 1.5), 0.5, 1.0, "gamma"),
    ((10.0, 1.2), (20.0, 1.5), 2.0, 0.3, "gamma"),
    ((10.0, 0.6), (20.0, 3.0), 0.5, 1.0, "gamma"),
    ((5.0, 2.0), (50.0, 0.8), 1.0, 1.0, "lognormal"),
    ((10.0, 1.2), (20.0, 1.5), 0.2, 2.5, "lognormal"),
]


@pytest.mark.parametrize("rec, term, theta, alpha, family", _MCF_MODELS)
def test_mcf_levels_off_past_the_terminal_event(
    rec, term, theta, alpha, family
):
    # Once every unit has reached the terminal event no more events
    # accrue: the expected count rises to a limit and stays there. Until
    # 0.28 a fixed rule over [0, x] lost the integrand far past the
    # terminal ages and the count went wrong there (3.682, 5.47 and 1.5e-4
    # in the conformance fit at 1e4, 1e6 and 1e8 times its terminal scale,
    # for a limit of 3.683).
    model = JointFrailty.from_params(rec, term, theta, alpha, family=family)
    x = term[0] * np.logspace(-4, 8, 400)
    for frailty in (None, 0.7):
        m = model.mcf(x, frailty=frailty)
        assert np.all(np.isfinite(m)) and np.all(np.diff(m) >= 0)
        assert m[-1] == m[-2]
        assert m[-1] == pytest.approx(
            _mcf_by_quadrature(model, 1e300, frailty), rel=1e-10
        )


@pytest.mark.parametrize("rec, term, theta, alpha, family", _MCF_MODELS)
def test_mcf_by_quadrature_in_the_ordinary_range(
    rec, term, theta, alpha, family
):
    # The ages of the data: the values of 0.27 to 1e-10 (it had them to
    # about 5e-15, but 7e-11 for the lognormal model with the steep
    # recurrent shape)
    model = JointFrailty.from_params(rec, term, theta, alpha, family=family)
    for t in np.array([0.05, 0.5, 1.0, 2.0]) * term[0]:
        assert float(model.mcf(t)) == pytest.approx(
            _mcf_by_quadrature(model, t), rel=1e-10
        )


def test_mcf_of_the_conformance_fit_far_out():
    from surpyval.tests.conformance.registry_fixtures import joint_frailty_data

    d = joint_frailty_data()
    model = JointFrailty.fit(
        x=d["x"], i=d["i"], c=d["c"], terminal=d["terminal"], Z=d["Z"]
    )
    scale = model.params[2]
    x = scale * np.logspace(-2, 8, 300)
    for z in ([0.0], [1.0]):
        m = model.mcf(x, z)
        assert np.all(np.diff(m) >= 0)
        # Within 1e-5 of the limit from 100 times the scale (the count
        # still creeps up, as a power of age, with a gamma frailty): it
        # was 5.47 and 1.5e-4 at 1e6 and 1e8 times the scale
        assert m[np.searchsorted(x, 100 * scale)] == pytest.approx(
            m[-1], rel=1e-5
        )
    assert float(model.mcf(1e8 * scale, [0.0])) == pytest.approx(
        3.682916, abs=1e-6
    )


def test_mcf_limit_by_simulation():
    # Followed until every unit has reached its terminal event: the mean
    # count of events is the mcf's limit.
    model = JointFrailty.from_params(
        (10.0, 1.2), (20.0, 1.5), 0.8, 1.5, beta=[0.4], gamma=[0.2]
    )
    sims = model.random(40000, end=1e7, Z=[1.0], random_state=11)
    assert np.all(sims["terminal"][sims["c"] == 1] == 1)
    mean = np.sum(sims["c"] == 0) / 40000
    assert float(model.mcf(1e7, [1.0])) == pytest.approx(mean, rel=0.03)
    assert float(model.mcf(1e300, [1.0])) == pytest.approx(
        float(model.mcf(1e7, [1.0])), rel=1e-5
    )


def test_terminal_functions_far_out():
    # sf, hf and df of the terminal event far past its ages, against the
    # frailty integrals by quadrature (in log space, so they do not
    # underflow)
    for family in ("gamma", "lognormal"):
        model = JointFrailty.from_params(
            (10.0, 1.2), (20.0, 1.5), 0.5, 1.3, family=family
        )
        for x in (200.0, 2e4, 2e8):
            H = (x / 20.0) ** 1.5
            h0 = 1.5 / 20.0 * (x / 20.0) ** 0.5
            log_s = _log_moment(0.0, H, 1.3, 0.5, family)
            hf = h0 * np.exp(_log_moment(1.3, H, 1.3, 0.5, family) - log_s)
            assert float(model.sf(x)) == pytest.approx(np.exp(log_s), rel=1e-9)
            assert float(model.Hf(x)) == pytest.approx(-log_s, rel=1e-10)
            assert float(model.hf(x)) == pytest.approx(hf, rel=1e-9)
            assert float(model.df(x)) == pytest.approx(
                hf * np.exp(log_s), rel=1e-9
            )


def test_conditional_predictions_and_frailties(fitted):
    assert len(fitted.frailties) == 150
    values = np.array(list(fitted.frailties.values()))
    # The posterior means average about 1 (the frailty's mean)
    assert np.mean(values) == pytest.approx(1.0, abs=0.15)
    u = values[0]
    assert float(fitted.cif(10.0, [1.0], frailty=u)) == pytest.approx(
        u * float(fitted.cif(10.0, [1.0]))
    )


def test_bounds_contain_estimates(fitted):
    for name in ("cif", "iif", "mcf", "sf"):
        cb = getattr(fitted, name + "_cb")([2.0, 8.0], [1.0])
        est = getattr(fitted, name)([2.0, 8.0], [1.0])
        assert np.all(cb[:, 0] < est) and np.all(est < cb[:, 1])
    for name in ("theta", "alpha"):
        wald = fitted.param_cb(name)
        lr = fitted.param_cb(name, method="lr")
        est = getattr(fitted, name)
        assert wald[0] < est < wald[1]
        assert lr[0] < est < lr[1]


def test_well_identified_lr_bounds_are_unchanged(fitted):
    # The bounds the searches gave in 0.27, each the first crossing of
    # the profile
    want = {
        ("theta", 0.05): [0.264095475012, 0.911073995334],
        # (the upper end from the one side search, the walk, #1629: the
        # reference profile, scripts/refactor/lr_reference.py, is 5.7e-9
        # above the critical value there and 2.6e-8 below it at the
        # region search's 1.056309291055, both within _LR_NOISE, 1e-6)
        ("theta", 0.01): [0.196886866437, 1.0563092925958149],
        ("alpha", 0.05): [0.732155138087, 3.92024961485],
        ("alpha", 0.01): [0.518119690297, 5.547221426304],
    }
    for (name, alpha_ci), bounds in want.items():
        got = fitted.param_cb(name, alpha_ci=alpha_ci, method="lr")
        np.testing.assert_allclose(got, bounds, rtol=1e-9)


@pytest.fixture(scope="module")
def flat_alpha():
    """The conformance fixture's fit (60 units), on which the profile of
    ``alpha`` is flat: its deviance rises to 2.96 and stays there, to
    1e-10, from ``alpha`` = 20 out to 1e10 (and from -2 out to -1e10)."""
    from surpyval.tests.conformance.registry_fixtures import joint_frailty_data

    d = joint_frailty_data()
    return JointFrailty.fit(
        x=d["x"], i=d["i"], c=d["c"], terminal=d["terminal"], Z=d["Z"]
    )


def test_flat_profile_gives_open_ends(flat_alpha, monkeypatch):
    # Until 0.28 the search reported finite ends far out where the
    # likelihood could no longer be solved, which moved with the platform
    # and the interpreter (-1.6e31 and 9.3e6 at 95%; -4e12 or 1.6e31 at
    # 99% on x86-64 Linux, the 99% interval not containing the 95% one),
    # after a minute or more each. Where the critical value is above the
    # plateau both ends are open; where it is
    # below it (a one-sided 95% bound: 2.71) the profile crosses it.
    from surpyval._likelihood_ratio import engine

    # The work, counted: profile solves on each side of alpha's estimate
    solves = {-1: 0, 1: 0}
    profile = engine.LikelihoodRatioSearches._profile_neg_ll
    names = list(flat_alpha.parameter_names)
    a, estimate = names.index("alpha"), flat_alpha.alpha

    def counted(self, idx, value, path=None, only=None):
        if idx == a:
            solves[int(np.sign(value - estimate))] += 1
        return profile(self, idx, value, path=path, only=only)

    monkeypatch.setattr(
        engine.LikelihoodRatioSearches, "_profile_neg_ll", counted
    )
    # (Since #1629 the plateau is the walk's levelling off, which shows
    # the deviance stays below the critical value to the edge: the edge
    # of the space, without a warning, as for every model.)
    for alpha_ci in (0.01, 0.05):
        got = flat_alpha.param_cb("alpha", alpha_ci=alpha_ci, method="lr")
        assert got[0] == -np.inf and got[1] == np.inf
    for bound, want in (("lower", -np.inf), ("upper", np.inf)):
        got = flat_alpha.param_cb(
            "alpha", alpha_ci=0.01, bound=bound, method="lr"
        )
        assert got.tolist() == [want]
    # The work is bounded (#1690): each side's walk stops where a crossing
    # could no longer be shown in double precision (alpha 1e8 times its
    # estimate's scale, 39 solves), the deviance at the end of the
    # coordinate is solved once (1 more), and the other levels reuse both;
    # without the stop the walks took 80 solves a side and the side search
    # 63 more a side at every level (389 s). The count is the check, the
    # same on every machine: a time limit here (60 s, once a backstop)
    # measured the runner, and the same work took 52 to 73 s on hosted
    # x86-64 runners in one run.
    assert solves == {-1: 40, 1: 40}
    lower = flat_alpha.param_cb("alpha", bound="lower", method="lr")[0]
    upper = flat_alpha.param_cb("alpha", bound="upper", method="lr")[0]
    assert -1.0 < lower < flat_alpha.alpha < 9.0 < upper < 10.0


def test_lr_bound_on_the_edge_of_the_space_is_the_edge(flat_alpha):
    # theta's profile stays below the critical value down to theta = 0:
    # the lower bound is 0 itself (it was 2.2e-308, the end of the
    # search's coordinate); the upper bound is unchanged
    got = flat_alpha.param_cb("theta", alpha_ci=0.05, method="lr")
    assert got[0] == 0.0
    assert got[1] == pytest.approx(0.6489965790, rel=1e-8)


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
@pytest.mark.parametrize(
    "theta, alpha",
    [
        (0.3, 1.5),
        (0.3, 80.0),
        (2.0, -1.0),
        (1e-5, 1.5),
        (1e-9, 1.5),
        (0, 1.5),
        (1e-8, 40.0),
        (1e-8, 1000.0),
        (1e-9, -1000.0),
        (1e-13, 1000.0),
        (1e-13, 10000.0),
        (0, 1000.0),
    ],
)
def test_lr_gradient_is_the_likelihoods(flat_alpha, family, theta, alpha):
    # #1837: the searches take the likelihood's own gradient. At theta = 0,
    # the end of its range, and just above it, the slope in theta is into
    # the range (autograd reads 0 there, and 24,652 at 1e-18). How near 0
    # is near depends on alpha: with one step of 1e-6 for every alpha the
    # slope was 11% off, or of the wrong sign, at 1000.
    from surpyval.recurrent.joint_frailty import (
        _Likelihood,
        _LikelihoodGradient,
    )

    fit = flat_alpha._lik
    lik = _Likelihood(fit.units, fit.Z, family)
    at = np.array(flat_alpha.params)
    at[4], at[5] = theta, alpha
    got = _LikelihoodGradient(lik)(at)
    for j, value in enumerate(at):
        size = max(abs(value), 0.1)
        h = 1e-4 * size
        if j == 4:
            # (the likelihood changes with alpha^2 theta)
            h = 1e-4 * max(theta, 0.1 / max(1.0, alpha**2))
        steps = np.arange(3) * h if j == 4 and theta < h else [-h, 0, h]
        f = []
        for by in steps:
            there = at.copy()
            there[j] += by
            f.append(float(lik(there)))
        want = (
            (4 * f[1] - f[2] - 3 * f[0]) / (2 * h)
            if steps[0] == 0
            else (f[2] - f[0]) / (2 * h)
        )
        assert got[j] == pytest.approx(
            want, rel=1e-5, abs=1e-4 / size
        ), flat_alpha.parameter_names[j]


def test_only_a_verified_fit_is_searched_by_the_gradient(flat_alpha):
    # A fit of 20 units "unverified" at a terminal shape of 5862: its 80%
    # lower end is 1.4938 by differences, as in 0.34 (139 s), and came out
    # as 0, with a warning, by the gradient.
    import pickle

    assert flat_alpha.maximum == "not proven"
    assert flat_alpha._region().neg_ll_grad is not None
    other = pickle.loads(pickle.dumps(flat_alpha))
    other.maximum, other._lr_region = "unverified", None
    assert other._region().neg_ll_grad is None


def test_lr_bound_far_out_on_alpha_stays_open():
    # The review of #1837: with a step in theta that did not follow alpha
    # (above), alpha's upper end here was 1,016,928. Its profile levels off
    # at 3.737, below the critical value, 3.750.
    r = np.random.default_rng(0)
    x, i, c, terminal = [], [], [], []
    for unit in range(40):
        v = np.exp(1.5 * r.normal())
        life = 8 * (r.exponential() / v) ** 0.5
        end = min(life, 6.0)
        events = np.sort(r.uniform(0, end, r.poisson(0.4 * end)))
        x += [*events, end]
        i += [unit] * (len(events) + 1)
        c += [0] * len(events) + [1]
        terminal += [0] * len(events) + [int(life <= 6)]
    model = JointFrailty.fit(x=x, i=i, c=c, terminal=terminal)
    assert model.maximum == "not proven"
    with pytest.warns(RuntimeWarning, match="'alpha' has no upper end"):
        upper = model.param_cb(
            "alpha", alpha_ci=0.0264, bound="upper", method="lr"
        )
    assert upper.tolist() == [np.inf]


def test_lr_bound_takes_the_gradient(flat_alpha):
    # #1837: with differences in place of the gradient this bound took
    # 7,730 likelihoods, and ended at the same number.
    region = flat_alpha._region()
    asked = {"neg_ll": 0, "neg_ll_grad": 0}
    kept = {name: getattr(region, name) for name in asked}

    def counted(name):
        def count(theta):
            asked[name] += 1
            return kept[name](theta)

        return count

    try:
        for name in asked:
            setattr(region, name, counted(name))
        got = flat_alpha.param_cb("terminal_shape", bound="lower", method="lr")
    finally:
        for name in asked:
            setattr(region, name, kept[name])
    assert got == pytest.approx([0.83104097320], rel=1e-8)
    assert 0 < asked["neg_ll_grad"] < asked["neg_ll"] < 1500


def test_frailty_tests(fitted):
    tests = fitted.frailty_tests()
    assert list(tests.index) == ["theta = 0", "alpha = 0"]
    assert tests.loc["theta = 0", "p"] < 0.01
    assert (tests["statistic"] >= 0).all()


# ---------------------------------------------------------------------------
# Simulation and serialisation
# ---------------------------------------------------------------------------
def test_random_seeding():
    a = _truth().random(10, end=15.0, Z=[1.0], random_state=3)
    b = _truth().random(10, end=15.0, Z=[1.0], random_state=3)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    np.random.seed(1)
    c = _truth().random(10, end=15.0, Z=[1.0])
    np.random.seed(1)
    d = _truth().random(10, end=15.0, Z=[1.0])
    np.testing.assert_array_equal(c["x"], d["x"])


def test_round_trip(fitted):
    again = JointFrailtyModel.from_dict(fitted.to_dict())
    x = np.array([1.0, 5.0, 12.0])
    for name in ("cif", "iif", "mcf", "sf", "hf"):
        np.testing.assert_array_equal(
            getattr(again, name)(x, [1.0]), getattr(fitted, name)(x, [1.0])
        )
    np.testing.assert_allclose(
        again.param_cb("theta"), fitted.param_cb("theta"), rtol=1e-12
    )
    assert again.frailties == fitted.frailties
    with pytest.raises(ValueError, match="data"):
        again.param_cb("theta", method="lr")
    with pytest.raises(ValueError, match="data"):
        again.frailty_tests()


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------
def _small():
    return {
        "x": [2.0, 5.0, 9.0, 3.0, 8.0],
        "i": [1, 1, 1, 2, 2],
        "c": [0, 0, 1, 0, 1],
        "terminal": [0, 0, 1, 0, 0],
    }


@pytest.mark.parametrize(
    "change, match",
    [
        ({"terminal": None}, "'terminal' is needed"),
        ({"i": None}, "'i' is needed"),
        ({"c": [0, 0, 0, 0, 1]}, "exactly one row with c=1"),
        ({"c": [0, 2, 1, 0, 1]}, "Left- and interval-censored"),
        ({"terminal": [1, 0, 1, 0, 0]}, "recurrent-event rows"),
        ({"x": [2.0, 50.0, 9.0, 3.0, 8.0]}, "after the end"),
        ({"x": [2.0, np.nan, 9.0, 3.0, 8.0]}, "missing values"),
        ({"terminal": [0, 0, 0, 0, 0]}, "No unit had the terminal event"),
        ({"Z": [0.0, 1.0, 0.0, 1.0, 1.0]}, "same on every row"),
        ({"family": "weibull"}, "'family'"),
        ({"time_scale": "age"}, "'time_scale'"),
        ({"init": [1.0, 2.0]}, "'init' must have 6"),
    ],
)
def test_refusals(change, match):
    with pytest.raises(ValueError, match=match):
        JointFrailty.fit(**{**_small(), **change})


def test_gap_refuses_entry_and_zero_gaps():
    with pytest.raises(ValueError, match="time_scale='gap'"):
        JointFrailty.fit(**_small(), tl=1.0, time_scale="gap")
    tied = {**_small(), "x": [2.0, 2.0, 9.0, 3.0, 8.0]}
    with pytest.raises(ValueError, match="gap of 0"):
        JointFrailty.fit(**tied, time_scale="gap")


def test_lr_bound_of_a_model_with_no_distribution_family():
    # A region over a bare likelihood has no distribution, so the
    # searches' family hooks (edge limits, search scales) find none: the
    # GeneralizedF edge work made them read ``region.dist``, which broke
    # every ``param_cb(method="lr")`` of this model, the shared-frailty
    # and the semi-parametric models. The numbers are the docstring's.
    from surpyval.recurrent import JointFrailty

    truth = JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 0.5, 1.0)
    rows = truth.random(150, end=15.0, random_state=3)
    model = JointFrailty.fit(**rows)
    np.testing.assert_allclose(
        model.param_cb("alpha", method="lr"), [0.06, 2.57], atol=0.005
    )


# A crossing the frailty integral cannot resolve is not kept (#1690). The
# conformance fit's terminal_shape profile is level at about 5.1 out to a
# shape of 50, with alpha growing with it (34.5 at 5, 71.6 at 10, 108 at
# 15). Until #1798 the integral's mode was wrong past alpha near 109, the
# profile jumped (D 5.23 to 894) and the walk read a crossing of 40.47
# (1e-10) at 49.514 on a branch of that error. The references are an
# independent profile: scipy's trust-exact on autograd's exact gradient
# and Hessian of the likelihood, by continuation from the estimate.

# The engine's point at its old crossing: terminal_shape 49.5137 and the
# other parameters there
_CROSSING = np.array(
    [
        5.1811,
        1.3204,
        8.0075,
        49.513704676785444,
        1.4683,
        64.373,
        -0.013533,
        -12.930,
    ]
)


@pytest.fixture(scope="module")
def conformance_fit():
    from surpyval.tests._helpers import fresh_conformance_fit

    return fresh_conformance_fit("JointFrailty")


def test_the_frailty_integral_reports_where_it_cannot_resolve(
    conformance_fit, monkeypatch
):
    # The guard binds where a mode is not found (here, with one step
    # allowed), and not at the fit, nor at the old crossing, which the
    # integral now resolves
    from surpyval.recurrent import joint_frailty as jf

    lik = conformance_fit._neg_ll
    hits = jf.guard_hits()
    lik(np.asarray(conformance_fit._p(), dtype=float))
    lik(_CROSSING)
    assert jf.guard_hits() == hits
    monkeypatch.setattr(jf, "_MODE_STEPS", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lik(_CROSSING)
    assert jf.guard_hits() > hits


@pytest.mark.parametrize(
    "shape, deviance",
    [
        (5.0, 5.019286),
        (10.0, 5.090562),
        (17.8512, 5.102594),
        (21.166, 5.103996),
        (30.0, 5.105645),
        (49.513704676785444, 5.106617),
    ],
)
def test_the_terminal_shape_profile_is_level(conformance_fit, shape, deviance):
    # Out to the old crossing at 49.514, below 40.47 (1e-10) and 6.63
    # (99%): those bounds open
    region = conformance_fit._region()
    nll = region._profile_neg_ll(3, shape)
    got = 2.0 * (nll - region._lr_reference_nll())
    assert got == pytest.approx(deviance, abs=1e-4)


def test_the_terminal_scale_lower_bound_at_1e10_is_a_crossing(
    conformance_fit,
):
    # The engine's one-sided 1e-10 lower bound on terminal_scale,
    # 1.2185252509991016 (dev read 1.2637, on #1798's error; the record at
    # 7bc24db3 read 0): the profile, solved there from the estimate (as
    # along a path from 20, to 1e-6), is 40.466658, the critical value
    # chi2.isf(2e-10, 1), and rises through it (40.33 at 1.2307, 40.64 at
    # 1.2063). It read 1.2223740069640614 while the frailty integral lost
    # its terminal term where B underflows and alpha is large: the
    # profile there stopped short of its valley, at 40.4667; it is
    # 40.4327 (at a terminal_shape of 4.2e4, a likelihood confirmed at 50
    # digits)
    from scipy.stats import chi2

    region = conformance_fit._region()
    nll = region._profile_neg_ll(2, 1.2185252509991016)
    got = 2.0 * (nll - region._lr_reference_nll())
    assert got == pytest.approx(chi2.isf(2e-10, 1), abs=1e-4)


# Points the conformance fit's likelihood-ratio searches reached, where the
# frailty integral lost its terminal term (B of 5.7e-310 times e^(alpha w)
# capped at e^700) and the likelihood read far above the fit's: on the
# terminal_shape profile (-2050.5) and on the terminal coefficient's
# (-125186). Those bounds said the profile rose above the fitted maximum
# and the fit was not the maximum. The references are at 50 digits
# (scripts/reference/joint_frailty_maximum.py).
_OLD_PROFILE_POINTS = [
    (
        [
            11.024740044807167,
            1.1838712453492566,
            28.093524497713016,
            141.30120633301385,
            0.06676425828382171,
            961.2947285446154,
            0.44574181400399204,
            7.178119384602282,
        ],
        363.35395788427586,
    ),
    (
        [
            11.469585546435033,
            1.1901337804943763,
            29.39174854466767,
            1756.7717274533431,
            0.01680481965231221,
            2889.623213402316,
            0.6185322351699994,
            -4.0959366806657735,
        ],
        2569.3716932444618,
    ),
]


@pytest.mark.parametrize("point, neg_ll", _OLD_PROFILE_POINTS)
def test_the_likelihood_where_a_profile_rose_above_the_fit(
    conformance_fit, point, neg_ll
):
    lik = conformance_fit._neg_ll
    got = lik(np.array(point))
    assert got == pytest.approx(neg_ll, rel=1e-12)
    assert got > lik(np.asarray(conformance_fit._p(), dtype=float))


#: The conformance case's maximum by an independent maximisation (the
#: likelihood written from the rows alone, multi-start Nelder-Mead, the
#: value by scipy's adaptive quadrature at 1e-13;
#: scripts/reference/joint_frailty_maximum.py): every start reached it.
_INDEPENDENT_MAXIMUM = (
    [
        11.365755910972315,
        1.1846580961212878,
        31.96226581493398,
        1.19927724666877,
        0.19565876264822535,
        1.5435498073481795,
        0.4700811247495008,
        0.24281496150592155,
    ],
    360.67715222397334,
)


def test_the_conformance_fit_is_the_maximum(conformance_fit):
    params, neg_ll = _INDEPENDENT_MAXIMUM
    assert conformance_fit.maximum == "not proven"
    assert conformance_fit.neg_ll() == pytest.approx(neg_ll, abs=1e-9)
    np.testing.assert_allclose(conformance_fit.params, params, rtol=1e-6)


def test_a_crossing_the_integral_cannot_resolve_is_not_confirmed(
    conformance_fit, monkeypatch
):
    # Where the root's own search meets the guard (here every mode not
    # found, with one step allowed), its check says so, and no crossing
    from surpyval._likelihood_ratio.search import _LRPath
    from surpyval.recurrent import joint_frailty as jf

    region = conformance_fit._region()
    coords, _ = region._lr_coords()
    free = [j for j in range(8) if j != 3]
    w = coords[3].to_u(_CROSSING[3])
    path = _LRPath()
    path.add(w, np.array([coords[j].to_u(_CROSSING[j]) for j in free]))
    monkeypatch.setattr(jf, "_MODE_STEPS", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outcome, d, low = region._lr_confirm_root(
            3, coords[3], path, w, 40.4655
        )
    assert outcome == "guard" and np.isnan(d) and low is None


def test_a_fit_that_meets_a_mode_not_found_says_so_once(monkeypatch):
    # #1798's review: a fit's searches silence RuntimeWarnings, and each
    # trial step that meets an unfound mode would warn for itself. The
    # fit says it once, at its end, outside them, with the count
    from surpyval.recurrent import joint_frailty as jf

    monkeypatch.setattr(jf, "_MODE_STEPS", 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        JointFrailty.fit(**_rows(size=40))
    said = [
        w for w in caught if issubclass(w.category, jf.FrailtyIntegralWarning)
    ]
    assert len(said) == 1
    message = str(said[0].message)
    assert "evaluations" in message and "alpha from" in message
    assert "init=" in message and "method='wald'" in message


@pytest.mark.parametrize(
    "steps, kwargs",
    [
        (4, {"method": "lr", "bound": "upper"}),
        (5, {"method": "bootstrap", "n_boot": 3, "random_state": 1}),
    ],
    ids=["lr", "bootstrap"],
)
def test_a_bound_that_meets_a_mode_not_found_says_so_once(
    conformance_fit, monkeypatch, steps, kwargs
):
    # param_cb says it once, at its end, however many evaluations of the
    # profile or the refits met one (#1985's review)
    import pickle

    from surpyval.recurrent import joint_frailty as jf

    # (a copy: the searches keep the values they compute on the model)
    model = pickle.loads(pickle.dumps(conformance_fit))
    monkeypatch.setattr(jf, "_MODE_STEPS", steps)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.param_cb("recurrent: coef_0", **kwargs)
    said = [
        w for w in caught if issubclass(w.category, jf.FrailtyIntegralWarning)
    ]
    assert len(said) == 1


def test_a_trial_step_outside_the_level_is_not_said(
    conformance_fit, monkeypatch
):
    # The modes that 5 steps do not find are at trial steps of a deviance of
    # 8.7 and more, where the level allows 2.7: the bound does not rest on
    # them, and is the same. (The warning named parameters that read as the
    # bound's own: 0.34 against dev, a cif_cb.)
    import pickle

    from surpyval.recurrent import joint_frailty as jf

    model = pickle.loads(pickle.dumps(conformance_fit))
    monkeypatch.setattr(jf, "_MODE_STEPS", 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        upper = model.param_cb("recurrent: coef_0", method="lr", bound="upper")
    assert upper == pytest.approx([0.9032382779], rel=1e-8)


@pytest.mark.parametrize(
    "shift, value, said",
    [
        # inside the level, its likelihood imprecise
        ({}, "likelihood", True),
        # outside it
        ({"recurrent: coef_0": 5.0}, "likelihood", False),
        # no likelihood, among the parameters the level allows, and far out
        ({}, "nan", True),
        ({"terminal_shape": 1e54}, "nan", False),
        # a function of the parameters, not a likelihood
        ({}, "function", True),
    ],
)
def test_what_a_search_says_of_its_frailty_integrals(
    conformance_fit, shift, value, said
):
    from surpyval.recurrent import joint_frailty as jf

    region = conformance_fit._region()
    region._lr_neg_ll(region.params)
    at = np.array(region.params)
    for name, by in shift.items():
        at[list(conformance_fit.parameter_names).index(name)] += by

    def imprecise(params):
        jf._not_found(1, (1.0, 1.0, 1.0), 1.0, 1.0, resolved=False)
        if value == "function":
            return np.array([1.0])
        return (
            np.nan if value == "nan" else float(conformance_fit._lik(params))
        )

    heard = []
    token = jf._NOT_FOUND.set(heard)
    try:
        with jf._said_of_the_region(region, 0.05, "two-sided"):
            jf._at_trial(imprecise, at)
    finally:
        jf._NOT_FOUND.reset(token)
    assert bool(heard) is said


def test_a_divergent_unit_is_nan_alone():
    # #1799's review: a unit with D + 1 / theta below 0 and no terminal
    # term (B of 0) has a divergent integral, nan, silently; the others in
    # its array keep their values, against the integral at 50 digits
    D, A, B = [2.0, -3.0, 1.0], [1.0, 1.0, 0.3], [0.5, 0.0, 0.2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = log_frailty_integral(
            np.array(D), np.array(A), np.array(B), -3.0, 0.5
        )
    assert np.isnan(got[1])
    want = [
        _mp_log_integral(D[k], A[k], B[k], -3.0, 0.5, "gamma") for k in (0, 2)
    ]
    np.testing.assert_allclose(got[[0, 2]], want, rtol=0, atol=1e-10)


def test_the_cumulative_hazard_says_a_mode_not_found_once(monkeypatch):
    # #1799's review: Hf evaluates the integral more than once, and said it
    # for each; once per call, as the other predictions
    from surpyval.recurrent import joint_frailty as jf

    model = JointFrailty.from_params((10.0, 1.2), (20.0, 1.0), 0.5, 1.0)
    monkeypatch.setattr(jf, "_MODE_STEPS", 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.Hf(np.array([5.0, 20.0]))
    said = [
        w for w in caught if issubclass(w.category, jf.FrailtyIntegralWarning)
    ]
    assert len(said) == 1


def test_a_call_in_another_thread_keeps_its_own_warning(monkeypatch):
    # #1799's review: the collection of a public call is the call's own
    # (a context variable): an integral in another thread, while it runs,
    # says its warning itself, not into the call's
    import threading

    from surpyval.recurrent import joint_frailty as jf

    monkeypatch.setattr(jf, "_MODE_STEPS", 1)
    inside, release = threading.Event(), threading.Event()

    @jf._summarising_not_found
    def held():
        inside.set()
        release.wait(30)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        other = threading.Thread(target=held)
        other.start()
        inside.wait(30)
        log_frailty_integral(113.0, 0.896, 4.79e-8, 109.5, 0.069)
        said_here = len(caught)
        release.set()
        other.join(30)
    assert said_here == 1


def test_a_mode_not_found_is_said_and_has_no_value(monkeypatch):
    # #1798: where the mode's search stops short the integral has no
    # value (nan), with a warning naming the unit, alpha and what to do,
    # never a value from a mode it did not find
    from surpyval.recurrent import joint_frailty as jf

    monkeypatch.setattr(jf, "_MODE_STEPS", 1)
    with pytest.warns(
        jf.FrailtyIntegralWarning, match="could not find"
    ) as caught:
        got = log_frailty_integral(113.0, 0.896, 4.79e-8, 109.5, 0.069)
    assert np.isnan(got)
    message = str(caught[0].message)
    assert "alpha = 109.5" in message and "D = 113" in message
    assert "init=" in message and "method='wald'" in message
    # and only that unit has none: an easy unit beside it keeps its value
    monkeypatch.setattr(jf, "_MODE_STEPS", 4)
    D, A, B = np.array([0.0, 113.0]), np.array([1.0, 0.896]), 4.79e-8
    with pytest.warns(jf.FrailtyIntegralWarning, match="could not find"):
        both = log_frailty_integral(D, A, B, 109.5, 0.069)
    assert np.isnan(both[1])
    want = _mp_log_integral(0.0, 1.0, 4.79e-8, 109.5, 0.069, "gamma")
    assert both[0] == pytest.approx(want, abs=1e-10)


def test_2043_an_unconfirmed_bound_names_the_bootstrap(monkeypatch):
    # The warning named no method to check the bound with. (The check after
    # each search is made to fail, which leaves its bound unconfirmed.)
    from surpyval._likelihood_ratio import check

    def fails(*args):
        raise check.Unchecked

    model = fresh_conformance_fit("JointFrailty")
    monkeypatch.setattr(check, "check_side", fails)
    for bound in (
        lambda: model.param_cb("theta", method="lr", bound="upper"),
        lambda: model.sf_cb([3.0], [0.0], method="lr", bound="upper"),
    ):
        with pytest.warns(RuntimeWarning, match="not confirmed") as rec:
            bound()
        assert len(rec) == 1
        said = str(rec[0].message)
        assert said.endswith("Check it with method='bootstrap'.")


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
@pytest.mark.parametrize("alpha", [-0.5, 0.0, 1.0])
def test_every_unit_has_the_terminal_event_in_the_end(family, alpha):
    # (nan at an infinite age, taken for a missing one)
    model = JointFrailty.from_params(
        (10.0, 1.2), (20.0, 1.5), 0.5, alpha, family=family
    )
    ages = [5.0, np.inf, np.nan]
    for frailty in (None, 0.7):
        sf = model.sf([5.0, np.inf], frailty=frailty)
        assert sf[0] == model.sf([5.0], frailty=frailty)[0] and sf[1] == 0
        np.testing.assert_array_equal(
            model.sf(ages, frailty=frailty)[1:], [0.0, np.nan]
        )
        np.testing.assert_array_equal(
            model.ff(ages, frailty=frailty)[1:], [1.0, np.nan]
        )
        np.testing.assert_array_equal(
            model.Hf(ages, frailty=frailty)[1:], [np.inf, np.nan]
        )


def test_bounds_on_the_terminal_event_at_an_infinite_age():
    truth = JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 0.5, 1.0)
    model = JointFrailty.fit(**truth.random(60, end=15.0, random_state=3))
    bounds = model.sf_cb([10.0, np.inf])
    np.testing.assert_array_equal(bounds[:1], model.sf_cb([10.0]))
    np.testing.assert_array_equal(bounds[1], [0.0, 0.0])
    for bound in ("lower", "upper"):
        assert model.sf_cb([10.0, np.inf], bound=bound)[1] == 0.0
