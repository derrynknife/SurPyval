"""Gradients of the incomplete gamma/beta primitives have the shape of the
argument they are taken with respect to, whatever the broadcasting."""

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad, hessian
from scipy.special import gammaincc

from surpyval import Gamma
from surpyval.utils.autograd_gamma_compat import (
    betainc,
    betaincln,
    gammainc,
    gammainccln,
    gammaincln,
)

A = np.array([0.7, 1.5, 2.5, 4.0])
X01 = np.array([0.1, 0.3, 0.6, 0.9])
X = np.array([0.4, 1.2, 2.0, 3.5])


def _fd(f, v, h=1e-6):
    return (f(v + h) - f(v - h)) / (2 * h)


@pytest.mark.parametrize("func", [gammainc, gammaincln, gammainccln])
def test_gamma_family_scalar_argument_against_array_partner(func):
    # scalar x, array a (the NegativeBinomial-style call that used to fail)
    g = grad(lambda x: anp.sum(func(A, x)))(1.3)
    assert np.shape(g) == ()
    assert g == pytest.approx(_fd(lambda x: np.sum(func(A, x)), 1.3), rel=1e-5)
    # scalar a, array x
    g = grad(lambda a: anp.sum(func(a, X)))(1.7)
    assert np.shape(g) == ()
    assert g == pytest.approx(_fd(lambda a: np.sum(func(a, X)), 1.7), rel=1e-4)
    # array a, array x: elementwise
    g = grad(lambda a: anp.sum(func(a, X)))(A)
    assert g.shape == A.shape


@pytest.mark.parametrize("func", [betainc, betaincln])
def test_beta_family_scalar_argument_against_array_partners(func):
    g = grad(lambda p: anp.sum(func(A, A + 1.0, p)))(0.4)
    assert np.shape(g) == ()
    assert g == pytest.approx(
        _fd(lambda p: np.sum(func(A, A + 1.0, p)), 0.4), rel=1e-5
    )
    for k in (0, 1):

        def f(s, k=k):
            args = [A, A + 1.0, X01]
            args[k] = s
            return anp.sum(func(*args))

        g = grad(f)(1.9)
        assert np.shape(g) == ()
        assert g == pytest.approx(_fd(f, 1.9), rel=1e-4)


def test_second_derivatives_keep_their_shapes():
    # Hessian through the traced shape-derivative with a scalar parameter
    # against array data, and a mixed parameter/x pair
    def f(v):
        return anp.sum(betainc(v[0], A + 1.0, v[1] * X01))

    h = hessian(f)(np.array([1.5, 0.8]))
    assert h.shape == (2, 2)
    assert np.all(np.isfinite(h))
    assert h[0, 1] == pytest.approx(h[1, 0], rel=1e-3, abs=1e-8)


# -- each side of an incomplete function only where it is needed ----------


def _incomplete_logs():
    import surpyval.utils.autograd_gamma_compat as agc

    rng = np.random.default_rng(5)
    n = 4000
    a = np.exp(rng.uniform(-6, 6, n))
    b = np.exp(rng.uniform(-6, 6, n))
    x = np.exp(rng.uniform(-12, 3, n))
    u = np.r_[rng.uniform(0, 1, n - 5), 0.0, 1.0, 1.5, np.nan, 1e-300]
    a[:4] = np.nan, 0.0, 1e-300, 1e300
    x[4:8] = np.nan, 0.0, 1e-300, 800.0
    with np.errstate(all="ignore"):
        return _logs(agc, a, b, x, u)


def _logs(agc, a, b, x, u):
    return [
        agc._gammaincln_raw(a, x),
        agc._gammainccln_raw(a, x),
        agc._beta_logs(a, b, u, upper=False),
        agc._beta_logs(a, b, u, upper=True),
        np.array(
            [
                agc._gammainccln_raw(2.0, 1e-4),
                agc._gammaincln_raw(3.0, 40.0),
                agc._beta_logs(2.0, 3.0, 0.9999, True),
                agc._beta_logs(2.0, 3.0, 1e-4, False),
            ]
        ),
    ]


def test_the_complement_is_computed_where_it_is_used(monkeypatch):
    # log Q(a, x) used P(a, x) only where P is small (log1p(-P)), but both
    # were computed everywhere, each as costly as the other: 37% of a
    # censored Gamma fit at 1e5 rows. Now the other side is computed only
    # where it can be that small, and every value is the same to the bit
    # as with both sides everywhere.
    import surpyval.utils.autograd_gamma_compat as agc

    new = _incomplete_logs()
    monkeypatch.setattr(agc, "_NEAR_ONE", -np.inf, raising=False)
    # (the incomplete beta's memo would give the first call's values back:
    # each point must be computed again under the changed constant)
    agc._clear_memos()
    both = _incomplete_logs()
    for got, expected in zip(new, both):
        np.testing.assert_array_equal(got, expected)

    monkeypatch.undo()
    sizes = []
    gammainc = agc._sc_gammainc

    def counted(a, x):
        sizes.append(np.size(x))
        return gammainc(a, x)

    monkeypatch.setattr(agc, "_sc_gammainc", counted)
    x = np.linspace(0.5, 20.0, 1000)
    agc._gammainccln_raw(2.5, x)
    # P is computed only where Q is above _NEAR_ONE (0.89: the log of Q is
    # log1p(-P) where P is below 0.1), 18 of the 1000 points here
    near = int(np.sum(gammaincc(2.5, x) > agc._NEAR_ONE))
    assert near == 18
    assert sum(sizes) == near


@pytest.mark.parametrize("func", [gammainc, gammaincln, gammainccln])
@pytest.mark.parametrize("x", [1e-8, 1e-40, 1e-3, 50.0])
def test_634_the_hessian_is_finite_and_symmetric_at_a_small_x(func, x):
    # The mixed derivative in a and x was a difference in x of a
    # difference in a, whose step in x (at least 1e-7) reached a negative
    # x below 2e-7: nan, in every entry of a Hessian through x (a GammaAFT
    # whose coefficients ran off, its censored rows at x ~ 1e-10). It is
    # now the difference in a of the analytic x-derivative.
    H = hessian(lambda v: func(v[0], v[1]))(np.array([3.04, x]))
    assert np.all(np.isfinite(H))
    assert H[0, 1] == pytest.approx(H[1, 0], rel=1e-5)
    # against central differences of the analytic x-derivative's a-step
    g = grad(lambda v: func(v[0], v[1]))
    h = 1e-5
    mixed = (g(np.array([3.04 + h, x]))[1] - g(np.array([3.04 - h, x]))[1]) / (
        2 * h
    )
    assert H[0, 1] == pytest.approx(mixed, rel=1e-4)


# (a, x, d log P / da, d log Q / da), mpmath to 200 digits
_SHAPE_DERIVATIVES = [
    (0.5, 1.0, -0.46260460128909919, 2.4783167800959613),
    (3.0, 5.0, -0.12988301934579997, 0.91208180308075389),
    (0.05, 22.0, -1.7246321268286373e-11, 23.630836283427879),
    (2.0, 2.2, -0.43017998070682501, 0.78306381087611433),
    (20.0, 0.1, -5.3233367808916811, 1.9893098575756317e-38),
    (7.0, 12.0, -0.035373596580522695, 0.7365996841729115),
]


@pytest.mark.parametrize("a, x, d_log_p, d_log_q", _SHAPE_DERIVATIVES)
def test_797_shape_derivatives_are_exact(a, x, d_log_p, d_log_q):
    # The shape derivatives of log P and log Q were five-point differences,
    # up to 4e-9 off (at a = 0.5, x = 1); carried along the series and the
    # continued fraction they are within rounding (#797).
    assert grad(gammaincln, 0)(a, x) == pytest.approx(d_log_p, rel=1e-13)
    assert grad(gammainccln, 0)(a, x) == pytest.approx(d_log_q, rel=1e-13)


@pytest.mark.parametrize(
    "a, x, log_q, d_log_q_dx",
    [
        # mpmath, 340 digits
        (1e-281, 0.3, -647.1254840645738, -2.7265736224619905),
        (1e-300, 0.3, -690.8746008314606, -2.7265736224619905),
        (1e-300, 1e-300, -684.2385489328826, -1.448858947168743e297),
        (1e-281, 7.0, -656.092809339715, -1.1280472712483274),
        # either side of where the asymptotic series takes over
        (1e-300, 49.0, -743.6871656637468, -1.0200151370411086),
        (1e-281, 51.0, -701.9772981879481, -1.0192442526486212),
    ],
)
def test_the_log_of_a_q_that_is_small_for_its_shape(a, x, log_q, d_log_q_dx):
    # Q is below 1e-280 for its shape, not for its x: the series for a large
    # x gave -649.5 at the first (a truncated Gamma's likelihood rose by
    # hundreds there)
    assert gammainccln(a, x) == pytest.approx(log_q, rel=1e-15)
    slope = grad(lambda v: gammainccln(a, v))(x)
    assert slope == pytest.approx(d_log_q_dx, rel=1e-12)


@pytest.mark.parametrize(
    "a, x, d_log_q",
    [
        # mpmath, 400 digits
        (9e-9, 0.1, 111111110.59925835),
        (1e-12, 0.5, 1000000000000.5241),
        (1e-14, 0.1, 99999999999999.488),
        (1e-14, 1, 100000000000001.02),
        (1e-16, 1e-20, 9999999999999977.5),
        (1e-30, 0.99, 9.9999999999999992e29),
        (1e-300, 1e-3, 9.9999999999999997e299),
    ],
)
def test_the_shape_derivative_of_log_q_at_a_shape_next_to_0(a, x, d_log_q):
    # Through 1 - P, which is 0 to rounding there: 2 to 7% off at a shape of
    # 1e-14, and nan or 0 from 1e-16 down (#2043)
    slope = grad(gammainccln, 0)
    assert slope(a, x) == pytest.approx(d_log_q, rel=2e-15)
    # (and among rows of ordinary shapes)
    many = grad(lambda v: anp.sum(gammainccln(v, x)))(np.array([a, 0.7]))
    assert many[0] == slope(a, x) and many[1] == slope(0.7, x)


@pytest.mark.parametrize(
    "a, x, in_shape, mixed",
    [
        # mpmath, 80 digits
        (1e-12, 0.5, -1.0e24, 1.386994301377821),
        (1e-7, 0.3, -100000000000001.31, 2.196637481276756),
        (2.05e-7, 0.5, -23795359904819.973, 1.3869942231636367),
        (1e-5, 2.0, -10000000001.585051, 0.40366458770777454),
        (1e-3, 1e-6, -999986.27584122838, 502480.73274905855),
        (1e-3, 0.8, -1000001.48715021, 0.91177350703883035),
        (0.05, 30.0, -401.53142772049211, 0.032346000384522168),
    ],
)
def test_the_second_shape_derivatives_of_log_q_at_a_small_shape(
    a, x, in_shape, mixed
):
    # Differences with a step of 1e-7 or more: nan below 2e-7, and 1.2e14
    # for -2.4e13 at 2.05e-7 (#2043)
    first = grad(gammainccln, 0)
    assert grad(first, 0)(a, x) == pytest.approx(in_shape, rel=1e-14)
    assert grad(first, 1)(a, x) == pytest.approx(mixed, rel=1e-13)
    # (and among rows of ordinary shapes)
    many = grad(lambda v: anp.sum(first(v[0], x) + first(v[1], x)))
    assert many(np.array([a, 0.7]))[0] == grad(first, 0)(a, x)


@pytest.mark.parametrize(
    "a, x, in_shape, mixed",
    [
        # mpmath, 80 digits
        (1e-12, 0.5, -0.9001060611767788, 1.2130613194263438),
        (1e-7, 0.3, -1.1442706754384626, 2.4693942066914816),
        (1e-3, 1e-6, -1.6425312018582416, 999999.0019975015),
        (1e-3, 0.8, -0.6295442983600145, 0.5624073594459928),
        (0.0168, 2.5, -0.08946050188204838, 0.03451944476260621),
        (0.09, 9.0, -9.603080984295283e-05, 2.1637802615691102e-05),
        (0.09, 12.0, -4.174726668494175e-06, 8.465043824135517e-07),
        (0.05, 30.0, -3.1530804362911395e-14, 4.538506854743074e-15),
    ],
)
def test_the_second_shape_derivatives_of_log_p_at_a_small_shape(
    a, x, in_shape, mixed
):
    # Differences until #2043: nan below 2e-7, and up to 1e-8 off above
    first = grad(gammaincln, 0)
    assert grad(first, 0)(a, x) == pytest.approx(in_shape, rel=1e-9)
    assert grad(first, 1)(a, x) == pytest.approx(mixed, rel=1e-13)
    # (and among rows of ordinary shapes)
    many = grad(lambda v: anp.sum(first(v[0], x) + first(v[1], x)))
    assert many(np.array([a, 0.7]))[0] == grad(first, 0)(a, x)


@pytest.mark.parametrize(
    "shape, curvature", [(1e-3, 1.5431496463789), (1e-5, 1.5425629679743)]
)
def test_a_truncated_gammas_curvature_at_a_small_shape(shape, curvature):
    # What is left of the density's 10 / shape^2 when the truncation's are
    # taken from it (mpmath): the differences left 1.42 at 1e-3, and a
    # variance of the shape from 0.3 to 2.4 times its own, with no warning
    x = [10.4, 18.0, 10.8, 7.5, 7.6, 7.3, 9.2, 14.4, 25.0, 8.1]
    data = Gamma.fit(x, tl=6.5).surv_data

    def neg_ll(a):
        return Gamma._neg_ll_func(data, a, 0.124, 0.0, 0.0, 1.0)

    assert grad(grad(neg_ll))(shape) == pytest.approx(curvature, abs=1e-5)


def test_a_truncated_gammas_likelihood_is_level_as_its_shape_falls_to_0():
    # exp(-beta x) / x over E1(beta tl) in the limit
    model = Gamma.fit([10.4, 18.0, 10.8, 7.5, 7.6, 7.3, 9.2, 14.4], tl=6.9)
    data = model.surv_data
    held = [
        Gamma._neg_ll_func(data, a, 0.18, 0.0, 0.0, 1.0)
        for a in (1e-30, 1e-250, 1e-281, 1e-300, 1e-307)
    ]
    assert held == pytest.approx([held[0]] * 5, rel=1e-11)


@pytest.mark.parametrize(
    "a, x",
    [
        (0.02, 0.5),
        (0.5, 1.0),
        (1.64, 0.4),
        (9.7, 2.0),
        (9.7, 14.0),
        (150.0, 160.0),
        (1000.0, 900.0),
    ],
)
def test_the_second_shape_derivative_of_p(a, x):
    # A second difference of P: 1.4% off at the first, 4e-4 at the second
    # and 4e-6 at (9.7, 14) (#2043), and more of a truncated curvature
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(80):
        h = mpmath.mpf(10) ** -20
        low, at, high = (
            mpmath.gammainc(mpmath.mpf(a) + k * h, 0, x, regularized=True)
            for k in (-1, 0, 1)
        )
        exact = float((low - 2 * at + high) / h**2)
    assert grad(grad(gammainc, 0), 0)(a, x) == pytest.approx(exact, rel=1e-8)


def variance_of_the_shape(model, neg_ll):
    """The exact one at a Gamma fit's parameters: the inverse of the second
    differences of ``neg_ll`` in 50 digits."""
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(50):
        a, b = (mpmath.mpf(float(v)) for v in model.params)
        eps = mpmath.mpf(10) ** -12

        def at(i, j):
            return neg_ll(mpmath, a * (1 + i * eps), b * (1 + j * eps))

        aa = (at(1, 0) - 2 * at(0, 0) + at(-1, 0)) / (a * eps) ** 2
        bb = (at(0, 1) - 2 * at(0, 0) + at(0, -1)) / (b * eps) ** 2
        corners = at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)
        ab = corners / (4 * a * b * eps**2)
        return float(bb / (aa * bb - ab**2))


def window_neg_ll(x, tl, tr):
    def neg_ll(mpmath, a, b):
        times = [mpmath.mpf(float(v)) for v in x]
        seen = mpmath.gammainc(a, b * tl, b * tr)
        logs = (a - 1) * sum(map(mpmath.log, times)) - b * sum(times)
        return len(x) * (mpmath.log(seen) - a * mpmath.log(b)) - logs

    return neg_ll


def test_the_covariance_of_a_doubly_truncated_gamma():
    # Verified, without a warning, and the shape's variance 11% short
    rng = np.random.default_rng(10064)
    shape, n = 10 ** rng.uniform(-0.5, 1.5), int(rng.choice([30, 100, 300]))
    x = rng.gamma(shape, 10, n)
    tl, tr = np.quantile(
        x, [0.05 + 0.25 * rng.random(), 0.75 + 0.2 * rng.random()]
    )
    x = x[(x > tl) & (x < tr)]
    model = Gamma.fit(x, tl=tl, tr=tr)
    assert model.maximum == "not proven"
    exact = variance_of_the_shape(model, window_neg_ll(x, tl, tr))
    assert model.covariance()[0, 0] == pytest.approx(exact, rel=1e-3)


@pytest.mark.parametrize("low", [True, False])
def test_the_covariance_of_a_truncated_gamma_with_a_large_shape(low):
    # The second difference of P is the nearer one there: from the exact
    # first derivative the variance was 11% off with both ends
    shape = 1e5
    x = np.random.default_rng(0).gamma(shape, 1.0, 400)
    tl = shape - shape**0.5 if low else 0.0
    tr = shape + shape**0.5
    x = x[(x > tl) & (x < tr)]
    model = Gamma.fit(x, tr=tr, **({"tl": tl} if low else {}))
    assert model.maximum == "not proven"
    exact = variance_of_the_shape(model, window_neg_ll(x, tl, tr))
    assert model.covariance()[0, 0] == pytest.approx(exact, rel=3e-3)


def test_the_covariance_of_an_interval_censored_gamma():
    # Its likelihood is of P too: up to 6e-4 off
    x = np.random.default_rng(3).gamma(12.0, 10, 100)
    low = np.floor(x / 25) * 25
    model = Gamma.fit(np.column_stack([low, low + 25]), c=np.full(100, 2))

    def neg_ll(mpmath, a, b):
        return -sum(
            int(n)
            * mpmath.log(
                mpmath.gammainc(a, b * v, b * (v + 25), regularized=True)
            )
            for v, n in zip(*np.unique(low, return_counts=True))
        )

    exact = variance_of_the_shape(model, neg_ll)
    assert model.covariance()[0, 0] == pytest.approx(exact, rel=1e-6)
