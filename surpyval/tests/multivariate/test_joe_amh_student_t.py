"""The Joe, Ali-Mikhail-Haq and Student-t copulas (#157).

References: vinecopulib (pyvinecopulib 1.0.0, the C++ library of the
VineCopula authors) for the Joe and Student-t primitives at integer
``nu``; R's mvtnorm 1.2.4 ``pmvt(algorithm = TVPACK())`` (Genz's exact
bivariate t, integer ``nu``) and mpmath (30 digits) for the t copula CDF
at non-integer ``nu``; Nelsen (2006) for the AMH closed forms. The
recovery study (200 replications) is in the #157 report.
"""

import json
import warnings

import numpy as np
import pytest
from scipy.integrate import dblquad, quad
from scipy.optimize import minimize
from scipy.special import gammaln, stdtrit
from scipy.stats import norm

import surpyval as surv
from surpyval import LogNormal, Weibull
from surpyval.multivariate import (
    AMH,
    Clayton,
    Copula,
    Gaussian,
    Joe,
    StudentT,
)
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData
from surpyval.utils.no_maximum import fit_anyway

MARGINS = [Weibull.from_params([10.0, 2.0]), LogNormal.from_params([2.5, 0.5])]
FAMILIES = [(Joe, [2.86]), (AMH, [-0.7]), (AMH, [1.0]), (StudentT, [0.6, 3.5])]
IDS = ["Joe", "AMH-neg", "AMH-bound", "StudentT"]

# (u, v, cdf, h1 = dC/du, pdf) from vinecopulib
JOE_REF = {
    2.86: [
        (
            0.001,
            0.3,
            0.0006392230619209904,
            0.6390083350795757,
            1.4739182763604843,
        ),
        (0.3, 0.7, 0.2863766693480011, 0.9339520136565735, 0.6044985686998486),
        (0.9, 0.95, 0.8953908105235665, 0.9194275691173983, 4.145663113029136),
        (
            0.99,
            0.05,
            0.04999989999337817,
            2.8601891076424374e-05,
            0.000600961027070218,
        ),
    ],
    8.0: [
        (
            0.001,
            0.3,
            0.0009421613368102433,
            0.9419701658623135,
            0.6629292621889679,
        ),
        (
            0.3,
            0.7,
            0.2999061999150807,
            0.9989969532269337,
            0.026721164955093298,
        ),
        (0.9, 0.95, 0.8999512551188328, 0.996594501539881, 0.5428919471850618),
    ],
}
T_REF = {
    (0.5, 4.0): [
        (
            0.001,
            0.3,
            0.000839358674844297,
            0.8283487001487583,
            0.23533818888987051,
        ),
        (0.3, 0.7, 0.2614278367278644, 0.8310146901493509, 0.8317621445478687),
        (0.9, 0.95, 0.8742134179432227, 0.8896278602291718, 2.568396454334045),
        (
            0.99,
            0.05,
            0.04960997924784135,
            0.0295122574283102,
            0.3930560643291821,
        ),
    ],
    (0.95, 2.0): [
        (
            0.001,
            0.3,
            0.0009929488416042657,
            0.9927349110887886,
            0.0035652791682492823,
        ),
        (
            0.3,
            0.7,
            0.2979414267530941,
            0.9886188216105971,
            0.09260861566765269,
        ),
        (
            0.9,
            0.95,
            0.8977662378288648,
            0.9617050852017421,
            2.6296244771149127,
        ),
    ],
}


@pytest.mark.parametrize("theta", sorted(JOE_REF))
def test_joe_against_vinecopulib(theta):
    for u, v, cdf, h1, pdf in JOE_REF[theta]:
        assert float(Joe.cdf(u, v, theta)) == pytest.approx(cdf, rel=1e-10)
        assert float(Joe.du(u, v, theta)) == pytest.approx(h1, rel=1e-10)
        assert float(Joe.dv(v, u, theta)) == pytest.approx(h1, rel=1e-10)
        assert float(Joe.pdf(u, v, theta)) == pytest.approx(pdf, rel=1e-10)
    tau = {2.86: 0.5004853110353475, 8.0: 0.7832540438417558}[theta]
    upper = {2.86: 0.7257482366866286, 8.0: 0.9094922673347423}[theta]
    assert Joe.kendall_tau(theta) == pytest.approx(tau, rel=1e-13)
    assert Joe.tail_dependence(theta) == pytest.approx((0.0, upper))


def test_joe_tau_through_theta_two():
    # The digamma form is 0/0 at theta = 2, where tau = 2 - pi^2 / 6
    assert Joe.kendall_tau(2.0) == pytest.approx(2 - np.pi**2 / 6, rel=1e-14)
    around = [Joe.kendall_tau(2.0 + d) for d in (-2e-4, -5e-5, 5e-5, 2e-4)]
    assert np.all(np.diff(around) > 0)
    assert Joe.kendall_tau(1.0) == pytest.approx(0.0, abs=1e-15)


def test_joe_lower_corner_keeps_relative_accuracy():
    # C ~ u v near the lower corner: the bracket A = 1 - a b is formed as
    # log1p(-a b), not as 1 minus a number near 1
    for theta in (1.5, 4.0, 30.0):
        c = float(Joe.cdf(1e-9, 2e-9, theta))
        exact = -np.expm1(
            np.log1p(
                -(-np.expm1(theta * np.log1p(-1e-9)))
                * (-np.expm1(theta * np.log1p(-2e-9)))
            )
            / theta
        )
        assert c == pytest.approx(exact, rel=1e-12)
        assert c == pytest.approx(1e-9 * 2e-9 * theta, rel=1e-6)


def test_amh_closed_forms():
    # Nelsen (2006): tau in [-0.1817, 1/3], rho in [-0.2711, 0.4784]
    assert AMH.kendall_tau(1.0) == pytest.approx(1 / 3, rel=1e-14)
    assert AMH.kendall_tau(-1.0) == pytest.approx(
        5 / 3 - 8 / 3 * np.log(2), rel=1e-14
    )
    assert AMH.spearman_rho(1.0) == pytest.approx(
        12 * 2 * np.pi**2 / 6 - 3 * 13, rel=1e-13
    )
    for theta in (-1.0, -0.5, -0.05, 0.0, 0.03, 0.3, 0.95):
        assert AMH.kendall_tau(theta) == pytest.approx(
            Copula.kendall_tau(AMH, theta), abs=1e-12
        )
        assert AMH.spearman_rho(theta) == pytest.approx(
            Copula.spearman_rho(AMH, theta), abs=1e-12
        )


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_amh_series_meets_the_closed_form(side):
    edge = AMH._SERIES_THETA * side
    for f in (AMH.kendall_tau, AMH.spearman_rho):
        below = f(edge * (1 - 1e-9))
        above = f(edge * (1 + 1e-9))
        assert below == pytest.approx(above, rel=1e-8)


def test_amh_tail_dependence_only_at_its_upper_bound():
    assert AMH.tail_dependence(0.99) == (0.0, 0.0)
    assert AMH.tail_dependence(1.0) == (0.5, 0.0)
    # theta = 1 is the Clayton copula with theta = 1
    u, v = np.array([0.01, 0.4, 0.9]), np.array([0.2, 0.5, 0.95])
    np.testing.assert_allclose(AMH.cdf(u, v, 1.0), Clayton.cdf(u, v, 1.0))
    np.testing.assert_allclose(AMH.pdf(u, v, 1.0), Clayton.pdf(u, v, 1.0))


# (nu, rho, u, v, C): mvtnorm TVPACK (integer nu), mpmath (others)
T_CDF = [
    (4.0, 0.7, 0.2, 0.8, 0.19440077048264917),
    (1.0, -0.9, 0.99, 0.999, 0.98904564537532458),
    (30.0, 0.999, 0.001, 0.05, 0.001000000000000061),
    (2.0, 0.95, 0.05, 0.3, 0.049397466890737943),
    (0.6, 0.4, 0.97, 0.99, 0.96652085230536600231),
    (0.6, -0.6, 0.05, 0.3, 0.011353760455675627051),
    (2.5, 0.9, 0.9, 0.2, 0.19933795518588622415),
    (7.3, -0.6, 0.97, 0.99, 0.96003914500480798401),
]


@pytest.mark.parametrize("nu, rho, u, v, expected", T_CDF)
def test_t_cdf_against_exact_values(nu, rho, u, v, expected):
    got = float(StudentT.cdf(u, v, rho, nu))
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert float(StudentT.cdf(v, u, rho, nu)) == pytest.approx(got, abs=1e-12)


def test_550_t_cdf_takes_no_quantile_per_node(monkeypatch):
    # The CDF integrates over the closed-form t_2 (Cauchy) scale: two t
    # quantiles per point, where the integral over s took one at each of
    # its 210 nodes (70% of a censored fit).
    from surpyval.multivariate.parametric.copula import elliptical

    counted = []
    quantile = elliptical.StudentTCopula._quantile

    def spy(nu, p, q):
        counted.append(np.size(p))
        return quantile(nu, p, q)

    monkeypatch.setattr(
        elliptical.StudentTCopula, "_quantile", staticmethod(spy)
    )
    u = np.linspace(0.01, 0.99, 50)
    for nu in (1.3, 4.0):
        counted.clear()
        StudentT.cdf(u, u[::-1], 0.6, nu)
        assert sum(counted) == 2 * u.size


@pytest.mark.parametrize("nu", [1.0, 1.3, 2.0, 2.5, 4.0, 9.4, 50.0, 1e6])
@pytest.mark.parametrize("rho", [-0.9, -0.3, 0.2, 0.72, 0.9])
def test_550_t_cdf_matches_the_converged_integral(nu, rho, monkeypatch):
    # Against the integral over s with a rule eight times as fine (the
    # converged value), on [1e-4, 1 - 1e-4]
    from surpyval.multivariate.parametric.copula import elliptical

    grid = np.array([1e-4, 0.01, 0.2, 0.5, 0.7, 0.95, 1 - 1e-4])
    u, v = (g.ravel() for g in np.meshgrid(grid, grid))
    got = StudentT.cdf(u, v, rho, nu)
    fine = elliptical._tanh_sinh(1 / 128, 4.5)
    for name, value in zip(("_TS_Z", "_TS_ZC", "_TS_W"), fine):
        monkeypatch.setattr(elliptical, name, value)
    y = StudentT._quantile(nu, v, 1.0 - v)
    upper = u > 0.5
    reference = StudentT._integral_over_s(u, y, upper, rho, nu)
    reference = np.where(upper, v - reference, reference)
    tol = 1e-11 if nu >= 4 else 5e-8
    assert np.all(np.abs(got - reference) <= tol * np.minimum(u, v))


def test_550_t_cdf_is_finite_where_the_split_rounds_to_one():
    # The split point rounded to 1 left a piece of zero width there whose
    # nodes sat at s = 1, x = infinity: NaN, and with it the likelihood
    # of any doubly right-censored row near such a point. The reference
    # is scipy's quad of the h-function against the t density. (The
    # integral over s, still used below nu = 1, is checked at such points
    # by the test above.)
    got = float(StudentT.cdf(0.857, 0.995, 0.2, 50.0))
    assert got == pytest.approx(0.8536439313030837, rel=1e-13)


@pytest.mark.parametrize("nu", [0.6, 1.5, 4.0, 30.0])
def test_1900_a_t_pair_with_no_correlation_is_not_independent(nu):
    # The CDF at rho = 0 was u v, which only the normal pair's is
    x, y = stdtrit(nu, 0.1), stdtrit(nu, 0.3)
    exact, _ = quad(
        lambda angle: (1 + _corner(x, y, angle) ** 2 / nu) ** (-nu / 2),
        np.pi,
        1.5 * np.pi,
        points=[np.pi + np.arctan2(y, x) % np.pi],
        epsabs=1e-13,
    )
    exact /= 2 * np.pi
    assert float(StudentT.cdf(0.1, 0.3, 0.0, nu)) == pytest.approx(
        exact, rel=1e-9
    )
    u, v = np.meshgrid([1e-6, 0.1, 0.5, 0.7, 0.999], [0.02, 0.5, 0.9])
    at_zero = StudentT.cdf(u, v, 0.0, nu)
    for rho in (-1e-12, 1e-12):
        np.testing.assert_allclose(
            at_zero, StudentT.cdf(u, v, rho, nu), atol=1e-11
        )


def _corner(x, y, angle):
    """The distance from the origin, in the direction ``angle`` of the
    third quadrant, to the corner ``X <= x, Y <= y``."""
    c, s = np.cos(angle), np.sin(angle)
    return max(x / c if c < 0 else np.inf, y / s if s < 0 else np.inf)


@pytest.mark.parametrize("nu", [0.6, 1.5, 4.0, 1e4])
@pytest.mark.parametrize("rho", [-0.6, 0.0, 0.5])
def test_1900_t_copula_at_probabilities_of_0_and_1(rho, nu):
    # scipy's t quantile at 0 is +inf: the CDF at (u, 1) was 0, and the
    # h-function at v = 0 and 1 the wrong way round
    u = np.array([1e-9, 0.2, 0.7, 1 - 1e-9])
    np.testing.assert_allclose(StudentT.cdf(u, 1.0, rho, nu), u, rtol=1e-11)
    np.testing.assert_allclose(StudentT.cdf(1.0, u, rho, nu), u, rtol=1e-11)
    np.testing.assert_array_equal(StudentT.cdf(u, 0.0, rho, nu), 0.0)
    np.testing.assert_array_equal(StudentT.cdf(0.0, u, rho, nu), 0.0)
    np.testing.assert_array_equal(StudentT.du(u, 1.0, rho, nu), 1.0)
    np.testing.assert_array_equal(StudentT.du(u, 0.0, rho, nu), 0.0)


@pytest.mark.parametrize("params", sorted(T_REF))
def test_t_primitives_against_vinecopulib(params):
    for u, v, cdf, h1, pdf in T_REF[params]:
        assert float(StudentT.cdf(u, v, *params)) == pytest.approx(
            cdf, rel=1e-9
        )
        assert float(StudentT.du(u, v, *params)) == pytest.approx(
            h1, rel=1e-10
        )
        assert float(StudentT.pdf(u, v, *params)) == pytest.approx(
            pdf, rel=1e-10
        )
    tail = {(0.5, 4.0): 0.2531699951003227, (0.95, 2.0): 0.7995251457913304}
    assert StudentT.tail_dependence(*params) == pytest.approx(
        (tail[params], tail[params]), rel=1e-12
    )
    assert StudentT.kendall_tau(*params) == pytest.approx(
        2 / np.pi * np.arcsin(params[0]), rel=1e-14
    )


def test_t_spearman_rho():
    # 12 int int C - 3 by adaptive quadrature of the CDF
    assert StudentT.spearman_rho(0.5, 4.0) == pytest.approx(
        0.4690201700242338, abs=1e-12
    )
    # the Gaussian copula's closed form in the limit
    assert StudentT.spearman_rho(0.5, 1e9) == pytest.approx(
        Gaussian.spearman_rho(0.5), abs=1e-8
    )


def test_t_density_tends_to_the_gaussian():
    u = np.array([1e-8, 0.13, 0.5, 0.99])
    v = np.array([0.3, 0.86, 0.5, 0.995])
    # (the t tails are heavier by about x^4 / nu: 1e-4 at u = 1e-8)
    for nu, tol in ((1e6, 1e-3), (1.3e8, 1e-5), (1e12, 1e-9)):
        np.testing.assert_allclose(
            StudentT.pdf(u, v, 0.63, nu), Gaussian.pdf(u, v, 0.63), rtol=tol
        )


@pytest.mark.parametrize("family, params", FAMILIES, ids=IDS)
def test_copula_identities(family, params):
    g = np.r_[1e-6, np.linspace(0.02, 0.98, 49), 1 - 1e-6]
    U, V = np.meshgrid(g, g, indexing="ij")
    C = np.asarray(family.cdf(U.ravel(), V.ravel(), *params)).reshape(U.shape)
    # 2-increasing: every rectangle has non-negative mass
    volume = C[1:, 1:] - C[:-1, 1:] - C[1:, :-1] + C[:-1, :-1]
    assert volume.min() > -1e-12
    # Frechet bounds and the margins
    assert np.all(C <= np.minimum(U, V) + 1e-12)
    assert np.all(C >= np.maximum(U + V - 1, 0) - 1e-12)
    inner = np.linspace(0.05, 0.95, 7)
    one = np.full_like(inner, 1 - 1e-12)
    np.testing.assert_allclose(
        family.cdf(inner, one, *params), inner, atol=1e-10
    )
    np.testing.assert_allclose(
        family.cdf(one, inner, *params), inner, atol=1e-10
    )
    # h-functions and density are the derivatives of the CDF
    P, Q = np.meshgrid(inner, inner, indexing="ij")
    p, q = P.ravel(), Q.ravel()
    h = 1e-6
    fd_u = (family.cdf(p + h, q, *params) - family.cdf(p - h, q, *params)) / (
        2 * h
    )
    np.testing.assert_allclose(family.du(p, q, *params), fd_u, atol=1e-7)
    fd_c = (family.du(p, q + h, *params) - family.du(p, q - h, *params)) / (
        2 * h
    )
    np.testing.assert_allclose(family.pdf(p, q, *params), fd_c, rtol=1e-6)
    np.testing.assert_allclose(
        family.dv(p, q, *params), family.du(q, p, *params), rtol=1e-12
    )


@pytest.mark.parametrize("family, params", FAMILIES, ids=IDS)
def test_conditional_sampling_matches_the_copula(family, params):
    u, v = family.sample_uv(40_000, np.asarray(params), random_state=7)
    grid = [0.1, 0.3, 0.5, 0.7, 0.9]
    for a in grid:
        for b in grid:
            emp = np.mean((u <= a) & (v <= b))
            assert emp == pytest.approx(
                float(family.cdf(a, b, *params)), abs=0.008
            )
    tau = family.kendall_tau(*params)
    from scipy.stats import kendalltau

    assert kendalltau(u[:8000], v[:8000]).statistic == pytest.approx(
        tau, abs=0.02
    )


def _uspace_dims(rows, us):
    """Prepared dimensions with uniform margins (u-space data)."""
    dims = []
    for d in range(2):
        c = np.array([r[d] for r in rows])
        u = np.array([us[r[d]][d] for r in rows], dtype=float)
        lo = np.array([0.2, 0.25])[d] * np.ones(len(rows))
        hi = np.array([0.6, 0.7])[d] * np.ones(len(rows))
        dims.append(
            {
                "c": c,
                "u": u,
                "ulo": lo,
                "uhi": hi,
                "logf": np.zeros(len(rows)),
                "ul": np.zeros(len(rows)),
                "ur": np.ones(len(rows)),
                "has_trunc": False,
            }
        )
    return dims


def _density_in_scale(family, params):
    """The copula's density in the scale integrated, with the map from
    the copula scale: u itself, except for the t copula, whose density is
    singular at the corners of the unit square and which is integrated
    instead as the bivariate t density in the t scale (smooth, so the
    adaptive rules stay fast)."""
    if family is not StudentT:
        return (lambda x, y: float(family.pdf(x, y, *params))), (lambda u: u)
    rho, nu = params
    const = np.exp(gammaln((nu + 2) / 2) - gammaln(nu / 2)) / (
        nu * np.pi * np.sqrt(1 - rho**2)
    )

    def joint(x, y):
        quad_form = (x * x + y * y - 2 * rho * x * y) / (nu * (1 - rho**2))
        return const * (1 + quad_form) ** (-(nu + 2) / 2)

    def to_scale(u):
        return np.inf if u >= 1 else -np.inf if u <= 0 else stdtrit(nu, u)

    return joint, to_scale


@pytest.mark.parametrize("family, params", FAMILIES, ids=IDS)
def test_censored_likelihood_is_the_integral_of_the_density(family, params):
    # every one of the 16 censoring combinations against the copula
    # density integrated over the row's region (u-space margins)
    point = (0.4, 0.55)
    region = {
        1: lambda d: (point[d], 1.0),
        -1: lambda d: (0.0, point[d]),
        2: lambda d: ((0.2, 0.6), (0.25, 0.7))[d],
    }
    combos = [(a, b) for a in (0, 1, -1, 2) for b in (0, 1, -1, 2)]
    dims = _uspace_dims(combos, {k: point for k in (0, 1, -1, 2)})
    ll = family._pair_loglik(params, dims[0], dims[1])
    joint, to_scale = _density_in_scale(family, params)
    x0, y0 = to_scale(point[0]), to_scale(point[1])
    # the density of the point's own coordinate, divided out of the
    # one-dimensional integrals (1 in the copula scale)
    fx = fy = 1.0
    if family is StudentT:
        fx = quad(lambda y: joint(x0, y), -np.inf, np.inf)[0]
        fy = quad(lambda x: joint(x, y0), -np.inf, np.inf)[0]

    def span(code, d):
        return [to_scale(e) for e in region[code](d)]

    opts = {"epsabs": 1e-12, "epsrel": 1e-10, "limit": 200}
    for (a, b), got in zip(combos, ll):
        if a == 0 and b == 0:
            want = float(family.pdf(*point, *params))
        elif a == 0:
            want = quad(lambda y: joint(x0, y), *span(b, 1), **opts)[0] / fx
        elif b == 0:
            want = quad(lambda x: joint(x, y0), *span(a, 0), **opts)[0] / fy
        else:
            (xa, xb), (ya, yb) = span(a, 0), span(b, 1)
            want = dblquad(
                lambda y, x: joint(x, y), xa, xb, ya, yb, epsabs=1e-11
            )[0]
        assert np.exp(got) == pytest.approx(want, rel=1e-6), (a, b)


@pytest.mark.parametrize(
    "family, params, how",
    [
        (Joe, [2.86], "IFM"),
        (Joe, [2.86], "MLE"),
        (AMH, [0.8], "IFM"),
        (StudentT, [0.7, 4.0], "IFM"),
    ],
)
def test_fit_recovers_the_parameters_under_censoring(family, params, how):
    X = family.from_params(params, MARGINS).random(1000, random_state=3)
    rng = np.random.default_rng(4)
    cens = np.column_stack(
        [rng.uniform(0, 25, 1000), rng.uniform(0, 30, 1000)]
    )
    c = (X > cens).astype(int)
    x = np.minimum(X, cens)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = family.fit(x, c=c, margins=[Weibull, LogNormal], how=how)
    tol = {"Joe": [0.4], "AMH": [0.2], "StudentT": [0.06, 3.0]}[family.name]
    assert np.all(np.abs(model.params - params) <= tol), model.params
    assert model.kendall_tau() == pytest.approx(
        family.kendall_tau(*params), abs=0.05
    )


def test_mle_is_at_least_as_likely_as_ifm():
    X = Joe.from_params([2.86], MARGINS).random(300, random_state=0)
    ifm = Joe.fit(X, margins=[Weibull, LogNormal])
    mle = Joe.fit(X, margins=[Weibull, LogNormal], how="MLE")
    assert mle.log_likelihood >= ifm.log_likelihood - 1e-6


def _caught(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, caught


def test_t_on_gaussian_data_warns_that_nu_runs_away():
    X = Gaussian.from_params([0.6], MARGINS).random(300, random_state=1)
    model, caught = _caught(StudentT.fit, X, margins=[Weibull, LogNormal])
    assert len(caught) == 1
    message = str(caught[0].message)
    assert message.startswith("No finite maximum: nu grows without bound")
    assert "fit the Gaussian copula instead" in message
    assert caught[0].filename == __file__
    gauss = Gaussian.fit(X, margins=[Weibull, LogNormal])
    assert model.params[0] == pytest.approx(gauss.params[0], abs=1e-3)
    assert model.log_likelihood == pytest.approx(
        gauss.log_likelihood, abs=1e-3
    )


def test_t_on_t_data_is_silent():
    X = StudentT.from_params([0.6, 4.0], MARGINS).random(300, random_state=1)
    model, caught = _caught(StudentT.fit, X, margins=[Weibull, LogNormal])
    assert caught == []
    gauss = Gaussian.fit(X, margins=[Weibull, LogNormal])
    assert model.log_likelihood > gauss.log_likelihood + 1


@pytest.mark.parametrize("family", [Joe, StudentT])
def test_perfectly_dependent_data_warn_once(family):
    x1 = 10.0 * (-np.log1p(-(np.arange(1, 21) - 0.3) / 20.4)) ** 0.5
    X = np.column_stack([x1, x1 / 2])
    # (where rounding leaves the two margins exactly equal, the fit refuses)
    with fit_anyway():
        model, caught = _caught(family.fit, X, margins=[Weibull, Weibull])
    assert len(caught) == 1
    assert "perfectly concordant" in str(caught[0].message)
    assert np.isfinite(model.params).all()


def test_amh_beyond_its_range_returns_the_bound_silently():
    # tau = 0.5 data: more dependent than the AMH reaches (tau <= 1/3)
    X = Clayton.from_params([2.0], MARGINS).random(500, random_state=0)
    model, caught = _caught(AMH.fit, X, margins=[Weibull, LogNormal])
    assert caught == []
    assert model.params[0] > 0.99


@pytest.mark.parametrize("family, params", FAMILIES, ids=IDS)
def test_serialisation_round_trip(family, params):
    model = family.from_params(params, MARGINS)
    back = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    assert back.copula is family
    pts = [[3.0, 8.0], [12.0, 20.0]]
    np.testing.assert_array_equal(back.sf(pts), model.sf(pts))
    np.testing.assert_array_equal(back.params, model.params)


def test_fitted_t_round_trips_with_its_likelihood():
    X = StudentT.from_params([0.6, 4.0], MARGINS).random(200, random_state=2)
    model = StudentT.fit(X, margins=[Weibull, LogNormal])
    back = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    assert back.parameter_names == ["rho", "nu"]
    assert back.k == model.k == 6
    assert back.aic() == pytest.approx(model.aic(), rel=1e-12)
    np.testing.assert_allclose(back.params, model.params)


@pytest.mark.parametrize(
    "family, bad",
    [
        (Joe, [0.5]),
        (AMH, [1.5]),
        (AMH, [-1.01]),
        (StudentT, [0.5]),
        (StudentT, [1.0, 4.0]),
        (StudentT, [0.5, 0.0]),
    ],
)
def test_from_params_validates(family, bad):
    with pytest.raises(ValueError):
        family.from_params(bad, MARGINS)


def test_bounds_that_are_copulas_are_accepted():
    for family, params in ((Joe, [1.0]), (AMH, [1.0]), (AMH, [-1.0])):
        model = family.from_params(params, MARGINS)
        assert np.isfinite(model.sf([[5.0, 10.0]])).all()
    np.testing.assert_allclose(
        Joe.cdf([0.2, 0.7], [0.4, 0.9], 1.0), [0.08, 0.63], rtol=1e-14
    )


def test_data_with_counts_and_truncation():
    X = Joe.from_params([2.0], MARGINS).random(200, random_state=5)
    n = np.r_[np.full(100, 2), np.ones(100, int)]
    t = np.zeros((200, 2, 2))
    t[..., 1] = np.inf
    t[:, 0, 0] = np.minimum(1.0, X[:, 0] / 2)
    model = Joe.fit(X, n=n, t=t, margins=[Weibull, LogNormal])
    repeated = Joe.fit(
        np.repeat(X, n, axis=0),
        t=np.repeat(t, n, axis=0),
        margins=[Weibull, LogNormal],
    )
    assert model.params == pytest.approx(repeated.params, rel=1e-4)
    data = MultivariateSurpyvalData(X, n=n, t=t)
    assert data.N == 200


@pytest.mark.parametrize("nu", [1e17, 1e40, 1e100, 1e206, 1e300, 1.7e308])
def test_a_t_copula_with_no_end_of_nu_is_the_gaussian(nu):
    """The three-series density overflowed from about ``nu = 1e205`` (a
    log-likelihood of infinity, which a search takes), and a vine's from
    1e40 (1e39 a row)."""
    from surpyval.multivariate.parametric.copula import _scores
    from surpyval.multivariate.parametric.copula.elliptical_nd import for_axes

    rng = np.random.default_rng(7)
    L = np.linalg.cholesky([[1, 0.5, 0.2], [0.5, 1, 0.4], [0.2, 0.4, 1]])
    x = rng.standard_normal((40, 3)) @ L.T
    c = np.where(rng.uniform(size=x.shape) < 0.3, 1, 0)
    margin = surv.Normal.from_params([0.0, 1.0])
    for t, gaussian, rho in (
        (StudentT, Gaussian, [0.5]),
        (
            for_axes("StudentT", 3, "unstructured"),
            for_axes("Gaussian", 3, "unstructured"),
            [0.5, 0.2, 0.4],
        ),
    ):
        D = 2 if len(rho) == 1 else 3
        for codes in (0 * c, c):
            data = MultivariateSurpyvalData(x[:, :D], c=codes[:, :D])
            dims = [
                t._prepare_dim(margin, *data.dimension(d)) for d in range(D)
            ]
            assert t.neg_ll([*rho, nu], dims, data.n) == pytest.approx(
                gaussian.neg_ll(rho, dims, data.n), rel=1e-12
            )
    for f in (_scores.log_pdf, _scores.second_given_first):
        np.testing.assert_allclose(
            np.squeeze(f(StudentT, x[:, 0], x[:, 1], [0.5, nu])),
            np.squeeze(f(Gaussian, x[:, 0], x[:, 1], [0.5])),
            atol=1e-12,
        )


@pytest.mark.parametrize("nu", [1e-6, 0.001, 0.006, 0.02, 0.05, 0.2])
def test_a_t_likelihood_at_a_small_nu_is_the_vines(nu):
    """The squares of the t quantiles overflow there, and a row's density
    fell to the floor of the logs: at ``nu = 0.0015`` a sample's
    log-likelihood was 94 units too good, and at 1e-300 (which a fit no
    longer asks for) any sample's was the best of all. A vine's likelihood
    is worked out in logs; with ``nu`` one more in the second tree it is
    the three-series copula."""
    from surpyval.multivariate.parametric.copula.elliptical_nd import for_axes
    from surpyval.multivariate.parametric.copula.vine import VineCopula

    rng = np.random.default_rng(7)
    x = rng.standard_normal((40, 3))
    x[:, 1] = 0.6 * x[:, 0] + 0.8 * x[:, 1]
    margin = surv.Normal.from_params([0.0, 1.0])

    def neg_ll(copula, params, codes, D):
        data = MultivariateSurpyvalData(x[:, :D], c=codes[:, :D])
        dims = [
            copula._prepare_dim(margin, *data.dimension(d)) for d in range(D)
        ]
        return -np.sum(copula._rows_loglik(np.asarray(params), dims))

    complete = np.zeros((40, 3), int)
    one = complete.copy()
    one[:15, 0], one[15:25, 1] = 1, -1  # (one of the pair, the other seen)
    pair = VineCopula("d", [0, 1], [[StudentT]])
    for codes in (complete, one):
        ours = neg_ll(StudentT, [0.6, nu], codes, 2)
        assert ours == pytest.approx(
            neg_ll(pair, [0.6, nu], codes, 2), rel=1e-9
        )
    r01, r02, r12 = 0.6, 0.2, 0.3
    given = (r12 - r01 * r02) / np.sqrt((1 - r01**2) * (1 - r02**2))
    vine = VineCopula("c", [0, 1, 2], [[StudentT] * 2, [StudentT]])
    assert neg_ll(
        for_axes("StudentT", 3, "unstructured"),
        [r01, r02, r12, nu],
        complete,
        3,
    ) == pytest.approx(
        neg_ll(vine, [r01, nu, r02, nu, given, nu + 1], complete, 3),
        rel=1e-9,
    )


@pytest.mark.parametrize("nu", [0.003, 0.0096, 0.03, 0.1])
@pytest.mark.parametrize("censored", [1, 2])
def test_a_censored_row_of_three_series_at_a_small_nu_is_the_vines(
    censored, nu
):
    """With a censored series beside a quantile whose square overflows the
    row was wrong, and then refused, so that a fit stopped at the edge of
    the points that were not. A row's rectangle can lie 1e200 scales out,
    or have one limit there and the origin inside another."""
    from surpyval.multivariate.parametric.copula.elliptical_nd import for_axes
    from surpyval.multivariate.parametric.copula.vine import VineCopula

    rng = np.random.default_rng(11)
    x = 1.5 * rng.standard_normal((60, 3))
    codes = np.zeros((60, 3), int)
    for row in codes:
        row[rng.permutation(3)[:censored]] = rng.choice([1, -1], censored)
    margin = surv.Normal.from_params([0.0, 1.0])

    def rows(copula, params):
        data = MultivariateSurpyvalData(x, c=codes)
        dims = [
            copula._prepare_dim(margin, *data.dimension(d)) for d in range(3)
        ]
        return copula._rows_loglik(np.asarray(params), dims)

    R = np.array([[1.0, 0.6, -0.2], [0.6, 1.0, 0.3], [-0.2, 0.3, 1.0]])
    exact = np.full(60, np.nan)
    for a, mid, b in ((1, 0, 2), (0, 1, 2), (0, 2, 1)):
        # (the vine is off by up to 1 where its middle series is censored)
        given = (R[a, b] - R[a, mid] * R[mid, b]) / np.sqrt(
            (1 - R[a, mid] ** 2) * (1 - R[mid, b] ** 2)
        )
        vine = VineCopula("d", [a, mid, b], [[StudentT] * 2, [StudentT]])
        params = [R[a, mid], nu, R[mid, b], nu, given, nu + 1]
        seen = codes[:, mid] == 0
        exact[seen] = rows(vine, params)[seen]
    np.testing.assert_allclose(
        rows(for_axes("StudentT", 3, "unstructured"), [0.6, -0.2, 0.3, nu]),
        exact,
        rtol=1e-9,
        atol=1e-7,
    )


@pytest.mark.parametrize("nu", [0.002, 0.02, 0.1])
@pytest.mark.parametrize("rho", [-0.6, 0.95])
def test_t_cdf_at_a_small_nu_is_the_integral_of_its_h_function(rho, nu):
    """Against the integral over the normal score of the first margin of
    the vines' h-function, on panels refined at its steps."""
    from surpyval.multivariate.parametric.copula import _scores

    nodes, weights = np.polynomial.legendre.leggauss(40)
    for u, v in ((0.02, 0.3), (0.4, 0.45), (1e-6, 0.9), (0.3, 0.999)):
        top, at = norm.ppf(u), norm.ppf(v)
        near = np.append(0.0, 10.0 ** np.arange(-14, 1))
        ends = np.concatenate(
            [np.linspace(-38, top, 80)]
            + [c + s * near for c in (0, at, -at, top) for s in (1, -1)]
        )
        ends = np.unique(ends[ends <= top])
        half = np.diff(ends)[:, None] / 2
        z = ends[:-1, None] + half * (1 + nodes)
        h = _scores.second_given_first(
            StudentT, z.ravel(), np.full(z.size, at), [rho, nu]
        )
        exact = np.sum(
            half * weights * norm.pdf(z) * norm.cdf(h).reshape(z.shape)
        )
        assert float(StudentT.cdf(u, v, rho, nu)) == pytest.approx(
            exact, abs=1e-11
        )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_fit_of_nearly_no_nu_ends_at_its_maximum(seed):
    """A t copula of ``nu = 0.004``: the fit ran to a ``nu`` of 1e-308, or
    stopped as "verified" where the likelihood was wrong."""
    from surpyval.multivariate.parametric.copula import _scores

    nu, rho = 0.004, 0.4
    rng = np.random.default_rng(seed)
    g = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=60)
    # (the log of a chi-squared of so few degrees of freedom)
    log_w = np.log(2 * rng.gamma(1 + nu / 2, size=60))
    log_w += np.log(rng.uniform(size=60)) * 2 / nu - np.log(nu)
    size = np.log(np.abs(g)) - 0.5 * log_w[:, None]
    tail = np.column_stack([_scores._log_t_tail(nu, s) for s in size.T])
    z = np.clip(-np.sign(g) * _scores.ndtri_exp(tail), -6.3, 6.3)
    model = StudentT.fit(z, margins=[surv.Normal.from_params([0, 1])] * 2)
    assert model.maximum == "not proven"
    assert 0.002 < model.params[1] < 0.008

    def neg_ll(q):
        theta = [np.tanh(q[0]), np.exp(q[1])]
        return -np.sum(_scores.log_pdf(StudentT, z[:, 0], z[:, 1], theta))

    start = [np.arctanh(model.params[0]), np.log(model.params[1])]
    best = minimize(neg_ll, start, method="Nelder-Mead", tol=1e-9)
    assert model.neg_ll() + np.sum(norm.logpdf(z)) == pytest.approx(
        best.fun, abs=1e-6
    )
