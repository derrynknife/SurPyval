"""Rectangle probabilities of the multivariate normal and t distributions
(``_rectangle.py``), which the likelihood and the functions of an
elliptical copula of more than two series are made of.

The references are exact where there is one: the orthant probability of
three centred coordinates, :math:`\\frac18 + \\frac{1}{4\\pi}(\\arcsin
\\rho_{12} + \\arcsin\\rho_{13} + \\arcsin\\rho_{23})` (the same for the
normal and every t, David 1953), the equicorrelated orthant of
:math:`\\rho = 1/2`, :math:`1/(k + 1)`, and products for independent
coordinates. scipy's multivariate normal CDF is a second, numerical,
reference (a randomised quasi-Monte Carlo rule, accurate to about 1e-7
at the settings used).
"""

import itertools

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.special import gammainc, gammaln
from scipy.stats import multivariate_normal, multivariate_t, norm
from scipy.stats import t as student_t

from surpyval.multivariate.parametric.copula._rectangle import (
    MAX_AXES,
    rectangle,
)
from surpyval.multivariate.parametric.copula.elliptical import (
    StudentT,
    _normal_cdf2,
    _t_cdf2,
)

INF = np.inf


def _correlations(k, seed, count=5):
    """Random correlation matrices, then a strongly positive and a nearly
    singular negative equicorrelated one."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        a = rng.standard_normal((k, k))
        s = a @ a.T
        d = np.sqrt(np.diag(s))
        out.append(s / np.outer(d, d))
    for r in (0.95, -0.9 / (k - 1)):
        out.append(r * np.ones((k, k)) + (1 - r) * np.eye(k))
    return out


def _orthant3(corr):
    return 1 / 8 + (
        np.arcsin(corr[0, 1]) + np.arcsin(corr[0, 2]) + np.arcsin(corr[1, 2])
    ) / (4 * np.pi)


def test_one_coordinate_is_the_univariate_cdf():
    lo = np.array([[-INF], [0.5], [-1.0], [7.0]])
    hi = np.array([[0.3], [INF], [2.0], [9.0]])
    one = np.eye(1)
    expected = [
        norm.cdf(0.3),
        norm.sf(0.5),
        norm.cdf(2.0) - norm.cdf(-1.0),
        norm.sf(7.0) - norm.sf(9.0),
    ]
    np.testing.assert_allclose(rectangle(lo, hi, one), expected, rtol=1e-13)
    expected_t = [
        student_t.cdf(0.3, 3.5),
        student_t.sf(0.5, 3.5),
        student_t.cdf(2.0, 3.5) - student_t.cdf(-1.0, 3.5),
        student_t.sf(7.0, 3.5) - student_t.sf(9.0, 3.5),
    ]
    np.testing.assert_allclose(
        rectangle(lo, hi, one, nu=3.5), expected_t, rtol=1e-12
    )


@pytest.mark.parametrize("nu", [None, 2.5, 7.0])
def test_two_coordinates_orthants_are_exact(nu):
    # P(Z1 <= 0, Z2 <= 0) = 1/4 + arcsin(rho) / (2 pi), normal or t
    for rho in (-0.9, -0.3, 0.0, 0.4, 0.99):
        corr = np.array([[1.0, rho], [rho, 1.0]])
        lower = rectangle([[-INF, -INF]], [[0.0, 0.0]], corr, nu)
        upper = rectangle([[0.0, 0.0]], [[INF, INF]], corr, nu)
        mixed = rectangle([[0.0, -INF]], [[INF, 0.0]], corr, nu)
        exact = 0.25 + np.arcsin(rho) / (2 * np.pi)
        np.testing.assert_allclose(lower, exact, atol=1e-10)
        np.testing.assert_allclose(upper, exact, atol=1e-10)
        np.testing.assert_allclose(mixed, 0.5 - exact, atol=1e-10)


@pytest.mark.parametrize("nu", [None, 1.5, 4.0, 30.0])
def test_three_coordinates_orthants_are_exact(nu):
    for corr in _correlations(3, seed=11):
        exact = _orthant3(corr)
        lo = np.array([[-INF] * 3, [0.0] * 3])
        hi = np.array([[0.0] * 3, [INF] * 3])
        np.testing.assert_allclose(
            rectangle(lo, hi, corr, nu), [exact, exact], atol=1e-9
        )
        # one coordinate above 0, two below: the orthant with that
        # coordinate's correlations negated
        flip = np.diag([-1.0, 1.0, 1.0])
        np.testing.assert_allclose(
            rectangle([[0.0, -INF, -INF]], [[INF, 0.0, 0.0]], corr, nu),
            _orthant3(flip @ corr @ flip),
            atol=1e-9,
        )


def test_three_coordinates_agree_with_scipy():
    rng = np.random.default_rng(12)
    worst = 0.0
    for i, corr in enumerate(_correlations(3, seed=13)):
        lo = rng.normal(-1.0, 1.0, (3, 3))
        hi = lo + rng.exponential(1.5, (3, 3))
        if i % 3 == 1:
            hi[:] = INF
        if i % 3 == 2:
            lo[:] = -INF
        ours = rectangle(lo, hi, corr)
        for row in range(3):
            ref = multivariate_normal.cdf(
                hi[row],
                mean=np.zeros(3),
                cov=corr,
                lower_limit=lo[row],
                abseps=1e-10,
                releps=1e-10,
                maxpts=3_000_000,
                allow_singular=True,
            )
            worst = max(worst, abs(ours[row] - ref))
    assert worst < 2e-6, worst


def test_three_t_coordinates_tend_to_the_normal_and_agree_with_scipy():
    rng = np.random.default_rng(14)
    corr = _correlations(3, seed=15)[0]
    lo = rng.normal(-1.0, 1.0, (4, 3))
    hi = lo + rng.exponential(1.5, (4, 3))
    np.testing.assert_allclose(
        rectangle(lo, hi, corr, nu=1e7), rectangle(lo, hi, corr), atol=1e-6
    )
    ours = rectangle(np.full((4, 3), -INF), hi, corr, nu=4.0)
    ref = [
        multivariate_t(shape=corr, df=4.0, seed=1).cdf(h, maxpts=2_000_000)
        for h in hi
    ]
    # (scipy's t CDF is good to about 1e-4)
    np.testing.assert_allclose(ours, ref, atol=5e-4)


def test_independent_coordinates_multiply():
    rng = np.random.default_rng(16)
    for k in (3, 4, 5, 8):
        lo = rng.normal(-1.0, 1.0, (3, k))
        hi = lo + rng.exponential(1.5, (3, k))
        exact = np.prod(norm.cdf(hi) - norm.cdf(lo), axis=1)
        np.testing.assert_allclose(
            rectangle(lo, hi, np.eye(k)), exact, rtol=1e-9
        )


@pytest.mark.parametrize("k", [4, 5, 6, 8, 10])
def test_many_coordinates_by_the_lattice(k):
    # Equicorrelated 1/2: P(all <= 0) = 1 / (k + 1), normal or t
    corr = 0.5 * np.ones((k, k)) + 0.5 * np.eye(k)
    lo, hi = np.full((1, k), -INF), np.zeros((1, k))
    np.testing.assert_allclose(rectangle(lo, hi, corr), 1 / (k + 1), atol=1e-6)
    np.testing.assert_allclose(
        rectangle(lo, hi, corr, nu=5.0), 1 / (k + 1), atol=1e-5
    )


# A one-factor correlation, R = l l' off the diagonal, makes the
# coordinates independent given one standard normal W (Z_i = l_i W +
# sqrt(1 - l_i^2) e_i), so the rectangle is a one-dimensional integral over
# W of a product of univariate CDFs (and, for the t, a second integral over
# the scale); the trapezoidal rule on [-12, 12] gives it to about 1e-13.
_W = np.linspace(-12.0, 12.0, 24001)
_PHI = np.exp(-0.5 * _W**2) / np.sqrt(2.0 * np.pi)


def _one_factor(lo, hi, lam):
    s = np.sqrt(1.0 - lam**2)
    out = []
    for a, b in zip(lo, hi):
        A = (a[None, :] - lam * _W[:, None]) / s
        B = (b[None, :] - lam * _W[:, None]) / s
        flip = (A + B) > 0
        p = np.where(flip, norm.sf(A) - norm.sf(B), norm.cdf(B) - norm.cdf(A))
        out.append(np.trapezoid(_PHI * np.prod(p, axis=1), _W))
    return np.array(out)


def _one_factor_t(lo, hi, lam, nu):
    from scipy.stats import chi2

    from surpyval.multivariate.parametric.copula.elliptical import (
        _tanh_sinh,
    )

    z, zc, w = _tanh_sinh(1.0 / 32.0)
    scale = np.sqrt(np.where(z <= 0.5, chi2.ppf(z, nu), chi2.isf(zc, nu)) / nu)
    return sum(
        wj * _one_factor(lo * sj, hi * sj, lam) for sj, wj in zip(scale, w)
    )


def _censored_limits(rng, m, k):
    """Each row's limits as a censored row's: right, left and interval
    censored coordinates, mixed."""
    lo = np.where(rng.random((m, k)) < 0.6, rng.normal(0, 1.5, (m, k)), -INF)
    hi = np.where(np.isfinite(lo), INF, rng.normal(0, 1.5, (m, k)))
    both = (rng.random((m, k)) < 0.2) & np.isfinite(lo)
    hi = np.where(both, lo + rng.uniform(0.2, 2.0, (m, k)), hi)
    return lo, hi


@pytest.mark.parametrize("k", [4, 5, 6, 8, 10])
def test_many_coordinates_agree_with_one_factor_integrals(k):
    rng = np.random.default_rng(30 + k)
    worst_abs = worst_rel = 0.0
    for trial in range(3):
        lam = (
            rng.uniform(-0.95, 0.95, k) if trial else rng.uniform(0.3, 0.97, k)
        )
        corr = np.outer(lam, lam)
        np.fill_diagonal(corr, 1.0)
        lo, hi = _censored_limits(rng, 8, k)
        ref = _one_factor(lo, hi, lam)
        ours = rectangle(lo, hi, corr)
        worst_abs = max(worst_abs, np.max(np.abs(ours - ref)))
        worst_rel = max(worst_rel, np.max(np.abs(ours / ref - 1.0)))
    # (measured: below 3.2e-6 and 4e-4 for k = 4 to 10)
    assert worst_abs < 5e-6, worst_abs
    assert worst_rel < 1e-3, worst_rel


@pytest.mark.parametrize("nu", [1.5, 4.0])
def test_many_t_coordinates_agree_with_one_factor_integrals(nu):
    rng = np.random.default_rng(41)
    worst = 0.0
    for k in (4, 6):
        lam = rng.uniform(-0.9, 0.9, k)
        corr = np.outer(lam, lam)
        np.fill_diagonal(corr, 1.0)
        lo, hi = _censored_limits(rng, 6, k)
        ref = _one_factor_t(lo, hi, lam, nu)
        worst = max(worst, np.max(np.abs(rectangle(lo, hi, corr, nu) - ref)))
    # (measured: below 3e-6)
    assert worst < 5e-6, worst


def test_a_block_of_three_and_an_independent_coordinate():
    """Four coordinates, the last independent of the others: the lattice
    rule gives the three-coordinate quadrature's value times the
    univariate probability (a one-factor block, whose integral is also
    exact, checks both)."""
    rng = np.random.default_rng(42)
    lam = np.array([0.8, -0.6, 0.7, 0.0])
    corr4 = np.outer(lam, lam)
    np.fill_diagonal(corr4, 1.0)
    lo, hi = _censored_limits(rng, 10, 4)
    exact = _one_factor(lo, hi, lam)
    three = rectangle(lo[:, :3], hi[:, :3], corr4[:3, :3]) * rectangle(
        lo[:, 3:], hi[:, 3:], np.eye(1)
    )
    np.testing.assert_allclose(three, exact, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(
        rectangle(lo, hi, corr4), exact, rtol=1e-5, atol=1e-7
    )


def test_a_nearly_singular_correlation_matrix():
    """A correlation matrix with smallest eigenvalue 7e-4, against R's
    mvtnorm (Miwa's algorithm, which Genz-Bretz confirms to 1e-9): the
    prioritised order keeps the lattice rule to 1e-5 of the probability,
    where a fixed order was wrong by a factor of 8."""
    corr = _correlations(3, seed=43)[0]
    corr4 = np.eye(4)
    corr4[:3, :3] = corr
    lo = np.array([[1.01837034, 0.1013686, 0.4336791, -INF]])
    hi = np.array([[1.74202245, INF, INF, INF]])
    # pmvnorm(lo, hi, corr, algorithm = Miwa(steps = 4096)) of the three
    np.testing.assert_allclose(
        rectangle(lo, hi, corr4), 4.380972e-07, rtol=1e-4
    )


def test_the_lattice_rule_is_smooth_in_the_correlations():
    """A likelihood search and its finite-difference Hessian need the
    rule to be a smooth function of the correlations: its second
    differences agree from a step of 1e-2 down to 1e-5."""
    k = 5
    base = 0.3 * np.ones((k, k)) + 0.7 * np.eye(k)
    lo = np.array([[0.2, -INF, -0.5, 0.1, -1.0]])
    hi = np.array([[INF, 0.4, 0.7, INF, INF]])

    def f(r, nu):
        corr = base.copy()
        corr[0, 1] = corr[1, 0] = r
        corr[2, 3] = corr[3, 2] = 0.3 + 0.5 * (r - 0.3)
        return np.log(rectangle(lo, hi, corr, nu)[0])

    for nu in (None, 4.0):
        second = [
            (f(0.3 + h, nu) - 2 * f(0.3, nu) + f(0.3 - h, nu)) / h**2
            for h in (1e-2, 1e-3, 1e-4, 1e-5)
        ]
        np.testing.assert_allclose(second, second[2], rtol=2e-4)


def test_the_order_changes_the_result_only_within_the_rules_accuracy():
    rng = np.random.default_rng(44)
    corr = _correlations(5, seed=45)[2]
    lo, hi = _censored_limits(rng, 6, 5)
    default = rectangle(lo, hi, corr)
    for perm in ([0, 1, 2, 3, 4], [4, 3, 2, 1, 0]):
        given = rectangle(lo, hi, corr, order=np.tile(perm, (6, 1)))
        np.testing.assert_allclose(given, default, rtol=1e-3, atol=1e-5)


def test_four_coordinates_agree_with_scipy():
    rng = np.random.default_rng(17)
    worst = 0.0
    for corr in _correlations(4, seed=18, count=3):
        hi = rng.normal(0.5, 1.0, (2, 4))
        ours = rectangle(np.full((2, 4), -INF), hi, corr)
        for row in range(2):
            ref = multivariate_normal.cdf(
                hi[row],
                mean=np.zeros(4),
                cov=corr,
                abseps=1e-8,
                releps=1e-8,
                maxpts=2_000_000,
                allow_singular=True,
            )
            worst = max(worst, abs(ours[row] - ref))
    assert worst < 1e-5, worst


def test_the_rule_is_deterministic_and_rows_are_independent():
    rng = np.random.default_rng(19)
    for k in (3, 4, 6):
        corr = _correlations(k, seed=20)[1]
        lo = rng.normal(-1.0, 1.0, (5, k))
        hi = lo + rng.exponential(1.5, (5, k))
        whole = rectangle(lo, hi, corr)
        np.testing.assert_array_equal(whole, rectangle(lo, hi, corr))
        one_by_one = [rectangle(lo[[i]], hi[[i]], corr)[0] for i in range(5)]
        np.testing.assert_allclose(whole, one_by_one, rtol=0, atol=1e-15)
        # repeated rows (units censored at one time) give one value
        twice = rectangle(np.r_[lo, lo], np.r_[hi, hi], corr)
        np.testing.assert_array_equal(twice[:5], twice[5:])


def test_too_many_coordinates_are_refused():
    k = MAX_AXES + 1
    with pytest.raises(ValueError, match="fewer axes at a time"):
        rectangle(np.full((1, k), -INF), np.zeros((1, k)), np.eye(k))
    with pytest.raises(ValueError, match="fewer axes at a time"):
        rectangle(
            np.full((1, k - 1), -INF), np.zeros((1, k - 1)), np.eye(k - 1), 4.0
        )


def _nearly_singular(rng, smallest):
    """A random correlation matrix of three coordinates whose smallest
    eigenvalue is ``smallest``."""
    a = rng.normal(size=(3, 3))
    s = a @ a.T
    for _ in range(50):
        d = np.sqrt(np.diag(s))
        s = s / np.outer(d, d)
        w, v = np.linalg.eigh(s)
        w[0] = smallest
        s = v @ np.diag(w) @ v.T
    d = np.sqrt(np.diag(s))
    s = s / np.outer(d, d)
    return (s + s.T) / 2


@pytest.mark.parametrize("nu", [None, 4.0])
def test_three_coordinates_of_a_nearly_singular_matrix(monkeypatch, nu):
    """With a smallest eigenvalue of 1e-4 or 1e-3 the other two
    coordinates given the first are almost perfectly correlated, and their
    rectangle changes sharply where their standardised limits meet. The
    quadrature agrees with one of a ten times finer step (measured: within
    4e-10; the rule before it split its panels at those points was off
    by up to 1.3e-4, and 10% of the probability)."""
    from surpyval.multivariate.parametric.copula import _rectangle
    from surpyval.multivariate.parametric.copula.elliptical import (
        _tanh_sinh,
    )

    rng = np.random.default_rng(675)
    cases = [
        (_nearly_singular(rng, smallest), *_censored_limits(rng, 8, 3))
        for smallest in (1e-4, 1e-4, 1e-3, 1e-3)
    ]
    ours = [rectangle(lo, hi, corr, nu) for corr, lo, hi in cases]
    fine = _tanh_sinh(step=1.0 / 128.0, reach=4.5)
    monkeypatch.setattr(_rectangle, "_RULE", fine)
    for (corr, lo, hi), got in zip(cases, ours):
        assert np.linalg.eigvalsh(corr)[0] < 2e-3
        ref = rectangle(lo, hi, corr, nu)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=2e-9)


RHOS = [-1 + 1e-12, -0.97, -0.3, 0.0, 1e-9, 0.4, 0.93, 1 - 1e-9]


@pytest.mark.parametrize("rho", RHOS)
def test_1900_the_bivariate_normal_cdf_agrees_with_scipy(rho):
    rng = np.random.default_rng(1900)
    a = 2 * rng.standard_normal(400)
    # half of the points near the line the pair gathers on
    near = np.sign(rho) * a + 3 * np.sqrt(1 - abs(rho)) * rng.normal(size=400)
    b = np.where(rng.uniform(size=400) < 0.5, 2 * rng.normal(size=400), near)
    a[:20], b[10:30] = 0.0, 0.0
    ref = multivariate_normal.cdf(
        np.column_stack([a, b]),
        mean=[0, 0],
        cov=[[1, rho], [rho, 1]],
        allow_singular=True,
    )
    np.testing.assert_allclose(_normal_cdf2(a, b, rho), ref, atol=1e-14)


def test_1900_the_bivariate_cdfs_of_a_perfectly_correlated_pair():
    a = np.array([-1.0, 0.0, 0.0, 0.5, 2.0, 0.7])
    b = np.array([-1.0, 0.0, -0.4, 1.0, -2.0, -0.7])
    for f, cdf in (
        (lambda r: _normal_cdf2(a, b, r), norm.cdf),
        (lambda r: _t_cdf2(a, b, r, 4.0), lambda v: student_t.cdf(v, 4.0)),
    ):
        both = np.minimum(cdf(a), cdf(b))
        opposite = np.maximum(cdf(a) + cdf(b) - 1, 0)
        np.testing.assert_allclose(f(1.0), both, atol=1e-15)
        np.testing.assert_allclose(f(-1.0), opposite, atol=1e-15)


@pytest.mark.parametrize("nu", [0.6, 1.0, 4.0, 7.3, 40.0])
def test_1900_the_bivariate_t_cdf_agrees_with_the_copulas(nu):
    """Genz's integral over the correlation against the copula's CDF, an
    integral over the first coordinate (itself against mvtnorm and mpmath
    in test_joe_amh_student_t.py)."""
    rng = np.random.default_rng(1900)
    a, b = 2 * rng.standard_normal((2, 200))
    for rho in (-0.99, -0.4, 0.05, 0.5, 0.9):
        ref = StudentT._ordered_cdf(
            student_t.cdf(a, nu), student_t.cdf(b, nu), rho, nu
        )
        np.testing.assert_allclose(_t_cdf2(a, b, rho, nu), ref, atol=1e-11)


@pytest.mark.parametrize("nu", [None, 4.0])
@pytest.mark.parametrize("k", [2, 3])
def test_1900_only_small_masses_need_refined_orthants(monkeypatch, k, nu):
    # against every orthant refined, as they all were
    from surpyval.multivariate.parametric.copula import _rectangle

    rng = np.random.default_rng(1900)
    cases = [
        (corr, *_censored_limits(rng, 20, k))
        for corr in _correlations(k, seed=1900)
    ]
    ours = np.concatenate([rectangle(lo, hi, R, nu) for R, lo, hi in cases])
    monkeypatch.setattr(
        _rectangle, "_refining", lambda f, lo, hi: f(lo, hi, True)
    )
    ref = np.concatenate([rectangle(lo, hi, R, nu) for R, lo, hi in cases])
    assert (ref < 1e-3).any() and (ref > 1e-3).any()
    np.testing.assert_allclose(ours, ref, rtol=1e-9, atol=1e-13)


def test_1900_t_rectangles_with_no_conditional_correlation():
    """The last two coordinates' correlation given the first is 0 here
    (0.2 = 0.5 0.4): they were taken as independent, which a t pair is
    not. The mass is the limit from either side."""
    corr = np.array([[1.0, 0.5, 0.4], [0.5, 1.0, 0.2], [0.4, 0.2, 1.0]])
    lo, hi = [[-INF, -INF, 0.5]], [[0.3, -0.2, INF]]
    at_zero = rectangle(lo, hi, corr, nu=4.0)
    for change in (-1e-9, 1e-9):
        near = corr.copy()
        near[1, 2] = near[2, 1] = 0.2 + change
        np.testing.assert_allclose(
            at_zero, rectangle(lo, hi, near, nu=4.0), atol=1e-9
        )


def test_1900_t_rectangles_at_many_degrees_of_freedom():
    """At 1e4 degrees of freedom a t limit a few units out has a CDF that
    rounds to 1, where the bivariate CDF was 0: a rectangle's mass was off
    by up to 0.1 from the normal's, 2e-5 from it."""
    rng = np.random.default_rng(1900)
    corr = 0.95 * np.ones((3, 3)) + 0.05 * np.eye(3)
    x = 1.5 * rng.standard_normal((40, 3))
    below = rng.uniform(size=x.shape) < 0.5
    lo, hi = np.where(below, -INF, x), np.where(below, x, INF)
    np.testing.assert_allclose(
        rectangle(lo, hi, corr, nu=1e4), rectangle(lo, hi, corr), atol=1e-3
    )


# ``(limit, correlations, nu, mass)``: the probability that every coordinate
# is below ``limit``. By mpmath at 60 and 90 digits, from integrals in which
# nothing cancels: at 25 digits the smallest are known to 1e-5 of themselves.
_SMALL_MASSES = [
    (-4.0, (0.3,), None, 6.7736005953272958e-8),
    (-3.0, (-0.6,), None, 5.5966222878363664e-13),
    (-6.0, (0.2,), None, 5.6760476205466378e-16),
    (-4.0, (-0.6,), None, 8.1298399188811586e-21),
    (-2.5, (-0.9,), None, 4.1005250708023901e-31),
    (-15.0, (0.3,), 12.0, 4.3780390698867321e-11),
    (-8.0, (-0.6,), 30.0, 5.4706168206372094e-19),
    (-20.0, (-0.6,), 30.0, 1.8090022235675539e-30),
    (-2.0, (-0.3, -0.2, -0.4), None, 1.2461259466460694e-10),
    (-3.0, (-0.3, -0.2, -0.4), None, 2.3036622894063552e-19),
    (-4.0, (-0.3, -0.2, -0.4), None, 2.8537098979303507e-31),
]


@pytest.mark.parametrize("limit, rhos, nu, mass", _SMALL_MASSES)
def test_1900_a_small_mass_keeps_its_digits(limit, rhos, nu, mass):
    """A mass below ``_SMALL_CDF`` is worked out again from refined
    orthants: as a sum of plain ones it is 0 from about 1e-17 down, a
    log-likelihood of minus infinity. In either tail, beside a row whose
    mass is not small."""
    k = 2 if len(rhos) == 1 else 3
    corr = np.eye(k)
    corr[np.triu_indices(k, 1)] = rhos
    corr = corr + corr.T - np.eye(k)
    lo = np.vstack([np.full(k, -INF), np.full(k, -limit), np.full(k, -INF)])
    hi = np.vstack([np.full(k, limit), np.full(k, INF), np.zeros(k)])
    got = rectangle(lo, hi, corr, nu)
    np.testing.assert_allclose(got[:2], mass, rtol=1e-12, atol=0)
    assert got[2] > 1e-3


def _beyond_by_the_scale(z, nu):
    """``P(all three > z)`` for uncorrelated t coordinates: independent
    normals over one scale, integrated over the log of the scale."""
    first = np.log(1e-17 / np.abs(z).max())
    v = np.linspace(first, 0.5 * np.log(1600 / nu), 100_001)
    half = nu / 2
    f = np.exp(
        np.log(2)
        + half * np.log(half)
        - gammaln(half)
        + nu * v
        - half * np.exp(2 * v)
    )
    beyond = np.prod([norm.sf(q * np.exp(v)) for q in z], axis=0)
    # (below the first scale every limit is 0 to it)
    rest = gammainc(half, half * np.exp(2 * first)) / 8
    return rest + simpson(f * beyond, x=v)


@pytest.mark.parametrize("nu", [0.1, 0.2, 0.3, 0.45])
def test_issue_2043_three_t_coordinates_of_few_degrees_of_freedom(nu):
    # 1.3% off at nu = 0.1 and 9e-4 at 0.2: the integral over the first
    # coordinate was not split where it passes the size of a limit
    for u in ([0.071, 0.958, 0.61], [0.41, 0.956, 0.601], [0.3, 0.37, 0.96]):
        z = student_t.ppf(u, nu)
        got = rectangle(z, [INF] * 3, np.eye(3), nu)[0]
        assert got == pytest.approx(_beyond_by_the_scale(z, nu), rel=1e-9)


@pytest.mark.parametrize("nu", [0.1, 0.25])
def test_issue_2043_the_series_order_does_not_matter(nu):
    corr = np.array([[1, -0.07, 0.95], [-0.07, 1, 0.04], [0.95, 0.04, 1]])
    lo = student_t.ppf([[0.961, 0.152, 0.377], [0.3, 0.6, 0.2]], nu)
    hi = np.array([[INF] * 3, [INF, INF, student_t.ppf(0.8, nu)]])
    first = rectangle(lo, hi, corr, nu)
    for order in ([1, 0, 2], [2, 0, 1], [1, 2, 0]):
        other = rectangle(
            lo[:, order], hi[:, order], corr[np.ix_(order, order)], nu
        )
        np.testing.assert_allclose(other, first, rtol=1e-8)


# -- a t rectangle far out ---------------------------------------------------
#: ``(lo, hi, rho, nu, probability)``: integrals at 30 digits (mpmath) of the
#: first coordinate's density by the other's chance given it.
FAR_T = [
    # the second limit's own tail is below the rounding of 1
    ([1e5, -np.inf], [np.inf, 1000.0], 0.5, 14.0, 2.4495693769e-65),
    # a narrow interval past a limit it is correlated with
    (
        [-82.47666289, 574.70490641],
        [np.inf, 575.24343683],
        -0.79309708,
        11.13,
        2.2735849566e-31,
    ),
]


@pytest.mark.parametrize("lo, hi, rho, nu, exact", FAR_T)
def test_a_t_rectangle_far_out_keeps_its_digits(lo, hi, rho, nu, exact):
    corr = np.array([[1.0, rho], [rho, 1.0]])
    for turn in ([0, 1], [1, 0]):
        found = rectangle([np.array(lo)[turn]], [np.array(hi)[turn]], corr, nu)
        assert found[0] == pytest.approx(exact, rel=1e-8)


def test_three_t_coordinates_far_out_whatever_their_order():
    """A coordinate 1e4 out among others, integrated over: where another
    is, the mass falls between the rule's nodes."""
    corr = np.array([[1.0, 0.95, -0.4], [0.95, 1.0, -0.3], [-0.4, -0.3, 1.0]])
    lo = np.array([-np.inf, 1e4, 2e3])
    hi = np.array([9.8e3, 1.1e4, np.inf])
    values = []
    for turn in itertools.permutations(range(3)):
        turn = list(turn)
        out = rectangle([lo[turn]], [hi[turn]], corr[np.ix_(turn, turn)], 6.0)
        values.append(out[0])
    assert 0 < values[0] < 1e-20
    np.testing.assert_allclose(values, values[0], rtol=1e-8)


@pytest.mark.parametrize("w", [1e-6, 1e-8, 1e-10, 1e-12])
def test_a_narrow_t_interval_beside_a_far_one(w):
    """The probability is a multiple of the width: 2.75664e-16 of it (mpmath,
    the second reader's). From two CDFs it was 14% off at 1e-10, and 0 at
    1e-12."""
    corr = [[1.0, 0.5], [0.5, 1.0]]
    found = rectangle([[-1e8, -w]], [[-1e5, w]], corr, 2.0)[0]
    assert found == pytest.approx(2.75664e-16 * w, rel=5e-6)


@pytest.mark.parametrize("nu", [0.6, 3.0, 10.0])
@pytest.mark.parametrize("apart", [1e-2, 1e-4, 1e-6, 1e-8])
def test_two_t_coordinates_that_nearly_tie(apart, nu):
    """``P(X < 0, Y > 0)`` is ``acos(rho) / (2 pi)`` for every ``nu``: a
    sliver beside the ridge of a correlation near 1. One of three
    coordinates more, and all above 0, is a sum of three such angles."""
    rho = 1.0 - apart
    angle = np.arctan2(np.sqrt(apart * (1.0 + rho)), rho)
    found = rectangle(
        [[-np.inf, 0.0]], [[0.0, np.inf]], [[1.0, rho], [rho, 1.0]], nu
    )
    assert found[0] == pytest.approx(angle / (2 * np.pi), rel=1e-7)
    corr = np.array([[1, -rho, 0.3], [-rho, 1, -0.3], [0.3, -0.3, 1]])
    found = rectangle([[0.0] * 3], [[np.inf] * 3], corr, nu)[0]
    # (the spherical triangle of the three angles, the other two of which
    # add up to pi)
    exact = angle / (4 * np.pi)
    assert found == pytest.approx(exact, rel=1e-7)
