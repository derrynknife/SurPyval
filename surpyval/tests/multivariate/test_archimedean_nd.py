"""The Clayton, Gumbel, Frank and Joe copulas of three or more series
(``archimedean_nd.py``).

The generators' derivatives and the signed sums of the censored
likelihood are checked against high-precision arithmetic (``mpmath``)
written apart from the module: the derivatives' polynomials, and the
plain sum over the subsets with enough digits to survive its cancelling.
The copula is then checked against the bivariate families (two series),
against numerical integrals of its own density (every pattern of
censoring, and truncation) and against simulation. Seeds, sizes and
tolerances were fixed before any result was seen.
"""

import itertools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multivariate import (
    AMH,
    Clayton,
    Copula,
    CopulaModel,
    Frank,
    Gumbel,
    Joe,
    MultivariateSurpyvalData,
)
from surpyval.multivariate.parametric.copula import archimedean_nd as nd

mp = pytest.importorskip("mpmath")

FAMILIES = {"Clayton": Clayton, "Gumbel": Gumbel, "Frank": Frank, "Joe": Joe}
NAMES = list(FAMILIES)
#: A moderate parameter (Kendall's tau of about 0.4)
THETA = {"Clayton": 1.4, "Gumbel": 1.7, "Frank": 4.2, "Joe": 2.2}
#: From near independence to a Kendall's tau of about 0.98
RANGE = {
    "Clayton": (1e-6, 0.01, 0.5, 2.0, 10.0, 100.0),
    "Gumbel": (1.0, 1.0 + 1e-6, 1.01, 1.5, 3.0, 50.0),
    "Frank": (1e-6, 0.01, 0.5, 2.0, 10.0, 200.0),
    "Joe": (1.0, 1.0 + 1e-6, 1.01, 1.5, 3.0, 60.0),
}
MARGINS = [
    sp.Weibull.from_params([10.0, 2.0]),
    sp.Weibull.from_params([20.0, 3.0]),
    sp.Weibull.from_params([30.0, 1.5]),
]


# -- high-precision references --------------------------------------------
def mp_psi(name, theta):
    a = 1 / mp.mpf(theta)
    return {
        "Clayton": lambda t: (1 + theta * t) ** -a,
        "Gumbel": lambda t: mp.exp(-(t**a)),
        "Frank": lambda t: -a * mp.log1p(mp.expm1(-theta) * mp.exp(-t)),
        "Joe": lambda t: 1 - (-mp.expm1(-t)) ** a,
    }[name]


def mp_inverse(name, theta):
    return {
        "Clayton": lambda u: (u**-theta - 1) / theta,
        "Gumbel": lambda u: (-mp.log(u)) ** theta,
        "Frank": lambda u: -mp.log(mp.expm1(-theta * u) / mp.expm1(-theta)),
        "Joe": lambda u: -mp.log1p(-((1 - u) ** theta)),
    }[name]


def mp_derivative(name, theta, k):
    """``|psi^(k)|`` from its polynomial, differentiated term by term."""
    if k == 0:
        return mp_psi(name, theta)
    a = 1 / theta
    if name == "Clayton":
        c = mp.mpf(1)
        for j in range(k):
            c *= 1 + j * theta
        return lambda t: c * (1 + theta * t) ** (-a - k)
    # (powers of t^a for the Gumbel, of y = 1 / (e^r - 1) for the others)
    p = {0: mp.mpf(1)} if name == "Gumbel" else {1: mp.mpf(1)}
    for d in range(k if name == "Gumbel" else k - 1):
        q = dict.fromkeys(range(max(p) + 2), mp.mpf(0))
        for i, b in p.items():
            if name == "Gumbel":
                q[i + 1] += a * b
                q[i] += (d - a * i) * b
            else:
                q[i] += i * b
                q[i + 1] += (i - (a if name == "Joe" else 0)) * b
        p = q

    def poly(y):
        return sum(b * y**i for i, b in p.items())

    if name == "Gumbel":
        return lambda t: mp.exp(-(t**a)) * t**-k * poly(t**a)
    if name == "Frank":
        p1 = -mp.expm1(-theta)
        return lambda t: a * poly(1 / (mp.exp(t) / p1 - 1))
    return lambda t: a * (-mp.expm1(-t)) ** a * poly(1 / mp.expm1(t))


def mp_log_mass(name, theta, u, v):
    """The log of the signed sum with ``u`` observed and ``v`` right
    censored."""
    theta = mp.mpf(theta)
    inverse = mp_inverse(name, theta)
    start = sum((inverse(mp.mpf(x)) for x in u), mp.mpf(0))
    s = [inverse(mp.mpf(x)) for x in v]
    f = mp_derivative(name, theta, len(u))
    total = mp.mpf(0)
    for S in itertools.product((0, 1), repeat=len(s)):
        t = start + sum((x for x, b in zip(s, S) if b), mp.mpf(0))
        total += (-1) ** sum(S) * f(t)
    return total


@pytest.mark.parametrize("name", NAMES)
def test_generator_derivatives_in_high_precision(name):
    corners = ([1e-10], [1e-3] * 3, [0.5, 0.2], [0.9], [1 - 1e-6], [1e-10] * 9)
    with mp.workdps(700):
        for theta in RANGE[name]:
            for u in corners:
                logs = nd._log_t(name, np.array(u), theta)
                th = mp.mpf(theta)
                t = sum(mp_inverse(name, th)(mp.mpf(x)) for x in u)
                log_t = np.logaddexp.reduce(logs)[None]
                assert log_t[0] == pytest.approx(float(mp.log(t)), abs=1e-12)
                for k in (1, 2, 3, 5, 10):
                    got = nd._log_derivative(name, log_t, theta, k)[0]
                    exact = float(mp.log(mp_derivative(name, th, k)(t)))
                    assert got == pytest.approx(exact, rel=1e-12, abs=1e-11)
                exact = mp_psi(name, th)(t)
                with np.errstate(all="ignore"):
                    low, high = nd._log_psi(name, log_t, theta)
                assert low[0] == pytest.approx(float(mp.log(exact)), rel=1e-12)
                assert high[0] == pytest.approx(
                    float(mp.log(1 - exact)), rel=1e-12
                )


@pytest.mark.parametrize("name", NAMES)
def test_the_reference_derivatives_are_the_generators(name):
    # (the polynomials above against mpmath's own numerical derivative)
    with mp.workdps(80):
        theta = mp.mpf(THETA[name])
        for k in (1, 2, 4):
            by_diff = abs(mp.diff(mp_psi(name, theta), mp.mpf("0.7"), k))
            exact = mp_derivative(name, theta, k)(mp.mpf("0.7"))
            assert abs(by_diff / exact - 1) < 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_censored_mass_in_high_precision(name):
    """Observed and right-censored series anywhere from 1e-10 of either
    end of (0, 1), where the plain signed sum is below its rounding."""
    rng = np.random.default_rng(20)
    refined = 0
    for theta in RANGE[name]:
        with mp.workdps(1300 if theta >= 20 else 250):
            for rep in range(12):
                k, m = (0, 6) if rep == 0 else rng.integers([0, 1], [4, 5])
                draw = [
                    lambda n: rng.uniform(0.02, 0.98, n),
                    lambda n: 1 - 10.0 ** rng.uniform(-10, -0.3, n),
                    lambda n: 10.0 ** rng.uniform(-10, -0.1, n),
                ][rep % 3]
                u, v = draw(k), draw(m)
                exact = mp_log_mass(name, theta, u, v)
                if not exact > 0 or mp.log(exact) < -700:
                    continue  # below any float (and the reference's digits)
                with np.errstate(all="ignore"):
                    start = np.logaddexp.reduce(
                        nd._log_t(name, u, theta), initial=-np.inf
                    )[None]
                    s = nd._log_t(name, v, theta)[None]
                    got = nd._log_mass(name, start, s, int(k), theta)[0]
                    share = nd._direct(name, start, s, int(k), theta)[2][0]
                refined += share < nd._CANCELLED
                assert got == pytest.approx(float(mp.log(exact)), abs=5e-6)
    # (the refinement is reached)
    assert refined >= 3


@pytest.mark.parametrize("name, theta", [("Joe", 20.0), ("Frank", 10.0)])
def test_a_long_box_where_the_generator_is_exponential(name, theta):
    # Four early failures put T_0 at about 50, where psi falls as e^-t: a
    # box's series rises before it falls, and a number of terms chosen from
    # the distance to the singularity alone gave a log mass 5e-5 out.
    u = [0.055, 9.7e-6, 1.5e-8, 2.3e-9]
    v = [3.8e-7, 7.6e-4, 0.28, 0.23]
    with mp.workdps(700):
        for m in (2, 3, 4):
            for first in (v[:m], v[-m:]):
                exact = float(mp.log(mp_log_mass(name, theta, u, first)))
                start = np.logaddexp.reduce(
                    nd._log_t(name, np.array(u), theta)
                )
                s = nd._log_t(name, np.array(first), theta)[None]
                got = nd._log_mass(name, start[None], s, 4, theta)[0]
                assert got == pytest.approx(exact, abs=1e-9)


def test_ten_censored_series_in_the_far_corner():
    # every series beyond its 99.99% point, weakly dependent: 1e-40 or so
    for name, theta in (("Clayton", 0.1), ("Gumbel", 1.02), ("Joe", 1.0)):
        v = 1 - 1e-4 * np.arange(1, 11)
        copula = nd.for_axes(name, 10)
        with mp.workdps(250):
            exact = float(mp.log(mp_log_mass(name, theta, [], v)))
        got = np.log(copula._survival(v[None], theta)[0])
        assert got == pytest.approx(exact, abs=1e-6)


# -- two series: the bivariate family ---------------------------------------
def _dims(U, codes, width=0.05, window=None):
    out = []
    for d in range(U.shape[1]):
        u = U[:, d]
        ul, ur = np.zeros(len(u)), np.ones(len(u))
        if window is not None:
            ul, ur = np.full(len(u), window[d][0]), np.full(
                len(u), window[d][1]
            )
        out.append(
            {
                "c": codes[:, d],
                "u": u,
                "ulo": u - width,
                "uhi": u + width,
                "logf": np.zeros(len(u)),
                "ul": ul,
                "ur": ur,
                "has_trunc": window is not None,
            }
        )
    return out


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "window",
    [None, ((0.02, 1.0), (0.01, 1.0)), ((0.03, 0.97), (0.0, 0.96))],
    ids=["none", "left", "both"],
)
def test_two_series_are_the_bivariate_family(name, window):
    rng = np.random.default_rng(1)
    U = rng.uniform(0.1, 0.9, (320, 2))
    codes = np.array(list(itertools.product((-1, 0, 1, 2), repeat=2)) * 20)
    dims = _dims(U, codes, window=window)
    pair = FAMILIES[name]
    for theta in RANGE[name][1:5]:
        many = nd.for_axes(name, 2)
        # (an interval's likelihood is a difference of numbers near 1 in
        # both: 1e-14 of its terms, so more of a likelihood of e^-18)
        got = many._rows_loglik([theta], dims)
        exact = pair._rows_loglik([theta], dims)
        assert np.all(np.abs(got - exact) < 1e-9 + 1e-14 * np.exp(-exact))
        u, v = U.T
        close = {"rtol": 1e-10, "atol": 0}
        np.testing.assert_allclose(
            many.cdf(U, theta), pair.cdf(u, v, theta), **close
        )
        np.testing.assert_allclose(
            many.pdf(U, theta), pair.pdf(u, v, theta), **close
        )
        np.testing.assert_allclose(
            many._survival(U, theta), pair._survival(u, v, theta), **close
        )
        np.testing.assert_allclose(
            many.conditional_cdf(U, 1, [0], [theta]),
            pair.du(u, v, theta),
            **close,
        )


# -- three and more -------------------------------------------------------
@pytest.mark.parametrize("name", NAMES)
def test_margins_and_symmetry(name):
    rng = np.random.default_rng(2)
    U = rng.uniform(0.01, 0.99, (50, 4))
    codes = rng.integers(-1, 3, (50, 4))
    four, three = nd.for_axes(name, 4), nd.for_axes(name, 3)
    theta = THETA[name]
    # a series censored at its largest value integrates out
    whole = _dims(U, codes, width=0.005)
    whole[3] = {**whole[3], "c": np.full(50, -1), "u": np.full(50, 1 - 1e-10)}
    np.testing.assert_allclose(
        four._rows_loglik([theta], whole),
        three._rows_loglik([theta], whole[:3]),
        rtol=0,
        atol=1e-6,
    )
    # any order of the series
    dims = _dims(U, codes, width=0.005)
    order = [2, 0, 3, 1]
    np.testing.assert_allclose(
        four._rows_loglik([theta], [dims[d] for d in order]),
        four._rows_loglik([theta], dims),
        rtol=0,
        atol=1e-8,  # (the intervals' differences are rounded)
    )
    np.testing.assert_allclose(
        four._survival(U[:, order], theta),
        four._survival(U, theta),
        rtol=1e-11,
    )


def _box_nodes(low, high, nodes):
    x, w = np.polynomial.legendre.leggauss(nodes)
    sides = [
        (a + 0.5 * (b - a) * (x + 1), 0.5 * (b - a) * w)
        for a, b in zip(low, high)
    ]
    points = np.stack(np.meshgrid(*[p for p, _ in sides], indexing="ij"), -1)
    weights = np.einsum("i,j,k->ijk", *[q for _, q in sides])
    return points.reshape(-1, len(low)), weights.ravel()


@pytest.mark.parametrize("name", NAMES)
def test_density_integrates_to_one(name):
    # over the normal scores, from -8 to 8
    from scipy.stats import norm

    z, w = _box_nodes([-8.0] * 3, [8.0] * 3, 80)
    copula = nd.for_axes(name, 3)
    values = copula.pdf(norm.cdf(z), THETA[name]) * norm.pdf(z).prod(axis=1)
    assert float(w @ values) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("name", NAMES)
def test_every_censoring_is_the_integral_of_the_density(name):
    """Each of the 64 patterns of three series' censoring codes, and a
    truncation window, against the density integrated over the censored
    series by quadrature over the normal scores."""
    copula, theta = nd.for_axes(name, 3), THETA[name]
    u = np.array([0.35, 0.6, 0.45])
    codes = np.array(list(itertools.product((-1, 0, 1, 2), repeat=3)))
    U = np.broadcast_to(u, codes.shape)
    ll = copula._rows_loglik([theta], _dims(U, codes))
    from scipy.stats import norm

    for code, got in zip(codes, ll):
        free = np.flatnonzero(code != 0)
        if not free.size:
            assert got == pytest.approx(
                np.log(copula.pdf(u[None], theta)[0]), abs=1e-12
            )
            continue
        ranges = []
        for d in free:
            a = {-1: -8.0, 1: norm.ppf(u[d]), 2: norm.ppf(u[d] - 0.05)}
            b = {-1: norm.ppf(u[d]), 1: 8.0, 2: norm.ppf(u[d] + 0.05)}
            ranges.append((a[code[d]], b[code[d]]))
        x, w = np.polynomial.legendre.leggauss(70)
        sides = [
            (a + 0.5 * (b - a) * (x + 1), 0.5 * (b - a) * w) for a, b in ranges
        ]
        z = np.stack(
            np.meshgrid(*[p for p, _ in sides], indexing="ij"), -1
        ).reshape(-1, free.size)
        weight = sides[0][1]
        for _, q in sides[1:]:
            weight = np.multiply.outer(weight, q)
        points = np.tile(u, (len(z), 1))
        points[:, free] = norm.cdf(z)
        values = copula.pdf(points, theta) * norm.pdf(z).prod(axis=1)
        assert np.exp(got) == pytest.approx(
            float(weight.ravel() @ values), rel=1e-4
        )
    window = ((0.1, 0.9), (0.2, 1.0), (0.0, 0.8))
    truncated = copula._rows_loglik([theta], _dims(U, codes, window=window))
    signed = 0.0
    for ends in itertools.product((0, 1), repeat=3):
        corner = np.array([[window[d][e] for d, e in enumerate(ends)]])
        if (corner == 0).any():
            continue
        signed += (-1) ** (3 - sum(ends)) * copula.cdf(corner, theta)[0]
    np.testing.assert_allclose(ll - truncated, np.log(signed), atol=1e-8)


@pytest.mark.parametrize("name", NAMES)
def test_conditional_cdf(name):
    model = FAMILIES[name].from_params([THETA[name]], MARGINS)
    x = np.array([8.0, 18.0, 22.0])
    # P(X_0 <= x_0 | the others) is the integral of the density in x_0
    from scipy.integrate import quad

    def density(a):
        return model.pdf([[a, x[1], x[2]]])[0]

    part = quad(density, 0, x[0], epsabs=1e-13)[0]
    whole = part + quad(density, x[0], 80, epsabs=1e-13)[0]
    assert model.conditional_cdf(x, of=0) == pytest.approx(
        part / whole, abs=1e-6
    )
    pair = FAMILIES[name].from_params([THETA[name]], MARGINS[::2])
    assert model.conditional_cdf(x, of=2, given=[0]) == pytest.approx(
        pair.conditional_cdf([x[::2]], given_dim=0)[0], abs=1e-9
    )


# -- simulation -------------------------------------------------------------
@pytest.mark.parametrize("name", NAMES)
def test_draws_have_the_copula(name):
    size = 40_000
    for theta in (THETA[name], RANGE[name][1], RANGE[name][5]):
        copula = nd.for_axes(name, 3)
        U = copula.sample(size, [theta], 3)
        assert np.all((U > 0) & (U < 1))
        for u in ([0.3] * 3, [0.8, 0.6, 0.7]):
            for draws, value in (
                (U <= u, copula.cdf(np.array([u]), theta)[0]),
                (U > u, copula._survival(np.array([u]), theta)[0]),
            ):
                error = np.sqrt(value * (1 - value) / size)
                assert abs(draws.all(axis=1).mean() - value) < 4 * error
        # uniform margins
        assert np.all(np.abs(U.mean(axis=0) - 0.5) < 4 / np.sqrt(12 * size))


@pytest.mark.parametrize("name", NAMES)
def test_recovery_with_censoring(name):
    """1500 units of three series: the first right censored at its 70%
    point, the second left censored below its 15% point, the third read
    at whole intervals; every estimate within four standard errors."""
    truth = FAMILIES[name].from_params([THETA[name]], MARGINS)
    X = truth.random(1500, random_state=11)
    c = np.zeros(X.shape, int)
    right, left = MARGINS[0].qf(0.7), MARGINS[1].qf(0.15)
    c[X[:, 0] > right, 0] = 1
    c[X[:, 1] < left, 1] = -1
    c[:, 2] = 2
    xl, xr = X.copy(), X.copy()
    xl[:, 2] = 4 * np.floor(X[:, 2] / 4)
    xr[:, 2] = xl[:, 2] + 4
    X[:, 0] = np.minimum(X[:, 0], right)
    X[:, 1] = np.maximum(X[:, 1], left)
    X[:, 2] = xl[:, 2] + 2
    model = FAMILIES[name].fit(X, c=c, xl=xl, xr=xr, margins=[sp.Weibull] * 3)
    assert model.maximum == "not proven"
    se = np.sqrt(np.diag(model.covariance(margins=True)))
    truths = np.array([THETA[name], 10, 2, 20, 3, 30, 1.5])
    found = np.concatenate([model.params] + [m.params for m in model.margins])
    assert np.all(np.abs(found - truths) < 4 * se)


@pytest.mark.parametrize("name", NAMES)
def test_recovery_with_truncation(name):
    truth = FAMILIES[name].from_params([THETA[name]], MARGINS)
    X = truth.random(3000, random_state=12)
    entry = np.array([m.qf(0.2) for m in MARGINS])
    X = X[(X > entry).all(axis=1)]
    t = np.stack(
        [np.broadcast_to(entry, X.shape), np.full(X.shape, np.inf)], axis=-1
    )
    model = FAMILIES[name].fit(X, t=t, margins=MARGINS)
    se = float(model.standard_errors()[0])
    assert abs(model.params[0] - THETA[name]) < 4 * se


def test_joint_fit():
    truth = Clayton.from_params([1.4], MARGINS)
    X = truth.random(120, random_state=5)
    c = (X > 25).astype(int)
    X = np.minimum(X, 25.0)
    ifm = Clayton.fit(X, c=c, margins=[sp.Weibull] * 3)
    model = Clayton.fit(X, c=c, margins=[sp.Weibull] * 3, how="MLE")
    assert model.neg_ll() <= ifm.neg_ll() + 1e-6
    lo, hi = model.param_cb("theta")
    assert lo < model.params[0] < hi
    # a two-stage fit has no likelihood-ratio bound, and says what has
    with pytest.raises(ValueError, match="how='MLE'"):
        ifm.param_cb("theta", method="lr")


@pytest.mark.parametrize("name", NAMES)
def test_bounds(name):
    pair = FAMILIES[name]
    X = pair.from_params([THETA[name]], MARGINS).random(150, random_state=5)
    c = (X > 25).astype(int)
    X = np.minimum(X, 25.0)
    model = pair.fit(X, c=c, margins=MARGINS)
    # the likelihood-ratio bound is where twice the drop is chi-squared's
    lr = model.param_cb("theta", method="lr")
    data = MultivariateSurpyvalData(X, c=c)
    dims = [
        model.copula._prepare_dim(MARGINS[d], *data.dimension(d))
        for d in range(3)
    ]
    for end in lr:
        drop = model.copula.neg_ll([end], dims, data.n) - model.neg_ll()
        assert 2 * drop == pytest.approx(3.841459, rel=1e-4)
    np.testing.assert_allclose(model.param_cb("theta"), lr, rtol=0.1)
    # Kendall's tau: one for every pair, so its bound is the parameter's
    np.testing.assert_allclose(
        model.kendall_tau_cb(method="lr"),
        [pair.kendall_tau(end) for end in lr],
        rtol=1e-9,
    )
    assert model.spearman_rho_cb().shape == (2,)
    point = [8.0, 18.0, 22.0]
    for method in ("wald", "lr", "bootstrap"):
        kw = {"n_boot": 60, "random_state": 0} if method == "bootstrap" else {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lo, hi = np.ravel(model.cb(point, method=method, **kw))
            low, high = model.kendall_tau_cb(method=method, **kw)
        assert lo < model.sf(point) < hi
        assert low < model.kendall_tau()[0, 1] < high


def test_rank_based_covariance_of_three_series():
    """KaplanMeier margins (the pseudo-likelihood of the ranks): the
    standard error of Genest, Ghoudi and Rivest (1995) against the spread
    of 150 fits."""
    truth = Clayton.from_params([1.4], MARGINS)
    rng = np.random.default_rng(13)
    fits = [
        Clayton.fit(truth.random(150, rng), margins=[sp.KaplanMeier] * 3)
        for _ in range(150)
    ]
    spread = np.std([m.params[0] for m in fits], ddof=1)
    se = np.mean([m.standard_errors()[0] for m in fits[:20]])
    # (the spread of 150 is within 4 / sqrt(300) = 23% of its own)
    assert se == pytest.approx(spread, rel=0.23)


def test_dependence_measures_are_the_pairs():
    for name, pair in FAMILIES.items():
        model = pair.from_params([THETA[name]], MARGINS)
        for measure in ("kendall_tau", "spearman_rho"):
            out = getattr(model, measure)()
            assert out.shape == (3, 3)
            np.testing.assert_array_equal(np.diag(out), 1.0)
            assert (
                out[0, 2] == out[1, 0] == getattr(pair, measure)(THETA[name])
            )
        lower, upper = model.tail_dependence()
        assert (lower[0, 1], upper[0, 1]) == pair.tail_dependence(THETA[name])
    with pytest.raises(ValueError, match="no correlation matrix"):
        model.correlation


@pytest.mark.parametrize("name", NAMES)
def test_serialisation(name):
    truth = FAMILIES[name].from_params([THETA[name]], MARGINS)
    X = truth.random(80, random_state=4)
    model = FAMILIES[name].fit(X, margins=[sp.Weibull] * 3)
    saved = model.to_dict()
    assert (saved["copula"], saved["axes"]) == (f"Multivariate{name}", 3)
    back = CopulaModel.from_dict(saved)
    x = [[8.0, 18.0, 22.0], [15.0, 25.0, 60.0]]
    np.testing.assert_array_equal(back.sf(x), model.sf(x))
    np.testing.assert_array_equal(
        back.param_cb("theta"), model.param_cb("theta")
    )
    assert repr(back.copula) == f"{name} copula of 3 series"
    np.testing.assert_array_equal(
        back.random(5, random_state=1), model.random(5, random_state=1)
    )


# -- refusals and warnings ----------------------------------------------------
def test_refusals():
    X = Clayton.from_params([2.0], MARGINS).random(20, random_state=0)
    three = [sp.Weibull] * 3
    with pytest.raises(ValueError, match="AMH copula takes two series, got 3"):
        AMH.fit(X, margins=three)
    with pytest.raises(ValueError, match="AMH copula takes two series"):
        AMH.from_params([0.5], MARGINS)
    for family in (Clayton, Gumbel, Joe):
        with pytest.raises(ValueError, match="is not rotated"):
            family.fit(X, margins=three, rotation=180)
        with pytest.raises(ValueError, match="is not rotated"):
            family.from_params([2.0], MARGINS, rotation=90)
        with pytest.raises(ValueError, match="rotated 180 degrees takes two"):
            family.rotated(180).fit(X, margins=three)
    with pytest.raises(ValueError, match="theta above 0"):
        Frank.from_params([-2.0], MARGINS)
    with pytest.raises(ValueError, match="theta above 0"):
        Frank.fit(X, margins=three, init=[-2.0])
    with pytest.raises(ValueError, match="outside its bounds"):
        Gumbel.from_params([0.5], MARGINS)
    with pytest.raises(ValueError, match="up to 10 series, got 11"):
        Joe.from_params([2.0], [MARGINS[0]] * 11)
    with pytest.raises(ValueError, match="needs 3 margins"):
        Clayton.fit(X, margins=[sp.Weibull] * 2)


def test_negative_dependence_ends_at_independence():
    rng = np.random.default_rng(6)
    z = rng.standard_normal((200, 3))
    x = np.exp(z - 0.9 * z.mean(axis=1, keepdims=True))
    for family in (Clayton, Gumbel, Joe, Frank):
        with pytest.warns(UserWarning, match="independence copula.*mean Ken"):
            model = family.fit(x, margins=[sp.LogNormal] * 3)
        assert model.neg_ll() == pytest.approx(
            sum(m.neg_ll() for m in model.margins), abs=1e-3
        )


def test_perfect_dependence():
    x = np.sort(sp.Weibull.random(30, 10, 2, random_state=0))
    comonotone = np.column_stack([x, 2 * x, x**1.5])
    with pytest.warns(UserWarning, match="No finite maximum.*every pair"):
        Clayton.fit(comonotone, margins=[sp.Weibull] * 3)
    # Weibull margins do not map x onto x + 3: a maximum, set by how nearly
    comonotone[:, 2] = x + 3
    with pytest.warns(UserWarning, match="in the same order in every one"):
        model = Clayton.fit(comonotone, margins=[sp.Weibull] * 3)
    assert model.maximum == "not proven"
    # one such pair of three has a maximum: one theta serves them all
    X = Clayton.from_params([2.0], MARGINS).random(100, random_state=7)
    X[:, 1] = 2 * X[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Clayton.fit(X, margins=[sp.Weibull] * 3).maximum == "not proven"


def test_the_data_object_and_counts():
    X = Joe.from_params([2.0], MARGINS).random(60, random_state=8)
    n = np.ones(60, int)
    n[:10] = 3
    by_count = Joe.fit(
        MultivariateSurpyvalData(X, n=n), margins=[sp.Weibull] * 3
    )
    rows = Joe.fit(np.repeat(X, n, axis=0), margins=[sp.Weibull] * 3)
    np.testing.assert_allclose(by_count.params, rows.params, rtol=1e-6)
    assert isinstance(by_count.copula, Copula)


def test_ten_series_fit():
    margins = [sp.Weibull.from_params([10.0, 2.0])] * 10
    X = Gumbel.from_params([1.5], margins).random(150, random_state=9)
    c = (X > 9).astype(int)
    model = Gumbel.fit(np.minimum(X, 9.0), c=c, margins=margins)
    se = float(model.standard_errors()[0])
    assert model.maximum == "not proven"
    assert abs(model.params[0] - 1.5) < 4 * se


def _row(name, theta, codes, u, end=None):
    """One row's log-likelihood under the copula alone, and whether it is
    known; ``end`` the upper ends of the interval-censored series."""
    u = np.asarray(u, dtype=float)
    end = u if end is None else np.asarray(end, dtype=float)
    dims = [
        {
            "c": np.array([c]),
            "u": u[[j]],
            "ulo": u[[j]],
            "uhi": end[[j]],
            "logf": np.zeros(1),
            "has_trunc": False,
        }
        for j, c in enumerate(codes)
    ]
    known = np.ones(1, dtype=bool)
    ll = nd.for_axes(name, len(codes))._rows_loglik([theta], dims, known)
    return float(ll[0]), bool(known[0])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("codes", [(0, 0, 0), (0, 1, -1), (0, 2, 0)])
def test_a_row_too_unlikely_for_a_float_is_itself(name, codes):
    """Its log-likelihood is its own, not that of the smallest number kept
    (1e-300), which did not move with the parameter."""
    theta, u = 60.0, [1e-9, 1 - 1e-9, 0.5]
    if codes[1] == 1:
        u = [1e-9, 0.9, 1e-10]
    end = [1.0, 1 - 1e-10, 1.0]
    found, known = _row(name, theta, codes, u, end)
    with mp.workdps(4000 if name == "Frank" else 1500):
        psi, inverse = mp_psi(name, mp.mpf(theta)), mp_inverse(name, theta)
        t = [inverse(mp.mpf(v)) for v in u]
        k = codes.count(0)
        fixed = mp.fsum(t[j] for j in range(3) if codes[j] in (0, -1))
        sign_at = [(1, fixed)]
        if codes[1] == 1:
            sign_at.append((-1, fixed + t[1]))
        if codes[1] == 2:
            near = inverse(mp.mpf(end[1]))
            sign_at = [(1, fixed + near), (-1, fixed + t[1])]
        total = mp.fsum(
            s
            * abs(mp.diff(psi, at, k, h=at * mp.mpf(10) ** (-mp.mp.dps // 6)))
            for s, at in sign_at
        )
        for j in range(3):
            if codes[j] == 0:
                at = mp.mpf(u[j])
                step = at * (1 - at) * mp.mpf(10) ** (-mp.mp.dps // 6)
                total *= abs(mp.diff(inverse, at, h=step))
        exact = float(mp.log(total))
    assert known
    assert found == pytest.approx(exact, rel=1e-9)
    if name != "Frank" and codes == (0, 0, 0):
        # (log 1e-300; a Frank's density does not fall that fast)
        assert exact < -690.8


def test_a_row_of_no_probability_is_said_not_to_be_known():
    ll, known = _row("Clayton", 2.0, (0, 2, 0), [0.3, 0.6, 0.5], [1, 0.6, 1])
    assert not known and ll == pytest.approx(np.log(1e-300))
