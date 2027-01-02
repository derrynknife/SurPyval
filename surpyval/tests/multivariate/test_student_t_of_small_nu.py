"""The Student-t copula of three series or more at a small ``nu`` (#2464),
where a margin's quantile, or its square, is out of the range of a float:
against a sum over the vector's common scale."""

import numpy as np
import pytest
from scipy.special import gammainc, gammaln, ndtr, ndtri

import surpyval as sp
from surpyval.multivariate import MultivariateSurpyvalData, StudentT
from surpyval.multivariate.parametric.copula import elliptical_nd
from surpyval.multivariate.parametric.copula._scores import _t_scores
from surpyval.multivariate.parametric.copula.elliptical_nd import for_axes

#: Three series that are independent given one factor, by its loads on them,
#: and their correlations
LOADS = np.array([0.7, 0.8, 0.5])
RHO = (0.56, 0.35, 0.4)
EXPONENTIAL = sp.Exponential.from_params([1.0])


def _log_F(y, nu):
    """The log of the chance that the root of a chi-squared over its degrees
    of freedom ``nu`` is at most ``exp(y)``."""
    a = 0.5 * nu
    log_q = 2.0 * y + np.log(a)
    q = np.exp(np.minimum(log_q, 700.0))
    small = q < 1e-12
    with np.errstate(divide="ignore"):
        rest = np.log(gammainc(a, np.where(small, 1.0, q)))
    return np.where(small, a * log_q - gammaln(a + 1.0), rest)


def _box(lo, hi, nu, loads=LOADS):
    """The chance that each series is between its quantiles of ``lo`` and
    ``hi``: a normal box at each common scale, over that scale's
    distribution, by 2e-3 of its log around each limit (between two limits
    far apart the box does not change), and over the factor."""
    limits = []
    for u in (lo, hi):
        u = np.asarray(u, dtype=float)
        ends = np.isin(u, [0.0, 1.0])
        sign, size = _t_scores(ndtri(np.where(ends, 0.3, u)), nu)
        limits.append(
            (
                np.where(ends, np.where(u == 0.0, -1.0, 1.0), sign),
                np.where(ends, np.inf, size),
            )
        )
    finite = np.concatenate([size for _, size in limits])
    finite = finite[np.isfinite(finite)]
    top = 0.5 * np.log(1500.0 / nu)
    near = np.linspace(-32.0, 4.5, 18_000)
    y = np.concatenate([-size + near for size in finite] + [[top]])
    y = np.unique(y[y <= top])
    F = np.exp(_log_F(y, nu))
    middle = 0.5 * (y[1:] + y[:-1])
    w = np.linspace(-8.0, 8.0, 81)
    weight = np.exp(-0.5 * w * w) * (w[1] - w[0]) / np.sqrt(2.0 * np.pi)
    sd = np.sqrt(1.0 - loads**2)

    def box(y):
        out = np.ones((y.size, w.size))
        for j in range(len(loads)):
            each = []
            for sign, size in limits:
                with np.errstate(over="ignore"):
                    end = sign[j] * np.exp(np.minimum(size[j] + y, 50.0))
                each.append(ndtr((end[:, None] - loads[j] * w) / sd[j]))
            out *= each[1] - each[0]
        return out @ weight

    return F[0] * box(y[:1])[0] + np.sum(box(middle) * np.diff(F))


CHANCES = [(0.001, 0.4, 0.45), (0.3, 0.4, 0.45), (0.8, 0.9, 0.3)]


@pytest.mark.parametrize("nu", [0.1, 0.02, 0.01, 0.005, 0.002, 1e-4])
@pytest.mark.parametrize("u", CHANCES)
def test_the_chance_that_all_fail_or_none_does(nu, u):
    copula, params = for_axes("StudentT", 3, "unstructured"), (*RHO, nu)
    below = copula.cdf(np.array([u]), *params)[0]
    above = copula._survival(np.array([u]), *params)[0]
    np.testing.assert_allclose(below, _box(np.zeros(3), u, nu), rtol=1e-6)
    np.testing.assert_allclose(above, _box(u, np.ones(3), nu), rtol=1e-6)
    assert below < min(u)
    assert above < 1.0 - max(u)


@pytest.mark.parametrize("nu", [0.002, 0.01, 0.05])
def test_four_series(nu):
    loads = np.array([0.7, 0.8, 0.5, -0.6])
    copula = for_axes("StudentT", 4, "unstructured")
    rho = [loads[i] * loads[j] for i, j in copula.pairs]
    u = np.array([0.3, 0.4, 0.45, 0.7])
    taken = copula.cdf(u[None], *rho, nu)[0]
    # (a fixed lattice's accuracy)
    np.testing.assert_allclose(
        taken, _box(np.zeros(4), u, nu, loads), rtol=5e-4
    )


@pytest.mark.parametrize("nu", [0.1, 0.01, 0.002])
def test_the_limits_of_the_copula(nu):
    """At 1 in every other series it is the series' own; and a missing value
    stays one."""
    copula, params = for_axes("StudentT", 3, "unstructured"), (*RHO, nu)
    U = np.array([[0.001, 1.0, 1.0], [1.0, 0.4, 1.0], [0.2, np.nan, 0.3]])
    out = copula.cdf(U, *params)
    np.testing.assert_allclose(out[:2], [0.001, 0.4], rtol=1e-6)
    assert np.isnan(out[2])
    assert np.isnan(copula.pdf(U, *params)[2])


def _joint(sign, size, R, nu, given=None):
    """The log of the t density at the quantiles ``sign * exp(size)``, by its
    integral over the common scale; with ``given``, of the chance besides that
    another series (its sign, size and correlations) is below its own."""
    step = 2e-3
    top = size.max()
    y = np.arange(-40.0, 4.0, step)
    r = np.exp(y)
    z = sign * np.exp(size - top)
    inverse = np.linalg.inv(R)
    a = 0.5 * nu
    log_f = np.log(2.0) + a * np.log(a) - gammaln(a) + nu * (y - top)
    log_f = log_f - a * np.exp(2.0 * (y - top)) + len(z) * (y - top)
    log_f = log_f - 0.5 * r * r * (z @ inverse @ z)
    log_f = log_f - 0.5 * np.linalg.slogdet(2.0 * np.pi * R)[1]
    chance = 1.0
    if given is not None:
        s, v, r1 = given
        mean = r * (r1 @ inverse @ z)
        end = s * np.exp(np.minimum(v - top + y, 50.0))
        chance = ndtr((end - mean) / np.sqrt(1.0 - r1 @ inverse @ r1))
    most = log_f.max()
    return most + np.log(np.sum(np.exp(log_f - most) * chance) * step)


@pytest.mark.parametrize("nu", [0.05, 0.01, 0.002])
@pytest.mark.parametrize("apart", [0.0, 0.5, 20.0])
def test_the_density_and_the_conditional(nu, apart):
    """At quantiles next to each other, and a little and much further out."""
    copula, params = for_axes("StudentT", 3, "unstructured"), (*RHO, nu)
    u = 0.3 - apart * nu * np.array([0.05, 0.15, 0.0])
    sign, size = _t_scores(ndtri(u), nu)
    R = copula._split(params)[0]
    each = [_joint(sign[[j]], size[[j]], np.eye(1), nu) for j in range(3)]
    np.testing.assert_allclose(
        np.log(copula.pdf(u[None], *params)[0]),
        _joint(sign, size, R, nu) - sum(each),
        atol=1e-6,
    )
    O = [1, 2]
    pair = sign[O], size[O], R[np.ix_(O, O)], nu
    below = _joint(*pair, given=(sign[0], size[0], R[0, O]))
    np.testing.assert_allclose(
        copula.conditional_cdf(u[None], 0, O, params)[0],
        np.exp(below - _joint(*pair)),
        rtol=1e-6,
    )


def _loglik(c, x, nu, xl=None, xr=None, t=None, rho=(0.6, 0.3, 0.5)):
    """One row's log-likelihood with exponential margins."""
    data = MultivariateSurpyvalData(
        np.array([x]),
        np.array([c]),
        t=t,
        xl=None if xl is None else np.array([xl]),
        xr=None if xr is None else np.array([xr]),
    )
    copula = for_axes("StudentT", 3, "unstructured")
    dims = [
        copula._prepare_dim(EXPONENTIAL, *data.dimension(d)) for d in range(3)
    ]
    known = np.ones(1, dtype=bool)
    with np.errstate(all="ignore"):
        out = copula._rows_loglik((*rho, nu), dims, known)
    assert known[0]
    return out[0]


def _age(u):
    return -np.log1p(-np.asarray(u, dtype=float))


@pytest.mark.parametrize("nu", [0.1, 0.02, 0.002])
def test_windows(nu):
    """Three units seen to fail in intervals, of late entry."""
    low, high, entry = (0.3, 0.4, 0.2), (0.35, 0.9, 0.6), (0.1, 0.3, 0.15)
    t = np.array([[(e, np.inf) for e in _age(entry)]])
    taken = _loglik(
        (2, 2, 2),
        _age(low),
        nu,
        xl=_age(low),
        xr=_age(high),
        t=t,
        rho=RHO,
    )
    # (and the likelihood's own window, by its probabilities)
    copula = for_axes("StudentT", 3, "unstructured")
    R, _ = copula._split((*RHO, nu))
    dims = [
        {"ul": np.array([e]), "ur": np.array([1.0]), "at": None} for e in entry
    ]
    window = copula._truncation_logmass(R, nu, dims)[0]
    whole = _box(entry, np.ones(3), nu)
    np.testing.assert_allclose(window, np.log(whole), rtol=1e-6)
    np.testing.assert_allclose(
        taken, np.log(_box(low, high, nu) / whole), rtol=1e-5
    )


@pytest.mark.parametrize(
    "u, expected", [(1e-9, -397.354), (1e-15, -673.664), (1e-20, -903.923)]
)
def test_the_same_with_every_scipy(monkeypatch, u, expected):
    """An interval beside a value far in its tail: SciPy's t quantile stopped
    at -1e100 before 1.17."""
    row = {
        "c": (2, 0, 0),
        "x": (_age(0.4), _age(u), _age(0.5)),
        "xl": (_age(0.4), _age(u), _age(0.5)),
        "xr": (_age(0.45), _age(u), _age(0.5)),
    }
    now = _loglik(nu=0.1, **row)
    own = elliptical_nd.StudentT._quantile

    def stops(nu, p, q):
        return np.clip(own(nu, p, q), -1e100, 1e100)

    monkeypatch.setattr(
        type(elliptical_nd.StudentT), "_quantile", staticmethod(stops)
    )
    then = _loglik(nu=0.1, **row)
    np.testing.assert_allclose(now, then, rtol=1e-9)
    # (the margins' densities, next to nothing, with the copula's)
    margins = np.log1p(-u) + np.log(0.5)
    np.testing.assert_allclose(now - margins, expected, atol=1e-2)
