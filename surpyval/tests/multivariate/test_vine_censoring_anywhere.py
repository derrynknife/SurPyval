"""Censored rows in a vine copula (``vine.py``) with the censored series
anywhere in its order, and in more than two series.

A row's likelihood is the vine's density integrated over its censored
series: in closed form at the vine's ends (``test_vine_censoring.py``)
and by quadrature over each other censored series
(``VineCopula._integrated_log_density``). No other implementation
exists to compare with, so the references are:

1. the Gaussian and Student-t copulas, which a vine of Gaussian (or
   Student-t) pair-copulas on the partial correlations is, and whose
   censored likelihood is computed another way (``elliptical_nd.py``:
   closed forms for one or two censored series);
2. the closed form at the ends, with the ends integrated by the
   quadrature instead;
3. likelihoods computed independently: a vine whose censored series has
   independence pair-copulas, where the integral is the length of the
   censoring range, and ``scipy.integrate`` of the vine's density.

The tolerances are the accuracy the quadrature is documented to have
(``DECISIONS.md``, vine copulas censored anywhere); seeds, sample sizes
and tolerances were fixed before any result was seen.
"""

import warnings

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtr, ndtri

import surpyval as sp
from surpyval.multivariate import (
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    StudentT,
    Vine,
)
from surpyval.multivariate.parametric.copula import vine as vine_module
from surpyval.multivariate.parametric.copula.elliptical_nd import for_axes
from surpyval.multivariate.parametric.copula.vine import VineCopula, _arg
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData

R4 = np.array(
    [
        [1.0, 0.6, 0.3, 0.2],
        [0.6, 1.0, 0.5, 0.1],
        [0.3, 0.5, 1.0, 0.4],
        [0.2, 0.1, 0.4, 1.0],
    ]
)
U_CLIP = 1e-10


def _margins(D):
    return [
        sp.Weibull.from_params([10.0 * (d + 1), 1.5 + 0.5 * d])
        for d in range(D)
    ]


def _partial(R, a, b, given):
    idx = [a, b] + list(given)
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])


def _elliptical_vine(kind, order, family, nu=None, R=R4):
    D = R.shape[0]
    probe = VineCopula(kind, order, [[family] * (D - t) for t in range(1, D)])
    params = []
    for edge in probe.edges:
        params.append(_partial(R, *edge.pair, edge.given))
        if nu is not None:
            params.append(nu + len(edge.given))
    return probe, np.asarray(params)


def _censor(X, axes, seed):
    """``X`` with each series of ``axes`` censored in some rows: right,
    left and interval, alone and together."""
    X = X.copy()
    c = np.zeros(X.shape, int)
    xl, xr = X.copy(), X.copy()
    rng = np.random.default_rng(seed)
    kinds = rng.integers(0, 4, (X.shape[0], len(axes)))
    for col, axis in enumerate(axes):
        right, left, interval = (kinds[:, col] == k for k in (1, 2, 3))
        c[right, axis] = 1
        c[left, axis] = -1
        c[interval, axis] = 2
        xl[interval, axis] = 0.5 * X[interval, axis]
        xr[interval, axis] = 1.5 * X[interval, axis]
        X[right, axis] *= 0.6
        X[left, axis] *= 1.7
    xl = np.where(c == 2, xl, X)
    xr = np.where(c == 2, xr, X)
    return MultivariateSurpyvalData(X, c=c, xl=xl, xr=xr)


def _gaussian_rows(axes, seed, size=60):
    margins = _margins(4)
    truth = Gaussian.from_params(
        [R4[i, j] for i, j in for_axes("Gaussian", 4, "unstructured").pairs],
        margins,
    )
    X = truth.random(size, random_state=seed)
    return margins, _censor(X, axes, seed + 1)


def _dims(copula, margins, data):
    return [
        copula._prepare_dim(margins[d], *data.dimension(d))
        for d in range(data.D)
    ]


def _args(c, U, lo=None, hi=None):
    """The arguments of ``_integrated_log_density`` for the rows ``U``
    with censoring codes ``c`` (and interval ends ``lo``, ``hi``)."""
    lo = U if lo is None else lo
    hi = U if hi is None else hi
    return [
        _arg(c[:, d], U[:, d], lo[:, d], hi[:, d]) for d in range(U.shape[1])
    ]


VINES = [("d", [0, 1, 2, 3]), ("d", [2, 0, 3, 1]), ("c", [1, 3, 0, 2])]


# -- 1. the Gaussian and Student-t copulas ------------------------------------
@pytest.mark.parametrize("kind, order", VINES)
@pytest.mark.parametrize("axes", [(1, 2), (0, 3), (0, 1, 2), (0, 1, 2, 3)])
def test_a_gaussian_vine_censored_anywhere_is_the_gaussian_copula(
    kind, order, axes
):
    vine, params = _elliptical_vine(kind, order, Gaussian)
    margins, data = _gaussian_rows(axes, seed=4801)
    gaussian = for_axes("Gaussian", 4, "unstructured")
    rho = [R4[i, j] for i, j in gaussian.pairs]
    ours = vine._rows_loglik(params, _dims(vine, margins, data))
    expected = gaussian._rows_loglik(rho, _dims(gaussian, margins, data))
    censored = np.sum(data.c != 0, axis=1)
    inner = vine_module._inner(kind, order, data.c)
    assert inner.max() == min(2, len(set(axes) - set(vine.ends)))
    # the Gaussian copula's own rectangle is in closed form for one or
    # two censored series, a quadrature for three and a lattice rule
    # (of about 1e-5) for four
    for count, atol in ((1, 1e-8), (2, 1e-8), (3, 1e-6), (4, 1e-4)):
        rows = censored == count
        np.testing.assert_allclose(
            ours[rows], expected[rows], rtol=0, atol=atol
        )
    whole = censored == 0
    np.testing.assert_allclose(
        ours[whole], expected[whole], rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("kind, order", VINES)
def test_a_student_t_vine_censored_anywhere_is_the_student_t_copula(
    kind, order
):
    vine, params = _elliptical_vine(kind, order, StudentT, nu=4.0)
    inner = [d for d in range(4) if d not in vine.ends]
    margins, data = _gaussian_rows(inner, seed=4802, size=40)
    t = for_axes("StudentT", 4, "unstructured")
    theta = [R4[i, j] for i, j in t.pairs] + [4.0]
    ours = vine._rows_loglik(params, _dims(vine, margins, data))
    expected = t._rows_loglik(theta, _dims(t, margins, data))
    assert np.sum(np.all(data.c[:, inner] != 0, axis=1)) > 3
    np.testing.assert_allclose(ours, expected, rtol=0, atol=1e-8)


# -- 2. the closed form at the ends -------------------------------------------
MIXED = {
    3: ([[Clayton, Gumbel], [Frank]], [2.0, 1.8, 3.0]),
    4: (
        [[Clayton, Gaussian, Gumbel.rotated(180)], [Frank, Joe], [StudentT]],
        [2.0, 0.5, 1.6, 3.0, 1.5, 0.3, 5.0],
    ),
}


@pytest.mark.parametrize("kind", ["d", "c"])
@pytest.mark.parametrize("D", [3, 4])
def test_the_ends_by_quadrature_are_the_closed_form(kind, D):
    families, params = MIXED[D]
    order = list(range(D))[::-1] if kind == "c" else list(range(D))
    vine = VineCopula(kind, order, families)
    params = np.asarray(params)
    U = vine.sample(40, params, random_state=4803)
    X = np.column_stack([m.qf(U[:, d]) for d, m in enumerate(_margins(D))])
    margins = _margins(D)
    data = _censor(X, vine.ends, seed=4804)
    assert np.sum(np.all(data.c[:, list(vine.ends)] != 0, axis=1)) > 5
    dims = _dims(vine, margins, data)
    codes = np.column_stack([d["c"] for d in dims])
    args = _args(
        codes,
        np.column_stack([d["u"] for d in dims]),
        np.column_stack([d["ulo"] for d in dims]),
        np.column_stack([d["uhi"] for d in dims]),
    )
    for a, b in ((1, 0), (0, 1), (1, 1)):
        ends = [e for e, on in zip(vine.ends, (a, b)) if on]
        rows = np.all(codes[:, ends] != 0, axis=1) & np.all(
            np.delete(codes, ends, axis=1) == 0, axis=1
        )
        assert rows.sum() >= 3
        picked = [vine_module._rows_of(arg, rows) for arg in args]
        closed = vine._censored_log_density(picked, params)
        for over in ([ends[0]], ends):
            # (one end by quadrature and the other in closed form, then
            # both by quadrature)
            general = vine._integrated_log_density(picked, params, over)
            np.testing.assert_allclose(general, closed, rtol=0, atol=1e-8)


# -- 3. exact small cases -----------------------------------------------------
@pytest.mark.parametrize("kind", ["d", "c"])
def test_a_censored_series_with_independence_pair_copulas_factorises(kind):
    # series 1 (the middle of the D-vine, the root of the C-vine) is
    # independent of the others, which a Clayton copula joins: the
    # density integrated over series 1 is the Clayton density of the
    # others times the length of series 1's censoring range
    families = [[Independence, Independence], [Clayton]]
    order = [0, 1, 2] if kind == "d" else [1, 0, 2]
    vine = VineCopula(kind, order, families)
    params = np.array([2.5])
    rng = np.random.default_rng(4805)
    U = rng.uniform(0.02, 0.98, (30, 3))
    c = np.zeros(U.shape, int)
    c[:, 1] = np.repeat([1, -1, 2], 10)
    lo, hi = U.copy(), U.copy()
    lo[:, 1] = np.where(c[:, 1] == 2, 0.4 * U[:, 1], U[:, 1])
    hi[:, 1] = np.where(c[:, 1] == 2, 0.4 * U[:, 1] + 0.5, U[:, 1])
    length = np.where(
        c[:, 1] == 1,
        1 - U_CLIP - U[:, 1],
        np.where(c[:, 1] == -1, U[:, 1] - U_CLIP, 0.5),
    )
    expected = np.log(Clayton.pdf(U[:, 0], U[:, 2], 2.5)) + np.log(length)
    got = vine._integrated_log_density(_args(c, U, lo, hi), params, [1])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def _brute(vine, params, U, c, lo, hi):
    """Each row's log density integrated over its censored series by
    ``scipy.integrate`` (``quad`` for one, ``dblquad`` for two), on the
    normal scores of the censoring ranges."""
    out = np.empty(U.shape[0])
    for r in range(U.shape[0]):
        over = np.flatnonzero(c[r])
        ends = []
        for d in over:
            a = lo[r, d] if c[r, d] == 2 else U[r, d]
            b = hi[r, d] if c[r, d] == 2 else U[r, d]
            a = U_CLIP if c[r, d] == -1 else a
            b = 1 - U_CLIP if c[r, d] == 1 else b
            ends.append((ndtri(a), ndtri(b)))

        def f(*z):
            row = U[r : r + 1].copy()
            row[0, over] = ndtr(z)
            weight = np.exp(-0.5 * np.sum(np.square(z)))
            weight /= (2 * np.pi) ** (len(z) / 2)
            return float(np.exp(vine._log_density(row, params)[0]) * weight)

        options = {"epsabs": 0, "epsrel": 1e-10, "limit": 200}
        if len(over) == 1:
            value = integrate.quad(f, *ends[0], **options)[0]
        else:
            value = integrate.nquad(
                lambda y, x: f(x, y), [ends[1], ends[0]], opts=options
            )[0]
        out[r] = np.log(value)
    return out


def _mixed_rows(D, kind, order, censored, seed, size):
    families, params = MIXED[D]
    vine = VineCopula(kind, order, families)
    params = np.asarray(params)
    rng = np.random.default_rng(seed)
    U = vine.sample(size, params, random_state=rng)
    c = np.zeros(U.shape, int)
    lo, hi = U.copy(), U.copy()
    for d in censored:
        c[:, d] = rng.choice([1, -1, 2], size)
        shift = rng.uniform(0.3, 0.9, size)
        U[:, d] = np.where(
            c[:, d] == 1,
            U[:, d] * shift,
            np.where(c[:, d] == -1, 1 - (1 - U[:, d]) * shift, U[:, d]),
        )
        lo[:, d] = np.where(c[:, d] == 2, U[:, d] * shift, U[:, d])
        hi[:, d] = np.where(c[:, d] == 2, 1 - (1 - U[:, d]) * shift, U[:, d])
    return vine, params, U, c, lo, hi


@pytest.mark.parametrize(
    "D, kind, order, censored",
    [
        (3, "d", [0, 1, 2], [1]),
        (3, "c", [1, 0, 2], [1]),
        (4, "d", [0, 1, 2, 3], [2]),
        (4, "c", [0, 1, 2, 3], [0]),
        (4, "c", [0, 1, 2, 3], [1]),
    ],
)
def test_one_censored_series_against_scipy_quad(D, kind, order, censored):
    vine, params, U, c, lo, hi = _mixed_rows(
        D, kind, order, censored, seed=4806, size=12
    )
    got = vine._integrated_log_density(_args(c, U, lo, hi), params, censored)
    expected = _brute(vine, params, U, c, lo, hi)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    "D, kind, order, censored",
    [
        (4, "d", [0, 1, 2, 3], [1, 2]),
        (4, "c", [0, 1, 2, 3], [0, 1]),
        (4, "d", [0, 1, 2, 3], [0, 2]),  # an end and a series away from it
        (4, "c", [0, 1, 2, 3], [1, 3]),
    ],
)
def test_two_censored_series_against_scipy_nquad(D, kind, order, censored):
    vine, params, U, c, lo, hi = _mixed_rows(
        D, kind, order, censored, seed=4807, size=2
    )
    # (through ``_rows_loglik``, so that an end is in closed form)
    dims = []
    for d in range(D):
        arg = _arg(c[:, d], U[:, d], lo[:, d], hi[:, d])
        arg["logf"] = np.zeros(U.shape[0])
        dims.append(arg)
    got = vine._rows_loglik(params, dims)
    expected = _brute(vine, params, U, c, lo, hi)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8)


def test_rows_with_the_same_values_are_computed_once_and_agree():
    vine, params, U, c, lo, hi = _mixed_rows(
        3, "d", [0, 1, 2], [1], seed=4808, size=5
    )
    once = vine._integrated_log_density(_args(c, U, lo, hi), params, [1])
    pick = np.array([4, 0, 0, 3, 4, 1, 2, 2])
    again = vine._integrated_log_density(
        _args(c[pick], U[pick], lo[pick], hi[pick]), params, [1]
    )
    np.testing.assert_array_equal(again, once[pick])


# -- 4. the far tail ----------------------------------------------------------
def _tail_vine():
    """A D-vine in the order 1, 0, 2, 3 (ends 1 and 3) of Clayton, Joe
    and Student-t pair-copulas, each at a Kendall's tau of 0.9."""
    from scipy.optimize import brentq

    joe = brentq(lambda t: Joe.kendall_tau(t) - 0.9, 1.5, 60.0)
    rho = np.sin(0.45 * np.pi)
    families = [[Clayton, Joe, StudentT], [Clayton, Joe], [StudentT]]
    vine = VineCopula("d", [1, 0, 2, 3], families)
    params = np.array([18.0, joe, rho, 4.0, 18.0, joe, rho, 4.0])
    return vine, params


# rows censored only at the ends, far in the tail: the end's probability
# given the rest is far under the 1e-10 the h-functions are clipped at
TAIL_ROWS = [
    ([0.1, 0.1, 0.5, 0.9], [0, 0, 0, 1]),
    ([0.05, 0.05, 0.1, 0.99], [0, 0, 0, 1]),
    ([0.9, 0.9, 0.5, 0.1], [0, 0, 0, -1]),
    ([0.95, 0.95, 0.9, 0.01], [0, 0, 0, -1]),
    ([0.9, 0.9, 0.5, 0.05], [0, 0, 0, 2]),
    ([0.9, 0.1, 0.5, 0.3], [0, -1, 0, 0]),
]


def test_a_censored_end_far_in_the_tail_is_its_density_integrated():
    # The closed form at an end carries the end's range through the
    # h-functions, whose values are clipped at 1e-10: in these rows it
    # was off by 30 to 400 in the log-likelihood. Where a value carried
    # for the end is that near 0 or 1 the end is integrated by the
    # quadrature instead.
    vine, params = _tail_vine()
    U = np.array([r[0] for r in TAIL_ROWS])
    c = np.array([r[1] for r in TAIL_ROWS])
    lo, hi = 0.5 * U, U.copy()
    args = _args(c, U, lo, hi)
    got = vine._closed_log_density(args, params)
    # (``_brute``'s ``quad``, scaled by the integrand's largest value on a
    # grid, as these densities are as small as exp(-900))
    expected = np.empty(len(U))
    for r in range(len(U)):
        d = int(np.flatnonzero(c[r])[0])
        a = lo[r, d] if c[r, d] == 2 else U[r, d]
        b = hi[r, d] if c[r, d] == 2 else U[r, d]
        a = U_CLIP if c[r, d] == -1 else a
        b = 1 - U_CLIP if c[r, d] == 1 else b
        za, zb = ndtri(a), ndtri(b)

        def log_f(z):
            rows = np.tile(U[r], (np.size(z), 1))
            rows[:, d] = ndtr(z)
            z = np.asarray(z, dtype=float)
            return vine._log_density(rows, params) - 0.5 * z**2

        shift = log_f(np.linspace(za, zb, 2001)).max()
        value = integrate.quad(
            lambda z: float(np.exp(log_f(np.array([z]))[0] - shift)),
            za,
            zb,
            epsabs=0,
            epsrel=1e-10,
            limit=200,
        )[0]
        expected[r] = np.log(value) + shift - 0.5 * np.log(2 * np.pi)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8)
    closed = vine._censored_log_density(args, params)
    assert np.all(np.abs(closed - expected) > 30)


def test_a_censored_series_and_a_censored_end_far_in_the_tail():
    # Series 2 (inner) right-censored and series 3 (an end) left-censored
    # against the dependence: the end's closed form at each node of the
    # quadrature over series 2 was floored by the clipping (the row was
    # -37.35). The reference integrates series 2 by scipy's adaptive
    # quad and, inside, series 3 by Gauss-Legendre on 40 panels of 32
    # nodes; at 120 panels it moves by 4e-8, so it is good to about
    # 1e-7, and the tolerance is 1e-6.
    vine, params = _tail_vine()
    u = np.array([0.8, 0.5, 0.7, 0.05])
    c = np.array([[0, 0, 1, -1]])
    got = vine._integrated_log_density(_args(c, u[None, :]), params, [2])

    x, w = np.polynomial.legendre.leggauss(32)
    cut = np.linspace(ndtri(U_CLIP), ndtri(u[3]), 41)
    z3 = (cut[:-1, None] + np.diff(cut)[:, None] * (x + 1) / 2).ravel()
    w3 = (np.diff(cut)[:, None] / 2 * w).ravel()
    shift = 150.0

    def inner(z2):
        rows = np.tile(u, (z3.size, 1))
        rows[:, 2] = ndtr(z2)
        rows[:, 3] = ndtr(z3)
        log = vine._log_density(rows, params) - 0.5 * (z2**2 + z3**2)
        return np.sum(w3 * np.exp(log - np.log(2 * np.pi) + shift))

    z2lo, z2hi = ndtri(u[2]), ndtri(1 - U_CLIP)
    value = integrate.quad(
        inner,
        z2lo,
        z2hi,
        limit=400,
        epsabs=0,
        epsrel=1e-12,
        points=np.linspace(z2lo, z2hi, 12)[1:-1],
    )[0]
    np.testing.assert_allclose(got, np.log(value) - shift, rtol=0, atol=1e-6)


def test_two_nested_series_far_in_the_tail_agree_in_either_order():
    # Series 0 and 2 (away from the ends 1 and 3) censored, with end 3
    # censored too, at a Kendall's tau of 0.9. End 3's floored closed form
    # at the nodes put the row 8.8e-7 off; the two orders of nesting were
    # 6.2e-8 apart before that fix and 5.8e-8 after it (the nested rule's
    # own error). The accuracy stated for two nested series at such
    # dependence is 1e-7 (DECISIONS.md, the review fixes of 8 Dec 2026).
    vine, params = _tail_vine()
    U = np.array([[0.09853763, 0.39503199, 0.41762588, 0.09074767]])
    c = np.array([[1, 0, 1, -1]])
    args = _args(c, U)
    a = vine._integrated_log_density(args, params, [0, 2], turn=[0, 2])
    b = vine._integrated_log_density(args, params, [0, 2], turn=[2, 0])
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)


# -- fitting ------------------------------------------------------------------
def _draws(seed, size, limits):
    margins = _margins(3)
    truth = Vine.from_params(
        [2.0, 0.5, 3.0], margins, families=[[Clayton, Gaussian], [Frank]]
    )
    X = truth.random(size, random_state=seed)
    limit = np.asarray(limits, dtype=float)
    c = (X > limit).astype(int)
    return np.minimum(X, limit), c


def test_the_fit_recovers_the_parameters_with_the_middle_censored():
    X, c = _draws(4809, 400, [np.inf, 22.0, np.inf])
    assert 0.2 < c[:, 1].mean() < 0.5
    model = Vine.fit(
        X,
        c=c,
        margins=[sp.Weibull] * 3,
        order=[0, 1, 2],
        families=[[Clayton, Gaussian], [Frank]],
    )
    se = model.standard_errors()
    assert np.all(np.isfinite(se))
    assert np.all(np.abs(model.params - [2.0, 0.5, 3.0]) < 3 * se), (
        model.params,
        se,
    )
    low, high = np.array(
        [model.param_cb(name) for name in model.parameter_names]
    ).T
    assert np.all(low < model.params) and np.all(model.params < high)


def test_a_fitted_gaussian_vine_censored_anywhere_is_the_gaussian_fit():
    R = R4[:3, :3]
    margins = _margins(3)
    gaussian = for_axes("Gaussian", 3, "unstructured")
    truth = Gaussian.from_params([R[i, j] for i, j in gaussian.pairs], margins)
    X = truth.random(250, random_state=4810)
    limit = np.array([12.0, 22.0, 35.0])
    c = (X > limit).astype(int)
    X = np.minimum(X, limit)
    assert np.all(c.mean(axis=0) > 0.15) and np.sum(c.sum(axis=1) == 3) > 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vine = Vine.fit(
            X, c=c, margins=margins, families=Gaussian, order=[0, 1, 2]
        )
        whole = Gaussian.fit(X, c=c, margins=margins)
    # the same model with the same margins: the same maximum
    np.testing.assert_allclose(
        vine.log_likelihood, whole.log_likelihood, rtol=0, atol=1e-4
    )
    r01, r12, r02_1 = vine.params
    r02 = r01 * r12 + r02_1 * np.sqrt((1 - r01**2) * (1 - r12**2))
    fitted = whole.correlation
    np.testing.assert_allclose(
        [r01, r12, r02],
        [fitted[0, 1], fitted[1, 2], fitted[0, 2]],
        rtol=0,
        atol=2e-3,
    )


def test_the_default_order_keeps_the_least_to_integrate():
    # series 0 and 2 are censored together in many rows and series 1 in
    # a few: the ends are 0 and 2
    X, c = _draws(4811, 200, [14.0, 45.0, 40.0])
    assert c[:, 1].sum() > 0 and c[:, 1].sum() < c[:, 0].sum()
    assert vine_module._censored_ends(
        "d", MultivariateSurpyvalData(X, c=c)
    ) == [
        0,
        2,
    ]
    d_vine = Vine.fit(X, c=c, margins=[sp.Weibull] * 3, candidates=[Gaussian])
    assert set(d_vine.copula.ends) == {0, 2}
    c_vine = Vine.fit(
        X, c=c, margins=[sp.Weibull] * 3, candidates=[Gaussian], structure="c"
    )
    assert c_vine.copula.order[0] == 1


def test_the_families_are_chosen_with_the_middle_censored():
    X, c = _draws(4812, 600, [np.inf, 24.0, np.inf])
    model = Vine.fit(
        X,
        c=c,
        margins=[sp.Weibull] * 3,
        order=[0, 1, 2],
        candidates=[Gaussian, Clayton, Gumbel, Frank],
    )
    assert model.edges[0]["family"] == "Clayton"


def test_independence_is_scored_by_its_censored_likelihood():
    # a censored row's pair likelihood includes the chance of its range,
    # under the independence copula too: it is not 0 there, and scoring
    # it as 0 made the independence copula win over real dependence
    u = np.array([0.3, 0.6, 0.8])
    x = _arg(np.zeros(3, int), np.array([0.2, 0.5, 0.9]), u, u)
    y = _arg(np.array([1, 0, -1]), u, u, u)
    theta, neg_ll = vine_module._fit_pair(Independence, x, y, np.ones(3))
    assert theta.size == 0
    np.testing.assert_allclose(
        neg_ll, -(np.log(1 - 0.3) + np.log(0.8)), rtol=1e-9
    )
    for limits in ([14.0, np.inf, 40.0], [np.inf, 24.0, np.inf]):
        X, c = _draws(4816, 600, limits)
        model = Vine.fit(
            X,
            c=c,
            margins=[sp.Weibull] * 3,
            order=[0, 1, 2],
            candidates=[Independence, Gaussian, Clayton, Gumbel, Frank],
        )
        chosen = [edge["family"] for edge in model.edges]
        assert "Independence" not in chosen, chosen
        assert chosen[0] == "Clayton"


def test_an_edge_given_a_series_censored_in_every_row_starts_without_data():
    # the middle series is interval censored in every row, so no row
    # has the arguments of the second tree's pair-copula: it is the
    # independence copula where the fit may choose, and is fitted (from
    # a start that does not use the data) where its family is given
    X, _ = _draws(4813, 150, [np.inf] * 3)
    c = np.zeros(X.shape, int)
    c[:, 1] = 2
    xl, xr = X.copy(), X.copy()
    xl[:, 1] = np.floor(X[:, 1] / 8.0) * 8.0
    xr[:, 1] = xl[:, 1] + 8.0
    options = dict(
        c=c, xl=xl, xr=xr, margins=[sp.Weibull] * 3, order=[0, 1, 2]
    )
    chosen = Vine.fit(
        X, candidates=[Independence, Gaussian, Clayton], **options
    )
    assert chosen.edges[2]["family"] == "Independence"
    given = Vine.fit(X, families=[[Clayton, Gaussian], [Frank]], **options)
    assert np.all(np.isfinite(given.params))
    assert given.log_likelihood >= chosen.log_likelihood - 5.0


# -- refusals -----------------------------------------------------------------
def test_more_censored_series_away_from_the_ends_are_refused_with_what_to_do():
    margins = _margins(5)
    X = np.column_stack(
        [m.random(30, random_state=4814 + d) for d, m in enumerate(margins)]
    )
    c = np.zeros(X.shape, int)
    c[:4] = 1  # four rows censored in all five series
    with pytest.raises(
        ValueError,
        match=r"up to 2 of its other series\..*With the order \[0, 1, 2, 3, "
        r"4\] \(ends: series 0 and 4\), 4 row\(s\) are over the limit: 4 "
        r"censored in series \[0, 1, 2, 3, 4\] \(3 away from the ends: "
        r"\[1, 2, 3\]\)\. No choice of the two ends brings every row "
        r"within the limit, so no `order` does; fit a Gaussian or Student-t "
        r"copula \(Gaussian\.fit, StudentT\.fit\)",
    ):
        Vine.fit(X, c=c, margins=margins, order=[0, 1, 2, 3, 4])
    with pytest.raises(ValueError) as left_out:
        Vine.fit(X, c=c, margins=margins)  # no order has fewer
    message = str(left_out.value)
    # (it does not quote the order the fit built as the user's, nor tell
    # them to leave out `order`, which they did)
    assert "With `order` left out" in message
    assert "With the order" not in message
    assert "leave out `order`" not in message
    assert "no `order` does" in message and "StudentT.fit" in message
    vine = VineCopula(
        "c", range(5), [[Gaussian] * (5 - t) for t in range(1, 5)]
    )
    with pytest.raises(
        ValueError, match=r"its last two series.*\(ends: series 3 and 4\)"
    ):
        vine.fit(X, c=c, margins=margins)
    # four censored series, two of them at the ends, are taken
    c[:4, 2] = 0
    data = MultivariateSurpyvalData(X, c=c)
    gaussian = for_axes("Gaussian", 5, "exchangeable")
    R = np.full((5, 5), 0.3) + 0.7 * np.eye(5)
    rho = [_partial(R, *edge.pair, edge.given) for edge in vine.edges]
    ours = vine._rows_loglik(rho, _dims(vine, margins, data))
    expected = gaussian._rows_loglik([0.3], _dims(gaussian, margins, data))
    # (the Gaussian copula's rectangle of four series is a lattice rule)
    np.testing.assert_allclose(ours[:4], expected[:4], rtol=0, atol=1e-4)
    np.testing.assert_allclose(ours[4:], expected[4:], rtol=0, atol=1e-12)


def test_the_refusal_counts_rows_by_pattern_and_names_ends_that_work():
    # (the review's case: one row censored in series 1, 2, 3 and three in
    # 2, 3, 4; it said "4 row(s) are censored in series [1, 2, 3], 3 of
    # them", one row's series against every row's count)
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 5, (40, 6))
    c = np.zeros(X.shape, int)
    c[0, [1, 2, 3]] = 1
    c[1:4, [2, 3, 4]] = 1
    n = np.ones(40, int)
    n[1] = 3
    with pytest.raises(ValueError) as refused:
        Vine.fit(X, c=c, n=n, margins=[sp.Weibull] * 6, order=range(6))
    message = str(refused.value)
    assert (
        "4 row(s), 6 units counting their n, are over the limit: 3 censored "
        "in series [2, 3, 4] (3 away from the ends: [2, 3, 4]); 1 censored "
        "in series [1, 2, 3] (3 away from the ends: [1, 2, 3])"
    ) in message
    # series 2 and 3 as the ends (censored in every such row) leave each
    # row one censored series away from them, which is taken
    assert "Put series 2 and 3 at the ends of `order`" in message
    assert "[2, 0, 1, 4, 5, 3]" in message
    assert vine_module._inner("d", [2, 0, 1, 4, 5, 3], c).max() == 1


def test_truncation_is_still_refused():
    X, c = _draws(4815, 50, [np.inf, 22.0, np.inf])
    t = np.zeros(X.shape + (2,))
    t[..., 1] = np.inf
    t[:, 0, 0] = 0.5 * X[:, 0].min()
    with pytest.raises(ValueError, match="does not take truncated data"):
        Vine.fit(X, c=c, t=t, margins=[sp.Weibull] * 3)
