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

import itertools
import warnings

import numpy as np
import pytest
from scipy import integrate
from scipy.special import log_ndtr, ndtr, ndtri

import surpyval as sp
from surpyval.multivariate import (
    AMH,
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
    with censoring codes ``c`` (and interval ends ``lo``, ``hi``): each
    range on the normal-score scale, a left- or right-censored one to 0
    or 1."""
    return vine_module._zargs(c, U, lo, hi)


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
    args = vine_module._zargs_of(
        codes,
        *(np.column_stack([d[k] for d in dims]) for k in ("z", "zlo", "zhi")),
    )
    for a, b in ((1, 0), (0, 1), (1, 1)):
        ends = [e for e, on in zip(vine.ends, (a, b)) if on]
        rows = np.all(codes[:, ends] != 0, axis=1) & np.all(
            np.delete(codes, ends, axis=1) == 0, axis=1
        )
        assert rows.sum() >= 3
        picked = [vine_module._zrows(arg, rows) for arg in args]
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
        c[:, 1] == 1, 1 - U[:, 1], np.where(c[:, 1] == -1, U[:, 1], 0.5)
    )
    expected = np.log(Clayton.pdf(U[:, 0], U[:, 2], 2.5)) + np.log(length)
    got = vine._integrated_log_density(_args(c, U, lo, hi), params, [1])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def _ranges(U, c, lo, hi, r, over):
    """The normal scores of row ``r``'s censoring ranges in ``over``, a
    left- or right-censored one to -inf or inf."""
    ends = []
    for d in over:
        a = lo[r, d] if c[r, d] == 2 else U[r, d]
        b = hi[r, d] if c[r, d] == 2 else U[r, d]
        a = -np.inf if c[r, d] == -1 else ndtri(a)
        b = np.inf if c[r, d] == 1 else ndtri(b)
        ends.append((a, b))
    return ends


#: The nodes of QUADPACK's 21-point rule (``quad``'s on a finite range) on
#: the right half of [-1, 1]
QK21 = np.array(
    [
        0.995657163025808080735527280689003,
        0.973906528517171720077964012084452,
        0.930157491355708226001207180059508,
        0.865063366688984510732096688423493,
        0.780817726586416897063717578345042,
        0.679409568299024406234327365114874,
        0.562757134668604683339000099272694,
        0.433395394129247190799265943165784,
        0.294392862701460198131126603103866,
        0.148874338981631210884826001129720,
    ]
)


def _a_rule_at_once(f, a, b):
    """``f``, a function of an array, for ``scipy.integrate.quad`` over
    ``[a, b]``, which asks for one point at a time. It takes the 21 nodes of
    an interval, the middle first, and then halves one: so where a middle is
    asked for, the interval's other nodes are worked out with it, and are
    there when asked for. A point that is none of them is worked out by
    itself. The integral and its error are ``quad``'s own."""
    known = {}
    middles = {0.5 * (a + b): (a, b)}

    def one(z):
        if z in known:
            return known[z]
        if z not in middles:
            return float(f(np.array([z]))[0])
        low, high = middles.pop(z)
        for part in ((low, z), (z, high)):
            middles[0.5 * (part[0] + part[1])] = part
        away = 0.5 * (high - low) * QK21
        nodes = np.concatenate([[z], z - away, z + away])
        known.update(zip(nodes.tolist(), f(nodes).tolist()))
        return known[z]

    return one


def _brute(vine, params, U, c, lo, hi):
    """Each row's log density integrated over its censored series by
    ``scipy.integrate`` (``quad``, one inside the other for two), on the
    normal scores of the censoring ranges (the vine's density from
    ``_zlog_density``, on that scale). A range to 0 or 1 is cut at a
    normal score of 8, beyond which these rows' integrands are below
    1e-17 of their peaks (measured on a grid)."""
    out = np.empty(U.shape[0])
    for r in range(U.shape[0]):
        over = np.flatnonzero(c[r])
        ends = [
            (max(a, -8.0), min(b, 8.0))
            for a, b in _ranges(U, c, lo, hi, r, over)
        ]

        def f(*z):
            """At the first scores and an array of the last."""
            rows = np.repeat(ndtri(U[r : r + 1]), len(z[-1]), axis=0)
            square = 0.0
            for d, score in zip(over, z):
                rows[:, d] = score
                square = square + np.square(score)
            log = vine._zlog_density(rows, params)
            log = log - (0.5 * square + len(z) / 2 * np.log(2 * np.pi))
            return np.exp(log)

        def last(*first):
            """Integrated over the last series, given the first."""
            return integrate.quad(
                _a_rule_at_once(lambda z: f(*first, z), *ends[-1]),
                *ends[-1],
                epsabs=0,
                epsrel=1e-10,
                limit=200,
            )[0]

        if len(over) == 1:
            value = last()
        else:
            value = integrate.quad(
                last, *ends[0], epsabs=0, epsrel=1e-10, limit=200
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


def _tail_quad(log_f, za, zb, size=4001):
    """``log`` of the integral of ``exp(log_f)`` over ``[za, zb]`` (normal
    scores; an infinite end is cut at the largest score carried, 37.5)
    by ``scipy.integrate.quad``, scaled by the integrand's largest value
    on a grid, as these densities are as small as exp(-900)."""
    za, zb = max(za, -37.5), min(zb, 37.5)
    grid = np.linspace(za, zb, size)
    values = log_f(grid)
    shift = values.max()
    peak = grid[int(np.argmax(values))]
    pieces = [za] + [p for p in (peak - 1, peak, peak + 1) if za < p < zb]
    pieces += [zb]
    value = sum(
        integrate.quad(
            lambda z: float(np.exp(log_f(np.array([z]))[0] - shift)),
            p,
            q,
            epsabs=0,
            epsrel=1e-11,
            limit=400,
        )[0]
        for p, q in zip(pieces[:-1], pieces[1:])
    )
    return np.log(value) + shift


def test_a_censored_end_far_in_the_tail_is_its_density_integrated():
    # The closed form at an end carries the end's range through the
    # h-functions. On the probability scale they were clipped at 1e-10,
    # and in these rows (an end's probability given the rest far under
    # that) it was off by 30 to 400 in the log-likelihood; on the
    # normal-score scale it is the density integrated over the end's
    # range, by ``scipy.integrate.quad`` and by the package's own
    # quadrature over the end (both to 1e-8; measured 3e-11).
    vine, params = _tail_vine()
    U = np.array([r[0] for r in TAIL_ROWS])
    c = np.array([r[1] for r in TAIL_ROWS])
    lo, hi = 0.5 * U, U.copy()
    args = _args(c, U, lo, hi)
    got = vine._censored_log_density(args, params)
    expected = np.empty(len(U))
    for r in range(len(U)):
        d = int(np.flatnonzero(c[r])[0])
        ((za, zb),) = _ranges(U, c, lo, hi, r, [d])

        def log_f(z):
            rows = np.tile(ndtri(U[r]), (np.size(z), 1))
            rows[:, d] = z
            z = np.asarray(z, dtype=float)
            return vine._zlog_density(rows, params) - 0.5 * z**2

        expected[r] = _tail_quad(log_f, za, zb) - 0.5 * np.log(2 * np.pi)
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8)
    for r in range(len(U)):
        d = int(np.flatnonzero(c[r])[0])
        one = [vine_module._zrows(a, [r]) for a in args]
        by_quadrature = vine._integrated_log_density(one, params, [d])
        np.testing.assert_allclose(
            by_quadrature, expected[r], rtol=0, atol=1e-8
        )


def test_a_censored_series_and_a_censored_end_far_in_the_tail():
    # Series 2 (inner) right-censored and series 3 (an end) left-censored
    # against the dependence: the end's closed form at each node of the
    # quadrature over series 2 was floored by the clipping (the row was
    # -37.35). The reference integrates series 2 by
    # ``scipy.integrate.quad`` (to 1e-11) of the row with series 2 known
    # and end 3 in closed form, which the test above holds to the density
    # integrated by ``quad``; the tolerance is 1e-8.
    vine, params = _tail_vine()
    u = np.array([0.8, 0.5, 0.7, 0.05])
    c = np.array([[0, 0, 1, -1]])
    got = vine._integrated_log_density(_args(c, u[None, :]), params, [2])
    base = ndtri(u)

    def log_f(z2):
        z2 = np.atleast_1d(np.asarray(z2, dtype=float))
        rows = np.tile(base, (z2.size, 1))
        rows[:, 2] = z2
        codes = np.tile([0, 0, 0, -1], (z2.size, 1))
        args = vine_module._zargs_of(codes, rows, rows, rows)
        closed = vine._censored_log_density(args, params)
        return closed - 0.5 * z2**2

    value = _tail_quad(log_f, base[2], np.inf)
    np.testing.assert_allclose(
        got, value - 0.5 * np.log(2 * np.pi), rtol=0, atol=1e-8
    )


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


# -- 5. Gaussian vines in the tail, against exact conditional normals ---------
# A vine of Gaussian pair-copulas on the partial correlations of R is the
# Gaussian copula of R, whose censored likelihood is the density of the
# observed series times the conditional normal probability of the
# censored ones' box: in closed form for one censored series, and a
# one-dimensional integral of a closed form for two. The references below
# use only scipy's ``log_ndtr`` and ``quad`` in double precision, so they
# do not depend on the platform.
R_MODERATE = R4
R_STRONG = np.array(
    [
        [1.0, 0.95, 0.9, 0.85],
        [0.95, 1.0, 0.95, 0.9],
        [0.9, 0.95, 1.0, 0.95],
        [0.85, 0.9, 0.95, 1.0],
    ]
)


def _log_box(m, s, a, b):
    """``log P(a < m + s Z <= b)``, from the tail where it is small."""
    lo, hi = (a - m) / s, (b - m) / s
    if lo > 0:
        lo, hi = -hi, -lo
    return log_ndtr(hi) + np.log1p(-np.exp(log_ndtr(lo) - log_ndtr(hi)))


def _moments(R, c, z):
    """``(log density of the observed series, conditional mean and
    covariance of the censored ones)`` of a row under the Gaussian copula
    of ``R``."""
    O = [d for d in range(len(c)) if c[d] == 0]
    C = [d for d in range(len(c)) if c[d] != 0]
    zO = z[O]
    ROO = R[np.ix_(O, O)]
    out = (
        -0.5 * zO @ np.linalg.solve(ROO, zO)
        - 0.5 * np.linalg.slogdet(ROO)[1]
        + 0.5 * zO @ zO
    )
    RCO = R[np.ix_(C, O)]
    m = RCO @ np.linalg.solve(ROO, zO)
    S = R[np.ix_(C, C)] - RCO @ np.linalg.solve(ROO, RCO.T)
    return out, m, S


def _moments_mp(partials, c, z):
    """:func:`_moments` of a four-series Gaussian D-vine on the partial
    correlations ``partials`` (rho_0_1, rho_1_2, rho_2_3, rho_0_2|1,
    rho_1_3|2, rho_0_3|12), in 50-digit arithmetic: near a degenerate
    pair-copula the correlation matrix is nearly singular, and its
    moments in double precision lose up to 1e-7."""
    import mpmath as mp

    with mp.workdps(50):
        p01, p12, p23, p02_1, p13_2, p03_12 = (mp.mpf(x) for x in partials)
        r02 = p02_1 * mp.sqrt((1 - p01**2) * (1 - p12**2)) + p01 * p12
        r13 = p13_2 * mp.sqrt((1 - p12**2) * (1 - p23**2)) + p12 * p23
        p23_1 = (p23 - p12 * r13) / mp.sqrt((1 - p12**2) * (1 - r13**2))
        p03_1 = p03_12 * mp.sqrt((1 - p02_1**2) * (1 - p23_1**2)) + (
            p02_1 * p23_1
        )
        r03 = p03_1 * mp.sqrt((1 - p01**2) * (1 - r13**2)) + p01 * r13
        R = mp.matrix(
            [
                [1, p01, r02, r03],
                [p01, 1, p12, r13],
                [r02, p12, 1, p23],
                [r03, r13, p23, 1],
            ]
        )
        O = [d for d in range(4) if c[d] == 0]
        C = [d for d in range(4) if c[d] != 0]
        zO = mp.matrix([mp.mpf(float(z[d])) for d in O])
        ROO = mp.matrix([[R[i, j] for j in O] for i in O])
        RCO = mp.matrix([[R[i, j] for j in O] for i in C])
        RCC = mp.matrix([[R[i, j] for j in C] for i in C])
        inv = ROO**-1
        out = (
            -(zO.T * inv * zO)[0] / 2
            - mp.log(mp.det(ROO)) / 2
            + (zO.T * zO)[0] / 2
        )
        m = RCO * inv * zO
        S = RCC - RCO * inv * RCO.T
        # (the second's spread given the first, which cancels to nothing in
        # double precision there, in 50 digits too)
        spread = mp.sqrt(S[1, 1] - S[1, 0] ** 2 / S[0, 0])
        return (
            float(out),
            np.array([float(m[i]) for i in range(len(C))]),
            np.array(
                [
                    [float(S[i, j]) for j in range(len(C))]
                    for i in range(len(C))
                ]
            ),
            float(spread),
        )


def _gaussian_exact(R, c, z, zlo, zhi, moments=None):
    """The log-likelihood of one row (normal scores ``z``, censored
    ranges ``[zlo, zhi]`` where ``c`` is not 0) under the Gaussian copula
    of ``R`` (or of the given ``moments``), with one or two censored
    series."""
    if moments is None:
        moments = _moments(R, c, z)
    out, m, S = moments[:3]
    C = [d for d in range(len(c)) if c[d] != 0]
    a, b = zlo[C], zhi[C]
    if len(C) == 1:
        return out + _log_box(m[0], np.sqrt(S[0, 0]), a[0], b[0])
    # the first over its range, of the second's conditional box
    s0 = np.sqrt(S[0, 0])
    beta = S[1, 0] / S[0, 0]
    s1 = (
        moments[3]
        if len(moments) > 3
        else np.sqrt(S[1, 1] - S[1, 0] ** 2 / S[0, 0])
    )
    # (a finite end as it is, however far: a row whose conditional mean
    # is far outside its range has its mass in a layer at that end)
    lo = (a[0] - m[0]) / s0
    hi = (b[0] - m[0]) / s0
    lo = lo if np.isfinite(lo) else min(hi, 0.0) - 40.0
    hi = hi if np.isfinite(hi) else max(lo, 0.0) + 40.0

    def log_f(t):
        box = _log_box(m[1] + beta * s0 * t, s1, a[1], b[1])
        return -0.5 * t * t + box

    grid = np.linspace(lo, hi, 2001)
    values = np.array([log_f(t) for t in grid])
    shift, peak = values.max(), grid[values.argmax()]
    cuts = [lo, hi] + [
        p
        for p in (peak - 1, peak - 0.1, peak, peak + 0.1, peak + 1)
        if lo < p < hi
    ]
    # (and log-spaced cuts from each end of the range, where the mass of a
    # row whose conditional peak lies outside it sits in a layer as thin
    # as 1e-5)
    cuts += [lo + 10.0**k for k in range(-9, 1) if lo + 10.0**k < hi]
    cuts += [hi - 10.0**k for k in range(-9, 1) if hi - 10.0**k > lo]
    cuts = sorted(set(cuts))
    value = sum(
        integrate.quad(
            lambda t: np.exp(log_f(t) - shift),
            p,
            q,
            epsabs=0,
            epsrel=1e-12,
            limit=400,
        )[0]
        for p, q in zip(cuts[:-1], cuts[1:])
    )
    return out + np.log(value) + shift - 0.5 * np.log(2 * np.pi)


def _censored_value(kind, p):
    """``(code, u, lo, hi)`` of a value censored with ``p`` the chance of
    its range: left at ``p``, right at ``1 - p``, or an interval ``[p / 2,
    p]`` or ``[1 - p, 1 - p / 2]``."""
    return {
        "left": (-1, p, p, p),
        "right": (1, 1 - p, 1 - p, 1 - p),
        "low interval": (2, p, p / 2, p),
        "high interval": (2, 1 - p, 1 - p, 1 - p / 2),
    }[kind]


def _gaussian_tail_rows(R, D, censored):
    """Rows of ``D`` series with ``censored`` censored every way, each
    with ``p`` from 1e-3 to 1e-12, and the exact log-likelihoods."""
    rows = []
    for kind in ("left", "right", "low interval", "high interval"):
        for p in (1e-3, 1e-6, 1e-9, 1e-12):
            for observed in (0.5, 0.2):
                u = np.full(D, observed)
                u[0] = 0.3
                c = np.zeros(D, int)
                lo, hi = u.copy(), u.copy()
                for d in censored:
                    c[d], u[d], lo[d], hi[d] = _censored_value(kind, p)
                rows.append((c, u, lo, hi))
    c, u, lo, hi = (np.array(x) for x in zip(*rows))
    z = ndtri(u)
    zlo = np.where(c == -1, -np.inf, np.where(c == 2, ndtri(lo), z))
    zhi = np.where(c == 1, np.inf, np.where(c == 2, ndtri(hi), z))
    exact = np.array([_gaussian_exact(R, *row) for row in zip(c, z, zlo, zhi)])
    return c, u, lo, hi, exact


def _dims_of(c, u, lo, hi):
    """Prepared dimensions of rows given as probabilities (as another
    copula would prepare them, without the vine's own normal scores)."""
    return [
        {
            "c": c[:, d],
            "u": u[:, d],
            "ulo": lo[:, d],
            "uhi": hi[:, d],
            "logf": np.zeros(len(c)),
            "ul": np.zeros(len(c)),
            "ur": np.ones(len(c)),
            "has_trunc": False,
        }
        for d in range(c.shape[1])
    ]


@pytest.mark.parametrize("D", [3, 4])
@pytest.mark.parametrize("strength", ["moderate", "strong"])
@pytest.mark.parametrize("where", ["end", "middle", "end and middle"])
def test_a_gaussian_vine_in_the_tail_is_the_exact_gaussian_copula(
    D, strength, where
):
    # Left, right and interval censoring with the censored range's chance
    # from 1e-3 down to 1e-12, at an end (closed form), in the middle
    # (quadrature) and both, at correlations to 0.95. The h-functions
    # used to be clipped at 1e-10, and these rows were off by up to 6 in
    # the median (strong dependence, in the middle), and -inf at 1e-12;
    # measured now: 1.1e-12 at worst (16 Dec 2026). The tolerance, 1e-10,
    # is the quadrature's own (1e-8 of a row's integral per panel; these
    # rows' errors are far under it) with the references' error (1e-12)
    # well inside it.
    R = (R_MODERATE if strength == "moderate" else R_STRONG)[:D, :D]
    vine, params = _elliptical_vine("d", list(range(D)), Gaussian, R=R)
    censored = {"end": [D - 1], "middle": [1], "end and middle": [1, D - 1]}
    c, u, lo, hi, exact = _gaussian_tail_rows(R, D, censored[where])
    got = vine._rows_loglik(params, _dims_of(c, u, lo, hi))
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, exact, rtol=0, atol=1e-10)


def test_a_complete_row_in_the_tail_is_the_exact_gaussian_copula():
    # A complete row's density carried its h-functions' values clipped at
    # 1e-10 too: for this vine at (0.5, 0.5, u) it was -18.2054, -29.6143
    # and -47.0307 at u = 1e-4, 1e-6 and 1e-9, against the exact
    # -18.5262, -31.0161 and -50.0824 (an intentional change, v0.34).
    R = np.array([[1, 0.8, 0.6], [0.8, 1, 0.85], [0.6, 0.85, 1.0]])
    vine, params = _elliptical_vine("d", [0, 1, 2], Gaussian, R=R)
    u = np.array([1e-4, 1e-6, 1e-9, 1e-12, 1 - 1e-9])
    U = np.column_stack([np.full(5, 0.5), np.full(5, 0.5), u])
    z = ndtri(U)
    exact = (
        -0.5 * np.einsum("ij,ij->i", z, np.linalg.solve(R, z.T).T)
        - 0.5 * np.linalg.slogdet(R)[1]
        + 0.5 * np.sum(z**2, axis=1)
    )
    c = np.zeros(U.shape, int)
    got = vine._rows_loglik(params, _dims_of(c, U, U, U))
    np.testing.assert_allclose(got, exact, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        exact[:3], [-18.5262463112, -31.0160595964, -50.0824192051], atol=1e-9
    )


def _sweep(R, c, U, lo=None, hi=None):
    """The package's and the exact log-likelihoods of the rows ``U``."""
    lo = U if lo is None else lo
    hi = U if hi is None else hi
    D = R.shape[0]
    vine, params = _elliptical_vine("d", list(range(D)), Gaussian, R=R)
    got = vine._rows_loglik(params, _dims_of(c, U, lo, hi))
    z = ndtri(U)
    zlo = np.where(c == -1, -np.inf, np.where(c == 2, ndtri(lo), z))
    zhi = np.where(c == 1, np.inf, np.where(c == 2, ndtri(hi), z))
    exact = np.array([_gaussian_exact(R, *row) for row in zip(c, z, zlo, zhi)])
    return got, exact


def test_the_log_likelihood_is_continuous_where_the_method_changes():
    # The reviewer's rows (16 Dec 2026): a censored end used to switch
    # from its closed form to the quadrature where a value it carried
    # came within 1e-8 of 0, and the error against the exact jumped
    # there (from 1e-14 to 3e-4 at u = 1.8e-3, and to 1.9e-4 in a sweep of
    # rho_1_2 at 0.864). The closed form is now right everywhere, so no
    # switch is left on this path: sweeps of the censoring point and of
    # the parameter stay within 1e-10 of the exact.
    R = np.array([[1, 0.8, 0.6], [0.8, 1, 0.85], [0.6, 0.85, 1.0]])
    c = np.tile([0, 0, -1], (91, 1))
    U = np.column_stack(
        [np.full(91, 0.5), np.full(91, 0.5), np.logspace(-2, -11, 91)]
    )
    got, exact = _sweep(R, c, U)
    np.testing.assert_allclose(got, exact, rtol=0, atol=1e-10)
    for r12 in np.linspace(0.85, 0.88, 13):
        Rr = R.copy()
        Rr[1, 2] = Rr[2, 1] = r12
        # (the partial correlation of 0 and 2 given 1 held where it was)
        r02_1 = _partial(R, 0, 2, [1])
        Rr[0, 2] = Rr[2, 0] = 0.8 * r12 + r02_1 * np.sqrt(
            (1 - 0.64) * (1 - r12**2)
        )
        got, exact = _sweep(Rr, c[:1], np.array([[0.5, 0.5, 3e-3]]))
        np.testing.assert_allclose(got, exact, rtol=0, atol=1e-10)
    # The one switch left: two censored ends' rectangle is the family's
    # closed form near the middle and the quadrature beyond a normal score
    # of 4 or where the mass is under 1e-3 of its largest quadrant. Across
    # both, successive values in fine sweeps move by no more than the
    # exact does, to 1e-9 (measured: 3e-13 and 8e-11).
    p = np.logspace(-3, -6, 61)  # (crosses the normal score 4)
    c = np.tile([1, 0, 1], (61, 1))
    U = np.column_stack([1 - p, np.full(61, 0.6), np.full(61, 0.9)])
    got, exact = _sweep(R, c, U)
    assert np.abs(np.diff(got - exact)).max() < 1e-9
    np.testing.assert_allclose(got, exact, rtol=0, atol=1e-9)
    width = np.logspace(-1, -6, 61)  # (crosses the mass's share 1e-3)
    c = np.tile([2, 0, 2], (61, 1))
    U = np.tile([0.4, 0.6, 0.55], (61, 1))
    hi = U.copy()
    hi[:, 0] += width
    hi[:, 2] += width
    got, exact = _sweep(R, c, U, U, hi)
    assert np.abs(np.diff(got - exact)).max() < 1e-9
    np.testing.assert_allclose(got, exact, rtol=0, atol=1e-9)


DEGENERATE_BASE = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def _degenerate_rows(partials, pattern):
    """The re-review's rows (16 Dec 2026): a four-series Gaussian D-vine
    on ``partials``, series 1 and 2 (away from the ends) censored as in
    ``pattern``; the package's and the exact log-likelihoods."""
    U = np.random.default_rng(3).uniform(0.1, 0.9, (4, 4))
    c = np.tile(pattern, (4, 1))
    probe = VineCopula(
        "d", [0, 1, 2, 3], [[Gaussian] * (4 - t) for t in range(1, 4)]
    )
    got = probe._rows_loglik(np.asarray(partials), _dims_of(c, U, U, U))
    z = ndtri(U)
    zlo = np.where(c == -1, -np.inf, z)
    zhi = np.where(c == 1, np.inf, z)
    exact = np.array(
        [
            _gaussian_exact(
                None,
                c[r],
                z[r],
                zlo[r],
                zhi[r],
                _moments_mp(partials, c[r], z[r]),
            )
            for r in range(4)
        ]
    )
    return got, exact


@pytest.mark.parametrize(
    "slot, eps",
    [(3, 1e-3), (3, 1e-6), (4, 1e-6), (4, 1e-9), (5, 7.3e-7), (5, 1e-9)],
)
@pytest.mark.parametrize("pattern", [[0, 1, 1, 0], [0, -1, 1, 0]])
def test_rows_near_a_degenerate_pair_copula_are_the_exact_gaussian(
    slot, eps, pattern
):
    # Two censored series away from the ends next to a pair-copula within
    # eps of degenerate (rho_0_2|1, rho_1_3|2 or rho_0_3|12): their
    # integrand is a ridge sqrt(1 - rho^2) wide, or a layer 1e-5 thick at
    # the end of a censoring range, which the panels from the series'
    # one-sided conditionals do not place. The re-review measured errors
    # of 1e-6 at rho = 0.999, 0.19 at 1 - 1e-9, -inf and +inf; each row's
    # peak is now located from the first pass's nodes and given panels of
    # its own (``_peaks``), and the sums kept in logs. Measured (17 Dec
    # 2026, these rows): 2e-8 at worst in the log-likelihood (rho = 1 -
    # 1e-9), 1e-13 relative on rows as unlikely as -9e5; the tolerance is
    # 1e-7 absolute below 1e3 and 1e-11 relative above, the references
    # (moments in 50 digits, scipy's quad) good to about 1e-10.
    partials = list(DEGENERATE_BASE)
    partials[slot] = 1 - eps
    got, exact = _degenerate_rows(partials, pattern)
    assert np.all(np.isfinite(got))
    # (rows beyond -1e5 are the next test's)
    usable = np.abs(exact) < 1e5
    assert usable.any()
    scale = np.maximum(1.0, np.abs(exact) / 1e3)
    np.testing.assert_array_less(
        np.abs(got - exact)[usable] / scale[usable], 1e-7
    )


def test_rows_far_beyond_the_tail_are_finite():
    # Rows as unlikely as exp(-4e8) (the same rows next to rho_0_3|12 =
    # 1 - 1e-9): the h-functions' scores reach thousands, which the
    # normal-score scale carries (to 1e6), and the quadrature keeps its
    # sums in logs. They were -inf (true -2.9e4, -5.6e5 at 1 - 1e-6). The
    # references: the conditional normal integrated by mpmath (17 Dec
    # 2026), to a relative 1e-12.
    partials = list(DEGENERATE_BASE)
    partials[5] = 1 - 1e-9
    U = np.random.default_rng(3).uniform(0.1, 0.9, (4, 4))
    c = np.tile([0, 1, 1, 0], (4, 1))
    probe = VineCopula(
        "d", [0, 1, 2, 3], [[Gaussian] * (4 - t) for t in range(1, 4)]
    )
    got = probe._rows_loglik(np.asarray(partials), _dims_of(c, U, U, U))
    expected = np.array(
        [
            -397227388.39740640,
            -29086143.533264801,
            -0.0913926424,
            -557641125.92685771,
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-9)


# (the re-review's references, 200-digit mpmath, 17 Dec 2026: the Student-t
# with fewer than two degrees of freedom, whose t-scores overflow at
# normal scores of 37, and the AMH at its bound theta = -1)
SCORE_REFERENCES = [
    (
        "StudentT",
        (0.6, 0.5),
        -37.0,
        -37.0,
        688.7940291388442,
        -0.4958522228129971,
    ),
    (
        "StudentT",
        (0.6, 0.5),
        -37.0,
        37.0,
        687.0611611874443,
        1.3584623812225514,
    ),
    (
        "StudentT",
        (0.6, 0.5),
        -20.0,
        -37.0,
        -766.8251909176786,
        -53.889668164324135,
    ),
    (
        "StudentT",
        (0.6, 0.5),
        0.0,
        37.0,
        -1375.6847790240759,
        64.19864194536086,
    ),
    (
        "StudentT",
        (0.6, 0.9),
        -37.0,
        37.0,
        686.3006503419302,
        1.5695024598837033,
    ),
    (
        "StudentT",
        (0.6, 0.9),
        -20.0,
        -37.0,
        -336.14113364052633,
        -45.192666910046924,
    ),
    (
        "StudentT",
        (-0.9, 1.5),
        -37.0,
        37.0,
        688.8072285794917,
        0.32492103535768896,
    ),
    (
        "StudentT",
        (-0.9, 1.5),
        0.0,
        37.0,
        -460.261292330609,
        47.854261432525085,
    ),
    (
        "StudentT",
        (0.999, 0.5),
        -37.0,
        -10.0,
        -1223.2094174200595,
        2.7905069208317195,
    ),
    (
        "StudentT",
        (0.999, 0.5),
        0.0,
        37.0,
        -1380.0113948647024,
        64.26598449787794,
    ),
    ("AMH", (-1.0,), 10.0, 10.0, -51.84499078939258, 14.26759789595248),
    ("AMH", (-1.0,), -10.0, -10.0, -0.6931471805599453, -10.06841183608143),
    ("AMH", (-1.0,), 10.0, -10.0, 0.6931471805599453, -9.931125958057216),
    ("AMH", (-1.0,), -10.0, 10.0, 0.6931471805599453, 9.931125958057216),
    ("AMH", (-0.999999,), 10.0, 10.0, -13.815510557935518, 11.28685229024857),
    ("AMH", (-0.999999,), -10.0, 10.0, 0.6931466805598203, 9.931126007908302),
]


@pytest.mark.parametrize("row", SCORE_REFERENCES)
def test_the_scores_hold_far_in_the_tails(row):
    # The Student-t's t-scores (beyond 1e154 for nu under 2, 1e308 for nu
    # under 1) are carried as signs and logs, and the AMH's density and
    # h-function at theta = -1 are written so that they do not cancel
    # near (1, 1). Measured: 8.5e-13 at worst; tolerance 1e-10.
    from surpyval.multivariate.parametric.copula import _scores

    name, theta, z1, z2, log_pdf, h = row
    family = StudentT if name == "StudentT" else AMH
    x, y = np.array([z1]), np.array([z2])
    got_pdf = _scores.log_pdf(family, x, y, list(theta))[0]
    got_h = _scores.second_given_first(family, x, y, list(theta))[0]
    np.testing.assert_allclose(got_pdf, log_pdf, rtol=0, atol=1e-10)
    np.testing.assert_allclose(got_h, h, rtol=0, atol=1e-10)


def test_the_amh_at_its_bound_in_the_far_upper_corner():
    # at theta = -1, c = 2 (ubar + vbar) / (1 + ubar vbar)^3: a closed form
    from surpyval.multivariate.parametric.copula import _scores

    x = np.array([37.0, 20.0, 8.0])
    y = np.array([37.0, 25.0, 8.0])
    ub, vb = ndtr(-x), ndtr(-y)
    expected = np.log(2.0 * (ub + vb)) - 3.0 * np.log1p(ub * vb)
    got = _scores.log_pdf(AMH, x, y, [-1.0])
    np.testing.assert_allclose(got, expected, rtol=1e-13)


@pytest.mark.parametrize("family", [Joe, Gumbel])
def test_at_independence_an_h_function_is_its_argument(family):
    # Joe and Gumbel at theta = 1 are the independence copula: P(V <= v |
    # U = u) = v at every score, the far tails included (the Joe's was the
    # cap, 1e4, at (-37, 10))
    from surpyval.multivariate.parametric.copula import _scores

    x, y = np.meshgrid(
        [-37.0, -10.0, 0.0, 10.0, 37.0], [-37.0, -10, 0, 10, 37]
    )
    got = _scores.second_given_first(family, x.ravel(), y.ravel(), [1.0])
    np.testing.assert_allclose(got, y.ravel(), rtol=0, atol=1e-9)


# -- the third review (17 Dec 2026): every family to the score cap ---------


def _gumbel_inner_vine(rotation):
    gumbel = Gumbel if rotation == 0 else Gumbel.rotated(rotation)
    return VineCopula(
        "d",
        [0, 1, 2, 3],
        [[Gaussian, gumbel, Gaussian], [Gaussian] * 2, [Gaussian]],
    )


# The rows' log-likelihoods before the scores were carried to 1e6 (when
# every value was clipped at 37.5, which these rows stay well inside);
# carrying them made the rows +inf
GUMBEL_INNER = {
    (0, 1.5): [-4.90785825, -0.16156524],
    (0, 5.0): [-3.86995537, -0.09667352],
    (90, 1.5): [-9.04285167, -0.19124899],
    (90, 5.0): [-22.79072824, -0.14685738],
    (180, 1.5): [-5.61960871, -0.13096318],
    (180, 5.0): [-4.19526014, -0.07023208],
    (270, 1.5): [-9.00448059, -0.17843442],
    (270, 5.0): [-22.7349238, -0.14298732],
}


@pytest.mark.parametrize("rotation, theta", sorted(GUMBEL_INNER))
def test_a_gumbel_edge_between_two_inner_censored_series(rotation, theta):
    # The Gumbel's density was +inf where both scores pass 38 (its last
    # term, log1p((theta - 1) / root), divided by a root that underflows),
    # which the quadrature over two inner right-censored series reaches.
    # References: the earlier head's values (to its 8 printed digits) and
    # scipy's nquad of the vine's density.
    vine = _gumbel_inner_vine(rotation)
    params = np.array([0.5, theta, 0.4, 0.2, 0.2, 0.1])
    U = np.array([[0.3, 0.9, 0.9, 0.4], [0.3, 0.1, 0.1, 0.4]])
    c = np.array([[0, 1, 1, 0]] * 2)
    got = vine._integrated_log_density(_args(c, U, U, U), params, [1, 2])
    np.testing.assert_allclose(
        got, GUMBEL_INNER[(rotation, theta)], rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(
        got, _brute(vine, params, U, c, U, U), rtol=0, atol=1e-8
    )


def test_a_fit_with_a_gumbel_edge_between_two_inner_censored_series():
    # The reviewer's data (200 rows there): its likelihood was inf and the
    # fit did not end. A fit of 40 rows, without the standard errors, keeps
    # the test to about a minute
    margins = [sp.Weibull.from_params([10.0 * (d + 1), 2.0]) for d in range(4)]
    families = [[Gaussian, Gumbel, Gaussian], [Gaussian] * 2, [Gaussian]]
    truth = np.array([0.5, 2.0, 0.4, 0.2, 0.2, 0.1])
    X = Vine.from_params(truth, margins, families=families).random(
        40, random_state=5
    )
    limit = np.array([np.inf, margins[1].qf(0.8), margins[2].qf(0.8), np.inf])
    c = (X > limit).astype(int)
    assert ((c[:, 1] == 1) & (c[:, 2] == 1)).sum() >= 3
    model = Vine.fit(
        np.minimum(X, limit),
        c=c,
        margins=[sp.Weibull] * 4,
        order=[0, 1, 2, 3],
        families=families,
    )
    assert np.all(np.isfinite(model.params))
    assert model.params[1] > 1.0
    assert np.isfinite(model.neg_ll())


def _mp_logs(z):
    import mpmath as mp

    z = mp.mpf(z)
    if z <= 0:
        return mp.log(mp.ncdf(z)), mp.log1p(-mp.ncdf(z))
    return mp.log1p(-mp.ncdf(-z)), mp.log(mp.ncdf(-z))


def _mp_gumbel_log_pdf(z1, z2, theta):
    # the family's density in -log u, -log v (mpmath, 60 digits)
    import mpmath as mp

    th = mp.mpf(theta)
    x, y = -_mp_logs(z1)[0], -_mp_logs(z2)[0]
    A = x**th + y**th
    return (
        -(A ** (1 / th))
        + x
        + y
        + (th - 1) * (mp.log(x) + mp.log(y))
        + (2 / th - 2) * mp.log(A)
        + mp.log1p((th - 1) * A ** (-1 / th))
    )


def _mp_joe_log_pdf(z1, z2, theta):
    import mpmath as mp

    th = mp.mpf(theta)
    lub, lvb = _mp_logs(z1)[1], _mp_logs(z2)[1]
    a, b = mp.exp(th * lub), mp.exp(th * lvb)
    T = a + b - a * b
    return (
        (1 / th - 2) * mp.log(T) + (th - 1) * (lub + lvb) + mp.log(th - 1 + T)
    )


@pytest.mark.parametrize("name", ["Gumbel", "Joe"])
@pytest.mark.parametrize("theta", [1.0, 1.0 + 1e-12, 1.5, 50.0])
def test_the_gumbel_and_joe_densities_far_in_the_upper_corner(name, theta):
    # +inf (the Gumbel) and -inf (the Joe at theta = 1, against 0) where
    # both scores pass 38; the reference is the family's formula in mpmath
    import mpmath as mp

    from surpyval.multivariate.parametric.copula import _scores

    family, reference = {
        "Gumbel": (Gumbel, _mp_gumbel_log_pdf),
        "Joe": (Joe, _mp_joe_log_pdf),
    }[name]
    z = np.array([37.0, 38.0, 40.0, 200.0, 1000.0])
    got = _scores.log_pdf(family, z, z, [theta])
    with mp.workdps(60):
        expected = np.array([float(reference(a, a, theta)) for a in z])
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-12)


def _mp_amh_h(z1, z2, theta):
    """The normal score of P(V <= v | U = u) of the AMH, from the logs of
    ``h = v (1 - theta vbar) / D^2`` and of its complement ``vbar n /
    D^2`` at theta = 1 or -1, each formed without cancelling at 60
    digits."""
    import mpmath as mp
    from scipy.special import ndtri_exp

    (lu, lub), (lv, lvb) = _mp_logs(z1), _mp_logs(z2)
    u, ub, v, vb = (mp.exp(t) for t in (lu, lub, lv, lvb))
    # (at theta = 1, D = u + ubar v, 1 - theta vbar = v and the
    # complement's numerator u (u + 2 v - u v), each without cancelling;
    # at theta = -1 every term is positive as written)
    assert theta in (-1.0, 1.0)
    if theta == 1:
        D, a, n = u + ub * v, v, u * (u + 2 * v - u * v)
    else:
        D, a = 1 + ub * vb, 1 + vb
        n = 2 * ub + vb + ub * ub * vb
    log_p = lv + mp.log(a) - 2 * mp.log(D)
    log_q = lvb + mp.log(n) - 2 * mp.log(D)
    if log_p <= log_q:
        return float(ndtri_exp(float(log_p)))
    return -float(ndtri_exp(float(log_q)))


@pytest.mark.parametrize("theta", [-1.0, 1.0])
def test_the_amh_h_function_at_its_bounds_in_every_corner(theta):
    # At theta = 1 the complement's numerator cancelled where both scores
    # are far below 0 (the score was 1e6 against -0.67449 at (-37, -37))
    import mpmath as mp

    from surpyval.multivariate.parametric.copula import _scores

    corners = [(-37.0, -37.0), (-37.0, 37.0), (37.0, -37.0), (37.0, 37.0)]
    corners += [(-10.0, -9.0), (-1000.0, -1000.0), (1000.0, 1000.0)]
    corners += [(-1000.0, 1000.0), (1000.0, -1000.0)]
    x, y = (np.array(a) for a in zip(*corners))
    got = _scores.second_given_first(AMH, x, y, [theta])
    with mp.workdps(60):
        expected = np.array([_mp_amh_h(a, b, theta) for a, b in corners])
    # (at scores of 1000, log u is about -5e5, whose last bit is 1.2e-10:
    # 2.5e-11 was measured at (-1000, -1000))
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-10)


def test_the_amh_density_far_in_the_lower_tail():
    # at theta = 1, c = 2 u v / (u + v - u v)^3: 3.3e-5 off at (-37, -10)
    from surpyval.multivariate.parametric.copula import _scores

    x = np.array([-37.0, -10.0, -200.0, -1000.0])
    y = np.array([-10.0, -37.0, -3.0, -1000.0])
    lu, lv = log_ndtr(x), log_ndtr(y)
    log_d = np.logaddexp(lu, lv + np.log1p(-np.exp(lu)))
    expected = np.log(2.0) + lu + lv - 3.0 * log_d
    got = _scores.log_pdf(AMH, x, y, [1.0])
    np.testing.assert_allclose(got, expected, rtol=1e-13)


# The Student-t beyond a normal score of 38, where its tail probability
# is below the smallest double and the t-quantile was taken from it
# (mpmath, 60 digits: the t-quantile by a root of the regularised
# incomplete beta function's log)
STUDENT_FAR = [
    ((-0.9, 30.0), -1.0, 37.0, -48.0794374837003, 38.277364963165724),
    ((0.3, 10000.0), -200.0, 37.0, 54.184806389104572, 35.450548554617065),
    ((0.3, 10000.0), -200.0, -37.0, 362.1757674844763, 25.315042205058113),
    ((0.6, 30.0), -1.0, -40.0, -33.108149083877195, -40.81961979951897),
    ((0.5, 1000.0), 39.0, -1.0, -123.11494394838167, -15.672673169758182),
]


@pytest.mark.parametrize("row", STUDENT_FAR)
def test_the_student_t_beyond_where_its_tail_underflows(row):
    from surpyval.multivariate.parametric.copula import _scores

    theta, z1, z2, log_pdf, h = row
    x, y = np.array([z1]), np.array([z2])
    got_pdf = _scores.log_pdf(StudentT, x, y, list(theta))[0]
    got_h = _scores.second_given_first(StudentT, x, y, list(theta))[0]
    np.testing.assert_allclose(got_pdf, log_pdf, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(got_h, h, rtol=1e-12, atol=1e-10)


SCORES_TO_THE_CAP = np.array(
    [-1e6, -1e4, -1000, -200, -40, -38, -37.5, -37, -10, -1, 0]
    + [1, 10, 37, 37.5, 38, 40, 200, 1000, 1e4, 1e6],
    dtype=float,
)
# every built-in family, each closed bound of its parameters among them
# (the Gumbel and Joe at 1, the AMH at -1 and 1, the Frank at 0), the
# open ones approached
FAMILY_PARAMETERS = [
    (Gaussian, [[-(1 - 1e-12)], [-0.5], [0.0], [0.5], [1 - 1e-12]]),
    (
        StudentT,
        [[0.5, 0.3], [-0.9, 1.0], [0.6, 30.0], [0.3, 1e4], [0.999, 2.0]]
        + [[-(1 - 1e-12), 5.0], [0.0, 1e6]],
    ),
    (Frank, [[-4000.0], [-1.0], [0.0], [1e-8], [5.0], [4000.0]]),
    (Clayton, [[1e-8], [0.5], [5.0], [100.0]]),
    (Gumbel, [[1.0], [1.0 + 1e-12], [1.5], [50.0]]),
    (Joe, [[1.0], [1.0 + 1e-12], [1.5], [50.0]]),
    (AMH, [[-1.0], [-0.5], [0.0], [0.5], [1.0]]),
]


@pytest.mark.parametrize(
    "family, rotation",
    [
        (family, rotation)
        for family, _ in FAMILY_PARAMETERS
        for rotation in ([0, 90, 180, 270] if family.rotatable else [0])
    ],
    ids=lambda v: getattr(v, "name", str(v)),
)
def test_every_family_is_finite_to_the_score_cap(family, rotation):
    # For scores anywhere to the cap (1e6) and every parameter, the log
    # density and both h-functions' scores are finite: each family's
    # density is positive at every finite score, so -inf is never right
    # (and nan or +inf never is). Their values far in the tails are
    # checked against mpmath above and in SCORE_REFERENCES.
    from surpyval.multivariate.parametric.copula import _scores

    fam = family if rotation == 0 else family.rotated(rotation)
    params = dict(FAMILY_PARAMETERS)[family]
    x, y = (
        a.ravel() for a in np.meshgrid(SCORES_TO_THE_CAP, SCORES_TO_THE_CAP)
    )
    for theta in params:
        for what, values in (
            ("log_pdf", _scores.log_pdf(fam, x, y, theta)),
            ("h(2|1)", _scores.second_given_first(fam, x, y, theta)),
            ("h(1|2)", _scores.first_given_second(fam, x, y, theta)),
        ):
            bad = ~np.isfinite(values)
            assert not bad.any(), (
                what,
                theta,
                list(zip(x[bad][:5], y[bad][:5], values[bad][:5])),
            )


def _near_degenerate_case(rho, two_inner):
    """A four-series Gaussian D-vine with rho_1_2 = ``rho`` and data with
    (``two_inner``) or without rows censored in both series 1 and 2."""
    vine = VineCopula(
        "d", [0, 1, 2, 3], [[Gaussian] * (4 - t) for t in range(1, 4)]
    )
    params = np.array([0.5, rho, 0.4, 0.2, 0.1, 0.3])
    X = np.random.default_rng(4831).uniform(1.0, 5.0, (20, 4))
    c = np.zeros(X.shape, int)
    c[:3, 1] = 1
    if two_inner:
        c[:3, 2] = 1
    return vine, params, MultivariateSurpyvalData(X, c=c)


def test_a_fitted_pair_copula_near_degenerate_warns_once():
    # Kendall's tau of rho = 0.99999 is 0.99715, beyond 0.995, where two
    # censored series away from the ends next to it were measured to lose
    # the stated accuracy (DECISIONS.md, the re-review of 16 Dec 2026)
    vine, params, data = _near_degenerate_case(0.99999, True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vine_module._warn_if_near_degenerate(vine, params, data)
    ours = [w for w in caught if "nearly degenerate" in str(w.message)]
    assert len(ours) == 1
    message = str(ours[0].message)
    assert "series 1 and 2 (Gaussian)" in message
    assert "Kendall's tau of 0.99715" in message
    assert "3 row(s) have two censored series away from the ends" in message
    assert "order" in message


@pytest.mark.parametrize("rho, two_inner", [(0.99999, False), (0.999, True)])
def test_no_near_degenerate_warning_without_both(rho, two_inner):
    # (no rows with two censored series away from the ends; or the
    # strongest pair-copula's tau, 0.97952, inside 0.995)
    vine, params, data = _near_degenerate_case(rho, two_inner)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*nearly degenerate")
        vine_module._warn_if_near_degenerate(vine, params, data)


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


def test_a_left_censored_value_below_the_old_clip_is_fitted():
    # (the review of 16 Dec 2026) One unit's series 2 below a detection
    # limit at a time whose margin probability is 6e-11, under the 1e-10
    # every value used to be clipped at: its range had no width, the
    # log-likelihood was -inf at every parameter, and the fit returned
    # its start with standard errors of nan. Now the row is the vine's
    # density integrated over (0, F(1e-3)], and the fit is finite.
    margins = [
        sp.Weibull.from_params([10.0, 1.5]),
        sp.Weibull.from_params([20.0, 2.0]),
        sp.Weibull.from_params([30.0, 2.5]),
    ]
    families = [[Clayton, Gaussian], [Frank]]
    truth = Vine.from_params([2.0, 0.5, 3.0], margins, families=families)
    X = truth.random(200, random_state=11)
    c = np.zeros(X.shape, int)
    X[0, 2] = 1e-3
    c[0, 2] = -1
    model = Vine.fit(
        X, c=c, margins=[sp.Weibull] * 3, order=[0, 1, 2], families=families
    )
    assert model.margins[2].ff(1e-3) < 1e-10
    se = model.standard_errors()
    assert np.all(np.isfinite(model.params)) and np.all(np.isfinite(se))
    assert np.all(np.abs(model.params - [2.0, 0.5, 3.0]) < 3 * se)
    # the row's log-likelihood is its end integrated by the quadrature too
    data = MultivariateSurpyvalData(X[:1], c=c[:1])
    cop = model.copula
    dims = [
        cop._prepare_dim(model.margins[d], *data.dimension(d))
        for d in range(3)
    ]
    args = vine_module._zargs_of(
        c[:1],
        *(np.column_stack([d[k] for d in dims]) for k in ("z", "zlo", "zhi")),
    )
    closed = cop._censored_log_density(args, model.params)
    by_quadrature = cop._integrated_log_density(args, model.params, [2])
    assert np.isfinite(closed[0])
    np.testing.assert_allclose(closed, by_quadrature, rtol=0, atol=1e-8)


def _order_draws():
    # series 0 and 1 censored together in many rows and series 2 in a
    # few: the ends are 0 and 1, the order [0, 2, 1]; by the strength of
    # dependence alone it would be [1, 0, 2]
    X, c = _draws(4811, 200, [14.0, 22.0, 45.0])
    return X, c


def test_the_default_order_chosen_for_the_censoring_is_reported():
    X, c = _order_draws()
    with pytest.warns(UserWarning, match="Vine.fit chose the order") as got:
        model = Vine.fit(X, c=c, margins=[sp.Weibull] * 3, families=Clayton)
    ours = [w for w in got if "Vine.fit chose the order" in str(w.message)]
    assert len(ours) == 1
    message = str(ours[0].message)
    assert list(model.copula.order) in ([0, 2, 1], [1, 2, 0])
    assert "by the strength of dependence alone it would be [1, 0, 2]" in (
        message
    )
    assert f"order={list(model.copula.order)}" in message
    assert "3 censored series ([0, 1, 2])" in message


def test_no_order_warning_where_the_order_is_given_or_every_family_gaussian():
    X, c = _order_draws()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Vine.fit chose the order")
        Vine.fit(
            X, c=c, margins=[sp.Weibull] * 3, families=Clayton, order=[0, 2, 1]
        )
        Vine.fit(X, c=c, margins=[sp.Weibull] * 3, families=Gaussian)
        Vine.fit(X, c=c, margins=[sp.Weibull] * 3, candidates=[Gaussian])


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


def _clayton_exact(u, c, theta):
    """The log-likelihood of a row of the multivariate Clayton copula,
    left- (-1) or right- (1) censored at ``u`` or observed (0), in closed
    form with 60 digits: the mixed derivative of its CDF in the observed
    series, by inclusion and exclusion over the right-censored ones."""
    import mpmath

    with mpmath.workdps(60):
        theta = mpmath.mpf(float(theta))
        u = [mpmath.mpf(float(v)) for v in u]
        seen = [d for d in range(len(u)) if c[d] == 0]
        left = [d for d in range(len(u)) if c[d] == -1]
        right = [d for d in range(len(u)) if c[d] == 1]
        total = mpmath.mpf(0)
        for size in range(len(right) + 1):
            for some in itertools.combinations(right, size):
                s = 1 + mpmath.fsum(
                    u[d] ** -theta - 1 for d in [*seen, *left, *some]
                )
                total += (-1) ** size * s ** (-1 / theta - len(seen))
        for j, d in enumerate(seen):
            total *= (1 + j * theta) * u[d] ** (-theta - 1)
        return float(mpmath.log(total))


@pytest.mark.parametrize("tau", [0.5, 0.95, 0.995, 0.9999])
@pytest.mark.parametrize("kind, inner", [("d", (1, 2)), ("c", (0, 1))])
def test_1870_clayton_vines_against_the_exact_clayton(kind, inner, tau):
    """An exact reference for pair-copulas that are not Gaussian: a vine
    of Claytons with parameters ``theta / (1 + k theta)`` in tree ``k``
    is the multivariate Clayton copula in every order."""
    theta = 2 * tau / (1 - tau)
    vine = VineCopula(
        kind, [0, 1, 2, 3], [[Clayton] * (3 - tree) for tree in range(3)]
    )
    params = np.repeat([theta / (1 + k * theta) for k in range(3)], [3, 2, 1])
    rng = np.random.default_rng(1870)
    # the frailty's log, a gamma of the small shape 1 / theta
    log_w = np.log(rng.gamma(1 + 1 / theta, size=(4, 1)))
    log_w += theta * np.log(rng.uniform(size=(4, 1)))
    log_e = np.log(rng.exponential(size=(4, 4)))
    U = np.exp(-np.logaddexp(0.0, log_e - log_w) / theta)
    for codes in ((-1, -1), (1, 1), (1, -1)):
        c = np.zeros((4, 4), int)
        c[:, list(inner)] = codes
        got = vine._rows_loglik(params, _dims_of(c, U, U, U))
        exact = [_clayton_exact(u, row, theta) for u, row in zip(U, c)]
        np.testing.assert_allclose(got, exact, rtol=0, atol=1e-8)


def test_1870_a_t_quantile_not_found_is_missing(monkeypatch):
    # (never seen; it was the last step's value, said to be the answer)
    from surpyval.multivariate.parametric.copula import _scores

    z = np.array([-60.0, 45.0, 0.3])
    _, found = _scores._t_scores(z, 200.0)
    assert np.all(np.isfinite(found))
    monkeypatch.setattr(_scores, "_T_NEWTON", 1)
    _, missed = _scores._t_scores(z, 200.0)
    np.testing.assert_array_equal(np.isnan(missed), [True, True, False])


@pytest.mark.parametrize(
    "partials, codes, z",
    [
        # (the fall is within the panel at the end of the range: 8.3e-4 off)
        (
            [0.21, -0.9999995838707504, 0.032, 0.70, -0.75, -0.58],
            [0, -1, 1, 0],
            [
                -0.12115202407949936,
                -2.092747333908074,
                2.093272162423833,
                -0.4669903465907795,
            ],
        ),
        # (it passes into the next panel, which starts 0.002 in: 3.5e-4)
        (
            [
                -0.6690450606549053,
                -0.9999983834403788,
                -0.3174449848211744,
                0.39087157763423974,
                -0.11931143045453863,
                -0.06554266628041905,
            ],
            [0, 1, -1, 0],
            [
                -0.12637447640278876,
                1.598236231423472,
                -1.5973530296954739,
                0.8676708420112587,
            ],
        ),
    ],
)
def test_1870_a_step_at_the_end_of_a_censored_range(partials, codes, z):
    """Two series with a correlation near -1, censored at nearly the same
    place: the outer integrand falls to 0 over ``sqrt(1 - rho^2)`` at the
    end of its range, between it and the panel's nearest node, which both
    rules missed alike."""
    vine = VineCopula(
        "d", [0, 1, 2, 3], [[Gaussian] * (4 - t) for t in range(1, 4)]
    )
    c, z = np.array(codes), np.array(z)
    U = ndtr(z)[None]
    got = vine._rows_loglik(np.array(partials), _dims_of(c[None], U, U, U))
    exact = _gaussian_exact(
        None,
        c,
        z,
        np.where(c == -1, -np.inf, z),
        np.where(c == 1, np.inf, z),
        _moments_mp(partials, c, z),
    )
    assert got[0] == pytest.approx(float(exact), abs=2e-8)


def test_1870_a_missing_quantile_shows_in_a_censored_row(monkeypatch):
    # (the quadrature took a missing density for one of 0)
    from surpyval.multivariate.parametric.copula import _scores

    vine = VineCopula("d", [0, 1, 2], [[StudentT] * 2, [StudentT]])
    params = np.array([0.5, 200.0, 0.4, 200.0, 0.2, 200.0])
    margins = [sp.Normal.from_params([0.0, 1.0])] * 3
    data = MultivariateSurpyvalData(
        np.array([[-60.0, -0.3, 0.4], [-0.8, -0.3, 0.4]]), c=[0, 1, 0]
    )
    dims = _dims(vine, margins, data)
    assert np.all(np.isfinite(vine._rows_loglik(params, dims)))
    monkeypatch.setattr(_scores, "_T_NEWTON", 1)
    missed = vine._rows_loglik(params, dims)
    # (the first row's own value, and the second's nodes far out)
    assert np.all(np.isnan(missed))
