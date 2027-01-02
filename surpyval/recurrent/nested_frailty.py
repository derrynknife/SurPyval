"""
Nested frailty for repairable systems: a Poisson process whose intensity
each item multiplies by its own unobserved factor and by its cluster's.

Machines of one kind differ, and so do the sites they stand on. A shared
frailty (:mod:`~surpyval.recurrent.shared_frailty`) is one or the other:
one factor for each item, whose neighbours then say nothing of it, or one
for each cluster, whose items are then alike. The nested model has both,

.. math::
    \\lambda_{cj}(t \\mid v_c, w_{cj}) = v_c \\, w_{cj} \\, \\lambda_0(t) \\,
    e^{\\beta' Z_{cj}},

with ``v_c`` the frailty of cluster ``c`` and ``w_cj`` that of its item
``j``, independent gamma variables of mean 1 and variances
``theta_cluster`` and ``theta_item``: how much of the spread is between
clusters, and how much between the items of one. Either variance at 0 is a
shared-frailty model, and both at 0 the model without frailty.

**The likelihood.** Given ``v``, an item with ``n`` events and cumulative
intensity ``A`` has the shared-frailty form with exposure ``v A``, which is
closed. So a cluster contributes one integral, over ``w = log v``, of
``exp(h(w))`` with

.. math::
    h(w) = N w - \\sum_j (n_j + 1/\\theta_i) \\log(1 + \\theta_i A_j e^w)
    + (w - e^w) / \\theta_c,

``N`` the cluster's events. Every term is concave in ``w``, so ``h`` has one
peak whatever the data. It falls as ``e^w`` to the right and only as ``w`` to
the left, so the integral is taken by the trapezoidal rule in ``t``, ``w`` the
peak plus its width (1 at most) times a function of ``t`` that is nearly
``t`` to the right and falls exponentially to the left. The integrand is then
smooth and falls fast both ways, and the rule converges exponentially
(Trefethen and Weideman 2014).

The fits are reached through ``nested=True`` on the fitters:
``CrowAMSAA.fit(x, i, c, frailty="gamma", cluster=site, nested=True)``;
:class:`NestedFrailtyModel` is what they return.
"""

from __future__ import annotations

import warnings
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from autograd.extend import defvjp, primitive
from autograd.scipy.special import gammaln
from autograd.tracer import getval
from numpy.typing import ArrayLike
from scipy.special import digamma

import surpyval.utils.boxed_numpy as anp
from surpyval.forecasting import FIT_BY_DEFAULT
from surpyval.recurrent._bounded import unconstraining_maps
from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.joint_frailty import _is_maximum, minimise
from surpyval.recurrent.parametric.spline_nhpp import event_times
from surpyval.recurrent.regression._growth_limit import stopped_at_a_limit
from surpyval.recurrent.serialisation import (
    intensity_dist_by_name,
    saved_dist,
)
from surpyval.recurrent.shared_frailty import (
    THETA_ZERO,
    SharedFrailtyModel,
    _coefficients,
    _FloatLikelihood,
    _Layout,
    _Likelihood,
    cluster_of_items,
    fit_shared_frailty,
    frailty_quantiles,
    warn_no_highest,
)
from surpyval.serialisation import (
    dict_numbers,
    require_model_tag,
    stamp_schema,
)
from surpyval.utils.no_maximum import (
    maximum_entry,
    reached,
    restored_maximum,
    warn_unverified,
)
from surpyval.utils.recurrent_data import notes_text
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

__all__ = ["NestedFrailtyModel", "nested_log_moment"]

LEVELS = ("cluster", "item")
#: The rule: nodes ``t + _BEND (1 - e^{-_SLOW t})`` widths from the peak,
#: ``t`` this far apart. ``_ends`` says from where to where.
#: On 2000 clusters drawn with variances from 1e-4 to 1000, exposures to 5e8
#: and up to 1000 events an item it was within 5e-8 (the log-likelihood) of an
#: even rule over the whole range.
_STEP = 0.25
_BEND, _SLOW = 0.05, 0.6
#: A finer one, for the quantiles of a cluster's frailty
_FINE = 1 / 128


# ---------------------------------------------------------------------------
# The likelihood
# ---------------------------------------------------------------------------
@primitive
def _rows_summed(values: Any, index: npt.NDArray, size: int) -> Any:
    """The sums of the rows of ``values`` within each segment ``index``
    names, every one of them at least once."""
    order = np.argsort(index, kind="stable")
    starts = np.searchsorted(index[order], np.arange(size))
    return np.add.reduceat(values[order], starts, axis=0)


defvjp(
    _rows_summed,
    lambda ans, values, index, size: lambda g: g[index],
    argnums=(0,),
)


def _less_exp(w: npt.NDArray) -> npt.NDArray:
    """``w - e^w + 1``, at most 0, with its digits where ``w`` is small."""
    with np.errstate(over="ignore"):
        out = w - np.expm1(w)
    near = np.abs(w) < 0.05
    if near.any():
        z = w[near]
        term, total = z * z / 2, 0.0 * z
        for k in range(3, 14):
            total = total + term
            term = term * z / k
        out[near] = -total
    return out


def _stirling(k: Any) -> Any:
    """``gammaln(k)`` less Stirling's ``(k - 1/2) log k - k + log(2 pi) /
    2``."""
    if float(getval(k)) > 50.0:
        z = 1.0 / (k * k)
        return (1 / 12 - z * (1 / 360 - z * (1 / 1260 - z / 1680))) / k
    return gammaln(k) - ((k - 0.5) * anp.log(k) - k + 0.5 * np.log(2 * np.pi))


def _peaks(
    n: npt.NDArray,
    A: npt.NDArray,
    group: npt.NDArray,
    size: int,
    theta_c: float,
    theta_i: float,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Where each cluster's integrand over ``w = log v`` is highest, and its
    width there, both to about a hundredth of the width (the rule's nodes
    need no more): Newton's method on a concave function, each step kept
    between ends known to hold the root of its slope. The first are those of
    a slope with every ``1 + theta_item A_j v`` at 1 and with the exposures
    left out."""
    N = np.bincount(group, weights=n, minlength=size)
    top = np.log1p(N * theta_c)
    low = top - np.log1p(
        theta_c * np.bincount(group, A * (1.0 + theta_i * n), size)
    )
    high = top.copy()
    # (the peak where theta_item is 0)
    w = np.clip(
        top - np.log1p(theta_c * np.bincount(group, A, size)), low, high
    )
    curve = np.ones(size)
    for _ in range(200):
        v = np.exp(w)
        B = A * v[group]
        share = 1.0 / (1.0 + theta_i * B)
        pull = (1.0 + theta_i * n) * B * share
        slope = N - np.bincount(group, pull, size) - np.expm1(w) / theta_c
        curve = np.bincount(group, pull * share, size) + v / theta_c
        low = np.where(slope > 0, w, low)
        high = np.where(slope <= 0, w, high)
        new = w + slope / curve
        inside = (new >= low) & (new <= high)
        w = np.where(inside, new, 0.5 * (low + high))
        if np.all((inside | (high - low < 1e-12)) & (slope**2 < 1e-4 * curve)):
            break
    return w, 1.0 / np.sqrt(curve)


def _integrand(
    n: npt.NDArray,
    A: Any,
    group: npt.NDArray,
    size: int,
    theta_c: Any,
    theta_i: Any,
    w: npt.NDArray,
) -> Any:
    """The log of each cluster's integrand at the nodes ``w`` (a row per
    cluster), the density of ``w`` in it: what its items' events and
    exposures give, beside their ``sum log(1 + k theta_item)``."""
    v = np.exp(w)[group]
    B = anp.reshape(A, (-1, 1)) * v
    N = np.bincount(group, weights=n, minlength=size)
    if float(getval(theta_i)) >= THETA_ZERO:
        tail = anp.log1p(theta_i * B)
        items = n[:, None] * tail + tail / theta_i
    else:
        items = B + 0.0 * theta_i
    k = 1.0 / theta_c
    return (
        N[:, None] * w
        - _rows_summed(items, group, size)
        + _less_exp(w) * k
        + 0.5 * anp.log(k)
        - 0.5 * np.log(2 * np.pi)
        - _stirling(k)
    )


def _ends(
    N: npt.NDArray,
    peak: npt.NDArray,
    width: npt.NDArray,
    flat: npt.NDArray,
    theta_c: float,
) -> tuple[float, float, float]:
    """From where to where ``t`` runs, so that beyond them no cluster's
    integrand is above ``e^-37`` of its peak: at least 8 widths each way; and
    how much the nodes bend (``_BEND`` or less).

    To the left the integrand falls in the end as ``e^{(N + 1/theta_cluster)
    w}``, but where an item's ``theta_item A`` is large it can be flat for
    ``flat`` before that: the nodes stay evenly apart over it, and spread out
    beyond. To the right it can be flat (few events, large variances) until
    ``e^w / theta_cluster`` cuts it off."""
    wide = width > 0.4
    level = float(np.max(np.where(wide, flat / width, 0.0)))
    bend = _BEND * np.exp(-_SLOW * level)
    fall = np.where(wide, flat, 0.0) + 60.0 / (N + 1.0 / theta_c)
    left = np.log(fall / (bend * width)) / _SLOW
    cut = np.log1p(theta_c * (40.0 + 10.0 * N)) - peak
    right = np.where(wide, cut / width, 0.0)
    return -max(8.0, float(left.max())), max(8.0, float(right.max())), bend


def _nodes(
    n: npt.NDArray,
    A: npt.NDArray,
    group: npt.NDArray,
    size: int,
    theta_c: float,
    theta_i: float,
    step: float = _STEP,
) -> tuple[npt.NDArray, npt.NDArray]:
    """The nodes of each cluster's rule in ``w = log v`` and the logs of
    their weights."""
    peak, width = _peaks(n, A, group, size, theta_c, theta_i)
    return _spread(n, A, group, size, theta_c, theta_i, peak, width, step)


def _spread(
    n: npt.NDArray,
    A: npt.NDArray,
    group: npt.NDArray,
    size: int,
    theta_c: float,
    theta_i: float,
    peak: npt.NDArray,
    width: npt.NDArray,
    step: float = _STEP,
) -> tuple[npt.NDArray, npt.NDArray]:
    """:func:`_nodes` about given peaks with given widths."""
    width = np.minimum(width, 1.0)
    flat = np.zeros(size)
    np.maximum.at(flat, group, np.log1p(theta_i * A * np.exp(peak[group])))
    N = np.bincount(group, n, size)
    start, stop, bend = _ends(N, peak, width, flat, theta_c)
    # (nodes at whole steps, so that a longer rule only adds to them)
    t = step * np.arange(np.floor(start / step), np.ceil(stop / step) + 1)
    fall = bend * np.exp(-_SLOW * t)
    w = peak[:, None] + width[:, None] * (t + bend - fall)
    return w, np.log(width)[:, None] + np.log(step * (1.0 + _SLOW * fall))


def _log_sum_exp(rows: Any) -> Any:
    top = np.max(getval(rows), axis=1)
    return top + anp.log(anp.sum(anp.exp(rows - top[:, None]), axis=1))


def _log_moments(
    n: npt.NDArray,
    A: Any,
    group: npt.NDArray,
    size: int,
    theta_c: Any,
    theta_i: Any,
) -> Any:
    """Each cluster's ``log E[prod_j u_j^{n_j} e^{-u_j A_j}]``, ``u_j = v
    w_j``, less its items' ``sum_{k < n_j} log(1 + k theta_item)`` (and,
    with ``theta_item`` 0, as it is): differentiable by autograd in ``A``
    and the variances. The nodes are held as the parameters move: where
    they stand does not change the integral."""
    at = float(getval(theta_c)), float(getval(theta_i))
    if at[0] < THETA_ZERO:
        if at[1] < THETA_ZERO:
            each = -A
        else:
            tail = anp.log1p(theta_i * A)
            each = -n * tail - tail / theta_i
        out = _rows_summed(anp.reshape(each, (-1, 1)), group, size)[:, 0]
        return out + 0.0 * theta_c + 0.0 * theta_i
    w, log_weight = _nodes(n, getval(A), group, size, *at)
    rows = _integrand(n, A, group, size, theta_c, theta_i, w) + log_weight
    return _log_sum_exp(rows)


def _saddles(
    n: npt.NDArray,
    A: npt.NDArray,
    group: npt.NDArray,
    size: int,
    theta_c: float,
    theta_i: float,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Where the slope over ``w = log v`` of each cluster's integrand is 0,
    for complex exposures ``A`` (real parts at least 0), and its width there:
    Newton's method from the peak of the real integrand with the exposures'
    sizes."""
    N = np.bincount(group, weights=n, minlength=size)

    def summed(values: npt.NDArray) -> npt.NDArray:
        out = np.bincount(group, values.real, size).astype(complex)
        out.imag = np.bincount(group, values.imag, size)
        return out

    def slopes(w: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        B = A * np.exp(w)[group]
        share = 1.0 / (1.0 + theta_i * B)
        pull = (1.0 + theta_i * n) * B * share
        slope = N - summed(pull) - np.expm1(w) / theta_c
        return slope, summed(pull * share) + np.exp(w) / theta_c

    peak, _ = _peaks(n, np.abs(A), group, size, theta_c, theta_i)
    turn = np.zeros(size)
    np.maximum.at(turn, group, np.angle(A))
    w = peak.astype(complex)
    for _ in range(50):
        slope, curve = slopes(w)
        step = slope / curve
        step = step / np.maximum(1.0, 2.0 * np.abs(step))
        w = w + step
        w.imag = np.clip(w.imag, -turn, 0.0)
        if np.all(np.abs(step) ** 2 * np.abs(curve) < 1e-4):
            break
    width = 1.0 / np.sqrt(np.abs(slopes(w)[1]))
    # Where the integrand is wide the line need not pass through the point
    # itself, and half way between the exposures' turn and none both the
    # items' part and the cluster's own fall fast along it
    w.imag = np.where(width > 0.4, np.maximum(w.imag, -0.5 * turn), w.imag)
    return w, width


def log_complex_moments(
    n: npt.NDArray,
    A: npt.NDArray,
    group: npt.NDArray,
    size: int,
    theta_c: float,
    theta_i: float,
) -> npt.NDArray:
    """:func:`_log_moments` with complex exposures ``A``: with ``A + (1 - z)
    a`` it is the generating function at ``z`` of the items' counts over
    cumulative intensities ``a`` ahead (times the moment at ``A``).

    Along the real line the integrand turns about as often as there are
    events ahead. It is analytic in ``w = log v``, so the line can be moved
    to pass through its saddle point, where it does not turn, and the rule
    holds however many there are."""
    if theta_i < THETA_ZERO:

        def items(v: Any) -> Any:
            return A.reshape(-1, 1) * v

    else:

        def items(v: Any) -> Any:
            tail = np.log1p(theta_i * A.reshape(-1, 1) * v)
            return (n[:, None] + 1.0 / theta_i) * tail

    if theta_c < THETA_ZERO:
        return -_rows_summed(items(np.ones((1, 1))), group, size)[:, 0]
    at, width = _saddles(n, A, group, size, theta_c, theta_i)
    w, log_weight = _spread(
        n, np.abs(A), group, size, theta_c, theta_i, at.real, width
    )
    w = w + 1j * at.imag[:, None]
    N = np.bincount(group, weights=n, minlength=size)
    k = 1.0 / theta_c
    rows = (
        N[:, None] * w
        - _rows_summed(items(np.exp(w)[group]), group, size)
        + (w - np.expm1(w)) * k
        + 0.5 * np.log(k)
        - 0.5 * np.log(2 * np.pi)
        - _stirling(k)
        + log_weight
    )
    # Less the highest term whole, not only its size: what is left turns
    # little, so the log is on one branch as ``A`` moves
    top = rows[np.arange(size), rows.real.argmax(axis=1)]
    return top + np.log(np.sum(np.exp(rows - top[:, None]), axis=1))


def _item_steps(n: npt.NDArray) -> npt.NDArray:
    """Every ``k`` of ``sum_{k < n} log(1 + k theta)``, over the items."""
    return np.concatenate(
        [np.arange(m) for m in np.asarray(n).astype(int)] + [np.zeros(0)]
    ).astype(float)


def nested_log_moment(
    n: ArrayLike,
    A: ArrayLike,
    cluster: ArrayLike,
    theta_cluster: float,
    theta_item: float,
) -> npt.NDArray:
    """
    ``log E[prod_j u_j^{n_j} e^{-u_j A_j}]`` of each cluster, ``u_j = v w_j``
    the product of the cluster's gamma frailty and the item's: what its
    items, with ``n_j`` events and cumulative intensities ``A_j`` (at
    frailty 1), contribute to the marginal likelihood beside their events'
    intensities.

    Parameters
    ----------
    n : array_like of int
        Each item's events.
    A : array_like
        Each item's cumulative intensity.
    cluster : array_like
        Each item's cluster.
    theta_cluster, theta_item : float
        The variances of the clusters' and the items' frailties, at least 0.

    Returns
    -------
    numpy.ndarray
        One value per cluster, in the sorted order of their labels.

    Examples
    --------
    With one of the variances at 0 it is the shared frailty's:

    >>> import numpy as np
    >>> from surpyval.recurrent.nested_frailty import nested_log_moment
    >>> from surpyval.recurrent.shared_frailty import (
    ...     mixed_poisson_log_moment,
    ... )
    >>> n, A, site = [2, 0, 3], [1.0, 1.5, 2.0], ["a", "a", "a"]
    >>> nested = nested_log_moment(n, A, site, 0.5, 0.0)
    >>> shared = mixed_poisson_log_moment(5, 4.5, 0.5)
    >>> bool(np.isclose(nested[0], shared, rtol=1e-12))
    True
    """
    n = np.asarray(n, dtype=float).reshape(-1)
    A = np.asarray(A, dtype=float).reshape(-1)
    _, group = np.unique(np.asarray(cluster), return_inverse=True)
    group = group.reshape(-1)
    size = int(group.max()) + 1
    out = np.asarray(
        _log_moments(
            n, A, group, size, float(theta_cluster), float(theta_item)
        )
    )
    for j, m in enumerate(n.astype(int)):
        out[group[j]] += np.sum(np.log1p(theta_item * np.arange(m)))
    return out


class _NestedLikelihood(_Likelihood):
    """The negative log marginal likelihood of ``[*baseline, theta_cluster,
    theta_item, *coefficients]``; ``layout`` groups the rows by item."""

    n_frailty = 2

    def __init__(
        self,
        dist: Any,
        layout: _Layout,
        Z: npt.NDArray,
        of_cluster: npt.NDArray,
    ) -> None:
        super().__init__(dist, layout, Z, "gamma")
        #: Each item's cluster, coded from 0
        self.of_cluster = of_cluster
        self.n_clusters = int(of_cluster.max()) + 1

    def __call__(self, params: Any) -> Any:
        theta_c, theta_i = params[self.k], params[self.k + 1]
        const, A = self.parts(params)
        if not np.all(np.isfinite(getval(A))) or not (
            np.isfinite(getval(theta_c)) and np.isfinite(getval(theta_i))
        ):
            return np.inf + 0.0 * theta_c
        d = self.layout
        ll = (
            const
            + anp.sum(anp.log1p(theta_i * d.steps))
            + anp.sum(
                _log_moments(
                    d.n_events,
                    A,
                    self.of_cluster,
                    self.n_clusters,
                    theta_c,
                    theta_i,
                )
            )
        )
        return -ll


def _tail_slope(theta: Any, B: npt.NDArray) -> npt.NDArray:
    """The slope of ``log(1 + theta B) / theta`` in ``theta``, with its digits
    where ``theta B`` is small."""
    y = theta * B
    near = y < 0.02
    far = np.where(near, 1.0, y)
    out = (far / (1.0 + far) - np.log1p(far)) / far**2
    if near.any():
        z = np.where(near, y, 0.0)
        series = np.zeros_like(z)
        for j in range(9, -1, -1):
            series = series * -z - (j + 1) / (j + 2)
        out = np.where(near, series, out)
    return B * B * out


def _stirling_slope(k: float) -> float:
    """The slope of :func:`_stirling`."""
    if k > 50.0:
        z = 1.0 / (k * k)
        return -z * (1 / 12 - z * (1 / 120 - z * (1 / 252 - z / 240)))
    return float(digamma(k) - np.log(k) + 0.5 / k)


def _moment_slopes(
    n: npt.NDArray,
    A: npt.NDArray,
    group: npt.NDArray,
    size: int,
    theta_c: float,
    theta_i: float,
) -> tuple[npt.NDArray, float, float]:
    """The slopes of the sum of :func:`_log_moments`, less the sign, in each
    item's ``A`` (the mean of its frailty given the cluster's events), and
    those of the sum in the two variances, with its nodes held as they are: the
    means of the integrand's own slopes. At a variance of 0, from above."""
    N = np.bincount(group, weights=n, minlength=size)
    if theta_c < THETA_ZERO:
        share = 1.0 / (1.0 + theta_i * A)
        mean = (1.0 + theta_i * n) * share
        by_item = -np.sum(n * A * share) - np.sum(_tail_slope(theta_i, A))
        # (that of log E[g(v)] at no variance is g''(1) / 2 g(1))
        pull = np.bincount(group, mean * A, size)
        bend = np.bincount(group, theta_i * mean * share * A * A, size)
        by_cluster = 0.5 * np.sum(bend - N + (N - pull) ** 2)
        return mean, float(by_cluster), float(by_item)
    w, log_weight = _nodes(n, A, group, size, theta_c, theta_i)
    rows = _integrand(n, A, group, size, theta_c, theta_i, w) + log_weight
    chance = np.exp(rows - rows.max(axis=1, keepdims=True))
    chance = chance / chance.sum(axis=1, keepdims=True)
    of_item = chance[group]
    v = np.exp(w)[group]
    B = A[:, None] * v
    share = 1.0 / (1.0 + theta_i * B)
    mean = (1.0 + theta_i * n) * np.sum(of_item * v * share, axis=1)
    slope = n[:, None] * B * share + _tail_slope(theta_i, B)
    by_item = -float(np.sum(of_item * slope))
    k = 1.0 / theta_c
    by_k = np.sum(chance * _less_exp(w)) + size * (
        0.5 / k - _stirling_slope(k)
    )
    return mean, float(-by_k * k * k), by_item


class _NestedGradient:
    """The slope of the negative log-likelihood at a plain array, for the
    likelihood-ratio searches: by differences it is most of a bound's time.
    There is none where a variance is 0: the searches hold the likelihood
    level past that edge, and with its slope into the range they stopped
    short of the ends. They take differences there."""

    def __init__(self, lik: _NestedLikelihood) -> None:
        self.lik = lik

    def __call__(self, params: Any) -> npt.NDArray:
        lik, at = self.lik, np.asarray(params, dtype=float)
        d, k = lik.layout, lik.k
        theta_c, theta_i = float(at[k]), float(at[k + 1])
        with np.errstate(all="ignore"):
            A = lik.exposure(at)
            known = np.all(np.isfinite(A)) and np.all(np.isfinite(at))
            if not (known and theta_c > 0.0 and theta_i > 0.0):
                return np.full(at.size, np.nan)
            mean, by_cluster, by_item = _moment_slopes(
                d.n_events, A, lik.of_cluster, lik.n_clusters, theta_c, theta_i
            )
            out = lik.slopes(at, mean)
            out[k] = -by_cluster
            steps = np.sum(d.steps / (1.0 + theta_i * d.steps))
            out[k + 1] = -by_item - steps
        return out


class _NestedSearch:
    """The negative log-likelihood on the search scale: the baseline's
    parameters unconstrained and in their own units, the logs of the two
    variances, then the coefficients."""

    def __init__(
        self, lik: _NestedLikelihood, bounds: list, units: npt.NDArray
    ) -> None:
        self.lik = lik
        self.k = lik.k
        self.units = np.asarray(units, dtype=float)
        self.to_natural, self.to_search = unconstraining_maps(list(bounds))

    def natural(self, u: Any) -> Any:
        k = self.k
        base = self.to_natural(u[:k] * self.units)
        out = [base[j] for j in range(k)]
        out += [anp.exp(u[k]), anp.exp(u[k + 1])]
        out += [u[k + 2 + j] for j in range(self.lik.Z.shape[1])]
        return anp.array(out)

    def search(self, natural: npt.NDArray) -> npt.NDArray:
        nat = np.asarray(natural, dtype=float)
        k = self.k
        base = self.to_search(nat[:k]) / self.units
        return np.r_[base, np.log(nat[k : k + 2]), nat[k + 2 :]]

    def __call__(self, u: Any) -> Any:
        with np.errstate(all="ignore"):
            return self.lik(self.natural(u))


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
def _codes(
    of_item: dict | None, data: Any
) -> tuple[_Layout, npt.NDArray, list]:
    """The event history by item, each item's cluster coded from 0, and the
    clusters' labels; refused where the two variances could not be told
    apart."""
    if of_item is None:
        raise ValueError(
            "nested=True gives each item a frailty within its cluster's, so "
            "it needs 'cluster': give each item's, {item: cluster} or one "
            "label per row of x. For one frailty per item leave out 'nested'."
        )
    layout = _Layout(data, None, "gamma")
    # (which refuses an item without a cluster, and a single cluster)
    clusters = _Layout(data, of_item, "gamma")
    position = {label: k for k, label in enumerate(clusters.labels)}
    of_cluster = np.array(
        [position[clusters.item_cluster[item]] for item in layout.labels]
    )
    if np.bincount(of_cluster).max() < 2:
        raise ValueError(
            "nested=True needs a cluster with at least 2 items: each of the "
            f"{len(position)} clusters has one, so what its frailty does "
            "cannot be told from what its item's does. Leave out 'nested' "
            "for one frailty each, or name clusters of several items."
        )
    return layout, of_cluster, clusters.labels


def _edge(model: SharedFrailtyModel, which: int) -> npt.NDArray:
    """The parameters of a shared-frailty fit as the nested model's:
    ``which`` 0 where its variance is the clusters', 1 the items'."""
    k = model._k
    pair = [0.0, 0.0]
    pair[which] = model.theta
    return np.r_[model.params[:k], pair, model.params[k + 1 :]]


def fit_nested_frailty(
    dist: Any,
    data: Any,
    family: str,
    cluster: Any,
    init: ArrayLike | None = None,
    regression: bool = False,
) -> NestedFrailtyModel:
    """
    Fit a Poisson process with a frailty for each item within its cluster's:
    what ``fit(..., frailty="gamma", cluster=..., nested=True)`` of
    ``CrowAMSAA``, ``Duane``, ``CoxLewis``, ``SplineNHPP`` and
    ``ProportionalIntensityNHPP`` calls.

    The likelihood is maximised with both variances above 0, and each of the
    two shared-frailty models (a variance at 0) is fitted too; the best is
    kept.

    Parameters
    ----------
    dist : CountingProcess
        The baseline intensity (``CrowAMSAA``, ``Duane``, ``CoxLewis``).
    data : EventHistoryData
        The event history, with ``Z`` for a regression.
    family : {'gamma'}
        The distribution of both frailties.
    cluster : mapping or array_like
        Each item's cluster, ``{item: cluster}`` or one label per row of
        the data.
    init : array_like, optional
        Starting values, in the order of the model's ``parameter_names``.
        The default starts are tried as well.
    regression : bool, optional
        Whether the fit is a proportional-intensity one.

    Returns
    -------
    NestedFrailtyModel
        The fitted model.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import CrowAMSAA
    >>> from surpyval.recurrent.nested_frailty import fit_nested_frailty
    >>> from surpyval.utils.recurrent_utils import handle_xicn
    >>> counts = np.array([1, 2, 0, 9, 4, 6, 3, 0, 1])
    >>> x = np.concatenate(
    ...     [np.r_[60 * (np.arange(n) + 0.5) / max(n, 1), 60] for n in counts]
    ... )
    >>> i = np.repeat(np.arange(9), counts + 1)
    >>> c = (x == 60).astype(int)
    >>> data = handle_xicn(x, i, c)
    >>> site = {j: j // 3 for j in range(9)}
    >>> model = fit_nested_frailty(CrowAMSAA, data, "gamma", site)
    >>> model.parameter_names
    ['alpha', 'beta', 'theta_cluster', 'theta_item']
    """
    if family != "gamma":
        raise ValueError(
            f"nested=True takes frailty='gamma' at both levels, not "
            f"{family!r}: with another family each item's frailty is an "
            "integral within the cluster's, which is not built. Use "
            "frailty='gamma', or leave out 'nested' for one frailty per "
            "cluster (or per item)."
        )
    of_item = cluster_of_items(
        cluster,
        getattr(data, "i", None),
        len(np.asarray(data.c)),
        " With a SurpyvalData or an EventHistoryData as x, give the "
        "mapping.",
    )
    layout, of_cluster, labels = _codes(of_item, data)
    dist = dist._for_events(event_times(data))
    k, p = len(dist.parameter_names), layout.Z.shape[1]
    given = None
    if init is not None:
        given = np.asarray(init, dtype=float).reshape(-1)
        if given.size != k + 2 + p:
            raise ValueError(
                f"'init' must have {k + 2 + p} values, in the order of "
                f"parameter_names ({k} baseline parameters, theta_cluster, "
                f"theta_item, then {p} coefficients); got {given.size}."
            )
        if not np.all(np.isfinite(given)) or np.any(given[k : k + 2] <= 0):
            raise ValueError(
                "'init' must be finite, with theta_cluster and theta_item "
                "(after the baseline's parameters) positive."
            )

    # The models with one variance at 0; these refuse what the data cannot
    # give, and name the aliased covariates
    # (that a variance is 0 is said once, below)
    with (
        ignoring_warnings(message="The frailty variance theta is"),
        ignoring_warnings(message="The shared-frailty fit"),
        ignoring_warnings(message="A local maximum: "),
    ):
        by_item = fit_shared_frailty(
            dist, data, "gamma", regression=regression, _part=True
        )
        with ignoring_warnings():
            by_cluster = fit_shared_frailty(
                dist,
                data,
                "gamma",
                of_item,
                regression=regression,
                _part=True,
            )
    edges = [(by_cluster, _edge(by_cluster, 0)), (by_item, _edge(by_item, 1))]
    ran_off = by_item.maximum == "no finite maximum"
    # (at one end, or at both, the likelihood has no bound, and so it has none:
    # what is looked for is a peak near those of the two ends)
    local = "local maximum" in (by_item.maximum, by_cluster.maximum)
    kept = np.flatnonzero(~np.isnan(by_item.coeffs))
    Zk = layout.Z[:, kept]
    sd = Zk.std(axis=0) if kept.size else np.ones(0)
    sd = np.where(sd > 0, sd, 1.0)
    lik_s = _NestedLikelihood(dist, layout, Zk / sd, of_cluster)
    units = (
        np.asarray(dist._search_units(data), dtype=float)
        if hasattr(dist, "_search_units")
        else np.ones(k)
    )
    bounds = list(getattr(dist, "bounds", [(None, None)] * k))
    n_obs = float(layout.n_events.sum())
    search = _NestedSearch(lik_s, bounds, units)

    def scaled(params: npt.NDArray) -> npt.NDArray:
        return np.r_[params[: k + 2], params[k + 2 :][kept] * sd]

    starts = []
    if given is not None:
        starts.append(scaled(given))
    # From each edge, with the other variance a part of its own; and the
    # items' spread shared out between the two
    for (model, params), which in zip(edges, (0, 1)):
        start = scaled(params)
        here = max(float(model.theta), 0.02)
        start[k + which] = here
        start[k + 1 - which] = 0.25 * here
        starts.append(start)
    middle = scaled(edges[1][1])
    middle[k : k + 2] = 0.5 * max(float(by_item.theta), 0.02)
    starts.append(middle)
    best = None
    for start in starts:
        with np.errstate(all="ignore"):
            u0 = search.search(start)
        if not np.all(np.isfinite(u0)):
            continue
        res = minimise(search, u0)
        if best is None or (np.isfinite(res.fun) and res.fun < best.fun):
            best = res
    edge_ll = [model.log_likelihood for model, _ in edges]
    at = int(np.argmax(edge_ll))
    ll_edge = float(edge_ll[at])
    params = np.full(k + 2 + p, np.nan)
    inside = False
    if best is not None and np.isfinite(best.fun) and best.fun < 1e300:
        std = np.asarray(getval(search.natural(best.x)), dtype=float)
        inside = -float(best.fun) > ll_edge + 1e-8 and bool(
            np.all(std[k : k + 2] >= 1e-6)
        )
        if inside and local:
            near = 10.0 * (1.0 + float(by_item.theta + by_cluster.theta))
            inside = bool(np.all(std[k : k + 2] < near)) and bool(
                _is_maximum(search, best.x, n_obs)
            )
    if inside:
        assert best is not None
        verified = _is_maximum(search, best.x, n_obs)
        params[: k + 2] = std[: k + 2]
        params[k + 2 + kept] = std[k + 2 :] / sd
        if not ran_off:
            ran_off = dist._ran_to_its_limit(
                params[:k], verified
            ) or stopped_at_a_limit(
                dist, _FloatLikelihood(lik_s), std, data, "nested-frailty fit"
            )
    else:
        # A variance at its boundary 0: the shared-frailty model
        model, params = edges[at]
        verified = model.maximum != "unverified"
        _warn_at_zero(params[k : k + 2], len(labels), layout.n_clusters)

    out = NestedFrailtyModel()
    out.dist = dist
    out.family = family
    out.params = params
    out.n_covariates = p
    out.regression = bool(regression)
    out.feature_names = by_item.feature_names
    out.how = "MLE"
    out.maximum = "no finite maximum" if ran_off else reached(verified)
    if not verified and not ran_off:
        warn_unverified("The nested-frailty fit")
    elif local and not ran_off:
        out.maximum = "local maximum"
        warn_no_highest(
            str(by_item._peak_only or by_cluster._peak_only),
            "The nested-frailty fit",
        )
    lik = _NestedLikelihood(dist, layout, layout.Z, of_cluster)
    out.data = data
    out._lik = lik
    out._neg_ll = _FloatLikelihood(lik)
    out._mle = params.copy()
    out._held = np.r_[
        [False] * k, params[k : k + 2] == 0.0, np.isnan(params[k + 2 :])
    ].astype(bool)
    out._n_obs = n_obs
    out._ll_cluster, out._ll_item = edge_ll
    out._ll_null = by_item._ll_null
    out._null_exposure = lik.exposure(
        np.r_[
            by_item._null_params[:k],
            0.0,
            0.0,
            np.nan_to_num(by_item._null_params[k + 1 :]),
        ]
    )
    out.cluster_ids = list(labels)
    out.item_ids = list(layout.labels)
    out.item_events = layout.n_events.copy()
    out.item_exposure = lik.exposure(np.nan_to_num(params, nan=0.0))
    out._of_cluster = of_cluster
    out._item_cluster = {
        item: labels[g] for item, g in zip(layout.labels, of_cluster)
    }
    return out


def _warn_at_zero(pair: npt.NDArray, clusters: int, items: int) -> None:
    """Say which variance is estimated at 0, and what the model then is."""
    zero = pair == 0.0
    if zero.all():
        what = (
            "Both frailty variances are estimated at their boundary 0: the "
            f"counts of the {items} items differ no more than those of a "
            "Poisson process without frailty would"
        )
        then = "the model without frailty"
    elif zero[0]:
        what = (
            "The clusters' frailty variance theta_cluster is estimated at "
            f"its boundary 0: the {clusters} clusters differ no more than "
            "their items' own frailties make them"
        )
        then = "the shared-frailty model with one frailty per item"
    else:
        what = (
            "The items' frailty variance theta_item is estimated at its "
            f"boundary 0: the {items} items differ no more within their "
            "clusters than Poisson counts would"
        )
        then = "the shared-frailty model with one frailty per cluster"
    warnings.warn(
        f"{what}, so the fit is {then} (a variance at 0 has a standard "
        "error and Wald bounds of nan). Nothing needs to be done.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


# ---------------------------------------------------------------------------
# The fitted model
# ---------------------------------------------------------------------------
@names_its_missing_bounds
class NestedFrailtyModel(SharedFrailtyModel):
    """
    A fitted Poisson process with a frailty for each item within its
    cluster's: the result of ``fit(..., frailty="gamma", cluster=...,
    nested=True)`` of ``CrowAMSAA``, ``Duane``, ``CoxLewis``,
    ``SplineNHPP`` and ``ProportionalIntensityNHPP``.

    An item's intensity is ``v w lambda_0(t) exp(beta' Z)``, ``v`` its
    cluster's frailty and ``w`` its own, both gamma of mean 1:
    ``theta_cluster`` is the variance of ``v`` (between clusters) and
    ``theta_item`` that of ``w`` (between the items of one cluster).

    Predictions (:meth:`cif`, :meth:`iif`, :meth:`mcf`) are for the
    population (``frailty=None``) or for an item whose frailties have the
    product ``frailty=u``; :meth:`frailties` estimates each cluster's and
    each item's. Bounds are those of
    :class:`~surpyval.recurrent.SharedFrailtyModel`, the bootstrap's
    resampling whole clusters with their items. :meth:`frailty_test` tests
    each variance, and both; :meth:`forecast` counts the failures ahead,
    an item's given its own history and its cluster's.

    Attributes
    ----------
    params : numpy.ndarray
        The parameters, named by ``parameter_names``: the baseline's,
        ``theta_cluster``, ``theta_item``, then the coefficients (``nan``
        where aliased).
    cluster_ids, item_ids : list
        The clusters and the items, in the order of :meth:`frailties`.
    maximum : str
        ``"not proven"`` where the fit's answer passed the checks of a
        maximum, otherwise ``"unverified"``.

    Examples
    --------
    Nine machines on three sites, watched to 60 hours:

    >>> import numpy as np
    >>> from surpyval.recurrent import CrowAMSAA
    >>> counts = np.array([1, 2, 0, 9, 14, 6, 3, 0, 1])
    >>> x = np.concatenate(
    ...     [np.r_[60 * (np.arange(n) + 0.5) / max(n, 1), 60] for n in counts]
    ... )
    >>> i = np.repeat(np.arange(9), counts + 1)
    >>> c = (x == 60).astype(int)
    >>> site = {j: "ABC"[j // 3] for j in range(9)}
    >>> model = CrowAMSAA.fit(
    ...     x, i, c, frailty="gamma", cluster=site, nested=True
    ... )
    >>> model.parameter_names
    ['alpha', 'beta', 'theta_cluster', 'theta_item']
    >>> bool(model.theta_cluster > model.theta_item)
    True
    """

    _frailty_names = ("theta_cluster", "theta_item")

    item_ids: list | None
    item_events: npt.NDArray | None
    item_exposure: npt.NDArray | None
    _of_cluster: npt.NDArray
    _ll_cluster: float
    _ll_item: float
    _null_exposure: npt.NDArray

    # -- names and parts ----------------------------------------------------
    def _neg_ll_gradient(self) -> Any:
        return _NestedGradient(cast(_NestedLikelihood, self._lik))

    @property
    def theta_cluster(self) -> float:
        """The variance of the clusters' frailties; 0 where the clusters
        differ no more than their items make them."""
        return float(self.params[self._k])

    @property
    def theta_item(self) -> float:
        """The variance of the items' frailties within a cluster; 0 where
        they differ no more than Poisson counts do."""
        return float(self.params[self._k + 1])

    @property
    def theta(self) -> float:
        """The variance of the product of an item's two frailties,
        ``theta_cluster + theta_item + theta_cluster theta_item``: what a
        shared frailty per item has as its ``theta``."""
        a, b = self.theta_cluster, self.theta_item
        return a + b + a * b

    def _resampling(self) -> Any:
        """The cluster bootstrap: whole clusters drawn with replacement,
        each with every item and row, each copy a cluster of its own whose
        items are its own; the model refitted to each resample."""
        from surpyval.recurrent.parametric._bounds import (
            resampling,
            system_codes,
        )
        from surpyval.recurrent.regression._bounds import checked

        _, codes, window = system_codes(self)
        n_windows = int(window.max()) + 1
        ids = np.asarray(self._event_items(), dtype=object)
        position = {label: g for g, label in enumerate(self.cluster_ids or [])}
        units = np.array(
            [position[self._item_cluster[item]] for item in ids], dtype=int
        )
        system = np.zeros(n_windows, dtype=int)
        system[window] = codes
        dist, family, regression = self.dist, self.family, self.regression

        def refit(drawn: Any, clusters: dict) -> Any:
            if int(system.max()) + 1 < n_windows:
                # (windows: the ids of one item in one copy are one item)
                size = int(system.max()) + 1
                drawn.window_map = {
                    key: (copy * size + int(system[int(key) % n_windows]), 0)
                    for key, copy in clusters.items()
                }
                clusters = {
                    drawn.window_map[key][0]: copy
                    for key, copy in clusters.items()
                }
            fit = fit_nested_frailty(
                dist, drawn, family, clusters, regression=regression
            )
            if not regression:
                return fit
            return checked(self, fit, drawn.Z, _coefficients)

        return resampling(self, refit, units)

    def _event_items(self) -> list:
        """The item of each row of the fit's data."""
        from surpyval.utils.model_data import event_data

        data = event_data(self)
        ids = np.asarray(data.i, dtype=object).reshape(-1).tolist()
        windows = getattr(data, "window_map", None)
        return ids if windows is None else [windows[r][0] for r in ids]

    # -- what is known of the frailties ---------------------------------------
    def _known(
        self,
        n: npt.NDArray,
        A: npt.NDArray,
        group: npt.NDArray,
        size: int,
        step: float = _STEP,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Each cluster's frailty given its items' histories, as values and
        their probabilities (a row per cluster): the nodes of its integral,
        or 1 for sure where ``theta_cluster`` is 0."""
        a, b = self.theta_cluster, self.theta_item
        if a < THETA_ZERO:
            return np.ones((size, 1)), np.ones((size, 1))
        w, log_weight = _nodes(n, A, group, size, a, b, step)
        rows = _integrand(n, A, group, size, a, b, w) + log_weight
        rows = rows - rows.max(axis=1, keepdims=True)
        p = np.exp(rows)
        return np.exp(w), p / p.sum(axis=1, keepdims=True)

    def _own(self, n: Any, exposure: Any) -> tuple[Any, Any]:
        """The gamma shape and rate of an item's own frailty given ``n``
        events over ``exposure`` (its cluster's frailty in it)."""
        k = 1.0 / self.theta_item
        return n + k, exposure + k

    def frailties(self, alpha_ci: float = 0.05, of: str = "item") -> Any:
        """
        The predicted frailties given the histories (empirical Bayes), with
        equal-tailed intervals of their distributions: of each item, what
        multiplies its intensity (its cluster's frailty times its own), or
        of each cluster.

        An item's prediction learns from its neighbours: one with little
        history of its own is drawn towards its cluster's frailty, and that
        towards 1. The intervals are at the fitted parameters and do not
        carry their uncertainty.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.
        of : {'item', 'cluster'}, optional
            Which frailties. Default ``'item'``.

        Returns
        -------
        pandas.DataFrame
            One row per item or cluster: ``events``, ``expected`` (the
            cumulative intensity at frailty 1), ``frailty``, ``lower
            <level>`` and ``upper <level>``; for the items also their
            ``cluster`` and ``within``, the item's own part of its frailty.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import CrowAMSAA
        >>> counts = np.array([1, 2, 0, 9, 14, 6, 3, 0, 1])
        >>> x = np.concatenate(
        ...     [
        ...         np.r_[60 * (np.arange(n) + 0.5) / max(n, 1), 60]
        ...         for n in counts
        ...     ]
        ... )
        >>> i = np.repeat(np.arange(9), counts + 1)
        >>> c = (x == 60).astype(int)
        >>> site = {j: "ABC"[j // 3] for j in range(9)}
        >>> model = CrowAMSAA.fit(
        ...     x, i, c, frailty="gamma", cluster=site, nested=True
        ... )
        >>> sites = model.frailties(of="cluster")
        >>> sites["events"].tolist()
        [3.0, 29.0, 4.0]
        >>> bool(sites["frailty"]["B"] > 1 > sites["frailty"]["A"])
        True
        """
        import pandas as pd

        check_alpha_ci(alpha_ci)
        check_option("of", of, LEVELS)
        if self.item_ids is None:
            raise ValueError(
                "This model holds no items (it was restored from a "
                "dictionary saved without them); refit it to the data for "
                "their frailties."
            )
        n = np.asarray(self.item_events, dtype=float)
        A = np.asarray(self.item_exposure, dtype=float)
        labels = list(self.cluster_ids or [])
        group, size = self._of_cluster, len(labels)
        ends = (alpha_ci / 2, 1 - alpha_ci / 2)
        v, p = self._known(n, A, group, size)
        if of == "cluster":
            events = np.bincount(group, n, size)
            exposure = np.bincount(group, A, size)
            columns: dict = {
                "events": events,
                "expected": exposure,
                "frailty": np.sum(v * p, axis=1),
            }
            bounds = self._cluster_ends(n, A, group, size, ends)
            index = pd.Index(self.cluster_ids, name="cluster")
        else:
            v_j, p_j = v[group], p[group]
            if self.theta_item < THETA_ZERO:
                within = np.ones(n.size)
                product = np.sum(v_j * p_j, axis=1)
                bounds = self._cluster_ends(n, A, group, size, ends)[group]
            else:
                shape, rate = self._own(n[:, None], v_j * A[:, None])
                within = np.sum(p_j * shape / rate, axis=1)
                product = np.sum(p_j * v_j * shape / rate, axis=1)
                bounds = self._item_ends(n, A, group, size, ends)
            columns = {
                "cluster": [labels[g] for g in group],
                "events": n,
                "expected": A,
                "frailty": product,
                "within": within,
            }
            index = pd.Index(self.item_ids, name="item")
        name = f"{100 * (1 - alpha_ci):g}%"
        columns[f"lower {name}"] = bounds[:, 0]
        columns[f"upper {name}"] = bounds[:, 1]
        return pd.DataFrame(columns, index=index)

    def _item_ends(
        self,
        n: npt.NDArray,
        A: npt.NDArray,
        group: npt.NDArray,
        size: int,
        probs: tuple[float, float],
    ) -> npt.NDArray:
        """Quantiles of each item's ``v w`` given the histories. Given ``v``
        its spread (of the log) is ``1 / sqrt(shape)``, and the nodes of ``v``
        have to be no further apart than that; one below the finest nodes
        apart is widened to them, which moves an end's probability by about
        1e-4 at most."""
        step = _STEP
        narrowest = float(1.0 / np.sqrt(n.max() + 1.0 / self.theta_item))
        while step > _FINE and step > narrowest:
            step /= 2
        v, p = self._known(n, A, group, size, step)
        shape, rate = self._own(n[:, None], v[group] * A[:, None])
        wide = np.minimum(1.0, 1.0 / (step**2 * shape))
        return _mixture_ends(
            v[group], p[group], (shape * wide)[:, 0], rate * wide, probs
        )

    def _cluster_ends(
        self,
        n: npt.NDArray,
        A: npt.NDArray,
        group: npt.NDArray,
        size: int,
        probs: tuple[float, float],
    ) -> npt.NDArray:
        """Quantiles of each cluster's frailty given its items."""
        if self.theta_cluster < THETA_ZERO or self.theta_item < THETA_ZERO:
            return frailty_quantiles(
                np.bincount(group, n, size),
                np.bincount(group, A, size),
                self.theta_cluster,
                "gamma",
                probs,
            )
        v, p = self._known(n, A, group, size, _FINE)
        # (the mass of a node lies half to each side of it)
        cdf = np.cumsum(p, axis=1) - 0.5 * p
        with np.errstate(divide="ignore"):
            log_v = np.log(v)
        return np.exp(
            np.array([np.interp(probs, cdf[g], log_v[g]) for g in range(size)])
        )

    # -- the tests ------------------------------------------------------------
    def frailty_test(self) -> Any:
        """
        The likelihood-ratio tests of the two variances: each at 0 with the
        other estimated (is there a difference between clusters beyond their
        items', and between the items of a cluster?), and both at 0 (do the
        items differ by more than Poisson counts would?).

        A variance at 0 is on the edge of its space, so for one the
        statistic is 0 half the time and :math:`\\chi^2_1` the other half
        (Self and Liang 1987). For both it is a mixture of 0,
        :math:`\\chi^2_1` (half the time) and :math:`\\chi^2_2`, whose
        weight is the angle between the two scores over :math:`2 \\pi`
        (their case 7), worked out from the exposures at the fit without
        frailty. Where neither variance is above 0 the first two p-values
        are too large rather than too small: each test allows for the other
        variance.

        Returns
        -------
        pandas.DataFrame
            Three rows: ``statistic``, ``p`` and ``reference`` (the null
            distribution).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import CrowAMSAA
        >>> counts = np.array([1, 2, 0, 9, 14, 6, 3, 0, 1])
        >>> x = np.concatenate(
        ...     [
        ...         np.r_[60 * (np.arange(n) + 0.5) / max(n, 1), 60]
        ...         for n in counts
        ...     ]
        ... )
        >>> i = np.repeat(np.arange(9), counts + 1)
        >>> c = (x == 60).astype(int)
        >>> site = {j: "ABC"[j // 3] for j in range(9)}
        >>> model = CrowAMSAA.fit(
        ...     x, i, c, frailty="gamma", cluster=site, nested=True
        ... )
        >>> test = model.frailty_test()
        >>> test.index.tolist()
        ['theta_cluster = 0', 'theta_item = 0', 'both = 0']
        >>> bool(test["p"]["both = 0"] < 0.001)
        True
        """
        import pandas as pd
        from scipy.stats import chi2

        self._check_fitted()
        ll = self.log_likelihood
        two = self._weight_of_two()
        half = "50:50 mixture of 0 and chi2(1)"
        rows = {
            "theta_cluster = 0": (self._ll_item, 0.0, half),
            "theta_item = 0": (self._ll_cluster, 0.0, half),
            "both = 0": (
                self._ll_null,
                two,
                f"mixture of 0, chi2(1) and chi2(2), {0.5 - two:.3g} : 0.5 "
                f": {two:.3g}",
            ),
        }
        out: dict = {"statistic": [], "p": [], "reference": []}
        for ll_0, weight, reference in rows.values():
            statistic = max(0.0, 2.0 * (ll - ll_0))
            if statistic <= 1e-7:
                statistic, p = 0.0, 1.0
            else:
                p = float(
                    0.5 * chi2.sf(statistic, 1)
                    + weight * chi2.sf(statistic, 2)
                )
            out["statistic"].append(statistic)
            out["p"].append(p)
            out["reference"].append(reference)
        return pd.DataFrame(out, index=list(rows))

    def _weight_of_two(self) -> float:
        """The weight of :math:`\\chi^2_2` under no frailty. The scores of
        the variances are ``((N - A)^2 - N) / 2`` summed over the clusters
        and over the items; for Poisson counts their variances are ``sum
        A^2 / 2`` over each, and their covariance that over the items (the
        cross products of different items add nothing), and they are
        uncorrelated with the other parameters' scores."""
        A = np.asarray(self._null_exposure, dtype=float)
        of_clusters = np.bincount(self._of_cluster, A)
        r = np.sqrt(np.sum(A**2) / np.sum(of_clusters**2))
        return float(np.arccos(min(r, 1.0)) / (2 * np.pi))

    # -- forecasts ----------------------------------------------------------
    def forecast(
        self,
        horizon: ArrayLike,
        age: ArrayLike | None = None,
        Z: Any = None,
        cluster: ArrayLike | None = None,
        limit: ArrayLike | None = None,
        alpha_ci: float = 0.05,
        units: Any = None,
        *,
        uncertainty: str | None = FIT_BY_DEFAULT,
    ) -> Any:
        """
        Forecast the number of failures over the time ahead, with
        prediction intervals that carry both frailties and the fitted
        parameters' uncertainty.

        With ``age`` left out the units are the items of the fitted data,
        each at the end of its observation, given its own history and its
        cluster's; ``units`` picks some of them (one item, or those of one
        cluster). With ``age`` the units are new ones, each with a frailty
        of its own and that of its ``cluster``: a label of a fitted cluster
        stands for that cluster with its history, and any other for a new
        one (each its own by default). The counts of one cluster's items
        depend on each other, which the total's interval allows for.

        Parameters
        ----------
        horizon : scalar or array_like
            The time ahead, or several increasing times ahead.
        age : array_like, optional
            The current age of each new unit; by default the fitted items at
            the ends of their observation.
        Z : array_like, optional
            Each unit's covariates, with ``age``, for a model that has them.
        cluster : array_like, optional
            Each new unit's cluster, with ``age``.
        limit : scalar or array_like, optional
            An age past which a unit's failures are not counted.
        alpha_ci : float, optional
            The prediction intervals' significance level. Default 0.05.
        units : list, optional
            The fitted items to forecast (their ids); by default all.
        uncertainty : {'fit', None}, optional
            ``'fit'`` (the default): the intervals carry the fitted
            parameters' uncertainty too; ``None``: the parameters are taken
            as known (see :func:`surpyval.forecast`). Keyword only.

        Returns
        -------
        Forecast
            As :func:`surpyval.forecast` returns.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import CrowAMSAA
        >>> counts = np.array([1, 2, 0, 9, 14, 6, 3, 0, 1])
        >>> x = np.concatenate(
        ...     [
        ...         np.r_[60 * (np.arange(n) + 0.5) / max(n, 1), 60]
        ...         for n in counts
        ...     ]
        ... )
        >>> i = np.repeat(np.arange(9), counts + 1)
        >>> c = (x == 60).astype(int)
        >>> site = {j: "ABC"[j // 3] for j in range(9)}
        >>> model = CrowAMSAA.fit(
        ...     x, i, c, frailty="gamma", cluster=site, nested=True
        ... )
        >>> # two items with no failure yet, on a bad site and on a good one
        >>> new = [model.forecast(30.0, age=[0.0], cluster=[s]) for s in "BA"]
        >>> bool(new[0].expected[0] > new[1].expected[0])
        True
        """
        from surpyval.forecasting import nested_forecast

        check_alpha_ci(alpha_ci)
        return nested_forecast(
            self, age, horizon, Z, limit, alpha_ci, cluster, units, uncertainty
        )

    # -- saving and showing --------------------------------------------------
    def to_dict(self) -> dict:
        """
        A plain, JSON-safe dict of the model: its baseline, parameters, the
        covariance (so that the Wald bounds survive) and each item's
        cluster, events and cumulative intensity (so that :meth:`frailties`
        does). The data are not stored: the likelihood, the likelihood-ratio
        bounds, the tests and a forecast of the fitted items need a refit.

        Returns
        -------
        dict
            The model, for :meth:`from_dict`.

        Examples
        --------
        >>> import surpyval, numpy as np
        >>> from surpyval.recurrent import CrowAMSAA
        >>> x = [5, 20, 60, 9, 60, 60, 11, 30, 41, 52, 60, 7, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 4, 5, 5]
        >>> c = [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1]
        >>> site = {1: "A", 2: "A", 3: "A", 4: "B", 5: "B"}
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     model = CrowAMSAA.fit(
        ...         x, i, c, frailty="gamma", cluster=site, nested=True
        ...     )
        >>> again = surpyval.from_dict(model.to_dict())
        >>> bool(again.cif(30.0) == model.cif(30.0))
        True
        """
        from surpyval.serialisation import to_native

        held = getattr(self, "_held", None)
        out = {
            "model": "NestedFrailtyModel",
            "baseline": saved_dist(self.dist),
            "family": self.family,
            "how": getattr(self, "how", "MLE"),
            "params": np.asarray(self.params, dtype=float).tolist(),
            "n_covariates": int(self.n_covariates),
            "regression": bool(self.regression),
            "feature_names": (
                None
                if self.feature_names is None
                else [str(n) for n in self.feature_names]
            ),
            "held": None if held is None else [bool(v) for v in held],
            "covariance": self._covariance_entry(),
            "cluster_ids": to_native(list(self.cluster_ids or [])),
            "item_ids": to_native(list(self.item_ids or [])),
            "item_cluster": np.asarray(self._of_cluster).tolist(),
            "item_events": np.asarray(self.item_events, dtype=float).tolist(),
            "item_exposure": np.asarray(
                self.item_exposure, dtype=float
            ).tolist(),
            **maximum_entry(self.maximum),
        }
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> NestedFrailtyModel:
        """
        Rebuild a model from :meth:`to_dict`'s dict.

        Parameters
        ----------
        model_dict : dict
            As :meth:`to_dict` returns.

        Returns
        -------
        NestedFrailtyModel
            The model, without its data.

        Examples
        --------
        >>> from surpyval.recurrent import CrowAMSAA, NestedFrailtyModel
        >>> x = [5, 20, 60, 9, 60, 60, 11, 30, 41, 52, 60, 7, 60]
        >>> i = [1, 1, 1, 2, 2, 3, 4, 4, 4, 4, 4, 5, 5]
        >>> c = [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1]
        >>> site = {1: "A", 2: "A", 3: "A", 4: "B", 5: "B"}
        >>> import warnings
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     model = CrowAMSAA.fit(
        ...         x, i, c, frailty="gamma", cluster=site, nested=True
        ...     )
        >>> again = NestedFrailtyModel.from_dict(model.to_dict())
        >>> again.parameter_names == model.parameter_names
        True
        """
        require_model_tag(
            model_dict, "NestedFrailtyModel", "a nested-frailty model"
        )
        out = cls()
        check_option("family", model_dict["family"], ("gamma",))
        out.dist = intensity_dist_by_name(model_dict["baseline"])
        out.family = "gamma"
        out.how = str(model_dict.get("how", "MLE"))
        out.params = np.asarray(dict_numbers(model_dict, "params"), float)
        out.n_covariates = int(model_dict["n_covariates"])
        out.regression = bool(model_dict.get("regression", False))
        expected = len(out.dist.parameter_names) + 2 + out.n_covariates
        if out.params.size != expected:
            raise ValueError(
                "The serialised 'params' must have one value per baseline "
                "parameter, theta_cluster, theta_item and one per covariate "
                f"({expected}); got {out.params.size}."
            )
        names = model_dict.get("feature_names")
        out.feature_names = None if names is None else list(names)
        held = model_dict.get("held")
        if held is not None:
            out._held = np.asarray(held, dtype=bool)
        out.maximum = restored_maximum(model_dict)

        def ids(key: str) -> list:
            return [
                tuple(v) if isinstance(v, list) else v for v in model_dict[key]
            ]

        out.cluster_ids, out.item_ids = ids("cluster_ids"), ids("item_ids")
        out._of_cluster = np.asarray(model_dict["item_cluster"], dtype=int)
        out.item_events = np.asarray(
            dict_numbers(model_dict, "item_events"), float
        )
        out.item_exposure = np.asarray(
            dict_numbers(model_dict, "item_exposure"), float
        )
        out._item_cluster = {
            item: out.cluster_ids[g]
            for item, g in zip(out.item_ids, out._of_cluster)
        }
        out.data = None
        out._restore_covariance(model_dict, np.nan_to_num(out.params, nan=0.0))
        if out._saved_covariance is not None:
            out._mle = out.params.copy()
        return out

    def __repr__(self) -> str:
        title = "Nested Frailty Recurrence Model"
        lines = [
            title,
            "=" * len(title),
            f"Process             : {self.dist.name}",
            "Frailties           : gamma, of each item within its cluster's",
            f"Clusters, items     : {len(self.cluster_ids or [])}, "
            f"{len(self.item_ids or [])}",
            "Fitted by           : MLE",
            "Parameters          :",
        ]
        for name, value in zip(self.parameter_names, self.params):
            lines.append(f"    {name:>13}: {value:.6g}")
        return "\n".join(lines) + notes_text(self) + "\n"


def _mixture_ends(
    v: npt.NDArray,
    p: npt.NDArray,
    shape: npt.NDArray,
    rate: npt.NDArray,
    probs: tuple[float, float],
) -> npt.NDArray:
    """Quantiles of ``v w``, a row each: ``v`` with the probabilities ``p``
    and ``w`` given it a gamma variable of ``shape`` and ``rate``."""
    from scipy.special import gammainc

    keep = p > 1e-18
    with np.errstate(divide="ignore"):
        scale = np.where(keep, rate / np.where(keep, v, 1.0), 0.0)
    out = np.empty((v.shape[0], len(probs)))
    for col, q in enumerate(probs):
        low, high = np.full(v.shape[0], -745.0), np.full(v.shape[0], 700.0)
        for _ in range(90):
            middle = 0.5 * (low + high)
            with np.errstate(over="ignore", under="ignore"):
                below = np.sum(
                    p
                    * gammainc(shape[:, None], np.exp(middle)[:, None] * scale)
                    * keep,
                    axis=1,
                )
            low = np.where(below < q, middle, low)
            high = np.where(below < q, high, middle)
        out[:, col] = np.exp(0.5 * (low + high))
    return out
