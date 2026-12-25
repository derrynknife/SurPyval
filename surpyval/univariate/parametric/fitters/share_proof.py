r"""Proof that a fit with zeros (``zi=True``) is the maximum, over every
parameter value there is.

**Zeros split off** (:func:`split_zeros`). Where no unit is only known to
have failed by some age, and no window from the start has an end, a zero has
the likelihood ``f0``, any other unit seen from the start ``1 - f0`` times
its own without zeros, and one that entered late its own. So the best ``f0``
is the zeros' share of the units seen from the start, and the rest is the
fit without zeros, whose proof (``fitters.concave``) carries over. A late
entry changes only which units count in that share: with no unit but zeros
seen from the start there is no maximum (:func:`zeros_alone`).

**An Exponential and a Rayleigh** with zeros and units only known to have
failed by some age, without windows: with ``psi = log(1 - f0)`` such a unit
adds ``log(1 - e^v)`` with ``v = psi + log S(x)``, which is linear in ``psi``
and the rate, and ``log(1 - e^v)`` is concave. So is every other term, and
planes settle it.

Not proven: other families with units found failed by some age, windows from
the start that end, and a limited share (``lfp=True``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .concave import _FAMILIES as _CONCAVE
from .concave import coordinates, family_of, flat_of, prove_in

_Array = npt.NDArray

#: The families whose log survival function is linear in the coordinate of
#: ``fitters.concave``
_LINEAR_HAZARD = ("Exponential_", "Rayleigh_")


class Split(NamedTuple):
    """The zeros of a fit and its other rows (:func:`split_zeros`)."""

    #: The weight of the units that failed at 0
    zeros: float
    #: The weight of the other units that were seen from the start
    others: float
    #: The rows that are not zeros
    rest: Any


def split_zeros(data: Any) -> "Split | None":
    """The rows of ``data`` (a ``SurpyvalData``) that failed at 0, and the
    others, where the likelihood of a fit with ``zi=True`` is the product of
    the two; ``None`` where it is not: where a unit is only known to have
    failed by some age, or a window that opens at 0 has an end (either
    holds the zeros), or no unit but the zeros was seen from the start.

    A unit that entered late, at ``tl``, was not a zero, and says nothing of
    their share.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     split_zeros,
    ... )
    >>> split = split_zeros(SurpyvalData([0, 0, 3, 5, 8], c=[0, 0, 0, 0, 1]))
    >>> split.zeros, split.others, len(split.rest)
    (2.0, 3.0, 3)
    >>> split_zeros(SurpyvalData([0, 3, 5], c=[0, 0, -1])) is None
    True
    """
    from_start = data.tl_unique <= 0
    if (
        data.x_l.size
        or np.any(data.x_il <= 0)
        or np.any(from_start & np.isfinite(data.tr_unique))
    ):
        return None
    zero = data.x_o == 0
    zeros = float(np.sum(data.n_o[zero]))
    rows = (data.n_o[~zero], data.n_r, data.n_i)
    late = float(np.sum(data.n_t_unique[~from_start]))
    others = float(sum(np.sum(n) for n in rows)) - late
    if not others > 1e-9 * (late + zeros):
        return None
    if not zeros:
        return Split(0.0, others, data)
    first = data.x if data.x.ndim == 1 else data.x[:, 0]
    keep = ~((np.asarray(data.c) == 0) & (first == 0))
    return Split(zeros, others, data[keep])


def zero_share(split: Split, f0: float) -> "tuple[float, float]":
    """The best share of zeros, and the most by which ``f0`` is short of
    its log-likelihood.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     Split,
    ...     zero_share,
    ... )
    >>> best, short = zero_share(Split(2.0, 6.0, None), 0.25)
    >>> best, short
    (0.25, 0.0)
    """
    best = split.zeros / (split.zeros + split.others)
    if f0 == best:
        return best, 0.0
    if split.zeros and not 0 < f0 < 1:
        return best, np.inf
    # (concave: below its tangent at f0)
    slope = (split.zeros / f0 if split.zeros else 0.0) - split.others / (
        1.0 - f0
    )
    return best, abs(slope * (best - f0))


def zeros_alone(data: Any) -> bool:
    """Whether the zeros of ``data`` are the only units seen from the start:
    a zero-inflated likelihood then has no maximum. A unit that entered
    late, at ``tl`` above 0, is counted given that it was past 0 then, and
    says nothing of the share ``f0`` that failed at 0: the zeros push it to
    1.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     zeros_alone,
    ... )
    >>> late = [-np.inf, -np.inf, 1, 1]
    >>> zeros_alone(SurpyvalData([0, 0, 3, 5], tl=late))
    True
    >>> zeros_alone(SurpyvalData([0, 0, 3, 5]))
    False
    """
    from_start = np.asarray(data.tl, dtype=float) <= 0
    first = data.x if data.x.ndim == 1 else data.x[:, 0]
    zero = (np.asarray(data.c) == 0) & (np.asarray(first) == 0)
    if not np.any(zero) or np.any(np.isfinite(np.asarray(data.tr)[zero])):
        return False
    return bool(np.any(~zero) and not np.any(from_start & ~zero))


class ShareProof(NamedTuple):
    """What :func:`prove_shares` found."""

    #: The family's parameters, the share that can fail and that of zeros
    params: _Array
    p: float
    f0: float
    #: The most that the log-likelihood there can be below the highest;
    #: ``None`` where that is not proven
    short_by: "float | None"
    #: Whether they are not those given
    moved: bool = False


def _zeros_with_linear_hazard(
    dist: Any, data: Any, params: _Array, f0: float
) -> "float | None":
    """The most that a zero-inflated Exponential or Rayleigh can be short:
    its log-likelihood is concave in the rate and ``log(1 - f0)``."""
    known = _CONCAVE[family_of(dist)][0]
    zero = data.x_o == 0
    from_zero = data.x_il <= 0
    x, n = data.x_o[~zero], data.n_o[~zero]
    by = np.concatenate([data.x_l, data.x_ir[from_zero]])
    n_by = np.concatenate([data.n_l, data.n_i[from_zero]])
    low, high = data.x_il[~from_zero], data.x_ir[~from_zero]
    between = data.n_i[~from_zero]
    zeros = float(np.sum(data.n_o[zero]))
    others = float(np.sum(n) + np.sum(data.n_r) + np.sum(between))

    def log_likelihood(p: Any, psi: Any) -> Any:
        total = others * psi + anp.sum(n * dist.log_df(x, p))
        total = total + anp.sum(data.n_r * dist.log_sf(data.x_r, p))
        if zeros:
            total = total + zeros * anp.log(-anp.expm1(psi))
        rest = dist.log_sf(by, p) + psi
        total = total + anp.sum(n_by * anp.log(-anp.expm1(rest)))
        early, late = dist.log_sf(low, p), dist.log_sf(high, p)
        inside = early + anp.log(-anp.expm1(late - early))
        return total + anp.sum(between * inside)

    psi = float(np.log1p(-f0))
    at = np.append(params, psi)
    lift = 0.0
    if f0 == 0:
        # The share cannot be below 0, where the likelihood may still rise
        if zeros:
            return None
        rest = np.asarray(dist.log_sf(by, *params), dtype=float)
        lift = max(
            others - float(n_by @ (np.exp(rest) / -np.expm1(rest))), 0.0
        )

    def negative(v: Any) -> Any:
        return lift * v[1] - log_likelihood(v[0], v[1])

    where = (
        lambda v: anp.concatenate([known.to(v[:1]), v[1:]]),
        lambda t: anp.concatenate([known.back(t[:1]), t[1:]]),
        (0,),
    )
    proven = prove_in(negative, where, flat_of(2, []), at)
    if proven is None or not proven[0].holds or proven[0].moved:
        return None
    return proven[0].short_by


def _plain(
    dist: Any, data: Any, params: _Array, held: "dict[int, float]", cov: Any
) -> "tuple[_Array, float, bool] | None":
    """The proof of the fit without either option."""
    known = coordinates(dist, data, held)
    if known is None:
        return None
    proven = prove_in(
        lambda p: dist._neg_ll_func(data, *p, 0.0, 0.0, 1.0),
        (known.to, known.back, known.positive),
        flat_of(len(params), [known.held[i](v) for i, v in held.items()]),
        params,
        cov,
    )
    if proven is None or not proven[0].holds:
        return None
    proof, values = proven
    assert proof.short_by is not None
    return np.asarray(values, dtype=float), proof.short_by, proof.moved


def prove_shares(
    dist: Any,
    data: Any,
    at: "tuple[npt.ArrayLike, float, float]",
    options: "tuple[bool, bool]",
    covariance: "npt.ArrayLike | None" = None,
    held: "dict[int, float] | None" = None,
    f0_held: bool = False,
) -> ShareProof:
    """The proof that a fit of ``dist`` to ``data`` with zeros is the
    maximum, at any value of the parameters; none for one with a limited
    share.

    Parameters
    ----------
    dist : ParametricFitter
        The distribution.
    data : SurpyvalData
        What it was fitted to.
    at : tuple
        The fit: the distribution's parameters, the share ``p`` that ever
        fails and the share ``f0`` that fails at 0.
    options : tuple
        Whether ``p`` and whether ``f0`` was estimated (``lfp``, ``zi``).
    covariance : array like, optional
        That of the distribution's parameters, near enough, where it is
        known: it places the points of a proof by planes.
    held : dict, optional
        The distribution's parameters that were not estimated, by position,
        with their values.
    f0_held : bool, optional
        Whether the share of zeros was not estimated but given.

    Returns
    -------
    ShareProof

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     prove_shares,
    ... )
    >>> data = surv.SurpyvalData([0, 0, 3, 5, 8, 9], c=[0, 0, 0, 0, 0, 1])
    >>> proof = prove_shares(
    ...     surv.Weibull, data, ([7.0, 2.0], 1.0, 0.3), (False, True)
    ... )
    >>> proof.moved, proof.short_by < 1e-6, round(proof.f0, 6)
    (True, True, 0.333333)
    """
    params = np.asarray(at[0], dtype=float)
    p, f0 = float(at[1]), float(at[2])
    lfp, zi = options
    held = held or {}
    nothing = ShareProof(params, p, f0, None)
    if lfp or not zi or len(held) >= len(params):
        return nothing
    with np.errstate(all="ignore"):
        split = split_zeros(data)
        if split is None:
            if (
                f0_held
                or f0 >= 1
                or family_of(dist) not in _LINEAR_HAZARD
                or _windowed(dist, data)
            ):
                return nothing
            short = _zeros_with_linear_hazard(dist, data, params, f0)
            if short is None or short > PROVEN_WITHIN:
                return nothing
            return nothing._replace(short_by=short)
        f0_to, short_f0 = f0, 0.0
        if not f0_held:
            best, short_f0 = zero_share(split, f0)
            if short_f0 > 0.5 * PROVEN_WITHIN:
                f0_to, short_f0 = best, 0.0
        plain = _plain(dist, split.rest, params, held, covariance)
        if plain is None or plain[1] + short_f0 > PROVEN_WITHIN:
            return nothing
        found, short, moved = plain
        moved = moved or f0_to != f0
        return ShareProof(found, 1.0, f0_to, short + short_f0, moved)


def _windowed(dist: Any, data: Any) -> bool:
    """Whether a window opens after the start, or has an end."""
    low = dist.support[0]
    return bool(
        np.any(data.tl_unique > low) or np.any(np.isfinite(data.tr_unique))
    )
