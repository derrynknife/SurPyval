r"""Proof that a fit with an offset (``offset=True``) is the maximum, for the
families whose likelihood with one has an upper limit: the Exponential, the
Rayleigh, the Gompertz and, by :mod:`.offset_formula`, the InverseGaussian.
And the data as a fit with a *known* offset sees them.

(With an offset on a family whose density can grow without end at its origin
the likelihood has no highest point: :mod:`.no_ceiling`. Its peaks are found
by :mod:`.offset_profile` and :mod:`.offset_formula`.)

A known offset
--------------
With ``gamma`` held, every term of the likelihood is a term of the family
without an offset, at the age less ``gamma``. A unit that stopped being
watched by then says nothing. So the fit is that of the shifted data
(:func:`seen_from`), and whatever is proven of that family on such data holds.

The best offset is the first failure
------------------------------------
Let ``x1`` be the first exact failure, so that the offset ``g`` is at most
``x1``.

- *Exponential, rows that are exact, still running, or known to have failed
  after an age of* ``x1`` *or more, any windows.* Let a row's window be ``(l,
  r]``. Up to ``g = l`` the row does not depend on ``g``: an Exponential has
  no memory. Beyond it, its chance is a constant times ``exp(rate g) / (1 -
  exp(-rate (r - g)))``, whose log rises with ``g``, by ``rate`` or more. (A
  running unit that stopped before ``g`` is at 1, the most there is.) So
  whatever the rate, no offset is better than ``x1``.
- *Gompertz, exact failures and running units, any late entry.* With ``B = b
  exp(-a g)`` the hazard at the age ``x`` is ``B exp(a x)``, whatever ``g``
  is, but starts at ``g``. A later offset only takes hazard away. So whatever
  ``a`` and ``B``, no offset is better than ``x1``.

What is left is the family without an offset on the data seen from ``x1``,
which :mod:`.concave` proves.

Concave in both
---------------
Let ``b`` be the rate of an Exponential, or one over the ``sigma`` of a
Rayleigh, and ``m = b g``. Then ``z = b x - m`` has a density that is known,
starts at 0 and has a concave log (``-z``, and ``log z - z^2 / 2``). So an
exact failure adds ``log b`` and that log at ``z``, and any other row the log
of the chance of a range between two values of ``z``, which is concave in the
two taken together (Prekopa 1973): every row is concave in ``(m, b)``, for any
censoring without windows. Two cases are left.

- The maximum is inside the set ``h = m - b x1 < 0``: planes settle it, as for
  any concave likelihood (:mod:`surpyval.utils.maximum_proof`).
- It is on its edge, ``g = x1``, or, an Exponential's, at a kink of the
  log-likelihood: where the offset passes the age ``k`` at which a unit was
  last seen running, or an interval opens, that row stops or starts to depend
  on it. So take two rates about the best one with the offset held at ``k``,
  where the slopes along ``h = m - b k = 0``, ``E1 > 0 > E2``, cancel in the
  mix ``w1 E1 + w2 E2 = 0``. The slope of the log-likelihood at such a point
  is ``E`` along ``b`` and its own ``M`` times the slope of ``h``, with an
  ``M`` for the side of the earlier offsets, ``h < 0``, and one for the
  other. A concave function is below the plane of each. So on the side ``h <=
  0`` it is at most a constant plus ``(w1 M1 + w2 M2) h``, and where the ``M``
  of the earlier side are above 0 and those of the later one below 0 (or no
  offset is later than ``x1``), at most that constant on both. No ``(m, b)``
  is above it. The points as high as the fit are inside a triangle on each
  side, closed, and with ``b`` above 0. So there is a maximum.

Open: windows with units found failed by an age (Exponential), windows at all
(Rayleigh), any but exact failures and running units (Gompertz), and any but
exact failures (InverseGaussian).
"""

from __future__ import annotations

import copy
from typing import Any, NamedTuple

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

from .concave import coordinates, family_of, flat_of, kinds_of_data, prove_in
from .offset_formula import prove_formula

#: The rounding allowed for in a sum, as a share of the sizes of its terms
_ROUNDING = 64.0 * float(np.finfo(float).eps)

#: How far from the fit the two rates at a kink are, in standard errors
_APART = 1e-4

#: The most Newton steps to the best rate there
_STEPS = 20


def seen_from(data: Any, gamma: float) -> "Any | None":
    """``data`` (a ``SurpyvalData``) with every age less ``gamma``, as a fit
    without an offset would have them: the units that stopped being watched by
    ``gamma`` are left out, and windows and intervals open at 0 at the
    earliest. ``None`` where nothing is left, or where a unit failed before
    ``gamma``.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.offset_proof import (
    ...     seen_from,
    ... )
    >>> data = SurpyvalData([2, 5, 8], c=[1, 0, 1], tl=[0, 1, 4])
    >>> seen = seen_from(data, 3)
    >>> seen.x.tolist(), seen.c.tolist(), seen.tl.tolist()
    ([2.0, 5.0], [0, 1], [0.0, 1.0])
    """
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    ends = x if x.ndim == 1 else x[:, 1]
    gone = (ends <= gamma) & (c == 1)
    failed_by = np.where(c == 0, ends < gamma, ends <= gamma) & (c != 1)
    if np.all(gone) or np.any(failed_by):
        return None
    keep = ~gone
    out = copy.copy(data if np.all(keep) else data[keep])

    def from_0(v: npt.NDArray) -> npt.NDArray:
        return np.maximum(np.asarray(v, dtype=float) - gamma, 0.0)

    out.x, out.t = from_0(out.x), from_0(out.t)
    out.tl, out.tr = from_0(out.tl), from_0(out.tr)
    # (the terms of the likelihood from ``data`` itself: the weights of some
    # of its rows alone would be scaled anew)
    for name in ("x_o", "x_l", "x_il", "x_ir", "tl_unique", "tr_unique"):
        setattr(out, name, from_0(getattr(data, name)))
    for name in ("n_o", "n_l", "n_i", "n_t_unique"):
        setattr(out, name, getattr(data, name))
    left = data.x_r > gamma
    out.x_r, out.n_r = from_0(data.x_r[left]), data.n_r[left]
    return out


def rises_to_the_first(dist: Any, data: Any) -> bool:
    """Whether the best offset of ``dist`` is the first exact failure of
    ``data``, whatever its other parameters are (see the module)."""
    family = family_of(dist)
    if family not in ("Exponential_", "Gompertz_") or not data.x_o.size:
        return False
    kinds = kinds_of_data(data, (-np.inf, np.inf))
    if family == "Gompertz_":
        return kinds <= {"exact", "right", "entry"}
    first = float(np.min(data.x_o))
    return "left" not in kinds and bool(np.all(data.x_il >= first))


def prove_offset(
    dist: Any, data: Any, gamma: float, params: npt.ArrayLike
) -> "tuple[float, npt.NDArray, float] | None":
    """The offset and the parameters of ``dist`` proven to maximise its
    likelihood with an offset on ``data``, all of them free, and the most
    that the log-likelihood there can be below its maximum: those given, or
    those that a few Newton steps lead to. ``None`` where there is no proof.

    Examples
    --------
    >>> from surpyval import Exponential, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.offset_proof import (
    ...     prove_offset,
    ... )
    >>> data = SurpyvalData([3, 4, 8, 9], c=[0, 0, 0, 1])
    >>> gamma, params, gap = prove_offset(Exponential, data, 3.0, [0.25])
    >>> gamma, params.tolist(), gap < 1e-6
    (3.0, [0.25], True)
    """
    params = np.asarray(params, dtype=float)
    if not (np.isfinite(gamma) and np.all(np.isfinite(params))):
        return None
    if rises_to_the_first(dist, data):
        first = float(np.min(data.x_o))
        rest = seen_from(data, first)
        known = None if rest is None else coordinates(dist, rest, {})
        if known is None:
            return None
        proven = prove_in(
            lambda p: dist._neg_ll_func(rest, *p, 0.0, 0.0, 1.0),
            (known.to, known.back, known.positive),
            flat_of(params.size, []),
            params,
        )
        if proven is None or not proven[0].holds:
            return None
        short = proven[0].short_by
        return None if short is None else (first, proven[1], short)
    family = family_of(dist)
    if family == "InverseGaussian_":
        return prove_formula(dist, data, gamma, params)
    if family not in ("Exponential_", "Rayleigh_"):
        return None
    if kinds_of_data(data, (-np.inf, np.inf)) & {"entry", "end"}:
        return None
    first = float(np.min(data.x_o)) if data.x_o.size else np.inf
    if gamma < first:
        inside = _inside(dist, data, first, gamma, params)
        if inside is not None:
            return inside
    if family != "Exponential_":
        return None
    # The kink that the search stopped at or beside
    kinks = np.unique(np.concatenate([data.x_o, data.x_r, data.x_il]))
    kinks = kinks[np.isfinite(kinks) & (kinks <= first)]
    if not kinks.size:
        return None
    at = float(kinks[np.argmin(np.abs(kinks - gamma))])
    with np.errstate(all="ignore"):
        found = _on_a_kink(data, at, float(params[0]))
    if found is None:
        return None
    return (
        at,
        params if found[0] == params[0] else np.array([found[0]]),
        found[1],
    )


def _inside(
    dist: Any, data: Any, first: float, gamma: float, params: npt.NDArray
) -> "tuple[float, npt.NDArray, float] | None":
    """:func:`prove_offset` for a maximum with the offset before the first
    failure, by planes in ``(m, b)``."""
    ends = np.concatenate([[first], data.x_l, data.x_ir])
    before = float(np.min(ends))
    over = family_of(dist) == "Rayleigh_"

    def to(p: Any) -> Any:
        b = 1.0 / p[1] if over else p[1]
        return anp.array([b * p[0], b])

    def back(t: Any) -> Any:
        return anp.array([t[0] / t[1], 1.0 / t[1] if over else t[1]])

    def inside(t: npt.NDArray) -> bool:
        return bool(t[1] > 0 and t[0] < t[1] * before)

    proven = prove_in(
        lambda p: dist._neg_ll_func(data, p[1], p[0], 0.0, 1.0),
        (to, back, inside),
        flat_of(2, []),
        np.append(gamma, params),
    )
    if proven is None or not proven[0].holds or proven[0].short_by is None:
        return None
    return float(proven[1][0]), proven[1][1:], proven[0].short_by


class _Slopes(NamedTuple):
    """The slopes of an Exponential's log-likelihood at an offset held at
    ``at`` (``m = b at``)."""

    #: Along the edge, with ``b``, and the sum of the sizes of its terms
    along: float
    size: float
    #: With ``m`` alone, towards an earlier offset and a later one, and the
    #: sums of the sizes of their terms. (None goes past an exact failure.)
    earlier: float
    size_earlier: float
    later: float
    size_later: float


def _slopes_at(data: Any, at: float, b: float) -> _Slopes:
    """:class:`_Slopes` at the rate ``b``. A row's slope in ``z = b x - m``
    is moved by ``x - at`` with ``b`` and by -1 with ``m``."""
    failed = data.x_o - at
    running = data.x_r - at
    by = data.x_l - at
    low, high = data.x_il - at, data.x_ir - at
    along = [np.array([float(np.sum(data.n_o)) / b]), -data.n_o * failed]
    along.append(-data.n_r * np.maximum(running, 0.0))
    along.append(data.n_l * by / np.expm1(b * by))
    # (from an age before the offset, an interval is "failed by its end")
    start = np.maximum(low, 0.0)
    wide = high - start
    along.append(-data.n_i * start)
    along.append(data.n_i * wide / np.expm1(b * wide))
    sides = []
    for later in (False, True):
        # One that stopped before the offset says nothing
        seen = running > 0 if later else running >= 0
        whole = low > 0 if later else low >= 0
        parts = [
            np.asarray(data.n_o, dtype=float),
            np.where(seen, data.n_r, 0.0),
            -data.n_l / np.expm1(b * by),
            np.where(whole, data.n_i, -data.n_i / np.expm1(b * high)),
        ]
        terms = np.concatenate(parts)
        sides += [float(np.sum(terms)), float(np.sum(np.abs(terms)))]
    E = np.concatenate(along)
    if np.any(failed <= 0):
        sides[2:] = [-np.inf, 0.0]
    return _Slopes(float(np.sum(E)), float(np.sum(np.abs(E))), *sides)


def _on_a_kink(
    data: Any, at: float, rate: float
) -> "tuple[float, float] | None":
    """The best rate of an Exponential whose offset is held at ``at``, from a
    ``rate`` near it, and the most that the log-likelihood is above its value
    there at any offset and rate; ``None`` where that is not proven to be next
    to a maximum."""
    if np.any(np.r_[data.x_l, data.x_ir] <= at) or np.any(data.x_o < at):
        return None
    given, bend = rate, 0.0
    for step in range(_STEPS):
        if not (np.isfinite(rate) and rate > 0):
            return None
        near = 1e-3 * rate
        E0 = _slopes_at(data, at, rate).along
        bend = (
            _slopes_at(data, at, rate - near).along
            - _slopes_at(data, at, rate + near).along
        ) / (2.0 * near)
        if not (np.isfinite(bend) and bend > 0):
            return None
        if abs(E0) <= 1e-4 * np.sqrt(bend):
            break
        # (by the log of the rate, which does not pass 0)
        rate = rate * float(np.exp(np.clip(E0 / (bend * rate), -1.0, 1.0)))
    else:
        return None
    rate = given if step == 0 else rate
    apart = max(_APART / np.sqrt(bend), 3.0 * abs(E0) / bend)
    rates = np.array([rate - apart, rate + apart])
    if not rates[0] > 0:
        return None
    E = np.empty(2)
    for i in range(2):
        s = _slopes_at(data, at, float(rates[i]))
        # (each slope has its sign in spite of all rounding)
        if not (1.0 - 2.0 * i) * s.along > 4.0 * _ROUNDING * s.size:
            return None
        if not s.earlier > _ROUNDING * s.size_earlier:
            return None
        if not s.later < -_ROUNDING * s.size_later:
            return None
        E[i] = s.along
    size = _slopes_at(data, at, rate).size
    w = np.array([-E[1], E[0]]) / (E[0] - E[1])
    # Each plane's height at its own rate is at most the fit's and what the
    # slope there adds on the way
    short = float((abs(E0) + _ROUNDING * size + w @ np.abs(E)) * apart)
    if not (np.isfinite(short) and short <= PROVEN_WITHIN):
        return None
    terms = data.x_o.size + data.x_r.size + data.x_l.size + data.x_il.size
    return rate, not_below_rounding(short, float(terms))
