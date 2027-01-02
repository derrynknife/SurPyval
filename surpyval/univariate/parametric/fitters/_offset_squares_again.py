"""The sum of squares of one Weibull with an offset, or of a law that they
tend to, for points seen through windows, worked out a second time: from the
ages as they are, in fifty digits, and by nothing that
:mod:`.offset_squares_windows` has its own number from.

That look covers every Weibull by bounds in double precision, and what rounding
does to them is not bounded. So before it says anything the sum of its own
answer is held against the one here.
"""

from __future__ import annotations

from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, localcontext
from typing import Any

_ZERO, _ONE = Decimal(0), Decimal(1)
#: (an endless hazard is one that no number is large enough for)
_ENDLESS = Decimal("Infinity")


def _digits() -> Any:
    return localcontext(
        Context(prec=50, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[])
    )


def _fails(hazard: Decimal) -> Decimal:
    """``1 - exp(-hazard)``."""
    if hazard < Decimal("1e-20"):
        return hazard * (1 - hazard / 2 * (1 - hazard / 3))
    return 1 - (-hazard).exp()


def _given(hazard: Decimal, whole: "Decimal | None") -> Decimal:
    """The chance to fail by then, of those that fail by the end if there is
    one."""
    if hazard == 0:
        return _ZERO
    return _fails(hazard) / (_ONE if whole is None else _fails(whole))


def squares_of(seen: Any, params: Any) -> float:
    """The sum of squares of a Weibull, by its offset, ``alpha`` and ``beta``,
    from the definition.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters import (
    ...     _offset_squares_again as again,
    ... )
    >>> seen = [np.array([v]) for v in (3.0, 0.5, 2.0, np.inf)]
    >>> round(again.squares_of(seen, [1.0, 1.0, 1.0]), 6)
    0.017467
    """
    with _digits():
        gamma, alpha, beta = (Decimal(float(each)) for each in params)

        def hazard(age: float) -> Decimal:
            after = Decimal(age) - gamma
            if after <= 0:
                return _ZERO
            return (beta * (after / alpha).ln()).exp()

        total = _ZERO
        for x, p, start, end in zip(*(each.tolist() for each in seen)):
            if x <= start:
                F = _ZERO
            elif x >= end:
                F = _ONE
            else:
                begun = _ZERO if start == -float("inf") else hazard(start)
                ended = end != float("inf")
                whole = hazard(end) - begun if ended else None
                F = _given(hazard(x) - begun, whole)
            total += (F - Decimal(p)) ** 2
        return float(total)


def squares_of_law(points: Any, law: Any) -> float:
    """The sum of squares of a law of the box of ``points``, at a side of it or
    not, by its ``h``, ``lambda`` and ``d``; no number for one with a shape of
    0 whose offset has passed the start of the pivot."""
    piece, k = law.piece, points.k
    with _digits():
        h, lam = Decimal(float(law.at[0])), Decimal(float(law.lam))
        stop, last, wide = (
            Decimal(each) for each in (piece.stop, points.last, points.wide)
        )
        far = law.at[2] == float("inf")
        off = _ZERO if far else Decimal(float(law.at[2])) * wide
        if law.at[2] == piece.far and not far:
            # (an offset that is an age, and not next to it)
            off = stop - Decimal(piece.before)
        beta = _ZERO if far else lam * (last - stop + off) / wide
        pivot = Decimal(float(points.x[k]))

        def log(age: float, since: Decimal) -> "Decimal | None":
            """Of the hazard by ``age`` over that by ``since``, over
            ``lambda`` or the shape."""
            if far:
                return (Decimal(age) - since) / wide
            after = Decimal(age) - stop + off
            return (after / (since - stop + off)).ln() if after > 0 else None

        def share(age: float, start: float) -> Decimal:
            """Of the hazard from the start to an age, but for one factor."""
            none = start == -float("inf")
            if lam == 0:
                if none or log(start, pivot) is None:
                    return _ENDLESS
                own = log(age, Decimal(start))
                return _ZERO if own is None else own
            out = _ZERO
            for each, sign in ((age, 1), (start, -1)):
                own = None if each == -float("inf") else log(each, pivot)
                if own is not None:
                    out += sign * (own * (lam if far else beta)).exp()
            return out

        own = share(points.x[k].item(), points.start[k].item())
        if not (own.is_finite() and own > 0):
            return float("nan")
        total = Decimal(points.rest)
        rows = (points.x, points.start, points.end, points.p, points.n)
        for x, start, end, p, n in zip(*(each.tolist() for each in rows)):
            part = (
                share(x, start) / own if log(x, pivot) is not None else _ZERO
            )
            whole = share(end, start) / own if end != float("inf") else None
            if part == 0:
                F = _ZERO
            elif h == 0:
                F = _ZERO if whole is None else part / whole
            elif part == _ENDLESS:
                F = _ONE
            else:
                F = _given(h * part, None if whole is None else h * whole)
            total += Decimal(n) * (F - Decimal(p)) ** 2
        return float(total)
