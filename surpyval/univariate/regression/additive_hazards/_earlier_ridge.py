r"""More data on which an additive hazards likelihood rises without limit: the
baseline gathers at an age before some of the failures, and the coefficients
cancel it at those (:mod:`._ridge` has it gather at the last failure).

For failures at known times above 0 and units still running, watched from 0.
Take an age ``A`` at which a unit was seen, and call the units seen after it
*late*. Two things are asked of the coefficients:

1. For each late age ``r`` a direction ``u`` with ``u'Z = -1`` at the units
   seen at ``r`` and ``u'Z = 0`` at every other unit.
2. A direction ``d`` with ``d'Z >= 0`` at every unit. A unit with ``d'Z > 0``
   is *helped*.

Let the baseline gather at ``A``: its cumulative hazard there, ``H_0(A)``,
stays put, those before ``A`` fall to 0, and those after grow without end. Take
the coefficients ``d`` and, for each late age, ``u H_0(r) / r``.

- A late unit has the cumulative hazard ``r d'Z``: what the baseline adds is
  taken away. Its hazard is ``(r h_0(r) / H_0(r) - 1) H_0(r) / r + d'Z``, which
  grows without end (as in :mod:`._ridge`, for ages below ``reach`` times
  ``A``). So a late failure gains without end, and a late unit still running
  has a chance that stays put.
- Any other unit has the baseline and ``d`` alone. A failure at ``A`` gains
  without end, as the hazard there does. A helped failure before ``A`` keeps a
  hazard of at least ``d'Z``. All keep a finite cumulative hazard.
- A failure before ``A`` that is not helped has the hazard ``h_0``, which falls
  to 0, and loses.

If every failure before ``A`` is helped, and some failure is late or at ``A``,
the log-likelihood rises without limit. (With no late age this is
:mod:`._ridge`'s.)

For a Weibull, a Gumbel and a Gompertz the losses can be paid. With the shape
``b`` of a Weibull growing at ``alpha = A``, ``log h_0(x)`` is ``b log(x / A)``
and the log of ``b / x``, and so is the log of the hazard of a late failure but
for ``(b - 1) / r``. So the log-likelihood is ``b`` times

.. math::
    \sum_{late} n \log(r / A) - \sum_{not\ helped} n \log(A / x)

and the log of ``b`` for each of those failures, and a number that has a limit.
It rises without limit if the sum is 0 or more. For the other two, one over the
scale, or the shape, takes the place of ``b``, and the ages that of their logs.

It is a proof, so the directions and the sum are worked out in exact
arithmetic, of the numbers as they were written
(``no_maximum_proof``). The conditions are enough, and not needed.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum_proof import (
    Model,
    add_to,
    exactly,
    prove,
    rows_of,
    sign_of,
    solve_exactly,
)

from .._prediction import baseline_kind
from ._ridge import RIDGE_PATHS, Ridge, _lifts, _signs, looked_at_0

#: The baselines whose losses can be paid, and whether by the logs of the ages.
_PAID = {"Weibull": True, "Gumbel": False, "Gompertz": False}


def helped(Z: npt.NDArray) -> npt.NDArray:
    """Which rows a direction ``d`` with ``d'Z >= 0`` at every row makes more
    than 0, as many as are found: each step's direction is above 0 at some of
    those left, and a large enough multiple of the steps before it makes up for
    what it does to theirs."""
    left = np.arange(len(Z))
    while left.size:
        some = Z[left]
        moved = np.any(some != 0, axis=0)
        if not moved.any():
            break
        ones = np.ones(len(some))
        rows = rows_of(0.0 * ones, ones, some[:, moved])
        # (units found failed: none may move down, which is tried exactly)
        proof = prove(rows, Model(False, spread=False))
        if proof.along is None:
            break
        by = some[:, moved] @ proof.along[2:]
        # (far beyond what rounding can do to it: less is not counted)
        out = by > 1e-6 * float(np.max(np.abs(by)))
        if not out.any():
            break
        left = left[~out]
    found = np.ones(len(Z), dtype=bool)
    found[left] = False
    return found


def _cancelled(x: npt.NDArray, Z: npt.NDArray, late: npt.NDArray) -> bool:
    """Whether each of the ages ``late`` has its direction, exactly."""
    rows = np.unique(np.column_stack([x, Z]), axis=0)
    A = [[exactly(v) for v in row[1:]] for row in rows.tolist()]
    free = [Fraction(0)] * Z.shape[1]
    for r in late:
        want: list = [
            {None: Fraction(-1)} if age == r else {} for age in rows[:, 0]
        ]
        if solve_exactly(A, want, free) is None:
            return False
    return True


#: How far from 0 (and from -1) what a direction does to a row has to be, if it
#: is not that exactly.
_CLEAR = 1e-6


def _exact_lifts(
    data: Any, start: float, ridge: Ridge, free: "list[int]"
) -> "tuple[tuple[float, npt.NDArray], ...] | None":
    """The directions that cancel the baseline at each age after the last
    failure at which a unit was seen alive, worked out in fractions and tried
    on every row (condition 1 of Theorem A11); ``None`` where one has none, or
    what it does at an age by which a unit had failed is not allowed."""
    if not ridge.lifts:
        return ()

    def rows(*parts: tuple) -> list:
        return [
            (float(x), [exactly(float(v)) for v in z])
            for xs, Zs in parts
            if np.size(xs)
            for x, z in zip(np.ravel(xs), np.asarray(Zs)[:, free])
            if np.isfinite(x) and x != 0
        ]

    alive = rows(
        (data.x_o, data.Z_o),
        (data.x_r, data.Z_r),
        (data.x_il, data.Z_i),
        (data.x_tl, data.Z_t),
    )
    dead = rows((data.x_l, data.Z_l), (data.x_ir, data.Z_i))
    dead += rows((data.x_tr, data.Z_t))
    # (nor may a direction take from a hazard at 0, before every ``r``)
    dead += [
        (0.0, [exactly(float(v)) for v in z])
        for z in looked_at_0(data, start)[:, free]
    ]
    alive = list({(x, *z): (x, z) for x, z in alive}.values())
    out, taken = [], [Fraction(0)] * len(dead)
    for r in sorted({x for x, _ in alive if x > ridge.x_star}):
        want: list = [{None: Fraction(-1)} if x == r else {} for x, _ in alive]
        u = solve_exactly(
            [z for _, z in alive], want, [Fraction(0)] * len(free)
        )
        if u is None:
            return None
        by = [float(v.get(None, 0)) for v in u]

        def near(z: list, does: Any) -> bool:
            # (the sums in doubles that :func:`_signs` sorts the rows by)
            got = sum(float(a) * v for a, v in zip(z, by))
            return abs(got - float(does)) < 1e-10

        if not all(near(z, -1 if x == r else 0) for x, z in alive):
            return None
        for k, (b, z) in enumerate(dead):
            does = sum(
                (a * v.get(None, Fraction(0)) for a, v in zip(z, u)),
                Fraction(0),
            )
            if any(0 < abs(does + one) < _CLEAR for one in (0, 1)):
                return None
            if not near(z, does):
                return None
            if does < 0:
                taken[k] -= does
                if b < r or not b < ridge.path.reach * ridge.x_star:
                    return None
        every = np.zeros(np.shape(data.Z)[1])
        every[free] = by
        out.append((r, every))
    return tuple(out) if all(share <= 1 for share in taken) else None


def gathers_last(
    data: Any, start: float, ridge: Ridge, free: "list[int]"
) -> bool:
    """Whether the ridge that :mod:`._ridge` found, by its sums in doubles, is
    one in exact arithmetic too: the coefficients at ``free``, with none other
    than 0 held, give each row that needs one a hazard above 0 and take from
    none, and cancel the baseline at each later age. ``False`` where that is
    not shown, and with an age below 0, of which the theorem is not."""
    ages = [data.x_o, data.x_r, data.x_l, data.x_il, data.x_ir]
    ages += [data.x_tl, data.x_tr]
    if ridge.x_star <= 0 or any(
        np.any(np.isfinite(x) & (x < 0))
        for x in (np.asarray(age, dtype=float) for age in ages)
    ):
        return False
    lifts = _exact_lifts(data, start, ridge, free)
    if lifts is None:
        return False
    positive, signed = _signs(data, ridge.x_star, start, lifts)
    if not len(positive):
        return True
    rows = np.vstack([positive, signed]).astype(float)[:, free]
    each, of = np.unique(rows, axis=0, return_inverse=True)
    return bool(np.all(helped(each)[of.reshape(-1)[: len(positive)]]))


def _pays(
    kind: str,
    x: npt.NDArray,
    n: npt.NDArray,
    gains: npt.NDArray,
    loses: npt.NDArray,
    A: float,
) -> bool:
    """Whether the failures ``gains`` gain at least what ``loses`` lose."""
    if kind not in _PAID:
        return False
    total: dict = {}
    for age, count in zip(
        x[gains | loses].tolist(), n[gains | loses].tolist()
    ):
        times = exactly(count)
        if _PAID[kind]:
            add_to(total, {exactly(age): Fraction(1)}, times)
            add_to(total, {exactly(A): Fraction(1)}, -times)
        else:
            add_to(total, {None: exactly(age) - exactly(A)}, times)
    sign = sign_of(total)
    return sign is not None and sign >= 0


def rises_earlier(
    fitter: Any, data: Any, params: npt.ArrayLike, held: "set[int]"
) -> "float | None":
    """The age ``A`` of the module's words, where there is one; ``None`` where
    none is found. ``held`` are the places in ``params`` of the parameters
    that are not searched."""
    kind = baseline_kind(fitter.dist)
    path, k = RIDGE_PATHS.get(kind), int(fitter.k_dist)
    params = np.asarray(params, dtype=float)
    if (
        path is None
        or any(i in held for i in range(k))
        or any(params[i] != 0 and params[i] == params[i] for i in held)
    ):
        return None
    n = np.asarray(data._likelihood_counts(), dtype=float)
    kept = n > 0
    c = np.asarray(data.c)[kept]
    t = np.asarray(data.t, dtype=float)[kept]
    free = [j for j in range(params.size - k) if j + k not in held]
    if (
        not free
        or not np.all(np.isin(c, (0, 1)))
        or not np.any(c == 0)
        or np.any(np.isfinite(t) & (t != fitter.dist.support[0]))
    ):
        return None
    x = np.asarray(data.x, dtype=float)
    x = (x[:, 0] if x.ndim == 2 else x)[kept]
    if not np.all((x > 0) & np.isfinite(x)):
        return None
    failed, n = c == 0, n[kept]
    Z = np.asarray(data.Z, dtype=float)[kept][:, free]
    ages = np.unique(x)
    # (each late age needs a direction that no other's makes up)
    for A in ages[::-1][1 : len(free) + 1]:
        late = ages[ages > A]
        if not np.any(failed & (x > A)):
            # (that is the other module's)
            continue
        if _lifts(data, float(A), path.reach, free) is None:
            # (in doubles: worth no more thought)
            continue
        if not _cancelled(x, Z, late):
            continue
        before = failed & (x < A) & ~helped(Z)
        gains = failed & (x > A)
        if not before.any() or _pays(kind, x, n, gains, before, float(A)):
            return float(A)
    return None
