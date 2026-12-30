r"""Units found failed between two ages, for the cells of
:mod:`.offset_cells`, of a Weibull with an offset.

Such a unit's term is ``log(S(z1) - S(z2))`` with ``z = a + b y`` at its two
ages. It is written in ``z``, that of the later one, and ``w = b (y2 - y1)``,
which stay apart from each other however near the ages are. With ``v = e^z``,
``D = v (1 - e^-w)`` and ``u = v - D``, the cumulative hazards at the later
age, between the two and at the earlier one, it is ``-u + log(1 - e^-D)``. And
with ``p = D / (e^D - 1)``, ``P = p + D`` and ``k = 1 / (e^w - 1) = u / D``

- its slope in ``z`` is ``p - u`` and that in ``w`` is ``k P``;
- minus its second derivatives are ``u + p (P - 1)`` in ``z``, ``-k P (1 - p)``
  in both and ``k P (1 + k p)`` in ``w``.

``p`` falls from 1 to 0 with ``D``, ``P`` rises from 1 and ``k`` falls with
``w``. As the ages come together the term is ``log w`` and that of a failure.

Once the offset is past the earlier age the unit is one that was found failed
by the later one. How little changes as it passes is in :func:`passing`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import (
    Iv,
    choose,
    exp_ratio_at,
    iv_exp,
    iv_expm1,
    log1mexp,
    monotone,
)

_Array = npt.NDArray


class Pairs(NamedTuple):
    """The ages between which units were found failed, from the first known
    failure, in the data's unit, and the counts."""

    #: The earlier age, the later one and the time between them
    low: Iv
    high: Iv
    gap: Iv
    n: Iv

    @property
    def size(self) -> int:
        return int(self.n.lo.size)


class Terms(NamedTuple):
    """The slopes of the term, ``-u + log(1 - e^-D)``, and minus its second
    derivative: ``u`` times that of ``x``, the coordinate of the earlier age,
    and what ``log(1 - e^-D)`` adds by ``(z, w)``. With ``k = 1 / (e^w - 1)``
    and ``p = D / (e^D - 1)`` minus its second derivative in a direction ``(z,
    w)`` is ``p (p + D - 1) (z + k w)^2 + k (1 + k) p w^2``: a sum of squares,
    in which nothing cancels."""

    u: Iv
    p: Iv
    k: Iv
    #: ``p (p + D - 1)`` and ``k (1 + k) p``
    both: Iv
    way: Iv

    def slope(self, z: Iv, w: Iv, x: Iv) -> Iv:
        return self.p * z + (self.k * self.p) * w - self.u * x

    def bent(self, one: "tuple[Iv, Iv, Iv]", two: "tuple[Iv, Iv, Iv]") -> Iv:
        """Minus the second derivative in the directions ``(z, w, x)``."""
        z, w, x = one
        z_, w_, x_ = two
        both = (z + self.k * w) * (z_ + self.k * w_)
        return self.u * (x * x_) + self.both * both + self.way * (w * w_)

    def square(self, one: "tuple[Iv, Iv, Iv]") -> Iv:
        z, w, x = one
        both = (z + self.k * w).square()
        return self.u * x.square() + self.both * both + self.way * w.square()


def small_hazard(D: Iv) -> Iv:
    """``D / (e^D - 1)``, 1 at 0."""

    def at(w: Iv) -> Iv:
        small = w.lo < 1e-3
        # (1 - w / 2 + w^2 / 12 - w^4 / 720 + ..., whose terms fall)
        most = w.square() / 12.0
        least = most - w.square().square() / 720.0
        series = 1.0 - 0.5 * w + Iv(least.lo, most.hi)
        one = choose(small, Iv(1.0), w)
        return choose(small, series, one / iv_expm1(one))

    return monotone(at, D, False).clip(0.0, 1.0)


def large_hazard(D: Iv) -> Iv:
    """``D / (1 - e^-D)``, 1 at 0."""

    def at(w: Iv) -> Iv:
        # (the ratio has nothing to add where it is next to 1 / w)
        return exp_ratio_at(0)(Iv(np.minimum(w.lo, 700.0))).inverse()

    out = monotone(at, D).clip(low=1.0)
    far = D.hi > 700.0
    # (and it is more than ``D``)
    return Iv(np.maximum(out.lo, D.lo), np.where(far, (D + 1.0).hi, out.hi))


def _parts(z: Iv, w: Iv) -> "tuple[Iv, Iv, Iv]":
    v = iv_exp(z)
    return v, v * (-iv_expm1(-w)), v * iv_exp(-w)


def value(z: Iv, w: Iv) -> Iv:
    _, D, u = _parts(z, w)
    return log1mexp(D) - u


def terms(z: Iv, w: Iv, x: Iv) -> Terms:
    """For ``z`` at the later age, ``w`` more than at the earlier one, where
    it is ``x``."""
    v = iv_exp(z)
    u = iv_exp(x)
    D = v * (-iv_expm1(-w))
    p, P = small_hazard(D), large_hazard(D)
    k = monotone(lambda x: iv_expm1(x).inverse(), w, False).clip(low=0.0)
    return Terms(u, p, k, p * (P - 1.0).clip(low=0.0), k * (1.0 + k) * p)


def numbers(z: _Array, w: _Array) -> "tuple[_Array, ...]":
    """The term, its two slopes and minus its second derivatives, as
    numbers."""
    with np.errstate(all="ignore"):
        v = np.exp(z)
        D, u = -v * np.expm1(-w), v * np.exp(-w)
        small = D < 1e-8
        d = np.where(small, 1.0, D)
        p = np.where(small, 1.0 - 0.5 * D, d / np.expm1(d))
        P = np.where(small, 1.0 + 0.5 * D, d / -np.expm1(-d))
        k = 1.0 / np.expm1(w)
        kP = k * P
        log_chance = np.where(
            D < 0.7, np.log(-np.expm1(-D)), np.log1p(-np.exp(-D))
        )
    return (
        log_chance - u,
        p - u,
        kP,
        u + p * (P - 1.0),
        -kP * (1.0 - p),
        kP * (1.0 + k * p),
    )
