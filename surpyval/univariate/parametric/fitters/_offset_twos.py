"""Ranges for units that failed between two ages, for the floor and the ceiling
of ``_offset_floor`` (``docs/proofs/offset_bounds.rst``, Lemma 3).

Such a unit adds ``log P``, ``P = F(z + D) - F(z)``, with ``z`` the standard
value of its first age and ``D > 0`` how far that of its second is above it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.offset_cells import (
    _KINDS,
    _hull,
    _Near,
    _pick,
)
from surpyval.utils.enclosures import (
    Iv,
    intersect,
    iv_exp,
    iv_expm1,
    iv_log1p,
    log1mexp,
    log_expit,
    log_ndtr,
)

Array = npt.NDArray


def log_p(name: str, z: Iv, D: Iv) -> Iv:
    """``log P`` at numbers, each a range as narrow as rounding has it."""
    if name == "smallest":
        w = iv_exp(z)
        return -w + log1mexp(w * iv_expm1(D))
    if name == "logistic":
        return log_expit(z + D) + log_expit(-z) + log1mexp(D)
    # (from the tail that is nearer, where the digits are)
    end = z + D
    left = z.mid + end.mid <= 0
    top = log_ndtr(_pick(left, end, -z))
    out: Iv = top + log1mexp(top - log_ndtr(_pick(left, z, -end)))
    return out


class Terms(NamedTuple):
    """The slopes of ``log P`` in ``z`` and in ``D``, and minus its second
    ones, over ranges of both."""

    e: Iv
    p: Iv
    zz: Iv
    zD: Iv
    DD: Iv

    def first(self, a: Any) -> Iv:
        """The slope of ``log P`` along ``a``."""
        return self.e * a[0] + self.p * a[1]

    def bend(self, a: Any, b: Any) -> Iv:
        """Minus its second derivative along ``a`` and ``b``."""
        across = a[0] * b[1] + a[1] * b[0]
        return (
            self.zz * (a[0] * b[0])
            + self.zD * across
            + self.DD * (a[1] * b[1])
        )

    def twice(self, a: Any) -> Iv:
        """``bend(a, a)``, which is 0 or more."""
        out = (
            self.zz * a[0].square()
            + 2.0 * self.zD * (a[0] * a[1])
            + self.DD * a[1].square()
        )
        return out.clip(low=0.0)


def terms(name: str, z: Iv, D: Iv) -> Terms:
    """The slopes over ranges (Lemma 3: each is at its ends at the ranges'
    corners)."""
    law = _KINDS[name][0]

    def ends(z: Array, D: Array) -> "tuple[Iv, Iv]":
        """The density at the two ends over ``P``, at numbers."""
        at, wide = Iv(z), Iv(D)
        log = log_p(name, at, wide)
        return (
            iv_exp(law.value(at) - log),
            iv_exp(law.value(at + wide) - log),
        )

    z_lo, z_hi = np.broadcast_to(z.lo, D.shape), np.broadcast_to(z.hi, D.shape)
    D_lo, D_hi = np.broadcast_to(D.lo, z.shape), np.broadcast_to(D.hi, z.shape)
    low, high = ends(z_lo, D_lo), ends(z_hi, D_hi)
    p_1 = Iv(ends(z_lo, D_hi)[0].lo, ends(z_hi, D_lo)[0].hi)
    p_2 = Iv(high[1].lo, low[1].hi)
    # The mean of the score between the two
    top, bottom = law.first(z), law.first(z + D)
    e = Iv((high[1] - high[0]).lo, (low[1] - low[0]).hi)
    e = intersect(e, Iv(bottom.lo, top.hi))
    u = law.bend(Iv(z.lo, (z + D).hi)).clip(low=0.0)
    fall = intersect((top - bottom).clip(low=0.0), u * D)
    over = intersect((e - bottom).clip(low=0.0), Iv(0.0 * fall.hi, fall.hi))
    zz = intersect(
        (e * over + p_1 * fall).clip(low=0.0),
        Iv(np.maximum((Iv(u.lo) - 0.25 * fall.square()).lo, 0.0), u.hi),
    )
    return Terms(e, p_2, zz, p_2 * over, (p_2 * (p_2 - bottom)).clip(low=0.0))


class Twos(NamedTuple):
    """The units: the first age from the first failure, how far the second is
    after it, and how many."""

    name: str
    d: Iv
    wide: Iv
    n: Iv

    def there(self, chart: Any, low: Array, high: Array) -> Array:
        """The cells on which every first age is after the offset."""
        out: Array = np.all(chart.reached(self.d, low, high)[0], axis=1)
        return out

    def ages(self, chart: Any, low: Array, high: Array) -> Any:
        """The first age's coordinate."""
        return chart.ages(self.d, low, high)

    def apart(
        self, chart: Any, low: Array, high: Array
    ) -> "tuple[Iv, Iv, Iv]":
        """How far the second age's coordinate is above the first's, and its
        first two derivatives."""
        d, wide = self.d, self.wide
        ahead = chart.reached(d, low, high)[0]
        if chart is _Near:

            def at(q: Array) -> "tuple[Iv, Iv, Iv]":
                v = iv_exp(Iv(-q[:, None]))
                w = _pick(ahead, d + v, Iv(1.0))
                w_2 = w + wide
                return iv_log1p(wide / w), v / w, v / w_2

            y, r, r_2 = (_hull(a, b) for a, b in zip(at(low), at(high)))
            ends = [
                wide / _pick(ahead, d + iv_exp(Iv(-q[:, None])) + wide, wide)
                for q in (low, high)
            ]
            one = r * _hull(*ends)
            return y, one, -one * (1.0 - r - r_2)
        first, second = (chart.ages(v, low, high) for v in (d, d + wide))
        # (each is also the width times a mean over the ages between)
        s, all_ = Iv(low[:, None], high[:, None]), Iv(d.lo, (d + wide).hi)
        w = _pick(ahead, 1.0 + s * all_, Iv(1.0))
        i = w.clip(low=1e-300).inverse()
        means = (i, -all_ * i.square(), 2.0 * all_.square() * i.square() * i)
        return tuple(
            intersect(b - a, wide * m) for a, b, m in zip(first, second, means)
        )

    def total(self, v: Iv) -> Iv:
        return (v * self.n).sum()
