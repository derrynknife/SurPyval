r"""The curve through which a proportional hazards or odds model reads an
age, and bounds on its bends over a range.

With a baseline of a position and a spread, ``v = a + b y`` (``y`` the age
or its log) has a known law ``G``. The model reads the age through

.. math::
    \psi(v) = \log(-\log(1 - G(v))) \quad\text{or}\quad
    \psi(v) = \log\frac{G(v)}{1 - G(v)}

for proportional hazards and odds. The linear predictor adds to it, and the
sum has a smallest extreme value or a logistic law. An exact failure also
adds ``lam(v) = log psi'(v)``.

:meth:`Curve.at` works out ``psi``, ``psi'``, ``lam`` and ``lam'``.
:meth:`Curve.bends` bounds the second derivatives of ``psi`` and ``lam``
over ranges of ``v``, from a table over ``|v| <= REACH``: a cell's bound is
the larger value at its two ends and ``STEP ** 2 / 8`` times a bound on the
fourth derivative of ``psi``, or of ``lam``, in it. Beyond the table nothing
is said (infinite).

Far out ``psi`` has a simple form. ``v psi'(v)`` is one of

- ``-+v**2``, ``v`` or ``v exp(|v|)``, by the side (:attr:`Curve.sides`), or
- 0,

and a number in a known range, and ``v lam'(v)`` is at most a known number,
or ``|v|``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

_Array = npt.NDArray

#: How far the table goes, and the width of its cells.
REACH = 64.0
STEP = 1.0 / 32.0

#: From how far out on a steep side ``lam''`` is below 1e-12.
_STRAIGHT = 4.0


def _sev_log_cdf(v: _Array) -> _Array:
    w = np.exp(np.minimum(v, 700.0))
    small = w < 1e-5
    return np.where(
        small,
        v - w / 2.0 + w * w / 24.0,
        np.log(-np.expm1(-np.where(small, 1.0, w))),
    )


class _Law(NamedTuple):
    """A standard law, by functions that keep their digits far out."""

    log_G: Callable[[_Array], _Array]
    #: The logs of ``g / G`` and of ``g / S``.
    log_down: Callable[[_Array], _Array]
    log_up: Callable[[_Array], _Array]
    #: With ``rho`` the slope of ``log g``: ``rho - g / G``, which is below
    #: 0, and ``rho + g / S``, which is above it.
    less: Callable[[_Array], _Array]
    more: Callable[[_Array], _Array]
    rho_slope: Callable[[_Array], _Array]


def _normal_log_ratio(v: _Array) -> _Array:
    """The log of the normal's ``g / G``."""
    return -np.log(special.erfcx(-v / np.sqrt(2.0))) - _HALF_LOG


#: ``log(pi / 2) / 2``.
_HALF_LOG = 0.5 * float(np.log(0.5 * np.pi))


def _normal_less(v: _Array) -> _Array:
    """``-v - g / G`` of the normal: below -30 by its series, in which each
    term is more than what is left out after it."""
    far = v < -30.0
    t = 1.0 / np.where(far, v, -30.0)
    series = t - 2.0 * t**3 + 10.0 * t**5 - 74.0 * t**7 + 706.0 * t**9
    return np.where(far, series, -v - np.exp(_normal_log_ratio(v)))


def _sev_log_ratio(v: _Array) -> _Array:
    """The log of ``w / (exp(w) - 1)``, ``w = exp(v)``: the smallest extreme
    value's ``g / G``."""
    w = np.exp(np.minimum(v, 700.0))
    small = w < 1e-4
    safe = np.where(small, 1.0, w)
    # (log(e^w - 1) = w + log(1 - e^-w))
    log = np.log(safe) - safe - np.log(-np.expm1(-safe))
    return np.where(small, -0.5 * w - w * w / 24.0, log)


def _sev_less(v: _Array) -> _Array:
    """``1 - w - w / (exp(w) - 1)``."""
    w = np.exp(np.minimum(v, 700.0))
    small = w < 1e-3
    series = -0.5 * w - w * w / 12.0 + w**4 / 720.0
    return np.where(small, series, 1.0 - w - np.exp(_sev_log_ratio(v)))


_LAWS = {
    "normal": _Law(
        special.log_ndtr,
        _normal_log_ratio,
        lambda v: _normal_log_ratio(-v),
        _normal_less,
        lambda v: -_normal_less(-v),
        lambda v: -np.ones_like(v),
    ),
    "logistic": _Law(
        special.log_expit,
        lambda v: special.log_expit(-v),
        special.log_expit,
        lambda v: -special.expit(v),
        lambda v: special.expit(-v),
        lambda v: -2.0 * special.expit(v) * special.expit(-v),
    ),
    "smallest": _Law(
        _sev_log_cdf,
        _sev_log_ratio,
        lambda v: v,
        _sev_less,
        lambda v: np.ones_like(v),
        lambda v: -np.exp(v),
    ),
    "largest": _Law(
        lambda v: -np.exp(-v),
        lambda v: -v,
        lambda v: _sev_log_ratio(-v),
        lambda v: -np.ones_like(v),
        lambda v: -_sev_less(-v),
        lambda v: -np.exp(-v),
    ),
}
#: Each law's mirror image.
_MIRROR = {
    "normal": "normal",
    "logistic": "logistic",
    "smallest": "largest",
    "largest": "smallest",
}


class Side(NamedTuple):
    """How ``v psi'(v)`` and ``v lam'(v)`` go on one side of 0."""

    #: ``v psi'(v)``, in size, is ``|v| ** power``, times ``exp(|v|)`` where
    #: ``steep``; or nothing (a power of 0), and a number from ``low`` to
    #: ``high``.
    power: int
    steep: bool
    low: float
    high: float
    #: ``v lam'(v)`` is at most this, or at most ``|v|`` where ``steep``.
    most: float


#: By the link and the law: how it is below 0 and above. The numbers are
#: rounded outwards.
_SIDES = {
    ("hazard", "normal"): (
        Side(2, False, -1.0, 0.0, 1.0),
        Side(0, False, 0.0, 2.0, 0.0),
    ),
    ("hazard", "logistic"): (
        Side(1, False, 0.0, 0.15, 0.14),
        Side(0, False, 0.0, 1.0, 0.0),
    ),
    ("hazard", "largest"): (
        Side(1, True, -0.12, 0.0, 0.0),
        Side(0, False, 0.0, 1.0, 0.0),
    ),
    ("odds", "normal"): (
        Side(2, False, -1.0, 0.0, 1.0),
        Side(2, False, 0.0, 1.0, 1.0),
    ),
    ("odds", "smallest"): (
        Side(1, False, -0.2, 0.0, 0.0),
        Side(1, True, 0.0, 0.25, 0.0),
    ),
    ("odds", "largest"): (
        Side(1, True, -0.25, 0.0, 0.0),
        Side(1, False, 0.0, 0.2, 0.0),
    ),
}

#: By the link and the law: a bound on the fourth derivative of ``psi``, in
#: size, as ``(number, times)``: the number, and on a steep side ``times``
#: ``exp(|v|)`` more; and one on that of ``lam``.
_FOURTH = {
    ("hazard", "normal"): ((0.25, 0.0), 0.25),
    ("hazard", "logistic"): ((0.25, 0.0), 0.25),
    ("hazard", "largest"): ((1.25, 2.5), 4.0),
    ("odds", "normal"): ((0.5, 0.0), 1.0),
    ("odds", "smallest"): ((1.25, 2.5), 4.0),
    ("odds", "largest"): ((1.25, 2.5), 4.0),
}


class Values(NamedTuple):
    """``psi``, its slope, the log of that and its slope."""

    psi: _Array
    slope: _Array
    lam: _Array
    lam_slope: _Array


class Curve:
    """``psi`` of a ``link`` (``"hazard"`` or ``"odds"``) and a ``law``."""

    def __init__(self, link: str, law: str) -> None:
        self.link, self.law_name, self.law = link, law, _LAWS[law]
        self.mirror = _LAWS[_MIRROR[law]]
        self.sides = _SIDES[link, law]
        grid = np.arange(-REACH, REACH + STEP / 2.0, STEP)
        with np.errstate(all="ignore"):
            bend, lam_bend = self._second(grid)
            for side, steep in zip((grid < 0, grid > 0), self.sides):
                # Where the slope is ``exp(|v|)`` but for a part that has
                # gone, ``lam`` is a straight line, and what is worked out
                # here is rounding
                gone = side & steep.steep & (np.abs(grid) > _STRAIGHT)
                lam_bend = np.where(gone, 0.0, lam_bend)
        (number, times), lam_number = _FOURTH[link, law]
        below, above = self.sides
        on_steep = np.where(grid <= 0, below.steep, above.steep)
        grows = np.where(on_steep, np.exp(np.abs(grid)), 0.0)
        fourth = 0.125 * STEP**2 * (number + times * grows)
        lam_fourth = np.full(grid.size, 0.125 * STEP**2 * lam_number)
        self._most = _ranges(bend, fourth)
        self._least = _ranges(-bend, fourth)
        self._lam_most = _ranges(lam_bend, lam_fourth)

    def psi_and_lam(self, v: _Array) -> tuple[_Array, _Array]:
        """``psi`` and ``lam`` at ``v``."""
        log_G, log_S = self.law.log_G(v), self.mirror.log_G(-v)
        log_down, log_up = self.law.log_down(v), self.law.log_up(v)
        if self.link == "odds":
            # g / (G S), by the one of the two that is not next to 0
            lam = np.where(v < 0, log_down - log_S, log_up - log_G)
            return log_G - log_S, lam
        G = np.exp(log_G)
        small = G < 1e-3
        # -log(1 - G) by its series, as 1 - G has lost the digits of G
        G = np.where(small, G, 0.0)
        more = np.log1p(G * (0.5 + G * (1 / 3 + G * (0.25 + G / 5))))
        log = np.log(np.where(small, 1.0, -log_S))
        psi = np.where(small, log_G + more, log)
        lam = np.where(small, log_down - more, log_up - log)
        # (g / S is g / G times G / S)
        return psi, np.where(small, lam - log_S, lam)

    def at(self, v: _Array) -> Values:
        """The curve at ``v``."""
        psi, lam = self.psi_and_lam(v)
        slope, below = np.exp(lam), v < 0
        up, less = np.exp(self.law.log_up(v)), self.law.less(v)
        if self.link == "odds":
            down = np.exp(self.law.log_down(v))
            lam_slope = np.where(below, less + up, self.law.more(v) - down)
        else:
            log_down = self.law.log_down(v)
            over = np.exp(log_down) * np.expm1(lam - log_down)
            lam_slope = np.where(
                below, less + up - over, self.law.more(v) - slope
            )
        return Values(psi, slope, lam, lam_slope)

    def _second(self, v: _Array) -> tuple[_Array, _Array]:
        """The second derivatives of ``psi`` and ``lam``."""
        at, law = self.at(v), self.law
        bend = law.rho_slope(v) + np.exp(law.log_up(v)) * law.more(v)
        if self.link == "odds":
            bend = bend - np.exp(law.log_down(v)) * law.less(v)
        else:
            bend = bend - at.slope * at.lam_slope
        return at.slope * at.lam_slope, bend

    def turns(self, low: _Array, high: _Array) -> tuple[_Array, _Array]:
        """The most that the third and the fourth derivative of ``psi`` can be
        in size over each range from ``low`` to ``high``: the third moves from
        what it is at an end by no more than the fourth allows."""
        number, times = _FOURTH[self.link, self.law_name][0]
        below, above = self.sides
        fourth = np.full(low.shape, number)
        for side, far in ((below, -low), (above, high)):
            if side.steep:
                fourth = fourth + times * np.exp(np.maximum(far, 0.0))
        third = [
            np.abs(at.slope * (at.lam_slope**2 + self._second(v)[1]))
            for v, at in ((v, self.at(v)) for v in (low, high))
        ]
        return np.minimum(*third) + fourth * (high - low), fourth

    def bends(
        self, low: _Array, high: _Array
    ) -> tuple[_Array, _Array, _Array]:
        """The most of ``psi''``, of ``-psi''`` and of ``lam''`` over each
        range from ``low`` to ``high``."""
        size = self._most.shape[1]
        first = np.floor((low + REACH) / STEP)
        last = np.floor((high + REACH) / STEP)
        out = ~((first >= 0) & (last < size))
        i = np.where(out, 0, first).astype(np.int64)
        j = np.where(out, 0, last).astype(np.int64)
        k = np.frexp((j - i + 1).astype(float))[1] - 1
        other = j - (1 << k) + 1
        found = (
            np.maximum(table[k, i], table[k, other])
            for table in (self._most, self._least, self._lam_most)
        )
        most, least, lam_most = (np.where(out, np.inf, f) for f in found)
        return most, least, lam_most


def _ranges(values: _Array, more: _Array) -> _Array:
    """The most over ``2 ** k`` cells from the ``i``-th on, at ``[k, i]``,
    of a function with these ``values`` at the ends of the cells and at most
    ``more`` above the larger of them within."""
    values = values + 1e-12 * (1.0 + np.abs(values))
    cell = np.maximum(values[:-1], values[1:])
    out = [cell + np.maximum(more[:-1], more[1:])]
    width = 1
    while 2 * width <= cell.size:
        last = out[-1]
        out.append(
            np.concatenate(
                [np.maximum(last[:-width], last[width:]), last[-width:]]
            )
        )
        width *= 2
    return np.array(out)


@functools.lru_cache(maxsize=None)
def curve_of(link: str, law: str) -> Curve:
    """The :class:`Curve` of a link and a law, worked out once."""
    return Curve(link, law)
