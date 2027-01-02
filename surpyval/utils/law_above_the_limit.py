r"""One law above the limit: the log-likelihood of a regression on units seen
through windows, a little inside the flat law that ``k`` gives.

:mod:`~surpyval.utils.windowed_maximum_proof` finds the best flat law by a
climb. The likelihood of every flat law is at most the value where the climb
ended and what a step from there still promises. So one law with a higher
likelihood proves that the way to the flat laws is no way out, wherever the
top is exactly. That law is looked for at the same ``k``, with a small ``b``
(``b^2`` for a LogNormal), and its likelihood is worked out here in full.

With ``y`` on [0, 1] and :math:`\eta = x'k`:

- a Weibull's or a Gumbel's hazard in ``y`` is :math:`e^{\eta + b y}`;
- a LogNormal's or a Normal's density goes as
  :math:`e^{-\eta y - q y^2 / 2}`, ``q`` for :math:`b^2`, and with
  :math:`z = (\eta + q y) / \sqrt q` its hazard is :math:`\sqrt q\, h(z)`.

Differences of logs of chances far out are taken through ``erfcx``, which
holds what is left when the exponentials are divided out.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, log_ndtr

Array = npt.NDArray

#: What rounding can add to a log-likelihood, as a share of its terms. (Beside
#: 700 digits a unit's was off by 3e-13 at the most, of some 6,000.)
_ROUNDED = 1e-12
#: Each ``b`` tried is so much smaller than the last, from 1 on; and how many.
_SMALLER, _TRIED = 4.0, 24
_ROOT = float(np.sqrt(2.0))
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(40)


def _log_certain(x: Array) -> Array:
    """:math:`\\log(1 - e^{-x})`, for ``x`` above 0."""
    return np.where(x < 0.7, np.log(-np.expm1(-x)), np.log1p(-np.exp(-x)))


def _rising(seen: Any, eta: Array, b: float) -> tuple[Array, Array]:
    """What each unit adds under a Weibull or a Gumbel, and the size of the
    terms of that."""

    def ran(low: Array, high: Array) -> Array:
        """The integral of :math:`e^{b y}` from ``low`` to ``high``."""
        known = np.isfinite(low)
        width = high - np.where(known, low, high)
        some = np.exp(b * (high - width)) * np.expm1(b * width) / b
        return np.where(known, some, np.exp(b * high) / b)

    rate, s = np.exp(eta), np.where(seen.lived, seen.s, 0.0)
    lived = np.where(seen.lived, rate * ran(seen.l, s), 0.0)
    start = np.where(seen.exact, eta + b * s, 0.0)
    ranges = seen.failed & ~seen.exact
    e = np.where(ranges, seen.e, 0.0)
    x = np.where(ranges, rate * ran(seen.s, e), 1.0)
    found = np.where(ranges, _log_certain(x), 0.0)
    size = np.abs(eta) * seen.exact + lived + np.abs(found) + 1.0
    return start - lived + found, size


def _log_left(z: Array) -> tuple[Array, Array]:
    """The log of the chance to be beyond ``z``, as ``part - square``: the
    second is :math:`z^2/2` where ``z`` is above 0, and 0 else."""
    up = z > 0
    far = np.log(0.5 * erfcx(np.where(up, z, 0.0) / _ROOT))
    return np.where(up, far, log_ndtr(-np.where(up, 0.0, z))), up


def _between(eta: Array, q: float, low: Array, high: Array) -> Array:
    """The log of the chance to outlast ``high`` of a unit alive at ``low``."""
    root = np.sqrt(q)
    known = np.isfinite(low)
    a = np.where(known, low, 0.0)
    z0, z1 = eta / root + root * a, eta / root + root * high
    (p0, up0), (p1, up1) = _log_left(z0), _log_left(z1)
    both = up0 & up1
    # (z1^2 - z0^2) / 2, without a difference of two large numbers
    apart = (high - a) * (eta + 0.5 * q * (high + a))
    fall = np.where(both, apart, 0.5 * z1**2 * up1 - 0.5 * z0**2 * up0)
    return np.where(known, p1 - p0 - fall, p1 - 0.5 * z1**2 * up1)


def _over(eta: Array, q: float, low: Array, high: Array) -> Array:
    """The hazard of a unit from ``low`` to ``high``, both known. Over a short
    range it is far below the logs that :func:`_between` takes the difference
    of, and all of it would be rounding: it is integrated there."""
    root, half = np.sqrt(q), 0.5 * (high - low)
    v = low[:, None] + half[:, None] * (1.0 + _NODES)
    z = eta[:, None] / root + root * v
    hazard = root * np.sqrt(2 / np.pi) / erfcx(z / _ROOT)
    short = root * (high - low) < 1.0
    return np.where(short, half * (hazard @ _WEIGHTS), -np.inf)


def _gathered(seen: Any, eta: Array, q: float) -> tuple[Array, Array]:
    """What each unit adds under a LogNormal or a Normal in windows that do
    not end, and the size of the terms of that."""
    root = np.sqrt(q)
    s = np.where(seen.lived, seen.s, 0.0)
    lived = np.where(seen.lived, _between(eta, q, seen.l, s), 0.0)
    z = eta / root + root * s
    # the hazard at an exact failure; below 0 by the density and the chance
    above = 0.5 * np.log(q) + 0.5 * np.log(2 / np.pi)
    above = above - np.log(erfcx(np.maximum(z, 0.0) / _ROOT))
    below = 0.5 * np.log(q / (2 * np.pi)) - 0.5 * z**2 - log_ndtr(-z)
    hazard = np.where(z > 0, above, below)
    start = np.where(seen.exact, hazard, 0.0)
    ranges = seen.failed & ~seen.exact
    e = np.where(ranges, seen.e, 0.0)
    fall = np.where(ranges, -_between(eta, q, seen.s, e), 1.0)
    known = ranges & np.isfinite(seen.s)
    over = _over(eta, q, np.where(known, seen.s, 0.0), np.where(known, e, 0))
    fall = np.where(known & np.isfinite(over), over, fall)
    found = np.where(ranges, _log_certain(fall), 0.0)
    size = np.abs(start) + np.abs(lived) + np.abs(found) + 1.0
    return start + lived + found, size


def _in_windows(seen: Any, eta: Array, q: float) -> tuple[Array, Array]:
    """What an exact failure adds under a LogNormal or a Normal in a window
    open at one end at the most, and the size of the terms of that."""
    s, low, high = seen.s, seen.l, seen.r
    left, right = np.isfinite(low), np.isfinite(high)
    a, b = np.where(left, low, 0.0), np.where(right, high, 0.0)
    width = np.where(left & right, b - a, 1.0)
    root = np.sqrt(q)
    # the end from which the density falls
    falls = np.where(left & right, eta + 0.5 * q * (a + b) > 0, left)
    top, other = np.where(falls, a, b), np.where(falls, b, a)
    sign = np.where(falls, 1.0, -1.0)
    z0 = sign * (eta / root + root * top)
    z1 = sign * (eta / root + root * other)
    drop = np.where(left & right, width * np.abs(eta + 0.5 * q * (a + b)), 0)
    # the integral of the density over that at ``top``
    far = erfcx(z0 / _ROOT) - np.where(
        left & right, np.exp(-drop) * erfcx(z1 / _ROOT), 0.0
    )
    far = np.where(z0 > 0, np.sqrt(np.pi / (2 * q)) * far, np.nan)
    v = 0.5 * width[:, None] * (1.0 + _NODES)
    at = eta + q * top
    inside = np.exp(-(sign * at)[:, None] * v - 0.5 * q * v**2) @ _WEIGHTS
    near = left & right & (drop <= 30.0)
    whole = np.log(np.where(near, 0.5 * width * inside, far))
    gone = (s - top) * (eta + 0.5 * q * (s + top))
    return -gone - whole, np.abs(gone) + np.abs(whole) + 1.0


def law_above(seen: Any, link: str, k: Array, ceiling: float) -> bool:
    """Whether a law with the ``k`` of a flat one is found whose
    log-likelihood is above ``ceiling`` by more than rounding.

    Examples
    --------
    Failures long after their entry, for which a rising hazard is better than
    the best flat one, of the rate 5 / 3 and the value ``2 log(5/3) - 2``:

    >>> import numpy as np
    >>> from surpyval.utils.law_above_the_limit import law_above
    >>> from surpyval.utils.windowed_maximum_proof import Seen
    >>> s, none = np.array([0.5, 0.7]), np.full(2, np.inf)
    >>> seen = Seen(s, s, np.zeros(2), none, np.ones((2, 1)), np.ones(2),
    ...             1e-10, 0.0)
    >>> flat = 2 * np.log(5 / 3) - 2
    >>> law_above(seen, "cloglog", np.log([5 / 3]), flat)
    True
    """
    eta = seen.X @ k
    adds: Callable[[Any, Array, float], tuple[Array, Array]]
    if link == "cloglog":
        adds = _rising
    else:
        adds = _in_windows if np.isfinite(seen.r).any() else _gathered
    with np.errstate(all="ignore"):
        for j in range(_TRIED):
            terms, size = adds(seen, eta, _SMALLER**-j)
            value = float(seen.n @ terms)
            if value > ceiling + _ROUNDED * float(seen.n @ size):
                return True
    return False
