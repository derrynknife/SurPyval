"""Limits for the families' functions at 50 digits (``_mp_log_df``,
``_mp_log_sf``, ``_mp_log_ff``), whose arguments far out along a
likelihood-ratio valley are too large for mpmath to work with.

mpmath holds any magnitude, but ``exp(v)`` needs about as many bits as
``v`` has before its point: a Weibull's ``exp(-(x / alpha) ** beta)`` at a
``beta`` of 1e11 asks for some 1e11 bits and ends in a ``MemoryError``.
Past ``2 ** MP_MOST_BITS`` (about 1e602) the answer is known without
computing it, and is given here; below it nothing is changed, so every
value there is as it was, to the last digit.
"""

from __future__ import annotations

from typing import Any

from surpyval._likelihood_ratio.precision import mpmath

#: The most bits before the point (``mpmath.mag``) of a number that is
#: worked with as it is. mpmath takes some milliseconds to exponentiate one
#: of 1,300 bits, seconds at 10,000, and fails by 1e12. No log probability
#: or density of data reaches 2 to this power.
MP_MOST_BITS = 2000


def mp_beyond(v: Any) -> bool:
    """Whether ``v`` is finite and larger in size than ``2 **
    MP_MOST_BITS``."""
    return bool(mpmath.isfinite(v)) and mpmath.mag(v) > MP_MOST_BITS


def mp_exp(v: Any) -> Any:
    """``exp(v)``, as ``inf`` where the result is past ``2 ** MP_MOST_BITS``
    and as 0 where ``v`` is past it below 0."""
    if v > MP_MOST_BITS * mpmath.ln2:
        return mpmath.inf
    if v < 0 and mp_beyond(v):
        return mpmath.mpf(0)
    return mpmath.exp(v)


def mp_log_value(v: Any) -> Any:
    """A log probability or density ``v``, as minus infinity past ``-2 **
    MP_MOST_BITS``: the caller takes differences of logs and exponentiates
    them (``precision.parametric_neg_ll``)."""
    if v < 0 and mp_beyond(v):
        return mpmath.ninf
    return v
