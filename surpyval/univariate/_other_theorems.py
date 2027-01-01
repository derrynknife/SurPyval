"""Which written theorem a claim about a fit that is not by maximum likelihood
rests on: those of the page ``docs/proofs/other_measures.rst``, by number.

A theorem is named only for the families, data and options that its statement
covers. ``""`` stands for none: the claim is then argued, in the module that
makes it, and not written out.
"""

from __future__ import annotations

from typing import Any

from surpyval.utils.theorems import is_read

from .parametric.fitters.concave import family_of
from .parametric.fitters.spacings_proof import first_is_tied, windowed

_PAGE = "proofs/other_measures"
#: Spacings of a Weibull with an offset, of units seen through windows
OFFSET_IN_WINDOWS = "proofs/direct_moments_and_spacings: Theorem 6a"
#: The moments of one, likewise
OFFSET_MOMENTS = "proofs/moments_offset_windows"

#: A location and a scale, of the age or of its log
_SEVEN = frozenset(
    {
        "Weibull_",
        "LogNormal_",
        "LogLogistic_",
        "Normal_",
        "Logistic_",
        "Gumbel_",
        "GumbelLEV_",
    }
)
#: Those that take an offset
_LOGS = frozenset({"Weibull_", "LogNormal_", "LogLogistic_"})
_ONE = frozenset({"Exponential_", "Rayleigh_"})
_BY_MOMENTS = _SEVEN | {
    "Uniform_",
    "Gamma_",
    "InverseGaussian_",
    "Beta_",
    "BirnbaumSaunders_",
}


def named(*numbers: int) -> str:
    """The name of some theorems, with their page.

    Examples
    --------
    >>> from surpyval.univariate._other_theorems import named
    >>> named(3)
    'proofs/other_measures: Theorem 3'
    >>> named(6, 7)
    'proofs/other_measures: Theorems 6 and 7'
    """
    if len(numbers) == 1:
        return f"{_PAGE}: Theorem {numbers[0]}"
    *first, last = map(str, numbers)
    return f"{_PAGE}: Theorems {', '.join(first)} and {last}"


def of_spacings(
    dist: Any,
    rows: Any,
    offset: bool,
    held: bool,
    window: "tuple[float, float]",
) -> "tuple[str, str]":
    """That there is a best product of spacings, or none; and that a fit is
    it."""
    family = family_of(dist)
    failed = bool(rows.ages.size)
    tied = first_is_tied(rows, window[1])
    if windowed(dist, *window, offset):
        if offset and tied and family == "Weibull_" and not held:
            return OFFSET_IN_WINDOWS, ""
        one = family in _ONE and failed and not (held or offset)
        return (named(25), named(25)) if one else ("", "")
    if offset:
        if held:
            return "", ""
        if family in _ONE:
            two = rows.ages.size > 1
            return (named(10), named(10)) if two else ("", "")
        if family not in _LOGS:
            return "", ""
        return named(11 if tied else 12), named(13)
    if family == "Uniform_":
        return ("", "") if held else (named(9), named(9))
    if family in _ONE:
        return ("", "") if held else (named(8), named(8))
    if family not in _SEVEN:
        return "", ""
    # (with no exact failure there are no made up rows to speak of)
    return (named(7) if failed and not held else ""), named(6)


#: The laws that a look over every member of them is made of, for points
#: seen through windows
_LOOKED = _ONE | {"Weibull_", "Gumbel_", "GumbelLEV_"}


def of_few_ages(dist: Any) -> str:
    """That no offset is best by spacings, where failures are told apart by
    two ages alone."""
    if family_of(dist) == "Weibull_":
        return named(34)
    return f"{_PAGE}: Theorem 34a"


def of_squares(
    dist: Any,
    windowed: bool = False,
    by_limits: bool = False,
    offset: bool = False,
) -> "tuple[str, str]":
    """That there is a least sum of squares, or none; and that a fit has
    it. ``windowed`` of points seen through windows: for the laws that are
    looked over the look says both, unless the limits say the first
    (``by_limits``). With an ``offset`` only of a Weibull, and by a look; in
    windows too once somebody has read all that it rests on."""
    family = family_of(dist)
    if offset:
        by = named(48 if windowed else 42)
        if windowed and not is_read(named(*range(43, 49))):
            by = ""
        return (by, by) if family == "Weibull_" else ("", "")
    if windowed:
        if family in _LOOKED:
            limits = f"{_PAGE}: Theorem 36c"
            return limits if by_limits else named(36), named(36)
        return f"{_PAGE}: Theorem 36d" if family in _SEVEN else "", ""
    if family in _ONE:
        return named(26), named(18)
    if family in _SEVEN:
        return named(16), named(18)
    return (named(17) if family == "Gamma_" else ""), ""


def of_offset_moments(number: int) -> str:
    """A theorem on the moments of a Weibull with an offset of units seen
    through windows.

    Examples
    --------
    >>> from surpyval.univariate._other_theorems import of_offset_moments
    >>> of_offset_moments(4)
    'proofs/moments_offset_windows: Theorem 4'
    """
    return f"{OFFSET_MOMENTS}: Theorem {number}"


def of_moments(dist: Any, offset: bool, windowed: bool = False) -> str:
    """That the equations of the moments have a solution, or none;
    ``windowed`` of units seen through windows."""
    family = family_of(dist)
    if windowed:
        # (a Weibull's shape can be held)
        number = 38 if family == "Weibull_" else 39
        known = family == "Weibull_" or family in _ONE
        return named(number) if known and not offset else ""
    if offset:
        takes = _LOGS | _ONE | {"Gamma_"}
        return named(5) if family in takes else ""
    return named(4) if family in _BY_MOMENTS | _ONE else ""
