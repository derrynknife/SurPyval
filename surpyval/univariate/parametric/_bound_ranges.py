"""Every range of values that a likelihood-ratio test keeps, as a table, for
``model.solution.bounds`` (``surpyval.utils.solution``)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.search import critical_value
from surpyval.univariate._direct_lr import (
    family_of,
    for_model,
    is_in_one_piece,
)
from surpyval.utils.errors import NotAvailable
from surpyval.utils.no_maximum import quiet_maximum_warnings
from surpyval.utils.validation import check_alpha_ci, check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from .fitters._every_range import (
    EveryRange,
    Range,
    of_function,
    of_life,
    of_shape,
)
from .fitters._truncated_bounds import TruncatedBounds

if TYPE_CHECKING:
    import pandas as pd

#: What can be bounded, by the names of ``cb`` and ``param_cb``
_FUNCTIONS = {"sf": "sf", "R": "sf", "ff": "ff", "F": "ff", "Hf": "Hf"}
_NAMES = (*_FUNCTIONS, "qf", "a parameter of the model")
#: How the log of the cumulative hazard is read, and what it is at 0 and at
#: an infinite one
_READ: dict[str, Callable[[float], float]] = {
    "sf": lambda v: float(np.exp(-np.exp(v))),
    "ff": lambda v: float(-np.expm1(-np.exp(v))),
    "Hf": lambda v: float(np.exp(v)),
}


class _Asked(NamedTuple):
    """One thing to bound: the age or the share ``at``, which of a Weibull's
    members have each value (``held``, or ``None`` where every member has the
    same), and how a value is ``read``."""

    at: float | None
    held: Callable[[Any], Any] | None
    read: Callable[[float], float]


def can_be_listed(model: Any) -> bool:
    """Whether ``model.solution.bounds`` lists the ranges of ``model``, where
    there can be more than one."""
    plain = not (model.offset or model.lfp or model.zi)
    return plain and family_of(model.dist) == "Weibull_"


def bound_ranges(
    model: Any, on: str, at: npt.ArrayLike | None, alpha_ci: float
) -> pd.DataFrame:
    """The table of ``model.solution.bounds``."""
    import pandas as pd

    check_alpha_ci(alpha_ci)
    names = list(model.parameter_names)
    if on not in names:
        check_option("on", on, (*_FUNCTIONS, "qf", *names))
    places = _places(on, at, names)
    # (the piece round the fit, and the refusals that are those of any bound)
    with ignoring_warnings():
        own = _about_the_fit(model, on, places, alpha_ci)
        direct = told = None
        if is_in_one_piece(model):
            told = _are_told(model, on, places, alpha_ci)
        else:
            direct = for_model(model, model._lr_searches()._lr_full_neg_ll)
    if told is not None:
        rows = [(k, _only(*ends, told[k])) for k, ends in own]
        _warn(rows, True, on)
        return _table(pd, on, places, rows)
    if not isinstance(direct, TruncatedBounds):
        raise NotAvailable(_why_not(model, on))
    with quiet_maximum_warnings():
        counted = model._count_optima()
    if model._fit_at_none:
        raise NotAvailable(
            "solution.bounds() needs a fit that is at an optimum, and a count "
            "shows that this one is at none. Fit again with solve=True."
        )
    asked = [_asked(on, place, direct) for place in places]
    found, every = _found(model, direct, asked, critical_value(alpha_ci, _TWO))
    rows = []
    for k, (ranges, one) in enumerate(zip(found, asked)):
        if not ranges:
            # (every member has that one value)
            peaks = tuple(range(1 + len(model._other_peaks)))
            ranges = [_only(*own[k][1], True)._replace(peaks=peaks)]
        rows += [(k, r) for r in _as_known(ranges, own[k][1])]
    _warn(rows, every and counted.how == "exactly", on)
    return _table(pd, on, places, rows)


_TWO = "two-sided"


def _only(lower: float, upper: float, told: bool) -> Range:
    """The one range of a fit, and whether its two ends were shown."""
    sure = (lower, upper) if told else (np.nan, np.nan)
    return Range(lower, upper, (told, told), (0,), sure)


def _are_told(
    model: Any, on: str, places: list[float | None], alpha_ci: float
) -> npt.NDArray:
    """Which of the model's own bounds were shown, and not searched for."""
    kind, at = on, places
    if on not in _FUNCTIONS and on != "qf":
        kind, at = "param", [on]  # type: ignore[list-item]
    _, left = model._lr_solved(kind, at, alpha_ci, _TWO)
    return ~np.asarray(left, dtype=bool)


def _places(
    on: str, at: npt.ArrayLike | None, names: list[str]
) -> list[float | None]:
    if on in names:
        if at is not None:
            raise ValueError(
                f"{on!r} is a parameter, and has one value at every age: "
                "leave `at` out."
            )
        return [None]
    what = "a share that has failed, between 0 and 1, such as at=0.1"
    if on != "qf":
        what = "an age, such as at=100"
    if at is None:
        raise ValueError(f"on={on!r} needs `at`: {what}, or a list of them.")
    places = np.atleast_1d(np.asarray(at, dtype=float))
    fair = ~np.isnan(places)
    if on == "qf":
        fair = (places > 0) & (places < 1)
    if places.ndim != 1 or not np.all(fair):
        raise ValueError(f"`at` is {what}, or a list of them; got {at!r}.")
    return [float(v) for v in places]


def _about_the_fit(
    model: Any, on: str, places: list[float | None], alpha_ci: float
) -> list[tuple[int, tuple[float, float]]]:
    """The bounds that the model itself gives."""
    if on == "qf":
        ends = model.quantile_cb(places, alpha_ci=alpha_ci, method="lr")
    elif on in _FUNCTIONS:
        ends = model.cb(places, on=on, alpha_ci=alpha_ci, method="lr")
    else:
        ends = model.param_cb(on, alpha_ci=alpha_ci, method="lr")
    ends = np.asarray(ends, dtype=float).reshape(-1, 2)
    return [(k, (float(a), float(b))) for k, (a, b) in enumerate(ends)]


def _asked(on: str, at: float | None, direct: TruncatedBounds) -> _Asked:
    unit = direct.data.unit

    def age_of(value: float) -> float:
        with np.errstate(over="ignore"):
            return float(np.exp(value)) * unit

    if on == "beta":
        return _Asked(at, of_shape, float)
    if at is None:
        # (alpha: the age by which a share of 1 - 1/e has failed)
        return _Asked(at, of_life(-float(np.expm1(-1.0))), age_of)
    if on == "qf":
        return _Asked(at, of_life(at), age_of)
    read = _READ[_FUNCTIONS[on]]
    held = of_function(on, at) if 0 < at < np.inf else None
    return _Asked(at, held, read)


def _found(
    model: Any, direct: TruncatedBounds, asked: list[_Asked], crit: float
) -> tuple[list[list[Range]], bool]:
    """The ranges of each, and whether none can be missing. A range's peaks
    are numbered as ``compare`` numbers them, from 0 for the fit."""
    places = [tuple(model.params), *(p.params for p in model._other_peaks)]
    heights = [0.0, *(-float(p.below) for p in model._other_peaks)]
    best = int(np.argmax(heights))
    if best:
        # (the level is that of the highest)
        direct = TruncatedBounds(direct.data, *map(float, places[best]))
    numbers = [best, *(k for k in range(len(places)) if k != best)]
    each = EveryRange(
        direct,
        [(float(places[k][0]), float(places[k][1])) for k in numbers[1:]],
    )
    out: list[list[Range]] = []
    told = True
    for one in asked:
        if one.held is None:
            out.append([])
            continue
        ranges, known = each.of(crit, one.held(direct.data))
        told &= known
        here = []
        for r in ranges:
            ends = one.read(r.lower), one.read(r.upper)
            sure = one.read(r.sure[0]), one.read(r.sure[1])
            shown = r.told
            if one.read(-1.0) > one.read(1.0):
                ends, shown, sure = ends[::-1], shown[::-1], sure[::-1]
            peaks = tuple(sorted(numbers[k] for k in r.peaks))
            here.append(Range(*ends, shown, peaks, sure))
        out.append(sorted(here, key=_by_peak))
    return out, told


def _by_peak(one: Range) -> tuple[float, float]:
    """The range of the fit first, then those of the others in their order,
    and then those that hold no peak."""
    return (one.peaks[0] if one.peaks else np.inf), one.lower


def _as_known(ranges: list[Range], own: tuple[float, float]) -> list[Range]:
    """The ranges, where the one round the fit has the model's own bound for
    an end that was not found at all: unless that is in another of them."""
    out = []
    for one in ranges:
        low, high = one.lower, one.upper
        if 0 in one.peaks:
            if not one.told[0] and low == one.sure[0]:
                low = min(low, own[0])
            if not one.told[1] and high == one.sure[1]:
                high = max(high, own[1])
            others = [r for r in ranges if r is not one]
            if any(r.lower <= high and low <= r.upper for r in others):
                low, high = one.lower, one.upper
        out.append(one._replace(lower=low, upper=high))
    return out


def _why_not(model: Any, on: str) -> str:
    call = {"qf": "quantile_cb(p, method='lr')"}.get(on, "")
    if on in _FUNCTIONS:
        call = f"cb(x, on={on!r}, method='lr')"
    return (
        "solution.bounds() lists every range of a likelihood-ratio bound for "
        "a Weibull fitted by maximum likelihood without an offset, a limited "
        "share, zeros or held parameters, and for other laws that are one "
        "location and one scale on data without truncation. For this fit "
        f"{call or f'param_cb({on!r}, method={chr(39)}lr{chr(39)})'} gives "
        "the range round the fit, and warns where it leaves out another peak; "
        "solution.compare(at=...) sets the peaks side by side."
    )


def _warn(rows: list[tuple[int, Range]], all_known: bool, on: str) -> None:
    loose = sum(not r.checked for _, r in rows)
    said = []
    if not all_known:
        said.append(
            "It is not shown that every range is listed: another set of "
            "parameters may fit as well as these. solution.count_optima() "
            "says what is known of the peaks."
        )
    if loose:
        was = "was" if loose == 1 else "were"
        which = f"{loose} of the {len(rows)} ranges on {on} {was}"
        if len(rows) == 1:
            which = f"The range on {on} was"
        said.append(
            f"{which} found by a search and not checked (checked is False "
            "there): the data may allow values past the ends, or rule out "
            "some between them."
        )
    if said:
        warnings.warn(
            " ".join(said), UserWarning, stacklevel=caller_stacklevel()
        )


def _table(
    pd: Any, on: str, places: list[Any], rows: list[tuple[int, Range]]
) -> pd.DataFrame:
    table: dict[str, list[Any]] = {}
    if places != [None]:
        table["at"] = [places[k] for k, _ in rows]
    table["lower"] = [r.lower for _, r in rows]
    table["upper"] = [r.upper for _, r in rows]
    table["optima"] = [
        ", ".join("fit" if k == 0 else str(k + 1) for k in r.peaks) or "none"
        for _, r in rows
    ]
    table["checked"] = [r.checked for _, r in rows]
    return pd.DataFrame(table)
