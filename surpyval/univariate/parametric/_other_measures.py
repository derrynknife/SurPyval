"""What is proven of a one-sample fit by ``how="MPS"``, ``"MSE"``, ``"MPP"``
or ``"MOM"``, for ``model.maximum_exists`` and ``model.maximum_check()``
(``utils.maximum_check``, whose table names these functions).

The arguments are in ``fitters.spacings_proof``, ``fitters.offset_spacings``,
``fitters.squares_proof``, ``fitters.plot_proof`` and
``fitters.moments_proof``. This module only reads the model for them. What a
fit proves as it is made is on the model already (``_proof``), and is not
asked again.

A gap is in the measure's own units: the log of the product of spacings, the
sum of squares, the correlation of the plot (0 for a line, which is exact), and
the squared distance between the moments.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .._other_theorems import (
    OFFSET_MOMENTS,
    named,
    of_few_ages,
    of_moments,
    of_offset_moments,
    of_spacings,
    of_squares,
)
from .fitters import (
    moments_offset_windows,
    moments_proof,
    offset_spacings,
    offset_spacings_windows,
    offset_squares,
    offset_squares_windows,
    spacings_proof,
    squares_proof,
    windowed_squares_proof,
)
from .fitters._truncated_maximum import windows_decide, windows_prove_none
from .fitters.concave import family_of
from .fitters.moments_in_windows import (
    Settled,
    family_in_windows,
    one_is_wider,
    weibull_settled,
    windows_of,
)
from .fitters.spacings_in_a_window import Measured, measured
from .fitters.squares_in_a_window import Seen, chance, seen_points
from .fitters.windowed_edges import nearest_edge

_NO_RULE = "SurPyval has no proof for this family and these options"
#: Of a model read from a dictionary that does not say how it was fitted
_NOT_SAID = "the model does not say what was held fixed"


def _held(model: Any) -> "dict[int, float] | None":
    """The parameters held at their values, by position; ``None`` where the
    model does not say (one restored from a dictionary of 0.36 or earlier)."""
    from .fitters.mle import held_values

    info = getattr(model, "fitting_info", None)
    if not info or "fixed_idx" not in info:
        return None
    if "inv_trans" not in info:
        # (restored: a parameter that was held is still where it was)
        params = [float(p) for p in np.atleast_1d(model.params)]
        values = [float(model.gamma), *params] if model.offset else params
        return {i: values[i] for i in info["fixed_idx"]}
    return held_values(model)


def _measured(model: Any) -> Measured:
    """The rows of a fit by spacings, from its data (what a restored model
    has)."""
    return measured(model.dist, model.data, bool(model.offset))


def _said(known: "bool | None", why: str, theorem: str = "") -> MaximumCheck:
    if known is None:
        return MaximumCheck.not_known(why)
    said = MaximumCheck.exists(why) if known else MaximumCheck.none(why)
    return replace(said, theorem=theorem)


def _spacings_theorems(model: Any, rows: Any, held: dict) -> "tuple[str, str]":
    window = _measured(model).window
    return of_spacings(
        model.dist, rows, bool(model.offset), bool(held), window
    )


def data_have_one(
    dist: Any, surv_data: Any, how: str, offset: bool, fixed: "dict | None"
) -> bool:
    """Whether data are proven to have a best answer, and not a whole line of
    them, by ``how``, ``"MPS"`` or ``"MSE"``, before they are fitted; or, for
    units seen in windows, whether the fit by spacings itself says if there is
    one, as one by maximum likelihood does of its made-up rows. Never of data
    that the method refuses: this is asked before the fit's other checks, whose
    refusals say what is wrong with those.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     data_have_one,
    ... )
    >>> data = sp.SurpyvalData([1.0, 1.0, 2.0], c=[0, 0, 1])
    >>> data_have_one(sp.Weibull, data, "MPS", False, None)
    True
    """
    if not _can_be_taken(dist, surv_data, how, offset):
        return False
    x, c, n = surv_data.x, surv_data.c, surv_data.n
    if how == "MPS":
        held = {dist.param_map.get(k): v for k, v in (fixed or {}).items()}
        if None in held or offset and fixed:
            return False
        data = {"x": x, "c": c, "n": n, "t": surv_data.t}
        spaced = measured(dist, data, offset)
        if not spaced.seen_whole:
            made_up, options = spaced.rows, (offset, False, False, fixed)
            return bool(
                windows_decide(dist, made_up, *options)
                and windows_prove_none(dist, made_up) is None
            )
        rows = spacings_proof.spacings_of(
            spaced.x, spaced.c, spaced.n, dist, offset
        )
        known, many = spacings_proof.best_exists(
            dist, rows, offset, held, spaced.window
        )
        return bool(known and not many)
    if offset or fixed:
        return False
    try:
        seen = seen_points(dist, {"x": x, "c": c, "n": n, "t": surv_data.t})
    except ValueError:
        # (no curve to fit to: the fit says so)
        return False
    if seen.windowed:
        found = windowed_squares_proof.answer(dist, seen)
        return found is not None and bool(found.exists)
    return bool(squares_proof.best_exists(dist, seen.x, seen.p)[0])


def offset_of_two_ages(dist: Any, surv_data: Any) -> str:
    """Why a fit by spacings with an offset has no single best answer where
    failures are told apart by two ages alone, or the first failure is tied,
    and what to do instead; ``""`` for other data and families, and in a
    window.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     offset_of_two_ages,
    ... )
    >>> offset_of_two_ages(sp.Weibull, sp.SurpyvalData([4, 9, 9]))[:58]
    'The data have no one best Weibull with an offset by spacin'
    """
    if not _can_be_taken(dist, surv_data, "MPS", True):
        return ""
    data = {k: getattr(surv_data, k) for k in "xcnt"}
    spaced = measured(dist, data, True)
    if not spaced.seen_whole:
        return ""
    rows = spacings_proof.spacings_of(spaced.x, spaced.c, spaced.n, dist, True)
    few = offset_spacings.no_answer(dist, rows)
    if few is None:
        return ""
    advice = offset_spacings.FEW_AGES
    if offset_spacings.first_is_tied(rows):
        # (which an age more does not change)
        advice = offset_spacings.HOLD_IT
    return (
        f"The data have no one best {dist.name} with an offset by spacings "
        f"(how='MPS'): {few.reason}. {advice}"
    )


_FOR_EVER = "a unit is still running at an infinite age"


def _can_be_taken(dist: Any, surv_data: Any, how: str, offset: bool) -> bool:
    """Whether ``how``, ``"MPS"`` or ``"MSE"``, is for such data: no discrete
    law by ``"MPS"``; and ages inside the support (a range by ``"MPS"`` can
    start or end where that does)."""
    ages = np.asarray(surv_data.x, dtype=float)
    if how == "MSE":
        return _inside(dist, ages, offset)
    if dist.discrete:
        return False
    if ages.ndim == 2:
        ranges = np.asarray(surv_data.c) == 2
        ages = np.r_[ages[~ranges, 0], np.max(ages[ranges], axis=1)]
        return _inside(dist, ages[ages < np.inf], offset)
    return _inside(dist, ages, offset)


def _inside(dist: Any, ages: npt.NDArray, offset: bool) -> bool:
    if offset:
        return bool(np.all(np.isfinite(ages)))
    # (with parameters for its ends, those of a Uniform are nan here)
    low, high = (float(end) for end in dist.support)
    outside = (ages <= low) | (ages >= high) | ~np.isfinite(ages)
    return not np.any(outside)


# -- spacings ----------------------------------------------------------------


def _rows(model: Any) -> spacings_proof.Spacings:
    spaced = _measured(model)
    return spacings_proof.spacings_of(
        spaced.x, spaced.c, spaced.n, model.dist, bool(model.offset)
    )


def _with_offset(model: Any) -> list:
    return [float(model.gamma), *(float(p) for p in model.params)]


def spacings_exist(model: Any) -> Existence:
    """Whether a fit by spacings has a best answer.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     spacings_exist,
    ... )
    >>> spacings_exist(sp.Gamma.fit([3, 5, 8, 13], how="MPS")).exists
    True
    """
    held = _held(model)
    if held is None:
        return Existence(None, _NOT_SAID)
    rows, window = _rows(model), _measured(model).window
    if np.any(np.isinf(rows.right)):
        return Existence(None, _FOR_EVER)
    offset = bool(model.offset)
    known, why = spacings_proof.best_exists(
        model.dist, rows, offset, held, window
    )
    theorem = _spacings_theorems(model, rows, held)[0]
    if known is False:
        why = f"the product keeps rising towards {why}"
        return Existence(False, why, theorem)
    if known is None and _free_offset(model, held):
        if offset_spacings.beats_the_limit(
            model.dist, rows, _with_offset(model)
        ):
            return Existence(
                True,
                "the fit spaces the data better than any law that the "
                "family tends to",
                theorem,
            )
    return Existence(known, why, "" if known is None else theorem)


def _free_offset(model: Any, held: dict) -> bool:
    whole = _measured(model).seen_whole
    return bool(model.offset) and not held and whole


def check_spacings(model: Any) -> MaximumCheck:
    """The slower proof of a fit by spacings: a ceiling over every offset,
    about a second.

    Examples
    --------
    >>> import surpyval as sp
    >>> x = [11.0, 12.5, 14.0, 17.0, 21.0, 30.0]
    >>> model = sp.Weibull.fit(x, how="MPS", offset=True)
    >>> model.maximum_exists, model.maximum_check().status
    (True, 'proven')
    """
    known = spacings_exist(model)
    held = _held(model)
    if held is None or known.exists is False:
        return _said(*known)
    rows = _rows(model)
    if np.any(np.isinf(rows.right)):
        return _said(*known)
    exists_by, fit_by = _spacings_theorems(model, rows, held)
    if not model.offset and len(held) < len(np.atleast_1d(model.params)):
        proof = spacings_proof.prove_in_window(
            model.dist, _measured(model).rows, model.params, held
        )
        if proof is not None and proof.holds and not proof.moved:
            said = MaximumCheck.proven(
                float(proof.short_by or 0.0), "it is concave"
            )
            return replace(said, theorem=fit_by, exists_theorem=exists_by)
        return _said(*known)
    if not _free_offset(model, held):
        spaced = _measured(model)
        if (
            model.offset
            and not held
            and offset_spacings_windows.is_taken(model.dist, spaced)
        ):
            at = np.asarray(_with_offset(model), dtype=float)
            return offset_spacings_windows.check(model.dist, spaced, at)
        # (nor is there anything to prove with every parameter held)
        return _said(*known)
    params = _with_offset(model)
    found = offset_spacings.best_offset(model.dist, rows, params)
    if found is None:
        return _said(*known)
    if found.short_by is None:
        said_by = "" if found.exists is None else exists_by
        if found.exists is False and said_by == named(12):
            few = offset_spacings.too_few_ages(model.dist, rows)
            said_by = named(14, 15) if few is None else of_few_ages(model.dist)
        return _said(found.exists, found.reason, said_by)
    if found.better is not None:
        # (more than PROVEN_WITHIN better, by the ceiling's own arithmetic)
        by = _spaced(model, found.better) - _spaced(model, params)
        if by > 0:
            return MaximumCheck.beaten(
                found.better, by, "another offset spaces the data better"
            )
    if found.better is not None or not found.short_by <= 2 * PROVEN_WITHIN:
        why = "the fit is not within 2e-6 of the best"
        return _said(found.exists, why, exists_by)
    said = MaximumCheck.proven(
        found.short_by, "by a ceiling over every offset", exists=found.exists
    )
    return replace(said, theorem=fit_by, exists_theorem=exists_by)


def _spaced(model: Any, params: Any) -> float:
    """The log of the product of spacings, with the offset first."""
    spaced = _measured(model)
    value = spaced.objective(model.dist, params[1:], params[0])
    return -float(value) * spaced.total


# -- least squares -----------------------------------------------------------


def _points(model: Any) -> Seen:
    return seen_points(model.dist, model.data, bool(model.offset))


def _squares(model: Any, seen: Seen, params: Any) -> float:
    if seen.windowed:
        own = chance(model.dist, seen, params)
    else:
        own = model.dist.ff(seen.x, *params)
    return float(np.sum((own - seen.p) ** 2))


def _in_windows(model: Any, seen: Seen) -> "tuple[Existence, Any]":
    """Whether a least-squares fit to points seen through windows has a best
    answer, and what a look over every member says of it, for the families for
    which there is one."""
    squares = _squares(model, seen, model.params)
    held = windowed_squares_proof.held_against(model.dist, seen, squares)
    limits = held is not None and held.by_limits
    by = of_squares(model.dist, True, limits)[0]
    if held is not None:
        why = held.why
        if held.exists is False:
            why = f"the squares keep falling towards a law with {why}"
        by = "" if held.exists is None else by
        return Existence(held.exists, why, by), held
    edge = nearest_edge(model.dist, seen, squares)
    if edge is None:
        return Existence(None, _NO_RULE), None
    if edge.none_as_near:
        why = "the fit is nearer the points than any law the family tends to"
        return Existence(True, why, by), None
    if edge.squares < squares:
        return (
            Existence(
                None, f"the limit in which {edge.what} is nearer the points"
            ),
            None,
        )
    return Existence(None, _NO_RULE), None


def squares_exist(model: Any) -> Existence:
    """Whether a least-squares fit has a best answer.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     squares_exist,
    ... )
    >>> squares_exist(sp.Gamma.fit([3, 5, 8, 13], how="MSE")).exists
    True
    """
    held = _held(model)
    if held is None:
        return Existence(None, _NOT_SAID)
    if held:
        return Existence(None, _NO_RULE)
    points = _points(model)
    if model.offset:
        return _over_every_offset(model, points)[0]
    if points.windowed:
        return _in_windows(model, points)[0]
    known, why = squares_proof.best_exists(
        model.dist, points.x, points.p, _squares(model, points, model.params)
    )
    if known is False:
        why = f"the squares keep falling towards a law with {why}"
    by = "" if known is None else of_squares(model.dist)[0]
    return Existence(known, why, by)


#: Why a look over every offset can end without an answer
_TIED = (
    "the lowest sum of squares met is not told from that of a simpler law "
    "that the offset Weibulls tend to"
)
_RAN_OUT = (
    "the look over the offsets ended before every one was settled, as it can "
    "where the ages span many powers of ten, or two are all but the same"
)
_UNSURE = (
    "a sum of squares that was worked out a second time does not agree with "
    "what the look over the offsets found, as it can be where two ages are "
    "all but the same: its bounds are not trusted then"
)
_RAN_OUT_IN_WINDOWS = (
    "the look over the offsets ended before every one was settled, as it can "
    "where the windows have ends (tr), the ages span many powers of ten, or "
    "two are all but the same"
)


def _over_every_offset(
    model: Any, seen: Seen, on_request: bool = False
) -> "tuple[Existence, Any]":
    """Whether a least-squares fit with an offset has a best answer, and what
    a look over every offset found for a Weibull, with the work that a fit is
    allowed or ``on_request`` with more."""
    if not offset_squares.is_taken(model.dist):
        return Existence(None, _NO_RULE), None
    from .parametric import _offset_upper

    first = _offset_upper(model.data, False)
    own = [float(model.gamma), *(float(p) for p in model.params)]
    by: Any = offset_squares_windows if seen.windowed else offset_squares
    most = by.ON_REQUEST if on_request else by.IN_A_FIT
    if seen.windowed:
        look = by.best_offset(model.dist, seen, first, own, most)
    else:
        look = by.best_offset(model.dist, seen.x, seen.p, first, own, most)
    if look is None:
        return Existence(None, _NO_RULE), None
    theorem = of_squares(model.dist, seen.windowed, offset=True)[0]
    if look.exists:
        said = Existence(True, "by a bound on every offset", theorem)
    elif look.exists is False:
        why = f"the squares keep falling as {by.towards(look.side, first)}"
        said = Existence(False, why, theorem)
    else:
        ended = _RAN_OUT_IN_WINDOWS if seen.windowed else _RAN_OUT
        ended = _UNSURE if look.unsure else ended
        said = Existence(None, _TIED if look.tied else ended)
    return said, look


def _check_every_offset(model: Any, seen: Seen) -> MaximumCheck:
    known, look = _over_every_offset(model, seen, True)
    if look is None or not known.exists:
        return _said(*known)
    if seen.windowed:
        at = [float(model.gamma), *(float(p) for p in model.params)]
        own = offset_squares_windows.squares_at(model.dist, seen, at)
    else:
        own = offset_squares.squares_at(
            seen.x, seen.p, model.gamma, model.params
        )
    by = own - look.squares
    if by > look.short_by:
        return MaximumCheck.beaten(
            look.params, by, "another member is nearer the points"
        )
    said = MaximumCheck.proven(
        look.short_by + max(by, 0.0),
        "by a bound on every member of the family",
    )
    return replace(said, theorem=known.theorem, exists_theorem=known.theorem)


def check_squares(model: Any) -> MaximumCheck:
    """The proof of a least-squares fit to more points than are looked at as
    it is made."""
    held = _held(model)
    if held is None or held:
        return _said(*squares_exist(model))
    points = _points(model)
    if model.offset:
        return _check_every_offset(model, points)
    if points.windowed:
        return _check_in_windows(model, points)
    known = squares_exist(model)
    if known.exists is False:
        return _said(*known)
    found = squares_proof.least_squares_ceiling(
        model.dist, points.x, points.p, model.params
    )
    if found is None or found.short_by is None:
        return _said(*known)
    value = _squares(model, points, model.params)
    if squares_proof.is_the_least(found, value):
        if known.exists and known.why:
            # (nearly as good as the best, but at a law that is no member)
            return _said(*known)
        if known.exists is None:
            # (the squares may fall by less than that without end)
            return MaximumCheck.not_known(
                f"no member's sum of squares is lower by more than "
                f"{found.short_by:.2g}, but whether one is the lowest is "
                f"open: {known.why}"
            )
        said = MaximumCheck.proven(
            found.short_by, "by a bound on every member of the family"
        )
        return replace(
            said,
            theorem=of_squares(model.dist)[1],
            exists_theorem=known.theorem,
        )
    if found.better is None:
        return _said(*known)
    by = value - _squares(model, points, found.better)
    if not by > 0:
        return _said(*known)
    return MaximumCheck.beaten(
        found.better, by, "another member is nearer the points"
    )


def _check_in_windows(model: Any, seen: Seen) -> MaximumCheck:
    known, held = _in_windows(model, seen)
    if held is None or known.exists is False:
        return _said(*known)
    if held.better is not None:
        squares = _squares(model, seen, model.params)
        by = squares - _squares(model, seen, held.better)
        if by > 0:
            return MaximumCheck.beaten(
                held.better, by, "another member is nearer the points"
            )
    if known.exists is None or held.short_by is None:
        return _said(*known)
    said = MaximumCheck.proven(
        held.short_by, "by a bound on every member of the family"
    )
    return replace(
        said,
        theorem=of_squares(model.dist, True)[1],
        exists_theorem=known.theorem,
    )


# -- moments -----------------------------------------------------------------


def moments_exist(model: Any) -> Existence:
    """Whether some member has the sample's moments.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._other_measures import (
    ...     moments_exist,
    ... )
    >>> moments_exist(sp.Weibull.fit([3, 5, 8, 13], how="MOM")).exists
    True
    """
    if model.method == "MOM" and hasattr(model, "data"):
        info = getattr(model, "fitting_info", None) or {}
        if "fixed_idx" not in info:
            return Existence(None, _NOT_SAID)
        seen = ages_seen(model)
        if seen is not None:
            return _moments_in_windows_exist(model, seen)
        if not info["fixed_idx"]:
            n = np.asarray(model.data["n"], dtype=int)
            offset = bool(model.offset)
            known, why = moments_proof.solution_exists(
                model.dist, np.repeat(model.data["x"], n), offset
            )
            by = "" if known is None else of_moments(model.dist, offset)
            return Existence(known, why, by)
    return Existence(None, _NO_RULE)


def ages_seen(model: Any) -> Any:
    """The data of a fit by moments to units seen through windows; ``None``
    for any other."""
    from .fitters.mom import ages_in_windows

    return ages_in_windows(model)


def moments_settled(model: Any, seen: Any) -> "Settled | None":
    """What is known of the Weibulls with the moments of the ages in their
    windows, for a fit of one with both parameters free."""
    if family_of(model.dist) != "Weibull_" or model.offset:
        return None
    if model.fitting_info["fixed_idx"]:
        return None
    windows = windows_of(*seen)
    return None if windows is None else weibull_settled(windows)


def _moments_in_windows_exist(model: Any, seen: Any) -> Existence:
    """Whether some member has the moments of the ages, each given the window
    that it was seen through."""
    from .fitters.mom import by_the_likelihood, equations_of_the_likelihood

    if model.offset:
        return _offset_in_windows_exists(model, seen)
    fixed = list(model.fitting_info["fixed_idx"])
    settled = moments_settled(model, seen)
    theorem = of_moments(model.dist, False, True)
    if settled is not None:
        known = settled.exists
        beta = float(model.params[1])
        windows = windows_of(*seen)
        wider = windows is not None and one_is_wider(windows, beta)
        if known is None and wider:
            why = "a Weibull with the mean of the ages is spread wider"
            return Existence(True, why, theorem)
        return Existence(known, settled.why, "" if known is None else theorem)
    if family_in_windows(model.dist) is not None and fixed in ([], [1]):
        # (there is no such fit where there is none)
        named = theorem.replace("38", "39")
        why = "just one scale has the mean of the ages in their windows"
        return Existence(True, why, named)
    if not equations_of_the_likelihood(model):
        return Existence(None, _NO_RULE)
    why = (
        "the equations of these moments are those of the highest likelihood, "
        "and the data have one"
    )
    if by_the_likelihood(model).maximum_exists is not True:
        return Existence(None, _NO_RULE)
    # (the page shows that the equations are the same, and no theorem does)
    return Existence(True, why)


def _offset_in_windows_exists(model: Any, seen: Any) -> Existence:
    """The same for a Weibull with an offset."""
    from .fitters.mom import offset_ages

    ages = offset_ages(model, seen)
    if ages is None:
        return Existence(None, _NO_RULE)
    off = float(model._how_found().get("mismatch", np.inf))
    found = None
    if off <= moments_offset_windows.SAME:
        alpha, beta = (float(v) for v in model.params)
        found = moments_offset_windows.Offset(
            float(model.gamma), alpha, beta, off
        )
    known = moments_offset_windows.what_is_known(ages, found)
    by = "" if known.exists is None else of_offset_moments(known.theorem)
    why = known.why
    if known.exists and found is None:
        why += (
            ", but the look did not find it: its shape is next to 0, or its "
            "offset far before the ages"
        )
    return Existence(known.exists, why, by)


#: The distance between two sets of moments that can be seen: below it is the
#: rounding of both
_SEEN = 1e-20
#: What to do where the distance of a fit's moments says nothing
_NOT_COMPARED = (
    "How far the fit is from it cannot be said: the powers of ages of this "
    "size are past the numbers of the computer, and the fit itself can be "
    "wrong. Fit the ages in a unit in which they are nearer 1"
)


def _moments_can_be_compared(model: Any) -> bool:
    """Whether the powers of the ages that a fit by moments works with, as
    many as it has parameters and two at least, are numbers with all their
    digits. Else the distance between the moments is 0 or nan whatever the
    fit is. (A LogNormal's moments are those of the logs, without an
    offset.)"""
    if family_of(model.dist) == "LogNormal_" and not model.offset:
        return True
    x = np.asarray(model.data["x"], dtype=float)
    unit = float(np.frexp(np.max(np.abs(x)))[1])
    n = np.asarray(model.data["n"], dtype=float)
    own = np.ldexp(x, -int(unit))
    mean = n @ own / n.sum()
    spread = float(np.sqrt(n @ (own - mean) ** 2 / n.sum()))
    power = max(len(np.atleast_1d(model.params)) + bool(model.offset), 2)
    # (the numbers go from 2^-1022 to 2^1024)
    least = np.log2(spread) if spread > 0 else 0.0
    low, high = power * (least + unit), power * unit
    return bool(low > -1000.0 and high < 1020.0)


def check_moments(model: Any) -> MaximumCheck:
    """The proof of a fit by moments: how far its own are from the
    sample's."""
    from .fitters.mom import MATCHED

    known = moments_exist(model)
    off = float(model._how_found().get("mismatch", np.inf))
    if known.exists and not _moments_can_be_compared(model):
        why = f"{known.why}. {_NOT_COMPARED}"
        return _said(known.exists, why, known.theorem)
    if known.exists and not model._is_as_fitted():
        why = f"{known.why}; the parameters were changed after the fit"
        return _said(known.exists, why, known.theorem)
    # (an offset can come near to ages that none has the moments of)
    by_offset = OFFSET_MOMENTS in (known.theorem or "")
    near = moments_offset_windows.SAME if by_offset else MATCHED
    if known.exists and off <= near:
        # (that the moments agree is seen, to a tolerance, and no theorem)
        said = MaximumCheck.proven(max(off, _SEEN), known.why)
        return replace(said, exists_theorem=known.theorem)
    return _said(*known)
