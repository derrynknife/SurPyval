"""What ``Turnbull.fit(..., solve=True)`` keeps: the range of the survival
among all the most likely curves, age by age, for ``model.sf_range`` and
``model.solution.range()``. ``_best_range`` works it out."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import quiet_maximum_warnings
from surpyval.utils.warnings import ignoring_warnings

from ._best_range import Ends, NoRange
from ._other_bests import MOST_ASKED
from ._turnbull_npmle import NOT_UNIQUE, UNDETERMINED

if TYPE_CHECKING:
    import pandas as pd

_LEAVE_OUT = (
    "Leave `solve` out for one curve, with what is known of the others in "
    "`model.npmle`."
)


class CurveRange(NamedTuple):
    """The lowest and the highest survival from each of the ``ages`` on, up to
    the next, among all the most likely curves.

    ``within`` is how far beyond the two a most likely curve could be, by what
    was worked out; nan where that was not. ``lower_reached`` and
    ``upper_reached`` say whether some most likely curve is there, or they only
    come as near as you like."""

    ages: npt.NDArray
    lower: npt.NDArray
    upper: npt.NDArray
    within: npt.NDArray
    lower_reached: npt.NDArray
    upper_reached: npt.NDArray

    @property
    def many(self) -> bool:
        """Whether there is more than one most likely curve."""
        return bool(np.max(self.upper - self.lower, initial=0.0) > 1e-6)

    def at(self, x: npt.ArrayLike) -> npt.NDArray:
        """The ends at the ages ``x``, along a last axis of two."""
        x = np.asarray(x, dtype=float)
        k = np.searchsorted(self.ages, x, side="right")
        ends = np.stack(
            [
                np.append(1.0, self.lower)[k],
                np.append(1.0, self.upper)[k],
            ],
            axis=-1,
        )
        return np.where(np.isnan(x)[..., None], np.nan, ends)

    def table(self, at: "npt.ArrayLike | None" = None) -> "pd.DataFrame":
        """The ends as a table, a row for each age."""
        import pandas as pd

        x = self.ages if at is None else np.atleast_1d(at).astype(float)
        k = np.searchsorted(self.ages, x, side="right")
        ends = self.at(x)
        rows = {"lower": ends[..., 0], "upper": ends[..., 1]}
        for name, first in (
            ("within", 0.0),
            ("lower_reached", True),
            ("upper_reached", True),
        ):
            rows[name] = np.append(first, getattr(self, name))[k]
        for name in ("lower_reached", "upper_reached"):
            rows[name] = rows[name].astype(bool)
        return pd.DataFrame(rows, index=pd.Index(x, name="age"))

    def in_words(self) -> str:
        """One line for a print."""
        if not self.many:
            return "one best curve: nothing is left open"
        k = int(np.argmax(self.upper - self.lower))
        return (
            "many best curves; the survival is most open at "
            f"{self.ages[k]:.4g}, from {self.lower[k]:.3g} to "
            f"{self.upper[k]:.3g}"
        )

    def to_dict(self) -> dict:
        return {
            name: np.asarray(v).tolist() for name, v in zip(self._fields, self)
        }

    @classmethod
    def from_dict(cls, saved: dict) -> CurveRange:
        kinds = [float] * 4 + [bool] * 2
        return cls(
            *(
                np.array(
                    [np.nan if v is None else v for v in saved[name]],
                    dtype=kind,
                )
                for name, kind in zip(cls._fields, kinds)
            )
        )


def best_one(data: "dict[str, Any]") -> "tuple[dict, dict]":
    """A most likely curve of ``data``, as ``turnbull`` gives it, whatever the
    estimator that the fit was asked for: with ``"Kaplan-Meier"`` the curve is
    the one that the likelihood is highest at, and the others' are worked out
    from it. And what there would be to warn of."""
    from .turnbull import _fitted

    with (
        np.errstate(all="ignore"),
        quiet_maximum_warnings(),
        ignoring_warnings(),
    ):
        return _fitted(
            data["x"],
            data["c"],
            data["n"],
            data["t"],
            "Kaplan-Meier",
            float(data.get("tol", 1e-10)),
            int(data.get("max_iter", 1000)),
            w=data.get("w"),
            refuse=True,
        )


def why_not_settled(said: dict) -> str:
    """Why it is not settled whether the curve of :func:`best_one` is the best,
    or the only best one, by what there is to warn of."""
    from .turnbull import _not_settled

    return _not_settled(said["npmle_reason"], said["free"])


def curves_of(data: "dict[str, Any]", out: dict) -> Any:
    """All the most likely curves of ``data`` (``_best_range.BestCurves``), for
    the one in ``out``."""
    from ._best_range import BestCurves
    from ._npmle_proof import Rows
    from .turnbull import _as_pieces

    read, n, p = _as_pieces(data, out["x"], out["R"])
    return BestCurves(
        Rows(read.lo, read.hi, read.w_lo, read.w_hi, n, len(p)), p
    )


def curve_range(data: "dict[str, Any]") -> CurveRange:
    """The range of the survival among the most likely curves of ``data``."""
    from .turnbull import only_best

    out, said = best_one(data)
    bounds, fault = out["bounds"], ""
    if out["npmle"] == UNDETERMINED:
        fault = why_not_settled(said)
    only = None
    if not fault and out["npmle"] != NOT_UNIQUE:
        only = only_best(data, out["x"], out["R"], MOST_ASKED)[0]
    if only and out["maximum"] == "verified":
        R, yes = out["R"], np.ones(len(out["R"]), dtype=bool)
        ends = Ends(R, R, np.full(len(R), np.nan), yes, yes)
    elif not fault:
        try:
            ends = curves_of(data, out).ends
        except NoRange as why:
            fault = str(why)
    if fault:
        raise ValueError(
            "solve=True gives the range that the survival has among the most "
            f"likely curves, and for these data it is not known: {fault}. "
            + _LEAVE_OUT
        )
    # Each piece ends at the next bound; of several that end at one age the
    # last has the survival past it
    ages = bounds[1:]
    last = np.append(ages[1:] != ages[:-1], True)
    keep = np.flatnonzero(last & np.isfinite(ages))
    return CurveRange(ages[keep], *(np.asarray(v)[keep] for v in ends))
