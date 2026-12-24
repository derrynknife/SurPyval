"""Panel counts split by cause: the data form shared by
:class:`CauseSpecificPanelCountMCF` and
:class:`CauseSpecificPanelCountRegression`.

The rows are one per inspection and cause: ``x`` the inspection's time,
``i`` the unit, ``e`` the cause and ``n`` the number of its events found
since the unit's previous inspection. The causes of one unit share its
inspections, so they become one :class:`~surpyval.recurrent.panel_count`
panel per cause, all with the same rows (inspections) and units, and a
resample of the units is one draw read by every cause's panel.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resampling
from surpyval.recurrent.panel_count import (
    _Panel,
    _panel_data,
    _panel_rows,
    _unit_covariates,
)
from surpyval.serialisation import to_native
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
    ordered_labels,
)
from surpyval.utils.data_formats import is_missing_event
from surpyval.utils.recurrent_utils import item_label
from surpyval.utils.surpyval_data import refuses_surpyval_data_with
from surpyval.utils.validation import check_option

#: What an inspection with no row for a cause means.
UNLISTED = ("refuse", "zero")

_refuses_data = refuses_surpyval_data_with(
    "CauseSpecificPanelCountMCF and CauseSpecificPanelCountRegression take "
    "arrays of visits and counts, not a SurpyvalData: one row per "
    "inspection and cause, x the inspection times, e the cause, n the "
    "number of its events found since the unit's previous inspection (0 "
    "where none were found), i the unit. A SurpyvalData's rows are events "
    "or stretches of a unit's history, and its n counts identical units "
    "(at least 1), so an inspection that found nothing has no row in it. "
    "Pass the arrays to fit, or the columns to fit_from_df; for the times "
    "of the events themselves, CauseSpecificMCF.fit(data) and the other "
    "cause-specific recurrent models take a SurpyvalData."
)


class CausePanels(NamedTuple):
    """The causes and each one's panel, in the causes' order. The panels
    differ only in their counts."""

    event_types: list
    panels: list[_Panel]

    def resampling(self, refit: Callable[[list[_Panel]], Any]) -> Resampling:
        """The case bootstrap: the units drawn with replacement, each with
        all its inspections and the counts of every cause at them, and
        ``refit`` given every cause's panel of the one draw."""
        first = self.panels[0]
        return Resampling(
            np.ones(first.unit.size),
            lambda resample: refit(
                [panel.resampled(resample.drawn) for panel in self.panels]
            ),
            units=first.unit,
        )

    def describe(self) -> str:
        """The line of a repr that says what was fitted."""
        first = self.panels[0]
        counts = ", ".join(
            f"{cause!r} {int(panel.n.sum())}"
            for cause, panel in zip(self.event_types, self.panels)
        )
        return (
            f"Data: {first.n_units} units, {first.x.size} inspections; "
            f"events counted: {counts}"
        )

    def raw(self, k: int) -> dict[str, Any]:
        """The arguments of the single-cause fit of the ``k``-th cause."""
        panel = self.panels[k]
        i = panel.ids[panel.unit] if panel.ids_given else None
        out = {"x": panel.x, "i": i, "n": panel.n}
        if panel.Z is not None:
            out["Z"] = panel.Z[panel.unit]
        return out

    def to_dict(self) -> dict[str, Any]:
        """The data: the inspections once, and each cause's counts."""
        first = self.raw(0)
        ids = first["i"]
        return {
            "event_types": to_native(list(self.event_types)),
            "x": first["x"].tolist(),
            "i": None if ids is None else [to_native(v) for v in ids],
            "n": [panel.n.tolist() for panel in self.panels],
        }

    @classmethod
    def from_dict(cls, d: dict, Z: Any = None) -> CausePanels:
        """The panels of :meth:`to_dict`'s data."""
        return cls(
            [label_from_native(v) for v in d["event_types"]],
            [_panel_data(d["x"], d.get("i"), n, Z) for n in d["n"]],
        )


def _causes(e: Any, rows: int) -> npt.NDArray:
    """``e`` as an object array, one cause per row, ``None`` where it is
    missing."""
    if e is None:
        raise ValueError(
            "e is required: the cause (failure mode) each row's count is "
            "of. Without causes use PanelCountMCF or PanelCountRegression."
        )
    if isinstance(e, str) or not hasattr(e, "__len__"):
        raise ValueError(
            f"e must have one cause per row of x ({rows} rows); got {e!r}."
        )
    values = list(e)
    if len(values) != rows:
        raise ValueError(
            f"e must have one cause per row of x ({rows} rows); got "
            f"{len(values)}."
        )
    out = np.empty(rows, dtype=object)
    for k, value in enumerate(values):
        if is_missing_event(value):
            continue
        value = value.item() if isinstance(value, np.generic) else value
        try:
            hash(value)
        except TypeError:
            raise ValueError(
                "e must hold causes that can be told apart by a label (a "
                f"string, a number, a tuple); got {value!r}."
            ) from None
        out[k] = value
    return out


def _refuse_unknown_cause(n: npt.NDArray, missing: npt.NDArray) -> None:
    unknown = missing & (n > 0)
    if np.any(unknown):
        raise ValueError(
            "{} event(s) on {} row(s) have no cause (e is missing where n > "
            "0). Which cause's mean they belong to is not known, and leaving "
            "them out would make the causes' means too small: give the "
            "causes, or give those rows a label of their own (such as "
            "'unknown'), which is then a cause like the others, whose events "
            "the other causes' means do not count but the total does.".format(
                int(n[unknown].sum()), int(unknown.sum())
            )
        )


def _refuse_repeated(
    x: npt.NDArray,
    e: npt.NDArray,
    ids: npt.NDArray,
    unit: npt.NDArray,
    inspection: npt.NDArray,
    code: npt.NDArray,
) -> None:
    """Refuse two rows for one inspection and cause, and a row that says
    an inspection found nothing (no cause) beside rows with causes."""
    order = np.lexsort((code, inspection))
    a, b = order[:-1], order[1:]
    same = inspection[a] == inspection[b]
    twice = same & (code[a] == code[b])
    clean = same & (code[a] == -1) & ~twice
    for found, what in (
        (
            twice,
            "has two rows for {}: give one row per inspection and cause, "
            "with the count since the previous inspection (add the two "
            "counts).",
        ),
        (
            clean,
            "has a row with no cause beside rows with one: a row with n = 0 "
            "and no cause says that the inspection found nothing of any "
            "cause. Leave that row out, and give each cause its own row.",
        ),
    ):
        if np.any(found):
            k = int(b[np.flatnonzero(found)[0]])
            cause = "no cause" if e[k] is None else f"cause {e[k]!r}"
            raise ValueError(
                "The inspection of unit {} at x = {} ".format(
                    item_label(ids[unit[k]]), x[k]
                )
                + what.format(cause)
            )


def cause_panels(
    x: npt.ArrayLike,
    i: npt.ArrayLike | None,
    n: npt.ArrayLike,
    e: npt.ArrayLike | None,
    unlisted: str,
    Z: npt.ArrayLike | None = None,
) -> CausePanels:
    """Check the rows (see ``CauseSpecificPanelCountMCF.fit``) and make
    each cause's panel from them."""
    check_option("unlisted", unlisted, UNLISTED)
    x_arr, n_arr, ids, unit = _panel_rows(x, i, n)
    causes = _causes(e, x_arr.size)
    missing = np.array([v is None for v in causes], dtype=bool)
    _refuse_unknown_cause(n_arr, missing)
    event_types = ordered_labels(causes)
    if not event_types:
        raise ValueError(
            "No row of e names a cause, so there is no cause to estimate. "
            "Give each count the cause it is of (a cause looked for and "
            "never found has rows with n = 0)."
        )
    code = np.full(x_arr.size, -1)
    for k, cause in enumerate(event_types):
        code[label_mask(causes, cause)] = k
    # The inspections: the distinct (unit, time) pairs, in that order
    order = np.lexsort((x_arr, unit))
    xs, us = x_arr[order], unit[order]
    new = np.r_[True, (xs[1:] != xs[:-1]) | (us[1:] != us[:-1])]
    inspection = np.empty(x_arr.size, dtype=int)
    inspection[order] = np.cumsum(new) - 1
    _refuse_repeated(x_arr, causes, ids, unit, inspection, code)
    at, of = xs[new], us[new]
    counts = np.zeros((len(event_types), at.size))
    listed = np.zeros(counts.shape, dtype=bool)
    named = ~missing
    counts[code[named], inspection[named]] = n_arr[named]
    listed[code[named], inspection[named]] = True
    # An inspection that found nothing lists every cause's 0
    listed[:, inspection[missing]] = True
    if unlisted == "refuse" and not listed.all():
        j, k = (int(v[0]) for v in np.nonzero(~listed.T))
        raise ValueError(
            "{} of the {} counts (one per inspection and cause) have no "
            "row: the inspection of unit {} at x = {} has none for cause "
            "{!r}. Give each inspection one row per cause, with n = 0 where "
            "none of that cause was found (or, where nothing at all was "
            "found, one row with n = 0 and no cause); or pass "
            "unlisted='zero' to read every count not listed as 0, if every "
            "cause was looked for at every inspection. A cause that was not "
            "looked for has an unknown count, not 0: fit PanelCountMCF or "
            "PanelCountRegression to that cause's own inspections.".format(
                int((~listed).sum()),
                listed.size,
                item_label(ids[of[j]]),
                at[j],
                event_types[k],
            )
        )
    Z_rows = None
    if Z is not None:
        Z_rows = _unit_covariates(Z, unit, order, ids)[of]
    i_rows = None if i is None else ids[of]
    return CausePanels(
        event_types,
        [_panel_data(at, i_rows, row, Z_rows) for row in counts],
    )
