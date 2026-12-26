"""One item's recurrent event history, :class:`ItemHistory`; a list of
them is a dataset (:meth:`SurpyvalData.from_items
<surpyval.utils.surpyval_data.SurpyvalData.from_items>`)."""

from __future__ import annotations

from numbers import Number
from typing import TYPE_CHECKING, Any, cast

import numpy as np

__all__ = ["ItemHistory"]


class _ItemRecord:
    """What ``ItemHistory`` and ``ItemLifetime`` share: frozen once
    built, written as JSON, and equal to another record of the same class
    with the same id and the same fields (``_fields``)."""

    if TYPE_CHECKING:
        id: Any
        time_varying_covariates: Any

        def _fields(self) -> dict: ...

        def to_dict(self) -> dict: ...

    def __setattr__(self, name: str, value: Any) -> None:
        frozen_setattr(self, name, value)

    def __setstate__(self, state: dict) -> None:
        frozen_setstate(self, state)

    def to_json(self, filepath: Any = None) -> str | None:
        """The record as strict JSON text (:meth:`to_dict` dumped), or
        written to the file ``filepath``."""
        from surpyval.utils.data_json import dump

        return dump(self.to_dict(), filepath)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        return self.id == other.id and self._compared() == other._compared()

    def __hash__(self) -> int:
        return hash((self.id, hashable(self._compared())))

    def _compared(self) -> dict:
        return comparable(self._fields(), self.time_varying_covariates)

    def _as_dict(self) -> bool:
        # A record pickled before #930 has no _tvc_dict: its schedule
        # showed as a dict.
        return getattr(self, "_tvc_dict", True)


class ItemHistory(_ItemRecord):
    """
    One repairable item's history: its failures, observed exactly, found
    in an interval or known only to have happened before an age, how long
    it was watched, the window in which it could be seen, and its
    covariates. Ages are the item's own age (time since new or first
    observed). A list of them makes a dataset:
    ``SurpyvalData.from_items([pump, fan, ...])``, which every recurrent
    ``fit`` takes.

    Parameters
    ----------
    id : hashable
        The item's id (``.id``).
    observed : array like, optional
        The ages at which it failed (a single failure may be a number;
        repeat an age for simultaneous failures).
    right_censored : scalar, optional
        Its age at the end of observation (when it was last checked), at
        or after every failure. Left out, observation is taken to have
        ended at its last failure.
    interval_censored : array like, optional
        ``[lower, upper]`` pairs: failures found between two ages, such as
        a last good and a failed inspection.
    interval_censored_counts : scalar or array like, optional
        How many failures each interval holds: one number for every
        interval or one per interval (default 1; an interval counted 0 is
        left out).
    left_censored : scalar, optional
        An age before which (since the start of observation) failures
        happened at unknown times, such as the first inspection.
    left_censored_counts : scalar, optional
        How many failures happened before ``left_censored`` (default 1).
    left_truncation : scalar, optional
        The age at which the item came under observation: failures before
        it are not known.
    right_truncation : scalar, optional
        The age by which it failed, which is why it is in the data (right
        truncation: the data hold only items that failed by then, such as
        a repair or warranty-claim database). It is not the end of
        observation, which is ``right_censored`` (else the last failure),
        and may come before or after it; watched to it or beyond, the item
        has a failure at or before it.
    covariates : scalar, array like or dict, optional
        Its covariates, constant over its history: a number, a row, or
        ``{name: value}`` (a pandas Series too), which names them
        (``covariate_names``); ``covariates`` is then the row of values,
        in that order.
    observed_event_types, interval_censored_event_types : optional
        What each failure was (a failure mode or cause, for the
        cause-specific models): one type for every entry of the list, or
        one per entry.
    left_censored_event_types : optional
        The type of the failures counted by ``left_censored``.
    time_varying_covariates : dict, StepSchedule or CovariatePath, optional
        Covariates that change over its history: ``{age: values}``, each
        value holding from its age on; a
        :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`;
        or a continuously varying
        :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`.
        Each must start at or before the start of observation
        (``left_truncation``, else 0): nothing says what they were before
        their first age. A dict is kept as a ``StepSchedule``, and shown
        as the dict. No recurrent model uses them yet (#905): every fit
        refuses data that has them.

    initial_state : optional
        The state the item was in when it came under observation (at
        ``left_truncation``, else age 0), for multi-state models; needed
        once any change of state is given.
    observed_states : dict, optional
        ``{age: state}``: changes of state seen as they happened.
    interval_censored_states : array like, optional
        ``[lower, upper, state]`` rows: a change into ``state`` somewhere
        between two inspections.
    left_censored_states : dict, optional
        ``{age: state}``: already in ``state`` at the first look, ``age``,
        having changed into it since the start of observation (at most
        one, before every other change).

    attributes : dict, optional
        ``{name: value}``, what describes the item without being fitted
        (a site, a product line: any values), for ``data.groupby(name)``
        and ``data.select(where={name: value})``.
    unit : str, optional
        The unit its ages are in (``"hours"``, ``"km"``), a label kept
        with the record: a dataset takes it from its records, which must
        agree, and ``fit(data)`` gives it to the model.

    Notes
    -----
    Event types, given for some failures, are needed for all of them (the
    end of observation has none). Changes of state are the item's path
    through its states: each into a state other than the one it was in,
    in order of age and not overlapping, and within its observation; the
    end of observation (``right_censored``, needed where there are no
    failures) is the age up to which it was seen in its last state. No
    fit reads the states of these records yet (#887), and
    ``SurpyvalData.from_items`` refuses them: give a multi-state fit rows,
    one per stay in a state (``SurpyvalData(x, s=state, e=entered, i=i)``).
    ``markers`` (repeated measurements, #891) are reserved for joint models
    of histories; a lifetime's record, ``ItemLifetime``, takes them now.

    Examples
    --------
    >>> from surpyval import ItemHistory, SurpyvalData
    >>> pump = ItemHistory(
    ...     "P1",
    ...     observed=[420, 1310],
    ...     interval_censored=[[2100, 2300]],
    ...     interval_censored_counts=2,
    ...     right_censored=2600,
    ... )
    >>> fan = ItemHistory("F1", observed=[800], right_censored=3000)
    >>> data = SurpyvalData.from_items([pump, fan])
    >>> data.i
    array(['P1', 'P1', 'P1', 'P1', 'F1', 'F1'], dtype=object)
    >>> data.c.tolist(), data.n.tolist()
    ([0, 0, 2, 1, 0, 1], [1, 1, 2, 1, 1, 1])
    """

    def __init__(
        self,
        id: Any,
        observed: Any = None,
        right_censored: Any = None,
        *,
        interval_censored: Any = None,
        interval_censored_counts: Any = None,
        left_censored: Any = None,
        left_censored_counts: Any = None,
        left_truncation: Any = None,
        right_truncation: Any = None,
        covariates: Any = None,
        time_varying_covariates: Any = None,
        observed_event_types: Any = None,
        interval_censored_event_types: Any = None,
        left_censored_event_types: Any = None,
        initial_state: Any = None,
        observed_states: dict | None = None,
        interval_censored_states: Any = None,
        left_censored_states: dict | None = None,
        attributes: Any = None,
        unit: Any = None,
        **unknown: Any,
    ) -> None:
        if unknown:
            from surpyval.utils.record_keywords import (
                HISTORY_ALIASES,
                accepted_names,
                refuse_unknown_keywords,
            )

            refuse_unknown_keywords(
                "ItemHistory",
                unknown,
                accepted_names(ItemHistory.__init__, "self"),
                HISTORY_ALIASES,
            )
        item = checked_id(id)
        self.id = item
        ages = _ages(item, "observed", observed)
        types = _event_types(
            item,
            "observed_event_types",
            observed_event_types,
            len(ages),
            "observed",
        )
        order = np.argsort(ages, kind="stable")
        self.observed = ages[order]
        self.observed_event_types = None if types is None else types[order]
        self.right_censored = _age(item, "right_censored", right_censored)
        intervals = _intervals(item, interval_censored)
        counts = _counts(
            item,
            "interval_censored_counts",
            interval_censored_counts,
            len(intervals),
            allow_zero=True,
        )
        types = _event_types(
            item,
            "interval_censored_event_types",
            interval_censored_event_types,
            len(intervals),
            "interval_censored",
        )
        order = np.lexsort((intervals[:, 1], intervals[:, 0]))
        keep = counts[order] > 0
        (
            self.interval_censored,
            self.interval_censored_counts,
            self.interval_censored_event_types,
        ) = _merged_inspections(
            intervals[order][keep],
            counts[order][keep],
            None if types is None else types[order][keep],
        )
        self.left_censored = _age(item, "left_censored", left_censored)
        if left_censored_counts is not None and left_censored is None:
            raise ValueError(
                f"Item {item!r}: 'left_censored_counts' was given without "
                "'left_censored', the age the failures happened before."
            )
        self.left_censored_counts = (
            None
            if self.left_censored is None
            else int(
                _counts(
                    item,
                    "left_censored_counts",
                    (
                        1
                        if left_censored_counts is None
                        else left_censored_counts
                    ),
                    1,
                    allow_zero=False,
                )[0]
            )
        )
        left_types = _event_types(
            item,
            "left_censored_event_types",
            left_censored_event_types,
            0 if self.left_censored is None else 1,
            "left_censored",
        )
        self.left_censored_event_types = (
            None if left_types is None else left_types[0]
        )
        self.left_truncation = _age(item, "left_truncation", left_truncation)
        self.right_truncation = _age(
            item, "right_truncation", right_truncation
        )
        self.covariates, self.covariate_names = _covariates(item, covariates)
        self.attributes = _attributes(item, attributes)
        self.unit = _unit(item, unit)
        (
            self.time_varying_covariates,
            self._first_change,
            self._tvc_dict,
        ) = _time_varying(item, time_varying_covariates)
        if self.has_event_types:
            # A kind of failure given without types is of types not
            # recorded: masked causes.
            if self.observed_event_types is None:
                self.observed_event_types = np.full(
                    len(self.observed), None, dtype=object
                )
            if self.interval_censored_event_types is None:
                self.interval_censored_event_types = np.full(
                    len(self.interval_censored), None, dtype=object
                )
        self.initial_state = initial_state
        self.state_changes = _state_changes(
            item,
            observed_states,
            interval_censored_states,
            left_censored_states,
            0.0 if self.left_truncation is None else self.left_truncation,
        )
        self._check()
        freeze(self)

    def attribute(self, name: str) -> Any:
        """The value of the attribute ``name`` (``attributes={name:
        value}``, what describes the item without being fitted: a site, a
        batch); None where the item does not have it.
        ``data.select(where={"site": "North"})`` keeps the items of one
        site, and ``data.groupby("site")`` splits the data by it."""
        if self.attributes is None:
            return None
        return self.attributes.get(name)

    def covariate(self, name: str) -> float:
        """The value of the covariate ``name`` (where the covariates are
        named, ``covariates={name: value}``): NaN where it was not
        recorded. ``data.select(where=lambda item: item.covariate("site")
        == 1)`` keeps the items of one site."""
        return covariate_value(self, name)

    # -- checks -------------------------------------------------------------

    def _check_inspections(self) -> None:
        """Each event type's failures are consistent: its inspections'
        windows do not overlap, no failure of it is seen at an age inside
        one, and its count before a first look comes before its other
        failures. Different types may overlap: they can be found by
        different inspections (a monthly look for leaks, a yearly teardown
        for wear). A history without types is one type."""
        item = self.id
        groups: dict = {}

        def key(kind: Any) -> Any:
            return ("type", kind) if self.has_event_types else ("all",)

        observed_types = self.observed_event_types
        for k, age in enumerate(self.observed):
            kind = None if observed_types is None else observed_types[k]
            groups.setdefault(key(kind), {"points": [], "windows": []})[
                "points"
            ].append(float(age))
        interval_types = self.interval_censored_event_types
        for k, (lower, upper) in enumerate(self.interval_censored):
            kind = None if interval_types is None else interval_types[k]
            groups.setdefault(key(kind), {"points": [], "windows": []})[
                "windows"
            ].append((float(lower), float(upper)))
        left_key = key(self.left_censored_event_types)
        for group_key, group in groups.items():
            of = (
                f" of type {group_key[1]!r}"
                if self.has_event_types and group_key[1] is not None
                else (" of unrecorded type" if self.has_event_types else "")
            )
            windows = sorted(group["windows"])
            for (lo_a, hi_a), (lo_b, hi_b) in zip(windows, windows[1:]):
                if lo_b < hi_a:
                    raise ValueError(
                        f"Item {item!r}: its failures{of} counted between "
                        f"inspections overlap, [{lo_a:g}, {hi_a:g}] and "
                        f"[{lo_b:g}, {hi_b:g}]: a type's counts are of its "
                        "own inspections, which follow one another. (Windows "
                        "of different types may overlap; with the types "
                        "removed they would count the same time twice: fit "
                        "each type with for_event_type, or a cause-specific "
                        "model.)"
                    )
            for age in group["points"]:
                inside = [(lo, hi) for lo, hi in windows if lo < age <= hi]
                if inside:
                    lo, hi = inside[0]
                    raise ValueError(
                        f"Item {item!r}: a failure{of} at {age:g} is inside "
                        f"the inspection window [{lo:g}, {hi:g}] that counts "
                        "the failures of its type, so it would be counted "
                        "twice."
                    )
            if self.left_censored is not None and group_key == left_key:
                later = [*group["points"], *(lo for lo, _ in windows)]
                if later and self.left_censored > min(later):
                    raise ValueError(
                        f"Item {item!r}: left_censored "
                        f"({self.left_censored:g}) counts the failures{of} "
                        "before an age, so it must be at or before its "
                        f"other failures{of} (the first at {min(later):g})."
                    )

    @property
    def has_event_types(self) -> bool:
        """Whether this item's failures carry event types."""
        return (
            self.observed_event_types is not None
            or self.interval_censored_event_types is not None
            or self.left_censored_event_types is not None
        )

    def _check(self) -> None:
        item = self.id
        self._check_inspections()
        events = [*self.observed, *self.interval_censored.ravel()]
        if self.left_censored is not None:
            events.append(self.left_censored)
        if not events and self.right_censored is None:
            raise ValueError(
                f"Item {item!r} has no failures and no end of observation: "
                "give at least one"
                + (
                    " (a path through states needs the age up to which it "
                    "was seen, right_censored)."
                    if self.state_changes
                    else "."
                )
            )
        self._check_states()
        tl, tr = self.left_truncation, self.right_truncation
        if tl is not None and tr is not None and not tl < tr:
            raise ValueError(
                f"Item {item!r}: left_truncation ({tl:g}) must be below "
                f"right_truncation ({tr:g})."
            )
        last = max(events) if events else None
        end = self.right_censored
        if end is not None and last is not None and end < last:
            raise ValueError(
                f"Item {item!r}: the end of observation, {end:g}, is before "
                f"its last failure, {last:g}: right_censored is the age when "
                "the item was last checked, at or after every failure."
            )
        seen_to = end if end is not None else last
        if tr is not None and seen_to is not None and seen_to >= tr:
            # Watched to tr or beyond, the failure that put it in the data
            # is seen (#924)
            known = [*self.observed, *self.interval_censored[:, 1]]
            if self.left_censored is not None:
                known.append(self.left_censored)
            if not any(age <= tr for age in known):
                raise ValueError(
                    f"Item {item!r} is right truncated at {tr:g} (in the "
                    "data because it failed by then) and was watched to "
                    f"{seen_to:g}, but has no failure at or before "
                    f"{tr:g}. If right_truncation was meant as the end of "
                    "its observation, that is right_censored."
                )
        if tl is not None:
            early = [
                *self.observed[self.observed <= tl],
                *self.interval_censored[self.interval_censored[:, 0] < tl, 0],
            ]
            if self.left_censored is not None and self.left_censored <= tl:
                early.append(self.left_censored)
            if end is not None and end <= tl:
                early.append(end)
            if early:
                raise ValueError(
                    f"Item {item!r} has a failure or end at {min(early):g}, "
                    f"at or before it came under observation at "
                    f"{tl:g} (left_truncation): it is observed over "
                    "(left_truncation, ...], so nothing can happen at or "
                    "before that age."
                )
        if self._first_change is not None:
            start = 0.0 if tl is None else tl
            first = self._first_change
            if first > start:
                raise late_covariates(item, first, start)

    @property
    def observed_states(self) -> dict:
        """``{age: state}``, the changes of state seen as they happened."""
        return {u: st for k, _, u, st in self.state_changes if k == "observed"}

    @property
    def interval_censored_states(self) -> list:
        """``[lower, upper, state]`` rows, the changes between two
        inspections."""
        return [
            [lo, u, st]
            for k, lo, u, st in self.state_changes
            if k == "interval_censored"
        ]

    @property
    def left_censored_states(self) -> dict:
        """``{age: state}``, a state already reached at the first look."""
        return {
            u: st for k, _, u, st in self.state_changes if k == "left_censored"
        }

    def state_at(self, age: Any) -> Any:
        """
        The state the item was in at ``age``, where it is known: from the
        start of observation, through each change, to the end of
        observation. None where it is not known: before observation starts,
        after it ends, or between two inspections across which it changed
        (or before a first look, for a left censored state).

        Examples
        --------
        >>> from surpyval import ItemHistory
        >>> u = ItemHistory(
        ...     "U1",
        ...     initial_state="healthy",
        ...     observed_states={900: "degraded"},
        ...     interval_censored_states=[[1000, 1500, "failed"]],
        ...     right_censored=2000,
        ... )
        >>> [u.state_at(age) for age in (500, 950, 1200, 1800)]
        ['healthy', 'degraded', None, 'failed']
        """
        if self.initial_state is None:
            raise ValueError(f"Item {self.id!r} has no states.")
        age = _age(self.id, "age", age)
        start = 0.0 if self.left_truncation is None else self.left_truncation
        end = self._end()
        if age < start or (end is not None and age > end):
            return None
        state = self.initial_state
        for kind, lower, upper, new in self.state_changes:
            if age >= upper:
                state = new
            elif kind != "observed" and age > lower:
                return None
            else:
                break
        return state

    def _last_failure(self) -> float | None:
        """The age of its last failure (the upper end of a count), or
        None."""
        ages = [*self.observed, *self.interval_censored[:, 1]]
        if self.left_censored is not None:
            ages.append(self.left_censored)
        return float(max(ages)) if ages else None

    def _end(self) -> float | None:
        """Where its observation ends: right_censored, else its last
        failure (#924)."""
        if self.right_censored is not None:
            return self.right_censored
        return self._last_failure()

    @property
    def has_states(self) -> bool:
        """Whether this item's path through states is given."""
        return self.initial_state is not None

    def _check_states(self) -> None:
        item = self.id
        changes = self.state_changes
        if changes and self.initial_state is None:
            raise ValueError(
                f"Item {item!r}: changes of state were given without "
                "'initial_state', the state it was in when it came under "
                "observation."
            )
        if self.initial_state is None:
            return
        state = self.initial_state
        previous_end = -np.inf
        for kind, lower, upper, new in changes:
            if kind == "left_censored" and previous_end > -np.inf:
                raise ValueError(
                    f"Item {item!r}: left_censored_states counts a change "
                    "before the first look, so it must come before every "
                    "other change of state."
                )
            if new == state:
                raise ValueError(
                    f"Item {item!r}: a change into {new!r} at "
                    f"{_when(kind, lower, upper)} is from {new!r} itself; a "
                    "change of state is into another state."
                )
            if lower < previous_end or (
                kind == "observed" and lower == previous_end
            ):
                raise ValueError(
                    f"Item {item!r}: its changes of state overlap or are out "
                    f"of order at {_when(kind, lower, upper)}: each must "
                    "follow the one before."
                )
            state, previous_end = new, upper
        tl = self.left_truncation
        for kind, lower, upper, new in changes:
            if tl is not None and (
                lower < tl or (kind == "observed" and lower <= tl)
            ):
                raise ValueError(
                    f"Item {item!r}: the change into {new!r} at "
                    f"{_when(kind, lower, upper)} is not after it came under "
                    f"observation ({tl:g}, left_truncation)."
                )
        end = self.right_censored
        if changes and end is not None and end < changes[-1][2]:
            raise ValueError(
                f"Item {item!r}: the end of observation, {end:g}, is before "
                f"its last change of state, {changes[-1][2]:g}."
            )
        last = self._last_failure()
        if (
            changes
            and end is None
            and last is not None
            and (changes[-1][2] > last)
        ):
            # Without right_censored it was watched until its last failure
            raise ValueError(
                f"Item {item!r}: a change of state is seen at "
                f"{changes[-1][2]:g}, after its observation ended at its "
                f"last failure ({last:g}): give right_censored, the age it "
                "was last seen."
            )

    # -- rows for the dataset ----------------------------------------------

    def _rows(self) -> tuple[list, list, list, list]:
        """``([lower, upper] rows, c, n, event types)`` in handle_xicn's
        layout (the end of observation has no type: None)."""
        x: list = []
        c: list = []
        n: list = []
        e: list = []
        if self.left_censored is not None:
            x.append([self.left_censored, self.left_censored])
            c.append(-1)
            n.append(self.left_censored_counts)
            e.append(self.left_censored_event_types)
        observed_types = (
            [None] * len(self.observed)
            if self.observed_event_types is None
            else list(self.observed_event_types)
        )
        for age, kind in zip(self.observed, observed_types):
            x.append([age, age])
            c.append(0)
            n.append(1)
            e.append(kind)
        interval_types = (
            [None] * len(self.interval_censored)
            if self.interval_censored_event_types is None
            else list(self.interval_censored_event_types)
        )
        for (lower, upper), count, kind in zip(
            self.interval_censored,
            self.interval_censored_counts,
            interval_types,
        ):
            x.append([lower, upper])
            c.append(2)
            n.append(int(count))
            e.append(kind)
        if self.right_censored is not None:
            x.append([self.right_censored, self.right_censored])
            c.append(1)
            n.append(1)
            e.append(None)
        return x, c, n, e

    # -- updates (each returns a new, checked ItemHistory) ----------------

    def clone(self, id: Any = None, **changes: Any) -> ItemHistory:
        """
        A copy of this history, under the id ``id`` (else the same id),
        with any of its arguments replaced by ``changes``.

        Examples
        --------
        >>> from surpyval import ItemHistory
        >>> pump = ItemHistory("P1", observed=[420, 1310], right_censored=2600)
        >>> pump.clone("P2", right_censored=3000)
        ItemHistory(
            'P2',
            observed=[420.0, 1310.0],
            right_censored=3000.0
        )
        """
        fields = self._fields()
        fields.update(changes)
        return ItemHistory(self.id if id is None else id, **fields)

    def extend(self, age: Any) -> ItemHistory:
        """This history, seen working up to ``age``: its end of
        observation moved later (at or after its last event).

        >>> from surpyval import ItemHistory
        >>> ItemHistory("P1", observed=[420], right_censored=600).extend(900)
        ItemHistory(
            'P1',
            observed=[420.0],
            right_censored=900.0
        )
        """
        age = _age(self.id, "age", age)
        if self.right_censored is not None and age < self.right_censored:
            raise ValueError(
                f"Item {self.id!r}: extend moves the end of observation "
                f"later, but {age:g} is before its end, "
                f"{self.right_censored:g}."
            )
        return self.clone(right_censored=age)

    def _after_event(self, fields: dict, age: float) -> dict:
        # An event after the end of observation was seen, so the item was
        # watched until it: the end moves to it.
        end = fields.get("right_censored")
        if end is not None and age > end:
            fields["right_censored"] = age
        return fields

    def add_failure(self, age: Any, event_type: Any = None) -> ItemHistory:
        """This history with another failure at ``age``, of ``event_type``
        (where its failures have types; left out, its type was not recorded:
        a masked cause).

        >>> from surpyval import ItemHistory
        >>> pump = ItemHistory("P1", observed=[420], right_censored=600)
        >>> pump.add_failure(700).right_censored
        700.0
        """
        age = _age(self.id, "age", age)
        fields = self._fields()
        fields["observed"] = [*fields.get("observed", []), age]
        if self.has_event_types or event_type is not None:
            fields["observed_event_types"] = [
                *fields.get(
                    "observed_event_types",
                    (
                        [None] * len(self.observed)
                        if self.observed_event_types is None
                        else list(self.observed_event_types)
                    ),
                ),
                event_type,
            ]
        return ItemHistory(self.id, **self._after_event(fields, age))

    def update_covariates(self, age: Any, values: Any) -> ItemHistory:
        """This history with its time-varying covariates taking ``values``
        from ``age`` on (a step added to its schedule; a first schedule
        starts at ``age``, which must then be at or before the start of
        observation)."""
        steps = _with_step(
            self.id,
            self.time_varying_covariates,
            age,
            values,
            self._as_dict(),
        )
        return self.clone(time_varying_covariates=steps)

    # -- display and comparison ---------------------------------------------

    def _fields(self) -> dict:
        """The arguments that rebuild this history, without the defaults."""
        out: dict = {}
        if len(self.observed):
            out["observed"] = self.observed.tolist()
        if self.observed_event_types is not None and len(self.observed):
            out["observed_event_types"] = self.observed_event_types.tolist()
        if self.right_censored is not None:
            out["right_censored"] = self.right_censored
        if len(self.interval_censored):
            out["interval_censored"] = self.interval_censored.tolist()
            if (self.interval_censored_counts != 1).any():
                out["interval_censored_counts"] = (
                    self.interval_censored_counts.tolist()
                )
            if self.interval_censored_event_types is not None:
                out["interval_censored_event_types"] = (
                    self.interval_censored_event_types.tolist()
                )
        if self.left_censored is not None:
            out["left_censored"] = self.left_censored
            if self.left_censored_counts != 1:
                out["left_censored_counts"] = self.left_censored_counts
            if self.left_censored_event_types is not None:
                out["left_censored_event_types"] = (
                    self.left_censored_event_types
                )
        for name in ("left_truncation", "right_truncation"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        if self.covariates is not None:
            out["covariates"] = _covariate_field(
                self.covariates, self.covariate_names
            )
        if self.attributes is not None:
            out["attributes"] = dict(self.attributes)
        if self.unit is not None:
            out["unit"] = self.unit
        if self.time_varying_covariates is not None:
            out["time_varying_covariates"] = _schedule_field(
                self.time_varying_covariates, self._as_dict()
            )
        if self.initial_state is not None:
            out["initial_state"] = self.initial_state
        observed = {
            u: st for k, _, u, st in self.state_changes if k == "observed"
        }
        if observed:
            out["observed_states"] = observed
        intervals = [
            [lo, u, st]
            for k, lo, u, st in self.state_changes
            if k == "interval_censored"
        ]
        if intervals:
            out["interval_censored_states"] = intervals
        left = {
            u: st for k, _, u, st in self.state_changes if k == "left_censored"
        }
        if left:
            out["left_censored_states"] = left
        return out

    def to_dict(self) -> dict:
        """
        The record as a dictionary of plain Python values (strict JSON
        when dumped): its ``"class"``, ``"id"`` and the arguments that
        rebuild it, as :meth:`from_dict` reads them. A tuple id or event
        type is written as ``{"tuple": [...]}``; a step schedule of
        time-varying covariates by its ages and values; a
        ``CovariatePath`` is refused.

        Examples
        --------
        >>> from surpyval import ItemHistory
        >>> ItemHistory("B7", observed=[1820]).to_dict()
        {'class': 'ItemHistory', 'id': 'B7', 'observed': [1820.0]}
        """
        from surpyval.utils.data_json import record_dict

        return record_dict(self)

    @classmethod
    def from_dict(cls, record_dict: dict) -> ItemHistory:
        """The record back from its :meth:`to_dict` dictionary, checked
        as one built from its arguments.

        >>> from surpyval import ItemHistory
        >>> item = ItemHistory("B7", observed=[1820])
        >>> ItemHistory.from_dict(item.to_dict()) == item
        True
        """
        from surpyval.utils.data_json import record_from_dict

        return record_from_dict(cls, record_dict)

    @classmethod
    def from_json(cls, source: Any) -> ItemHistory:
        """The record back from JSON text (a string starting with ``{``)
        or the file holding it.

        >>> from surpyval import ItemHistory
        >>> item = ItemHistory("B7", observed=[1820])
        >>> ItemHistory.from_json(item.to_json()) == item
        True
        """
        from surpyval.utils.data_json import load

        return cls.from_dict(load(source))

    def __repr__(self) -> str:
        """One line where it fits in 79 columns, else one argument per
        line."""
        fields = self._fields()
        one = (
            "ItemHistory("
            + ", ".join(
                [repr(self.id), *(f"{k}={v!r}" for k, v in fields.items())]
            )
            + ")"
        )
        if len(one) <= 79:
            return one
        lines = "".join(f",\n    {k}={v!r}" for k, v in fields.items())
        return f"ItemHistory(\n    {self.id!r}{lines}\n)"


# -- validation helpers -----------------------------------------------------


def _not_a_date(item: Any, name: str, value: Any) -> None:
    """Refuse a date or a duration for an age, saying how to convert it."""
    import datetime

    values = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
    for v in values:
        if isinstance(v, (datetime.timedelta, np.timedelta64)):
            raise ValueError(
                f"Item {item!r}: '{name}' is a duration; ages are numbers. "
                "Convert it to the unit you work in, e.g. "
                "duration / pd.Timedelta(hours=1) for hours (and give "
                "unit='hours' to the fit)."
            )
        if isinstance(v, (datetime.date, np.datetime64)):
            raise ValueError(
                f"Item {item!r}: '{name}' is a date; ages are numbers, "
                "measured from when the item was new (or first observed). "
                "Subtract its start date and convert, e.g. "
                "(date - installed) / pd.Timedelta(days=1) for days (or "
                "surpyval.utils.dates_to_durations for start and end "
                "dates)."
            )


def _ages(item: Any, name: str, value: Any) -> np.ndarray:
    """A list of finite ages (a number is a list of one; None, none)."""
    if value is None:
        return np.empty(0)
    _not_a_date(item, name, value)
    try:
        arr = np.atleast_1d(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        raise ValueError(f"Item {item!r}: '{name}' must be numbers.")
    if arr.ndim != 1:
        raise ValueError(f"Item {item!r}: '{name}' must be a list of ages.")
    if not np.isfinite(arr).all():
        raise ValueError(f"Item {item!r}: '{name}' ages must be finite.")
    return arr


def _age(item: Any, name: str, value: Any) -> float | None:
    """One finite age, or None."""
    if value is None:
        return None
    if type(value) in (float, int):
        # The common case, without the array machinery (#932)
        age = float(value)
        if not np.isfinite(age):
            raise ValueError(f"Item {item!r}: '{name}' must be finite.")
        return age
    _not_a_date(item, name, value)
    if np.ndim(value) != 0:
        raise ValueError(f"Item {item!r}: '{name}' must be one age.")
    try:
        age = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Item {item!r}: '{name}' must be a number.")
    if not np.isfinite(age):
        raise ValueError(f"Item {item!r}: '{name}' must be finite.")
    return age


def _intervals(item: Any, value: Any) -> np.ndarray:
    """``(k, 2)`` finite ``[lower, upper]`` pairs with lower < upper."""
    if value is None:
        return np.empty((0, 2))
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"Item {item!r}: 'interval_censored' must be numbers."
        )
    if arr.size == 0:
        return np.empty((0, 2))
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"Item {item!r}: 'interval_censored' must be [lower, upper] "
            "pairs; for a single interval, [[lower, upper]]."
        )
    if not np.isfinite(arr).all():
        raise ValueError(
            f"Item {item!r}: 'interval_censored' ages must be finite (an "
            "interval open at the top is the end of observation, "
            "right_censored)."
        )
    if (arr[:, 0] >= arr[:, 1]).any():
        raise ValueError(
            f"Item {item!r}: each interval in 'interval_censored' needs "
            "lower < upper."
        )
    return arr


def _counts(
    item: Any, name: str, value: Any, k: int, allow_zero: bool
) -> np.ndarray:
    """``k`` whole-number counts: 1 each where not given, one for all, or
    one each."""
    if value is None:
        return np.ones(k, dtype=int)
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"Item {item!r}: '{name}' must be whole numbers.")
    if arr.ndim == 0:
        arr = np.full(k, float(arr))
    elif arr.ndim != 1 or len(arr) != k:
        raise ValueError(
            f"Item {item!r}: '{name}' must be one count for all, or one per "
            f"interval ({k}); got {np.shape(value)}."
        )
    least = 0 if allow_zero else 1
    if not np.isfinite(arr).all() or (arr < least).any() or (arr % 1).any():
        raise ValueError(
            f"Item {item!r}: '{name}' must be whole numbers, {least} or more."
        )
    return arr.astype(int)


def _covariate_row(
    item: Any, name: str, value: Any, missing: bool = False
) -> np.ndarray | None:
    """A 1-D row of covariates, or None: finite numbers, or, where
    ``missing``, NaN (or None) for a value not recorded (#929)."""
    if value is None:
        return None
    try:
        row = np.atleast_1d(np.asarray(value, dtype=float))
    except (TypeError, ValueError):
        raise ValueError(f"Item {item!r}: '{name}' must be numbers.")
    allowed = np.isfinite(row) | (np.isnan(row) if missing else False)
    if row.ndim != 1 or not np.all(allowed):
        raise ValueError(
            f"Item {item!r}: '{name}' must be one finite number or a row "
            "of them"
            + (" (NaN, or None, for one not recorded)." if missing else ".")
        )
    return row


def _covariates(item: Any, value: Any) -> tuple:
    """A record's covariates and their names: ``(row, None)`` for a
    number or a row; ``(row, names)`` for ``{name: value}`` or a pandas
    Series, the row in the order of the names; ``(None, None)``."""
    if type(value).__name__ == "Series":
        value = dict(value.items())
    if not isinstance(value, dict):
        return _covariate_row(item, "covariates", value, missing=True), None
    names = list(value)
    if not names:
        raise ValueError(f"Item {item!r}: 'covariates' is an empty dict.")
    bad = [name for name in names if not isinstance(name, str) or not name]
    if bad:
        raise ValueError(
            f"Item {item!r}: covariate names must be text; got {bad!r}."
        )
    several = [name for name in names if np.ndim(value[name]) != 0]
    if several:
        raise ValueError(
            f"Item {item!r}: each named covariate is one number; "
            f"{several!r} are not."
        )
    row = _covariate_row(
        item, "covariates", [value[k] for k in names], missing=True
    )
    return row, tuple(names)


def _attributes(item: Any, value: Any) -> dict | None:
    """A record's attributes, ``{name: value}``: names are text, values
    anything (None for one not known); a pandas Series is read as a
    dict. Kept as a plain dict, which the record's fields give back."""
    if value is None:
        return None
    if type(value).__name__ == "Series":
        value = dict(value.items())
    if not isinstance(value, dict):
        raise ValueError(
            f"Item {item!r}: 'attributes' must be a dict {{name: value}}; "
            f"got {type(value).__name__}."
        )
    bad = [k for k in value if not isinstance(k, str) or not k]
    if bad:
        raise ValueError(
            f"Item {item!r}: attribute names must be text; got {bad!r}."
        )
    out = {}
    for k, v in value.items():
        v = item_id(v)
        if v is not None and not isinstance(v, str):
            try:
                hash(v)
            except TypeError:
                raise ValueError(
                    f"Item {item!r}: attribute {k!r} must be a value the "
                    f"data can group by (text, a number, a tuple); got "
                    f"{v!r}."
                )
            if isinstance(v, float) and v != v:
                v = None
        out[k] = v
    return out


def _unit(item: Any, unit: Any) -> str | None:
    """A record's unit, as the models store it (:func:`normalise_unit`,
    the label as typed): text, or None."""
    from surpyval.utils.units import normalise_unit

    if unit is None:
        return None
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError(
            f"Item {item!r}: 'unit' is the name of the unit its ages are "
            f"in ('hours', 'km', 'cycles'); got {unit!r}."
        )
    return normalise_unit(unit)


def units_of(records: list, unit: Any, what: str) -> str | None:
    """The unit of a dataset built from ``records``: the records' unit,
    which must agree (refused naming the items and units otherwise), and
    must agree with ``unit`` where that is given; ``unit`` alone where
    the records have none; None where neither (#945). Labels are
    compared with :func:`~surpyval.utils.units.same_unit` (``"h"`` and
    ``"hours"`` agree); the dataset keeps ``unit`` where it is given,
    else the first record's label, as typed."""
    from surpyval.utils.units import normalise_unit, same_unit

    given = normalise_unit(unit)
    found: dict = {}
    for record in records:
        if record.unit is not None and not any(
            same_unit(record.unit, u) for u in found
        ):
            found[record.unit] = record.id
    if len(found) > 1:
        raise ValueError(
            f"The {what} are in different units: "
            + ", ".join(
                f"item {item!r} in {u!r}"
                for u, item in list(found.items())[:3]
            )
            + ". A dataset is in one unit: convert the ages first."
        )
    if not found:
        return given
    ((held, item),) = found.items()
    if given is not None and not same_unit(given, held):
        raise ValueError(
            f"unit={unit!r} was given, but the {what} are in {held!r} "
            f"(item {item!r}): a dataset is in one unit."
        )
    return held if given is None else given


def _covariate_field(row: np.ndarray, names: tuple | None) -> Any:
    """A record's covariates as given back: ``{name: value}`` where they
    are named, else the row as a list."""
    # A missing value as None, so the record equals (and hashes as) itself
    values = [None if np.isnan(v) else v for v in row.tolist()]
    if names is None:
        return values
    return dict(zip(names, values))


def covariate_value(record: Any, name: str) -> float:
    """``record``'s covariate ``name`` (NaN where it was not recorded)."""
    if record.covariates is None:
        raise ValueError(f"Item {record.id!r} has no covariates.")
    names = record.covariate_names
    if names is None:
        raise ValueError(
            f"The covariates of item {record.id!r} have no names: read them "
            "by column, covariates[j], or name them with covariates={name: "
            "value}."
        )
    if name not in names:
        raise ValueError(
            f"Item {record.id!r} has no covariate {name!r}; its covariates "
            f"are {list(names)!r}."
        )
    return float(record.covariates[names.index(name)])


def covariate_names_of(items: list) -> list | None:
    """The covariate names of a dataset's records: None where none are
    named; the first record's names where all are named with the same
    names (in any order); refused otherwise."""
    have = [item for item in items if item.covariates is not None]
    named = [item.covariate_names is not None for item in have]
    if not any(named):
        return None
    if not all(named):
        unnamed = [i.id for i, n in zip(have, named) if not n]
        raise ValueError(
            "Covariates are named for some items but not for "
            f"{unnamed!r}: name them for every item (covariates={{name: "
            "value}) or for none."
        )
    first = have[0]
    for item in have[1:]:
        if set(item.covariate_names) != set(first.covariate_names):
            raise ValueError(
                f"Item {item.id!r} has covariates "
                f"{sorted(item.covariate_names)!r} and item {first.id!r} "
                f"has {sorted(first.covariate_names)!r}: every item needs "
                "the same covariates."
            )
    return list(first.covariate_names)


def covariate_row_in(item: Any, names: list | None) -> np.ndarray:
    """``item``'s covariates in the order of ``names`` (as they are, where
    ``names`` is None)."""
    if names is None or item.covariate_names is None:
        return item.covariates
    where = {name: j for j, name in enumerate(item.covariate_names)}
    return item.covariates[[where[name] for name in names]]


def _time_varying(item: Any, value: Any) -> tuple[Any, float | None, bool]:
    """The time-varying covariates as a StepSchedule or CovariatePath,
    the age they start at (checked against the start of observation;
    None where they have a value at every age), and whether they were
    given as a ``{age: values}`` dict; ``(None, None, False)`` where not
    given."""
    from surpyval.univariate.regression.tvc_path import CovariatePath
    from surpyval.univariate.regression.tvc_schedule import StepSchedule

    if value is None:
        return None, None, False
    if isinstance(value, StepSchedule):
        # A copy of its own: a schedule shared with the caller used to
        # change the record, and its hash, when the caller changed it
        # (#927).
        return (
            StepSchedule(
                np.array(value.edges), np.array(value.Z), value.period
            ),
            value.start,
            False,
        )
    if isinstance(value, CovariatePath):
        start = value.start
        return value, (start if np.isfinite(start) else None), False
    if not isinstance(value, dict) or not value:
        raise ValueError(
            f"Item {item!r}: 'time_varying_covariates' must be a dict "
            "{age: values} (the values holding from each age on), a "
            "StepSchedule or a CovariatePath."
        )
    # An age of -inf: the value held since -inf (#952).
    ages = np.array(
        [
            (
                -np.inf
                if _is_minus_inf(a)
                else _age(item, "time_varying_covariates", a)
            )
            for a in value
        ]
    )
    rows = [
        _covariate_row(item, "time_varying_covariates", v)
        for v in value.values()
    ]
    if len({len(row) for row in rows}) > 1:  # type: ignore[arg-type]
        raise ValueError(
            f"Item {item!r}: every age's 'time_varying_covariates' must have "
            "the same number of values."
        )
    order = np.argsort(ages)
    schedule = StepSchedule.from_changepoints(
        # Every row is an array: None comes only with missing=True.
        ages[order],
        np.vstack(cast("list[np.ndarray]", rows))[order],
    )
    return schedule, float(ages.min()), True


def _is_minus_inf(value: Any) -> bool:
    try:
        return np.ndim(value) == 0 and float(value) == -np.inf
    except (TypeError, ValueError):
        return False


def late_covariates(item: Any, first: float, start: float) -> ValueError:
    """The refusal of time-varying covariates that start at ``first``,
    after the start of observation, ``start`` (#930)."""
    return ValueError(
        f"Item {item!r}: its time-varying covariates start at age "
        f"{first:g}, after the start of its observation ({start:g}): "
        f"give their values from {start:g} on (a schedule's first "
        f"change-point at or before {start:g}), as nothing says what they "
        f"were before {first:g}."
    )


def _schedule_field(schedule: Any, as_dict: bool) -> Any:
    """The time-varying covariates as given: a schedule given as a
    ``{age: values}`` dict (``as_dict``) as the dict that rebuilds it, and
    anything else (a StepSchedule, a CovariatePath) as itself (#930)."""
    from surpyval.univariate.regression.tvc_schedule import StepSchedule

    if (
        as_dict
        and isinstance(schedule, StepSchedule)
        and schedule.period is None
    ):
        return {
            float(age): row.tolist()
            for age, row in zip(schedule.edges[:-1], schedule.Z)
        }
    return schedule


def _event_types(
    item: Any, name: str, value: Any, k: int, kind: str
) -> np.ndarray | None:
    """``k`` event types as an object array: one for all, or one each;
    None where not given."""
    if value is None:
        return None
    if k == 0 and kind == "left_censored":
        raise ValueError(
            f"Item {item!r}: '{name}' was given without 'left_censored'."
        )
    # One type for all: text, a tuple (one label, as a gap's id is) or a
    # scalar; a list may mix text and tuples, which np.ndim cannot take
    if isinstance(value, (str, bytes, tuple)) or (
        not isinstance(value, (list, np.ndarray)) and np.ndim(value) == 0
    ):
        types = np.empty(k, dtype=object)
        types[:] = [value] * k
    else:
        listed = list(value)
        if len(listed) != k:
            raise ValueError(
                f"Item {item!r}: '{name}' must be one type for every entry "
                f"of '{kind}', or one per entry ({k}); got {len(listed)}."
            )
        types = np.empty(k, dtype=object)
        types[:] = listed
    # A missing type (None, NaN, pandas NA, "") is a failure whose type was
    # not recorded: a masked cause, None. A numpy string or number (from a
    # DataFrame) is kept as the plain value it holds.
    types[:] = [None if missing_type(t) else item_id(t) for t in types]
    return types


def _merged_inspections(
    intervals: np.ndarray, counts: np.ndarray, types: np.ndarray | None
) -> tuple:
    """One count per inspection window and type: the same window given
    twice for one type (two seals found at one inspection) is one count of
    both."""
    merged: dict = {}
    for k, (lower, upper) in enumerate(intervals):
        kind = None if types is None else types[k]
        key = (float(lower), float(upper), kind)
        merged[key] = merged.get(key, 0) + int(counts[k])
    if len(merged) == len(intervals):
        return intervals, counts, types
    keys = list(merged)
    out_types = None
    if types is not None:
        out_types = np.empty(len(keys), dtype=object)
        out_types[:] = [kind for _, _, kind in keys]
    return (
        np.array([[lo, hi] for lo, hi, _ in keys], dtype=float).reshape(-1, 2),
        np.array([merged[k] for k in keys]),
        out_types,
    )


def missing_type(value: Any) -> bool:
    """Whether an event type is missing: None, NaN, pandas NA or an empty
    string (a blank cell)."""
    if isinstance(value, str):
        return value.strip() == ""
    if value is None:
        return True
    if type(value) in (int, float):
        return value != value
    from surpyval.utils.data_formats import is_missing_event

    return is_missing_event(value)


def _state_label(item: Any, name: str, state: Any) -> Any:
    """A state label: anything but None."""
    if state is None:
        raise ValueError(
            f"Item {item!r}: '{name}' cannot hold None as a state."
        )
    return state


def _state_changes(
    item: Any,
    observed: dict | None,
    intervals: Any,
    left: dict | None,
    start: float,
) -> list:
    """The changes of state as ``(kind, lower, upper, state)``, sorted by
    age; an observed change has ``lower == upper``, a left censored one
    runs from the start of observation."""
    changes: list = []
    for name, value in (
        ("observed_states", observed),
        ("left_censored_states", left),
    ):
        if value is None:
            continue
        if not isinstance(value, dict):
            raise ValueError(
                f"Item {item!r}: '{name}' must be a dict {{age: state}}."
            )
        kind = name[: -len("_states")]
        for age, state in value.items():
            age = _age(item, name, age)
            changes.append(
                (
                    kind,
                    age if kind == "observed" else start,
                    age,
                    _state_label(item, name, state),
                )
            )
    if left is not None and len(left) > 1:
        raise ValueError(
            f"Item {item!r}: 'left_censored_states' holds at most one change "
            "(the state at the first look)."
        )
    if intervals is not None:
        for row in intervals:
            try:
                lower, upper, state = row
            except (TypeError, ValueError):
                raise ValueError(
                    f"Item {item!r}: 'interval_censored_states' must be "
                    "[lower, upper, state] rows."
                )
            lower = _age(item, "interval_censored_states", lower)
            upper = _age(item, "interval_censored_states", upper)
            if not lower < upper:  # type: ignore[operator]
                raise ValueError(
                    f"Item {item!r}: each row of 'interval_censored_states' "
                    "needs lower < upper."
                )
            changes.append(
                (
                    "interval_censored",
                    lower,
                    upper,
                    _state_label(item, "interval_censored_states", state),
                )
            )
    changes.sort(key=lambda change: (change[2], change[1]))
    return changes


def _when(kind: str, lower: float, upper: float) -> str:
    """Where a change of state happened, for a message."""
    if kind == "observed":
        return f"{upper:g}"
    if kind == "left_censored":
        return f"before {upper:g}"
    return f"({lower:g}, {upper:g}]"


def _with_step(
    item: Any, schedule: Any, age: float, values: Any, as_dict: bool
) -> Any:
    """``schedule`` (None, or a StepSchedule without a period) with its
    values from ``age`` on replaced by ``values``: as the
    ``{age: values}`` dict that builds it where there was none or it was
    given as one (``as_dict``), else as a StepSchedule."""
    from surpyval.univariate.regression.tvc_schedule import StepSchedule

    if schedule is not None and not (
        isinstance(schedule, StepSchedule) and schedule.period is None
    ):
        kind = type(schedule).__name__
        if isinstance(schedule, StepSchedule):
            kind += " with a period"
        raise ValueError(
            f"Item {item!r}: update_covariates adds a step to a step "
            f"schedule; its covariates are a {kind}, so give the whole path "
            "with clone(time_varying_covariates=...)."
        )
    steps = {} if schedule is None else _schedule_field(schedule, True)
    age = float(age)
    steps = {a: v for a, v in steps.items() if a < age}
    row = _covariate_row(item, "values", values)
    steps[age] = row.tolist()  # type: ignore[union-attr]
    if schedule is None or as_dict:
        return steps
    return StepSchedule.from_changepoints(list(steps), list(steps.values()))


def item_id(item: Any) -> Any:
    """An item's id as a plain Python value (a numpy number or string as
    the int, float or str it holds), so that ids from numpy or pandas and
    ids typed in compare and sort alike."""
    return item.item() if isinstance(item, np.generic) else item


def checked_id(item: Any) -> Any:
    """An item's id (:func:`item_id`), refused where it could not name an
    item (#931): a missing value (None, NaN, pandas NA, a blank string),
    which cannot say which item a record is, or an unhashable one (a
    list, a dict), which no dataset could look up or hash."""
    item = item_id(item)
    if missing_type(item):
        raise ValueError(
            f"An item needs an id (its name or number); got {item!r}, "
            "which is missing."
        )
    try:
        hash(item)
    except TypeError:
        raise ValueError(
            f"An item's id must be text, a number or a tuple of them, "
            f"which a dataset can look up; got {item!r}, "
            f"{_an(type(item).__name__)}."
        )
    return item


def _an(word: str) -> str:
    """'a list', 'an ItemHistory'."""
    return ("an " if word[:1].lower() in "aeiou" else "a ") + word


def _kind_of(item: Any) -> str:
    return (
        "text"
        if isinstance(item, str)
        else "a number" if isinstance(item, Number) else type(item).__name__
    )


def check_item_ids(ids: list, record: str) -> None:
    """Refuse ids of mixed kinds (text and numbers: '1' and 1 could not be
    told apart) and an id given twice (each item has one record), counting
    once, in linear time."""
    from collections import Counter

    first: dict = {}
    for i in ids:
        first.setdefault(_kind_of(i), i)
    if len(first) > 1:
        examples = list(first.items())[:2]
        raise ValueError(
            "The item ids must all be of one kind (all text or all "
            "numbers): ids "
            + " and ".join(f"{i!r} ({kind})" for kind, i in examples)
            + " are mixed, and '1' and 1 could not be told apart."
        )
    repeated = sorted(repr(i) for i, k in Counter(ids).items() if k > 1)
    if repeated:
        raise ValueError(
            f"Each item needs one {record}; given more than once: "
            + ", ".join(repeated)
            + "."
        )


def freeze(obj: Any) -> None:
    """Make a record's arrays read-only and its attributes fixed: a record
    is checked when made, and changed only through clone and the update
    methods, which make (and check) a new one."""
    for value in vars(obj).values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
        elif type(value).__name__ == "StepSchedule":
            value.edges.flags.writeable = False
            value.Z.flags.writeable = False
    object.__setattr__(obj, "_frozen", True)


def frozen_setstate(obj: Any, state: dict) -> None:
    """A record unpickled or deep-copied, fixed again: its arrays come
    back writeable, which let a copy be changed in place (#927)."""
    for name, value in state.items():
        object.__setattr__(obj, name, value)
    freeze(obj)


def frozen_setattr(obj: Any, name: str, value: Any) -> None:
    if getattr(obj, "_frozen", False):
        raise AttributeError(
            f"{type(obj).__name__} records are fixed once made: for a "
            "changed one use clone(...) or an update method, which return "
            "a new, checked record."
        )
    object.__setattr__(obj, name, value)


def comparable(fields: dict, schedule: Any) -> dict:
    """A record's ``fields`` with its time-varying covariates as the
    ``schedule`` it keeps, for equality and hashing: equal however they
    were given (a dict, or the StepSchedule it makes), and compared by
    contents (#930)."""
    if schedule is None:
        return fields
    return {**fields, "time_varying_covariates": schedule}


def hashable(value: Any) -> Any:
    """``value`` (a record's fields) as something hashable."""
    if type(value).__name__ == "StepSchedule":
        # By contents, as it compares.
        return (
            "StepSchedule",
            tuple(value.edges.tolist()),
            hashable(value.Z.tolist()),
            value.period,
        )
    if isinstance(value, dict):
        return tuple(sorted((k, hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(hashable(v) for v in value)
    return value
