r"""Each cause of a joint fit by itself: what it says of the causes together.

With windows the causes are fitted together. The search starts from each
cause fitted alone, to its own failures, with a unit that failed in a window
from another cause as one still running when the window opened. As every
other cause's survival is at most 1, the chance of a row is at most the
product, over the causes, of what these rows give each: the likelihood of the
causes together is at most the product of those of the causes alone. So

- if every cause alone has a best law, and its likelihood falls to 0 at every
  edge, so does that of the causes together, and there is a best answer
  (:func:`every_cause_alone`), if its slope cannot go to 0 either: a failure of
  the cause is at a known age or in a window that opens after the start;
- that a cause alone has none does *not* say that the causes together have
  none: another cause's window may have to end where this one's law would
  gather. This is said (:func:`proven_none`) only where moving this one
  cause's law to its edge takes the chance of every row to the highest that it
  can be, whatever the laws of the others.

**The law gathers at an age** :math:`\tau`. A failure of this cause then has
the chance that the other causes leave it, their survival at :math:`\tau`,
where the product above has it at the *start* of the window. So only if every
window of this cause opens at the one age :math:`\tau_0`, and gathering just
after it is as good: every other unit was last known to be running at
:math:`\tau_0` or before, every other cause's window has ended by then, and
every window of a cause not known contains it. No other law of this cause does
as well, whatever the others' laws: there is no best answer. With a failure
from this cause at the known age :math:`\tau` it is enough that every row
allows this cause to fail there, that no other cause's window starts there
or later, and that every cause's support has begun by then: the density has no
upper limit, and nothing else falls to 0. (Of a window that opens before
:math:`\tau` another cause keeps the part up to :math:`\tau`, if it can
come so soon: a Weibull beside a Normal, with ages below 0, cannot.)

**The law spreads to the same chance at every age.** Where the cause's
failures were all found at a first inspection, and no row's cause is missing,
its law can tend to one by which a share :math:`p` fails at once and the rest
never. Each row's chance is then exactly the product above. If the cause alone
is best there, so are the causes together, and no law of the family is it.

**An Exponential's rate grows without end** where every unit was found failed
from this cause, or from one not known, at its first inspection.

**All the laws at once** (:func:`together`). Where every law is a location and
a scale on one axis, stretching the axis about an age :math:`\tau` gives other
laws of the families, and leaves which cause comes first, and whether before
:math:`\tau`, as it is. So if one age is in every unit's window, and none was
still running then, stretching any laws far enough about it gives higher ones:
no laws are best. And if every unit was looked at at one age only, found failed
or running, the data say no more than the chance of each cause by then. Laws of
any shapes reach the best chances, if each can be moved along the ages: there
is no single best answer. Where some law gives a chance to the ages before the
window that all units failed in, none are: that chance costs, and gets as near
to 0 as one likes with the shares as they are.

**The law gathers inside the last window** (:func:`in_the_last_window`). Of two
causes, let all the failures of one be in the last window, which no unit is
known to have outlived. The chance of its failures there is a mean of the
other's survival over the ages of the window: put it all at the age at which
the other's survival is that mean. No row loses, and the others' gain.

The theorems are in ``docs/proofs/multistate.rst``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.competing_risks.labels import label_mask
from surpyval.utils import is_missing_event
from surpyval.utils.aliases import own_name

#: Families of one parameter, a rate, with all of the support open to it.
_RATES = ("Exponential", "Rayleigh")
#: Families that are a location and a scale on the log of the age, or on the
#: age itself, with a log-concave density.
SCALES = {
    "Weibull": "log",
    "LogNormal": "log",
    "LogLogistic": "log",
    "Normal": "age",
    "Logistic": "age",
    "Gumbel": "age",
    "GumbelLEV": "age",
}

#: Families in which every law can be moved to any later or earlier age: by a
#: factor on the age, or by a shift of it.
_MOVED = (
    *_RATES,
    *SCALES,
    "Gamma",
    "BirnbaumSaunders",
    "InverseGaussian",
    "ExpoWeibull",
    "GeneralizedGamma",
    "GeneralizedF",
    "Gompertz",
)

#: How much of itself a cumulative hazard may still rise by, over the ages of
#: the data, to be nearly one that is all at the start.
_NEARLY_FLAT = 0.1
#: How little of a law outside a window is next to nothing.
_OUTSIDE = 1e-3
#: How far a failure is moved, for rows to start a search from.
_ABOUT = (0.8, 0.9, 1.0, 1.12, 1.25)


class Alone(NamedTuple):
    """The rows as one cause sees them."""

    #: The latest age at which each unit is known to have been running (or
    #: that of its failure), and the end of its window (or that age).
    low: npt.NDArray
    high: npt.NDArray
    #: The cause's own failures, and those from a cause that is not known.
    own: npt.NDArray
    unknown: npt.NDArray
    #: Failures in a window, of any cause, and all failures.
    window: npt.NDArray
    failed: npt.NDArray
    #: When each unit entered.
    entry: npt.NDArray
    n: npt.NDArray


def seen_by(
    label: Any,
    causes: list,
    start: float,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: "npt.NDArray | None",
) -> Alone:
    """The rows as the cause ``label`` sees them, for a law whose support
    begins at ``start``."""
    x, c = np.asarray(x, dtype=float), np.asarray(c)
    xl, xr = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    since = np.full(c.shape, start)
    if entry is not None:
        since = np.maximum(np.asarray(entry, dtype=float), start)
    window = (c == -1) | (c == 2)
    named = np.zeros(c.shape, dtype=bool)
    for k in causes:
        named |= label_mask(e, k)
    low = np.where(c == -1, since, np.maximum(xl, since))
    rows = Alone(
        low,
        np.where(window, xr, xl),
        label_mask(e, label) & (c != 1),
        ~named & (c != 1),
        window,
        c != 1,
        since,
        np.asarray(n, dtype=float),
    )
    # (a unit still running when it entered says nothing)
    says = (c != 1) | (low > since)
    return Alone(*(v[says] for v in rows))


def proven_none(
    dist: Any, rows: Alone, start: float, latest: float = -np.inf
) -> bool:
    """Whether the causes together are proven to have no best answer, because
    of the one that ``rows`` are seen by, whose law is ``dist`` and whose
    support begins at ``start`` (the module docstring); ``latest`` is where
    the support of the last cause to begin does."""
    from surpyval.univariate.parametric._fit_inputs import (
        POINT_MASS_FAMILIES,
    )
    from surpyval.univariate.parametric._maximum_exists import (
        mean_ages,
        meeting_time,
    )

    own, window = rows.own, rows.window
    other = ~own & ~rows.unknown & window
    if not np.any(own):
        return False
    name = own_name(dist)
    if name in _RATES:
        return bool(
            np.all((own | rows.unknown) & window & (rows.low <= rows.entry))
        )
    if dist.discrete or name not in POINT_MASS_FAMILIES:
        return False
    exact = own & ~window
    mine = (own | rows.unknown) & window
    first = float(np.min(rows.high[mine], initial=np.inf))
    if np.any(exact):
        at = rows.high[exact]
        return bool(
            at.min() == at.max()
            and at.min() > max(start, latest)
            and np.all(rows.low <= at.min())
            and at.min() <= first
            and np.all(rows.low[other] < at.min())
        )
    last = float(np.max(np.where(other, rows.high, rows.low)))
    if np.all(rows.low[own] == last) and last < first:
        return True
    if (
        np.any(rows.unknown)
        or np.any(rows.entry > start)
        or np.any(rows.low[own] > start)
        or np.any(rows.low[other] <= start)
    ):
        return False
    scale = SCALES.get(name)
    ranges = _ranges(rows, start)
    if scale is None or np.all(np.isneginf(ranges.start)):
        return False
    # (at one age alone every chance is as good as another: that is a best
    # answer, though not the only one)
    ages = np.where(np.isneginf(ranges.start), ranges.end, ranges.start)
    if np.ptp(ages) == 0 or meeting_time(ranges) is not None:
        return False
    # (means that agree but for rounding decide nothing)
    failed, running, rounding = mean_ages(scale, ranges)
    return running - failed > rounding


#: The refusals of what :func:`together` finds.
TOGETHER = {
    "none": (
        "The likelihood of the causes together has no maximum on this data: "
        "every failure can have been at one age, and laws ever more "
        "concentrated about it explain the data ever better. Provide "
        "failures at known ages, or in windows that do not share an age."
    ),
    "many": (
        "The likelihood of the causes together has no single best answer on "
        "this data: every unit was seen at one age only, and laws of any "
        "shapes fit the shares seen equally well. Provide looks at more than "
        "one age, or fit each cause an Exponential."
    ),
}


def together(
    dists: list,
    causes: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: "npt.NDArray | None",
) -> "str | None":
    """``"none"`` where the causes together are proven to have no best answer,
    and ``"many"`` where they are proven to have no single one, by laws that
    all move at once (the module docstring); else ``None``."""
    names = [own_name(dist) for dist in dists]
    starts = [float(dist.support[0]) for dist in dists]
    rows = seen_by(causes[0], causes, min(starts), x, c, n, e, entry)
    failed = rows.failed
    if not np.any(failed) or np.any(failed & ~rows.window):
        return None
    if entry is not None and np.any(np.asarray(entry) > min(starts)):
        return None
    last = float(np.max(rows.low))
    first = float(np.min(rows.high[failed]))
    scales = {SCALES.get(name) for name in names}
    if len(scales) == 1 and None not in scales and last < first:
        # (windows that are the whole support say nothing of when)
        told = (rows.low > min(starts)) | np.isfinite(rows.high)
        return "none" if np.any(told) else None
    if not all(name in _MOVED for name in names) or not np.isfinite(first):
        return None
    if np.any(rows.high[failed] != first) or np.any(
        rows.low[~failed] != first
    ):
        return None
    c = np.asarray(c)
    opens = np.where(c == 2, _ends(x)[0], -np.inf)[c != 1]
    early = False
    for name, start in zip(names, starts):
        if np.any(opens > start):
            # (this law gives a chance to the ages before the window)
            if name not in SCALES or np.any(opens != opens[0]):
                return None
            early = True
    seen = np.asarray(e, dtype=object)[c != 1]
    if not all(np.any(label_mask(seen, k)) for k in causes):
        # (a move that no unit made: a share of 0, which no law gives)
        return None
    if early or np.all(failed):
        return "none"
    return None if all(name in _RATES for name in names) else "many"


def in_the_last_window(
    dists: list,
    causes: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: "npt.NDArray | None",
) -> Any:
    """The one of two causes, all of whose failures are in the last window,
    that is proven to have no best law beside the other (the module
    docstring); else ``None``."""
    from surpyval.univariate.parametric._fit_inputs import (
        POINT_MASS_FAMILIES,
    )

    names = [own_name(dist) for dist in dists]
    if len(causes) != 2 or not all(name in _MOVED for name in names):
        return None
    for k, dist, name in zip(causes, dists, names):
        start = float(dist.support[0])
        rows = seen_by(k, causes, start, x, c, n, e, entry)
        own = rows.own
        if (
            name not in POINT_MASS_FAMILIES
            or not np.any(own)
            or not np.all(rows.window[own])
            or not np.all(np.isfinite(rows.high[own]))
            or np.any(rows.entry > start)
        ):
            continue
        low, high = rows.low[own][0], rows.high[own][0]
        same = rows.window & (rows.low == low) & (rows.high == high)
        before = ~rows.unknown & (
            np.where(rows.failed, rows.high, rows.low) <= low
        )
        if np.all(same[own]) and np.all(same | before):
            return k
    return None


def refusal(
    dists: list,
    causes: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: "npt.NDArray | None",
) -> "str | None":
    """Why there is proven to be no best answer, or no single one; ``None``
    where it is not proven."""
    data = (x, c, n, e, entry)
    found = together(dists, causes, *data)
    if found:
        return TOGETHER[found]
    edge = in_the_last_window(dists, causes, *data)
    if edge is None:
        latest = max(float(dist.support[0]) for dist in dists)
        for k, dist in zip(causes, dists):
            start = float(dist.support[0])
            rows = seen_by(k, causes, start, *data)
            if proven_none(dist, rows, start, latest):
                edge = k
                break
        else:
            return None
    return (
        "The likelihood of the causes together has no maximum on this data: "
        f"whatever the laws of the others, that of {edge!r} explains the data "
        "ever better as it runs to an edge of its family. " + ADVICE
    )


def gathered(
    models: dict,
    causes: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: "npt.NDArray | None",
) -> list:
    """The causes, by position, whose fitted law lies, but for next to
    nothing, inside a window that holds all their failures: nothing holds its
    spread there."""
    found = []
    for i, k in enumerate(causes):
        model = models[k]
        rows = seen_by(
            k, causes, float(model.dist.support[0]), x, c, n, e, entry
        )
        own = rows.own
        if not np.any(own) or not np.all(rows.window[own]):
            continue
        low, high = np.max(rows.low[own]), np.min(rows.high[own])
        if low < high:
            within = np.diff(np.ravel(model.ff(np.array([low, high]))))[0]
            if within > 1.0 - _OUTSIDE:
                found.append(i)
    return found


def can_run_off(dists: list) -> bool:
    """Whether a law of one of the families can be seen to have run off to an
    age, or to the start or never (:func:`runs_off_to`,
    :func:`at_once_or_never`): one of a location and a slope."""
    return any(own_name(dist) in SCALES for dist in dists)


def runs_off_to(
    dists: list,
    params: list,
    ages: npt.NDArray,
    neg_ll: Callable[[npt.NDArray], float],
    at_the_most: bool = False,
) -> "list[tuple[int, float]]":
    """The laws of a fit that have run off to a single age, by position, each
    with the age: laws of a location and a slope that lie, but for a
    thousandth, within a tenth of an age (or of the spread of the
    ``ages`` of the data), and by which the likelihood is no lower when they
    are ten and a hundred times as steep, the chance to fail by that age held.
    ``neg_ll`` is of all the parameters together.

    Where the fit is ``at_the_most`` that there is (:func:`at_a_limit`), which
    is no peak, it is asked once, of laws ten times as steep, and a likelihood
    lower by 1e-4 will do: the other laws are held, and have yet to give way,
    and the integrals of a law a hundred times as steep can be worse."""
    slack, by = (1e-4, (10.0,)) if at_the_most else (1e-6, (10.0, 100.0))
    found = []
    level = neg_ll(np.concatenate(params))
    for k, (dist, p) in enumerate(zip(dists, params)):
        axis = SCALES.get(own_name(dist))
        if axis is None:
            continue
        low, middle, high = np.ravel(
            dist.qf(np.array([5e-4, 0.5, 0.9995]), *p)
        )
        size = middle if axis == "log" else float(np.ptp(ages))
        if not 0 < high - low < 0.1 * size:
            continue
        # (the age of the data that it gathers about, if there is one)
        near = float(ages[np.argmin(np.abs(ages - middle))])
        at = near if low <= near <= high else float(middle)
        steeper = [_steeper(own_name(dist), p, at, times) for times in by]
        ends = [
            neg_ll(np.concatenate([*params[:k], q, *params[k + 1 :]]))
            for q in steeper
        ]
        if all(end <= level + slack for end in ends):
            found.append((k, at))
    return found


def at_once_or_never(
    dists: list,
    params: list,
    causes: list,
    rows: tuple,
    neg_ll: float,
) -> "list[tuple[int, float, float]]":
    """The laws of a fit of two causes that have run off to one by which a
    unit fails at the start, with some chance, or never: by position, each
    with that chance and with how much more likely the limit is than the fit,
    whose negative log-likelihood is ``neg_ll``. ``rows`` are
    ``(x, c, n, e, entry)``.

    It is asked of a law of a slope on the logarithm of the age whose
    cumulative hazard is nearly the same from the first age of the data to the
    last, and whose failures were all found at a first look. At the limit such
    a failure has that chance, and every other row what the other cause alone
    gives it times the chance to be spared: no integral is taken. With the
    other law as fitted, the limit has to be no less likely than the fit."""
    found: list = []
    if len(causes) != 2:
        return found
    for k, (dist, p) in enumerate(zip(dists, params)):
        if SCALES.get(own_name(dist)) != "log":
            continue
        rows_k = seen_by(causes[k], causes, 0.0, *rows)
        own, window, n = rows_k.own, rows_k.window, rows_k.n
        low, high = rows_k.low, rows_k.high
        ages = np.concatenate([low, high])
        ages = ages[(ages > 0) & np.isfinite(ages)]
        if (
            not np.any(own)
            or not np.all(window[own] & (low[own] <= 0))
            or np.any(rows_k.entry > 0)
        ):
            continue
        H = np.ravel(dist.Hf(np.array([ages.min(), ages.max()]), *p))
        if not 0 < H[0] <= H[1] <= (1 + _NEARLY_FLAT) * H[0] < np.inf:
            continue
        gone = float(np.ravel(dist.ff(np.array([np.median(ages)]), *p))[0])
        other, q = dists[1 - k], params[1 - k]
        with np.errstate(all="ignore"):
            S0, S1 = (np.ravel(other.sf(v, *q)) for v in (low, high))
            chance = np.where(
                rows_k.failed,
                np.where(window, S0 - S1, np.ravel(other.df(high, *q))),
                S0,
            )
            chance = (1 - gone) * chance
            unknown = rows_k.unknown & window & (low <= 0)
            chance = np.where(unknown, 1 - (1 - gone) * S1, chance)
            chance = np.where(own, gone, chance)
            limit = float(np.sum(n * np.log(chance)))
        if limit >= -neg_ll - 1e-6:
            found.append((k, gone, limit + neg_ll))
    return found


def with_slope(
    dist: Any, p: npt.NDArray, at: float, slope: float
) -> npt.NDArray:
    """The parameters of the law of the family of ``dist`` that has the
    ``slope`` (on its own axis; of the ages in units of ``at``) and the same
    chance to fail by the age ``at`` as with the parameters ``p``, if that is
    between a twentieth and 19 of them. (Not worked out from ``p``, which can
    be at the end of what a number holds.)"""
    name = own_name(dist)
    log = SCALES[name] == "log"
    with np.errstate(all="ignore"):
        gone = float(np.ravel(dist.ff(np.array([at]), *p))[0])
    gone = min(max(gone, 0.05), 0.95) if np.isfinite(gone) else 0.5
    q = np.asarray(dist.fit([0.5 * at, at, 1.5 * at]).params, dtype=float)
    now = q[1] if name in ("Weibull", "LogLogistic") else 1.0 / q[1]
    q = _steeper(name, q, at, (slope if log else slope / abs(at)) / now)
    # (moved to where that chance is at ``at``)
    there = float(np.ravel(dist.qf(np.array([gone]), *q))[0])
    if name in ("Weibull", "LogLogistic"):
        q[0] *= at / there
    else:
        q[0] += np.log(at / there) if log else at - there
    return q


def _steeper(
    name: str, p: npt.NDArray, at: float, times: float
) -> npt.NDArray:
    """The parameters of the family's law with a slope ``times`` as high and
    the same chance to fail by the age ``at``."""
    one, two = float(p[0]), float(p[1])
    if name in ("Weibull", "LogLogistic"):
        # z = two (log at - log one)
        return np.array([at * (one / at) ** (1.0 / times), two * times])
    y = np.log(at) if name == "LogNormal" else at
    return np.array([y - (y - one) / times, two / times])


def _ends(x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    x = np.asarray(x, dtype=float)
    return (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])


def at_a_limit(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: npt.NDArray,
    start: float,
    neg_ll: float,
    near: float = 1e-5,
) -> bool:
    """Whether a fit with ``neg_ll`` has come (as ``near`` as that, for each
    unit) to the most that there is for these windows, which no laws reach:
    every unit was found failed, in windows that are the same or apart, and
    none entered after the ``start``. (The chances of the windows then have a
    sum below 1, and a window's own is shared by the causes.)"""
    c, n = np.asarray(c), np.asarray(n, dtype=float)
    low, high = _ends(x)
    if not np.all((c == 2) & np.isfinite(high)):
        return False
    if np.any(np.asarray(entry) > start):
        return False
    windows = np.unique(np.column_stack([low, high]), axis=0)
    if np.any(windows[1:, 0] < windows[:-1, 1]):
        return False
    most = 0.0
    named = np.array([not is_missing_event(k) for k in e])
    for a, b in windows:
        here = (low == a) & (high == b)
        most += n[here].sum() * np.log(n[here].sum() / n.sum())
        count: dict = {}
        for k, units in zip(e[here & named], n[here & named]):
            count[k] = count.get(k, 0.0) + units
        of = np.array(list(count.values()))
        most += float(np.sum(of * np.log(of / of.sum())))
    return bool(-neg_ll > most - near * max(1.0, n.sum()))


#: What to do about data that :func:`lacks` speaks of.
ADVICE = (
    "Provide failures of that cause at known ages, or in windows that open "
    "at more than one age after the start, or fit it a distribution of one "
    "parameter (Exponential)."
)


def lacks(rows: Alone) -> str:
    """What the data lack for the law of one cause, which alone has no best
    one on them: ``rows`` as it sees them."""
    own = rows.own
    if np.all(rows.window[own] & (rows.low[own] <= rows.entry[own])):
        return "every failure from it was found at a unit's first inspection"
    if np.max(rows.low[own]) <= np.min(rows.high[own]):
        return "one age fits every failure from it"
    return "its failures are at too few distinct ages"


def _ranges(rows: Alone, start: float) -> Any:
    """The ages at which the cause alone can have ended each unit."""
    from surpyval.univariate.parametric._maximum_exists import Ranges

    return Ranges(
        np.where(rows.low > start, rows.low, -np.inf),
        np.where(rows.own, rows.high, np.inf),
        rows.n,
        rows.own,
    )


def spread_out(
    x: npt.NDArray, c: npt.NDArray, own: npt.NDArray, start: float
) -> tuple[npt.NDArray, npt.NDArray]:
    """Rows from which to start the search for a cause that alone has no best
    law: five copies, with its failures (``own``) at the middle of their
    windows and up to a fifth earlier and later, and the others as they are."""
    x = np.asarray(x, dtype=float)
    xl, xr = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    middle = np.where(c == -1, xr, 0.5 * (xl + xr))
    if np.isfinite(start):
        about = [start + (middle - start) * by for by in _ABOUT]
    else:
        ages = middle[np.isfinite(middle)]
        by = 0.2 * float(np.std(ages)) or 0.2 * max(1.0, abs(float(ages[0])))
        about = [middle + by * k for k in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    out = [np.where(own, at, xl) for at in about]
    return np.concatenate(out), np.tile(np.where(own, 0, 1), 5)


def alone_is_enough(dist: Any, rows: Alone, start: float) -> bool:
    """Whether the rows of a cause alone give its likelihood one highest
    point, and one that falls to 0 at every edge."""
    from surpyval.univariate.parametric._maximum_exists import meeting_time

    own = rows.own
    if not np.any(own):
        return False
    name = own_name(dist)
    if name in _RATES:
        since = np.maximum(rows.entry, start)
        return bool(np.any(rows.low > since))
    if name not in SCALES or np.any(rows.entry > start):
        return False
    if not np.any(own & (~rows.window | (rows.low > start))):
        return False
    return meeting_time(_ranges(rows, start)) is None


def every_cause_alone(
    dists: list,
    causes: list,
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    e: npt.NDArray,
    entry: "npt.NDArray | None",
) -> bool:
    """Whether the causes together are proven to have a best answer by what
    each has alone (the module docstring): the location and scale families
    without late entries, the Exponential and the Rayleigh."""
    return all(
        alone_is_enough(
            dist,
            seen_by(k, causes, float(dist.support[0]), x, c, n, e, entry),
            float(dist.support[0]),
        )
        for k, dist in zip(causes, dists)
    )
