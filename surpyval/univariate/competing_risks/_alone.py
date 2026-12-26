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
allows this cause to fail there, and that no other cause's window starts there
or later: the density has no upper limit, and nothing else falls to 0.

**The law spreads to the same chance at every age.** Where the cause's
failures were all found at a first inspection, and no row's cause is missing,
its law can tend to one by which a share :math:`p` fails at once and the rest
never. Each row's chance is then exactly the product above. If the cause alone
is best there, so are the causes together, and no law of the family is it.

**An Exponential's rate grows without end** where every unit was found failed
from this cause, or from one not known, at its first inspection.

The theorems are in ``docs/proofs/multistate.rst``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.competing_risks.labels import label_mask

#: Families of one parameter, a rate, with all of the support open to it.
_RATES = ("Exponential", "Rayleigh")
#: Families that are a location and a scale on the log of the age, or on the
#: age itself, with a log-concave density.
_SCALES = {
    "Weibull": "log",
    "LogNormal": "log",
    "LogLogistic": "log",
    "Normal": "age",
    "Logistic": "age",
    "Gumbel": "age",
    "GumbelLEV": "age",
}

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
    #: Failures in a window, of any cause.
    window: npt.NDArray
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
        since,
        np.asarray(n, dtype=float),
    )
    # (a unit still running when it entered says nothing)
    says = (c != 1) | (low > since)
    return Alone(*(v[says] for v in rows))


def proven_none(dist: Any, rows: Alone, start: float) -> bool:
    """Whether the causes together are proven to have no best answer, because
    of the one that ``rows`` are seen by, whose law is ``dist`` (the module
    docstring)."""
    from surpyval.univariate.parametric._fit_inputs import (
        _POINT_MASS_FAMILIES,
    )
    from surpyval.univariate.parametric._maximum_exists import (
        _mean_ages,
        meeting_time,
    )
    from surpyval.utils.aliases import canonical_name

    own, window = rows.own, rows.window
    other = ~own & ~rows.unknown & window
    if not np.any(own):
        return False
    if getattr(dist, "name", "") in _RATES:
        return bool(
            np.all((own | rows.unknown) & window & (rows.low <= rows.entry))
        )
    if dist.discrete or canonical_name(dist) not in _POINT_MASS_FAMILIES:
        return False
    exact = own & ~window
    mine = (own | rows.unknown) & window
    first = float(np.min(rows.high[mine], initial=np.inf))
    if np.any(exact):
        at = rows.high[exact]
        return bool(
            at.min() == at.max()
            and at.min() > start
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
    scale = _SCALES.get(getattr(dist, "name", ""))
    ranges = _ranges(rows, start)
    if scale is None or np.all(np.isneginf(ranges.start)):
        return False
    # (at one age alone every chance is as good as another: that is a best
    # answer, though not the only one)
    ages = np.where(np.isneginf(ranges.start), ranges.end, ranges.start)
    if np.ptp(ages) == 0 or meeting_time(ranges) is not None:
        return False
    # (means that agree but for rounding decide nothing)
    failed, running, rounding = _mean_ages(scale, ranges)
    return running - failed > rounding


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
    name = getattr(dist, "name", "")
    if name in _RATES:
        since = np.maximum(rows.entry, start)
        return bool(np.any(rows.low > since))
    if name not in _SCALES or np.any(rows.entry > start):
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
