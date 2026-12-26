"""The distributional fits whose likelihood has no upper limit.

Take a law of a location and a scale, of the life or of its logarithm, the
location and the log of the scale each on a line in the covariate ``z``. Turn
the scale's line about ``z0``, ever steeper: the scale falls to 0 on one side
of ``z0`` and grows without end on the other. The log-likelihood

- rises by ``z0 - z`` a unit of steepness for each failure at ``z`` on the
  near side, if the line of the locations goes through it;
- does not fall for a unit still running there, if the line is above it;
- falls by ``z - z0`` for each failure on the far side, and has a limit for
  each unit still running there;
- does not change with the steepness at ``z0`` itself.

An entry divides by a probability, which can only raise it.

So it has no limit where the first sum is more than the second. The further
off ``z0`` the better, so it is best at the next value of the covariate that
the line of the locations cannot serve. A line serves the failures at two
values of the covariate, if those at each are of one age.

With both parameters on the covariate, that is the only way up there is (of
failures at two values of the covariate or more, each watched from the start):
where there is none, there is a maximum (:func:`has_no_ceiling` is then
``False``, and ``None`` where neither is shown).

With more covariates the lines are planes, and one of ``p + 1`` terms goes
through any ``p + 1`` failures whose covariates are independent. The log of
the scale is then to be negative at none but those, and its sum over the
failures negative. Which failures those are is a search of its own, but one
that ran off has them at its smallest scales, and a peak near a spike often
has: the rest is a linear programme (:func:`_planes`). It shows that there is
no limit, never that there is one.

The search finds a peak away from these spikes: a scale that is 0 at one end
of the covariate is not what anyone means by the model. That peak is the
usual estimate, and the fit's ``maximum`` is ``"local maximum"``, as with an
offset (``univariate/parametric/fitters/no_ceiling.py``).
"""

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

from surpyval.utils.aliases import canonical_name, is_own

#: The laws of a location and a scale, and whether of the life's logarithm.
_LAWS = {
    "Normal": False,
    "Logistic": False,
    "Gumbel": False,
    "GumbelLEV": False,
    "LogNormal": True,
    "LogLogistic": True,
    "Weibull": True,
}
#: The links under which the location (of the logarithm, for the last two)
#: and the log of the scale are on lines.
_LINKS = {
    "LogLogistic": ("log", "log"),
    "Weibull": ("log", "log"),
}
#: The most numbers (rows by columns) the linear programme is asked of: some
#: tenths of a second.
_LARGEST = 100_000
#: How far apart, as a share of what is compared, two numbers must be to be
#: told apart from their rounding.
_CLEAR = 1e-9


def has_no_ceiling(
    dist: Any,
    links: "tuple[str, ...]",
    on: "tuple[npt.NDArray, npt.NDArray]",
    data: Any,
    slopes: npt.NDArray,
) -> "bool | None":
    """Whether the likelihood of the distributional fit of ``dist`` to
    ``data`` has no upper limit, as above: ``None`` where that is not known.
    ``on`` are the columns of the covariates that act on the location and on
    the scale, and ``slopes`` those of the log of the scale (or of its
    inverse) at the fit. Known for the laws and links above alone, and rows of
    failures at known ages, for one covariate with units still running and
    late entries too."""
    name = (canonical_name(dist) or "") if is_own(dist) else ""
    if name not in _LAWS or on[1].size == 0:
        return None
    if tuple(links) != _LINKS.get(name, ("identity", "log")):
        return None
    Z = np.asarray(data.Z, dtype=float)
    c = np.asarray(data.c)
    window = np.asarray(data.t, dtype=float)
    if not np.all(np.isin(c, (0, 1))) or np.any(np.isfinite(window[:, 1])):
        return None
    counts = np.asarray(data._likelihood_counts(), dtype=float)
    x = np.asarray(data.x, dtype=float)
    kept = counts > 0
    y, Z, failed, counts = x[kept], Z[kept], c[kept] == 0, counts[kept]
    if _LAWS[name]:
        if not np.all(y > 0):
            return None
        y = np.log(y)
    if np.union1d(*on).size > 1:
        shown = (
            np.all(failed)
            and Z.size <= _LARGEST
            and _planes(Z[:, on[0]], Z[:, on[1]], counts, slopes)
        )
        return True if shown else None
    z, both = Z[:, on[1][0]], on[0].size == 1
    sides = (z, -z)
    if any(_one_end(y, u, failed, counts, both, True) for u in sides):
        return True
    late = np.any(np.isfinite(window[:, 0]))
    if not both or late or np.unique(z[failed]).size < 2:
        return None
    # (nor any that rounding could have hidden)
    if any(_one_end(y, u, failed, counts, both, False) for u in sides):
        return None
    return False


def _planes(
    location: npt.NDArray,
    scale: npt.NDArray,
    counts: npt.NDArray,
    slopes: npt.NDArray,
) -> bool:
    """Whether a way up is found on which the plane of the locations goes
    through the failures of the smallest scales at the fit (or of the largest,
    as ``slopes`` may be of the inverse). ``location`` and ``scale`` are the
    covariates of each, a row to a failure."""
    n = len(counts)

    def terms(Z: npt.NDArray) -> npt.NDArray:
        away = Z - Z.mean(axis=0)
        size = np.max(np.abs(away), axis=0)
        return np.column_stack(
            [np.ones(n), away / np.where(size > 0, size, 1)]
        )

    A, L = terms(scale), terms(location)
    rates = counts @ A / np.sum(counts)
    order = np.argsort(scale @ slopes)
    for nearest in (order, order[::-1]):
        served: list[int] = []
        for i in nearest:
            trial = [*served, int(i)]
            if np.linalg.matrix_rank(L[trial], tol=1e-6) == len(trial):
                served = trial
            if len(served) == L.shape[1]:
                break
        rest = np.ones(n, dtype=bool)
        rest[served] = False
        found = linprog(
            rates,
            A_ub=-A[rest],
            b_ub=np.zeros(int(rest.sum())),
            bounds=[(-1, 1)] * A.shape[1],
            method="highs",
        )
        if found.status != 0:
            continue
        rise = A @ found.x
        # (the programme is solved to a tolerance: raised by what is short of
        # it, none of the rest is below 0)
        rise -= min(0.0, float(np.min(rise[rest], initial=0.0)))
        gain = -float(counts @ rise)
        if gain > _CLEAR * float(counts @ np.abs(rise)):
            return True
    return False


def _one_end(
    y: npt.NDArray,
    z: npt.NDArray,
    failed: npt.NDArray,
    counts: npt.NDArray,
    slopes: bool,
    sure: bool,
) -> bool:
    """Whether it has none with the scale falling to 0 at the low end of
    ``z``; ``slopes``, whether the line of the locations may slope. What
    rounding could make either way is not counted if ``sure``, and is
    otherwise."""
    clear = _CLEAR if sure else -_CLEAR
    values = np.unique(z)
    for last, pivot in zip(values[:-1], values[1:]):
        near = z <= last
        if not _a_line_serves(y[near], z[near], failed[near], slopes, sure):
            return False
        gains = np.sum((counts * (pivot - z))[near & failed])
        costs = np.sum((counts * (z - pivot))[~near & failed])
        if gains > costs + clear * (gains + costs):
            return True
    # (every failure on one line: the scale falls to 0 at them all)
    return bool(np.any(failed)) and _a_line_serves(y, z, failed, slopes, sure)


def _a_line_serves(
    y: npt.NDArray,
    z: npt.NDArray,
    failed: npt.NDArray,
    slopes: bool,
    sure: bool = True,
) -> bool:
    """Whether a line (level, unless it ``slopes``) goes through every
    failure and through or above every unit still running."""
    if not np.any(failed):
        return True
    # (ages are compared as they are; with a line of other ages, clear of its
    # rounding)
    clear = _CLEAR * float(np.max(np.abs(y)))
    at, first = np.unique(z[failed], return_index=True)
    ages = y[failed][first]
    running, level = z[~failed], y[~failed]
    same = 0.0 if sure else clear
    if np.any(np.abs(y[failed] - ages[np.searchsorted(at, z[failed])]) > same):
        return False
    if np.ptp(ages) <= same and np.all(level <= ages[0] + same):
        return True
    if not slopes or (sure and at.size > 2):
        return False
    margin = clear if sure else -clear
    if at.size > 1:
        slope = (ages[-1] - ages[0]) / (at[-1] - at[0])
        off = np.abs(ages - ages[0] - slope * (at - at[0]))
        line = ages[0] + slope * (running - at[0])
        return bool(np.all(off <= clear) and np.all(level < line - margin))
    # Through the failures at one value, above the units on either side
    away = running - at[0]
    rise = level - ages[0]
    if np.any(rise[away == 0] > same):
        return False
    # (what is lost is of the ages, not of their differences)
    rise = rise + margin
    past, before = away > 0, away < 0
    least = np.max(rise[past] / away[past], initial=-np.inf)
    most = np.min(rise[before] / away[before], initial=np.inf)
    return bool(least < most)
