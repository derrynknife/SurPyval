"""The distributional fits of one covariate whose likelihood has no upper
limit.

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

The search finds a peak away from these spikes: a scale that is 0 at one end
of the covariate is not what anyone means by the model. That peak is the
usual estimate, and the fit's ``maximum`` is ``"local maximum"``, as with an
offset (``univariate/parametric/fitters/no_ceiling.py``).
"""

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.aliases import canonical_name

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
#: How far apart, as a share of what is compared, two numbers must be to be
#: told apart from their rounding.
_CLEAR = 1e-9


def has_no_ceiling(
    dist: Any, links: "tuple[str, ...]", on: "tuple[bool, bool]", data: Any
) -> bool:
    """Whether the likelihood of the distributional fit of ``dist`` to
    ``data`` is shown to have no upper limit, as above. ``on`` says whether
    the covariate acts on the location and on the scale. ``False`` where that
    is not known: more covariates than one, another law or link, or rows other
    than failures at known ages and units still running (each watched from the
    start or from an entry)."""
    name = canonical_name(dist) or ""
    if name not in _LAWS or not on[1]:
        return False
    if tuple(links) != _LINKS.get(name, ("identity", "log")):
        return False
    Z = np.asarray(data.Z, dtype=float)
    c = np.asarray(data.c)
    if Z.ndim != 2 or Z.shape[1] != 1 or not np.all(np.isin(c, (0, 1))):
        return False
    if np.any(np.isfinite(np.asarray(data.t, dtype=float)[:, 1])):
        return False
    counts = np.asarray(data._likelihood_counts(), dtype=float)
    x = np.asarray(data.x, dtype=float)
    kept = counts > 0
    y, z, c, counts = x[kept], Z[kept, 0], c[kept], counts[kept]
    if _LAWS[name]:
        if not np.all(y > 0):
            return False
        y = np.log(y)
    return any(
        _one_end(y, side * z, c == 0, counts, on[0]) for side in (1, -1)
    )


def _one_end(
    y: npt.NDArray,
    z: npt.NDArray,
    failed: npt.NDArray,
    counts: npt.NDArray,
    slopes: bool,
) -> bool:
    """Whether it has none with the scale falling to 0 at the low end of
    ``z``; ``slopes``, whether the line of the locations may slope."""
    values = np.unique(z)
    for last, pivot in zip(values[:-1], values[1:]):
        near = z <= last
        if not _a_line_serves(y[near], z[near], failed[near], slopes):
            return False
        gains = np.sum((counts * (pivot - z))[near & failed])
        costs = np.sum((counts * (z - pivot))[~near & failed])
        if gains > costs + _CLEAR * (gains + costs):
            return True
    # (every failure on one line: the scale falls to 0 at them all)
    return bool(np.any(failed)) and _a_line_serves(y, z, failed, slopes)


def _a_line_serves(
    y: npt.NDArray, z: npt.NDArray, failed: npt.NDArray, slopes: bool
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
    if np.any(y[failed] != ages[np.searchsorted(at, z[failed])]):
        return False
    if np.all(ages == ages[0]) and np.all(level <= ages[0]):
        return True
    if not slopes or at.size > 2:
        return False
    if at.size == 2:
        slope = (ages[1] - ages[0]) / (at[1] - at[0])
        line = ages[0] + slope * (running - at[0])
        return bool(np.all(level < line - clear))
    # Through the failures at one value, above the units on either side
    away = running - at[0]
    rise = level - ages[0]
    if np.any(rise[away == 0] > 0):
        return False
    past, before = away > 0, away < 0
    least = np.max(rise[past] / away[past], initial=-np.inf)
    most = np.min(rise[before] / away[before], initial=np.inf)
    if not np.isfinite(most):
        return True
    return bool(least < most - _CLEAR * abs(most))
