"""Starts for a truncated mixture of two components, from its data (#2043).

A mixture's likelihood has many peaks, and which one a search climbs is up
to where it starts. The starts of ``MixtureModel`` cut the lives into two
blocks, which cannot give a component that is mostly outside the windows,
or two that lie across each other, nor any at all where most of the lives
are in one bin. Here a grid of ordinary components is laid over the range
of the lives, and each pair of them is scored at its best weight. That
takes the likelihood of each component once, and no search. They are used
where the fit would otherwise end "unverified" or barely determined.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

from ._rescale_time import moved, time_roles

if TYPE_CHECKING:
    from .mixture_model import MixtureModel

#: How many centres the grid has, from a quarter of the lives' range below
#: them to a quarter above, and the widths at each: the standard deviation
#: of the pseudo-lives a component is fitted to, in halves of that range.
_CENTRES = 9
_WIDTHS = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
#: The pseudo-lives: seven quantiles of the standard normal
_QUANTILES = np.array([-1.47, -0.79, -0.37, 0.0, 0.37, 0.79, 1.47])
#: The shares of the lives in the windows that a pair is scored at.
_SHARES = (0.03, 0.1, 0.25, 0.5, 0.75, 0.9, 0.97)
#: The most rows the pairs are scored on.
_ROWS = 300

#: The least width of a component on exact lives, as a share of their range
#: (:func:`narrow`).
LEAST_WIDTH = 1 / 50


def _on_logs(dist: Any) -> bool:
    """Whether ``dist`` is of positive lives, whose range is that of their
    logs, the same in any unit."""
    return bool(dist.support[0] == 0 and np.isinf(dist.support[1]))


def _axis(dist: Any, times: Any) -> npt.NDArray:
    """The finite ``times`` on the axis of the grid."""
    times = np.ravel(np.asarray(times, dtype=float))
    times = times[np.isfinite(times)]
    return np.log(times[times > 0]) if _on_logs(dist) else times


def _components(dist: Any, low: float, high: float) -> tuple:
    """``(params, places)``: the grid's components, and the place of each
    in it, ``(centre, width)`` by number.

    Each is the member of the family fitted to the pseudo-lives. For a
    family of positive lives, those about one centre are those about
    another times a constant, and so are the members."""
    centres = np.linspace(-0.25, 1.25, _CENTRES) * (high - low) + low
    logs = _on_logs(dist)
    roles = None
    if logs:
        try:
            roles = time_roles(dist)
        except ValueError:
            pass
    params, places = [], []
    for j, width in enumerate(_WIDTHS):
        lives = 0.5 * width * (high - low) * _QUANTILES
        about_1 = None
        for i, centre in enumerate(centres):
            try:
                if roles is None:
                    at = lives + centre
                    member = dist.fit(np.exp(at) if logs else at).params
                else:
                    if about_1 is None:
                        about_1 = dist.fit(np.exp(lives)).params
                    member = moved(about_1, roles, float(np.exp(-centre)))[0]
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
            if np.all(np.isfinite(member)):
                params.append(np.asarray(member, dtype=float))
                places.append((i, j))
    return np.array(params), np.array(places)


def _fewer_rows(data: SurpyvalData) -> SurpyvalData:
    """The data in at most ``_ROWS`` rows, each for as many of the units in
    their order."""
    n = np.asarray(data.n, dtype=float)
    if len(n) <= _ROWS:
        return data
    ends = np.cumsum(n)
    at = np.searchsorted(ends, (np.arange(_ROWS) + 0.5) * ends[-1] / _ROWS)
    rows, counts = np.unique(at, return_counts=True)
    return SurpyvalData(
        x=data.x[rows], c=data.c[rows], n=counts, t=data.t[rows]
    )


def two_component_starts(model: MixtureModel, count: int) -> list[tuple]:
    """The ``count`` best pairs of the grid's components for the data of
    ``model``, a truncated mixture of two components, as ``(w, params)``.
    A pair beside a better one, each component a step away or less, is
    passed over: it would climb the same peak."""
    dist = model.dist
    seen = _axis(dist, np.concatenate([np.ravel(v) for v in _times(model)]))
    if not seen.size or not np.ptp(seen) > 0:
        return []
    rows = copy.copy(model)
    rows.data = data = _fewer_rows(model.data)
    n = np.asarray(data.n, dtype=float)
    with np.errstate(all="ignore"), ignoring_warnings():
        params, places = _components(
            dist, float(seen.min()), float(seen.max())
        )
        if len(params) < 2:
            return []
        # Each row's log-likelihood under each component, and the log of
        # the component's probability of the row's window
        lives = np.array([rows._component_log_likelihood(p) for p in params])
        windows = np.array([rows._log_window_prob(p) for p in params])
        window = windows @ n / n.sum()
        # (one with next to nothing in the windows says nothing of them)
        kept = window > np.log(1e-4)
        params, places, window = params[kept], places[kept], window[kept]
        if len(params) < 2:
            return []
        # In terms of the share of the lives seen, not of all
        lives = lives[kept] - window[:, None]
        windows = np.exp(windows[kept] - window[:, None])
        lives = np.exp(lives - lives.max(axis=0))
        first, second = np.triu_indices(len(params), 1)
        best = np.full(len(first), -np.inf)
        share = np.zeros(len(first))
        for s in _SHARES:
            both = s * lives[first] + (1 - s) * lives[second]
            seen_by = s * windows[first] + (1 - s) * windows[second]
            score = np.log(np.maximum(both, 1e-300) / seen_by) @ n
            better = score > best
            best[better], share[better] = score[better], s
    starts: list[tuple] = []
    taken: list[npt.NDArray] = []
    for k in np.argsort(-best, kind="stable"):
        pair = [first[k], second[k]]
        place = places[pair]
        if any(
            min(np.abs(place - p).max(), np.abs(place - p[::-1]).max()) <= 1
            for p in taken
        ):
            continue
        taken.append(place)
        w = np.array([share[k], 1 - share[k]]) * np.exp(-window[pair])
        starts.append((w / w.sum(), params[pair]))
        if len(starts) == count:
            break
    return starts


def _times(model: MixtureModel) -> tuple:
    return model.data.x, model.data.t


def narrow(model: MixtureModel) -> bool:
    """Whether a component of ``model`` is a needle: 80% of it, about its
    middle, in less than ``LEAST_WIDTH`` of the range of the lives, where
    there are exact ones.

    The likelihood of exact lives has no upper limit: a component that
    closes on a few of them adds the log of one over its width for each,
    whatever the rest are. So a peak there is what any sample has somewhere,
    and no sign of a second population. A life in an interval adds a
    probability, at most 1, and a component inside an interval no more than
    one that fills it: there a narrow one is judged by its likelihood. The
    range is that of the logs for positive lives, so the unit of time does
    not matter."""
    data = model.data
    if not np.any(data.mask_o):
        return False
    lives = _axis(model.dist, data.x)
    if not lives.size:
        return False
    least = LEAST_WIDTH * float(np.ptp(lives))
    with np.errstate(all="ignore"):
        ends = [
            _axis(model.dist, model.dist.qf(np.array([0.1, 0.9]), *p))
            for p in model.params
        ]
    return any(len(e) == 2 and e[1] - e[0] < least for e in ends)
