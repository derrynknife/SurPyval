r"""
Causes that fail at the same instant.

A cause's own fit counts a unit that another cause failed at an age as at
risk there and not failed, so its discrete hazard at an instant,

.. math::
    h_k(t) = \frac{S_k(t^-) - S_k(t)}{S_k(t^-)},

is a share of all the units still at risk, and at one instant the causes'
hazards add:

.. math::
    S(t) = S(t^-) \left(1 - \sum_k h_k(t)\right), \qquad
    \Delta \mathrm{CIF}_k(t) = S(t^-)\, h_k(t).

Where the hazards add to more than 1, every unit left fails there, split
between the causes in proportion to :math:`h_k` (#1781).

The product of the causes' own survivals, :math:`\prod_k (1 - h_k)`, is
what the all-cause survival would be if the causes' failures at the
instant were independent. So the survival is that product times

.. math::
    C(t) = \prod_{s \le t} \frac{1 - \sum_k h_k(s)}{\prod_k (1 - h_k(s))}

over the instants :math:`s` at which two or more causes have mass. With at
most one cause that has mass at any instant there are none, and
:func:`find_ties` gives ``None``: nothing is computed differently.

A cause has mass at an instant where it has a mass at 0 (``f0``), at the
time of an ``ExactEventTime``, at 0 for a model with no times (a
``FixedEventProbability``, ``InstantlyOccurs``), and at the counts of a
distribution on counts. No mass is looked for in any other model (a model
of the caller's own, a non-parametric one).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

#: The most counts looked at for instants two causes share.
_MOST_COUNTS = 2**20
_BLOCK = 4096
#: No instant is looked for past an all-cause survival below this.
_NEGLIGIBLE = 1e-40
_Function = Callable[[npt.NDArray], npt.ArrayLike]


class Cause:
    """Where one cause has mass, and its survival.

    ``points`` are its isolated instants; ``first`` and ``last`` the
    first and last count of a cause on counts (``first`` is ``None`` for
    any other); ``certain_at_zero`` marks a model with no times, whose
    survival just before 0 is 1 whatever its ``sf`` says there."""

    def __init__(
        self,
        sf: _Function,
        points: Sequence[float] = (),
        first: float | None = None,
        last: float = np.inf,
        certain_at_zero: bool = False,
    ) -> None:
        self._sf = sf
        self.points = np.asarray(points, dtype=float)
        self.first = first
        self.last = last
        self.certain_at_zero = certain_at_zero

    @property
    def atomic(self) -> bool:
        return self.points.size > 0 or self.first is not None

    def sf(self, t: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"), ignoring_warnings():
            out = np.asarray(self._sf(t), dtype=float)
        return np.broadcast_to(out.ravel(), t.shape)

    def counts(self, t: npt.NDArray) -> npt.NDArray:
        """Which of the times are counts of this cause."""
        if self.first is None:
            return np.zeros(t.shape, dtype=bool)
        with np.errstate(all="ignore"):
            k = t - self.first
            return (k >= 0) & (k == np.floor(k)) & (t <= self.last)

    def masses(self, t: npt.NDArray) -> tuple[Any, Any, Any]:
        """``(h, before, after)`` at the times ``t``: the discrete hazard,
        and the survival just before and at each."""
        on_count = self.counts(t)
        on_point = np.isin(t, self.points)
        after = np.array(self.sf(t))
        before = after.copy()
        if on_count.any():
            before[on_count] = self.sf(t[on_count] - 1.0)
        alone = on_point & ~on_count
        if alone.any():
            before[alone] = self.sf(np.nextafter(t[alone], -np.inf))
        if self.certain_at_zero:
            before[on_point] = 1.0
        with np.errstate(all="ignore"):
            h = np.where(before > 0, (before - after) / before, 0.0)
        h = np.where(np.isfinite(h), np.clip(h, 0.0, 1.0), 0.0)
        return h, before, after


def describe(model: Any) -> Cause:
    """The :class:`Cause` of a cause's model."""
    import surpyval
    from surpyval.univariate.parametric.mixture_model import MixtureModel
    from surpyval.univariate.parametric.parametric import Parametric

    if model is surpyval.InstantlyOccurs:
        return Cause(model.sf, points=[0.0], certain_at_zero=True)
    if type(model) not in (Parametric, MixtureModel):
        return Cause(getattr(model, "sf", None))  # type: ignore[arg-type]
    dist = model.dist
    if dist is surpyval.FixedEventProbability:
        return Cause(model.sf, points=[0.0], certain_at_zero=True)
    points: list[float] = []
    if getattr(model, "f0", 0):
        points.append(0.0)
    if dist is surpyval.ExactEventTime:
        points.append(float(np.ravel(model.qf(0.5))[0]))
    if getattr(dist, "_on_counts", False):
        support = getattr(model, "support", None)
        if support is None:
            support = dist.support
        low, high = (float(v) for v in support)
        gamma = float(getattr(model, "gamma", 0) or 0)
        if gamma:
            # (an offset model's support begins at the offset itself, the
            # family's one count before its first)
            low = gamma + float(dist.support[0])
        return Cause(model.sf, points, first=low + 1.0, last=high)
    return Cause(model.sf, points)


class Ties:
    """The instants at which two or more causes have mass, in order, with
    each cause's discrete hazard and survival there (one column a cause),
    and ``log C`` just before and at each."""

    def __init__(
        self,
        at: npt.NDArray,
        h: npt.NDArray,
        before: npt.NDArray,
        after: npt.NDArray,
    ) -> None:
        self.at = at
        self.before = before
        self.after = after
        self.total = h.sum(axis=1)
        #: each cause's share of the units at risk that fail there
        self.share = h / np.maximum(self.total, 1.0)[:, None]
        #: the causes' proportions of the failures there
        self.proportion = h / self.total[:, None]
        self.over = self.total > 1.0 + 1e-12
        all_fail = self.total >= 1.0 - 1e-14
        with np.errstate(all="ignore"):
            step = np.log1p(-self.total) - np.log1p(-h).sum(axis=1)
        step = np.where(all_fail, -np.inf, step)
        self.log_c = np.cumsum(step)
        self.log_c_before = np.concatenate([[0.0], self.log_c[:-1]])
        #: the all-cause survival just before each instant
        self.survival_before = np.prod(before, axis=1) * np.exp(
            self.log_c_before
        )

    def upto(self, t: npt.NDArray) -> npt.NDArray:
        """The number of instants at or before each time."""
        t = np.where(np.isnan(t), -np.inf, t)
        return np.searchsorted(self.at, t, side="right")

    def log_factor(self, x: npt.ArrayLike) -> npt.NDArray:
        """``log C`` at the times ``x``."""
        t = np.asarray(x, dtype=float)
        return np.concatenate([[0.0], self.log_c])[self.upto(t)]

    def index(self, t: npt.NDArray) -> npt.NDArray:
        """The position of each time among the instants, -1 where it is
        not one."""
        i = np.minimum(np.searchsorted(self.at, t), self.at.size - 1)
        return np.where(self.at[i] == t, i, -1)


def _shared_counts(causes: list[Cause], group: list[int]) -> npt.NDArray:
    """The counts that two of the causes ``group`` (whose counts fall on
    one another's) may share."""
    start = sorted(float(causes[k].first or 0.0) for k in group)[1]
    end = sorted(float(causes[k].last) for k in group)[-2]
    floors = []
    for k in group:
        with np.errstate(all="ignore"):
            v = float(causes[k].sf(np.array([np.inf]))[0])
        floors.append(v if np.isfinite(v) else 0.0)
    found = [np.empty(0)]
    taken = 0
    size = 64
    while start <= end:
        x = start + np.arange(size, dtype=float)
        x = x[x <= end]
        found.append(x)
        last = x[-1:]
        survivals = [float(c.sf(last)[0]) for c in causes]
        left = sum(survivals[k] - f > 1e-17 for k, f in zip(group, floors))
        if np.prod(survivals) < _NEGLIGIBLE or left < 2:
            break
        taken += x.size
        if taken >= _MOST_COUNTS:
            if np.prod(survivals) > 1e-6:
                warnings.warn(
                    "Causes on counts share more than "
                    f"{_MOST_COUNTS} counts: past {float(last[0]):.6g} "
                    "their failures at one count are not added, though "
                    f"{np.prod(survivals):.3g} of the units get that far. "
                    "Use a coarser time unit.",
                    RuntimeWarning,
                    stacklevel=caller_stacklevel(),
                )
            break
        start = float(last[0]) + 1.0
        size = min(4 * size, _BLOCK * 16)
    return np.concatenate(found)


def find_ties(causes: list[Cause], warn: bool = True) -> Ties | None:
    """The :class:`Ties` of the causes, or ``None`` where no instant has
    mass from two of them. Warns where the hazards at one add to more than
    1 and more than 1% of units get that far (unless ``warn`` is
    false)."""
    if sum(c.atomic for c in causes) < 2:
        return None
    groups: dict[float, list[int]] = {}
    for k, cause in enumerate(causes):
        if cause.first is not None:
            groups.setdefault(round(cause.first % 1.0, 9), []).append(k)
    candidates = [c.points for c in causes]
    for group in groups.values():
        if len(group) > 1:
            candidates.append(_shared_counts(causes, group))
    at = np.unique(np.concatenate(candidates))
    at = at[np.isfinite(at)]
    if at.size == 0:
        return None
    parts = [c.masses(at) for c in causes]
    h = np.column_stack(
        [
            np.where(c.counts(at) | np.isin(at, c.points), part[0], 0.0)
            for c, part in zip(causes, parts)
        ]
    )
    shared = (h > 0).sum(axis=1) > 1
    if not shared.any():
        return None
    ties = Ties(
        at[shared],
        h[shared],
        np.column_stack([p[1] for p in parts])[shared],
        np.column_stack([p[2] for p in parts])[shared],
    )
    if warn and ties.over.any():
        i = int(np.argmax(ties.over))
        reach = float(ties.survival_before[i])
        if reach > 0.01:
            warnings.warn(
                "The causes' discrete hazards add to "
                f"{float(ties.total[i]):.6g}, more than 1, at "
                f"{float(ties.at[i]):.6g}, which {100 * reach:.3g}% of "
                "units reach: all of them fail there, split between the "
                "causes in proportion to their hazards. The causes' "
                "models cannot all be shares of the same units at risk "
                "there; check that each was fitted with the others' "
                "failures censored.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
    return ties


def tied_incidence(
    ties: Ties,
    causes: list[Cause],
    k: int,
    raw: Callable[[npt.NDArray], npt.NDArray],
    t: npt.NDArray,
    beside: Sequence[_Function] = (),
) -> npt.NDArray:
    r"""
    Cause ``k``'s cumulative incidence at the times ``t``, from ``raw``,
    the incidence as the causes' survivals alone give it (the integral of
    :math:`\prod_{j \ne k} S_j \, dF_k`, with any causes ``beside``, given
    by their survivals): between two shared instants its steps are
    weighted by :math:`C`, and at each the step is
    :math:`S(s^-)\, h_k(s) / \max(1, \sum_j h_j(s))`.
    """
    t = np.asarray(t, dtype=float)
    out = np.array(raw(t), dtype=float)
    j = ties.upto(t)
    late = (j > 0) & ~np.isnan(t)
    if not late.any():
        return out
    m = int(j[late].max())
    at = ties.at[:m]
    others = np.ones(m)
    for sf in beside:
        with np.errstate(all="ignore"):
            others = others * np.asarray(sf(at), dtype=float).ravel()
    after = np.delete(ties.after[:m], k, axis=1)
    old = (ties.before[:m, k] - ties.after[:m, k]) * np.prod(after, axis=1)
    new = np.prod(ties.before[:m], axis=1) * ties.share[:m, k]
    old, new = old * others, new * others
    # A cause on counts has nothing between two neighbouring counts, so
    # its incidence is asked only where there is something between.
    on_count = causes[k].counts(at)
    need = np.ones(m, dtype=bool)
    need[1:] = ~(on_count[1:] & on_count[:-1] & (np.diff(at) == 1.0))
    tail = late.copy()
    last = np.where(late, j - 1, 0)
    if causes[k].first is not None:
        with np.errstate(all="ignore"):
            tail &= ~(on_count[last] & (t - at[last] < 1.0))
    wanted = np.zeros(m, dtype=bool)
    wanted[need] = True
    wanted[:-1] |= need[1:]
    wanted[last[tail]] = True
    value = np.zeros(m)
    value[wanted] = raw(at[wanted])
    previous = np.concatenate([[0.0], value[:-1]])
    between = np.where(need, np.maximum(value - old - previous, 0.0), 0.0)
    by = np.cumsum(np.exp(ties.log_c_before[:m]) * (between + new))
    rest = np.where(tail, np.maximum(out - value[last], 0.0), 0.0)
    factor = np.exp(ties.log_c[:m])[last]
    return np.where(late, by[last] + factor * rest, out)


def tied_draws(
    ties: Ties,
    causes: Sequence[Any],
    draws: npt.NDArray,
    rng: np.random.Generator,
) -> npt.NDArray:
    """``draws`` (the earliest of the causes' latent times) made draws of
    the model with the causes' hazards adding: a unit that reaches a
    shared instant fails there with the added hazard, and its cause is
    drawn in proportion to the causes'.

    The latent times alone fail a share :math:`1 - \\prod_k (1 - h_k)`
    at an instant; an extra failure there with the probability that takes
    it to :math:`\\sum_k h_k` leaves :math:`C` of the units, so one
    uniform per unit places its extra failure."""
    size = draws.shape[0]
    x = draws["x"].copy()
    e = draws["e"].copy()
    spare = rng.uniform(size=size)
    pick = np.asarray(rng.uniform(size=size))
    c = np.exp(ties.log_c)
    first = np.searchsorted(-c, -spare, side="left")
    extra = np.where(
        first < c.size, ties.at[np.minimum(first, c.size - 1)], np.inf
    )
    x = np.minimum(x, extra)
    where = ties.index(x)
    hit = np.flatnonzero(where >= 0)
    if hit.size:
        upto = np.cumsum(ties.proportion[where[hit]], axis=1)
        which = (pick[hit][:, None] >= upto).sum(axis=1)
        which = np.minimum(which, len(causes) - 1)
        e[hit] = np.array([causes[i] for i in which], dtype=object)
    draws = draws.copy()
    draws["x"] = x
    draws["e"] = e
    return draws


def at_points_only(model: Any) -> bool:
    """Whether the cause has all its failures at single instants that are
    not counts (an ``ExactEventTime``, a ``FixedEventProbability``,
    ``InstantlyOccurs``): it has no density."""
    import surpyval

    if model is surpyval.InstantlyOccurs:
        return True
    return getattr(model, "dist", None) in (
        surpyval.FixedEventProbability,
        surpyval.ExactEventTime,
    )


def _rows(model: Any) -> tuple | None:
    """``(x, entry, n)``: the time, the entry and the count of each row the
    cause's model was fitted to; a restored model keeps these
    (:func:`at_risk_table`), not the data. ``None`` where it has neither,
    or a row is a window."""
    data = getattr(model, "data", None)
    if not isinstance(data, dict) or "x" not in data:
        table = getattr(model, "_at_risk_table", None)
        if table is None:
            return None
        rows = [
            (time, -np.inf if since is None else since, count)
            for time, since, count in table
        ]
        return tuple(np.asarray(rows, dtype=float).T)
    x = np.asarray(data["x"], dtype=float)
    if x.ndim != 1:
        return None
    entry = np.asarray(data["t"], dtype=float)[:, 0]
    return x, entry, np.asarray(data["n"], dtype=float)


def _at_risk(rows: tuple, t: npt.NDArray) -> npt.NDArray:
    """The units at risk at the times ``t``: those not gone before then
    that had entered."""
    x, entry, n = rows

    def from_t_on(values: npt.NDArray) -> npt.NDArray:
        order = np.argsort(values, kind="stable")
        later = np.append(np.cumsum(n[order][::-1])[::-1], 0.0)
        return later[np.searchsorted(values[order], t, side="left")]

    # (all with x >= t, less those of them that had not entered before t)
    return from_t_on(x) - from_t_on(entry)


def at_risk_table(model: Any) -> list | None:
    """The rows of a cause's data as far as the numbers at risk go,
    ``[time, entry, count]`` (``None`` for no entry), to be saved with a
    model, whose causes' data are not."""
    rows = _rows(model)
    if rows is None:
        return None
    x, entry, n = rows
    pairs, which = np.unique(
        np.column_stack([x, entry]), axis=0, return_inverse=True
    )
    total = np.bincount(np.ravel(which), weights=n)
    return [
        [float(a), float(b) if np.isfinite(b) else None, float(c)]
        for (a, b), c in zip(pairs, total)
    ]


def _same_units(a: tuple, b: tuple, on_counts: bool) -> bool:
    """Whether two causes' rows are of the same units: the same numbers at
    risk at every time of either (at the whole numbers, where one of them
    is on counts)."""
    times = np.concatenate([a[0], b[0], a[1], b[1]])
    times = times[np.isfinite(times)]
    if on_counts:
        times = np.floor(times)
    times = np.unique(times)
    return np.array_equal(_at_risk(a, times), _at_risk(b, times))


def cross_covariance(
    ties: Ties,
    models: Sequence[Any],
    causes: Sequence[Cause],
    covs: list[npt.NDArray],
    estimates: list[npt.NDArray],
    rebuild: Callable[[int, npt.NDArray], Any],
) -> list[tuple[int, int, npt.NDArray]]:
    r"""The covariance between the estimates of causes that share instants,
    ``(a, b, C_ab)`` for each such pair.

    Each cause's parameters are estimated from its own likelihood, which
    counts a unit that another cause failed at an instant as at risk. At
    one instant the numbers failing of the causes are multinomial, not
    independent binomials, so their scores there have the covariance
    :math:`-n_t \, (\partial h_a / (1 - h_a)) (\partial h_b /
    (1 - h_b))'`, :math:`n_t` the units at risk, and

    .. math::
        \mathrm{Cov}(\hat\theta_a, \hat\theta_b) = -V_a \left[
        \sum_t n_t \frac{\partial h_a}{1 - h_a}
        \frac{\partial h_b'}{1 - h_b} \right] V_b,

    :math:`V` each cause's own covariance. Causes fitted to different units
    (their numbers at risk differ) are independent, and have none. Where
    the numbers at risk cannot be had (a window among a cause's rows, a
    model saved without them) the term is left at 0, with a warning."""
    from surpyval.univariate.competing_risks._assembly import (
        central_differences,
    )

    at = ties.at
    rows = [_rows(m) for m in models]
    unknown: list[int] = []
    slopes: dict[int, tuple[npt.NDArray, npt.NDArray]] = {}

    def slope(a: int) -> tuple[npt.NDArray, npt.NDArray]:
        if a not in slopes:

            def hazard(values: npt.NDArray) -> npt.NDArray:
                return describe(rebuild(a, values)).masses(at)[0]

            h = causes[a].masses(at)[0]
            h = np.where(ties.proportion[:, a] > 0, h, 0.0)
            with np.errstate(all="ignore"), ignoring_warnings():
                G = central_differences(hazard, estimates[a], covs[a], at.size)
                G = G.T  # (one row an instant)
                G = np.where(
                    (h < 1.0 - 1e-9)[:, None], G / (1 - h)[:, None], 0
                )
            G = np.where((h > 0)[:, None], np.nan_to_num(G), 0.0)
            slopes[a] = (h, G)
        return slopes[a]

    out = []
    for a in range(len(models)):
        for b in range(a + 1, len(models)):
            both = (ties.proportion[:, a] > 0) & (ties.proportion[:, b] > 0)
            if not both.any():
                continue
            of_a, of_b = rows[a], rows[b]
            if of_a is None or of_b is None:
                unknown += [a, b]
                continue
            on_counts = any(causes[k].first is not None for k in (a, b))
            if not _same_units(of_a, of_b, on_counts):
                continue
            n_a = _at_risk(of_a, at)
            G_a, G_b = slope(a)[1], slope(b)[1]
            middle = (G_a[both] * n_a[both, None]).T @ G_b[both]
            out.append((a, b, -covs[a] @ middle @ covs[b]))
    if unknown:
        warnings.warn(
            "Causes that can fail at the same instant are correlated, and "
            "the term between them cannot be formed: a cause's data have "
            "windows, or its model was saved without its numbers at risk. "
            "It is taken as 0, so the standard errors and Wald bounds are "
            "not to be relied on. Fit the causes together with this "
            "model's fit, without windows, or use method='bootstrap'.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return out


def check_masses_at_zero(models: dict) -> None:
    """Refuse causes whose masses at 0 (``f0``) add to more than 1."""
    shares = {k: float(m.f0) for k, m in models.items() if getattr(m, "f0", 0)}
    total = sum(shares.values())
    if total > 1.0 + 1e-12:
        listed = ", ".join(f"{k!r}: {v:.6g}" for k, v in shares.items())
        raise ValueError(
            f"The causes' f0 add to {total:.6g} ({listed}): each is the "
            "share of all units that fail of that cause at time 0, so "
            "together they cannot exceed 1. Fit each cause's model to the "
            "same units, with the other causes' failures censored at their "
            "times, or lower the f0."
        )
