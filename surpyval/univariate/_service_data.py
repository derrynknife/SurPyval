"""The data of a life that ages with the time since a service: each item's
gaps between services, the likelihood of :mod:`service_ageing
<surpyval.univariate.service_ageing>` on them, and what the data say of
the rate apart from the life's own shape."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate._service_rate import aged, log_rate, per_point
from surpyval.utils.linalg import finite_svd


def _listed(rows: npt.ArrayLike) -> str:
    """The first few of ``rows`` (a mask or positions), for a message."""
    where = np.asarray(rows)
    if where.dtype == bool:
        where = np.flatnonzero(where)
    more = ", ..." if where.size > 5 else ""
    return f"{', '.join(str(int(r)) for r in where[:5])}{more}"


def _numbers(values: Any, name: str) -> npt.NDArray:
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be numbers, one per item; got {values!r}."
        ) from None


def _column(values: Any, name: str, size: int, default: float) -> npt.NDArray:
    """One number per row, a single one for every row, or the default."""
    if values is None:
        return np.full(size, default)
    out = _numbers(values, name)
    if out.ndim == 0 or (out.shape == (1,) and size > 1):
        out = np.full(size, float(out.ravel()[0]))
    if out.shape != (size,):
        raise ValueError(
            f"{name} has one value per item, as x does: {size} values; got "
            f"an array of shape {out.shape}."
        )
    return out


def _windows(x: Any) -> npt.NDArray:
    """``x`` as each row's ``[lower, upper]``."""
    out = _numbers(x, "x")
    if out.ndim == 0:
        out = out[None]
    if out.ndim == 1:
        out = np.column_stack([out, out])
    if out.ndim != 2 or out.shape[1] != 2:
        raise ValueError(
            "x is each item's age at its end, or an N x 2 array of each "
            "item's [lower, upper] for intervals (equal columns "
            f"elsewhere); got an array of shape {out.shape}."
        )
    if out.shape[0] == 0:
        raise ValueError("x is empty: there is nothing to fit.")
    if not np.isfinite(out).all():
        bad = ~np.isfinite(out).all(axis=1)
        raise ValueError(
            f"x has {int(bad.sum())} missing or infinite value(s), at rows "
            f"{_listed(bad)}: drop those rows or fill them (an item still "
            "running is c = 1 at the age it was last seen)."
        )
    if (out < 0).any():
        raise ValueError(
            "x has negative values, at rows "
            f"{_listed((out < 0).any(axis=1))}: an age is 0 or more."
        )
    if (out[:, 0] > out[:, 1]).any():
        raise ValueError(
            f"x's intervals at rows {_listed(out[:, 0] > out[:, 1])} end "
            "before they start: each is [lower, upper]."
        )
    return out


def service_times(services: Any, size: int) -> list[npt.NDArray]:
    """Each row's service times, checked: finite, 0 or more, sorted, each
    once."""
    if services is None:
        raise ValueError(
            "services, each item's service times, is needed beside x: one "
            "list of times per item, [] for an item never serviced."
        )
    if isinstance(services, (str, bytes)) or not isinstance(
        services, Iterable
    ):
        raise ValueError(
            "services is one list of times per item, e.g. [[100, 200], [], "
            f"[150]]; got {services!r}."
        )
    rows = list(services)
    if len(rows) != size:
        hint = (
            " (a single item's services go in a list of their own: "
            "[[100, 200]])"
            if size == 1
            else ""
        )
        raise ValueError(
            f"services holds {len(rows)} lists of times and x {size} "
            f"item(s): give one list per item, [] for none{hint}."
        )
    out = []
    for j, row in enumerate(rows):
        if row is None:
            out.append(np.empty(0))
            continue
        if isinstance(row, (str, bytes)) or np.ndim(row) != 1:
            raise ValueError(
                "services is one list of times per item, e.g. [[100, 200], "
                f"[], [150]]; item {j} has {row!r}."
            )
        times = _numbers(list(row), f"The services of item {j}")
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError(
                "Service times are ages of the item, 0 or more, with none "
                f"missing; item {j} has {times.tolist()}. Leave out a "
                "service whose time is not known only if the item can do "
                "without it: the fit takes it as never made."
            )
        out.append(np.unique(times[times > 0]))
    return out


class ServiceData:
    """The validated rows of a fit. Row ``j`` was seen to the age ``x[j]``
    (from ``x_lo[j]`` for an interval), entered at ``tl[j]``, has the
    censoring ``c[j]`` and stands for ``n[j]`` items. ``gap`` are the
    times between services, and from the last one to the point, of each
    *point*: the rows' upper ends, then the lower ends of the intervals,
    then the entries; ``point`` says which point a gap is of, and ``since``
    is each point's own last gap."""

    def __init__(
        self,
        x: Any,
        services: Any,
        c: Any = None,
        n: Any = None,
        tl: Any = None,
    ) -> None:
        window = _windows(x)
        size = window.shape[0]
        lo, hi = window[:, 0], window[:, 1]
        times = service_times(services, size)
        if c is None:
            c = np.where(lo < hi, 2.0, 0.0)
        c = _column(c, "c", size, 0.0)
        if not np.isin(c, (0, 1, -1, 2)).all():
            raise ValueError(
                "c must be 0 (failed), 1 (still running), -1 (failed before "
                "it was seen) or 2 (failed between two inspections); got "
                f"{np.unique(c).tolist()}."
            )
        n = _column(n, "n", size, 1.0)
        if not np.isfinite(n).all() or (n <= 0).any() or (n % 1 != 0).any():
            bad = ~(np.isfinite(n) & (n > 0) & (n % 1 == 0))
            raise ValueError(
                "n, the count of items in each row, must be whole numbers, "
                f"1 or more; rows {_listed(bad)} are not."
            )
        wide = lo < hi
        if (wide & (c != 2)).any():
            raise ValueError(
                f"Rows {_listed(wide & (c != 2))} have an interval for x but "
                "their c is not 2: give equal columns, or set c to 2."
            )
        if (~wide & (c == 2)).any():
            raise ValueError(
                f"Rows {_listed(~wide & (c == 2))} are intervals (c = 2) of "
                "no width: give x as an N x 2 array of [lower, upper], or "
                "set c to 0 for a failure seen at that age."
            )
        if ((hi == 0) & (c != 1)).any():
            raise ValueError(
                f"Rows {_listed((hi == 0) & (c != 1))} failed at age 0: a "
                "failure needs an age above 0. Check those rows, or drop "
                "them."
            )
        tl = _column(tl, "tl", size, 0.0)
        tl = np.where(np.isneginf(tl), 0.0, tl)
        if not np.isfinite(tl).all() or (tl < 0).any():
            raise ValueError(
                "tl, the age at which each item came under observation, "
                "must be 0 or more with none missing; rows "
                f"{_listed(~np.isfinite(tl) | (tl < 0))} are not."
            )
        if (tl > lo).any():
            raise ValueError(
                f"Rows {_listed(tl > lo)} came under observation (tl) later "
                "than they were seen (x, or an interval's lower end)."
            )
        late = np.array([t.size > 0 and t[-1] > e for t, e in zip(times, hi)])
        if late.any():
            raise ValueError(
                f"Items {_listed(late)} have services after their end, x: a "
                "service is one made while the item was in use. Drop those "
                "times, or check x. (An item that was replaced starts again "
                "as an item of its own, at age 0.)"
            )
        # An item found failed was alive when it came under observation: it
        # failed between then and x
        found = (c == -1) & (tl > 0)
        if (found & (tl == hi)).any():
            raise ValueError(
                f"Rows {_listed(found & (tl == hi))} were found failed "
                "(c = -1) at the age they came under observation (tl): that "
                "leaves no time to fail in. Give the age at which each came "
                "under observation, or drop those rows."
            )
        c, lo = np.where(found, 2, c), np.where(found, tl, lo)
        # (An item last seen at age 0 says nothing.)
        keep = hi > 0
        self.x, self.x_lo, self.tl = hi[keep], lo[keep], tl[keep]
        self.c, self.n = c[keep], n[keep]
        self.found_late = found[keep]
        # A service at the end itself came after it.
        self.services = [t[t < e] for t, e, k in zip(times, hi, keep) if k]
        if not (self.c != 1).any():
            raise ValueError(
                "There are no failures (every c is 1): with no failure "
                "there is nothing to fit a life to."
            )
        self._gaps()

    def _gaps(self) -> None:
        """The gaps of every point, and the reference time."""
        ends = [(j, float(e)) for j, e in enumerate(self.x)]
        self.i_int = np.flatnonzero(self.c == 2)
        self.i_tl = np.flatnonzero(self.tl > 0)
        ends += [(int(j), float(self.x_lo[j])) for j in self.i_int]
        ends += [(int(j), float(self.tl[j])) for j in self.i_tl]
        gaps, point, since = [], [], np.zeros(len(ends))
        for k, (j, end) in enumerate(ends):
            times = self.services[j]
            edges = np.concatenate([[0.0], times[times < end], [end]])
            gap = np.diff(edges)
            gaps.append(gap)
            point.append(np.full(gap.size, k))
            since[k] = gap[-1]
        self.gap = np.concatenate(gaps)
        self.point = np.concatenate(point)
        self.since = since
        self.row = np.array([j for j, _ in ends])
        self._index()

    def _index(self) -> None:
        self.i_obs = np.flatnonzero(self.c == 0)
        self.i_right = np.flatnonzero(self.c == 1)
        self.i_left = np.flatnonzero(self.c == -1)
        size = self.x.size
        self.p_int = size + np.arange(self.i_int.size)
        self.p_tl = size + self.i_int.size + np.arange(self.i_tl.size)
        seen = self.point < size
        gap, weight = self.gap[seen], self.n[self.point[seen]]
        #: The typical time since a service, averaged over the items' use:
        #: the natural unit of the rate's parameters.
        self.ref = float(np.sum(weight * gap**2) / np.sum(weight * gap))
        #: The longest time since a service in the data.
        self.longest = float(np.max(gap))

    def resample(self, counts: npt.NDArray) -> ServiceData:
        """The rows drawn ``counts`` times each, as data of their own."""
        counts = np.asarray(counts, dtype=float)
        keep = counts > 0
        out = object.__new__(ServiceData)
        for name in ("x", "x_lo", "tl", "c", "found_late"):
            setattr(out, name, getattr(self, name)[keep])
        out.n = counts[keep]
        out.services = [t for t, k in zip(self.services, keep) if k]
        if not (out.c != 1).any():
            raise ValueError("The resample has no failures.")
        points = keep[self.row]
        new = np.cumsum(points) - 1
        mine = points[self.point]
        out.gap = self.gap[mine]
        out.point = new[self.point[mine]]
        out.since = self.since[points]
        out.row = (np.cumsum(keep) - 1)[self.row[points]]
        out.i_int = np.flatnonzero(out.c == 2)
        out.i_tl = np.flatnonzero(out.tl > 0)
        out._index()
        return out

    def to_arrays(self) -> dict:
        """The rows as they were given."""
        late, x = self.found_late, self.x
        if self.i_int.size > late.sum():
            x = np.column_stack([np.where(late, x, self.x_lo), x])
        return {
            "x": x,
            "c": np.where(late, -1, self.c),
            "n": self.n,
            "tl": self.tl,
            "services": self.services,
        }

    @property
    def size(self) -> float:
        return float(self.n.sum())

    def ages(self, shape: str, core: Any) -> Any:
        """The effective age of every point."""
        return per_point(
            aged(shape, self.gap, core, self.ref), self.point, self.since.size
        )

    def as_univariate(self, v: npt.NDArray) -> tuple[npt.NDArray, Any]:
        """The rows as a univariate fit takes them, at the effective ages
        ``v``: ``x`` and ``tl``."""
        size = self.x.size
        x: npt.NDArray = v[:size]
        if self.i_int.size:
            low = x.copy()
            low[self.i_int] = v[self.p_int]
            x = np.column_stack([low, x])
        if not self.i_tl.size:
            return x, None
        tl = np.zeros(size)
        tl[self.i_tl] = v[self.p_tl]
        return x, tl

    # -- one schedule, or none ----------
    def schedules(self) -> str:
        """``"never"`` where no item was serviced before its end, ``"one"``
        where every item followed one schedule for as long as it was seen
        (so that all share one effective age), else ``"several"``."""
        if not any(t.size for t in self.services):
            return "never"
        full = np.unique(np.concatenate(self.services))
        slack = 1e-9 * float(np.max(self.x))
        for times, end in zip(self.services, self.x):
            due = full[full < end - slack]
            same = times.size == due.size and np.all(
                np.abs(times - due) <= slack
            )
            if not same:
                return "several"
        return "one"


# -- the likelihood -----------------------------------------------------------
def row_log_lik(
    dist: Any, d: ServiceData, theta: Any, shape: str, core: Any
) -> Any:
    """Each row's log-likelihood (for one item of it), an ``autograd``
    function of the distribution's parameters ``theta`` and the rate's
    ``core``, as pairs of the rows and their terms: a failure's log density
    at the effective age plus the log of the rate at the failure, ``log S``
    still running, ``log F`` failed before it was seen, ``log (S(v_lo) -
    S(v_hi))`` for an interval, and less ``log S`` at entry."""
    v = d.ages(shape, core)
    out = []
    if d.i_obs.size:
        i = d.i_obs
        out.append(
            (
                i,
                dist.log_df(v[i], *theta)
                + log_rate(shape, d.since[i], core, d.ref),
            )
        )
    if d.i_right.size:
        out.append((d.i_right, dist.log_sf(v[d.i_right], *theta)))
    if d.i_left.size:
        out.append((d.i_left, dist.log_ff(v[d.i_left], *theta)))
    if d.i_int.size:
        low = v[d.p_int]
        inside = low > 0
        low = anp.where(inside, low, 1.0)
        at_low = anp.where(inside, dist.log_sf(low, *theta), 0.0)
        at_high = dist.log_sf(v[d.i_int], *theta)
        out.append((d.i_int, at_low + anp.log(-anp.expm1(at_high - at_low))))
    if d.i_tl.size:
        out.append((d.i_tl, -dist.log_sf(v[d.p_tl], *theta)))
    return out


def log_lik(
    dist: Any, d: ServiceData, theta: Any, shape: str, core: Any
) -> Any:
    """The log-likelihood of the data."""
    total: Any = 0.0
    for rows, terms in row_log_lik(dist, d, theta, shape, core):
        total = total + anp.sum(d.n[rows] * terms)
    return total


# -- what the data say of the rate, with the life's own shape left free -------
#: Knots of the natural cubic spline in the log of the effective age that
#: stands for "any smooth life" (so as many terms).
KNOTS = 6

#: Nodes and weights over a gap between two services.
_X, _W = np.polynomial.legendre.leggauss(5)


def _spline(u: npt.NDArray, knots: npt.NDArray) -> npt.NDArray:
    """A natural cubic spline basis at ``u``, a column a term."""
    last, span = knots[-1], knots[-1] - knots[:-1]

    def part(j: int) -> npt.NDArray:
        above = np.maximum(u - knots[j], 0.0) ** 3
        return (above - np.maximum(u - last, 0.0) ** 3) / span[j]

    end = part(knots.size - 2)
    terms = [np.ones_like(u), u]
    terms += [part(j) - end for j in range(knots.size - 2)]
    return np.stack(terms, axis=1)


def _left(target: npt.NDArray, others: npt.NDArray) -> float:
    """The squares left of ``target`` once the best combination of the
    columns ``others`` is taken off."""
    size = np.sqrt(np.sum(others**2, axis=0))
    u, s, _ = finite_svd(
        others[:, size > 0] / size[size > 0], full_matrices=False
    )
    basis = u[:, s > 1e-8 * np.max(s, initial=0.0)]
    rest = target - basis @ (basis.T @ target)
    return float(rest @ rest)


def rate_share(
    dist: Any,
    d: ServiceData,
    theta: npt.NDArray,
    shape: str,
    core: tuple,
    ask: npt.NDArray,
) -> float:
    r"""How much of what the fit knows of the rate would be left if the
    life could have any smooth shape, from 0 (nothing: the number comes
    from the assumed family) to 1 (all of it: it comes from items serviced
    differently).

    With :math:`h_i(t)` the hazard of item :math:`i`, a sample's
    information on the parameters is :math:`\sum_i \int g_i g_i^T h_i\,dt`
    over the time each item was watched, :math:`g_i` the slope of
    :math:`\log h_i(t)` in them (Andersen et al. 1993, section VI.1). What
    it holds on one of them is what is left of that one's slope once the
    best combination of the others' is taken off (Bickel et al. 1993,
    section 2.4). That is worked out twice: with the family's own
    parameters as the others, and with those and a natural cubic spline of
    ``KNOTS`` knots in the log of the effective age, which multiplies the
    hazard and stands for any smooth life. The share is the ratio. Where
    all items have one effective age the spline can take up nearly all of
    the slope; where two items of one effective age were serviced at
    different times it can't.

    It is of the fitted hazard and the time watched, and not of when the
    failures fell, so a badly fitting family does not move it much. An item
    that failed between two inspections is taken as watched to the middle.

    ``ask`` holds steps in the rate's ``core`` parameters, one a row: the
    first is the direction asked about, and the others count among the
    other parameters in both."""
    size = d.x.size
    mine = d.point < size
    gap, row = d.gap[mine], d.point[mine]
    # when each gap starts, and the part of it that the item was watched
    begin = np.cumsum(gap) - gap
    begin -= begin[np.searchsorted(row, np.arange(size))][row]
    low = np.where(d.c == -1, 0.0, d.x_lo)
    end = (0.5 * (low + d.x))[row]
    start = np.clip(d.tl[row] - begin, 0.0, gap)
    stop = np.clip(end - begin, 0.0, gap)
    half = np.maximum(stop - start, 0.0) / 2.0
    since = (start + half)[:, None] + half[:, None] * _X
    theta = np.asarray(theta, dtype=float)
    core_arr = np.array([float(q) for q in core])

    def age(q: npt.NDArray) -> npt.NDArray:
        whole = np.asarray(aged(shape, gap, tuple(q), d.ref), dtype=float)
        before = np.cumsum(whole) - whole
        before -= before[np.searchsorted(row, np.arange(size))][row]
        return before[:, None] + np.asarray(
            aged(shape, since, tuple(q), d.ref), dtype=float
        )

    def log_hazard(th: npt.NDArray, q: npt.NDArray) -> npt.NDArray:
        v = age(q)
        return np.asarray(
            dist.log_df(v, *th)
            - dist.log_sf(v, *th)
            + log_rate(shape, since, tuple(q), d.ref),
            dtype=float,
        )

    def slope(f: Any, at: npt.NDArray, step: npt.NDArray) -> npt.NDArray:
        return (f(at + step) - f(at - step)).ravel() / 2.0

    with np.errstate(all="ignore"):
        steps = np.diag(1e-5 * np.maximum(np.abs(theta), 1e-3))
        others = [
            slope(lambda th: log_hazard(th, core_arr), theta, step)
            for step in steps
        ]
        others += [
            slope(lambda q: log_hazard(theta, q), core_arr, 1e-5 * step)
            for step in ask[1:]
        ]
        target = slope(lambda q: log_hazard(theta, q), core_arr, 1e-5 * ask[0])
        weight = (
            d.n[row][:, None]
            * half[:, None]
            * _W
            * np.exp(log_hazard(theta, core_arr))
        ).ravel()
        u = np.log(age(core_arr)).ravel()
    own = np.stack(others, axis=1)
    keep = np.isfinite(own).all(axis=1) & np.isfinite(target)
    keep &= np.isfinite(weight) & (weight > 0) & np.isfinite(u)
    if not keep.any():
        return float("nan")
    u, root = u[keep], np.sqrt(weight[keep])
    target = target[keep] * root
    own = own[keep] * root[:, None]
    # Knots where the fit expects the failures: equal shares of them apart
    order = np.argsort(u, kind="stable")
    part = np.cumsum(root[order] ** 2)
    at = np.linspace(0.02, 0.98, KNOTS) * part[-1]
    knots = np.unique(u[order][np.searchsorted(part, at)])
    before = _left(target, own)
    if before <= 1e-18 * float(target @ target) or knots.size < 3:
        return 0.0
    free = _spline(u, knots) * root[:, None]
    after = _left(target, np.column_stack([own, free]))
    return float(np.clip(after / before, 0.0, 1.0))


# -- a test that leaves the life's shape free --------------------------------
def free_shape_score(d: ServiceData, power: float) -> tuple[float, float]:
    r"""The score of a constant rate of ageing and its variance, whatever
    the life's shape: a Cox model's (1972), with ``s^power``, ``s`` the time
    since a service, as a covariate that changes with time.

    With a constant rate the hazard at an age is the same function of it for
    every item, so at each failure the item that failed is any of those at
    risk alike. The score is the sum over the failures of its ``s^power``
    less the mean of the risk set's, and the variance the sum of theirs."""
    failed = d.i_obs
    size = d.x.size
    times = np.concatenate([[0.0], *d.services])
    count = np.array([t.size for t in d.services])
    start = np.cumsum(count) - count
    # Each row's last service before an age is a search in its own times:
    # one search for all of them, with the rows set apart
    apart = 2.0 * float(np.max(d.x))
    keys = np.repeat(np.arange(size), count) * apart + times[1:]
    score = var = 0.0
    for i in failed:
        age = d.x[i]
        risk = np.flatnonzero((d.x >= age) & (d.tl < age))
        done = np.searchsorted(keys, risk * apart + age, side="left")
        last = np.where(done > start[risk], times[done], 0.0)
        z = ((age - last) / d.ref) ** power
        w = d.n[risk]
        mean = float(np.sum(w * z) / np.sum(w))
        here = float(z[np.searchsorted(risk, i)])
        score += d.n[i] * (here - mean)
        var += d.n[i] * float(np.sum(w * (z - mean) ** 2) / np.sum(w))
    return score, var
