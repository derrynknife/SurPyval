"""The method of ``docs/proofs/solved_many_peaks.rst``: the best Weibull,
Gumbel or GumbelLEV on any rows in any windows, from no start.

The ceilings are those that the package proves a fit by (``_curve_ceiling``,
Theorems 10a, 10b and 11 of ``counting_peaks``), and the slopes those that it
counts peaks by (``_curve_count``, Theorem 18), all rounded outwards."""

from typing import NamedTuple

import numpy as np

from surpyval.univariate.parametric.fitters import _curve_ceiling as ceiling
from surpyval.univariate.parametric.fitters import _curve_count as slopes
from surpyval.univariate.parametric.fitters._curve_ceiling import edges_about
from surpyval.univariate.parametric.fitters._one_curve import (
    _grid,
    curve_of,
    follow,
    params_at,
)
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    best_limit,
    settled,
    truncated_rows,
)
from surpyval.utils.enclosures import Iv


class Peak(NamedTuple):
    b: float
    params: np.ndarray
    log_likelihood: float
    #: how far off b can be, and how much higher the peak itself
    b_off: float
    short: float
    #: whether there is just one peak on its stretch, by the slopes
    one: bool


class Solved(NamedTuple):
    #: the highest first: more than one where they are as good as each other
    best: "list[Peak]"
    #: no member anywhere is more than this above the first
    gap: float
    looks: int
    #: the looks to raise the best value seen, at one shape each
    climbs: int
    rounds: int
    why: str


def _tops(curve, b):
    """The highest value of the curve, by its values at ``b``, all looked at
    at once, and at each of their humps some of Newton's steps; the humps,
    the highest first; and the looks."""
    value, used = follow(curve, b).value, len(b)
    near = np.concatenate([[-np.inf], value, [-np.inf]])
    at = (near[1:-1] >= near[:-2]) & (near[1:-1] > near[2:])
    at = np.flatnonzero(at & np.isfinite(value))
    x, seen = b[at].copy(), value[at].copy()
    here = x.copy()
    step = np.minimum(0.5 * np.gradient(b)[at], 0.5 * here)
    for _ in range(8):
        v = follow(curve, np.concatenate([here - step, here, here + step]))
        v = v.value.reshape(3, -1)
        used += 3 * len(at)
        which = np.argmax(v, axis=0)
        most = v[which, np.arange(len(at))]
        better = most > seen
        x = np.where(better, here + (which - 1) * step, x)
        seen = np.maximum(seen, most)
        with np.errstate(all="ignore"):
            bend = v[0] - 2 * v[1] + v[2]
            away = np.where(bend < 0, 0.5 * (v[0] - v[2]) / bend, which - 1.0)
        away = np.clip(np.nan_to_num(away), -1.5, 1.5)
        here = np.maximum(here + step * away, 0.5 * here)
        step = np.minimum(np.where(which == 1, step / 8, step), 0.5 * here)
        if np.all(step < 1e-6 * here):
            break
    order = np.argsort(-seen)
    return x[order], seen[order], used


def _bend_by_rows(side, sizes, far):
    """``ceiling._bend_in_k`` with each range beside its own window (Lemma 4
    of the page): no row's part is below 0 then."""
    _, across, window = sizes
    up = Iv(1.0 + far[:, None])
    down = Iv(np.maximum(1.0 - far[:, None], 0.0))
    exact, ranged = side.exact > 0, side.across.there
    shut = side.window.there
    one = 1.0 / up.square()
    seen = Iv(ceiling._chi((Iv(window.lo) * up).lo)[0]) / up.square()
    given = np.where(shut, seen.lo, one.lo)
    longest = np.where(ranged, across.hi, 0.0)
    whole = Iv(ceiling._chi((Iv(longest) * down).hi)[1]) / down.square()
    most = (Iv(longest).square() / 12.0).hi
    most = np.where(far[:, None] < 1.0, np.minimum(whole.hi, most), most)
    apart = (Iv(given) - Iv(most)).lo
    left = 1.0 - Iv(ceiling._chi((Iv(longest) * up).hi)[1])
    beside = np.where(shut, 0.0, np.maximum((left / up.square()).lo, 0.0))
    terms = np.where(exact, given, 0.0)
    terms = np.where(ranged, np.maximum(apart, beside), terms)
    return (side.n * Iv(terms)).sum().lo


_by_curvature = ceiling._better


def _better(side, sizes, off):
    """``ceiling._better``, and where that shows nothing the first form
    (Theorem 10 there): the slope times the way to a rate at which the
    likelihood is shown to fall. The curvature can be next to 0, with every
    hazard very large or very small."""
    out = _by_curvature(side, sizes, off)
    up = np.maximum(off.hi, 0.0)
    for F in (1.0, 1e2, 1e4, 1e8):
        left = ~np.isfinite(out)
        if not left.any():
            break
        beyond = ceiling._aside(side, [one * (1.0 + F) for one in sizes])
        down = np.maximum(-off.lo, 0.0)
        gain = np.maximum((Iv(up) * F).hi, down)
        out = np.where(left & (beyond.hi < 0), gain, out)
    return out


ceiling._bend_in_k = _bend_by_rows
ceiling._better = _better


def _next_to_no_rate(side, lo, hi, limit):
    """For rows of which every failure is in a window that ends: a ceiling of
    the strips by what the likelihood is at a rate of 0, where it is at most
    the best ``limit``, and what a better rate adds (Lemma 3)."""
    lo, hi = (np.asarray(v, dtype=float)[:, None] for v in (lo, hi))
    n = side.n
    with np.errstate(all="ignore"):
        middle, mean, _, h = ceiling.stretches_of(
            side, lo, 0.5 * (lo + hi), hi
        )
        kinds = (side.before, side.across, side.window)
        # (all in units of the longest at the middle)
        unit = np.max(
            np.concatenate(
                [
                    np.where(some.there, one.log.hi, -np.inf)
                    for some, one in zip(kinds, middle)
                ],
                axis=1,
            ),
            axis=1,
        )[:, None]
        E0, E1, E2 = (
            ceiling.only_rows(
                some, ceiling.sizes_of(one.log - Iv(unit) + h * rate)
            )
            for some, one, rate in zip(kinds, middle, mean)
        )
        slope = (n * (0.5 * (E2 - E1) - E0)).sum().hi
        up = np.maximum(slope, 0.0)
        out = np.where(slope <= 0, limit, np.inf)
        # The least curvature for rates up to K, and K twice the way there
        far = np.full(len(up), 0.1)
        less = (n * (E1.square() * (1.0 / 12.0))).sum().hi
        for _ in range(6):
            chi = ceiling._chi((far[:, None] * Iv(E2.lo)).lo)[0]
            bend = (n * Iv(chi)).sum().lo / far**2 * (1 - 1e-12) - less
            some = np.where(bend > 0, bend, 1.0)
            holds = (bend > 0) & (up <= far * bend)
            gain = up**2 / (2.0 * some) * (1 + 1e-12)
            out = np.where(holds, np.minimum(out, limit + gain), out)
            far = np.where(bend > 0, 2.0 * up / some, 0.3 * far)
            far = np.clip(far, 1e-9, 3.0)
    return np.where(np.isnan(out), np.inf, out)


def _surely(side, b, value):
    """A number that the curve is surely not below at ``b``, by outward
    rounding: ``value`` is in plain numbers, and can be off by more than the
    ceilings are for ages next to each other."""
    at = np.array([b])
    low = float(ceiling._along(side, at, at).value.lo[0])
    return min(value, low) if np.isfinite(low) else value


def solve(dist, data, eps=1e-6, most=200_000, digits=1e-9):
    curve = curve_of(dist, data)
    if curve is None:
        return Solved([], np.inf, 0, 0, 0, "not a law of this page")
    # What the rows say of a best answer, before anything is looked at
    limit = best_limit(dist, data)
    if limit is None or settled(truncated_rows(dist, data)) is False:
        return Solved([], np.inf, 0, 0, 0, "there is no best answer")
    side = ceiling.side_of(curve)
    many = max(64, 10_000 // len(curve.n))
    beaten = limit.log_likelihood
    top_0 = beaten + 1e-12 * (1.0 + abs(beaten)) + limit.rounding
    failed = np.isfinite(curve.end) | curve.exact
    shut = np.isfinite(beaten) and np.all(np.isfinite(curve.closes[failed]))

    def over(lo, hi):
        out = []
        for i in range(0, len(lo), many):
            some = lo[i : i + many], hi[i : i + many]
            U = ceiling.over_strips(side, *some)
            if shut:
                U = np.minimum(U, _next_to_no_rate(side, *some, top_0))
            out.append(U)
        return np.concatenate(out)

    # High values first: they cost next to nothing beside a ceiling
    x, seen, climbs = _tops(curve, _grid(curve))
    if not len(x):
        return Solved([], np.inf, 0, climbs, 0, "no value")
    at, looks, rounds = float(x[0]), 0, 0
    # (the likelihood comes as near to the best limit as one likes)
    H = max(_surely(side, at, float(seen[0])), beaten)
    # The two ends, moved out until they are settled
    ends, tops = [min(0.05, at / 20.0), max(8.0, 2.0 * at)], [np.inf, np.inf]
    for i, bound, by in (
        (0, ceiling.ceiling_to, 0.1),
        (1, ceiling.ceiling_from, 2.0),
    ):
        for _ in range(60):
            tops[i] = bound(side, ends[i])
            looks += 1
            if tops[i] <= H + eps:
                break
            ends[i] *= by
        else:
            return Solved([], np.inf, looks, climbs, rounds, "no end shown")
    # The pieces, short by each top that is high and longer away from it
    rivals = x[(seen > H - 20.0) & (x > ends[0]) & (x < ends[1])][:12]
    edges = np.unique(
        np.concatenate([edges_about(ends[0], ends[1], b) for b in rivals])
    )
    edges = edges[np.append(True, np.diff(edges) > 1e-9 * edges[1:])]
    lo, hi = edges[:-1], edges[1:]
    kept = [np.empty(0)] * 3
    while len(lo):
        rounds += 1
        if looks > most:
            return Solved([], np.inf, looks, climbs, rounds, "too much work")
        if np.any(hi - lo < 1e-12 * hi):
            return Solved([], np.inf, looks, climbs, rounds, "not settled")
        U = over(lo, hi)
        looks += len(lo)
        done = U <= H + eps
        kept = [np.append(a, b[done]) for a, b in zip(kept, (lo, hi, U))]
        lo, hi, U = lo[~done], hi[~done], U[~done]
        if not len(lo):
            break
        v = follow(curve, 0.5 * (lo + hi)).value
        climbs += len(lo)
        if np.max(v) > H:
            i = int(np.argmax(v))
            around = np.linspace(lo[i], hi[i], 9)
            x, seen, used = _tops(curve, around)
            climbs += used
            if len(seen) and seen[0] > H:
                at = float(x[0])
                H = max(H, _surely(side, at, float(seen[0])))
        # Into as many parts as should be enough, two at least: a ceiling
        # is off by the square of the length
        room = np.maximum(H + eps - v, eps)
        off = np.where(np.isfinite(U), U - v, np.inf)
        cut = np.clip(np.ceil(1.3 * np.sqrt(off / room)), 2, 12).astype(int)
        parts = [np.linspace(a, b, c + 1) for a, b, c in zip(lo, hi, cut)]
        lo = np.concatenate([one[:-1] for one in parts])
        hi = np.concatenate([one[1:] for one in parts])
    keep = kept[2] >= H
    gap = max(float(np.max(np.append(kept[2], tops))) - H, 0.0)
    best, more = _where(curve, side, over, *(a[keep] for a in kept[:2]), H, at)
    # (a rate of 0 is no member)
    best = [one for one in best if np.all(np.isfinite(one.params))]
    if best and best[0].log_likelihood < H - eps:
        best = []
    why = ""
    if not (limit.passed or H > limit.log_likelihood + 1e-9 * (1.0 + abs(H))):
        why = "no member is above the limit: a best answer is not known"
    return Solved(best, gap, looks + more, climbs, rounds, why)


def _where(curve, side, over, lo, hi, H, at):
    """The stretches of pieces that are left, and the peak on each
    (Theorem 3)."""
    order = np.argsort(lo)
    groups: "list[list[float]]" = []
    for a, b in zip(lo[order], hi[order]):
        if groups and a <= groups[-1][1] * (1 + 1e-12):
            groups[-1][1] = max(groups[-1][1], b)
        else:
            groups.append([a, b])
    out, looks = [], 0
    for a, b in groups:
        peak, used = _one(curve, side, over, a, b, H, at)
        looks += used
        if peak is not None:
            out.append(peak)
    out.sort(key=lambda one: -one.log_likelihood)
    # (those that are shown to be lower are no best answers)
    first = out[0].log_likelihood if out else 0.0
    out = [one for one in out if not one.log_likelihood + one.short < first]
    return out, looks


#: Into how many parts a stretch is looked at
_PARTS = 16


def _one(curve, side, over, a, b, H, at):
    looks = 0
    for _ in range(12):
        x = at if a < at < b else 0.5 * (a + b)
        part = np.linspace(a, b, _PARTS + 1)
        # (the slope at the best place known, in the same call)
        some = slopes.slopes_over(
            side, np.append(part[:-1], x), np.append(part[1:], x)
        )
        looks += _PARTS + 1
        slope, bend = some.slope, some.bend
        if np.all(slope.lo[:-1] > 0) or np.all(slope.hi[:-1] < 0):
            return None, looks
        c = -float(np.max(bend.hi[:-1]))
        far = max(abs(float(slope.lo[-1])), abs(float(slope.hi[-1])))
        if c > 0:
            # One peak at most on it, and it is where the slope is 0
            off = min(far / c, max(x - a, b - x))
            if off > 1e-9 * x and np.isfinite(bend.mid[-1]):
                to = x - float(slope.mid[-1]) / float(bend.mid[-1])
                to = to if a < to < b else x
                g = slopes.slopes_over(side, np.array([to]), np.array([to]))
                looks += 1
                g = max(abs(float(g.slope.lo[0])), abs(float(g.slope.hi[0])))
                if g < far:
                    x, far = to, g
                    off = min(far / c, max(x - a, b - x))
            return _peak(curve, x, off, 0.5 * far**2 / c, True), looks
        # The parts that can still hold the best, by the slope and the ceiling
        may = (slope.lo[:-1] <= 0) & (slope.hi[:-1] >= 0)
        may &= over(part[:-1], part[1:]) >= H
        looks += _PARTS
        left = np.flatnonzero(may)
        if not len(left):
            return None, looks
        new = float(part[left[0]]), float(part[left[-1] + 1])
        if new[1] - new[0] > 0.9 * (b - a):
            break
        a, b = new
    # (level, or two as good as each other close together)
    return _peak(curve, x, max(x - a, b - x), np.nan, False), looks


def _peak(curve, b, off, short, one):
    along = follow(curve, b)
    k = float(along.log_k[0])
    params = params_at(curve, b, k) if np.isfinite(k) else np.full(2, np.nan)
    return Peak(b, params, float(along.value[0]), off, short, one)
