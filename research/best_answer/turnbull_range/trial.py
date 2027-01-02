"""The range of the best Turnbull curves against a check that shares no code
with it: an EM from random starts, on rows read and a likelihood worked out
here.

    python trial.py FIRST LAST

looks at the random data sets of the seeds FIRST to LAST - 1. Every curve that
the EM ends at has to lie in the range, and the curve that is given for each
end has to be there and to be as likely as the best one the EM found."""

import sys
import warnings

import numpy as np

inf = np.inf
#: Fixed before a result was seen
STARTS, STEPS, NEAR, AS_LIKELY = 24, 40_000, 2e-4, 1e-7


def draw(seed):
    """Rows (a, b] or [a, a], in windows (l, r], with counts."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(["late", "late", "soon", "both"])
    rows = []
    entries = np.sort(rng.choice(np.arange(0, 8), rng.integers(2, 4), False))
    for _ in range(rng.integers(4, 10)):
        l, r = -inf, inf
        if kind in ("late", "both"):
            l = float(rng.choice(entries))
        if kind == "soon":
            r = float(12 - rng.choice(entries))
        if kind == "both":
            r = l + float(rng.integers(3, 7))
        first = 0.0 if l == -inf else l
        last = 12.0 if r == inf else r
        x = first + rng.integers(1, max(int(last - first), 1) + 1)
        how = rng.choice(4, p=[0.25, 0.25, 0.2, 0.3])
        if kind == "both" and rng.random() < 0.9:
            how = 0
        if how == 1 and x >= last:
            how = 0
        if how == 0:
            a = b = x
        elif how == 1:
            a, b = x, inf
        elif how == 2:
            a, b = -inf, x
        else:
            a = float(rng.integers(int(first), int(x)))
            b = x
        rows.append((a, b, l, r, int(rng.integers(1, 20))))
    return np.array(rows, dtype=float)


def draw_inspected(seed):
    """Units that come under watch at some ages, and are looked at once, at
    an age later on: found failed, or still running. (Odd seeds: turned
    round in time.) Some failures are seen as they happen."""
    rng = np.random.default_rng(seed)
    grid = np.sort(rng.choice(np.arange(1, 20), rng.integers(4, 8), False))
    grid = np.append(0, grid).astype(float)
    rows = []
    for _ in range(rng.integers(3, 6)):
        i = int(rng.integers(0, len(grid) - 1))
        j = int(min(i + rng.integers(1, 4), len(grid) - 1))
        start, look = grid[i], grid[j]
        failed, running = rng.integers(1, 30, 2)
        if rng.random() < 0.2:
            rows.append((look, look, start, inf, failed))
        else:
            rows.append((start, look, start, inf, failed))
        rows.append((look, inf, start, inf, running))
    rows = np.array(rows, dtype=float)
    if seed % 2:
        a, b, l, r, n = rows.T
        rows = np.column_stack([21 - b, 21 - a, 21 - r, 21 - l, n])
        rows[~np.isfinite(rows[:, 0]), 0] = -inf
    return rows


def draw_realistic(seed):
    """A life test: 15 to 60 units of a Weibull life that come under watch at
    some age, of those still running then, and are looked at once."""
    rng = np.random.default_rng(seed)
    many, grid = int(rng.integers(15, 61)), float(rng.choice([0.5, 0.1]))
    life = 10.0 * rng.weibull(2.0, 5 * many)
    entry = np.round(rng.uniform(0, 8, 5 * many) / grid) * grid
    running = np.flatnonzero(life > entry)[:many]
    rows = []
    for x, start in zip(life[running], entry[running]):
        steps = max(round(float(rng.uniform(0.5, 5)) / grid), 1)
        look = round(start + steps * grid, 6)
        start = round(start, 6)
        a, b = (start, look) if x <= look else (look, inf)
        rows.append((a, b, start, inf, 1))
    return np.array(rows, dtype=float)


def drawn(seed):
    """The data set of a ``seed``."""
    if seed < 100_000:
        return draw(seed)
    return (draw_inspected if seed < 200_000 else draw_realistic)(seed)


def as_read(rows):
    """Cells (points and open stretches) and which of them each row's range
    and window hold."""
    ends = np.unique(rows[:, :4])
    ends = ends[np.isfinite(ends)]
    grid = np.concatenate([[ends[0] - 1], ends, [ends[-1] + 1]])
    mids = (grid[:-1] + grid[1:]) / 2
    cells = np.sort(np.concatenate([ends, mids]))
    a, b, l, r, n = (column[:, None] for column in rows.T)
    window = (cells > l) & (cells <= r)
    support = np.where(a == b, cells == a, (cells > a) & (cells <= b))
    support = support & window
    return cells, support.astype(float), window.astype(float), rows[:, 4]


def height(S, W, n, p):
    with np.errstate(all="ignore"):
        high = (np.log(p @ S.T) - np.log(p @ W.T)) @ n
    return np.where(np.isfinite(high), high, -inf)


def climb(S, W, n, rng):
    """The EM from random starts: the curves, and how far each one's slopes
    are from those of a maximum."""
    K = S.shape[1]
    held = S.any(axis=0)
    p = rng.exponential(size=(STARTS, K)) ** rng.choice([1, 4], (STARTS, 1))
    p = np.where(held, p + 1e-12, 0.0)
    p /= p.sum(axis=1, keepdims=True)
    for step in range(STEPS):
        s, w = p @ S.T, p @ W.T
        new = p * ((n / s) @ S + (n / w) @ (1 - W))
        new /= (n / w).sum(axis=1, keepdims=True)
        moved = np.abs(new - p).max()
        p = new
        if moved < 1e-14:
            break
    s, w = p @ S.T, p @ W.T
    slope = np.where(held, (n / s) @ S - (n / w) @ W, 0.0)
    return p, np.abs(slope * p).max(axis=1) / n.sum(), slope.max(axis=1)


def package(rows):
    from surpyval.univariate.nonparametric import _best_range as B
    from surpyval.univariate.nonparametric._npmle_proof import Rows
    from surpyval.univariate.nonparametric.turnbull import (
        _as_pieces,
        _fitted,
    )
    from surpyval.utils import xcnt_handler

    a, b, l, r, n = rows.T
    c = np.where(a == b, 0, np.where(b == inf, 1, np.where(a == -inf, -1, 2)))
    x = [
        [i, j] for i, j in zip(np.where(c == -1, b, a), np.where(c == 1, a, b))
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, c, n, t = xcnt_handler(x=x, c=c, n=n.astype(int), tl=l, tr=r)
        out, _ = _fitted(x, c, n, t, "Kaplan-Meier", 1e-10, 1000)
        if out["npmle"] != "not unique":
            return out["npmle"], None, None, None
        data = {"x": x, "c": c, "n": n, "t": t}
        read, n, p = _as_pieces(data, out["x"], out["R"])
        read = (read.lo, read.hi, read.w_lo, read.w_hi, n.astype(float))
        try:
            best = B.BestCurves(Rows(*read, len(p)), p)
        except B.NoRange as why:
            return f"refused: {str(why)[:60]}", None, None, None
    return "range", best, out["bounds"], out["x"]


def one(seed):
    rows = drawn(seed)
    try:
        said, best, bounds, ages = package(rows)
    except ValueError as error:
        return f"no data: {type(error).__name__}", []
    if best is None:
        return said, []
    wrong = []
    cells, S, W, n = as_read(rows)
    p, flat, steep = climb(S, W, n, np.random.default_rng(seed + 10**6))
    high = height(S, W, n, p)
    top = high.max()
    done = (
        (flat < 1e-9)
        & (steep < 1e-6 * n.sum())
        & (high > top - 1e-9 * n.sum())
    )
    if not done.any():
        return "range, EM not there", []
    # Ends of stretches inside which a failure's place is free
    held = np.flatnonzero(S.any(axis=0))
    tells = (S[:, held] != W[:, held]).any(axis=1)
    alike = np.vstack([S, W])[np.tile(tells, 2)]
    times = np.unique(bounds[np.isfinite(bounds)])
    ends = best.ends
    off = 0.0
    for at in times:
        j = np.flatnonzero(bounds[1:] == at)
        if not len(j):
            continue
        j = int(j[-1])
        before, after = held[cells[held] <= at], held[cells[held] > at]
        inside = (
            len(before)
            and len(after)
            and np.array_equal(alike[:, before[-1]], alike[:, after[0]])
        )
        if inside:
            continue
        survive = p[done][:, cells > at].sum(axis=1)
        out = max(ends.lower[j] - survive.min(), survive.max() - ends.upper[j])
        off = max(off, out)
        if out > NEAR:
            wrong.append((seed, "outside", at, out))
        for up in (False, True):
            reached = (ends.upper_reached if up else ends.lower_reached)[j]
            q = best.curve(j, up, 0.0 if reached else 1e-9)
            # (the package's pieces: failures of one at its right end, those
            # of a known age at it, and those of a stretch inside it)
            mine = np.zeros(len(cells))
            for k in np.flatnonzero(q):
                left, right = bounds[k], np.append(bounds, inf)[k + 1]
                if left == inf:
                    # (the package's piece after infinity: no failure seen)
                    left = bounds[k - 1]
                known = left == right
                place = (
                    cells == right
                    if known
                    else (cells > left) & (cells < right)
                )
                if not known and not (place & S.any(axis=0)).any():
                    place = (cells > left) & (cells <= right)
                mine[place] += q[k] / place.sum()
            want = (ends.upper if up else ends.lower)[j]
            there = mine[cells > at].sum()
            if abs(there - want) > 1e-7:
                wrong.append((seed, "end not there", at, up, there, want))
            if height(S, W, n, mine) < top - AS_LIKELY * n.sum():
                wrong.append(
                    (
                        seed,
                        "less likely",
                        at,
                        up,
                        float(height(S, W, n, mine) - top),
                    )
                )
    width = float(np.max(ends.upper - ends.lower))
    return "range" + (" of 0 to 1" if width > 1 - 1e-9 else ""), wrong


if __name__ == "__main__":
    from collections import Counter

    first, last = map(int, sys.argv[1:3])
    said, faults = Counter(), []
    for seed in range(first, last):
        word, wrong = one(seed)
        said[word] += 1
        faults += wrong
    for word, many in said.most_common():
        print(many, word)
    print("faults", len({f[0] for f in faults}))
    for fault in faults[:25]:
        print(fault)
