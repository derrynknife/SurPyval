"""The range of the lines of a probability plot through the best Turnbull
curves, against a walk over the best curves that shares no code with it.

    python trial_line.py FIRST LAST

The EM of ``trial.py`` gives some best curves. In the logs of their steps the
best curves are a convex set, so a walk along the differences of these, as far
as no step goes below 0, meets others; that each is as likely is seen by its
likelihood. Each line is drawn by the family's own paper and ``polyfit``. No
line may be outside the range, and the walk, which climbs towards each end, has
to come near to it."""

import sys
import warnings
from collections import Counter

import numpy as np
import trial
from scipy import stats

inf = np.inf
FAMILIES = ["Weibull", "GumbelLEV", "Normal", "LogLogistic", "Gumbel",
            "Logistic", "LogNormal"]  # fmt: skip
#: Fixed before a result was seen
WALK, NEAR, CLOSE = 400, 1e-4, 0.05


def groups(S, W):
    """The cells in some range, those that the same rows hold as one."""
    held = np.flatnonzero(S.any(axis=0))
    tells = (S[:, held] != W[:, held]).any(axis=1)
    alike = np.vstack([S[tells], W[tells]])[:, held]
    new = np.append(True, (alike[:, 1:] != alike[:, :-1]).any(axis=0))
    return held, np.cumsum(new) - 1


LAWS = {
    "Weibull": stats.gumbel_l,
    "Gumbel": stats.gumbel_l,
    "GumbelLEV": stats.gumbel_r,
    "Normal": stats.norm,
    "LogNormal": stats.norm,
    "Logistic": stats.logistic,
    "LogLogistic": stats.logistic,
}


def line(dist, ages, F, S):
    """The parameters of the line through the chances ``F``, ``1 - S``. (The
    heights are worked out from the smaller of the two: the family's own
    formula has 1 - F, which loses its digits where F is 1e-16.)"""
    with np.errstate(all="ignore"):
        law = LAWS[dist.name]
        y = np.where(F < 0.5, law.ppf(F), law.isf(S))
        x = dist.mpp_x_transform(np.asarray(ages, dtype=float))
        if not np.all(np.isfinite(y)):
            return None
        fit = np.polyfit(x, y, 1)
        if not fit[0] > 0:
            return None
        return np.array(dist.unpack_rr(fit, "y"), dtype=float)


def of_package(dist, best, bounds):
    """The range, and the search that it came from."""
    from surpyval.univariate.parametric.fitters import line_range as L

    kept = []
    init = L._Search.__init__

    def keep(self, *args):
        kept.append(self)
        init(self, *args)

    L._Search.__init__ = keep
    try:
        found, ages = L.line_range(dist, best, bounds)[:2]
    finally:
        L._Search.__init__ = init
    return found, ages, kept[-1] if kept else None


class Known:
    """The best curves that the EM ends at, as the logs of their steps, and
    what makes a line of one and tells how likely it is."""

    def __init__(self, rows, dist, back, rng):
        self.dist, self.back = dist, back
        self.cells, self.S, self.W, self.n = trial.as_read(rows)
        p, flat, steep = trial.climb(self.S, self.W, self.n, rng)
        high = self.height(p)
        units = self.n.sum()
        done = (flat < 1e-9) & (steep < 1e-6 * units)
        done &= high > high.max() - 1e-9 * units
        self.there = done.sum() > 1
        if self.there:
            self.held, self.group = groups(self.S, self.W)
            self.size = self.group[-1] + 1
            p = self._drained(p, done)
            self.top = max(high.max(), self.height(p).max())
            self._steps(rows, p[done])

    def height(self, p):
        return trial.height(self.S, self.W, self.n, p)

    def _drained(self, p, done):
        """(masses that the EM is still draining are taken out, and it goes
        on)"""
        S, W, n = self.S, self.W, self.n
        mean = p[done].mean(axis=0)[self.held]
        gone = np.bincount(self.group, mean, self.size) < 1e-5
        p[:, self.held[gone[self.group]]] = 0.0
        for _ in range(20_000):
            s, w = p @ S.T, p @ W.T
            new = p * ((n / s) @ S + (n / w) @ (1 - W))
            new /= new.sum(axis=1, keepdims=True)
            moved, p = np.abs(new - p).max(), new
            if moved < 1e-15:
                break
        return p

    def _steps(self, rows, p):
        mass = np.array(
            [np.bincount(self.group, q[self.held], self.size) for q in p]
        )
        last = [
            self.cells[self.held[self.group == g]].max()
            for g in range(self.size)
        ]
        # (the end of a stretch is the next age)
        ends = np.unique(np.append(rows[:, :4].ravel(), inf))
        ends = np.array([ends[np.searchsorted(ends, a)] for a in last])
        if self.back:
            mass, ends = mass[:, ::-1], ends[::-1]
        left = np.cumsum(mass[:, ::-1], axis=1)[:, ::-1]
        some = np.flatnonzero(mass.mean(axis=0) > 1e-5)
        self.final = m = int(some[-1])
        u = np.log(left[:, :m] / (left[:, :m] - mass[:, :m]))
        self.u = np.maximum(u, 0.0)
        if self.back:
            # (until something has failed, read from the end, nothing is drawn)
            k = some[some > some[0]]
            self.V = np.array([np.arange(m) < i for i in k])
        else:
            k = some[(some < m) & np.isfinite(ends[some])]
            self.V = np.array([np.arange(m) <= i for i in k])
        self.ages = ends[k]

    def line(self, v, V=None):
        H = (self.V if V is None else V) @ v
        one, other = np.exp(-H), -np.expm1(-H)
        two = (one, other) if self.back else (other, one)
        return line(self.dist, self.ages, *two)

    def short(self, v):
        """How much less likely than the best the curve ``v`` is."""
        A = np.exp(-np.append(0.0, np.cumsum(v)))
        q = np.zeros(self.size)
        q[: self.final + 1] = A - np.append(A[1:], 0.0)
        q = q[::-1] if self.back else q
        full = np.zeros(len(self.cells))
        full[self.held[np.append(np.diff(self.group) > 0, True)]] = q
        return (self.top - self.height(full)) / self.n.sum()

    def short_of_package(self, q, bounds):
        """The same of the masses ``q`` on the package's pieces."""
        cells, mine = self.cells, np.zeros(len(self.cells))
        for j in np.flatnonzero(q):
            a, b = np.append(bounds, inf)[[j, j + 1]]
            a = bounds[j - 1] if a == inf else a
            place = cells == b if a == b else (cells > a) & (cells < b)
            if a < b and not (place & self.S.any(axis=0)).any():
                place = (cells > a) & (cells <= b)
            mine[place] += q[j] / place.sum()
        return (self.top - self.height(mine)) / self.n.sum()


def outside(found, got):
    """How far outside the range a line is, as a share."""
    scale = np.maximum(np.abs(got), 1e-3)
    return max(
        float(np.max((found.at_least - got) / scale)),
        float(np.max((got - found.at_most) / scale)),
    )


def walk(known, ways, rng, which, sign):
    """A climb of one parameter over the best curves."""
    value = [known.line(v) for v in known.u]
    value = [-inf if d is None else sign * d[which] for d in value]
    v, now = known.u[int(np.argmax(value))], max(value)
    for _ in range(WALK):
        d = rng.normal(size=len(ways)) @ ways
        d = d / np.abs(d).max()
        with np.errstate(all="ignore"):
            t = -v / d
        up = min(np.min(t[d < -1e-13], initial=20.0), 20.0)
        down = max(np.max(t[d > 1e-13], initial=-20.0), -20.0)
        here = v
        for share in rng.uniform(0, 1, 6) ** 2:
            for stop in (up, down):
                w = np.maximum(here + share * stop * d, 0.0)
                if w.sum() > 40.0:
                    # (next to nobody is left: all but out of digits)
                    continue
                got = known.line(w)
                if got is not None and sign * got[which] > now:
                    v, now = w, sign * got[which]
    return v, sign * now


def ends_given(found, search, known, bounds):
    """What is wrong with the curves that are given for the ends."""
    wrong, given = [], []
    for w in [search.inside, *search.shown.values()]:
        given.append(known.line(w, search.curves.V))
        q = search.curves.masses(w, len(bounds))
        # (one so far out that its chances are no numbers cannot be looked at)
        if w.sum() < 500.0 and known.short_of_package(q, bounds) > 1e-9:
            wrong.append(("less likely",))
    for which in (0, 1):
        for end, there in (
            (found.lower[which], found.lower_reached[which]),
            (found.upper[which], found.upper_reached[which]),
        ):
            off = [
                abs(g[which] - end) / max(abs(end), 1e-3)
                for g in given
                if g is not None
            ]
            if there and min(off) > 1e-6:
                wrong.append(("end not there", which, end))
    return wrong


def one(seed):
    import surpyval
    from surpyval.univariate.parametric.fitters import line_range as L

    dist = getattr(surpyval, FAMILIES[seed % len(FAMILIES)])
    rows = trial.drawn(seed)
    try:
        said, best, bounds, _ = trial.package(rows)
        if best is None:
            return said, [], None
        found, ages, search = of_package(dist, best, bounds)
    except L.NoLineRange as why:
        return f"refused: {str(why)[:50]}", [], None
    except ValueError as error:
        return f"no data: {type(error).__name__}", [], None
    if found is None:
        return "fewer than two ages", [], None
    rng = np.random.default_rng(seed + 2 * 10**6)
    known = Known(rows, dist, search.curves.back, rng)
    if not known.there:
        return "line, EM not there", [], None
    if not np.array_equal(known.ages, ages):
        return "line", [(seed, "ages", known.ages.tolist())], None
    wrong, far = ends_given(found, search, known, bounds), []
    for v in known.u:
        got = known.line(v)
        if got is not None and outside(found, got) > NEAR:
            wrong.append(("EM", got.tolist(), outside(found, got)))
    _, big, ways = np.linalg.svd(
        known.u - known.u.mean(axis=0), full_matrices=False
    )
    ways = ways[big > 1e-4]
    for which, sign in ((0, -1), (0, 1), (1, -1), (1, 1)) if len(ways) else ():
        v, here = walk(known, ways, rng, which, sign)
        if known.short(v) > 1e-12:
            far.append("walk left the best curves")
            continue
        got = known.line(v)
        if got is not None and outside(found, got) > NEAR:
            wrong.append(("walk", got.tolist(), outside(found, got)))
        end = (found.upper if sign > 0 else found.lower)[which]
        near = abs(here - end) / max(abs(here), 1e-3)
        far.append(near if np.isfinite(end) else inf)
    span = np.maximum(np.abs([found.upper, found.lower]), 1e-3)
    with np.errstate(invalid="ignore"):
        gap = [found.at_most - found.upper, found.lower - found.at_least]
        bracket = np.nan_to_num(np.array(gap) / span, posinf=inf) > 1e-4
    word = "line, bracket" if bracket.any() else "line"
    return word, [(seed, dist.name, *what) for what in wrong], far


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    said, faults, near = Counter(), [], []
    for seed in range(*map(int, sys.argv[1:3])):
        word, wrong, far = one(seed)
        said[word] += 1
        faults += wrong
        near += far or []
    for word, many in said.most_common():
        print(many, word)
    print("faults", len({f[0] for f in faults}))
    for fault in faults[:12]:
        print(fault)
    left = sum(isinstance(v, str) for v in near)
    near = np.array([v for v in near if not isinstance(v, str)])
    ends = near[np.isfinite(near)]
    print(left, "walks that left the best curves")
    print(len(ends), "ends walked to")
    print(int((ends < CLOSE).sum()), "of them come to within 5 %")
