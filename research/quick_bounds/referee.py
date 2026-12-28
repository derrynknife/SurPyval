"""An independent check of likelihood-ratio bounds.

The bound on a target (a parameter, the survival at a time, a quantile) at a
level is the end of the values about the estimate that the data do not reject:
those whose profile deviance, ``2 (l_max - max l)`` over the members with that
value, is at most the chi-squared value of the level. Here that profile is
worked out anew, with likelihoods written for the purpose (``families.py``):
nothing is taken from SurPyval but the estimates, as the place to begin.

    from referee import Referee
    r = Referee.of(model)                       # a fitted one-sample model
    r.end(("sf", 20.0), 0.05, "upper")          # an End: value, deviance, open
    r.judge(("param", "beta"), 0.05, "upper", bound, two_sided=True)

**The profile at a value.** The target is solved for one parameter in closed
form (or by bisection), so the rest is a search without constraints in one to
three coordinates in which the family's limits are straight lines. It is begun
from every valley known at the values next to it and from the best of many
points spread over a wide box, all of them together (Newton's steps with
halved lengths), and what is found is tried again about its best point.

**The end.** Values are taken outwards from the estimate until the profile is
over the critical value; the crossing is worked out by bisection, then the
whole box is searched again at the crossing and just beyond it, and the walk
goes on from there if anything lower is found. The end comes with the member
that is there (``th``) and ``exact`` works out its deviance in 40 digits by
other formulas: a member whose deviance is under the critical value proves that
the region gets that far, so "short" is never a matter of this search alone.

**The verdict** on a bound ``b`` (``judge``):

- ``right``: within 0.1% of the end (of its distance from the estimate if that
  is larger, for a target that can be negative);
- ``short``: the values between it and the end are allowed all the way;
  ``right (a gap)``: some between them are not, and it is where they begin;
- ``wide``: the profile at ``b`` is over the critical value; ``gap``: it is
  not, but values nearer to the estimate are not allowed;
- ``open where an end``, ``end where none``, and ``far where none`` for a
  number more than exp(12) times the estimate (or less than exp(-12) of it)
  where there is no end;
- ``fit rejected``: the estimate itself is not allowed at the level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from families import FAMILIES, Beta, limits_of, log1mexp
from scipy.stats import chi2, qmc

#: An end is right within this share of it.
TOLERANCE = 1e-3
#: How far from the estimate the walk goes, on the target's scale, before the
#: side is called open: factors of exp(REACH) for one that is above 0
#: (exp(SHAPE_REACH) for a shape, where the digits end sooner).
REACH, SHAPE_REACH = 700.0, 60.0


@dataclass
class End:
    value: float  # natural units
    v: float  # on the walk's scale
    th: np.ndarray | None
    deviance: float
    critical: float
    open: bool = False
    evaluations: int = 0
    path: list = field(default_factory=list)  # (v, deviance) from the estimate


class Data:
    """The rows by kind, with equal rows put together."""

    def __init__(self, x, c, n, t):
        x, c, n = np.asarray(x, float), np.asarray(c), np.asarray(n, float)
        t = np.asarray(t, float).reshape(len(c), 2)
        if x.ndim == 1:
            x = np.column_stack([x, x])
        rows = np.column_stack([c, x, t])
        rows, back = np.unique(rows, axis=0, return_inverse=True)
        n = np.bincount(back.ravel(), weights=n)
        self.rows = [
            (int(r[0]), r[1], r[2], r[3], r[4], k) for r, k in zip(rows, n)
        ]
        c, x, xr, tl, tr = rows.T
        self.kind = {k: c == k for k in (0, 1, -1, 2)}
        self.x, self.xr, self.n = x, xr, n
        # Every time that is asked of the family, once
        cut = np.isfinite(tl) | np.isfinite(tr)
        self.cut = cut
        self.tl, self.tr = tl, tr
        times = [x, xr[c == 2], tl[np.isfinite(tl)], tr[np.isfinite(tr)]]
        self.times, _ = np.unique(np.concatenate(times), return_inverse=True)
        find = self.times.searchsorted
        self.at, self.at_r = find(x), find(xr)
        self.at_tl = np.where(np.isfinite(tl), find(tl), 0)
        self.at_tr = np.where(np.isfinite(tr), find(tr), 0)
        self.none_l, self.none_r = ~np.isfinite(tl), ~np.isfinite(tr)
        self.at_tl = np.minimum(self.at_tl, len(self.times) - 1)
        self.at_tr = np.minimum(self.at_tr, len(self.times) - 1)


def _yes(data):
    return True


def _between(ls0, lF0, ls1, lF1):
    """The log of the chance between two times, from the smaller tails."""
    # (nan where a law is so wide that a window's chance is lost in rounding:
    # a member nearer by, or a limit's law, has the same likelihood)
    a, b = ls1 - ls0, lF0 - lF1
    late = np.where(a < -1e-10, ls0 + log1mexp(a), np.nan)
    early = np.where(b < -1e-10, lF1 + log1mexp(b), np.nan)
    return np.where(ls0 < lF1, late, early)


class Referee:
    def __init__(self, family, data, estimate, seed=0):
        self.f = family
        self.laws = [family] + limits_of(type(family).__name__)
        self.d = data
        self.laws = [w for w in self.laws if getattr(w, "fits", _yes)(data)]
        self.th0 = family.inner(np.asarray(estimate, float))
        self.seed = seed
        self.count = 0
        times = data.times[np.isfinite(data.times)]
        if not family.line:
            times = np.log(times[times > 0])
        self.spread = max(float(np.ptp(times)), 1e-3)
        if hasattr(family, "names") and family.names == ("shape", "rate"):
            family.tau = float(np.max(data.times[np.isfinite(data.times)]))
        for law in self.laws:
            if hasattr(law, "begin"):
                law.begin(data)
            elif hasattr(law, "of_scale"):
                law.tau = float(np.median(times))
        self.deviance_of_fit = 0.0
        self.law_tops = [-np.inf] * len(self.laws)
        self.top, self.th_top = self._highest()
        self.deviance_of_fit = 2 * (self.top - self.loglik(self.th0[None])[0])

    @classmethod
    def of(cls, model, seed=0):
        """The referee of a fitted SurPyval model without an offset, a
        limited share or a share failed at 0."""
        plain = model.gamma == 0 and model.lfp_p == 1 and model.f0 == 0
        if not plain or model.dist.name not in FAMILIES:
            raise ValueError("Not a plain model of a family written here.")
        model._ensure_surv_data()
        s = model.surv_data
        return cls(
            FAMILIES[model.dist.name](),
            Data(s.x, s.c, s.n, s.t),
            np.asarray(model.params, float),
            seed,
        )._like(model)

    def _like(self, model):
        """The same, where the likelihood is SurPyval's (its counts and
        windows are read as SurPyval reads them)."""
        here = self.loglik(self.th0[None])[0]
        there = float(model.log_likelihood)
        if not abs(here - there) < 1e-5 * (1 + abs(there)):
            raise ValueError(f"The log-likelihood is {here}, not {there}.")
        return self

    # ------------------------------------------------------- the likelihood

    def loglik(self, th, law=0):
        """The log-likelihood at each row of natural parameters."""
        th = np.atleast_2d(np.asarray(th, float))
        self.count += len(th)
        step = max(1, 400_000 // len(self.d.times))
        out = [
            self._some(th[i : i + step], self.laws[law])
            for i in range(0, len(th), step)
        ]
        return np.concatenate(out)

    def _some(self, th, f_):
        d = self.d
        with np.errstate(all="ignore"):
            f, s, F = f_.logs(th, d.times)
            total = np.zeros(len(th))
            rows = d.kind[0]
            total += f[:, d.at[rows]] @ d.n[rows]
            # Every other row is a chance to be between two times, inside
            # its window: a right censored one's end is its exit time, a left
            # censored one's start its entry time
            low = np.where(d.kind[-1], d.at_tl, d.at)
            high = np.where(d.kind[1], d.at_tr, d.at)
            high = np.where(d.kind[2], d.at_r, high)
            part = self._window(
                s, F, low, high, d.kind[-1] & d.none_l, d.kind[1] & d.none_r
            )
            rows = ~d.kind[0]
            total += part[:, rows] @ d.n[rows]
            if d.cut.any():
                part = self._window(s, F, d.at_tl, d.at_tr, d.none_l, d.none_r)
                total -= part[:, d.cut] @ d.n[d.cut]
        good = np.isfinite(total) & np.all(np.isfinite(th), axis=1)
        return np.where(good, total, -np.inf)

    @staticmethod
    def _window(s, F, low, high, none_l, none_r):
        """The log of the chance to be between two times, by their columns;
        ``none_l`` and ``none_r`` say where there is no such time."""
        # (a ``Tail`` knows one of the two logs only, the other is +inf)
        s_all = np.where(np.isposinf(s[:, :1]), np.inf, 0.0)
        F_all = np.where(np.isposinf(F[:, :1]), np.inf, 0.0)
        return _between(
            np.where(none_l, s_all, s[:, low]),
            np.where(none_l, -np.inf, F[:, low]),
            np.where(none_r, -np.inf, s[:, high]),
            np.where(none_r, F_all, F[:, high]),
        )

    def exact(self, th):
        """The deviance of a member in 40 digits, from the highest
        likelihood found, itself worked out in 40 digits."""
        k, at = self.th_top
        top = self.laws[k].exact(at, self.d.rows)
        k, at = th
        return 2 * (top - self.laws[k].exact(at, self.d.rows))

    # ------------------------------------------------------- the search

    def _search(self, target, v, starts, rounds=60, law=0):
        """Newton's steps from every start at once; ``(neg_ll, u)`` of each
        that ended, best first."""

        def g(u):
            with np.errstate(all="ignore"):
                th = self.laws[law].place(target, v, u)
            return -self.loglik(th, law)

        u = np.array(starts, float)
        k, p = u.shape
        at = g(u)
        keep = np.isfinite(at)
        u, at = u[keep], at[keep]
        if not len(u):
            return at, u
        pairs = [(i, j) for i in range(p) for j in range(i)]
        steps = np.zeros((1 + 2 * p + len(pairs), p))
        for i in range(p):
            steps[1 + 2 * i, i], steps[2 + 2 * i, i] = 1, -1
        for m, (i, j) in enumerate(pairs):
            steps[1 + 2 * p + m, [i, j]] = 1
        damp = np.full(len(u), 1e-3)
        done = np.zeros(len(u), bool)
        h = 1e-4
        for _ in range(rounds):
            live = np.flatnonzero(~done)
            if not len(live):
                break
            uu = u[live]
            around = (uu[:, None, :] + h * steps[None]).reshape(-1, p)
            y = g(around).reshape(len(live), -1)
            grad = np.zeros((len(live), p))
            hess = np.zeros((len(live), p, p))
            for i in range(p):
                up, down = y[:, 1 + 2 * i], y[:, 2 + 2 * i]
                grad[:, i] = (up - down) / (2 * h)
                hess[:, i, i] = (up + down - 2 * y[:, 0]) / h**2
            for m, (i, j) in enumerate(pairs):
                mixed = (
                    y[:, 1 + 2 * p + m]
                    - y[:, 1 + 2 * i]
                    - y[:, 1 + 2 * j]
                    + y[:, 0]
                ) / h**2
                # (one-sided differences: take off the half steps' curves)
                hess[:, i, j] = hess[:, j, i] = mixed
            bad = ~np.isfinite(grad).all(1) | ~np.isfinite(hess).all((1, 2))
            grad[bad], hess[bad] = 0.0, np.eye(p)
            w, V = np.linalg.eigh(hess)
            size = np.maximum(np.abs(w).max(1, keepdims=True), 1e-6)
            w = np.maximum(np.abs(w), 1e-9 * size) + 1e-9
            along = np.einsum("nji,nj->ni", V, grad)
            tries = damp[live][:, None] * np.array([0.0, 1, 30, 1e3, 1e5])
            step = -along[:, None, :] / (w[:, None, :] + tries[..., None])
            long = np.sqrt((step**2).sum(-1, keepdims=True))
            step *= np.minimum(1.0, 3.0 / np.maximum(long, 1e-300))
            cand = uu[:, None, :] + np.einsum("nij,nkj->nki", V, step)
            value = g(cand.reshape(-1, p)).reshape(len(live), -1)
            value = np.where(np.isfinite(value), value, np.inf)
            best = value.argmin(1)
            low = value[np.arange(len(live)), best]
            gain = at[live] - low
            better = gain > 0
            moved = live[better]
            u[moved] = cand[better, best[better]]
            at[moved] = low[better]
            scale = np.array([0.01, 0.2, 5, 100, 1e4])[best]
            damp[live] = np.where(better, damp[live] * scale, damp[live] * 1e3)
            damp[live] = np.clip(damp[live], 1e-8, 1e12)
            done[live] = (better & (gain < 1e-10)) | (
                ~better & (damp[live] > 1e8)
            )
        order = np.argsort(at)
        return at[order], u[order]

    def _spread(self, target, v, points, seed, about, law=0):
        """The best few of many points spread over the box."""
        f = self.laws[law]
        middle, wide = f.middle(target, about, self.spread)
        p = len(middle)
        raw = qmc.Sobol(p, seed=seed).random(points)
        # Half of them near the middle, half everywhere
        z = 2 * raw - 1
        near = np.sign(z) * np.abs(z) ** 2.5
        z = np.where((np.arange(points) % 2)[:, None] == 0, z, near)
        u = middle + wide * z
        with np.errstate(all="ignore"):
            at = -self.loglik(f.place(target, v, u), law)
        order = np.argsort(at)
        chosen = []
        for k in order:
            if not np.isfinite(at[k]) or len(chosen) >= 10:
                break
            gap = [np.max(np.abs(u[k] - o) / wide) for o in chosen]
            if not gap or min(gap) > 0.08:
                chosen.append(u[k])
        return chosen

    def _highest(self):
        """The highest likelihood that can be found, and where."""
        target = ("full", None)
        best = (-np.inf, (0, self.th0))
        for law, f in enumerate(self.laws):
            middle, _ = f.middle(target, self.th0, self.spread)
            starts = [middle]
            starts += self._spread(target, 0.0, 4096, 1, self.th0, law)
            at, u = self._search(target, 0.0, starts, 150, law)
            if not len(at):
                continue
            at, u = self._again(target, 0.0, at, u, law)
            self.law_tops[law] = -at[0]
            if -at[0] > best[0] + 1e-9:
                best = (-at[0], (law, f.place(target, 0.0, u[:1])[0]))
        return best

    def _again(self, target, v, at, u, law=0):
        """About the best point, by smaller and smaller clouds, and Newton's
        steps from the best of them."""
        rng = np.random.default_rng(self.seed)
        best = u[0].copy()
        starts = []
        for size in (1.0, 0.3, 0.1, 0.03):
            cloud = best + size * rng.normal(size=(24, len(best)))
            with np.errstate(all="ignore"):
                y = -self.loglik(self.laws[law].place(target, v, cloud), law)
            k = int(np.argmin(y))
            starts.append(cloud[k])
        at2, u2 = self._search(target, v, starts, 80, law)
        at, u = np.append(at, at2), np.vstack([u, u2]) if len(u2) else u
        order = np.argsort(at)
        return at[order], u[order]

    @staticmethod
    def _valleys(at, u, keep=8):
        """The different ends of a search, best first."""
        out = []
        for y, w in zip(at, u):
            if y > at[0] + 40 or len(out) >= keep:
                break
            if all(np.max(np.abs(w - o[1])) > 0.02 for o in out):
                out.append((y, w))
        return out

    def profile(self, target, v, starts=(), points=0, seed=2):
        """``(deviance, valleys)`` of the target at the scaled value ``v``:
        from the ``starts`` given and the best of ``points`` spread over the
        box. A start, and a valley, is ``(law, u)``: the family's own or a
        limit's."""
        valleys = []
        for law, f in enumerate(self.laws):
            own = target if law == 0 else f.told(target)
            if own is None:
                continue
            mine = [u for k, u in starts if k == law]
            if points:
                abouts = {tuple(self.th0)}
                if self.th_top[0] == 0 and law == 0:
                    abouts.add(tuple(self.th_top[1]))
                for about in abouts:
                    about = np.array(about)
                    mine.append(f.middle(own, about, self.spread)[0])
                    mine += self._spread(own, v, points, seed, about, law)
            if not mine:
                continue
            at, u = self._search(own, v, mine, law=law)
            if not len(at):
                continue
            if points:
                at, u = self._again(own, v, at, u, law)
            self._note(own, v, at[0], u[0], law)
            valleys += [(y, (law, w)) for y, w in self._valleys(at, u)]
        if not valleys:
            return np.inf, []
        valleys.sort(key=lambda one: one[0])
        return 2 * (valleys[0][0] + self.top), valleys

    def _note(self, target, v, at, u, law):
        """A likelihood above the highest known is the highest."""
        if -at > self.top + 1e-9:
            self.top = -at
            there = self.laws[law].place(target, v, u[None])[0]
            self.th_top = (law, there)
            fit = self.loglik(self.th0[None])[0]
            self.deviance_of_fit = 2 * (self.top - fit)

    # ------------------------------------------------------- the ends

    def estimate(self, target):
        """The target at the estimate, scaled."""
        what, at = target
        if what == "param":
            value = self.f.outer(self.th0)[self.f.names.index(at)]
            return float(self.f.scaled(target, value))
        if what == "sf":
            with np.errstate(all="ignore"):
                s = self.f.logs(self.th0[None], np.array([float(at)]))[1]
            return float(-np.log(-s[0, 0]))
        lo, hi = -700.0, 700.0
        if self.f.line:
            wide = 1e6 * (1 + self.spread)
            lo, hi = -wide, wide
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            t = mid if self.f.line else math.exp(mid)
            with np.errstate(all="ignore"):
                F = self.f.logs(self.th0[None], np.array([t]))[2][0, 0]
            lo, hi = (mid, hi) if F < math.log(at) else (lo, mid)
        return 0.5 * (lo + hi)

    @staticmethod
    def critical(alpha, two_sided):
        return float(chi2.ppf(1 - (alpha if two_sided else 2 * alpha), 1))

    def _limits(self, target):
        """The scaled values beyond which there is nothing."""
        if target[0] == "sf":
            return -6.56, 700.0  # (1e-300, and 1 to rounding)
        if target[0] == "quantile" and self.f.names == ("alpha", "beta"):
            if type(self.f).__name__ == "Beta":
                return -700.0, -1e-15
        if target == ("param", "P"):
            return math.log(self.f.FLAT), np.inf
        return -np.inf, np.inf

    def end(self, target, alpha, side, two_sided=True, points=512):
        """The end of the values about the estimate on one ``side``."""
        c = self.critical(alpha, two_sided)
        way = 1.0 if side == "upper" else -1.0
        low, high = self._limits(target)
        v0 = min(max(self.estimate(target), low), high)
        begun = self.count
        first = self.profile(target, v0, points=points)
        path = [(v0, first[0])]
        if first[0] > c:
            return End(
                self.f.natural(target, v0), v0, None, first[0], c, path=path
            )
        # A first step at which the deviance is about a tenth of the level
        step = 0.05 if not self.f.signed(target) else 0.05 * self.spread
        valleys = first[1]
        for _ in range(40):
            D = self.profile(target, v0 + way * step, [u for _, u in valleys])
            if D[0] > first[0] + 0.5 * c:
                step *= 0.4
            elif D[0] < first[0] + 0.02 * c and step < 5:
                step *= 2.0
            else:
                break
        unit = 1.0
        if self.f.signed(target):
            unit = max(self.spread, abs(v0))
        inside, known = v0, valleys
        shape = target[0] == "param" and target[1] in self.f.shapes
        reach = SHAPE_REACH if shape else REACH
        grow = step
        k = 0
        while True:
            v = min(max(inside + way * grow, low), high)
            k += 1
            D, new = self.profile(
                target, v, [u for _, u in known], points, seed=2 + k
            )
            path.append((v, D))
            if D <= c:
                inside, known = v, new
                far = abs(v - v0) > reach * unit or v in (low, high)
                far |= abs(v - v0) > 6 * unit and self._runs(target, way, c)
                if far:
                    where = math.inf if way > 0 else -math.inf
                    value = self._edge(target, way)
                    return End(
                        value,
                        where,
                        None,
                        D,
                        c,
                        True,
                        self.count - begun,
                        path,
                    )
                # (smaller steps near the level, longer ones where it is flat)
                before = path[-2]
                slope = (D - before[1]) / max(abs(v - before[0]), 1e-300)
                left = (c - D) / slope if slope > 0 else np.inf
                grow = max(min(grow * 1.6, 0.6 * left), 0.15 * grow, 1e-7)
                continue
            cross, D, u = self._cross(target, inside, v, c, known, new)
            # The whole box again, at the end and just past it
            past = cross + way * max(1e-4 * abs(cross - v0), 1e-9)
            again = [u for _, u in known + new]
            found = None
            for place in (cross, past):
                deep = self.profile(target, place, again, 4 * points, 97)
                if deep[0] <= c - 1e-7 * (1 + c) and place == past:
                    found = (place, deep[1])
                elif deep[0] < c - 1e-3 and place == cross:
                    found = (place, deep[1])
            if found is not None and k < 200:
                inside, known = found
                path.append((inside, c))
                grow = max(abs(v - inside) * 0.5, 1e-6)
                continue
            law, u = u
            own = target if law == 0 else self.laws[law].told(target)
            th = (law, self.laws[law].place(own, cross, u[None])[0])
            return End(
                self.f.natural(target, cross),
                cross,
                th,
                D,
                c,
                False,
                self.count - begun,
                path,
            )

    def _runs(self, target, way, c):
        """Whether the parameter runs off this way to a limit that the level
        allows."""
        what, at = target
        ends = (math.inf,) if way > 0 else (0.0, -math.inf)
        if what == "sf":
            ends = (1.0,) if way > 0 else (0.0,)
        for law, top in zip(self.laws[1:], self.law_tops[1:]):
            to = law.toward.get(at if what == "param" else what)
            there = to in ends
            if there and 2 * (self.top - top) <= c:
                return True
        return False

    def _edge(self, target, way):
        """The value at the end of the target's range."""
        if target[0] == "sf":
            return 1.0 if way > 0 else 0.0
        if way > 0:
            beta = target[0] == "quantile" and isinstance(self.f, Beta)
            return 1.0 if beta else math.inf
        return -math.inf if self.f.signed(target) else 0.0

    def _cross(self, target, inside, outside, c, known, new):
        """Where the lowest valley passes ``c``."""
        starts = [u for _, u in known + new]
        a, b = inside, outside
        best = known[0][1]
        for _ in range(60):
            if abs(b - a) < 1e-11 * (1 + abs(a)):
                break
            mid = 0.5 * (a + b)
            D, found = self.profile(target, mid, starts)
            if D <= c:
                a, best = mid, found[0][1]
            else:
                b = mid
            if abs(b - a) < 0.02 * abs(outside - inside) and found:
                starts = [u for _, u in found] + [best]
        D, found = self.profile(target, a, [best])
        return a, D, found[0][1] if found else best

    # ------------------------------------------------------- the verdict

    def judge(self, target, alpha, side, bound, two_sided=True, end=None):
        """``(verdict, end)`` of a bound."""
        end = end or self.end(target, alpha, side, two_sided)
        c, f = end.critical, self.f
        way = 1.0 if side == "upper" else -1.0
        if end.th is None and not end.open:
            return "fit rejected", end
        if not np.isfinite(bound) and np.isnan(bound):
            return "nan", end
        v0 = self.estimate(target)
        hat = f.natural(target, v0)
        if target[0] == "quantile":
            at_edge = bound in (0.0, np.inf, -np.inf)
        elif target[0] == "sf":
            at_edge = bound in (0.0, 1.0)
        else:
            at_edge = bound in (0.0, np.inf, -np.inf)
        if end.open:
            if at_edge or (target[0] == "sf" and way > 0 and bound > 0.999):
                return "right", end
            far = float(f.scaled(target, bound)) - v0
            unit = max(self.spread, abs(v0)) if f.signed(target) else 1.0
            if abs(far) > 12 * unit:
                return "far where none", end
            return "end where none", end
        size = abs(end.value)
        if f.signed(target):
            size = max(abs(end.value - hat), 0.0)
        if abs(bound - end.value) <= TOLERANCE * size:
            return "right", end
        short = (bound - end.value) * way < 0
        if short:
            # Is all between them allowed?
            b = float(f.scaled(target, bound))
            if (b - v0) * way < 0:
                return "short", end
            valleys = []
            for v in np.linspace(b, end.v, 12)[:-1]:
                D, found = self.profile(target, v, valleys, 512, 11)
                valleys = [u for _, u in found]
                if D > c + 1e-3:
                    return "right (a gap)", end
            return "short", end
        if at_edge:
            return "open where an end", end
        b = float(f.scaled(target, bound))
        D, _ = self.profile(target, b, [], 4096, 12)
        return ("gap" if D <= c else "wide"), end
