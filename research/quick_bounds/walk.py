"""A walk along the edge of the likelihood region, beside today's searches.

A bound on ``P`` is its extreme over ``F <= c``, ``F`` half the deviance and
``c`` half the critical value. There ``grad F = m grad P`` with ``m > 0`` and
``F = c``: ``k + 1`` equations in ``k + 1`` unknowns, solved by Newton's steps
in coordinates in which ``F`` is ``|z|^2 / 2`` near the fit. Slopes are central
differences here, and counted as the likelihoods that they cost.

``switched_on()`` puts it before today's searches: a bound that the test
trusts is taken, any other is left to them. Nothing in the package changes.
"""

from contextlib import contextmanager

import numpy as np

from surpyval._likelihood_ratio import engine, search
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches as Base
from surpyval.univariate.parametric._likelihood_ratio_extended import (
    ExtendedLikelihoodRatio,
)
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion

H = 1e-4  # the step of the differences, in standard errors
TRUST = {"asked": 0, "trusted": 0, "why": {}}


class Problem:
    """``F`` and ``P`` in whitened coordinates about the fit."""

    def __init__(self, searches, free, crit):
        self.s, self.free, self.c = searches, free, crit / 2.0
        self.coords, boxes = searches._lr_coords()
        self.hat = np.asarray(searches.params, dtype=float)
        self.u0 = np.array([self.coords[j].to_u(self.hat[j]) for j in free])
        cov = searches._lr_wald_cov_u(self.coords, free, self.hat)
        self.L = None
        self.nll0 = searches._lr_reference_nll()
        if cov is not None and np.all(np.isfinite(cov)):
            try:
                self.L = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                pass
        self.k = len(free)
        self.kept = {}
        if self.L is not None:
            self._again()

    def _again(self):
        """The whitening from second differences: the covariance can be that
        of other coordinates, or off."""
        H0 = second(self.F, np.zeros(self.k), 1e-2)
        self.off = np.nan
        w = np.linalg.eigvalsh(H0) if np.all(np.isfinite(H0)) else [np.nan]
        if not (w[0] > 1e-3 and w[-1] < 1e3):
            self.L = None
            return
        self.off = max(w[-1], 1 / w[0])
        self.L = self.L @ np.linalg.inv(np.linalg.cholesky(H0)).T
        self.kept.clear()

    def theta(self, z):
        out = self.hat.copy()
        u = self.u0 + self.L @ z
        for j, v in zip(self.free, u):
            out[j] = self.coords[j].from_u(v)
        return out

    def F(self, z):
        key = z.tobytes()
        if key not in self.kept:
            v = self.s._lr_neg_ll(self.theta(z)) - self.nll0
            self.kept[key] = v if np.isfinite(v) else np.inf
        return self.kept[key]


def slope(f, z, h=H):
    out = np.empty(len(z))
    for i, e in enumerate(np.eye(len(z)) * h):
        out[i] = (f(z + e) - f(z - e)) / (2 * h)
    return out


def second(f, z, h=1e-3):
    """Second differences, ``2 k^2 + 1`` values."""
    k, E = len(z), np.eye(len(z)) * h
    at, out = f(z), np.empty((k, k))
    up, down = [f(z + e) for e in E], [f(z - e) for e in E]
    for i in range(k):
        out[i, i] = (up[i] - 2 * at + down[i]) / h**2
        for j in range(i):
            both = f(z + E[i] + E[j]) + f(z - E[i] - E[j])
            out[i, j] = out[j, i] = (
                both - up[i] - up[j] - down[i] - down[j] + 2 * at
            ) / (2 * h**2)
    return out


def sr1(B, s, y):
    r = y - B @ s
    d = r @ s
    return B if abs(d) <= 1e-8 * np.linalg.norm(r) * np.linalg.norm(s) else (
        B + np.outer(r, r) / d
    )


class End:
    def __init__(self, z, value, m, ok, left):
        self.z, self.value, self.m, self.ok, self.left = z, value, m, ok, left


def newton(p, P, c, z, m, BF, BP, steps=25, tol=1e-7):
    """Newton's steps on ``grad F = m grad P, F = c`` from ``z``."""
    gF, gP, f = slope(p.F, z), slope(P, z), p.F(z)
    left = np.inf
    for turn in range(steps):
        if turn and turn % 6 == 0:
            # (a ridge: the slopes alone do not learn the bends)
            HF, HP = second(p.F, z), second(P, z)
            if np.all(np.isfinite(HF)) and np.all(np.isfinite(HP)):
                BF, BP = HF, HP
        if not (np.all(np.isfinite(gF)) and np.all(np.isfinite(gP))):
            return End(z, np.nan, m, False, left), BF, BP
        if m is None:
            m = max((gF @ gP) / (gP @ gP), 1e-12)
        r = gF - m * gP
        size = np.linalg.norm(gF)
        left = max(np.linalg.norm(r) / max(size, 1e-300), abs(f - c) / c)
        if left < tol and m > 0:
            return End(z, P(z), m, True, left), BF, BP
        M = BF - m * BP
        # (held to a maximum along the edge: M positive on its tangent)
        q = gP / np.linalg.norm(gP)
        T = np.linalg.svd(np.eye(len(z)) - np.outer(q, q))[0][:, :-1]
        if T.shape[1]:
            w, V = np.linalg.eigh(T.T @ M @ T)
            if w[0] < 0.1:
                M = M + T @ V @ np.diag(np.maximum(0.1, abs(w)) - w) @ V.T @ T.T
        A = np.block([[M, -gP[:, None]], [gF[None, :], np.zeros((1, 1))]])
        try:
            step = np.linalg.solve(A, -np.append(r, f - c))
        except np.linalg.LinAlgError:
            return End(z, np.nan, m, False, left), BF, BP
        dz, dm = step[:-1], step[-1]
        # (at most one standard error or half the way out at once)
        far = np.linalg.norm(dz) / max(1.0, 0.5 * np.sqrt(2 * c))
        share = min(1.0, 1.0 / far) if far > 0 else 1.0
        for _ in range(12):
            there = z + share * dz
            fn = p.F(there)
            if np.isfinite(fn) and abs(fn - c) < max(2 * abs(f - c), 1.0 * c):
                break
            share *= 0.5
        else:
            return End(z, np.nan, m, False, left), BF, BP
        nF, nP = slope(p.F, there), slope(P, there)
        BF, BP = sr1(BF, there - z, nF - gF), sr1(BP, there - z, nP - gP)
        z, f, gF, gP = there, fn, nF, nP
        m = m + share * dm
        if not m > 0:
            m = None
    return End(z, np.nan, m, False, left), BF, BP


def ray(p, way, tries=40):
    """Where the ray from the fit leaves the region, ``None`` if not within
    20 times where an ellipsoid would end."""
    r0 = np.sqrt(2 * p.c)
    lo, hi, r, flo = 0.0, np.inf, r0, -p.c
    for _ in range(tries):
        f = p.F(r * way) - p.c
        if abs(f) < 1e-3 * p.c:
            return r
        if f < 0:
            lo, flo = r, f
        else:
            hi = r
        # (F grows as the square: the root of F's square root)
        r = r * np.sqrt(p.c / max(f + p.c, 1e-9)) if np.isfinite(f) else r / 2
        if not lo < r < hi:
            r = 0.5 * (lo + hi) if np.isfinite(hi) else 2 * lo
        if r > 20 * r0:
            return None
    return r


def rays(p):
    if not hasattr(p, "axes"):
        p.axes = [(e, ray(p, e)) for a in np.eye(p.k) for e in (a, -a)]
    return p.axes


def extreme(p, P0, d):
    """``(value, why)``: the bound on one side, and why it is not trusted
    (``""`` where it is)."""
    seen = {}

    def P(z):
        key = z.tobytes()
        if key not in seen:
            v = d * float(P0(p.theta(z)))
            seen[key] = v if np.isfinite(v) else np.nan
        return seen[key]

    k = p.k
    zero = np.zeros(k)
    g = slope(P, zero)
    if not (np.all(np.isfinite(g)) and np.linalg.norm(g) > 1e-10):
        return np.nan, "no slope at the fit"
    BF, BP = np.eye(k), second(P, zero, 1e-2)
    if not np.all(np.isfinite(BP)):
        BP = np.zeros((k, k))
    z, m = zero, None
    for t in (0.5, 1.0):
        c = p.c * t * t
        if t == 0.5:
            z = np.sqrt(2 * c) * g / np.linalg.norm(g)
        else:
            z, m = z * t / 0.5, m * t / 0.5
        end, BF, BP = newton(p, P, c, z, m, BF, BP)
        if not end.ok:
            return end.value, "no end"
        z, m = end.z, end.m
    # back onto the edge along the slope of F
    gF = slope(p.F, end.z)
    for _ in range(3):
        off = p.F(end.z) - p.c
        if abs(off) < 1e-10:
            break
        end.z = end.z - off * gF / (gF @ gF)
    value = P(end.z)
    # THE TEST
    HF, HP = second(p.F, end.z), second(P, end.z)
    gP = slope(P, end.z)
    M = HF - end.m * HP
    q = gP / np.linalg.norm(gP)
    T = np.linalg.svd(np.eye(k) - np.outer(q, q))[0][:, :-1]
    if k > 1 and not np.linalg.eigvalsh(T.T @ M @ T)[0] > 0.05:
        return d * value, "not a clear maximum along the edge"
    r0 = np.sqrt(2 * p.c)
    out = rays(p)
    if any(r is None or not r0 / 3 < r < 3 * r0 for _, r in out):
        return d * value, "the region runs far out"
    if not p.s._lr_reference_deviance() <= 1e-8:
        return d * value, "a limit fits better"
    # other starts: the ends of the rays, the three furthest
    others = sorted(
        (r * e for e, r in out),
        key=lambda y: -np.nan_to_num(P(y), nan=-1e300),
    )
    for y in [y for y in others[:3] if P(y) > P(zero)] if k > 1 else []:
        if P(y) > value + 1e-9 * max(1, abs(value)):
            return d * value, "a point of the edge is further"
        other, _, _ = newton(p, P, p.c, y, None, np.eye(k), BP, 12, 1e-4)
        # (as far as it would be on the edge itself)
        if not other.ok:
            continue
        there = P(other.z) - (p.F(other.z) - p.c) / other.m
        if there > value + 1e-6 * max(1, abs(value)):
            return d * value, "another end is further"
    return d * value, ""


# --- before today's searches -------------------------------------------------
_off = [0]


@contextmanager
def _today():
    _off[0] += 1
    try:
        yield
    finally:
        _off[0] -= 1


def _problem(s, free, crit):
    kept = s.__dict__.setdefault("_lr_quick", {})
    key = (tuple(free), crit)
    if key not in kept:
        with _today(), np.errstate(all="ignore"):
            kept[key] = Problem(s, free, crit)
    return kept[key]


def _note(why):
    TRUST["asked"] += 1
    TRUST["trusted"] += not why
    TRUST["why"][why or "trusted"] = TRUST["why"].get(why or "trusted", 0) + 1


def quick(s, psi, free, crit, d):
    with _today(), np.errstate(all="ignore"):
        p = _problem(s, free, crit)
        if p.L is None:
            value, why = np.nan, "no scale"
        else:
            try:
                value, why = extreme(p, psi, d)
            except np.linalg.LinAlgError:
                value, why = np.nan, "numbers"
    _note(why)
    return value, why


@contextmanager
def switched_on():
    side, region = Base._lr_param_side, Base._lr_region
    bounds = Base._cb_lr_psi_bounds
    over = LikelihoodRegion.__dict__["_cb_lr_psi_bounds"]

    def param_side(self, idx, crit, direction):
        if _off[0]:
            return side(self, idx, crit, direction)
        free = [j for j in range(len(self.params))
                if j not in self._user_fixed_idx()]
        kept = self.__dict__.setdefault("_lr_quick_sides", {})
        key = (idx, crit, direction)
        if key not in kept:
            coord = self._lr_coords()[0][idx]
            v, why = quick(
                self, lambda t: coord.to_u(t[idx]), free, crit, direction
            )
            if why:
                with _today():
                    kept[key] = side(self, idx, crit, direction)
            else:
                kept[key] = coord.from_u(v)
        return kept[key]

    def lazy(self, free, crit):
        return region(self, free, crit) if _off[0] else (None, None, None)

    extended = ExtendedLikelihoodRatio._lr_region

    def lazy_extended(self, free, crit):
        if _off[0]:
            return extended(self, free, crit)
        return (None, None, None)

    def psi_bounds(today):
        def f(self, psi_of, free, crit, lo, hi, ends, box, seeds,
              trace=None, unsettled=None):
            if _off[0]:
                return today(self, psi_of, free, crit, lo, hi, ends, box,
                             seeds, trace, unsettled=unsettled)
            out, need = [np.nan, np.nan], [False, False]
            for i, (w, d) in enumerate(((lo, -1.0), (hi, 1.0))):
                if w:
                    v, why = quick(self, psi_of, free, crit, d)
                    out[i], need[i] = v, bool(why)
            if any(need):
                with _today():
                    reg = self._lr_region(free, crit)
                    got = today(self, psi_of, free, crit, *need, ends, *reg,
                                unsettled=unsettled)
                out = [g if n else o for g, n, o in zip(got, need, out)]
            return out[0], out[1]
        return f

    Base._lr_param_side, Base._lr_region = param_side, lazy
    Base._cb_lr_psi_bounds = psi_bounds(bounds)
    LikelihoodRegion._cb_lr_psi_bounds = psi_bounds(over)
    ExtendedLikelihoodRatio._lr_region = lazy_extended
    try:
        yield
    finally:
        ExtendedLikelihoodRatio._lr_region = extended
        Base._lr_param_side, Base._lr_region = side, region
        Base._cb_lr_psi_bounds = bounds
        LikelihoodRegion._cb_lr_psi_bounds = over
