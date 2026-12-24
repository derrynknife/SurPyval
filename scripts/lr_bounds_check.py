#!/usr/bin/env python3
"""Check likelihood-ratio bounds on random data against another method.

Each run draws new data sets, fits a model to each, takes the
likelihood-ratio bounds at 80%, 95% and 99% (two-sided and one-sided) on
every parameter, on ``sf`` at one time and on ``quantile`` at one
probability, and compares each end with a reference worked out here. It
runs weekly (``.github/workflows/calibration-weekly.yml``), reports, and
gates nothing (DECISIONS.md, 22 Dec 2026).

    python scripts/lr_bounds_check.py                       # this week
    python scripts/lr_bounds_check.py --seed 202652         # a given one
    python scripts/lr_bounds_check.py --seed 202652 --only 17

**The reference** uses nothing of SurPyval's but the fit's estimate, the point
the region is drawn around. The likelihoods are written below. The region ``{2
(l_max - l) <= c}`` is scanned on a grid over all parameters but one, and the
last one's slice of it is worked out at each grid point: in closed form with
Lambert's W where the likelihood allows (a Weibull's ``log(alpha)`` on exact,
right-censored and left-truncated data), else by bisection. Neighbouring grid
points in the region are joined, and the piece that holds the estimate is kept:
a bound is an end of that piece, or of another whose values overlap it (an
``ExpoWeibull``'s, #2091). ``sf``, ``quantile`` and the parameters are monotone
along a slice, so their extremes are at its ends. From the best few points of
the grid the extreme is polished by a constrained search, then by ever smaller
grids around the answer; a step that leaves the piece is not taken. A reference
is always the value at a point of the piece, so a bound called short is short,
whatever else the scan missed, as long as ``l_max`` is right: it is the
greatest likelihood of the family with its limits (an ``ExpoWeibull``'s are the
Frechet and the power law), which a fit that ran off stops short of. Before a
red end is called a fault, work it out by a second route. An end that disagrees
is worked out again on a grid twice as fine before it is reported.

**The verdicts.** An end is right within 0.1% of the region's end (of its
distance from the estimate, if that is larger, for a value that can be
negative and so near 0). A wrong end counts by itself where the call
warned of that side, where it is a known limit
(``docs/Trusting a Bound.rst``; ``known_limit``), and where no number was
given (``nan`` with a warning). A wrong and silent one makes the exit
code 1, and so does an error, a bound that did not finish, or a data set
that gave no result (its process died, or the time ran out). A fit that
is not at a maximum of the likelihood (an offset that ran onto the first
failure) has no region about it: its bounds are not asked for, and it is
counted.

A warning counts where SurPyval gives it: numpy's and scipy's, of an
overflow inside the search, say, tell a user nothing of the bound
(``own_messages``).

Left out: a limited-failure Weibull and an ExpoWeibull on left-truncated
data (a slice need not be one piece).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import math
import multiprocessing
import re
import signal
import sys
import time
import traceback
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import label
from scipy.optimize import minimize
from scipy.special import (
    gammainc,
    gammaincc,
    gammaincinv,
    gammaln,
    lambertw,
    log_ndtr,
    ndtri,
)
from scipy.stats import chi2

#: The levels, as ``alpha_ci``, and the sides asked for.
ALPHAS = (0.2, 0.05, 0.01)
SIDES = ("two-sided", "lower", "upper")
#: An end is right within this share of the region's end.
TOLERANCE = 1e-3
#: Seconds one bound may take before it is reported as not finished.
CALL_LIMIT = 120
#: Bounds that may not finish before the rest of a data set's are left:
#: where one does not, most of the others do not either.
GIVE_UP = 2
MODELS = (
    "Weibull",
    "LogNormal",
    "Gumbel",
    "Gamma",
    "Weibull offset",
    "Weibull lfp",
    "WeibullPH",
    "WeibullAFT",
    "ExpoWeibull",
)
KINDS = ("complete", "one time", "random", "interval", "truncated")
#: What a data set's number stands for, over and over. (The ExpoWeibull's
#: come last, so that the first of each of the others keeps its number.)
COMBINATIONS = [
    (m, k)
    for k in KINDS
    for m in MODELS
    if m != "ExpoWeibull" and (m, k) != ("Weibull lfp", "truncated")
]
COMBINATIONS += [("ExpoWeibull", k) for k in KINDS if k != "truncated"]
NAMES = {
    "Weibull": ("alpha", "beta"),
    "LogNormal": ("mu", "sigma"),
    "Gumbel": ("mu", "sigma"),
    "Gamma": ("alpha", "beta"),
    "Weibull offset": ("alpha", "beta", "gamma"),
    "Weibull lfp": ("alpha", "beta", "lfp_p"),
    "WeibullPH": ("alpha", "beta", "coef_0"),
    "WeibullAFT": ("alpha", "beta", "coef_0"),
    "ExpoWeibull": ("alpha", "beta", "mu"),
}
#: What can be negative, so that 0.1% of it can be next to nothing.
SIGNED = ("mu", "gamma", "coef_0")


# ---------------------------------------------------------------- the data


@dataclass
class Case:
    """One data set and the bounds to ask for. ``lo`` and ``hi`` are the
    ends of an interval (equal where the time is known); ``c`` is 0, 1
    (right-censored) or 2 (interval); ``tl`` is -inf where not truncated."""

    model: str
    kind: str
    lo: np.ndarray
    hi: np.ndarray
    c: np.ndarray
    tl: np.ndarray
    z: np.ndarray | None
    time: float
    p: float
    seed: int = 0
    index: int = 0

    def targets(self) -> list[tuple[str, Any]]:
        names = [("param", name) for name in NAMES[self.model]]
        return [*names, ("sf", self.time), ("quantile", self.p)]


def _draw(rng: np.random.Generator, model: str) -> tuple[Callable, Any]:
    """The inverse of a random truth's cdf, as ``q(u, z)``, and its
    share that ever fails."""
    shape = math.exp(rng.uniform(math.log(0.6), math.log(5.0)))
    scale = 10.0 ** rng.uniform(0.0, 3.0)
    if model == "LogNormal":
        return lambda u, z: scale * np.exp(ndtri(u) / shape), 1.0
    if model == "Gumbel":
        place = rng.uniform(-5.0, 10.0)
        return lambda u, z: scale * (place + np.log(-np.log1p(-u))), 1.0
    if model == "Gamma":
        return lambda u, z: scale * gammaincinv(shape, u), 1.0
    if model == "ExpoWeibull":
        power = math.exp(rng.uniform(math.log(0.3), math.log(4.0)))
        return (
            lambda u, z: scale
            * (-np.log1p(-(u ** (1.0 / power)))) ** (1.0 / shape)
        ), 1.0
    shift = scale * rng.uniform(0.2, 2.0) if model == "Weibull offset" else 0.0
    share = rng.uniform(0.3, 0.9) if model == "Weibull lfp" else 1.0
    slope = rng.uniform(-1.5, 1.5) / shape

    def weibull(u: Any, z: Any) -> Any:
        by = 0.0 if z is None else slope * z
        return shift + scale * (-np.log1p(-u)) ** (1.0 / shape) * np.exp(-by)

    return weibull, share


def _attempt(rng: np.random.Generator, model: str, kind: str) -> Case:
    n = int(round(math.exp(rng.uniform(math.log(10), math.log(200)))))
    qf, share = _draw(rng, model)
    z = None
    if model in ("WeibullPH", "WeibullAFT"):
        binary = rng.random() < 0.5
        z = (
            rng.integers(0, 2, n).astype(float)
            if binary
            else rng.normal(size=n)
        )
    tl = np.full(n, -np.inf)
    u = rng.random(n)
    if kind == "truncated":
        entry = rng.uniform(0.05, 0.6) * rng.random(n)
        tl = qf(entry, z)
        u = entry + (1 - entry) * u
    x = np.asarray(qf(u, z), dtype=float)
    never = rng.random(n) >= share
    end = float(np.quantile(x, rng.uniform(0.4, 0.95)))
    if kind == "random":
        stop = np.asarray(qf(rng.random(n) ** rng.uniform(0.2, 1.0), z))
    elif kind == "one time" or (kind == "truncated" and rng.random() < 0.5):
        stop = np.full(n, end)
    else:
        # (a unit that never fails is seen to the last failure)
        stop = np.full(n, float(x.max()) if never.any() else np.inf)
    stop = np.maximum(stop, np.where(np.isfinite(tl), tl, -np.inf))
    c = (never | (x > stop)).astype(int)
    lo = np.where(c == 1, stop, x)
    hi = lo.copy()
    if kind == "interval":
        looks = int(rng.integers(5, 16))
        first = float(x.min()) - 0.05 * float(np.ptp(x))
        if model != "Gumbel":
            first = 0.0
        edges = np.linspace(first, float(np.quantile(x, 0.95)), looks + 1)
        k = np.searchsorted(edges, x)
        c = np.where(never | (k > looks), 1, 2)
        lo = np.where(c == 1, edges[-1], edges[np.clip(k, 1, looks) - 1])
        hi = np.where(c == 1, edges[-1], edges[np.clip(k, 1, looks)])
    # (a unit truncated at its own censoring time says nothing)
    keep = ~((c == 1) & (lo <= tl))
    z = None if z is None else z[keep]
    seen = np.sort(x)
    return Case(
        model,
        kind,
        lo[keep],
        hi[keep],
        c[keep],
        tl[keep],
        z,
        float(seen[int(rng.uniform(0.05, 0.95) * n)]),
        float(np.round(math.exp(rng.uniform(math.log(0.01), 0.0)) * 0.9, 4)),
    )


def draw_case(seed: int, index: int) -> Case:
    """Data set ``index`` of ``seed``: the same whatever else is drawn.
    One with fewer than three different failures (or, with a covariate,
    a covariate that is all one value) is drawn again."""
    model, kind = COMBINATIONS[index % len(COMBINATIONS)]
    rng = np.random.default_rng([seed, index])
    while True:
        case = _attempt(rng, model, kind)
        failed = np.unique(case.hi[case.c != 1])
        if len(failed) < 3 or len(case.c) < 10:
            continue
        if case.z is not None and np.ptp(case.z) == 0:
            continue
        if model == "Weibull offset" and case.time <= failed[0]:
            case.time = float(failed[len(failed) // 2])
        case.seed, case.index = seed, index
        return case


# ---------------------------------------------------------- the likelihoods


class Likelihood:
    """The log-likelihood of a case at rows of coordinates ``q``, whose
    last is the one a slice is taken along (``s``) and the others the
    grid's (``g``).

    ======================  =============================  ==========
    model                   ``g``                          ``s``
    ======================  =============================  ==========
    Weibull                 log beta                       log alpha
    LogNormal, Gumbel       log sigma                      mu
    Gamma                   log shape                      log rate
    Weibull offset          log(d), log(beta / (d + w))    r
    Weibull lfp             log alpha, log beta            p
    WeibullPH, WeibullAFT   log beta, the PH coefficient   log alpha
    ExpoWeibull             log(beta mu), log beta         log alpha
    ======================  =============================  ==========

    An ExpoWeibull's ``beta mu`` is the slope of its lower tail and
    ``beta`` that of its upper one, which the data tell apart better than
    ``beta`` and ``mu``. The density of its log-lifetime is log-concave at
    any ``mu``, so without truncation a slice along ``log alpha``, which
    moves it, has one peak.

    The coefficient is the PH one, ``beta`` times the AFT one, for both
    regressions. On truncated data the region can run to a shape of 0,
    where the AFT one has no limit: a grid wide enough for that was too
    coarse at the estimate.

    With an offset, ``d = m - gamma``: ``m`` is the offset's largest value
    and ``w`` a typical time past it. ``log(alpha) = log(d + w) + r w / (d
    + w)``, so that ``r`` and the ratio settle as the offset runs off to
    minus infinity, where the scale and the shape grow with ``d``."""

    def __init__(self, case: Case):
        self.model = case.model
        self.names = NAMES[case.model]
        z = np.zeros(len(case.c)) if case.z is None else case.z
        rows = np.column_stack([case.lo, case.hi, case.c, case.tl, z])
        rows, n = np.unique(rows, axis=0, return_counts=True)
        lo, hi, c, tl, z = rows.T
        self.m = 0.0
        self.w = 1.0
        if self.model == "Weibull offset":
            self.m = float(hi[c != 1].min())
            self.w = float(np.median(hi)) - self.m
            if self.w <= 0:
                self.w = float(hi.max()) - self.m
        ex, rc, iv, tr = c == 0, c == 1, c == 2, np.isfinite(tl)
        self.exact = (lo[ex], z[ex], n[ex])
        self.right = (lo[rc], z[rc], n[rc])
        self.left = (lo[iv], z[iv], n[iv])
        self.until = (hi[iv], z[iv], n[iv])
        self.entry = (tl[tr], z[tr], n[tr])
        self.d = int(n[ex].sum())
        self.closed = not iv.any() and self.model.startswith("Weibull")
        self.closed &= self.model != "Weibull lfp"
        # (the smallest offset past m is on an observed failure)
        self.spike = bool(ex.any() and lo[ex].min() <= self.m)
        # Where the offset passes the lower end of an interval, a censoring or
        # an entry time, all before the first failure, a unit starts to
        # count: the likelihood has a kink there.
        before = np.concatenate([lo[c != 0], tl[tr]])
        self.kinked = self.model == "Weibull offset" and bool(
            (before < self.m).any()
        )
        failed = hi[c != 1]
        self.reach = (float(failed.min()), float(hi.max()))
        # Left truncation leaves a LogNormal free to run to a power law, of
        # index k, along mu = -k sigma^2: ten times the index of the data's.
        self.tail = 0.0
        if self.model == "LogNormal" and tr.any():
            past = np.log(hi[tr] / tl[tr]) @ n[tr]
            self.tail = 10.0 * float((c != 1) @ n) / float(past)
        self.z_reach = (float(z.min()), float(z.max()))
        self.size = len(n) + int(iv.sum() + tr.sum())

    # -- coordinates

    def coordinates(self, params: dict[str, float]) -> np.ndarray:
        """``q`` at a model's parameters."""
        v = [params[name] for name in self.names]
        if self.model in ("Weibull", "Gamma"):
            order = v if self.model == "Gamma" else v[::-1]
            return np.log(order)
        if self.model in ("LogNormal", "Gumbel"):
            return np.array([math.log(v[1]), v[0]])
        if self.model == "Weibull offset":
            gap = max(self.m - v[2], 1e-12 * self.w)
            far = gap + self.w
            shape = math.log(v[1] / far)
            place = math.log(v[0] / far) * far / self.w
            return np.array([math.log(gap), shape, place])
        if self.model == "Weibull lfp":
            return np.array([math.log(v[0]), math.log(v[1]), v[2]])
        if self.model == "ExpoWeibull":
            return np.log([v[1] * v[2], v[1], v[0]])
        slope = v[2] * (v[1] if self.model == "WeibullAFT" else 1.0)
        return np.array([math.log(v[1]), slope, math.log(v[0])])

    def limits(self, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far the scan looks, about the estimate ``at``. A region
        that reaches it is taken as open there."""
        low, high = at - 8.0, at + 8.0
        if self.model == "Weibull offset":
            low[0] = min(math.log(1e-12 * self.w), at[0] - 1.0)
            high[0] = max(math.log(1e4 * self.w), at[0] + 1.0)
        if self.model == "ExpoWeibull":
            # (the power law it tends to as beta grows is reached slowly)
            high[1] = at[1] + 12.0
        if self.model == "Weibull lfp":
            high[0], low[2], high[2] = at[0] + 16.0, 0.0, 1.0
        if self.model in ("WeibullPH", "WeibullAFT"):
            wide = 40.0 / np.ptp(self.z_reach)
            low[1], high[1] = at[1] - wide, at[1] + wide
        if self.model != "Weibull lfp":
            low[-1], high[-1] = -np.inf, np.inf
        return low, high

    def _weibull(self, q: np.ndarray) -> tuple[Any, Any, Any]:
        """log alpha, beta and the AFT coefficient, as columns."""
        if self.model == "Weibull":
            return q[:, 1:2], np.exp(q[:, :1]), 0.0
        if self.model == "Weibull offset":
            far = np.exp(q[:, :1]) + self.w
            s = np.log(far) + q[:, 2:3] * self.w / far
            return s, np.exp(q[:, 1:2]) * far, 0.0
        if self.model == "Weibull lfp":
            return q[:, :1], np.exp(q[:, 1:2]), 0.0
        beta = np.exp(q[:, :1])
        return q[:, 2:3], beta, q[:, 1:2] / beta

    def _expo_weibull(self, q: np.ndarray, t: np.ndarray) -> tuple:
        """``log w`` for ``w = (x / alpha)^beta`` and ``log(1 - exp(-w))``
        at log times ``t``, and ``log mu``: the cdf is ``(1 -
        exp(-w))^mu``."""
        logs = np.exp(q[:, 1:2]) * (t - q[:, 2:3])
        w = np.exp(logs)
        near = np.where(w < 1e-9, logs - w / 2, np.log(-np.expm1(-w)))
        inner = np.where(w < 0.7, near, np.log1p(-np.exp(-w)))
        return logs, inner, q[:, :1] - q[:, 1:2]

    def from_log_scale(self, g: np.ndarray, s: np.ndarray) -> np.ndarray:
        """The last coordinate at ``log(alpha) = s``, a Weibull's."""
        if self.model != "Weibull offset":
            return s
        far = np.exp(g[:, 0]) + self.w
        return (s - np.log(far)) * far / self.w

    def _log_time(self, q: np.ndarray, x: np.ndarray) -> Any:
        """log(x - gamma), -inf before the offset."""
        if self.model != "Weibull offset":
            return np.log(np.maximum(x, 0.0))[None, :]
        return np.log(np.maximum(x - self.m + np.exp(q[:, :1]), 0.0))

    # -- the distribution, without a limited failure's share

    def hazard(self, q: np.ndarray, x: np.ndarray, z: Any) -> np.ndarray:
        """The cumulative hazard, a row for each ``q``."""
        if self.model == "LogNormal":
            u = (self._log_time(q, x) - q[:, 1:]) / np.exp(q[:, :1])
            return -log_ndtr(-u)
        if self.model == "Gumbel":
            return np.exp((x[None, :] - q[:, 1:]) / np.exp(q[:, :1]))
        if self.model == "Gamma":
            a = np.exp(q[:, :1])
            y = np.maximum(x, 0.0)[None, :] * np.exp(q[:, 1:])
            below, above = gammainc(a, y), gammaincc(a, y)
            far = y - (a - 1.0) * np.log(y) + gammaln(a)
            tail = np.where(above > 1e-290, -np.log(above), far)
            return np.where(below < 0.5, -np.log1p(-below), tail)
        if self.model == "ExpoWeibull":
            logs, inner, power = self._expo_weibull(q, self._log_time(q, x))
            cdf = np.exp(power) * inner
            tail = np.where(
                cdf < -1e-290, -np.log(-np.expm1(cdf)), np.exp(logs) - power
            )
            return np.where(cdf < -1.0, -np.log1p(-np.exp(cdf)), tail)
        s, beta, slope = self._weibull(q)
        return np.exp(beta * (self._log_time(q, x) + slope * z - s))

    def density(self, q: np.ndarray, x: np.ndarray, z: Any) -> np.ndarray:
        """The log of the density, a row for each ``q``."""
        if self.model == "Gumbel":
            u = (x[None, :] - q[:, 1:]) / np.exp(q[:, :1])
            return u - np.exp(u) - q[:, :1]
        t = self._log_time(q, x)
        if self.model == "LogNormal":
            u = (t - q[:, 1:]) / np.exp(q[:, :1])
            return -0.5 * u * u - q[:, :1] - t - 0.5 * math.log(2 * math.pi)
        if self.model == "Gamma":
            a, r = np.exp(q[:, :1]), q[:, 1:]
            return a * r + (a - 1) * t - np.exp(t + r) - gammaln(a)
        if self.model == "ExpoWeibull":
            logs, inner, power = self._expo_weibull(q, t)
            out = q[:, :1] + logs - np.exp(logs) - t
            return out + np.expm1(power) * inner
        s, beta, slope = self._weibull(q)
        u = beta * (t + slope * z - s)
        return np.log(beta) - t + u - np.exp(u)

    def __call__(self, q: np.ndarray) -> np.ndarray:
        """The log-likelihood at each row of ``q``."""
        q = np.atleast_2d(np.asarray(q, dtype=float))
        step = max(1, 2_000_000 // max(self.size, 1))
        with np.errstate(all="ignore"):
            parts = [
                self._rows(q[i : i + step]) for i in range(0, len(q), step)
            ]
        return np.concatenate(parts)

    def _rows(self, q: np.ndarray) -> np.ndarray:
        out = np.zeros(len(q))
        share = q[:, 2:3] if self.model == "Weibull lfp" else None
        x, z, n = self.exact
        if len(x):
            out += self.density(q, x, z) @ n
            if share is not None:
                out += np.log(share[:, 0]) * n.sum()
        x, z, n = self.left
        if len(x):
            start = self.hazard(q, x, z)
            more = self.hazard(q, self.until[0], z) - start
            out += (np.log(-np.expm1(-more)) - start) @ n
            if share is not None:
                out += np.log(share[:, 0]) * n.sum()
        x, z, n = self.right
        if len(x):
            h = self.hazard(q, x, z)
            if share is not None:
                h = -np.log1p(share * np.expm1(-h))
            out -= h @ n
        x, z, n = self.entry
        if len(x):
            out += self.hazard(q, x, z) @ n
        return np.where(np.isfinite(out), out, -np.inf)

    def greatest_limit(self) -> float:
        """The greatest log-likelihood of the two families that an
        ExpoWeibull tends to and has no member of: the Frechet (``mu``
        grows without end) and the power law ``(x / b)^k`` up to ``b``
        (``beta`` does). A fit that runs off towards one is judged from
        it, not from where it stopped, and gets there too slowly for the
        scan. (The other models are followed to the scan's limits.)"""
        if self.model != "ExpoWeibull":
            return -math.inf
        x, _, n = self.exact
        left, until, right = self.left[0], self.until[0], self.right[0]
        with np.errstate(all="ignore"):

            def total(log_cdf: Callable, log_pdf: Callable) -> np.ndarray:
                out = log_pdf(x) @ n
                low, high = log_cdf(left), log_cdf(until)
                out = out + (high + np.log(-np.expm1(low - high))) @ (
                    self.left[2]
                )
                out = out + np.log(-np.expm1(log_cdf(right))) @ self.right[2]
                return np.where(np.isnan(out), -np.inf, out)

            def frechet(a: np.ndarray, k: np.ndarray) -> np.ndarray:
                a, k = a[:, None], np.exp(k)[:, None]

                def log_pdf(t: np.ndarray) -> np.ndarray:
                    u = -k * (np.log(t) - a)
                    return np.log(k) - np.log(t) + u - np.exp(u)

                return total(lambda t: -np.exp(-k * (np.log(t) - a)), log_pdf)

            def power(b: np.ndarray, k: np.ndarray) -> np.ndarray:
                b, k = b[:, None], np.exp(k)[:, None]

                def log_cdf(t: np.ndarray) -> np.ndarray:
                    return np.minimum(k * (np.log(t) - b), 0.0)

                def log_pdf(t: np.ndarray) -> np.ndarray:
                    inside = np.log(t) <= b
                    return np.where(
                        inside, np.log(k) - np.log(t) + log_cdf(t), -np.inf
                    )

                return total(log_cdf, log_pdf)

            first, last = math.log(self.reach[0]), math.log(self.reach[1])
            wide = last - first
            shape = -math.log(max(wide, 1e-9))
            # (b is at the last known failure, or past it)
            least = math.log(x.max()) if len(x) else first
            return max(
                _highest(frechet, (first - wide, last + wide), shape),
                _highest(power, (least, last + 5.0 * wide), shape),
            )

    def held(
        self, target: tuple[str, Any], v: float
    ) -> tuple[int, Callable] | None:
        """Where a parameter that the grid's two coordinates alone decide
        has the scaled value ``v``: which coordinate is left free, and the
        other as a function of it. None for any other target."""
        if target[0] != "param":
            return None
        name = target[1]
        if self.model == "Weibull offset":
            if name == "gamma":
                return 1, lambda f: np.full_like(f, -v)
            if name == "beta":
                return 0, lambda f: v - np.log(np.exp(f) + self.w)
        if self.model == "Weibull lfp" and name != "lfp_p":
            free = 1 if name == "alpha" else 0
            return free, lambda f: np.full_like(f, v)
        if self.model == "ExpoWeibull":
            if name == "beta":
                return 0, lambda f: np.full_like(f, v)
            if name == "mu":
                return 1, lambda f: v + f
        if self.model in ("WeibullPH", "WeibullAFT"):
            if name == "beta":
                return 1, lambda f: np.full_like(f, v)
            if name == "coef_0" and self.model == "WeibullPH":
                return 0, lambda f: np.full_like(f, v)
            if name == "coef_0":
                return 0, lambda f: v * np.exp(f)
        return None

    # -- slices

    def slices(self, g: np.ndarray) -> Slices:
        if self.closed:
            return ClosedSlices(self, g)
        return SearchedSlices(self, g)

    # -- what a bound is asked for, on a scale that suits a search

    def scaled(self, target: tuple[str, Any], q: np.ndarray) -> np.ndarray:
        """The target at each row of ``q``, on an increasing scale:
        ``natural`` reads it back."""
        what, at = target
        q = np.atleast_2d(q)
        if what == "param":
            return self._scaled_param(at, q)
        with np.errstate(all="ignore"):
            if what == "sf":
                h = self.hazard(q, np.array([at]), 1.0)[:, 0]
                if self.model == "Weibull lfp":
                    return 1.0 + q[:, 2] * np.expm1(-h)
                return -np.log(h)
            return self._scaled_quantile(at, q)

    def _scaled_param(self, name: str, q: np.ndarray) -> np.ndarray:
        if self.model in ("LogNormal", "Gumbel"):
            return q[:, 1] if name == "mu" else q[:, 0]
        if self.model == "Gamma":
            return q[:, 0] if name == "alpha" else q[:, 1]
        if self.model == "ExpoWeibull":
            return {
                "alpha": q[:, 2],
                "beta": q[:, 1],
                "mu": q[:, 0] - q[:, 1],
            }[name]
        if name == "gamma":
            return -q[:, 0]
        if name == "lfp_p":
            return q[:, 2]
        s, beta, slope = self._weibull(q)
        if name == "alpha":
            return s[:, 0]
        if name == "beta":
            return np.log(beta[:, 0])
        by = beta if self.model == "WeibullPH" else 1.0
        return (slope * by)[:, 0]

    def _log_w(self, q: np.ndarray, p: float) -> np.ndarray:
        """An ExpoWeibull's ``log w`` where its cdf is ``p``."""
        inner = math.log(p) * np.exp(q[:, 1] - q[:, 0])
        small = inner < -30.0  # (w is exp(inner) there, to rounding)
        w = -np.log(-np.expm1(np.where(small, -1.0, inner)))
        return np.where(small, inner, np.log(w))

    def place(
        self, target: tuple[str, Any], v: float, g: np.ndarray
    ) -> np.ndarray:
        """The last coordinate of an ExpoWeibull, or of a Weibull with an
        offset, at each row of ``g`` that puts the target, one that the
        grid's coordinates do not decide, at the scaled value ``v``."""
        if self.model == "Weibull offset":
            gap = np.exp(g[:, 0])
            beta = np.exp(g[:, 1]) * (gap + self.w)
            s = np.full(len(g), v)
            if target[0] == "sf":
                s = np.log(target[1] - self.m + gap) + v / beta
            elif target[0] == "quantile":
                inner = math.log(-math.log1p(-target[1]))
                s = np.log(v * self.w + gap) - inner / beta
            return self.from_log_scale(g, s)
        if target[0] == "param":
            return np.full(len(g), v)
        if target[0] == "quantile":
            return v - self._log_w(g, target[1]) / np.exp(g[:, 1])
        p = -math.expm1(-math.exp(-v))
        return math.log(target[1]) - self._log_w(g, p) / np.exp(g[:, 1])

    def signed(self, target: tuple[str, Any]) -> bool:
        """Whether the target is measured on a scale through 0, where a
        share of it can be next to nothing. An ExpoWeibull's ``mu`` is a
        power, above 0."""
        if target[0] != "param":
            return target[0] == "quantile"
        return target[1] in SIGNED and self.model != "ExpoWeibull"

    def _scaled_quantile(self, p: float, q: np.ndarray) -> np.ndarray:
        if self.model == "LogNormal":
            return q[:, 1] + np.exp(q[:, 0]) * ndtri(p)
        if self.model == "Gumbel":
            return q[:, 1] + np.exp(q[:, 0]) * math.log(-math.log1p(-p))
        if self.model == "Gamma":
            return np.log(gammaincinv(np.exp(q[:, 0]), p)) - q[:, 1]
        if self.model == "ExpoWeibull":
            return q[:, 2] + self._log_w(q, p) / np.exp(q[:, 1])
        s, beta, slope = self._weibull(q)
        inner: Any = -math.log1p(-p)
        if self.model == "Weibull lfp":
            inner = -np.log1p(-np.minimum(p / q[:, 2:3], 1.0))
        out = (s + np.log(inner) / beta - slope)[:, 0]
        if self.model == "Weibull offset":
            return (np.exp(out) - np.exp(q[:, 0])) / self.w
        return out

    def natural(self, target: tuple[str, Any], value: float) -> float:
        what, at = target
        if what == "sf":
            if self.model == "Weibull lfp":
                return value
            return math.exp(-float(np.exp(-value)))
        if at in ("mu", "coef_0", "lfp_p") and self.model != "ExpoWeibull":
            return value
        if at == "gamma":
            return self.m - math.exp(-value)
        if what == "quantile":
            if self.model == "Gumbel":
                return value
            if self.model == "Weibull offset":
                return self.m + self.w * value
        return float(np.exp(value))


def _highest(f: Callable, ends: tuple[float, float], shape: float) -> float:
    """The greatest value of ``f`` on its first argument between ``ends``
    and the second within 6 of ``shape``: a grid, then ever smaller ones
    about the best of the last."""
    axes = [np.linspace(*ends, 101), np.linspace(shape - 6, shape + 6, 101)]
    top = -math.inf
    for _ in range(12):
        a, k = (v.ravel() for v in np.meshgrid(*axes, indexing="ij"))
        values = f(a, k)
        i = int(np.argmax(values))
        top = max(top, float(values[i]))
        steps = [v[1] - v[0] for v in axes]
        axes = [
            np.linspace(at - 5 * step, at + 5 * step, 41)
            for at, step in zip((a[i], k[i]), steps, strict=True)
        ]
        axes[0] = np.maximum(axes[0], ends[0])
    return top


class Slices:
    """The likelihood along ``s`` at each row of ``g``: ``top``, its
    maximum there, reached at ``peak``."""

    top: np.ndarray
    peak: np.ndarray

    def ends(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        """Where the slice is at or above ``level``: its two ends, nan
        where it is nowhere."""
        raise NotImplementedError


class ClosedSlices(Slices):
    """A Weibull's, on exact, right-censored and truncated data. With
    ``y = beta s`` the likelihood is ``A - d y - K exp(-y)``, at or above
    a level where ``z - log z <= 1 + (top - level) / d`` for ``z = K
    exp(-y) / d``: both ends are Lambert's W."""

    def __init__(self, like: Likelihood, g: np.ndarray):
        q = np.column_stack([g, np.zeros(len(g))])
        d = like.d
        with np.errstate(all="ignore"):
            _, beta, slope = like._weibull(q)

            def powers(part: tuple) -> tuple[np.ndarray, np.ndarray]:
                x, z, n = part
                return beta * (like._log_time(q, x) + slope * z), n

            a, n = powers(like.exact)
            r, nr = powers(like.right)
            t, nt = powers(like.entry)
            shift = np.maximum(a.max(axis=1), r.max(axis=1, initial=-np.inf))[
                :, None
            ]
            k = np.exp(a - shift) @ n + np.exp(r - shift) @ nr
            k = k - np.exp(t - shift) @ nt
            logs = np.broadcast_to(like._log_time(q, like.exact[0]), a.shape)
            const = d * np.log(beta[:, 0]) + (a - logs) @ n
            self.y = np.log(k / d) + shift[:, 0]
            top = const - d * self.y - d
        self.beta, self.d, self.like, self.g = beta[:, 0], d, like, g
        self.top = np.where(np.isfinite(top), top, -np.inf)
        self.peak = like.from_log_scale(g, self.y / self.beta)

    def ends(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(all="ignore"):
            h = (self.top - level) / self.d
            inside = h >= 0
            w = -np.exp(-1.0 - np.where(inside, h, 0.0))
            small = np.real(-lambertw(w, 0))
            large = np.real(-lambertw(w, -1))
            low = (self.y - np.log(large)) / self.beta
            high = (self.y - np.log(small)) / self.beta
            low = self.like.from_log_scale(self.g, low)
            high = self.like.from_log_scale(self.g, high)
        return (
            np.where(inside, low, np.nan),
            np.where(inside, high, np.nan),
        )


class SearchedSlices(Slices):
    """Any other's: a coarse grid, then a golden section for the maximum
    and bisection for the ends."""

    def __init__(self, like: Likelihood, g: np.ndarray):
        self.like, self.g = like, g
        low, high = self._span()
        self.low, self.high = low, high
        steps = np.linspace(0.0, 1.0, 41)
        self.s = low[:, None] + (high - low)[:, None] * steps
        self.s[:, -1] = high
        # Next to a shape of 0 a Gamma's rate can be anywhere over 1 / shape
        # (its logarithm): steps that grow from the middle, 0.5 at first.
        far = high - low > 100.0
        if like.model == "Gamma" and far.any():
            half = 0.5 * (high - low)[far, None]
            t = np.linspace(-1.0, 1.0, 41)
            grown = 0.5 * (2.0 * half) ** np.abs(t) - 0.5 * (1.0 - np.abs(t))
            self.s[far] = (low[far, None] + half) + np.sign(t) * grown
            self.s[far, 0], self.s[far, -1] = low[far], high[far]
        many = np.repeat(g, len(steps), axis=0)
        self.l = self.at(many, self.s.ravel()).reshape(self.s.shape)
        best = np.argmax(self.l, axis=1)
        row = np.arange(len(g))
        a = self.s[row, np.maximum(best - 1, 0)]
        b = self.s[row, np.minimum(best + 1, len(steps) - 1)]
        peak, top = self.s[row, best], self.l[row, best]
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        x1, x2 = b - ratio * (b - a), a + ratio * (b - a)
        f1, f2 = self.at(g, x1), self.at(g, x2)
        for _ in range(32):
            left = f1 >= f2
            a, b = np.where(left, a, x1), np.where(left, x2, b)
            new = np.where(left, b - ratio * (b - a), a + ratio * (b - a))
            value = self.at(g, new)
            x1, x2 = np.where(left, new, x2), np.where(left, x1, new)
            f1, f2 = np.where(left, value, f2), np.where(left, f1, value)
        for x, f in ((x1, f1), (x2, f2)):
            better = f > top
            peak, top = np.where(better, x, peak), np.where(better, f, top)
        self.peak, self.top = peak, top

    def _span(self) -> tuple[np.ndarray, np.ndarray]:
        """Where the maximum along ``s`` can be, with room to spare."""
        like, g = self.like, self.g
        if like.model == "Weibull lfp":
            return np.zeros(len(g)), np.ones(len(g))
        first, last = like.reach
        if like.model == "Gumbel":
            wide = np.exp(g[:, 0])
            return first - 12 * wide, last + 12 * wide
        if like.model == "LogNormal":
            wide = np.exp(g[:, 0])
            low = math.log(first) - 12 * wide - like.tail * wide**2
            return low, math.log(last) + 12 * wide
        if like.model == "Gamma":
            a = np.exp(g[:, 0])
            wide = 12.0 / np.minimum(a, np.sqrt(a))
            middle = g[:, 0]
            return (
                middle - math.log(last) - wide,
                middle - math.log(first) + wide,
            )
        if like.model == "ExpoWeibull":
            middle = like._log_w(g, 0.5) / np.exp(g[:, 1])
            wide = 12.0 / np.exp(g.min(axis=1))
            return (
                math.log(first) - middle - wide,
                math.log(last) - middle + wide,
            )
        q = np.column_stack([g, np.zeros(len(g))])
        _, beta, slope = like._weibull(q)
        times = like._log_time(q, np.array([first, last]))
        by = np.zeros((len(g), 1)) + slope * np.array(like.z_reach)
        wide = 12.0 / beta[:, 0]
        if like.model == "Weibull offset":
            times = np.maximum(times, np.log(np.exp(g[:, :1]) + 1e-3 * like.w))
        low = times[:, 0] + by.min(axis=1) - wide
        high = times[:, -1] + by.max(axis=1) + wide
        return like.from_log_scale(g, low), like.from_log_scale(g, high)

    def at(self, g: np.ndarray, s: np.ndarray) -> np.ndarray:
        return self.like(np.column_stack([g, s]))

    def ends(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        out = []
        rows = np.flatnonzero(self.top >= level)
        if not len(rows):
            return np.full(len(self.g), np.nan), np.full(len(self.g), np.nan)
        g, peak = self.g[rows], self.peak[rows]
        for side in (-1, 1):
            # The first coarse point outside, going out from the peak.
            beyond = side * (self.s[rows] - peak[:, None]) > 0
            outside = beyond & (self.l[rows] < level)
            order = outside if side > 0 else outside[:, ::-1]
            found = order.any(axis=1)
            k = np.argmax(order, axis=1)
            k = k if side > 0 else self.s.shape[1] - 1 - k
            edge = (self.high if side > 0 else self.low)[rows]
            far = np.where(found, self.s[rows, k], edge)
            near = peak.copy()
            inner = beyond & (self.l[rows] >= level)
            inner &= side * (far[:, None] - self.s[rows]) > 0
            if inner.any():
                reach = np.where(inner, side * self.s[rows], -np.inf)
                near = side * np.maximum(side * near, reach.max(axis=1))
            for _ in range(44):
                middle = 0.5 * (near + far)
                within = self.at(g, middle) >= level
                near = np.where(within, middle, near)
                far = np.where(within, far, middle)
            full = np.full(len(self.g), np.nan)
            full[rows] = np.where(found, near, edge)
            out.append(full)
        return out[0], out[1]


# ------------------------------------------------------------- the reference


@dataclass
class End:
    """An end of the region: its value, its point, and whether the region
    was still going where the scan stopped looking (so that the true end
    is there or further out). ``signed``: ``Likelihood.signed``."""

    value: float
    q: np.ndarray | None
    open: bool = False
    signed: bool = False


class Reference:
    """The region about the estimate at each level, and its ends."""

    def __init__(
        self, like: Likelihood, params: dict[str, float], points: int = 0
    ):
        self.like = like
        self.k = len(like.names)
        self.points = points or (241 if self.k == 2 else 41)
        given = like.coordinates(params)
        self.low, self.high = like.limits(given)
        self.at_fit = float(like(given)[0])
        self.hat = self._maximum(given)
        self.top = float(like(self.hat)[0])
        self.best = max(self.top, like.greatest_limit())
        self.regions: dict[float, tuple] = {}
        self.box = self._first_box()
        self.others: list[Reference] | None = None

    def _maximum(self, start: np.ndarray) -> np.ndarray:
        """The likelihood's maximum next to the fit's estimate; where it
        rises without end, its highest point within the scan's limits (a
        step that is too short to find the top doubles)."""
        g, like = start[:-1].copy(), self.like
        wide = np.full(self.k - 1, 0.1)
        at = g
        for _ in range(100):
            axes = [
                np.clip(c + w * np.linspace(-1, 1, 9), lo, hi)
                for c, w, lo, hi in zip(at, wide, self.low, self.high)
            ]
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
            grid = np.vstack([at[None], grid.reshape(-1, self.k - 1)])
            s = like.slices(grid)
            i = int(np.argmax(s.top))
            moved = np.abs(grid[i] - at) >= 0.99 * wide
            at = grid[i]
            self.peak = float(s.peak[i])
            wide = np.where(moved, 2.0 * wide, wide)
            if not moved.any():
                wide = wide / 3.0
            if wide.max() < 1e-7:
                break
        return np.append(at, self.peak)

    def _first_box(self) -> list[tuple[float, float]]:
        """Two standard errors or so each way, from the curvature."""
        g, box = self.hat[:-1], []
        top = self.like.slices(g[None]).top[0]
        for j in range(self.k - 1):
            sides = []
            for side, limit in ((-1, self.low[j]), (1, self.high[j])):
                wide = 1e-3
                while wide < 100.0:
                    point = g.copy()
                    point[j] = np.clip(g[j] + side * wide, *self._limits(j))
                    drop = top - self.like.slices(point[None]).top[0]
                    if drop > 1.0 or point[j] == limit:
                        break
                    wide *= 1.5
                sides.append(float(point[j]))
            box.append((sides[0], sides[1]))
        return box

    def _limits(self, j: int) -> tuple[float, float]:
        return float(self.low[j]), float(self.high[j])

    def region(self, c: float) -> tuple:
        """The grid points of the piece that holds the estimate at the
        critical value ``c``, their slices, and the box."""
        if c in self.regions:
            return self.regions[c]
        level, box = self.best - 0.5 * c, list(self.box)
        for _ in range(40):
            axes, inside, lo, hi = self._lay(box, level)
            grown, new = False, []
            for j, axis in enumerate(axes):
                others = tuple(i for i in range(self.k - 1) if i != j)
                line = np.flatnonzero(inside.any(axis=others))
                a, b = axis[0], axis[-1]
                low, high = self._limits(j)
                wide = b - a
                if line[0] == 0 and a > low:
                    a, grown = max(low, a - 0.5 * wide), True
                if line[-1] == len(axis) - 1 and b < high:
                    b, grown = min(high, b + 0.5 * wide), True
                new.append((float(a), float(b)))
            if not grown:
                break
            box = new
        for _ in range(2):
            box = []
            for j, axis in enumerate(axes):
                others = tuple(i for i in range(self.k - 1) if i != j)
                line = np.flatnonzero(inside.any(axis=others))
                a = axis[max(line[0] - 1, 0)]
                b = axis[min(line[-1] + 1, len(axis) - 1)]
                box.append((float(a), float(b)))
            axes, inside, lo, hi = self._lay(box, level)
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        out = (level, grid[inside], lo[inside], hi[inside])
        self.regions[c] = out
        return out

    def _lay(self, box: list, level: float) -> tuple:
        """The grid over ``box``, with a line through the estimate."""
        axes = []
        for (a, b), at in zip(box, self.hat):
            left = int(
                round((self.points - 1) * (at - a) / max(b - a, 1e-300))
            )
            left = min(max(left, 1), self.points - 2)
            axes.append(
                np.concatenate(
                    [
                        np.linspace(a, at, left + 1),
                        np.linspace(at, b, self.points - left)[1:],
                    ]
                )
            )
        shape = tuple(len(a) for a in axes)
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        lo, hi = self.like.slices(grid.reshape(-1, self.k - 1)).ends(level)
        lo, hi = lo.reshape(shape), hi.reshape(shape)
        home = tuple(
            int(np.argmin(abs(a - h))) for a, h in zip(axes, self.hat)
        )
        if not np.isfinite(lo[home]):  # (the maximum itself, to rounding)
            lo[home] = hi[home] = self.hat[-1]
        # A slice is one interval, about a peak that moves smoothly over
        # the grid, so neighbours that are both in the region are joined.
        groups, _ = label(np.isfinite(lo), structure=np.ones((3,) * lo.ndim))
        return axes, groups == groups[home], lo, hi

    def corner(self, c: float) -> bool:
        """Whether the region reaches the first failure with the offset
        at a shape below 1, where the likelihood is unbounded: it then
        holds every scale and every shape below 1."""
        if self.like.model != "Weibull offset" or not self.like.spike:
            return False
        _, g, _, _ = self.region(c)
        q = np.column_stack([g, g[:, 0]])
        shape = self.like._weibull(q)[1][:, 0]
        return bool(((g[:, 0] <= self.low[0] + 1e-9) & (shape < 1)).any())

    def end(self, target: tuple[str, Any], c: float, side: int) -> End:
        """The least (``side`` -1) or greatest (1) value of ``target`` in
        the connected range of its values that holds the estimate's, at the
        critical value ``c``: the values over the piece, and over any other
        piece whose values overlap them (DECISIONS.md, #2091)."""
        out = self._end(target, c, side)
        left = [p for p in self._pieces() if p.top >= self.best - 0.5 * c]
        joined = True
        while joined and not out.open:
            joined = False
            for piece in left:
                near = piece._end(target, c, -side)
                if side * (near.value - out.value) > 0:
                    continue
                left.remove(piece)
                joined = True  # (the others are looked at again)
                far = piece._end(target, c, side)
                if side * (far.value - out.value) > 0:
                    out = far
                break
        return out

    def _pieces(self) -> list[Reference]:
        """This reference about each other peak of an ExpoWeibull's profile
        likelihood along either of the grid's coordinates, where the region
        can have a piece of its own (the power law, as ``beta`` grows). The
        profile is followed from the estimate out to the scan's limits."""
        if self.others is not None:
            return self.others
        self.others = []
        if self.like.model != "ExpoWeibull":
            return self.others
        for j in (0, 1):
            for limit in self._limits(j):
                g, tops, points = self.hat[:-1], [self.best], [self.hat]
                for v in np.linspace(g[j], limit, 41)[1:]:
                    q = self._profile(j, float(v), points[-1])
                    points.append(q)
                    tops.append(float(self.like(q)[0]))
                for i in range(1, 41):
                    after = tops[i + 1] if i < 40 else -np.inf
                    if tops[i - 1] < tops[i] - 1e-6 and tops[i] >= after:
                        self._add_piece(points[i], tops[i])
        return self.others

    def _profile(self, j: int, v: float, near: np.ndarray) -> np.ndarray:
        """The maximum with coordinate ``j`` of the grid at ``v``, followed
        from ``near``."""
        at, wide = float(near[1 - j]), 0.5
        for _ in range(40):
            line = np.empty((9, 2))
            line[:, j] = v
            line[:, 1 - j] = np.clip(
                at + wide * np.linspace(-1, 1, 9), *self._limits(1 - j)
            )
            s = self.like.slices(line)
            i = int(np.argmax(s.top))
            if abs(line[i, 1 - j] - at) < 0.99 * wide:
                wide /= 4.0
            at = float(line[i, 1 - j])
            if wide < 1e-5:
                break
        return np.append(line[i], s.peak[i])

    def _add_piece(self, q: np.ndarray, top: float) -> None:
        assert self.others is not None
        if any(np.abs(p.hat - q).max() < 0.5 for p in self.others):
            return
        piece = copy.copy(self)
        piece.hat, piece.top, piece.regions = q, top, {}
        piece.box, piece.others = piece._first_box(), []
        self.others.append(piece)

    def _end(self, target: tuple[str, Any], c: float, side: int) -> End:
        """``end``, over the piece about ``self.hat`` alone."""
        like = self.like
        if self.corner(c):
            known = self._corner_end(target, side)
            if known is not None:
                return End(known, None, signed=like.signed(target))
        level, g, lo, hi = self.region(c)
        points = np.vstack(
            [np.column_stack([g, lo]), np.column_stack([g, hi])]
        )
        value = side * like.scaled(target, points)
        value = np.where(np.isnan(value), -np.inf, value)
        scale = np.maximum(np.ptp(points, axis=0), 1e-12)
        best = int(np.argmax(value))
        if np.isinf(value[best]):
            return End(
                like.natural(target, side * value[best]),
                points[best],
                signed=like.signed(target),
            )
        q, top = points[best], float(value[best])
        for start in self._starts(points / scale, value):
            found, at = self._polish(target, side, level, points[start], scale)
            if at > top:
                q, top = found, at
        q, top = self._climb(target, side, level, q, top, scale)
        if self.k == 3 and like.held(target, 0.0) is not None:
            q, top = self._tip(target, side, level, q, top, scale)
        if self.k == 3:
            q, top = self._face(target, side, level, g, q, top)
        else:
            q, top = self._corners(target, side, level, q, top)
        ridge = like.model in ("ExpoWeibull", "Weibull offset")
        if ridge and like.held(target, 0.0) is None:
            q, top = self._along(target, side, level, q, top, scale)
            # (It can stall on a kink, with the region going on beside it. The
            # values are what must join, not the way there: ``end``.)
            for _ in range(5 if like.kinked else 0):
                past = side * (top + 1e-4 * max(abs(top), 1.0))
                point = self._nearby(target, past, level, q, g)
                if point is None:
                    break
                q, top = self._along(
                    target, side, level, point, side * past, scale
                )
        edge = (q[:-1] <= self.low[:-1] + 1e-6) | (
            q[:-1] >= self.high[:-1] - 1e-6
        )
        return End(
            like.natural(target, side * top),
            q,
            bool(edge.any()),
            like.signed(target),
        )

    def _corner_end(self, target: tuple[str, Any], side: int) -> float | None:
        what, at = target
        if what == "sf":
            return 0.0 if side < 0 else 1.0
        if what == "quantile" or at == "alpha":
            if side > 0:
                return math.inf
            return 0.0 if at == "alpha" else None
        if at == "beta" and side < 0:
            return 0.0
        if at == "gamma" and side > 0:
            return self.like.m
        return None

    @staticmethod
    def _starts(points: np.ndarray, value: np.ndarray) -> Iterator[int]:
        """The best point of the grid, and the best well away from it."""
        left = np.isfinite(value)
        for _ in range(3):
            if not left.any():
                return
            i = int(np.argmax(np.where(left, value, -np.inf)))
            yield i
            left &= np.abs(points - points[i]).max(axis=1) > 0.2

    def _within(self, level: float, q: np.ndarray) -> np.ndarray:
        """``q``, moved towards the maximum until it is in the region."""
        if self.like(q)[0] >= level:
            return q
        a, b = 0.0, 1.0
        for _ in range(60):
            t = 0.5 * (a + b)
            if self.like(q + t * (self.hat - q))[0] >= level:
                b = t
            else:
                a = t
        return q + b * (self.hat - q)

    def _polish(
        self,
        target: tuple[str, Any],
        side: int,
        level: float,
        start: np.ndarray,
        scale: np.ndarray,
        sense: str = "ineq",
    ) -> tuple[np.ndarray, float]:
        """The extreme of ``target`` within the region from ``start``
        (sequential quadratic programming). The answer is inside the
        region, or ``start``."""
        like, k = self.like, self.k
        base = float(like.scaled(target, start)[0])
        size = abs(base - float(like.scaled(target, self.hat)[0]))
        size = size if np.isfinite(size) and size > 0 else 1.0
        step = 1e-5 * np.vstack([np.eye(k), -np.eye(k)])

        def slope(f: Callable, u: np.ndarray) -> np.ndarray:
            v = f(start + scale * (u + step))
            out = (v[:k] - v[k:]) / 2e-5
            return np.where(np.isfinite(out), out, 0.0)

        def goal(q: np.ndarray) -> np.ndarray:
            return -side * (like.scaled(target, q) - base) / size

        def room(q: np.ndarray) -> np.ndarray:
            return np.maximum(like(q) - level, -1e6)

        low = (self.low - start) / scale
        high = (self.high - start) / scale
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fit = minimize(
                    lambda u: float(goal(start + scale * u)[0]),
                    np.zeros(k),
                    jac=lambda u: slope(goal, u),
                    bounds=list(zip(low, high)),
                    constraints={
                        "type": sense,
                        "fun": lambda u: float(room(start + scale * u)[0]),
                        "jac": lambda u: slope(room, u),
                    },
                    method="SLSQP",
                    options={"maxiter": 100, "ftol": 1e-13},
                )
                q = np.clip(start + scale * fit.x, self.low, self.high)
            except (ValueError, np.linalg.LinAlgError):
                q = start
        if not np.isfinite(q).all():
            q = start
        q = self._within(level, q)
        # An end of the slice there, not the search's own last coordinate:
        # far out along it the likelihood is only rounding.
        slices = like.slices(q[None, :-1])
        ends = [e[0] for e in slices.ends(level)]
        if not np.isfinite(ends).all():  # the region's tip, or no part of it
            if slices.top[0] < level - 1e-7:
                return start, side * base
            ends = [slices.peak[0]] * 2
        pair = np.array([[*q[:-1], e] for e in ends])
        values = side * like.scaled(target, pair)
        best = int(np.argmax(np.where(np.isnan(values), -np.inf, values)))
        q, value = pair[best], float(values[best])
        if not value >= side * base or not self._joined(level, start, q):
            return start, side * base
        return q, value

    def _joined(self, level: float, a: np.ndarray, b: np.ndarray) -> bool:
        """Whether the straight way from ``a`` to ``b`` on the grid's
        coordinates stays in the region: a step from one piece of it to
        another does not count."""
        steps = np.linspace(0.0, 1.0, 26)[1:-1, None]
        way = a[:-1] + steps * (b[:-1] - a[:-1])
        return bool((self.like.slices(way).top >= level - 1e-7).all())

    def _climb(
        self,
        target: tuple[str, Any],
        side: int,
        level: float,
        q: np.ndarray,
        top: float,
        scale: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """From ``q``, to the best of a small grid about it for as long as
        that is further out, on ever smaller grids."""
        wide = 0.05 * scale
        for _ in range(60):
            again, at = self._around(target, side, level, q, wide)
            if at > top and self._joined(level, q, again):
                gain, q, top = at - top, again, at
                if gain > 1e-7:
                    continue
            wide = wide / 4.0
            if (wide < 1e-6 * scale).all():
                break
        return q, top

    def _tip(
        self,
        target: tuple[str, Any],
        side: int,
        level: float,
        q: np.ndarray,
        top: float,
        scale: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """The end of a parameter that the grid's coordinates alone decide
        (``Likelihood.held``), from ``q`` near it. The region narrows to a
        point there, where a climb stops a little early: the parameter is
        held instead, the rest maximised, and the crossing solved."""
        like = self.like

        def held(v: float, near: np.ndarray) -> np.ndarray | None:
            """The best point with the parameter at ``v``, if it is in
            the region and joined to ``near``."""
            known = like.held(target, v)
            assert known is not None
            free, other = known
            at, wide = near[free], 0.05 * scale[free]
            for _ in range(60):
                f = at + wide * np.linspace(-1, 1, 9)
                f = np.clip(f, *self._limits(free))
                g = np.empty((len(f), 2))
                g[:, free], g[:, 1 - free] = f, other(f)
                inside = (g >= self.low[:2]) & (g <= self.high[:2])
                slices = like.slices(g)
                tops = np.where(inside.all(axis=1), slices.top, -np.inf)
                i = int(np.argmax(tops))
                if abs(f[i] - at) < 0.99 * wide:
                    wide /= 3.0
                at = f[i]
                if wide < 1e-8 * scale[free]:
                    break
            if tops[i] < level:
                return None
            point = np.append(g[i], slices.peak[i])
            return point if self._joined(level, near, point) else None

        step = 1e-6 * max(abs(top), 1.0)
        beyond = None
        for _ in range(60):
            point = held(side * (top + step), q)
            if point is None:
                beyond = top + step
                break
            q, top, step = point, top + step, 2.0 * step
        while beyond is not None and beyond - top > 1e-10 * max(abs(top), 1):
            middle = 0.5 * (top + beyond)
            point = held(side * middle, q)
            if point is None:
                beyond = middle
            else:
                q, top = point, middle
        return q, top

    def _along(
        self,
        target: tuple[str, Any],
        side: int,
        level: float,
        q: np.ndarray,
        top: float,
        scale: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Further out along the ridge of an ExpoWeibull or an offset
        model, which is long, narrow and at an angle to the coordinates, so
        that a climb on their grid stalls: the target is held a little
        further out, the likelihood maximised over the rest, for as long as
        that is in the region."""

        def held(v: float, near: np.ndarray) -> np.ndarray | None:
            def full(g: np.ndarray) -> np.ndarray:
                return np.append(g, self.like.place(target, v, g[None])[0])

            def loss(g: np.ndarray) -> float:
                if (g < self.low[:2]).any() or (g > self.high[:2]).any():
                    return math.inf
                return -float(self.like(full(g))[0])

            start = near[:-1] + np.array(
                [[0.0, 0.0], [0.01 * scale[0], 0.0], [0.0, 0.01 * scale[1]]]
            )
            with np.errstate(all="ignore"):
                found = minimize(
                    loss,
                    near[:-1],
                    method="Nelder-Mead",
                    options={
                        "initial_simplex": np.clip(
                            start, self.low[:2], self.high[:2]
                        ),
                        "xatol": 1e-9,
                        "fatol": 1e-11,
                    },
                )
            if not -found.fun >= level:
                return None
            point = full(found.x)
            return point if self._joined(level, near, point) else None

        step, beyond = 1e-6 * max(abs(top), 1.0), None
        for _ in range(60):
            point = held(side * (top + step), q)
            if point is None:
                beyond = top + step
                break
            q, top, step = point, top + step, 2.0 * step
        while beyond is not None and beyond - top > 2e-6 * max(abs(top), 1):
            middle = 0.5 * (top + beyond)
            point = held(side * middle, q)
            if point is None:
                beyond = middle
            else:
                q, top = point, middle
        return q, top

    def _nearby(
        self,
        target: tuple[str, Any],
        v: float,
        level: float,
        q: np.ndarray,
        g: np.ndarray,
    ) -> np.ndarray | None:
        """The best point with the target at ``v``, looked for over two
        steps of the region's grid ``g`` each way from ``q``, then on ever
        smaller grids; None if it is not in the region."""
        steps = [np.diff(np.unique(a)).max(initial=0.1) for a in g.T]
        low = np.maximum(q[:2] - 2.0 * np.array(steps), self.low[:2])
        high = np.minimum(q[:2] + 2.0 * np.array(steps), self.high[:2])
        for _ in range(8):
            axes = [np.linspace(a, b, 41) for a, b in zip(low, high)]
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
            grid = grid.reshape(-1, 2)
            with np.errstate(all="ignore"):
                points = np.column_stack(
                    [grid, self.like.place(target, v, grid)]
                )
            values = self.like(points)
            best = points[int(np.argmax(values))]
            if values.max() >= level:
                return best
            step = 2.0 * (high - low) / 40.0
            low = np.maximum(best[:2] - step, self.low[:2])
            high = np.minimum(best[:2] + step, self.high[:2])
        return None

    def _corners(
        self,
        target: tuple[str, Any],
        side: int,
        level: float,
        q: np.ndarray,
        top: float,
    ) -> tuple[np.ndarray, float]:
        """``_face`` with two parameters, where a limit is one slice: a
        truncated Gamma's likelihood can be level down to a shape of 0."""
        limits = np.array([[v] for v in self._limits(0)])
        for points in self.like.slices(limits).ends(level):
            points = np.column_stack([limits, points])
            value = side * self.like.scaled(target, points)
            for point, v in zip(points, value, strict=True):
                if np.isfinite(point).all() and np.isfinite(v) and v >= top:
                    if self._joined(level, q, point):
                        q, top = point, float(v)
        return q, top

    def _face(
        self,
        target: tuple[str, Any],
        side: int,
        level: float,
        g: np.ndarray,
        q: np.ndarray,
        top: float,
    ) -> tuple[np.ndarray, float]:
        """The best where the region's grid points ``g`` reach a limit of
        the scan, if it is further out than ``q``. An ExpoWeibull's region
        can run on with ``mu`` without end, the target ever slower to grow:
        a climb stops short of the limit there, and the end would not show
        as open."""
        for j in (0, 1):
            other = np.unique(g[:, 1 - j])
            wide = float(np.diff(other).max(initial=0.0))
            for limit in self._limits(j):
                on = g[abs(g[:, j] - limit) <= 1e-9, 1 - j]
                if not len(on):
                    continue
                a, b = on.min() - wide, on.max() + wide
                for _ in range(4):
                    line = np.empty((201, 2))
                    line[:, j] = limit
                    line[:, 1 - j] = np.linspace(a, b, 201)
                    lo, hi = self.like.slices(line).ends(level)
                    points = np.vstack(
                        [np.column_stack([line, v]) for v in (lo, hi)]
                    )
                    value = side * self.like.scaled(target, points)
                    # (beta and gamma are finite where there is no slice)
                    inside = np.isfinite(value) & np.isfinite(points[:, 2])
                    value = np.where(inside, value, -np.inf)
                    i = int(np.argmax(value))
                    if value[i] >= top:
                        q, top = points[i], float(value[i])
                    at, step = points[i, 1 - j], (b - a) / 200
                    a, b = at - 2 * step, at + 2 * step
        return q, top

    def _around(
        self,
        target: tuple[str, Any],
        side: int,
        level: float,
        q: np.ndarray,
        wide: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """The best of a small grid about ``q``."""
        n = 21 if self.k == 2 else 5
        axes = [
            np.clip(a + w * np.linspace(-1, 1, n), lo, hi)
            for a, w, lo, hi in zip(q[:-1], wide, self.low, self.high)
        ]
        g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        g = g.reshape(-1, self.k - 1)
        lo, hi = self.like.slices(g).ends(level)
        keep = np.isfinite(lo)
        if not keep.any():
            return q, -np.inf
        points = np.vstack(
            [
                np.column_stack([g[keep], lo[keep]]),
                np.column_stack([g[keep], hi[keep]]),
            ]
        )
        value = side * self.like.scaled(target, points)
        value = np.where(np.isfinite(value), value, -np.inf)
        i = int(np.argmax(value))
        return points[i], float(value[i])


# ----------------------------------------------------------------- SurPyval


class NotFinished(BaseException):
    """A call took longer than ``CALL_LIMIT``. Not an ``Exception``: the
    searches catch those, and would carry on."""


@contextmanager
def time_limit(seconds: int) -> Iterator[None]:
    def stop(*_: Any) -> None:
        raise NotFinished(f"stopped after {seconds} s")

    before = signal.signal(signal.SIGALRM, stop)
    # (again every second after, should something catch the first)
    signal.setitimer(signal.ITIMER_REAL, seconds, 1.0)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def fit(case: Case) -> Any:
    """SurPyval's fit to the case."""
    import surpyval

    x: Any = case.lo
    if (case.c == 2).any():
        x = np.column_stack([case.lo, case.hi])
    options: dict[str, Any] = {"c": case.c}
    if np.isfinite(case.tl).any():
        options["tl"] = case.tl
    if case.model == "Weibull offset":
        options["offset"] = True
    if case.model == "Weibull lfp":
        options["lfp"] = True
    fitter = getattr(surpyval, case.model.split()[0])
    if case.z is not None:
        return fitter.fit(x, case.z[:, None], **options)
    return fitter.fit(x, **options)


def estimates(case: Case, model: Any) -> dict[str, float]:
    values = [float(v) for v in model.params]
    if case.model == "Weibull offset":
        values.append(float(model.gamma))
    if case.model == "Weibull lfp":
        values.append(float(model.lfp_p))
    return dict(zip(NAMES[case.model], values, strict=True))


def surpyval_bound(
    case: Case, model: Any, target: tuple[str, Any], alpha: float, side: str
) -> np.ndarray:
    """The bound as a user would ask for it: one value, or two."""
    what, at = target
    options: dict[str, Any] = {
        "alpha_ci": alpha,
        "bound": side,
        "method": "lr",
    }
    if what == "param":
        out = model.param_cb(at, **options)
    else:
        if case.z is not None:
            options["Z"] = [[1.0]]
        call = model.cb if what == "sf" else model.quantile_cb
        out = call([at], **options)
    return np.atleast_1d(np.squeeze(np.asarray(out, dtype=float)))


# ------------------------------------------------------------- the verdicts


@dataclass
class Finding:
    """An end that is not right."""

    verdict: str  # silent, warned, known limit, no number
    target: tuple[str, Any]
    alpha: float
    bound: str
    side: str
    got: float
    reference: float
    said: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def off(self) -> float:
        if not np.isfinite([self.got, self.reference]).all():
            return math.nan
        return (self.got - self.reference) / abs(self.reference or 1.0)

    @property
    def off_text(self) -> str:
        return "" if math.isnan(self.off) else f"{100 * self.off:+.3g}%"


@dataclass
class Result:
    seed: int
    index: int
    model: str
    kind: str
    ends: int = 0
    right: int = 0
    unchecked: int = 0  # right, but only as far as the scan looked
    findings: list[Finding] = field(default_factory=list)
    trouble: list[str] = field(default_factory=list)
    left: int = 0
    skipped: str = ""
    worst_right: float = 0.0
    worst_call: str = ""
    seconds: float = 0.0
    fit_said: list[str] = field(default_factory=list)


def gap(got: float, end: End, at: float) -> float:
    """How far ``got`` is from the region's end, as a share of it (of its
    distance from the estimate ``at``, if larger, for a value that can be
    negative)."""
    if got == end.value:
        return 0.0
    if not np.isfinite([got, end.value]).all():
        return math.inf
    size = abs(end.value)
    if end.signed:
        size = max(size, abs(end.value - at))
    return abs(got - end.value) / max(size, 1e-12)


def is_right(got: float, end: End, at: float, side: int) -> bool:
    if math.isnan(got):
        return False
    if gap(got, end, at) <= TOLERANCE:
        return True
    # Open: the region was still going where the scan stopped.
    return end.open and side * (got - end.value) >= 0


def own_messages(caught: list[warnings.WarningMessage]) -> list[str]:
    """The warnings SurPyval gave about the bound asked for, all of which
    speak of the likelihood-ratio bound, interval or region. numpy's
    "overflow encountered in exp" is no word on it."""
    texts = [str(w.message) for w in caught]
    return [text for text in texts if "likelihood-ratio" in text.lower()]


def warned_of(side: str, messages: list[str]) -> bool:
    """Whether a warning is about this side: any, but one that names
    the other side alone."""
    other = "upper" if side == "lower" else "lower"
    for text in messages:
        named = set(re.findall(r"\b(lower|upper) (?:bound|end|side)", text))
        if named != {other}:
            return True
    return False


def refused_as_unbounded(
    case: Case, params: dict[str, float], like: Likelihood, error: Exception
) -> bool:
    """Whether a refusal is the right one for a fit whose likelihood has no
    maximum: an offset's, with a shape below 1 and a failure whose time is
    known at its first, where the density has no limit. The refusal must
    say that the likelihood is unbounded. Any other is trouble."""
    unbounded = isinstance(error, ValueError) and (
        "likelihood of this offset fit is unbounded" in str(error)
    )
    offset = case.model == "Weibull offset" and like.spike
    return unbounded and offset and params["beta"] < 1.0


def ran_off(fit_said: list[str]) -> bool:
    return any("no finite maximum" in text.lower() for text in fit_said)


#: How far from the estimate, as a multiple of it (or a share), a number is
#: read as "no end" by ``docs/Trusting a Bound.rst``.
NO_END = 100.0


def known_limit(
    case: Case, f: Finding, side: int, end: End, at: float
) -> bool:
    """The entries of ``docs/Trusting a Bound.rst``, "Known limits", that
    these models can meet, both on truncated data (#2100). A bound too short
    by one of these is counted apart, and any other is a fault:

    - with an offset, short by any amount: the second look at a bound on
      truncated data is not taken there;
    - where the region has no end, a tiny number in place of 0 or a huge one
      in place of infinity, for a value that is above 0: a hundredth of the
      estimate ``at`` or less, or a hundred times it or more."""
    if case.kind != "truncated" or not side * (f.got - f.reference) < 0:
        return False
    if case.model == "Weibull offset":
        return True
    if not end.open or end.signed or f.target[0] == "sf":
        return False
    return f.got <= at / NO_END if side < 0 else f.got >= at * NO_END


def check(case: Case, ask: Callable = surpyval_bound) -> Result:
    """Fit the case, take every bound by ``ask``, and compare."""
    out = Result(case.seed, case.index, case.model, case.kind)
    began = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with time_limit(CALL_LIMIT):
            model = fit(case)
    out.fit_said = [str(w.message) for w in caught]
    params = estimates(case, model)
    like = Likelihood(case)
    reference = Reference(like, params)
    # (A likelihood that only tends to its highest value has no point there,
    # and the fit, which says so, stops a little short of it.)
    # Its region is measured from that value all the same. (Not where an
    # offset runs onto the first failure, and the value is infinite.)
    onto = case.model == "Weibull offset" and (
        reference.hat[0] <= reference.low[0] + 1.0
    )
    room = math.inf if ran_off(out.fit_said) and not onto else 1e-3
    if abs(reference.top - reference.at_fit) > room:
        says = any("maximum" in text.lower() for text in out.fit_said)
        out.skipped = (
            f"the fit is not at a maximum: {params}, log-likelihood "
            f"{reference.at_fit:.6f}, and {reference.top:.6f} uphill of "
            f"it; it {'says' if says else 'DOES NOT SAY'} so"
        )
        out.seconds = time.time() - began
        return out
    given = like.coordinates(params)
    finer: dict[str, Reference] = {}

    def second_look() -> Reference:
        if "it" not in finer:
            points = 2 * reference.points - 1
            finer["it"] = Reference(like, params, points)
        return finer["it"]

    late = 0
    for target in case.targets():
        at = like.natural(target, float(like.scaled(target, given)[0]))
        for bound in SIDES:
            for alpha in ALPHAS:
                if late >= GIVE_UP:
                    out.left += 1
                    continue
                c = float(
                    chi2.ppf(1 - alpha * (1 if bound == "two-sided" else 2), 1)
                )
                sides = [-1, 1]
                if bound != "two-sided":
                    sides = [-1 if bound == "lower" else 1]
                messages: list[str] = []
                failed = refused = ""
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        with time_limit(CALL_LIMIT):
                            got = ask(case, model, target, alpha, bound)
                        if len(got) != len(sides):
                            raise ValueError(
                                f"{len(got)} ends for {len(sides)}: {got}"
                            )
                    except NotFinished as error:
                        failed = f"did not finish: {error}"
                        late += 1
                    except Exception as error:
                        failed = f"raised {error!r}"
                        if refused_as_unbounded(case, params, like, error):
                            failed, refused = "", str(error)
                    messages = own_messages(caught)
                out.ends += len(sides)
                if failed:
                    call = call_text(case, target, alpha, bound)
                    out.trouble.append(f"{call} {failed}")
                    continue
                if refused:
                    out.findings += [
                        Finding(
                            "no number",
                            target,
                            alpha,
                            bound,
                            "lower" if side < 0 else "upper",
                            math.nan,
                            math.nan,
                            [refused],
                        )
                        for side in sides
                    ]
                    continue
                for value, side in zip(got, sides, strict=True):
                    end = reference.end(target, c, side)
                    if not is_right(value, end, at, side):
                        end = second_look().end(target, c, side)
                    if is_right(value, end, at, side):
                        out.right += 1
                        out.unchecked += gap(value, end, at) > TOLERANCE
                        if not end.open:
                            off = gap(value, end, at)
                            if off > out.worst_right:
                                out.worst_right = off
                                out.worst_call = (
                                    call_text(case, target, alpha, bound)
                                    + f": {value:.8g}, {end.value:.8g}"
                                )
                        continue
                    name = "lower" if side < 0 else "upper"
                    f = Finding(
                        "silent",
                        target,
                        alpha,
                        bound,
                        name,
                        float(value),
                        end.value,
                        messages,
                        "the region goes on past it" if end.open else "",
                    )
                    if math.isnan(value) and messages:
                        f.verdict = "no number"
                    elif known_limit(case, f, side, end, at):
                        f.verdict = "known limit"
                    elif warned_of(name, messages):
                        f.verdict = "warned"
                    out.findings.append(f)
    out.seconds = time.time() - began
    return out


# --------------------------------------------------------------- the report


def call_text(
    case: Case, target: tuple[str, Any], alpha: float, bound: str
) -> str:
    what, at = target
    z = "" if case.z is None or what == "param" else ", Z=[[1.0]]"
    name = {"param": "param_cb", "sf": "cb", "quantile": "quantile_cb"}[what]
    first = repr(at) if what == "param" else f"[{at!r}]"
    options = f"alpha_ci={alpha}, bound={bound!r}, method='lr'"
    return f"model.{name}({first}{z}, {options})"


def data_text(case: Case) -> str:
    """The fit, as code that runs."""

    def row(v: np.ndarray) -> str:
        return "[" + ", ".join(repr(a.item()) for a in v) + "]"

    x = row(case.lo)
    if (case.c == 2).any():
        pairs = zip(case.lo.tolist(), case.hi.tolist())
        x = "[" + ", ".join(f"[{a!r}, {b!r}]" for a, b in pairs) + "]"
    options = "c=c"
    lines = [f"x = {x}", f"c = {row(case.c)}"]
    if case.z is not None:
        lines.append(f"Z = [[z] for z in {row(case.z)}]")
        options = "Z, " + options
    if np.isfinite(case.tl).any():
        lines.append(f"tl = {row(case.tl)}")
        options += ", tl=tl"
    options += {"Weibull offset": ", offset=True"}.get(case.model, "")
    options += {"Weibull lfp": ", lfp=True"}.get(case.model, "")
    fitter = case.model.split()[0]
    lines.append(f"model = surpyval.{fitter}.fit(x, {options})")
    return "\n".join(lines)


def print_result(result: Result) -> None:
    """What went wrong on one data set, with all it takes to see it."""
    if not (result.findings or result.trouble or result.skipped):
        return
    case = draw_case(result.seed, result.index)
    print(f"\n=== data set {result.index}: {case.model}, {case.kind}, ")
    print(f"    {len(case.c)} units, {(case.c != 1).sum()} failures")
    print(
        "reproduce: python scripts/lr_bounds_check.py "
        f"--seed {result.seed} --only {result.index}"
    )
    print(data_text(case))
    for text in result.fit_said:
        print(f"the fit warned: {text}")
    if result.skipped:
        print(f"SKIPPED: {result.skipped}")
    for text in result.trouble:
        print(f"TROUBLE: {text}")
    if result.left:
        print(f"TROUBLE: its other {result.left} calls were not made")
    numbers = [f for f in result.findings if f.verdict != "no number"]
    nans = [f for f in result.findings if f.verdict == "no number"]
    if nans:
        print(f"NO NUMBER, and said so, for {len(nans)} ends of")
        for f in nans:
            print(f"    {call_text(case, f.target, f.alpha, f.bound)}")
        for text in dict.fromkeys(t for f in nans for t in f.said):
            print(f"    it said: {text}")
    for f in numbers:
        print(f"{f.verdict.upper()}: {f.side} end of")
        print(f"    {call_text(case, f.target, f.alpha, f.bound)}")
        print(
            f"    SurPyval {f.got:.10g}, the region's end "
            f"{f.reference:.10g} {f.off_text} {f.note}".rstrip()
        )
        for text in dict.fromkeys(f.said):
            print(f"    it warned: {text}")
    sys.stdout.flush()


VERDICTS = ("silent", "warned", "known limit", "no number")


def not_checked(
    results: list[Result], jobs: list[tuple[int, int]]
) -> list[int]:
    """The data sets that gave no result: a call that nothing could stop, a
    process that died, or no time left."""
    return sorted({i for _, i in jobs} - {r.index for r in results})


def summary(
    seed: int, results: list[Result], planned: int, missing: Sequence[int] = ()
) -> str:
    """The table of the job's summary, in Markdown."""
    lines = [
        f"## Likelihood-ratio bounds on random data, seed {seed}",
        "",
        f"{len(results)} of {planned} data sets; an end is right within "
        "0.1% of the region's end.",
        "",
        "| Model | Data sets | Ends | Right | Wrong, silent | Wrong, warned "
        "| Wrong, a known limit | No number, and said so | Not finished or "
        "raised | Fit not at a maximum |",
        "|---|" + "---:|" * 9,
    ]
    rows = [(m, [r for r in results if r.model == m]) for m in MODELS]
    for name, some in [*rows, ("**All**", results)]:
        count = Counter(f.verdict for r in some for f in r.findings)
        cells = [
            len(some),
            sum(r.ends for r in some),
            sum(r.right for r in some),
            *(count[v] for v in VERDICTS),
            sum(len(r.trouble) for r in some),
            sum(bool(r.skipped) for r in some),
        ]
        lines.append(f"| {name} | " + " | ".join(map(str, cells)) + " |")
    unchecked = sum(r.unchecked for r in results)
    if unchecked:
        lines += [
            "",
            f"{unchecked} of the right ends are past where the scan stopped, "
            "with the region still going there: that they are not short of "
            "that point is all that was checked.",
        ]
    wrong = [(r, f) for r in results for f in r.findings]
    wrong = [(r, f) for r, f in wrong if f.verdict != "no number"]
    if wrong:
        lines += [
            "",
            "| Data set | Model, data | Verdict | Bound | SurPyval | "
            "Region's end | Off by |",
            "|---:|---|---|---|---:|---:|---:|",
        ]
    for r, f in sorted(wrong, key=lambda w: VERDICTS.index(w[1].verdict)):
        what, at = f.target
        name = at if what == "param" else f"{what}({at:.6g})"
        level = f"{100 * (1 - f.alpha):g}% {f.bound}"
        lines.append(
            f"| {r.index} | {r.model}, {r.kind} | {f.verdict} | {name}, "
            f"{level}, {f.side} end | {f.got:.8g} | {f.reference:.8g} | "
            f"{f.off_text} |"
        )
    left = [r.left for r in results if r.left]
    if left:
        lines += [
            "",
            f"{sum(left)} more calls on {len(left)} data sets were not made, "
            f"after {GIVE_UP} there did not finish.",
        ]
    if len(results) < planned:
        lines += ["", f"**Stopped at its time limit, {planned} planned.**"]
    if missing:
        lines += [
            "",
            "**No result for data sets " + ", ".join(map(str, missing)) + "**:"
            " a call that could not be stopped, a process that died, or no "
            "time left.",
        ]
    lines += [
        "",
        "Reproduce one: `python scripts/lr_bounds_check.py "
        f"--seed {seed} --only <data set>`.",
        "",
    ]
    return "\n".join(lines)


def is_red(results: list[Result]) -> bool:
    return any(
        r.trouble or any(f.verdict == "silent" for f in r.findings)
        for r in results
    )


def run_one(job: tuple[int, int]) -> Result:
    seed, index = job
    try:
        return check(draw_case(seed, index))
    except (Exception, NotFinished):
        model, kind = COMBINATIONS[index % len(COMBINATIONS)]
        out = Result(seed, index, model, kind)
        out.trouble.append("the check raised\n" + traceback.format_exc())
        return out


def seed_of(day: datetime.date) -> int:
    """The ISO year and week: 202652 for the week of 22 Dec 2026."""
    year, week, _ = day.isocalendar()
    return 100 * year + week


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check likelihood-ratio bounds on random data."
    )
    parser.add_argument("--seed", type=int, help="default: the ISO week")
    parser.add_argument("--only", type=int, help="one data set, by number")
    parser.add_argument(
        "--sets", type=int, default=3 * len(COMBINATIONS), help="how many"
    )
    parser.add_argument("--jobs", type=int, default=4, help="processes")
    parser.add_argument(
        "--minutes", type=float, default=45.0, help="stop after this long"
    )
    parser.add_argument("--summary", help="append the Markdown table here")
    args = parser.parse_args(argv)
    seed = args.seed
    if seed is None:
        seed = seed_of(datetime.datetime.now(datetime.timezone.utc).date())
    print(f"seed {seed}", flush=True)
    jobs = [(seed, i) for i in range(args.sets)]
    if args.only is not None:
        jobs = [(seed, args.only)]
    results: list[Result] = []
    stop = time.time() + 60 * args.minutes
    with multiprocessing.get_context("spawn").Pool(
        min(args.jobs, len(jobs)), maxtasksperchild=8
    ) as pool:
        coming = pool.imap_unordered(run_one, jobs)
        while len(results) < len(jobs):
            try:
                result = coming.next(timeout=max(stop - time.time(), 0.0))
            except multiprocessing.TimeoutError:
                pool.terminate()
                break
            results.append(result)
            print_result(result)
    results.sort(key=lambda r: r.index)
    missing = not_checked(results, jobs)
    text = summary(seed, results, len(jobs), missing)
    print("\n" + text)
    spent = sum(r.seconds for r in results)
    print("the ends counted as right that are furthest off:")
    for r in sorted(results, key=lambda r: -r.worst_right)[:5]:
        print(f"    {r.worst_right:.1e} data set {r.index}: {r.worst_call}")
    print(f"{spent:.0f} s of work")
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as file:
            file.write(text)
    return int(is_red(results) or bool(missing))


if __name__ == "__main__":
    sys.exit(main())
