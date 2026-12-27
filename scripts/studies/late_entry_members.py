"""Is there a member of the family more likely than a fit to truncated data,
and does the fit's label say so?

A location-scale family (a Weibull and a LogLogistic are ones on the log of
the age) fitted to units that entered late, or that were seen through windows,
may have no most likely member: the parameters run off to a law that is none
of its members, a density that falls or rises at one rate or a flat one. So
each sample asks one of two questions:

- of a fit with a maximum (``model.maximum`` is "not proven", "verified" or
  "unverified"), whether some member is more likely than it;
- of one told "no finite maximum", or refused, whether some member is more
  likely than all of those laws, which proves that there is one.

The likelihood, the laws and the search for a better member are written here,
from the definitions: the package gives the fit and its label alone. The
search starts from 60 members about the data and about 50 on the way to each
law, and climbs from the best eight; what it finds is compared in 100 digits,
as far out a double cannot tell two members apart. It can miss a member, so
"none found" is no proof.

    python scripts/studies/late_entry_members.py [KIND ...] [-p PROCESSES]

The kinds of data (all of them by default), each with its own seeds, chosen
before the results were seen: the seven families in turn, 6 to 149 units, and
lives with an exponential, a half-normal, a smallest extreme value's or a
logistic tail.

- ``plain``: units that entered late, half of the samples with units running;
- ``inspected``: failures known only to lie between two inspections;
- ``left``: some units only known to have failed by an age;
- ``upper``: windows with an upper limit;
- ``weights``: sampling weights;
- ``ratio``: a known hazard ratio (``hr``) of 0.3, 2 or 5;
- ``discrete``: counts, for ``DiscreteWeibull`` and three discretized
  families.

Run from the root of the checkout, with it on the path, or the package that is
installed is studied: ``PYTHONPATH=. python scripts/studies/...``. All kinds
take about 30 minutes on four cores.

Results (26 December 2026, 5,800 samples, towards 0.36). A member more likely
than the fit by over 1e-6 in log-likelihood, among the fits with a maximum, and
the data told to have none for which a member beats every law:

    kind        fits   beaten   the most   no maximum   wrongly
    plain        637        0                     163         0
    inspected    843        0                     155     1 (*)
    left         459        1       3e-5          341         0
    upper        593        1       1e-6          206         0
    weights      640        1       1e-4          160         0
    ratio        647        3       0.05          153         0
    discrete     644        3       8e-4          156     1 (*)

(*) By 2e-8 and 3e-8, which the package takes for rounding.

The largest are of two Weibulls whose better members have a scale that no
double holds (0.05 and 1e-4; both fits say "unverified"), and of two
``DiscreteWeibull`` with a ``q`` below 2e-16, where the fit does not go.
Before the search with a hazard ratio was taken on from a better member, 44 of
the ``ratio`` samples were wrongly told to have no maximum, by up to 20.
"""

import argparse
import collections
import sys
import warnings
from multiprocessing import Pool

import mpmath as mp
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import erfcx, log_ndtr

import surpyval as sp

INF = np.inf
SEEDS = {
    "plain": (81000, 81800),
    "inspected": (82200, 83200),
    "left": (84000, 84800),
    "upper": (85000, 85800),
    "weights": (86000, 86800),
    "ratio": (87000, 87800),
    "discrete": (88000, 88800),
}
FAMILIES = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
]
COUNTS = ["D-LogNormal", "D-Weibull", "D-LogLogistic", "DiscreteWeibull"]
#: The families on the log of the age
LOGS = {"Weibull", "LogNormal", "LogLogistic", *COUNTS}
#: The law of ``(y - m) / s``: the smallest and the largest extreme value's,
#: the normal and the logistic
LAW = {
    "Weibull": "sev",
    "Gumbel": "sev",
    "LogNormal": "norm",
    "Normal": "norm",
    "LogLogistic": "logis",
    "Logistic": "logis",
    "GumbelLEV": "lev",
    "D-LogNormal": "norm",
    "D-Weibull": "sev",
    "D-LogLogistic": "logis",
    "DiscreteWeibull": "sev",
}
MIRROR = {"sev": "lev", "lev": "sev", "norm": "norm", "logis": "logis"}
FITTED = ("not proven", "verified", "unverified")

# A sample's rows are (l, r, a, b, exact, n, hr): the range that the failure
# lies in, the window, whether the age is known, the count and the ratio.


# -- the likelihood, in doubles ----------------------------------------------
def log1mexp(d):
    """``log(1 - e^-d)``, ``d`` at or above 0."""
    return np.where(d > 0.7, np.log1p(-np.exp(-d)), np.log(-np.expm1(-d)))


def log_survival(law, z):
    if law == "sev":
        return -np.exp(z)
    if law == "norm":
        return log_ndtr(-z)
    if law == "logis":
        return -np.logaddexp(0, z)
    u = np.exp(-z)
    return np.where(z > 0, np.log(-np.expm1(-u)), np.log1p(-np.exp(-u)))


def survival_change(law, later, first, width):
    """``log S(later) - log S(first)``; ``width`` is ``later - first`` without
    its rounding."""

    def share(z):
        u = np.exp(-z)
        return np.where(z > 36, 1.0, -np.expm1(-u) / u)

    plain = log_survival(law, later) - log_survival(law, first)
    if law == "sev":
        near = -np.exp(first) * np.expm1(width)
    elif law == "norm":
        r = np.sqrt(0.5)
        near = -width * (later + first) / 2
        near = near + np.log(erfcx(later * r) / erfcx(first * r))
        near = np.where(first > 0, near, plain)
    elif law == "logis":
        near = -width - np.log1p(np.exp(-later)) + np.log1p(np.exp(-first))
        near = np.where(first > 0, near, plain)
    else:
        near = -width + np.log(share(later)) - np.log(share(first))
        near = np.where(first > 0, near, plain)
    out = np.where(np.isneginf(first), log_survival(law, later), near)
    out = np.where(np.isposinf(later), -INF, out)
    return np.where(np.isneginf(later) | (width == 0), 0.0, out)


def log_hazard(law, z):
    if law == "sev":
        return z
    if law == "norm":
        return -np.log(erfcx(z * np.sqrt(0.5)) * np.sqrt(np.pi / 2))
    if law == "logis":
        return -np.logaddexp(0, -z)
    u = np.exp(-z)
    return np.where(z > 36, 0.0, np.log(u / np.expm1(u)))


def each_row(law, m, s, l, r, a, b, exact, hr):  # noqa: E741
    def gone(later, first):
        """The log of the survival from ``first`` on to ``later``."""
        width = np.where(later == first, 0.0, later - first) / s
        return hr * survival_change(
            law, (later - m) / s, (first - m) / s, width
        )

    window = np.where(np.isposinf(b), 0.0, log1mexp(-gone(b, a)))
    inside = np.where(np.isposinf(r), 0.0, log1mexp(-gone(r, l)))
    density = log_hazard(law, (l - m) / s) + np.log(hr) - np.log(s)
    return gone(l, a) + np.where(exact, density, inside) - window


def log_likelihood(law, m, s, rows):
    l, r, a, b, exact, n, hr = rows  # noqa: E741
    v = each_row(law, m, s, l, r, a, b, exact, hr)
    if hr == 1:  # (below the mode the mirror image has the digits)
        ends = [np.where(np.isfinite(q), q, -INF) for q in (l, r, a, b)]
        low = np.max(ends, axis=0) < m
        if low.any():
            other = each_row(MIRROR[law], -m, s, -r, -l, -b, -a, exact, hr)
            v = np.where(low, other, v)
    return float(np.sum(n * v))


# -- and in 100 digits -------------------------------------------------------
def mp_log_survival(law, z):
    if z == -mp.inf:
        return mp.mpf(0)
    if law == "sev":
        return -mp.exp(z)
    if law == "norm":
        return mp.log(mp.erfc(z / mp.sqrt(2)) / 2)
    if law == "logis":
        return -mp.log1p(mp.exp(z))
    return mp.log(-mp.expm1(-mp.exp(-z)))


def mp_log_density(law, z):
    if law == "sev":
        return z - mp.exp(z)
    if law == "norm":
        return -z * z / 2 - mp.log(2 * mp.pi) / 2
    if law == "logis":
        return z - 2 * mp.log1p(mp.exp(z))
    return -z - mp.exp(-z)


def mp_failed(law, z):
    if z == -mp.inf:
        return mp.mpf(0)
    if law == "sev":
        return -mp.expm1(-mp.exp(z))
    if law == "norm":
        return mp.erfc(-z / mp.sqrt(2)) / 2
    if law == "logis":
        return 1 / (1 + mp.exp(-z))
    return mp.exp(-mp.exp(-z))


def mp_change(law, first, later):
    """The log of the survival from ``first`` on to ``later``: below the mode
    from what has failed, as 1 less that has lost it."""
    if first < 0:
        gone = mp_failed(law, later) - mp_failed(law, first)
        gone /= 1 - mp_failed(law, first)
        if gone < 0.5:
            return mp.log1p(-gone)
    return mp_log_survival(law, later) - mp_log_survival(law, first)


def mp_row(law, m, s, l, r, a, b, exact, hr):  # noqa: E741
    l, r, a, b = ((v - m) / s for v in (l, r, a, b))  # noqa: E741

    def chance(first, later):
        """The log of the chance to fail between them, alive at the first."""
        if later == mp.inf:
            return mp.mpf(0)
        return mp.log(-mp.expm1(hr * mp_change(law, first, later)))

    out = hr * mp_change(law, a, l) if l > a else mp.mpf(0)
    out -= chance(a, b)
    if not exact:
        return out + chance(l, r)
    out += mp_log_density(law, l) - mp_log_survival(law, l)
    return out + mp.log(hr) - mp.log(s)


def exactly(law, m, s, ages, logs):
    """The log-likelihood in 100 digits, from the ages themselves."""
    l, r, a, b, exact, n, hr = ages  # noqa: E741
    m, s, hr = mp.mpf(m), mp.mpf(s), mp.mpf(hr)

    def scale(v):
        v = mp.mpf(float(v))
        return mp.log(v) if logs and mp.isfinite(v) else v

    kept, total = {}, mp.mpf(0)
    for *ends, known, count in zip(l, r, a, b, exact, n):
        key = (*map(float, ends), bool(known))
        if key not in kept:
            kept[key] = mp_row(law, m, s, *map(scale, ends), known, hr)
        total += mp.mpf(float(count)) * kept[key]
    return total


# -- the laws that a family tends to -----------------------------------------
def falling(rows, h):
    """The density ``e^(-h y)`` inside the windows, every other failure before
    them."""
    l, r, a, b, exact, n, _ = rows  # noqa: E741
    free = np.isneginf(a)
    if np.any(free & (exact | np.isfinite(l))):
        return -INF
    inside = np.where(np.isposinf(r), 0.0, log1mexp(h * (r - l)))
    v = np.where(exact, np.log(h), inside) - h * (l - a)
    v = v - np.where(np.isposinf(b), 0.0, log1mexp(h * (b - a)))
    return float(np.sum(np.where(free, 0.0, n * v)))


def mirrored(rows):
    l, r, a, b, exact, n, hr = rows  # noqa: E741
    return -r, -l, -b, -a, exact, n, hr


def flat(rows):
    """A flat density inside the windows with two ends, and any share of the
    failures before and after every age."""
    l, r, a, b, exact, n, _ = rows  # noqa: E741
    both = np.isfinite(a) & np.isfinite(b)
    none = np.isneginf(a) & np.isposinf(b)
    one = ~both & ~none
    inside = np.isfinite(l) & np.isfinite(r) & ~(one & (l == a) & (r == b))
    if np.any(~both & (exact | inside)):
        return -INF
    # (in a window with one end the failure is on its open side for certain)
    if np.any(one & np.isposinf(b) & np.isfinite(r)):
        return -INF
    if np.any(one & np.isneginf(a) & np.isfinite(l)):
        return -INF
    v = np.where(exact, -np.log(b - a), np.log((r - l) / (b - a)))
    k = [np.sum(n[none & np.isfinite(v)]) for v in (r, l)]
    shares = sum(q * np.log(q / sum(k)) for q in k if q > 0)
    return float(np.sum((n * v)[both]) + shares)


def best_laws(rows, wide):
    """``{law: (log-likelihood, rate)}``."""
    out = {"flat": (flat(rows), 0.0)}
    for name, seen in (("falls", rows), ("rises", mirrored(rows))):
        tried = [
            (falling(seen, h), h) for h in np.geomspace(1e-4, 1e4, 81) / wide
        ]
        value, h = max([q for q in tried if q[0] == q[0]] or [(-INF, 1.0)])
        if np.isfinite(value):
            top = minimize_scalar(
                lambda q, seen=seen: -falling(seen, np.exp(q)),
                bounds=(np.log(h) - 0.3, np.log(h) + 0.3),
                method="bounded",
                options={"xatol": 1e-12},
            )
            value, h = max((value, h), (-float(top.fun), float(np.exp(top.x))))
        out[name] = (value, h)
    return out


# -- the most likely member found --------------------------------------------
def on_the_way(law, h, first, wide, far):
    """The member ``far`` on the way to a density that falls at the rate
    ``h`` from the age ``first``."""
    if law == "norm":
        s = far / h
        return first - far * s, s
    if law == "sev":
        s = far * wide
        return first - s * np.log(h * s), s
    return first - far / h, 1 / h


def members(law, rows, m0, s0, laws):
    """Places and spreads worth comparing in 100 digits."""
    ends = np.concatenate([v[np.isfinite(v)] for v in rows[:4]])
    low, high, wide = ends.min(), ends.max(), np.ptp(ends)
    tried = [(m0, s0)] if np.isfinite(m0) and s0 > 0 else []
    for q in (0.03, 0.1, 0.3, 1, 3, 10):
        tried += [(low + p * wide, q * wide) for p in np.linspace(-1, 2, 10)]
    out = []
    for far in (3, 10, 30, 100, 1000, 1e4, 1e6):
        if np.isfinite(laws["falls"][0]):
            out.append(on_the_way(law, laws["falls"][1], low, wide, far))
        if np.isfinite(laws["rises"][0]):
            h = laws["rises"][1]
            m, s = on_the_way(MIRROR[law], h, -high, wide, far)
            out.append((-m, s))
        out += [(low - p * far * wide, far * wide) for p in (-1, -0.3, 0.3, 1)]
    tried += out
    values = np.array([log_likelihood(law, m, s, rows) for m, s in tried])
    values[~np.isfinite(values)] = -INF
    first = [(values[k], *tried[k]) for k in np.argsort(-values)[:8]]
    found = list(first)
    for _, m, s in first:

        def at(u, m=m, s=s):
            return m + u[0] * s * np.exp(u[1]), s * np.exp(u[1])

        def fun(u, at=at):
            value = log_likelihood(law, *at(u), rows)
            return -value if np.isfinite(value) else 1e300

        top = minimize(
            fun,
            [0, 0],
            method="Nelder-Mead",
            options={"maxiter": 3000, "xatol": 1e-10, "fatol": 1e-13},
        )
        found.append((-top.fun, *at(top.x)))
    found.sort(key=lambda q: -q[0])
    return [q[1:] for q in found[:2]] + out[6:18]


# -- the data ----------------------------------------------------------------
def lives(g, tail, n):
    if tail == 0:
        y = g.exponential(1 / g.uniform(0.5, 3), n)
    elif tail == 1:
        y = np.abs(g.normal(0, 1, 4 * n))[:n]
    elif tail == 2:
        z = -g.gumbel(0, 1, 6 * n)
        y = (z[z > -1] + 1)[:n]
    else:
        z = g.logistic(0, 1, 6 * n)
        y = (z[z > -0.5] + 0.5)[:n]
    return y * g.uniform(0.2, 1.5) + 1e-3


def inspected(g, seed, y, l, r, exact):  # noqa: E741
    """At ages common to all, or each unit at its own."""
    m, n = int(g.integers(2, 12)), len(y)
    last = np.quantile(y, g.uniform(0.6, 1.0))
    exact[:] = False
    if seed % 2:
        grid = np.r_[0, np.sort(g.uniform(0, last, m - 1)), last]
        j = np.searchsorted(grid, y, side="left")
        return grid[j - 1], np.r_[grid, INF][j], exact
    step = last / m * g.uniform(0.6, 1.4, n)
    j = np.ceil(y / step)
    r = np.where(j <= m, j * step, INF)
    return np.where(np.isinf(r), m * step, (j - 1) * step), r, exact


def failed_by(g, seed, y, a):
    """Some only known to have failed by an age, and some still running."""
    n = len(y)
    by = g.random(n) < g.uniform(0.1, 0.6)
    l = np.where(by, a, y)  # noqa: E741
    r = np.where(by, y + g.exponential(0.2, n) * (seed % 2), y)
    exact = ~by
    if seed % 4 > 1:
        end = np.quantile(y, g.uniform(0.6, 0.95))
        running = ~by & (y > end) & (end > a)
        l = np.where(running, end, l)  # noqa: E741
        r = np.where(running, INF, r)
        exact &= ~running
    return l, r, exact


def sample(kind, seed):
    """The family, the arguments of its fit, and the rows on the ages."""
    g = np.random.default_rng(seed)
    families = COUNTS if kind == "discrete" else FAMILIES
    f, tail = families[seed % len(families)], seed // len(families) % 4
    n = int(g.integers(6, 150))
    y = lives(g, tail, n)
    a, b = np.zeros(n), np.full(n, INF)
    if seed % 3 == 1 and kind != "inspected":
        a = g.choice([0.0, 0.3], n) * np.minimum(1, y)
    l, r, exact = y.copy(), y.copy(), np.ones(n, bool)  # noqa: E741
    if kind == "inspected":
        l, r, exact = inspected(g, seed, y, l, r, exact)  # noqa: E741
    elif kind == "left":
        l, r, exact = failed_by(g, seed, y, a)  # noqa: E741
    elif kind == "upper":  # common to all, or each unit's own
        if seed % 2:
            b = np.full(n, np.quantile(y, g.uniform(0.4, 1.0)))
        else:
            b = np.quantile(y, 0.5) * g.uniform(0.5, 4, n)
        keep = (y <= b) & (a < b)
        y, a, b, l, r, exact = (  # noqa: E741
            v[keep] for v in (y, a, b, l, r, exact)
        )
        if seed % 4 > 1 and len(y):  # still running, and failed by the limit
            running = g.random(len(y)) < 0.25
            at = a + (y - a) * g.uniform(0.2, 0.9, len(y))
            l = np.where(running, at, l)  # noqa: E741
            r, exact = np.where(running, b, r), exact & ~running
        if seed % 5 == 0:  # no lower limit
            a = np.full(len(y), -INF)
    elif seed % 2:
        end = np.quantile(y, g.uniform(0.5, 0.95))
        end = max(end, a.max() + 1e-3)
        running = y > end
        l = np.where(running, end, l)  # noqa: E741
        r, exact = np.where(running, INF, r), ~running

    def ages(v):
        inside = np.where(np.isfinite(v), v, 0)
        inside = 5.0 * np.exp(inside) if f in LOGS else 20.0 + 4 * inside
        return np.where(np.isfinite(v), inside, v)

    l, r, a, b = (ages(v) for v in (l, r, a, b))  # noqa: E741
    count, hr = np.ones(len(l)), 1.0
    if kind == "discrete":  # a count of k is a failure in (k - 1, k]
        unit = g.choice([1.0, 3.0, 10.0])
        a = np.maximum(np.floor(a * unit), 1.0)
        k, running = np.maximum(np.ceil(l * unit), a + 1), np.isinf(r)
        rows = np.where(running, k, k - 1), np.where(running, INF, k), a, b
        data = {"x": k, "c": running.astype(int), "tl": a}
        return f, data, (*rows, np.zeros(len(k), bool), count, hr)
    c = np.where(exact, 0, np.where(np.isinf(r), 1, 2))
    if kind == "left":
        c = np.where(c == 2, -1, c)
    if kind == "upper":  # (running at an age, in a window)
        c = np.where(c == 2, 1, c)
    if kind == "inspected" and seed % 3 == 0:
        c = np.where((c == 2) & (l == a), -1, c)
    x = np.where(c == -1, r, l)
    if (c == 2).any():
        x = np.c_[x, np.where(c == 2, r, x)]
    data = {"x": x, "c": c}
    if np.isfinite(a).any():
        data["tl"] = a
    if np.isfinite(b).any():
        data["tr"] = b
    if kind == "weights":
        w = g.gamma(1.0, 1.0, len(l)) + 0.05
        data["w"] = count = w
    if kind == "ratio":
        hr = data["hr"] = [0.3, 2.0, 5.0][seed % 3]
    return f, data, (l, r, a, b, exact, count, hr)


# -- one sample --------------------------------------------------------------
def fitted(f, data, out):
    """The fit's place and spread, its label and log-likelihood in ``out``."""
    dist = getattr(sp, f.removeprefix("D-"))
    dist = sp.Discretize(dist) if f.startswith("D-") else dist
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = dist.fit(**data)
        except Exception as error:  # noqa: BLE001 (a refusal is an answer)
            out["label"] = type(error).__name__
            return np.nan, np.nan
    out["label"], out["package"] = str(model.maximum), -float(model.neg_ll())
    p, q = (float(v) for v in model.params[:2])
    out["params"] = p, q
    if f == "DiscreteWeibull":
        return -np.log(-np.log(p)) / q, 1 / q
    if LAW[f] != "norm" and f in LOGS:
        return np.log(p), 1 / q
    return p, q


def study(job):
    kind, seed = job
    f, data, ages = sample(kind, seed)
    l, r, a, b, exact, n, hr = ages  # noqa: E741
    out = {"seed": seed, "family": f, "label": "too few"}
    says = exact | (l > a) | (r < b)
    if len(l) < 3 or not says.any():
        return out
    logs, law = f in LOGS, LAW[f]
    ages = (*(v[says] for v in ages[:6]), hr)
    with np.errstate(all="ignore"), mp.workdps(100):
        ends = [np.log(v) if logs else v for v in ages[:4]]
        ends = [np.where(np.isfinite(v), w, v) for v, w in zip(ages, ends)]
        rows = (*ends, *ages[4:])
        m0, s0 = fitted(f, data, out)
        wide = np.ptp(np.concatenate([v[np.isfinite(v)] for v in ends]))
        # (one age inside every range explains the rows by itself)
        if not wide > 0 or ends[0].max() <= ends[1].min():
            return {**out, "one age": True}
        laws = best_laws(rows, wide)
        best = max(
            (exactly(law, m, s, ages, logs), m, s)
            for m, s in members(law, rows, m0, s0, laws)
            if np.isfinite(m) and np.isfinite(s) and s > 0
        )
        top = max(v[0] for v in laws.values())
        out["over the laws"] = float(best[0] - mp.mpf(float(top)))
        out["member"] = tuple(float(v) for v in best[1:])
        if np.isfinite(m0) and 0 < s0 < INF:
            own = exactly(law, m0, s0, ages, logs)
            out["gain"] = float(best[0] - own)
            if logs:  # (the package's is the density of the age)
                known = ages[4]
                own -= float(np.sum((ages[5] * np.log(ages[0]))[known]))
            out["own"] = float(own)
    return out


def report(kind, results):
    labels = collections.Counter(r["label"] for r in results)
    print(f"{kind}: {len(results)} samples", dict(labels))
    own = [r for r in results if "own" in r]
    for r in own:
        r["off"] = abs(r["own"] - r["package"]) / max(1.0, abs(r["package"]))
    off = [r for r in own if r["off"] > 1e-9]
    print(
        "  the package's log-likelihood against this one's: "
        f"{max(r['off'] for r in own):.1e} at most, over 1e-9 in {len(off)} "
        f"of {len(own)}"
    )
    fits = [r for r in results if r["label"] in FITTED and "gain" in r]
    beaten = [r for r in fits if r["gain"] > 1e-6]
    print(
        f"  a member more likely than the fit by over 1e-6: {len(beaten)} of "
        f"{len(fits)}"
    )
    none = [
        r
        for r in results
        if r["label"] in ("no finite maximum", "NoFiniteMaximumError")
        and "over the laws" in r
    ]
    wrong = [r for r in none if r["over the laws"] > 1e-9]
    print(
        "  told to have no maximum, with a member above every law: "
        f"{len(wrong)} of {len(none)}"
    )
    for what, which in (("off", off), ("beaten", beaten), ("wrong", wrong)):
        for r in which[:10]:
            print(f"    {what}:", r)
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kinds", nargs="*", metavar="KIND", default=[])
    parser.add_argument("-p", "--processes", type=int, default=4)
    args = parser.parse_args()
    with Pool(args.processes) as pool:
        for kind in args.kinds or SEEDS:
            jobs = [(kind, seed) for seed in range(*SEEDS[kind])]
            report(kind, pool.map(study, jobs, chunksize=4))


if __name__ == "__main__":
    main()
