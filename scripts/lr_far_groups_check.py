"""Likelihood-ratio ends on two groups of units far apart, each with its own
entry (or exit) time, against a likelihood written here from the formulas.

    python scripts/lr_far_groups_check.py [FIRST [LAST]]

An end that is given has to have the critical deviance: the least over all
members with that value of the function. Where the level allows the exponential
law that the family tends to, the side that the location runs off to has to be
open. The survival, the quantiles and the mean of a law on the whole line are
looked at: each is a line in the location and the spread. The seeds are fixed.
"""

import sys
import warnings

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr, ndtri
from scipy.stats import chi2

import surpyval as sp

NAMES = ["Normal", "LogNormal", "Gumbel", "GumbelLEV", "Logistic"]
NAMES += ["LogLogistic", "Weibull"]
OF_LOG = {
    "LogNormal": "Normal",
    "LogLogistic": "Logistic",
    "Weibull": "Gumbel",
}
EULER = 0.5772156649015329


def _less(q):
    """log(1 - exp(q)) for q <= 0."""
    return np.where(q > -0.6931, np.log(-np.expm1(q)), np.log1p(-np.exp(q)))


def _log_f_gumbel(z):
    return np.where(z < -30, z, _less(-np.exp(z)))


#: log density, log survival, log distribution function, quantile, mean
LAWS = {
    "Normal": (
        lambda z: -z * z / 2 - 0.5 * np.log(2 * np.pi),
        lambda z: log_ndtr(-z),
        log_ndtr,
        ndtri,
        0.0,
    ),
    "Logistic": (
        lambda z: -np.abs(z) - 2 * np.log1p(np.exp(-np.abs(z))),
        lambda z: -np.logaddexp(0, z),
        lambda z: -np.logaddexp(0, -z),
        lambda p: np.log(p / (1 - p)),
        0.0,
    ),
    "Gumbel": (
        lambda z: z - np.exp(z),
        lambda z: -np.exp(z),
        _log_f_gumbel,
        lambda p: np.log(-np.log1p(-p)),
        -EULER,
    ),
    "GumbelLEV": (
        lambda z: -z - np.exp(-z),
        lambda z: _log_f_gumbel(-z),
        lambda z: -np.exp(-z),
        lambda p: -np.log(-np.log(p)),
        EULER,
    ),
}


def sample(s):
    """The name, the lives, the entry (exit) times, whether they are exits,
    and the level of sample ``s``."""
    name = NAMES[s % 7]
    r = np.random.default_rng([s, 2140])
    # (the draws of a sweep with one group, for the side and the level)
    n = int(r.choice([6, 10, 20, 40, 80]))
    r.choice([1, 1, 1e-4, 1e5])
    exits = bool(r.random() < 0.35)
    if r.random() < 0.5:
        r.exponential(1, n)
    else:
        r.normal(r.uniform(0, 2), 1, n)
    r.choice([0, 1])
    r.exponential(0.5, n)
    r.random()
    r.random(n)
    r.random()
    level = float(r.choice([0.5, 0.2, 0.05, 0.01]))

    r = np.random.default_rng([s, 2541])
    n = int(r.choice([4, 8, 16]))
    far = float(r.choice([5, 30, 200, 2000]))
    start = np.r_[np.zeros(n), np.full(n, far)]
    lives = r.exponential(1, 2 * n)
    y = start + lives * np.where(start > 0, float(r.choice([0.3, 1, 3])), 1)
    if exits:
        y, start = -y, -start
    x, t = y, start
    if name in OF_LOG:
        x = np.exp(np.clip(y, -60, 60))
        t = np.exp(np.clip(start, -60, 60))
    kept = x != t
    return name, x[kept], t[kept], exits, level


def check(s):
    """What is wrong with the ends of sample ``s``: ``None`` where the level
    does not allow the exponential law."""
    name, x, t, exits, level = sample(s)
    log = name in OF_LOG
    f, S, F, quantile, mean = LAWS[OF_LOG.get(name, name)]
    y, start = (np.log(x), np.log(t)) if log else (x, t)
    wide = float(np.ptp(y))
    jacobian = float(np.sum(np.log(x))) if log else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = getattr(sp, name).fit(x, **{"tr" if exits else "tl": t})
        except ValueError:
            return None
    past = float(np.sum(np.abs(y - start)))
    limit = x.size * (1 - np.log(x.size / past)) + jacobian
    best = min(limit, float(model.neg_ll()))
    crit = chi2.ppf(1 - level, 1)
    if not 2 * (limit - best) < 0.999 * crit:
        return None

    def over(place, spread):
        """The deviance less the critical value."""
        z, z0 = (y - place) / spread, (start - place) / spread
        window = (F if exits else S)(z0)
        nll = jacobian - np.sum(f(z) - np.log(spread) - window)
        return 2 * (nll - best) - crit if np.isfinite(nll) else 1e300

    def least(value, factor):
        """... at its least where place + factor * spread is ``value``."""

        def on_line(u):
            return over(value - factor * np.exp(u), np.exp(u))

        at = np.linspace(np.log(wide) - 14, np.log(wide) + 14, 1200)
        found = np.array([on_line(u) for u in at])
        out = float(np.min(found))
        for j in np.argsort(found)[:3]:
            ends = at[max(j - 1, 0)], at[min(j + 1, at.size - 1)]
            low = minimize_scalar(
                on_line,
                bounds=ends,
                method="bounded",
                options={"xatol": 1e-11},
            )
            out = min(out, float(low.fun))
        return out

    # (a law's place at a survival, with the digits of a small one)
    from_survival = {
        "Normal": lambda q: -ndtri(q),
        "Logistic": lambda q: np.log1p(-q) - np.log(q),
        "Gumbel": lambda q: np.log(-np.log(q)),
        "GumbelLEV": lambda q: -np.log(-np.log1p(-q)),
    }[OF_LOG.get(name, name)]
    how = {"method": "lr", "alpha_ci": level}
    when = float(np.quantile(x, 0.6))
    asked = {
        "quantile 0.3": lambda: model.quantile_cb([0.3], **how),
        "quantile 0.99": lambda: model.quantile_cb([0.99], **how),
        "survival": lambda: model.cb([when], on="sf", **how),
    }
    if not log:
        asked["mean"] = lambda: model.mean_cb(**how)
    out = []
    for what, bounds in asked.items():
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            given = np.ravel(bounds())
        for side, end in enumerate(given):
            is_open = not np.isfinite(end) or (log and end < 1e-300)
            if what == "survival":
                is_open = end < 1e-300 or end == 1.0
            wrong = ""
            if side == int(exits):
                wrong = "" if is_open else "has no end"
            else:
                # (where doubles run out, by a value short of there: one that
                # is within the ends has to be allowed, one beyond them not)
                inside, factor = end, 0.0
                if what == "survival":
                    inside = min(max(end, 1e-300), 1 - 1e-9)
                    value = np.log(when) if log else when
                    factor = from_survival(inside)
                else:
                    if log:
                        inside = max(end, 1e-300)
                    value = np.log(inside) if log else inside
                    factor = mean
                    if what != "mean":
                        factor = float(quantile(float(what.split()[1])))
                if not np.isfinite(value):
                    wrong = "is open"
                else:
                    gap = least(value, factor)
                    beyond = inside < end if side == 0 else inside > end
                    fits = gap > -1e-3 if beyond else gap < 1e-3
                    # (a lower end past the largest double is given as that)
                    if side == 0 and end > (1 - 1e-9) * np.finfo(float).max:
                        fits, inside = gap > -1e-3, np.nan
                    if not (abs(gap) < 1e-3 if inside == end else fits):
                        wrong = f"deviance less critical value {gap:.3g}"
            if wrong:
                quiet = "" if said else ", no warning"
                name_of = ("lower", "upper")[side]
                out.append(f"{what} {name_of} {end:.7g}: {wrong}{quiet}")
    return out


if __name__ == "__main__":
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 160
    np.seterr(all="ignore")
    looked = bad = 0
    for s in range(first, last):
        found = check(s)
        if found is None:
            continue
        looked += 1
        bad += bool(found)
        for line in found:
            print(s, sample(s)[0], line, flush=True)
    print(f"{looked} samples allow the law; {bad} have a wrong end")
