"""Fits that are newly called "no finite maximum" (#2400): do the data have a
best answer, or is the fit an ordinary peak? With a likelihood of my own that
keeps its digits where failures are rare.
python true_peaks.py SEED SETS"""

import sys
import warnings
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr

import surpyval as sp
import surpyval.univariate.regression._fit_skeleton as FS

warnings.simplefilter("ignore")
np.seterr(all="ignore")
hits, plain = [], FS.held_to_a_limit


def kept(verdict, data, fitter, fixed, *more, **kw):
    last.clear()
    out = plain(verdict, data, fitter, fixed, *more, **kw)
    if out.maximum != verdict.maximum:
        hits.append(
            (
                data,
                (lambda L, g: g.limit if g is not None and (L is None or L.log_likelihood < g.limit.log_likelihood) else L)(FS.best_limit(fitter.dist, data), last[0] if last else None),
                last[0] is not None and last[0].coefficients if last else None,
                out.maximum,
                -float(verdict.res.fun),
            )
        )
    return out


FS.held_to_a_limit = kept
last = []
if hasattr(FS, "as_failures_become_rare"):
    asked = FS.as_failures_become_rare

    def rare(*a, **k):
        g = asked(*a, **k)
        last[:] = [g]
        return g

    FS.as_failures_become_rare = rare


def l1me(d):
    return np.where(d < 0.7, np.log(-np.expm1(-d)), np.log1p(-np.exp(-d)))


def chance(kind, a, b, u):
    """log P(a < T <= b); u the rows' own (log scale factor, shape) ..."""
    if kind == "Normal":
        za, zb = (a - u[0]) / u[1], (b - u[0]) / u[1]
        flip = np.where(np.isinf(za), zb < 0, za + zb < 0)
        lo, hi = np.where(flip, -zb, za), np.where(flip, -za, zb)
        up, dn = log_ndtr(-lo), log_ndtr(-hi)
        return up + l1me(up - dn)
    q, beta, odds = u
    a = np.maximum(a, 0.0)
    A, B = np.exp(q) * a**beta, np.exp(q) * b**beta
    # B - A by its own digits
    gap = (
        q
        + beta * np.log(b)
        + np.where(a > 0, l1me(beta * np.log(b / np.maximum(a, 1e-300))), 0.0)
    )
    if kind == "PH":
        return np.where(np.isinf(b), -A, -A + l1me(np.exp(gap)) if True else 0)
    if kind == "LL":
        up = np.where(np.isinf(b), 0.0, gap - np.log1p(B))
        return up - np.log1p(A)
    # odds of a Weibull: F / S = odds (e^H - 1)
    Ea, Eb = np.exp(odds) * np.expm1(A), np.exp(odds) * np.expm1(B)
    num = odds + A + np.where(gap < -36, gap, np.log(np.expm1(np.exp(gap))))
    return np.where(
        np.isinf(b), -np.log1p(Ea), num - np.log1p(Ea) - np.log1p(Eb)
    )


def density(kind, x, u):
    if kind == "Normal":
        z = (x - u[0]) / u[1]
        return -z * z / 2 - np.log(u[1]) - 0.5 * np.log(2 * np.pi)
    q, beta, odds = u
    H = np.exp(q) * x**beta
    h = q + np.log(beta) + (beta - 1) * np.log(x)
    if kind == "PH":
        return h - H
    if kind == "LL":
        return h - 2 * np.log1p(H)
    return odds + H + h - 2 * np.log1p(np.exp(odds) * np.expm1(H))


def likelihood(name, d):
    kind = {
        "WeibullPH": "PH",
        "WeibullAFT": "PH",
        "AFT:LogLogistic": "LL",
        "PO:LogLogistic": "LL",
        "PO:Weibull": "odds",
        "AFT:Normal": "Normal",
    }[name]
    X = d.x if d.x.ndim == 2 else np.column_stack([d.x, d.x])
    z = d.Z.ravel() / d.Z.std()
    n, c, (tl, tr) = d._likelihood_counts(), d.c, d.t.T
    lo = np.where(c == -1, tl, X[:, 0])
    hi = np.where(c == 1, tr, X[:, 1])
    lo0, tl0 = lo, tl

    def f(p):
        if kind == "Normal":
            s = np.exp(p[2] * z)
            u = (p[0] * s, np.exp(p[1]) * s)
        elif kind == "odds":
            u = (p[0], np.exp(p[1]), p[2] * z)
        else:
            u = (p[0] + p[2] * z, np.exp(p[1]), 0.0)
        row = np.where(
            c == 0,
            density(kind, X[:, 0], u),
            chance(kind, lo0, np.where(hi > lo0, hi, lo0 + 1), u),
        )
        w = np.where(
            np.isfinite(tl0) | np.isfinite(tr), chance(kind, tl0, tr, u), 0.0
        )
        v = float(np.sum(n * (row - w)))
        return -v if np.isfinite(v) else 1e10

    return f, X


def peaks(name, d, tries=40):
    """Distinct minima at finite places with a clear curvature."""
    f, X = likelihood(name, d)
    rng = np.random.default_rng(5)
    xs = X[:, 0]
    out = []
    for _ in range(tries):
        b = rng.normal(0.8, 0.8)
        if name == "AFT:Normal":
            p = [
                rng.normal(np.median(xs), 2 * xs.std()),
                np.log(xs.std()) + rng.normal(0, 0.7),
                rng.normal(0, 0.5),
            ]
        else:
            p = [
                -np.exp(b) * np.log(np.median(xs)) + rng.normal(0, 2),
                b,
                rng.normal(0, 2),
            ]
        r = minimize(
            f,
            p,
            method="Nelder-Mead",
            options=dict(maxiter=3000, xatol=1e-8, fatol=1e-11),
        )
        r = minimize(
            f,
            r.x,
            method="Nelder-Mead",
            options=dict(maxiter=3000, xatol=1e-9, fatol=1e-12),
        )
        if not np.isfinite(r.fun) or r.fun > 1e9:
            continue
        h, H = 1e-3, np.zeros((3, 3))
        E = np.eye(3) * h * np.maximum(1, np.abs(r.x) * 0.1)
        for i in range(3):
            for j in range(3):
                H[i, j] = (
                    f(r.x + E[i] + E[j])
                    - f(r.x + E[i] - E[j])
                    - f(r.x - E[i] + E[j])
                    + f(r.x - E[i] - E[j])
                ) / (4 * E[i, i] * E[j, j])
        ok = (
            np.isfinite(H).all()
            and np.linalg.eigvalsh(H)[0] > 1e-4
            and np.abs(r.x).max() < 200
        )
        if not any(
            abs(r.fun - q[0]) < 1e-6 and k == ok
            for q, k in [((a, b_), k_) for a, b_, k_ in out]
        ):
            out.append((float(r.fun), r.x, bool(ok)))
    return sorted(out, key=lambda q: q[0])


def main(seed, sets):
    rng = np.random.default_rng(seed)
    C = Counter()
    kinds = [
        "WeibullPH",
        "AFT:LogLogistic",
        "PO:LogLogistic",
        "PO:Weibull",
        "AFT:Normal",
        "WeibullAFT",
    ]
    for i in range(sets):
        n = int(rng.integers(4, 12))
        z = (
            rng.integers(0, 2, n) * 1.0
            if i % 2
            else rng.normal(size=n).round(1)
        )
        if np.ptp(z) == 0:
            z[0] += 1
        eff = np.exp(rng.choice([0, 0.5]) * (z - z.mean()))
        x = np.round(np.clip(rng.uniform(1, 11, n) * eff, 0.3, 40), 1)
        tr = np.ceil(
            x * 1.0 + rng.choice([0.3, 3.0, 8.0]) * rng.random(n) + 0.05
        )
        tl = np.where(
            rng.random(n) < (0.0 if i % 3 else 0.4), np.floor(x * 0.6), -np.inf
        )
        tr = np.where(rng.random(n) < (0.0 if i % 4 else 0.1), np.inf, tr)
        X, c = np.column_stack([x, x]), np.zeros(n, int)
        if i % 5 == 0:
            c[0], X[0, 1] = 2, (
                (x[0] + tr[0]) / 2 if np.isfinite(tr[0]) else x[0] + 1
            )
        cnt = rng.integers(1, 4, n)
        name = kinds[i % 6]
        a, _, b = name.partition(":")
        f = getattr(sp, a)(getattr(sp, b)) if b else getattr(sp, a)
        hits.clear()
        try:
            m = f.fit(X, Z=z[:, None], c=c, n=cnt, tl=tl, tr=tr)
        except Exception:  # noqa: BLE001
            C["refused"] += 1
            continue
        C["fits"] += 1
        if not hits:
            continue
        d, lim, grp, said, val = hits[0]
        got = peaks(name, d)
        best = -got[0][0] - lim.log_likelihood
        inner = [q for q in got if q[2]]
        above = [q for q in inner if -q[0] > lim.log_likelihood + 1e-6]
        own = [q for q in inner if abs(-q[0] - val) < 1e-5]
        kind = (
            "best answer ABOVE the limit"
            if above and abs(above[0][0] - got[0][0]) < 1e-6
            else (
                "a peak above, but higher still far out"
                if above
                else (
                    "the fit is an ordinary peak below it"
                    if own
                    else (
                        "higher than the limit far out only"
                        if best > 1e-6
                        else "none above, runs off"
                    )
                )
            )
        )
        C[said, name, kind, 'groups' if grp else 'all'] += 1
        if above or own:
            print(
                seed,
                i,
                name,
                said,
                m.maximum,
                "fit - limit",
                round(val - lim.log_likelihood, 6),
                np.round(m.params, 3),
                "|",
                kind,
                "best - limit",
                round(best, 5),
                got[0][1].round(3),
                "inner",
                [
                    (
                        round(-q[0] - lim.log_likelihood, 4),
                        q[1].round(3).tolist(),
                    )
                    for q in inner[:3]
                ],
            )
            print(
                "    x",
                X[:, 0].tolist(),
                "c",
                c.tolist(),
                "to",
                X[:, 1].tolist() if c.any() else "",
                "n",
                cnt.tolist(),
                "tl",
                tl.tolist(),
                "tr",
                tr.tolist(),
                "Z",
                z.tolist(),
                flush=True,
            )
    for k, v in sorted(C.items(), key=str):
        print(seed, v, k)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
