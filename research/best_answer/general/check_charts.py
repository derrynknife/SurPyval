"""``python check_charts.py CASE FIRST LAST``: each chart's formula against the
likelihood of ``check_cases.py`` at random points of the region searched, and the
ceilings for what is outside against it at random points out there. A formula
that is wrong in a chart without the fit would not show in ``check_cases.py``.
"""

import sys
import warnings

import cases
import check_cases
import numpy as np

from surpyval.utils import box_proof as bp

warnings.simplefilter("ignore")


def natural(case, name, p, data):
    """The model's parameters at a chart's point."""
    if case == "kijima":
        x, first, gap, s, N, _ = data
        q = {"near": p[0], "far": np.exp(p[0])}.get(name)
        if q is None:
            q = 1 / p[0]
        beta = np.exp(p[1])
        v = q * s
        each = beta * np.log1p(gap / np.where(first, 1.0, v))
        S = np.where(first, gap**beta, v**beta * np.expm1(each))
        return q, (np.sum(S) / N) ** (1 / beta), beta
    x, logs, D = data
    beta = np.exp(p[1])
    if name == "near":
        theta, kappa = p[2], p[0]
    else:
        theta = 1 / p[2]
        k = p[0] if name == "middle" else -np.log(p[0])
        kappa = k - np.log(theta)
    unit = np.exp(logs)
    lam = D * np.exp(kappa) / np.sum((x / unit) ** beta)
    return unit * lam ** (-1 / beta), beta, theta


def main(case, first, last):
    worst, above, outside, points = 0.0, -np.inf, -np.inf, 0
    seen = {}
    old = cases._joined

    def joined(at, low, high, top, pieces, out, level):
        seen["pieces"], seen["outside"] = pieces, out
        return old(at, low, high, top, pieces, out, level)

    cases._joined = joined
    for seed in range(first, last):
        rng = np.random.default_rng([{"kijima": 2}.get(case, 3), seed])
        prove, own, fit, far = getattr(check_cases, case)(rng)
        seen.clear()
        found = prove()
        if found["status"] != "proven":
            continue
        cell = dict(
            zip(
                fit.__code__.co_freevars,
                [c.cell_contents for c in fit.__closure__],
            )
        )
        x, c = cell["x"], cell["c"]
        if case == "kijima":
            i = cell["item"]
            start = np.r_[True, i[1:] != i[:-1]]
            s = np.where(start, 0.0, np.r_[0.0, x[:-1]])
            data = x, start, x - s, s, np.sum(c == 0), None
            shift = 0.0
        else:
            data = x, np.mean(np.log(x[c == 0])), np.sum(c == 0)
        # The charts leave out a constant: the log of the unit, once a failure
        for terms, lo, hi, _ in seen["pieces"]:
            name = terms.__name__
            p = rng.uniform(lo, hi, (60, len(lo)))
            value = bp.evaluate(terms, p, p).value
            mine = np.array([own(natural(case, name, q, data)) for q in p])
            if name == "near":
                shift = np.nanmedian(mine - value.mid)
            keep = np.isfinite(mine) & (np.abs(mine) < 1e6)
            off = (mine - shift - value.hi)[keep]
            size = 1 + np.abs(mine[keep])
            points += keep.sum()
            if off.size:
                above = max(above, float(np.max(off / size)))
            if name not in ("loose", "end") or case == "frailty":
                under = (value.lo - mine + shift)[keep] / size
                if under.size:
                    worst = max(worst, float(np.max(under)))
        # Outside: the shape below and above the region, the rest anything
        b0, b1 = found["region"][:2]
        for _ in range(400):
            q = list(far())
            k = 2 if case == "kijima" else 1
            up = rng.uniform() < 0.5
            q[k] = (
                b1 * np.exp(rng.exponential(0.3))
                if up
                else b0 * (rng.uniform(0.2, 1))
            )
            if case == "kijima":
                q = natural(case, "near", (q[0], np.log(q[k])), data)
            with np.errstate(all="ignore"):
                value = own(q)
            if np.isfinite(value):
                outside = max(outside, value - shift - seen["outside"])
    print(case, "points", points)
    print("most a value is above its chart's range (share):", above)
    print("most a value is below it, where it is no ceiling:", worst)
    print("highest outside, less the ceiling for it:", outside)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
