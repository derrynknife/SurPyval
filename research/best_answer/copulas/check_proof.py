"""``_proof.prove`` against a search of its own, in 60 digits or more.

Small samples, most of them unlike anything the family would give: values
drawn at random, censoring of every kind, counts, windows on the left. The
search looks at a grid over the family's whole range and then narrows in on
the best few points. A "proven" answer that the search beats by more than the
answer's own ``short_by`` is a contradiction, and is printed.

    python check_proof.py FAMILY SEED COUNT
"""

import sys
import warnings

import mpmath as mp
import numpy as np
from likelihoods import row

import surpyval.multivariate as smv
from surpyval.multivariate.parametric.copula import _proof
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData

warnings.simplefilter("ignore")


class Uniform:
    """A margin that leaves the values as they are."""

    def ff(self, x):
        return np.clip(np.asarray(x, dtype=float), 0, 1)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


def sample(rng, family):
    n = int(rng.integers(2, 13))
    kind = rng.integers(4)
    size = float(rng.choice([0.5, 1.0, 2.0]))
    z = size * rng.normal(size=(n, 2))
    if kind == 1:  # dependent, either way
        r = float(rng.uniform(-0.99, 0.99))
        z[:, 1] = r * z[:, 0] + np.sqrt(1 - r * r) * z[:, 1]
    if kind == 2:  # nearly on the diagonal
        z[:, 1] = z[:, 0] + 0.02 * z[:, 1]
    if kind == 3:  # a cluster and one far off
        z *= 0.2
        z[0] = rng.normal(size=2) * 3
    x = 1 / (1 + np.exp(-1.7 * z))
    share = float(rng.choice([0, 0.3, 0.7]))
    codes = [1, -1, 2] if family != "Gaussian" else [1, -1]
    c = np.where(rng.random((n, 2)) < share, rng.choice(codes, size=(n, 2)), 0)
    if family == "Gaussian":  # (one series at a time)
        c[(c != 0).all(axis=1), 1] = 0
    xl, xr = x.copy(), x.copy()
    wide = c == 2
    xl[wide] = x[wide] * rng.uniform(0.3, 1, wide.sum())
    xr[wide] = x[wide] + (1 - x[wide]) * rng.uniform(0, 0.7, wide.sum())
    w = rng.integers(1, 5, n) if rng.random() < 0.3 else np.ones(n, int)
    t = None
    if rng.random() < 0.2 and family != "Gaussian" and (c != -1).all():
        tl = np.minimum(x, xl).min(axis=0) * rng.uniform(0.2, 0.9, 2)
        t = np.empty((n, 2, 2))
        t[:, :, 0], t[:, :, 1] = tl, np.inf
    return x, c, w, xl, xr, t


def exact(*args):
    """``row`` with as many digits as it takes: at a parameter of 400 a row
    can be 1 less a number within 1e-900 of it."""
    for digits in (60, 250, 1000, 4000, 16000):
        with mp.workdps(digits):
            try:
                value = row(*args)
                with mp.workdps(2 * digits):
                    again = row(*args)
            except (ZeroDivisionError, ValueError):
                continue
            if not isinstance(value, mp.mpf) or not isinstance(again, mp.mpf):
                continue
            if mp.isfinite(again) and abs(value - again) < mp.mpf("1e-25") * (
                1 + abs(again)
            ):
                return again
    raise ArithmeticError(args)


def main(name, seed, count):
    rng = np.random.default_rng(seed)
    turns = (0, 90, 180, 270) if name in ("Clayton", "Gumbel", "Joe") else (0,)
    tally = {"proven": 0, "not proven": 0, "refused": 0, "wrong": 0}
    worst = 0.0
    for case in range(count):
        x, c, w, xl, xr, t = sample(rng, name)
        turn = int(rng.choice(turns))
        base = getattr(smv, name)
        family = base.rotated(turn)
        data = MultivariateSurpyvalData(x, c=c, n=w, xl=xl, xr=xr, t=t)
        m = [Uniform(), Uniform()]
        dims = [family._prepare_dim(m[d], *data.dimension(d)) for d in (0, 1)]

        # The rows as the package has them (its order), turned back
        rows = []
        for i in range(len(data.n)):
            r = []
            for d, flip in ((0, turn in (90, 180)), (1, turn in (180, 270))):
                k = int(dims[d]["c"][i])
                e = (
                    (float(dims[d]["ulo"][i]), float(dims[d]["uhi"][i]))
                    if k == 2
                    else float(dims[d]["u"][i])
                )
                low = float(dims[d]["ul"][i])
                if flip:
                    k = -k if abs(k) == 1 else k
                    e = (
                        (1 - mp.mpf(e[1]), 1 - mp.mpf(e[0]))
                        if k == 2
                        else 1 - mp.mpf(e)
                    )
                    low = 1 - mp.mpf(low)
                r.append((k, e, low, flip))
            rows.append((r, int(data.n[i])))

        def L(theta):
            total = mp.mpf(0)
            for (a, b), n in rows:
                total += n * exact(name, a[0], b[0], a[1], b[1], theta)
                if t is not None:
                    total -= n * exact(
                        name,
                        -1 if a[3] else 1,
                        -1 if b[3] else 1,
                        a[2],
                        b[2],
                        theta,
                    )
            return total

        off = _proof.runs_off(family, dims, data.n)
        lo = {"Clayton": 0, "Gumbel": 1, "Joe": 1}.get(name)
        if name in ("AMH", "Gaussian"):
            s = np.tanh(np.linspace(-6, 6, 61))
            grid = np.r_[-1, s, 1] if name == "AMH" else s
        elif lo is None:
            g = np.geomspace(0.05, 400, 35)
            grid = np.r_[-g[::-1], 0, g]
        else:
            grid = lo + np.r_[0, np.geomspace(1e-3, 400, 55)]
        if off:
            tally["refused"] += 1
            sign = 1.0 if name == "Gaussian" else 1
            if name in ("Frank", "Gaussian") and off.endswith("-"):
                sign = -sign
            far = (
                [sign * (1 - 10.0**-k) for k in (1, 3, 5, 7)]
                if name == "Gaussian"
                else [(lo or 0) + sign * k for k in (1, 10, 100, 1000)]
            )
            f = [L(k) for k in far]
            top = max(L(k) for k in grid)
            # (past 60 digits a chance near 1 is 1: not strict here)
            if not (f[0] <= f[1] <= f[2] <= f[3] and f[3] >= top):
                tally["wrong"] += 1
                print("REFUSED?", name, seed, case, off, [float(k) for k in f])
            continue
        theta, _ = family._search_theta(m, data)
        found = _proof.prove(family, dims, data.n, float(theta[0]))
        if found.short_by is None:
            tally["not proven"] += 1
            print("  not proven:", case, turn, float(theta[0]), len(rows))
            continue
        tally["proven"] += 1
        at = L(found.theta)
        f = [L(k) for k in grid]
        best = max(f)
        for i in sorted(range(len(f)), key=lambda k: -f[k])[:3]:
            a = mp.mpf(grid[max(i - 1, 0)])
            b = mp.mpf(grid[min(i + 1, len(f) - 1)])
            for _ in range(30):
                p, q = a + (b - a) * mp.mpf("0.382"), a + (b - a) * mp.mpf(
                    "0.618"
                )
                fp, fq = L(p), L(q)
                best = max(best, fp, fq)
                a, b = (a, q) if fp > fq else (p, b)
        short = float(best - at)
        worst = max(worst, short)
        if short > found.short_by or found.short_by > 1e-6:
            tally["wrong"] += 1
            print("WRONG", name, seed, case, turn, found, short)
    print(name, seed, tally, "furthest below the search's best: %.2g" % worst)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
