"""Triangles far out, where a slope can lose its digits (the second reader's finding): intervals and every other row with |z| from 5 to 700.

Each triangle's ceiling against own.py in 400 digits at its middle, at its corners with b > 0 and at random points of it; and C's slopes against mpmath's. Seeds 20000 on.
"BELOW" is a ceiling below a value. The old slope (share_proof.py at 888ec75f to f44770cb) gave 28 in 2,043 points."""
import collections, sys
import mpmath as mp
import numpy as np
import surpyval.univariate.parametric.fitters.share_proof as sp
import own
from check_ceilings import packed
def slopes(law, rows, a, b, zeros):
    """C's slopes in 400 digits (zeros False only)."""
    with mp.workdps(400):
        a, b = mp.mpf(a), mp.mpf(b); ga = gb = mp.mpf(0)
        for k, y, y2, n in rows:
            y, y2 = mp.mpf(y), mp.mpf(y2); z = a + b * y
            if k == "exact": r = {"normal": -z, "logistic": -mp.tanh(z / 2), "smallest": 1 - mp.exp(z), "largest": mp.exp(-z) - 1}[law]; ga += n * r; gb += n * (r * y + 1 / b)
            elif k == "by": h = own.mpdf(law, z) / own.mcdf(law, z); ga += n * h; gb += n * h * y
            elif k == "int":
                w = a + b * y2; m = own.mcdf(law, w) - own.mcdf(law, z) if z + w < 0 else own.msf(law, z) - own.msf(law, w)
                if m == 0: return None
                p, q = own.mpdf(law, z) / m, own.mpdf(law, w) / m; ga += n * (q - p); gb += n * (q * y2 - p * y)
        return ga, gb
def main(first, count):
    worst = np.inf; pts = below = 0; bad = 0; off = 0.
    for seed in range(first, first + count):
        rng = np.random.default_rng(seed); law = own.LAWS[seed % 4]; zeros = bool(seed // 4 % 2); rows = own.draw(rng, zeros=zeros, kinds=("run", "by", "int", "int")); R = packed(law, rows, zeros); sign = -1 if zeros else 1
        if not (R.never.size or R.sure): continue
        with np.errstate(all="ignore"):
            far = np.exp(rng.uniform(np.log(5), np.log(700 if law in ("normal", "logistic") else 60), 8)) * rng.choice([-1, 1], 8); b = np.exp(rng.uniform(-1, 4, 8)); c = np.stack([far - b * rng.uniform(-1.5, 1.5, 8), b], 1)
            T = c[:, None] + 10 ** rng.uniform(-3, .5, 8)[:, None, None] * rng.normal(0, 1, (8, 3, 2)) * np.array([1., 1.]); T[:, :, 1] = np.maximum(T[:, :, 1], 0)
            top = sp._ceilings(R, T, np.stack([R.log_cdf(T[:, i]) for i in range(3)], 1)); g, room = R.failures_and_sizes(T.mean(1))[1::2]
            for k in range(8):
                if not zeros and np.all(np.isfinite(g[k])):
                    s = slopes(law, rows, *T[k].mean(0), zeros)
                    if s is not None: e = max(abs(float((mp.mpf(float(u)) - v) / mp.mpf(float(w)))) if w else 0. for u, v, w in zip(g[k], s, room[k])); off = max(off, e); bad += e > sp._ROUNDING
                if not np.isfinite(top.highest[k]): continue
                for w in (np.ones(3) / 3, [1, 0, 0], [0, 1, 0], [0, 0, 1], rng.dirichlet([.5] * 3)):
                    t = np.asarray(w) @ T[k]
                    if not t[1] > 0: continue
                    v = own.exactly(law, rows, sign * t[0], t[1], np.exp(top.phi[k]) if top.phi[k] < 0 else 1, zeros, 400)
                    if v == -mp.inf: continue
                    pts += 1; gap = float((mp.mpf(float(top.highest[k])) - v) / (1 + abs(v))); worst = min(worst, gap); below += gap < 0
                    if gap < 0 and below < 4: print("BELOW", seed, k, law, zeros, gap)
    print("seeds %d to %d: %d points, %d below, least margin %.2g of the value; slopes off by more than the 1e-12 of their terms allowed for: %d, the most %.2g" % (first, first + count - 1, pts, below, worst, bad, off))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
