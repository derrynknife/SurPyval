"""Random triangles against random points in them (limited.md, 4b), and random boxes next to random fits (4c).

The package's _ceilings and _around against own.py in 60 digits. Any sign of a ceiling below a value is reported. Seeds 1000 to 1000 + N - 1."""
import sys
import numpy as np
import surpyval.univariate.parametric.fitters.share_proof as sp
import own
def packed(law, rows, zeros):
    """The rows as the package's proof takes them."""
    F = sp._LAWS[law]; M = sp._LAWS[F.mirror]; g = {k: [np.array([r[i] for r in rows if r[0] == k], float) for i in (1, 2, 3)] for k in ("exact", "run", "by", "int", "zero")}
    none = np.zeros(0); e, r, b, i, z = (g[k] for k in ("exact", "run", "by", "int", "zero"))
    if not zeros: return sp._Rows(F, M, e[0], e[2], b[0], b[2], none, none, i[0], i[1], i[2], r[0], r[2], 0., np.eye(2))
    return sp._Rows(M, F, -e[0], e[2], -r[0], r[2], none, none, -i[1], -i[0], i[2], -b[0], b[2], float(z[2].sum()), np.eye(2))
def main(first, count):
    worst = nearest = np.inf; points = boxes = inside = none = 0
    for seed in range(first, first + count):
        rng = np.random.default_rng(seed); law = own.LAWS[seed % 4]; zeros = bool(seed // 4 % 2); rows = own.draw(rng, zeros=zeros); R = packed(law, rows, zeros); sign = -1 if zeros else 1
        if not (R.never.size or R.sure): continue
        with np.errstate(all="ignore"):
            c = np.stack([rng.normal(0, 1.5, 12), np.exp(rng.normal(.3, .9, 12))], 1); size = 10 ** rng.uniform(-3, .7, 12)
            T = c[:, None] + size[:, None, None] * rng.normal(0, 1, (12, 3, 2)); T[:, :, 1] = np.maximum(T[:, :, 1], 0)
            G = np.stack([R.log_cdf(T[:, i]) for i in range(3)], 1); top = sp._ceilings(R, T, G)
            for k in range(12):
                for _ in range(3):
                    w = rng.dirichlet([.5, .5, .5]); t = w @ T[k]; phi = top.phi[k] * rng.choice([1, rng.uniform(.8, 1.2), rng.uniform(0, 3)]) if rng.random() < .8 else -rng.exponential(.5)
                    if not (t[1] > 0 and np.isfinite(top.highest[k]) and phi <= 0): continue
                    v = own.exactly(law, rows, sign * t[0], t[1], np.exp(phi) if phi < 0 else 1, zeros); points += 1
                    if not np.isfinite(float(v)): continue
                    gap = float(top.highest[k] - v) / (1 + abs(float(v)))
                    worst = min(worst, gap)
                    if gap < -1e-11: print("BELOW", seed, k, gap)
            peak = sp._climbed(R, np.array([0., 1.]))
            near = sp._around(R, peak) if peak is not None else None
            if near is None: none += 1; continue
            boxes += 1; best = own.exactly(law, rows, sign * peak.t[0], peak.t[1], np.exp(peak.phi), zeros)
            if abs(float(best - peak.value)) > 1e-10 * (1 + abs(peak.value)): print("VALUE", seed, float(best - peak.value))
            for _ in range(6):
                t = peak.t + np.linalg.inv(near.units) @ (rng.uniform(-1, 1, 2) * near.radius * rng.choice([1, .1])); phi = min(0., sp._Rows.best_share(R, R.log_cdf(t[None]), R.failed)[0] * rng.choice([1, 1, rng.uniform(.5, 1.5)]))
                v = own.exactly(law, rows, sign * t[0], t[1], np.exp(phi), zeros); inside += 1
                nearest = min(nearest, float(best + near.short_by - v))
                if v > best + near.short_by + 1e-12: print("ABOVE IN THE BOX", seed, float(v - best))
    print("seeds %d to %d: %d points in triangles, least (ceiling - value) as a share of the value %.2g; %d boxes (%d fits without one), %d points, least margin %.2g" % (first, first + count - 1, points, worst, boxes, none, inside, nearest))
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
