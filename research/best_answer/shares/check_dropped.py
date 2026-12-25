"""Every triangle (or segment) that a proof drops as settled, without a ceiling: is it?

The second reader found that a running unit with G = 1 in floating point gave odds of minus infinity, and that triangles were dropped that held a higher peak.
A search for a higher member seldom sees it, so this looks at what was dropped: outside the box around the fit, the odds of the running units at p = 1 have to sum to no
more than the failures at every corner, worked out here from S (never from the package). And points of what was dropped are held against the fit, at
their best share. Few failures, up to 100,000 running units, ages spread over a factor of 20 or more; package fits. Seeds 50000 on."""
import collections, sys, warnings
import numpy as np
import surpyval as sp
import surpyval.univariate.parametric.fitters.share_proof as proof
import own
warnings.simplefilter("ignore"); np.seterr(all="ignore")
FAM = [("Weibull", "smallest"), ("Rayleigh", "smallest"), ("Gumbel", "smallest"), ("Exponential", "smallest"), ("LogNormal", "normal"), ("LogLogistic", "logistic"), ("GumbelLEV", "largest"), ("Logistic", "logistic")]
def best(law, rows, a, b):
    lo, hi = np.full(len(a), -60.), np.full(len(a), 60.); f = lambda u: own.value(law, rows, a, b, 1 / (1 + np.exp(-u)), False)
    for _ in range(90): m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3; up = f(m1) < f(m2); lo, hi = np.where(up, m1, lo), np.where(up, hi, m2)
    v = np.stack([f((lo + hi) / 2), own.value(law, rows, a, b, np.ones(len(a)), False)]); return np.max(np.where(np.isfinite(v), v, -np.inf), 0)
def main(first, count):
    n_ = collections.Counter(); most = -np.inf; holds, cover = proof._Neighbourhood.holds, proof._cover
    for seed in range(first, first + count):
        rng = np.random.default_rng(seed); name, law = FAM[seed % 8]; m = int(rng.integers(4, 8)); x = np.round(np.exp(rng.normal(1.3, .9, m)), 2) + .01
        c = np.r_[0, 0, 1, rng.choice([-1, 0, 1, 1], m - 3)]; n = np.where(c == 1, np.exp(rng.uniform(0, np.log(1e5), m)).astype(int), rng.integers(1, 6, m)); kept, tops = [], []
        def watched(self, rows, corners, log_G): out = holds(self, rows, corners, log_G); kept.append((rows, self, corners[out])); return out
        def covered(rows, peak, near): r = cover(rows, peak, near); tops.append((len(kept), peak, r.done)); return r
        proof._Neighbourhood.holds, proof._cover = watched, covered
        try: fit = getattr(sp, name).fit(x, c=c, n=n, lfp=True)
        except ValueError: n_["refused"] += 1; continue
        finally: proof._Neighbourhood.holds, proof._cover = holds, cover
        n_[fit.maximum] += 1; at = 0; hit = False
        for end, peak, done in tops:
            for R, near, T in kept[at:end]:
                if not len(T): continue
                box = np.all(np.abs((T - near.at) @ near.units.T) <= near.radius * (1 + 1e-9), axis=(1, 2)); t = T.reshape(-1, 2); z = t[:, :1] + t[:, 1:] * R.never
                odds = (own.cdf(law, z) / own.sf(law, z) @ R.n_never).reshape(len(T), -1); bad = ~box & ~np.all(odds <= R.failed * (1 + 1e-6), axis=1); n_["dropped"] += len(T); n_["wrongly"] += int(bad.sum()); hit |= bad.any()
                rows = [("exact", y, y, w) for y, w in zip(R.exact, R.n_exact)] + [("by", y, y, w) for y, w in zip(R.by, R.n_by)] + [("run", y, y, w) for y, w in zip(R.never, R.n_never)]
                w = rng.dirichlet([.5] * T.shape[1], (min(len(T), 25), 3)); p = np.einsum("kpi,kij->kpj", w, T[np.argsort(~bad)[:25]]).reshape(-1, 2); p = p[p[:, 1] > 0]
                if len(p): over = np.max(best(law, rows, p[:, 0], p[:, 1]) - peak.value); most = max(most, over); n_["points"] += len(p); n_["higher"] += int(over > 1e-6 + 1e-10 * abs(peak.value))
            at = end
        n_["fits with a wrong one"] += hit
    print("seeds %d to %d:" % (first, first + count - 1), dict(n_), "most above the fit %.2g" % most)
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
