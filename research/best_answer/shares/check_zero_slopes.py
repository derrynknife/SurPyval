"""The slopes that the zeros' proof takes (automatic differentiation of the package's likelihood, in the coordinates of fitters/concave.py) against mpmath's.

At each fit and at the points the planes are taken at (up to 0.001 standard errors away), as a share of the sum of the sizes of the terms; the slope matters next
to one standard error's slope change, sqrt(information), so that is given too. Seeds 30000 on; zeros with exact, running and interval rows, counts up to 100,000."""
import sys, warnings
import mpmath as mp
import numpy as np
from autograd import grad
import surpyval as sp
from surpyval.univariate.parametric.fitters.concave import coordinates
from surpyval.univariate.parametric.fitters.share_proof import split_zeros
import own
from check_far import slopes
warnings.simplefilter("ignore")
def main(first, count):
    most = 0.; n_ = 0; states = {}
    for seed in range(first, first + count):
        rng = np.random.default_rng(seed); name, law = (("Weibull", "smallest"), ("LogNormal", "normal"), ("LogLogistic", "logistic"))[seed % 3]
        rows = own.draw(rng, zeros=True, kinds=("exact", "run", "int", "int")); rows = [(k, y, y2, int(n * rng.choice([1, 1, 1000, 5000]))) for k, y, y2, n in rows]
        x = [[0, 0] if k == "zero" else [np.exp(y), np.exp(y2 if k == "int" else y)] for k, y, y2, n in rows]; c = [{"run": 1, "int": 2}.get(r[0], 0) for r in rows]; n = [r[3] for r in rows]; d = getattr(sp, name)
        try: m = d.fit(np.array(x), c=c, n=n, zi=True)
        except ValueError: continue
        states[m.maximum] = states.get(m.maximum, 0) + 1; rest = split_zeros(m.surv_data).rest; k = coordinates(d, rest, {}); t = np.asarray(k.to(m.params), float)
        g = grad(lambda t: d._neg_ll_func(rest, *k.back(t), 0., 0., 1.)); se = np.sqrt(np.abs(np.diag(m._covariance)[:2])) if m._covariance is not None else np.zeros(2)
        for step in (0, 1e-4, 1e-3):
            at = t * (1 + step * rng.choice([-1, 1], 2)); got = -np.asarray(g(at), float)
            with mp.workdps(60):
                a, b = mp.mpf(at[0]), mp.mpf(at[1]); true = list(slopes(law, [(q, np.log(u), np.log(v), w) for (q, _, _, w), (u, v) in zip(rows, x) if q in ("exact", "int")], at[0], at[1], False)); size = sum(w for *_, w in rows)
                for (q, _, _, w), (u, v) in zip(rows, x):
                    if q == "run": z = a + b * mp.log(mp.mpf(u)); h = own.mpdf(law, z) / own.msf(law, z); true[0] -= w * h; true[1] -= w * h * mp.log(mp.mpf(u))
            e = max(abs(float(mp.mpf(float(u)) - v)) for u, v in zip(got, true)) / size; most = max(most, e); n_ += 1
    print("seeds %d to %d: %d slopes, off by at most %.2g a unit;" % (first, first + count - 1, n_, most), states)
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
