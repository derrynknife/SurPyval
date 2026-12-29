"""Both ends of a likelihood-ratio bound by Newton (Venzon and Moolgavkar) on
the package's own likelihood, numpy only: nodes written down, slopes by autograd
with the nodes held, second slopes by central differences of the slopes.
Against today's ``param_cb``. In the reported parameters, so for fits off the
edges."""

import sys
import time
import warnings

import autograd
import numpy as np
from scipy.stats import chi2

from in_package import fits, written_down
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint.joint_model import internal_theta

CRIT = chi2.ppf(0.95, 1)


class Likelihood:
    def __init__(self, model):
        self.arrays, self.refs = model._fit_data.arrays, model._refs
        self.est = np.nan_to_num(np.asarray(model.params, float))
        self.lik, mask = model._model_at(self.est)
        self.own = np.flatnonzero(mask)
        cov = model.covariance()[np.ix_(self.own, self.own)]
        self.cov, self.se = cov, np.sqrt(np.diag(cov))
        self.slopes = 0

    def inside(self, p):
        return internal_theta(p, self.lik.layout, self.refs)

    def value_slope(self, p):
        self.slopes += 1
        theta = lk.numeric_theta(self.inside(p))
        nodes = tuple(lk.nodes_at(theta, self.at, self.arrays, written_down(theta, self.at, self.arrays)))
        f, vjp = None, None
        f = []

        def value(o):
            out = lk.neg_ll_at(self.inside(o), self.at, self.arrays, nodes)
            f.append(out)
            return out

        g = autograd.grad(value)(p)
        return float(lk.getval(f[-1])), g

    def full(self, p):
        theta = lk.numeric_theta(self.inside(p))
        self.at, _, self.placed = lk.settled_nodes(theta, self.lik, self.arrays, (None, None), far=True)
        f, g = self.value_slope(p)
        H = np.empty((p.size, p.size))
        for j in range(p.size):
            h = 1e-4 * self.se[j]
            up, down = p.copy(), p.copy()
            up[j] += h
            down[j] -= h
            H[j] = (self.value_slope(up)[1] - self.value_slope(down)[1]) / (2 * h)
        return f, g, (H + H.T) / 2


def end(L, j, side, f_hat):
    p0 = L.est[L.own]
    p = p0 + side * np.sqrt(CRIT / L.cov[j, j]) * L.cov[:, j]
    o = np.arange(p.size) != j
    for n in range(1, 30):
        f, g, H = L.full(p)
        c0 = f - f_hat - CRIT / 2
        if abs(c0) < 1e-8 and np.max(np.abs(g[o] * L.se[o])) < 1e-6:
            break
        A = np.linalg.solve(H[np.ix_(o, o)], np.column_stack([g[o], H[o, j]]))
        c2 = 0.5 * (H[j, j] - H[o, j] @ A[:, 1])
        c1 = g[j] - g[o] @ A[:, 1]
        c0 -= 0.5 * g[o] @ A[:, 0]
        disc = c1 * c1 - 4 * c2 * c0
        v = -c0 / c1
        if disc >= 0 and c2 != 0:
            r = (-c1 + np.array([1, -1]) * np.sqrt(disc)) / (2 * c2)
            v = r[np.argmin(np.abs(r))]
        step = np.zeros(p.size)
        step[j], step[o] = v, -A[:, 0] - A[:, 1] * v
        p = p + step * min(1.0, 2.0 / np.max(np.abs(step / L.se)))
    return p[j], n


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for name, fitter, data in fits():
        if name not in sys.argv[1].split(","):
            continue
        m = fitter.fit(**data)
        names = m.parameter_names
        k = [i for i, p in enumerate(names) if "effect" in p][0]
        t0 = time.time()
        with np.errstate(all="ignore"):
            L = Likelihood(m)
            j = int(np.flatnonzero(L.own == k)[0])
            try:
                f_hat = L.full(L.est[L.own])[0]
                out = [end(L, j, s, f_hat) for s in (-1, 1)]
            except Exception as e:
                print(name, "FAILED", type(e).__name__, str(e)[:100], flush=True)
                continue
        t = time.time() - t0
        print(f"{name:12} {names[k]}: {[float(v) for v, _ in out]}, {[n for _, n in out]} evaluations, {L.slopes} slopes, {t:.1f} s", flush=True)
        t0 = time.time()
        b = m.param_cb(names[k], method="lr")
        print(f"{'':12} today {b}, {time.time()-t0:.0f} s; apart {np.abs(b-[v for v,_ in out]).max():.0e}", flush=True)
