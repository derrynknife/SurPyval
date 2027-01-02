"""Two peaks in the families the cover does not take: searches from 14 places
on small random data, and those that end at different values.

    python find_peaks.py MODEL ENDS FIRST LAST     (ENDS: 1 for tr as well)
"""

import numpy as np, surpyval as sp, warnings, sys, time
from scipy.optimize import minimize
from autograd import grad, hessian

warnings.simplefilter("ignore")
np.seterr(all="ignore")


def to(bounds, q):
    import autograd.numpy as anp

    return [
        anp.exp(v) if b == "+" else 1 / (1 + anp.exp(-v)) if b == "p" else v
        for v, b in zip(q, bounds)
    ]


def peaks(m, kinds, starts, seed):
    D = m.data
    f = lambda q: m.model.neg_ll(D, *to(kinds, q))
    g = grad(f)
    rng = np.random.default_rng(seed)
    p = np.array(m.params, float)
    q0 = np.array(
        [
            np.log(v) if k == "+" else np.log(v / (1 - v)) if k == "p" else v
            for v, k in zip(p, kinds)
        ]
    )
    found = []
    for i in range(starts):
        q = q0 + rng.normal(size=q0.size) * rng.choice([0.5, 1.5, 3]) * (i > 0)
        try:
            r = minimize(
                lambda q: (lambda v: v if np.isfinite(v) else 1e10)(f(q)),
                q,
                jac=lambda q: np.nan_to_num(g(q)),
                method="BFGS",
                options=dict(gtol=1e-7, maxiter=400),
            )
        except Exception:
            continue
        if (
            not np.isfinite(r.fun)
            or np.abs(g(r.x)).max() > 1e-4
            or np.abs(r.x).max() > 12
        ):
            continue
        try:
            e = np.linalg.eigvalsh(hessian(f)(r.x))
        except Exception:
            continue
        if e[0] < 1e-3:
            continue
        if not any(abs(r.fun - v) < 1e-4 for v, _ in found):
            found.append((float(r.fun), r.x))
    return sorted(found, key=lambda t: t[0])


def data(seed, n, ends):
    rng = np.random.default_rng([seed, 9])
    Z = np.round(rng.normal(size=(n, 1)), 1)
    x = np.round(10 * np.exp(0.4 * Z[:, 0] + 0.5 * rng.normal(size=n)), 1)
    tl = np.where(
        rng.random(n) < 0.7, np.round(x * rng.uniform(0.3, 0.9, n), 1), -np.inf
    )
    tr = (
        np.where(
            rng.random(n) < 0.6,
            np.round(x * rng.uniform(1.1, 3, n), 1),
            np.inf,
        )
        if ends
        else np.full(n, np.inf)
    )
    c = np.where(rng.random(n) < 0.35, 1, 0)
    return x, Z, c, tl, tr


if __name__ == "__main__":
    name = sys.argv[1]
    ends = sys.argv[2] == "1"
    f = eval("sp." + name)
    t0 = time.time()
    k = tot = 0
    for seed in range(int(sys.argv[3]), int(sys.argv[4])):
        if time.time() - t0 > 105:
            break
        x, Z, c, tl, tr = data(seed, [8, 12][seed % 2], ends)
        try:
            m = f.fit(x, Z=Z, c=c, tl=tl, tr=tr)
        except Exception as e:
            continue
        kinds = [
            (
                "p"
                if q in ("p", "f0", "cure", "pi")
                else "+" if i < m.k_dist and q not in ("mu",) else "r"
            )
            for i, q in enumerate(m.parameter_names)
        ]
        try:
            P = peaks(m, kinds, 14, seed)
        except Exception as e:
            print(seed, "err", e)
            continue
        tot += 1
        if len(P) > 1:
            k += 1
            print(
                name,
                ends,
                "seed",
                seed,
                m.parameter_names,
                "fit",
                round(m.neg_ll(), 4),
                [
                    (
                        round(v, 4),
                        np.round([float(z) for z in to(kinds, q)], 3).tolist(),
                    )
                    for v, q in P[:3]
                ],
                flush=True,
            )
    print(name, ends, "two peaks in", k, "of", tot, flush=True)
