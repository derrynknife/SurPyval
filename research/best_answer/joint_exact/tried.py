"""Three trials of ``reduced.py``: the digits by nodes and strength of the
effect, Newton on many samples, and the concavity in all but the effect and
the spreads. Seeds fixed before the first run."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from reduced import (
    Counted, crude_start, damped, end, neg_ll, rules, simulate, statistics,
)

chi = 3.841458820694124


def truth(zeta, noise):
    return np.r_[1.0, 0.3, np.sqrt(0.25 - 0.02**2 / 0.01), 0.1, 0.02 / 0.1,
                 np.log(noise), np.log(0.01), np.log(2.0), zeta]


def digits():
    print("nodes a side: error of the log-likelihood of 40 items at the truth")
    for zeta in (0.4, 1.0, 3.0):
        for noise in (0.3, 1.0):
            raw = simulate(7, zeta=zeta, noise=noise)
            data, p = statistics(*raw), jnp.array(truth(zeta, noise))
            best = float(neg_ll(p, data, rules(80, 80, 100)))
            err = [float(neg_ll(p, data, rules(k, k, 40))) - best for k in (5, 7, 9, 15, 25)]
            print(zeta, noise, "5, 7, 9, 15, 25:", " ".join(f"{e:+.0e}" for e in err))


def many(count=100):
    for n, zeta in ((40, 0.4), (20, 0.4), (40, 1.0)):
        out, t0 = [], time.time()
        for seed in range(count):
            raw = simulate(1000 + seed, n=n, zeta=zeta)
            c = Counted(statistics(*raw), rules(15, 15))
            p, f, g, H = damped(c, crude_start(*raw))
            ok = np.abs(g).max() < 1e-3 and np.linalg.eigvalsh(H)[0] > 0
            fits, c.n = c.n, 0
            if not ok:
                out.append((fits, 0, False, False))
                continue
            good = []
            for s in (-1, 1):
                try:
                    q, fe, ge = end(c, p, f, H, 8, s)
                except np.linalg.LinAlgError:
                    good.append(False)
                    continue
                good.append(abs(fe - f - chi / 2) < 1e-6 and np.abs(np.delete(ge, 8)).max() < 1e-4 and s * (q[8] - p[8]) > 0)
            out.append((fits, c.n, True, all(good)))
        a = np.array(out, float)
        for k in np.flatnonzero(a[:, 3] == 0):
            print("   not both ends: seed", k, "fit" if a[k, 2] else "no fit")
        print(f"{n} items, effect {zeta}: Newton fits {int(a[:,2].sum())} of {count}, median {np.median(a[a[:,2]>0,0]):.0f} most {a[a[:,2]>0,0].max():.0f} evaluations; both ends {int(a[:,3].sum())}, median {np.median(a[a[:,3]>0,1]):.0f} most {a[a[:,3]>0,1].max():.0f}", flush=True)


def concave():
    """The Hessian in (mu0, mu1, a', beta) with the spreads and the effect
    held, a' = a + log(beta) - zeta c, at 2,000 random points of 20 samples."""
    r = np.random.default_rng(20261229)
    worst, seen = np.inf, 0
    for seed in range(20):
        data, rule = statistics(*simulate(seed, n=15)), rules(25, 25, 40)

        def f(v, rest):
            p = jnp.concatenate([v[:2], rest[:4], jnp.array([v[2] - jnp.log(v[3]), jnp.log(v[3])]), rest[4:]])
            return neg_ll(p, data, rule)

        h = jax.jit(jax.hessian(f))
        for _ in range(100):
            v = np.r_[r.normal(1, 1), r.normal(0.3, 0.3), r.normal(-4, 2), np.exp(r.normal(0.5, 0.6))]
            rest = np.r_[r.normal(0, 0.7), r.normal(0, 0.2), r.normal(0, 0.7), r.normal(-1, 0.5), r.normal(0, 0.8)]
            M = np.array(h(v, rest))
            # (a survival that underflows to 0 has no log)
            if np.all(np.isfinite(M)):
                w = np.linalg.eigvalsh(M)
                worst, seen = min(worst, w[0] / w[-1]), seen + 1
    print("concave: smallest eigenvalue over the largest, worst of", seen, ":", worst)


if __name__ == "__main__":
    digits()
    concave()
    many()
