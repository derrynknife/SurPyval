"""Two more trials of ``reduced.py``: the likelihood-ratio bounds of the
population's survival at an age, by the same Newton; and the digits when an
item's nodes stay where they are at the estimate."""

import sys
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from reduced import Counted, crude_start, damped, end, neg_ll, rules, simulate, statistics

CHI = 3.841458820694124


def log_cumulative(p, t, rule):
    """log(-log S(t)) of an item not read yet: its path is the population's."""
    z0, w0, z1, w1, u, wu = rule
    beta, zeta = jnp.exp(p[7]), p[8]
    b1 = p[1] + p[3] * z1
    b0 = p[0] + p[4] * z1
    x = u**4
    logJ = jax.scipy.special.logsumexp(
        jnp.log(4 * beta * wu) + (4 * beta - 1) * jnp.log(u)
        + zeta * b1[:, None] * t * x, axis=-1) + beta * jnp.log(t)
    H = jnp.exp((p[6] + zeta * b0 + logJ)[:, None] + zeta * p[2] * z0)
    return jnp.log(-jnp.log(jnp.einsum("kj,k,j", jnp.exp(-H), w1, w0)))


def extreme(c, psi, p_hat, f_hat, H_hat, side):
    """The extreme of psi where the likelihood is at its level: Newton on
    ``side psi' = lam f'`` and ``f = target``."""
    target = f_hat + CHI / 2
    all_psi = jax.jit(lambda p: (psi(p), jax.grad(psi)(p), jax.hessian(psi)(p)))
    cov = np.linalg.inv(H_hat)
    g0 = side * np.array(all_psi(jnp.array(p_hat))[1])
    p = p_hat + np.sqrt(CHI / (g0 @ cov @ g0)) * cov @ g0
    lam = np.sqrt(g0 @ cov @ g0 / CHI)
    for n in range(40):
        f, g, H = c.full(p)
        v, gv, Hv = (np.array(q) for q in all_psi(jnp.array(p)))
        r = np.r_[side * gv - lam * g, target - f]
        if np.abs(r).max() < 1e-7:
            break
        K = np.block([[side * Hv - lam * H, -g[:, None]], [-g[None], np.zeros((1, 1))]])
        step = np.linalg.solve(K, -r)
        t = min(1.0, 1.0 / np.max(np.abs(step[:-1])))
        p, lam = p + t * step[:-1], lam + t * step[-1]
    return float(v), n + 1, np.abs(r).max()


def held_neg_ll(p, p_hat, data, k):
    """The likelihood at ``p`` by ``k x k`` nodes in (b0, b1) at the peak of
    each item's integrand less its survival at ``p_hat``, and the readings,
    the path's law, the hazard and the survival all evaluated there."""
    T, d, n, XX, Xy, yy = data
    z, w = np.polynomial.hermite_e.hermegauss(k)
    w = w / w.sum()

    def parts(p):
        Lr = np.array([[p[4], p[2]], [p[3], 0.0]])
        return p[:2], np.exp(2 * p[5]), Lr @ Lr.T, p[6], np.exp(p[7]), p[8]

    mu, s2, D, a, beta, zeta = parts(p_hat)
    V = np.linalg.inv(np.linalg.inv(D) + XX / s2)
    W = np.stack([np.ones_like(T), T], 1)
    m = np.einsum("nij,nj->ni", V, np.linalg.solve(D, mu) + Xy / s2 + (d * zeta)[:, None] * W)
    C = np.linalg.cholesky(V)
    Z = np.stack(np.meshgrid(z, z, indexing="ij"), -1).reshape(-1, 2)
    logw = np.log(np.outer(w, w).ravel()) + 0.5 * (Z**2).sum(1)
    b = m[:, None] + np.einsum("nij,kj->nki", C, Z)
    logdet = np.log(np.diagonal(C, axis1=1, axis2=2)).sum(1)
    mu, s2, D, a, beta, zeta = parts(p)
    e = b - mu
    prior = -0.5 * np.einsum("nki,ij,nkj->nk", e, np.linalg.inv(D), e) - 0.5 * np.linalg.slogdet(D)[1]
    rss = yy[:, None] - 2 * np.einsum("nki,ni->nk", b, Xy) + np.einsum("nki,nij,nkj->nk", b, XX, b)
    read = -0.5 * n[:, None] * np.log(2 * np.pi * s2) - 0.5 * rss / s2
    u, wu = np.polynomial.legendre.leggauss(40)
    u, wu = (u + 1) / 2, wu / 2
    ages = T[:, None] * u**4
    path = b[..., :1] + b[..., 1:] * ages[:, None]
    H = np.exp(a) * (T**beta)[:, None] * np.sum(4 * beta * wu * u ** (4 * beta - 1) * np.exp(zeta * path), -1)
    logh = np.log(beta) + a + (beta - 1) * np.log(T)[:, None] + zeta * np.einsum("nki,ni->nk", b, W)
    g = logw + prior + read + d[:, None] * logh - H
    top = g.max(1)
    return -np.sum(top + np.log(np.exp(g - top[:, None]).sum(1)) + logdet)


if __name__ == "__main__":
    for seed in range(3):
        raw = simulate(seed)
        data = statistics(*raw)
        c = Counted(data, rules(9, 9))
        p, f, g, H = damped(c, crude_start(*raw))
        big = rules(31, 31, 40)
        for t in (3.0, 6.0):
            c.n = 0
            t0 = time.time()
            out = [extreme(c, lambda q: log_cumulative(q, t, big), p, f, H, s) for s in (-1, 1)]
            S = [np.exp(-np.exp(v)) for v, _, _ in out[::-1]]
            print(f"seed {seed} S({t:g}) lr bounds {S[0]:.8f} {S[1]:.8f}: {out[0][1]} and {out[1][1]} evaluations, residual {max(o[2] for o in out):.0e}", flush=True)
        far = rules(60, 60, 60)
        num = [np.array(v) for v in data]
        for name, j in (("zeta", 8), ("l11", 3), ("l00", 2), ("logbeta", 7)):
            for s in (-1, 1):
                q, fe, _ = end(c, p, f, H, j, s)
                true = float(neg_ll(jnp.array(q), data, far))
                print(f"   {name} end {q[j]:+.4f}: held nodes 7 {held_neg_ll(q, p, num, 7)-true:+.0e}, 15 {held_neg_ll(q, p, num, 15)-true:+.0e}; written down there 7 {float(neg_ll(jnp.array(q), data, rules(7,7,40)))-true:+.0e}", flush=True)
        if len(sys.argv) > 1 and seed == 0:
            from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
            warnings.simplefilter("ignore")
            T, d, t, y = raw
            m = WeibullJointPH.fit(SurpyvalData.from_items([ItemLifetime(k, **{"observed" if q else "right_censored": float(x)}, markers=dict(zip(u.tolist(), v.tolist()))) for k, (x, q, u, v) in enumerate(zip(T, d, t, y))]))
            t0 = time.time()
            print("   package S(3), S(6)", m.cb([3.0, 6.0], method="lr"), f"{time.time()-t0:.0f} s", flush=True)
