"""The joint likelihood of a straight-line marker and a Weibull PH life with
the readings integrated out exactly, and the fit and bounds by Newton's method.

Given its readings an item's (b0, b1) is normal, N(m, V), in closed form. A
failure's hazard factor exp(zeta (b0 + b1 T)) moves m by zeta V (1, T) and
leaves V. What is left is E[exp(-H)], and H = exp(zeta b0) J(b1): the integral
over b0 given b1 is the Laplace transform of a lognormal variable at J. The
nodes are functions of the parameters written down, not searched for.

Needs jax (for the slopes and second slopes). Not part of the package."""

import os
import time
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_legendre
from scipy.stats import chi2

jax.config.update("jax_enable_x64", True)
#: b1 = mu1 + l11 u1, b0 = mu0 + l01 u1 + l00 u0, u standard normal: a spread
#: of 0 and a correlation of 1 or -1 are inside the range, where the
#: likelihood is smooth
NAMES = "mu0 mu1 l00 l11 l01 logsigma a logbeta zeta".split()


def simulate(seed, n=40, zeta=0.4, every=1.0, noise=0.3):
    """Items read every ``every`` until they fail or the age 10."""
    r = np.random.default_rng([20261228, seed])
    b = r.multivariate_normal([1.0, 0.3], [[0.25, 0.02], [0.02, 0.01]], n)
    grid = np.linspace(0, 10, 4001)[1:]
    H = np.cumsum(
        2.0 * 0.01 * grid * np.exp(zeta * (b[:, :1] + b[:, 1:] * grid)), 1
    ) * (grid[1] - grid[0])
    E = r.exponential(size=n)
    k = np.array([np.searchsorted(h, e) for h, e in zip(H, E)])
    T = np.where(k < grid.size, grid[np.minimum(k, grid.size - 1)], 10.0)
    d = (k < grid.size).astype(float)
    t = [np.arange(0, x + 1e-9, every) for x in T]
    y = [
        bi[0] + bi[1] * ti + noise * r.normal(size=ti.size)
        for bi, ti in zip(b, t)
    ]
    return T, d, t, y


def statistics(T, d, t, y):
    """All that the likelihood needs of the readings."""
    X = [np.column_stack([np.ones_like(u), u]) for u in t]
    return tuple(
        jnp.array(v)
        for v in (
            T, d,
            [u.size for u in t],
            [x.T @ x for x in X],
            [x.T @ v for x, v in zip(X, y)],
            [v @ v for v in y],
        )
    )


def rules(n0, n1, ages=20):
    z0, w0 = np.polynomial.hermite_e.hermegauss(n0)
    z1, w1 = np.polynomial.hermite_e.hermegauss(n1)
    u, wu = roots_legendre(ages)
    return tuple(
        map(jnp.array, (z0, w0 / w0.sum(), z1, w1 / w1.sum(), (u + 1) / 2, wu / 2))
    )


def neg_ll(p, data, rule):
    T, d, n, XX, Xy, yy = data
    z0, w0, z1, w1, u, wu = rule
    mu, s2, a = p[:2], jnp.exp(2 * p[5]), p[6]
    beta, zeta = jnp.exp(p[7]), p[8]
    # (u1, u0) in this order, so that u0 moves b0 alone
    L = jnp.array([[p[4], p[2]], [p[3], 0.0]])
    A = jnp.eye(2) + L.T @ XX @ L / s2
    C = jnp.linalg.cholesky(jnp.linalg.inv(A))
    h = (Xy - XX @ mu) @ L / s2
    m = jnp.einsum("nij,nkj,nk->ni", C, C, h)
    rss = yy - 2 * Xy @ mu + jnp.einsum("nij,i,j->n", XX, mu, mu)
    ll = (
        -0.5 * n * jnp.log(2 * jnp.pi * s2)
        + jnp.sum(jnp.log(jnp.diagonal(C, axis1=1, axis2=2)), 1)
        - 0.5 * (rss / s2 - jnp.sum(m * h, 1))
    )
    # a failure's factor exp(zeta (1, T) b)
    w = zeta * jnp.stack([jnp.ones_like(T), T], 1)
    Cw = jnp.einsum("nji,nj->ni", C, w @ L)
    ll = ll + d * (
        jnp.log(beta) + a + (beta - 1) * jnp.log(T)
        + w @ mu + jnp.sum((w @ L) * m, 1) + 0.5 * jnp.sum(Cw**2, 1)
    )
    m = m + d[:, None] * jnp.einsum("nij,nj->ni", C, Cw)
    u1 = m[:, :1] + C[:, :1, 0] * z1
    b1 = mu[1] + L[1, 0] * u1
    b0 = mu[0] + L[0, 0] * u1 + L[0, 1] * (m[:, 1:] + C[:, 1:, 0] * z1)
    s = zeta * L[0, 1] * C[:, 1, 1]
    x = u**4
    logJ = jax.scipy.special.logsumexp(
        jnp.log(4 * beta * wu) + (4 * beta - 1) * jnp.log(u)
        + zeta * b1[..., None] * T[:, None, None] * x,
        axis=-1,
    ) + (beta * jnp.log(T))[:, None]
    H = jnp.exp((a + zeta * b0 + logJ)[..., None] + s[:, None, None] * z0)
    S = jnp.einsum("nkj,k,j->n", jnp.exp(-H), w1, w0)
    return -jnp.sum(ll + jnp.log(S))


class Counted:
    def __init__(self, data, rule):
        self.f = jax.jit(lambda p: neg_ll(p, data, rule))
        self.all = jax.jit(
            lambda p: (
                neg_ll(p, data, rule),
                jax.grad(neg_ll)(p, data, rule),
                jax.hessian(neg_ll)(p, data, rule),
            )
        )
        self.n = self.values = 0

    def full(self, p):
        self.n += 1
        f, g, H = self.all(jnp.array(p))
        return float(f), np.array(g), np.array(H)

    def value(self, p):
        self.values += 1
        return float(self.f(jnp.array(p)))


def damped(c, p, steps=100, free=None, tol=1e-9):
    """Newton, the Hessian made positive, halved until lower."""
    free = np.ones(p.size, bool) if free is None else free
    f, g, H = c.full(p)
    for _ in range(steps):
        w, U = np.linalg.eigh(H[np.ix_(free, free)])
        step = np.zeros(p.size)
        gu = U.T @ g[free]
        step[free] = -U @ (gu / np.maximum(np.abs(w), 1e-6))
        if abs(g @ step) < tol:
            break
        t = min(1.0, 2.0 / np.max(np.abs(step)))
        while t > 1e-8:
            f1, g1, H1 = c.full(p + t * step)
            if np.isfinite(f1) and f1 < f + 1e-4 * t * (g @ step):
                break
            t /= 4
        p, f, g, H = p + t * step, f1, g1, H1
    return p, f, g, H


def end(c, p_hat, f_hat, H_hat, j, side, level=0.95):
    """Venzon and Moolgavkar's Newton: the slopes in the others 0 and the
    likelihood at its level, from the Wald end moved along the profile."""
    crit = chi2.ppf(level, 1)
    target = f_hat + crit / 2
    cov = np.linalg.inv(H_hat)
    p = p_hat + side * np.sqrt(crit / cov[j, j]) * cov[:, j]
    o = np.arange(p.size) != j
    for _ in range(40):
        f, g, H = c.full(p)
        if abs(f - target) < 1e-9 and np.max(np.abs(g[o])) < 1e-6:
            break
        # the others' step for a move v of p[j]: s = -Hoo^-1 (go + Hoj v)
        A = np.linalg.solve(H[np.ix_(o, o)], np.column_stack([g[o], H[o, j]]))
        c2 = 0.5 * (H[j, j] - H[o, j] @ A[:, 1])
        c1 = g[j] - g[o] @ A[:, 1]
        c0 = f - 0.5 * g[o] @ A[:, 0] - target
        disc = c1 * c1 - 4 * c2 * c0
        v = -c0 / c1 if disc < 0 or c2 == 0 else None
        if v is None:
            roots = (-c1 + np.array([1, -1]) * np.sqrt(disc)) / (2 * c2)
            v = roots[np.argmin(np.abs(roots))]
        step = np.zeros(p.size)
        step[j], step[o] = v, -A[:, 0] - A[:, 1] * v
        p = p + step * min(1.0, 1.0 / np.max(np.abs(step)))
    return p, f, g


def crude_start(T, d, t, y):
    from numpy import polyfit

    c = np.array([polyfit(u, v, 1)[::-1] for u, v in zip(t, y) if u.size > 2])
    res = np.concatenate(
        [v - np.polyval(polyfit(u, v, 1), u) for u, v in zip(t, y) if u.size > 2]
    )
    sd = np.maximum(c.std(0), 1e-2)
    return np.r_[
        c.mean(0), sd, 0.0, np.log(res.std() * 1.2),
        np.log(d.sum() / T.sum()), 0.0, 0.0,
    ]


if __name__ == "__main__":
    from surpyval import WeibullJointPH

    for seed in range(3):
        raw = simulate(seed)
        T, d, t, y = raw
        data = statistics(*raw)
        c = Counted(data, rules(9, 9))
        fine = Counted(data, rules(40, 40, 60))
        p0 = crude_start(*raw)
        c.full(p0)
        c.value(p0)
        t0 = time.time()
        for _ in range(200):
            c.all(jnp.array(p0))[2].block_until_ready()
        each = (time.time() - t0) / 200
        t0 = time.time()
        for _ in range(200):
            c.f(jnp.array(p0)).block_until_ready()
        eachv = (time.time() - t0) / 200
        c.n = 0
        t0 = time.time()
        p, f, g, H = damped(c, p0)
        nfit, tfit = c.n, time.time() - t0
        print(f"seed {seed}: {int(d.sum())} failures; value {1e3*eachv:.2f} ms, with both slopes {1e3*each:.2f} ms")
        print(f"  Newton fit {nfit} evaluations {tfit*1e3:.0f} ms; -logL {f:.6f}, 40 x 40 nodes {fine.value(p)-f:+.1e}; largest slope {np.abs(g).max():.0e}")
        print("  ", dict(zip(NAMES, p.round(4))), "eigenvalues >0:", bool(np.linalg.eigvalsh(H)[0] > 0))
        c.n = 0
        t0 = time.time()
        ends = [end(c, p, f, H, 8, s) for s in (-1, 1)]
        print(f"  zeta bounds {ends[0][0][8]:.6f} {ends[1][0][8]:.6f}: {c.n} evaluations, {1e3*(time.time()-t0):.0f} ms; off target {[float(np.round(e[1]-f-chi2.ppf(.95,1)/2,10)) for e in ends]}; 40x40 there {[f'{fine.value(e[0])-e[1]:+.0e}' for e in ends]}", flush=True)
        if os.environ.get("PACKAGE"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kw = dict(x=T, c=1 - d.astype(int), t=t, y=y)
                from surpyval import ItemLifetime, SurpyvalData
                items = [
                    ItemLifetime(
                        k,
                        **{"observed" if q else "right_censored": float(x)},
                        markers=dict(zip(u.tolist(), v.tolist())),
                    )
                    for k, (x, q, u, v) in enumerate(zip(T, d, t, y))
                ]
                t0 = time.time()
                m = WeibullJointPH.fit(SurpyvalData.from_items(items))
                t1 = time.time()
                cb = m.param_cb("marker_effect", method="lr")
                print(f"  package: fit {t1-t0:.2f} s -logL {m.neg_ll():.6f}, bounds {cb} {time.time()-t1:.1f} s, {m.maximum}", dict(zip(m.parameter_names, np.round(m.params, 4))), flush=True)
