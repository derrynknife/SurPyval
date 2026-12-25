"""The rules of notes.md sections 1.3, 2.3 and 4 as code, for the tests."""
import numpy as np
from scipy import optimize
from own import law_logs, loglik, split

BIG = 45.0   # a share of 1 (its log odds), or f0 of 0 (minus it)


def climb(d, p0, free, tries=3):
    """The best of the likelihood in the parameters ``free``, from p0."""
    p = np.array(p0, float)

    def f(v):
        q = p.copy(); q[free] = v
        r = loglik(d, q)
        return -r if np.isfinite(r) else 1e10
    v = p[free]
    for _ in range(tries):
        v = optimize.minimize(f, v, method="BFGS",
                              options=dict(gtol=1e-9)).x
        v = optimize.minimize(f, v, method="Nelder-Mead", options=dict(
            maxiter=1000 * len(v), xatol=1e-11, fatol=1e-13,
            adaptive=True)).x
    p[free] = v
    return -f(v), p


def one_age(d):
    """4.3 for grouped lives and exact and running rows: some life equals
    every failure's age."""
    e = (d["kind"] == "o") & (d["x"] > 0)
    if d["law"] == "Exponential":
        return False
    g = d["g"] if d["Zl"].shape[1] else np.zeros(len(e), int)
    return all(len(set(d["x"][e & (g == j)])) <= 1 for j in set(g))


def separated(d):
    """4.1 and 4.2 for groups: one with no failure, or (mixture) none
    running."""
    e = d["kind"] == "o"
    for j in set(d["g"]):
        k = e[d["g"] == j]
        if not k.any() or (d["model"] == "mix" and k.all()):
            return True
    return False


def too_short_mix(d):
    """2.3(2) by an active set: the best fit with some shares at 1, and the
    multipliers there. Returns (value there, multipliers, groups at 1)."""
    G = int(d["g"].max()) + 1
    ks = G - 1
    # free share of each group: code the share by group
    D = np.column_stack([(d["g"] == j).astype(float) for j in range(1, G)])
    d = d | {"Zs": D}
    at1 = set(range(G))
    y = np.log(d["x"])
    p = np.zeros(1 + ks + 1 + d["Zl"].shape[1] + (d["law"] != "Exponential"))
    p[1 + ks] = np.log(np.sum(d["x"]) / max((d["kind"] == "o").sum(), 1))
    share = np.full(G, BIG)
    for _ in range(12):
        def full(v):
            s = share.copy()
            fr = [j for j in range(G) if j not in at1]
            s[fr] = v[:len(fr)]
            return np.r_[s[0], s[1:] - s[0], v[len(fr):]]
        fr = [j for j in range(G) if j not in at1]
        v0 = np.r_[np.where(share[fr] > 5, 1.0, share[fr]) if fr else [],
                   p[1 + ks:]]
        f = lambda v: -max(loglik(d, full(v)), -1e10)
        v = v0
        for _ in range(3):
            v = optimize.minimize(f, v, method="BFGS",
                                  options=dict(gtol=1e-9)).x
            v = optimize.minimize(f, v, method="Nelder-Mead", options=dict(
                maxiter=4000, xatol=1e-11, fatol=1e-13, adaptive=True)).x
        share[fr] = v[:len(fr)]
        p[1 + ks:] = v[len(fr):]
        up = [j for j in fr if share[j] > 20]
        q = full(v)
        _, m, s = split(d, q)
        lf, lF, lS = law_logs(d["law"], y, m, s)
        slope = np.zeros(G)
        for j in range(G):
            at = d["g"] == j
            slope[j] = (at & (d["kind"] == "o")).sum() - np.sum(
                np.exp((lF - lS)[at & (d["kind"] == "r")]))
        if up:
            at1 |= set(up); share[up] = BIG
            continue
        down = [j for j in at1 if slope[j] < -1e-7]
        if not down:
            break
        at1.discard(min(down, key=lambda j: slope[j]))
    return -f(v), slope, sorted(at1)


def short_ptc(d):
    """2.3(3): the plain proportional hazards fit and the slope there, above
    0 where the limit is beaten. The life has no covariates."""
    Z = np.column_stack([np.ones(len(d["x"])), d["Zs"]])
    x, y, e = d["x"], np.log(d["x"]), d["kind"] == "o"
    y0 = y.mean()

    def f(v):
        b = 1.0 if d["law"] == "Exponential" else np.exp(v[-1])
        eta = Z @ v[:Z.shape[1]] + b * (y - y0)
        with np.errstate(over="ignore"):
            r = np.sum((eta + np.log(b) - y)[e]) - np.sum(np.exp(eta))
        return -r if np.isfinite(r) else 1e10
    v = np.zeros(Z.shape[1] + (d["law"] != "Exponential"))
    for _ in range(3):
        v = optimize.minimize(f, v, method="BFGS",
                              options=dict(gtol=1e-9)).x
        v = optimize.minimize(f, v, method="Nelder-Mead", options=dict(
            maxiter=5000, xatol=1e-11, fatol=1e-13, adaptive=True)).x
    b = 1.0 if d["law"] == "Exponential" else np.exp(v[-1])
    H = np.exp(Z @ v[:Z.shape[1]] + b * (y - y0))
    if d["law"] == "LogNormal":
        slope = np.sum(H * (y**2 - 2 * y / b + 2 / b**2)) - np.sum(y[e]**2)
    else:
        slope = np.sum(H * x) * b / (b + 1) - np.sum(x[e])
        slope /= x.max()
    return -f(v), slope
