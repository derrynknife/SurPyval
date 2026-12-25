"""The GeneralizedGamma's ceiling next to the Normal, in Prentice's Q, on
failures at known ages: a prototype in doubles, for what it costs and what
it verifies (near_normal_q.md). Needs the package (the build branch) on the
path for its helpers.

At a fixed Q the log-likelihood a unit, over the location and scale, is at
most (weak duality, as in dual_bound.md)

    d(Q; lam) = c(Q) + sum w lam^2 g(lam Q) - log(-T) - 1,

with c(Q) = log|Q| + h(1/Q^2), g(z) = psi(z) / z^2, psi(z) = z + (1 - z)
log(1 - z), T = sum w lam y < 0, sum w lam = 0 and lam Q < 1. It is smooth
through Q = 0, where it is the Normal's. The multipliers of the profile's
optimum at Qm are lam = -expm1(beta v - D(beta)) / Qm (v = y for Q > 0, -y
below), which sum to 0 at any beta.

On a cell [Qa, Qb] with Qm its middle, d(Q; lam(Qm)) is at most d(Qm) +
|d'(Qm)| h + max(C, 0) h^2 / 2, h the half width, with

    C = -1/6 + max(Qa^4, Qb^4) / 12 + sum w lam^4 g''(max(lam Qa, lam Qb)),

because g'' rises (g(z) = int_0^1 (1 - t) / (1 - z t) dt) and c'' <= -1/6 +
Q^4/12 for |Q| <= 0.5. Shapes with |Q| > Q0 are the beta-cells of the
package's gap() with the shape held to k <= 1/Q0^2.
"""

import sys
import time
import warnings

import numpy as np

from surpyval.univariate.parametric import _generalized_gamma_maximum as G

Q0 = 0.5
K0 = 1 / Q0**2


def c(Q):
    """log|Q| + h(1/Q^2): Stirling's series below 0.1, else exact."""
    Q = float(Q)
    if Q == 0:
        return -0.5 * np.log(2 * np.pi)
    q2 = Q * Q
    if abs(Q) < 0.1:
        return (-0.5 * np.log(2 * np.pi) - q2 / 12 + q2**3 / 360
                - q2**5 / 1260 + q2**7 / 1680 - q2**9 / 1188)
    k = 1 / q2
    return float(np.log(abs(Q)) + G._h(np.array([k]))[0])


def c1(Q):
    """c'(Q)."""
    Q = float(Q)
    if abs(Q) < 0.1:
        return -Q / 6 + Q**5 / 60 - Q**9 / 126 + Q**13 / 120 - Q**17 / 66
    k = 1 / (Q * Q)
    return 1 / Q - 2 / Q**3 * float(G._dh(np.array([k]))[0])


def g_series(z, order):
    """g, g' or g'' by the series sum z^(m-2) / (m (m - 1)), |z| < 0.1, by
    Horner's rule, to the power at which max|z|^j is below 1e-18 (at most
    z^25: the rest is below 0.1^26 of the first term)."""
    top = float(np.max(np.abs(z))) if z.size else 0.0
    j = 26 if top <= 0 else int(min(26, np.ceil(18 / -np.log10(max(top, 1e-300))) + 1))
    m = np.arange(2, 2 + max(j, 3) + order)
    coef = 1.0 / (m * (m - 1))
    p = m - 2
    for _ in range(order):
        coef = coef * p
        p = p - 1
    coef = coef[order:]  # (the powers from z^0 up)
    out = np.full(z.shape, coef[-1])
    for a in coef[-2::-1]:
        out = out * z + a
    return out


def g_all(z):
    """g, g', g'' at z < 1."""
    z = np.asarray(z, float)
    small = np.abs(z) < 0.1
    if small.all():
        return g_series(z, 0), g_series(z, 1), g_series(z, 2)
    zs = np.where(small, 0.2, z)
    L = np.log1p(-zs)
    psi = zs + (1 - zs) * L
    d1 = -L
    d2 = 1 / (1 - zs)
    g0 = psi / zs**2
    g1 = d1 / zs**2 - 2 * psi / zs**3
    g2 = d2 / zs**2 - 4 * d1 / zs**3 + 6 * psi / zs**4
    if small.any():
        s = z[small]
        g0[small] = g_series(s, 0)
        g1[small] = g_series(s, 1)
        g2[small] = g_series(s, 2)
    return g0, g1, g2


def best_beta(v, w, k, series, beta0):
    """The best beta at the shape k: concave, by Newton's method."""
    beta = beta0
    for _ in range(60):
        D, D1, D2, _ = G._moments(v, w, np.array([beta]), series)
        f1 = 1 / beta - k * D1[0]
        f2 = -1 / beta**2 - k * D2[0]
        step = -f1 / f2
        new = beta + step
        if new <= 0:
            new = beta / 2
        if abs(new - beta) < 1e-15 * beta:
            beta = new
            break
        beta = new
    D = G._moments(v, w, np.array([beta]), series)[0][0]
    return beta, D


def cell_bound(y, w, Qa, Qb, series_pos, series_neg, guess):
    """An upper bound of the profile a unit over Q in [Qa, Qb] (|Q| <= Q0)."""
    Qm = 0.5 * (Qa + Qb)
    h = 0.5 * (Qb - Qa)
    if Qm == 0:
        lam = -y.copy()
    else:
        v, series = (y, series_pos) if Qm > 0 else (-y, series_neg)
        k = 1 / Qm**2
        beta0 = guess.get(np.sign(Qm), abs(Qm))
        beta, D = best_beta(v, w, k, series, beta0)
        guess[np.sign(Qm)] = beta
        lam = -np.expm1(beta * v - D) / Qm
    T = float(np.sum(w * lam * y))
    if T >= 0:
        return np.inf
    if np.any(lam * Qa >= 1) or np.any(lam * Qb >= 1):
        return np.inf
    zm = lam * Qm
    zmax = np.maximum(lam * Qa, lam * Qb)
    if np.all(np.abs(zm) < 0.1) and np.all(np.abs(zmax) < 0.1):
        g0, g1, g2 = g_series(zm, 0), g_series(zm, 1), g_series(zmax, 2)
    else:
        g0, g1, _ = g_all(zm)
        g2 = g_all(zmax)[2]
    lam2 = w * lam * lam
    d0 = c(Qm) + float(np.sum(lam2 * g0)) - np.log(-T) - 1
    d1 = c1(Qm) + float(np.sum(lam2 * lam * g1))
    curve = -1 / 6 + max(Qa**4, Qb**4) / 12 + float(np.sum(lam2 * lam * lam * g2))
    return d0 + abs(d1) * h + 0.5 * max(curve, 0.0) * h * h


def q_region(y, w, target, margin, Q_fit=None, cells_most=4096):
    """Q-cells over [-Q0, Q0]: the highest bound left, and the cells used.
    With the fit's Q, the first cells are geometric about it: next to the
    peak a cell must be about sqrt(margin) wide, and away from it a cell can
    be as wide as its distance (near_normal_q.md)."""
    series_pos = G._power_moments(y, w)
    series_neg = G._power_moments(-y, w)
    guess = {}
    edges = np.linspace(-Q0, Q0, 17)
    if Q_fit is not None and abs(Q_fit) < Q0:
        steps = np.sqrt(margin) * 3.0 ** np.arange(40)
        steps = steps[steps < 2 * Q0]
        around = np.r_[Q_fit - steps, Q_fit + steps]
        edges = np.unique(np.r_[-Q0, Q0, around[np.abs(around) < Q0]])
    todo = list(zip(edges[:-1], edges[1:]))
    used = 0
    highest = -np.inf
    while todo:
        used += len(todo)
        if used > cells_most:
            return None, used
        nxt = []
        for a, b in todo:
            u = cell_bound(y, w, a, b, series_pos, series_neg, guess)
            if u < target - margin:
                highest = max(highest, u)
            else:
                m = 0.5 * (a + b)
                nxt += [(a, m), (m, b)]
        todo = nxt
    return highest, used


def beta_region_capped(y, w, target, margin, K=K0, cells_most=4096):
    """The beta-cells of the package's gap(), with the shape held to k <= K
    (|Q| >= 1/sqrt(K)): there H_K(D) = H(D) where D >= h'(K), else h(K) - K
    D; next to beta = 0 the profile log beta + h(K) - K D(beta) is concave
    and falls to -inf, so the cells start where log beta + h(K) is below
    the target (D >= 0). Returns the highest bound left, and the cells."""
    hK = float(G._h(np.array([K]))[0])
    dhK = float(G._dh(np.array([K]))[0])
    reach = float(np.ptp(y))
    eps = float(np.finfo(float).eps)
    highest = -np.inf
    used = 0
    start = float(np.exp(target - margin - hK))
    for v in (y, -y):
        up = float(v.max())
        share = float(w[v == up].sum())
        last = (np.log(1 / share) + G._EULER + 1.7811 / share) / up
        last = last * (1 + 1e-12) + 1e-9
        if not start < last:
            continue
        series = G._power_moments(v, w)
        off = abs(float(np.sum(w * v))) + 4 * eps * float(np.max(np.abs(v)))

        def edges(beta):
            e = G._Edges(v, w, beta, series)
            capped = e.D_low < dhK
            e.H_up = np.where(capped, hK - K * e.D_low, e.H_up)
            e.capped = capped
            e.k_least = np.minimum(e.k_least, K)
            e.k_most = np.minimum(e.k_most, K)
            e.member = np.where(capped, np.log(beta) + hK - K * e.D_low / (1 - G._D_ROUND), e.member)
            return e

        ends = edges(np.geomspace(start, last, 17))
        lo, hi = ends.take(np.arange(16)), ends.take(np.arange(1, 17))
        while len(lo["beta"]):
            used += len(lo["beta"])
            if used > cells_most:
                return None, used
            mid = edges(np.sqrt(lo["beta"] * hi["beta"]))
            if np.any(mid.member > target + margin):
                return None, used
            with np.errstate(divide="ignore", invalid="ignore"):
                first = np.log(hi["beta"]) + lo["H_up"]
                most = (np.maximum(np.abs(lo["slope"]), np.abs(hi["slope"])) + off) ** 2
                free = (-1 / hi["beta"] ** 2
                        + most / (-G._d2h(np.maximum(lo["k_most"], 1e-300)) * (1 - G._SLACK))
                        - hi["k_least"] * lo["var_low"] * np.exp(-(hi["beta"] - lo["beta"]) * reach))
                held = -1 / hi["beta"] ** 2 - K * lo["var_low"] * np.exp(-(hi["beta"] - lo["beta"]) * reach)
                # all capped: held; none: free; mixed: the larger
                all_capped = hi["capped"] & lo["capped"]
                curve = np.where(all_capped, held, np.maximum(held, free))
                m, k1, k2 = mid.beta, mid.k_least, mid.k_most
                p1 = (np.maximum(np.abs(1 / m - k1 * mid.slope), np.abs(1 / m - k2 * mid.slope))
                      + k2 * off + 4 * eps * (1 / m + k2 * np.abs(mid.slope)))
                half = np.maximum(hi["beta"] - m, m - lo["beta"])
                rise = p1 * half
                inside = np.where(curve < 0, np.minimum(p1**2 / (2 * -curve), rise),
                                  rise + 0.5 * curve * half**2)
                second = np.log(m) + mid.H_up + inside
            ceiling = np.minimum(first, second)
            keep = ~(ceiling < target - margin)
            highest = max(highest, float(np.max(ceiling[~keep], initial=-np.inf)))
            middle = mid.take(np.flatnonzero(keep))
            middle["capped"] = mid.capped[keep]
            lo["capped"], hi["capped"] = lo["capped"], hi["capped"]
            lo, hi = ({name: np.r_[lo[name][keep], middle[name]] for name in lo},
                      {name: np.r_[middle[name], hi[name][keep]] for name in hi})
    return highest, used


def verify(x, params, within=1e-6):
    """Prototype: the Q-region by Q-cells; the rest is left to the
    package's beta-cells with k <= K0 (here: is the fit within ``within``
    over |Q| <= Q0?)."""
    x = np.asarray(x, float)
    n = len(x)
    w = np.full(n, 1 / n)
    least = x.min()
    logs = np.log1p((x - least) / least)
    y = logs - np.sum(w * logs)
    spread = np.sqrt(np.sum(w * y * y))
    y = y / spread
    fit, err = G._fit_value(logs, w, least, spread, params)
    fit -= err
    margin = min(G.MARGIN, 0.1 * within / n)
    target = fit + within / n
    limit = float(-np.log(min(y.max(), -y.min())) - 1)
    if not limit < fit - margin:
        return None
    q_high, q_cells = q_region(y, w, target, margin, float(params[2]))
    if q_high is None:
        return None
    b_high, b_cells = beta_region_capped(y, w, target, margin)
    if b_high is None:
        return None
    return max(0.0, (max(q_high, b_high, limit) - fit) * n), q_cells, b_cells


if __name__ == "__main__":
    import surpyval as sp

    rng = np.random.default_rng(20261225)
    sizes = [int(v) for v in sys.argv[1:]] or [1000, 10000]
    for size in sizes:
        for law in ("LogNormal", "Weibull", "Normal"):
            x = {"Weibull": lambda: rng.weibull(1.5, size) * 100,
                 "LogNormal": lambda: np.exp(rng.normal(4, 0.5, size)),
                 "Normal": lambda: np.abs(100 + 20 * rng.normal(size=size)) + 1}[law]()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = sp.GeneralizedGamma.fit(x)
            t = time.perf_counter()
            r = verify(x, tuple(m.params))
            dt = time.perf_counter() - t
            print(f"{size:>7} {law:<9} Q {m.params[2]: .4f} package: {m.maximum:<10}"
                  f" in Q: {'verified' if r is not None else 'open':<8}"
                  f" {r} {dt*1e3:6.0f} ms", flush=True)
