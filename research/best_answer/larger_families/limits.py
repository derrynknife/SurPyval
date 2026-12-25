"""The highest L of the laws that the two families only tend to.

cut_above: a power law cut off at an age (y <= m, density r e^{r(y-m)}).
cut_below: its mirror image (y >= m), a Pareto law.
two_tails: an exponential tail on either side of m, rates r1 and r2.
The density counts as its larger one-sided value at m: the members reach that
from the side.
"""
import numpy as np

from concave import log1mexp, mirror, split

np.seterr(all="ignore")


def _cut_L(parts, m, r):
    """L of the law cut off above m; m and r broadcast."""
    F = lambda y: np.minimum(r * (y - m), 0.0)
    L = np.zeros(np.broadcast(m, r).shape)
    for y, n in zip(*parts["x"]):
        L = L + n * np.where(y <= m, np.log(r) + r * (y - m), -np.inf)
    for y, n in zip(*parts["l"]):
        L = L + n * F(y)
    for y, n in zip(*parts["r"]):
        L = L + n * np.where(y < m, log1mexp(F(y)), -np.inf)
    for s, e, n in zip(*parts["i"]):
        L = L + n * np.where(s < m, F(e) + log1mexp(F(s) - F(e)), -np.inf)
    return np.where(np.isnan(L), -np.inf, L)


def _zoom(f, centre, half, rounds=60, k=9):
    """The highest value of f near a point, by grids that close in on it."""
    u = np.linspace(-1, 1, k)
    c, h, top = np.array(centre, float), np.array(half, float), -np.inf
    for _ in range(rounds):
        axes = [ci + hi * u for ci, hi in zip(c, h)]
        G = np.meshgrid(*axes, indexing="ij")
        v = f(*G)
        i = np.unravel_index(np.argmax(v), v.shape)
        if v[i] >= top:
            top, c = v[i], np.array([g[i] for g in G])
        on = np.array([j in (0, k - 1) for j in i])
        h = np.where(on, h * 1.2, h * 0.5)
        if h.max() < 1e-10:
            break
    return top, c


def cut_above(rows):
    parts = split(rows)
    s, e, n = (np.asarray(v, float) for v in rows)
    ends = np.r_[s[np.isfinite(s)], e[np.isfinite(e)]]
    w = max(np.ptp(ends), 1e-3)
    lo = s[np.isfinite(s)].max() if np.isfinite(s).any() else ends.min()
    # m = lo is itself allowed (an exact failure there)
    off = np.r_[0.0, w * np.logspace(-9, 3, 241)]
    lr = np.linspace(-9, 9, 181) - np.log(w)
    G = _cut_L(parts, (lo + off)[:, None], np.exp(lr)[None, :])
    i, j = np.unravel_index(np.argmax(G), G.shape)
    top = (G[i, j], np.array([off[i], lr[j]]))
    if i == 0:
        t = _zoom(lambda q: _cut_L(parts, lo, np.exp(q)), [lr[j]], [0.1])
        if t[0] >= top[0]:
            top = (t[0], np.array([0.0, t[1][0]]))
    f = lambda a, q: _cut_L(parts, lo + np.exp(a), np.exp(q))
    i = max(i, 1)
    j = np.argmax(G[i])
    t = _zoom(f, [np.log(off[i]), lr[j]], [0.12, 0.1])
    if t[0] > top[0]:
        top = (t[0], np.array([np.exp(t[1][0]), t[1][1]]))
    return float(top[0]), float(lo + top[1][0]), float(np.exp(top[1][1]))


def cut_below(rows):
    L, m, r = cut_above(mirror(rows))
    return L, -m, r


def _two_L(parts, m, r1, r2):
    p1, p2 = r2 / (r1 + r2), r1 / (r1 + r2)
    lF = lambda y: np.where(
        y < m, np.log(p1) + r1 * (y - m), np.log1p(-p2 * np.exp(-r2 * np.maximum(y - m, 0)))
    )
    lS = lambda y: np.where(
        y > m, np.log(p2) - r2 * (y - m), np.log1p(-p1 * np.exp(r1 * np.minimum(y - m, 0)))
    )
    L = np.zeros(np.broadcast(m, r1, r2).shape)
    for y, n in zip(*parts["x"]):
        L = L + n * (np.log(r1 * p1) + np.where(y < m, r1 * (y - m), -r2 * (y - m)))
    for y, n in zip(*parts["l"]):
        L = L + n * lF(y)
    for y, n in zip(*parts["r"]):
        L = L + n * lS(y)
    for s, e, n in zip(*parts["i"]):
        a, b, c, d = lF(s), lF(e), lS(s), lS(e)
        L = L + n * np.where(
            a < c,
            b + log1mexp(np.minimum(a - b, -1e-300)),
            c + log1mexp(np.minimum(d - c, -1e-300)),
        )
    return np.where(np.isnan(L), -np.inf, L)


def two_tails(rows):
    parts = split(rows)
    s, e, n = (np.asarray(v, float) for v in rows)
    ends = np.unique(np.r_[s[np.isfinite(s)], e[np.isfinite(e)]])
    w = max(np.ptp(ends), 1e-3)
    ms = np.unique(np.r_[ends, np.concatenate([np.linspace(a, b, 12) for a, b in zip(ends, ends[1:])])])
    lr = np.linspace(-5, 9, 43) - np.log(w)
    G = _two_L(parts, ms[:, None, None], np.exp(lr)[None, :, None], np.exp(lr)[None, None, :])
    prof = G.reshape(len(ms), -1).max(1)
    top = (-np.inf, None)
    for i in np.argsort(-prof)[:6]:
        j, k = np.unravel_index(np.argmax(G[i]), G[i].shape)
        t = _zoom(lambda a, b: _two_L(parts, ms[i], np.exp(a), np.exp(b)), [lr[j], lr[k]], [0.3, 0.3], 40)
        if t[0] > top[0]:
            top = (t[0], np.r_[ms[i], t[1]])
        if ms[i] not in parts["x"][0]:
            t = _zoom(
                lambda m, a, b: _two_L(parts, m, np.exp(a), np.exp(b)),
                np.r_[ms[i], t[1]], [w / 20, 0.2, 0.2], 60,
            )
            if t[0] > top[0]:
                top = t
    return float(top[0]), float(top[1][0]), float(np.exp(top[1][1])), float(np.exp(top[1][2]))
