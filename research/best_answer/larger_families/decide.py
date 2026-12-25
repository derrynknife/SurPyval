"""Whether a GeneralizedGamma or a GeneralizedF has a best answer on rows
without windows, by B and the profile over the shapes.

For a fixed shape the best location and scale are one concave problem
(concave.py), so what is left is a search over one shape for the
GeneralizedGamma and over two for the GeneralizedF.
"""
import numpy as np
from scipy.optimize import minimize

from concave import LogF, LogGamma, best, mirror, split
from limits import cut_above, cut_below, two_tails

GRID = np.exp(np.linspace(-8, 10, 31))
FAR = (-6, 9)  # shapes past these are their limit laws to the eye


def verdict(L, B):
    """True, False, or None where the two are level to 1e-9: then either many
    laws are best, or L nears B from one side by less than doubles show."""
    return None if abs(L - B) <= 1e-9 else bool(L > B)


def flat(rows):
    """L of the best flat law; -inf unless every row is pass/fail."""
    p = split(rows)
    if len(p["x"][0]) or len(p["i"][0]):
        return -np.inf
    f, g = p["l"][1].sum(), p["r"][1].sum()
    return float(f * np.log(f / (f + g)) + g * np.log(g / (f + g)))


def _refine(f, x, step, rounds=22, far=(-8, 11)):
    """Climb from x in the logs of the shapes; f takes rows of shapes."""
    x = np.array(x, float)
    d = len(x)
    u = np.stack(np.meshgrid(*[[-1.0, -0.5, 0, 0.5, 1.0]] * d, indexing="ij"), -1).reshape(-1, d)
    top = -np.inf
    for _ in range(rounds):
        P = np.clip(x + step * u, far[0], far[1])
        v = f(P)
        i = np.argmax(v)
        if v[i] > top:
            top, x = v[i], P[i]
            edge = np.abs(u[i]).max() == 1  # keep the step
        else:
            edge = False
        step *= 1.0 if edge else 0.4
        if step < 1e-5:
            break
    return top, x


def gamma_profile(rows):
    """The best member: (L, sign of Q, k, beta, c) on y or its mirror."""
    out = []
    for sign, R in ((1, rows), (-1, mirror(rows))):
        L = best(LogGamma(GRID), R)[0]
        f = lambda P: best(LogGamma(np.exp(P[:, 0])), R)[0]
        tops = [i for i in range(len(L)) if L[i] >= L[max(i - 1, 0)] and L[i] >= L[min(i + 1, len(L) - 1)]]
        for i in sorted(tops, key=lambda i: -L[i])[:3]:
            v, x = _refine(f, [np.log(GRID[i])], 0.6)
            out.append((float(v), sign, float(np.exp(x[0]))))
    v, sign, k = max(out)
    _, b, c = best(LogGamma([k]), rows if sign > 0 else mirror(rows))
    return v, sign, k, float(b[0]), float(c[0])


def generalized_gamma(rows):
    up, down, V = cut_above(rows), cut_below(rows), flat(rows)
    B = max(up[0], down[0], V)
    m = gamma_profile(rows)
    return dict(B=B, up=up, down=down, flat=V, member=m, exists=verdict(m[0], B))


def generalized_f(rows, gg=None):
    gg = gg or generalized_gamma(rows)
    two = two_tails(rows)
    B = max(two[0], gg["B"], gg["member"][0])
    g = np.linspace(-6, 9, 16)
    a, b = (v.ravel() for v in np.meshgrid(g, g, indexing="ij"))
    f = lambda P: best(LogF(np.exp(P[:, 0]), np.exp(P[:, 1])), rows)[0]
    L = f(np.stack([a, b], 1)).reshape(16, 16)
    pad = np.pad(L, 1, constant_values=-np.inf)
    near = np.max([np.roll(np.roll(pad, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)[1:-1, 1:-1]
    tops = np.argwhere(L >= near)
    tops = sorted(tops.tolist(), key=lambda t: -L[t[0], t[1]])[:6]
    found = sorted((_refine(f, [g[i], g[j]], 0.7, 12, FAR) for i, j in tops), key=lambda t: -t[0])
    v, x = found[0]
    for _, x0 in found[:2]:  # along ridges that the pattern above cannot follow
        r = minimize(
            lambda p: -f(np.clip(p, *FAR)[None, :])[0], x0, method="Nelder-Mead",
            options=dict(maxiter=160, xatol=1e-5, fatol=1e-10),
        )
        if -r.fun > v:
            v, x = -r.fun, np.clip(r.x, *FAR)
    return dict(B=B, two=two, gg=gg["member"], member=(float(v), *np.exp(x)), exists=verdict(v, B))
