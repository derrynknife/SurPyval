# the rule of Theorem 15 (a) as TruncatedSaundersLimits.lean has it, beside what SurPyval does
import warnings, numpy as np, surpyval as sp
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_ndtr
warnings.simplefilter("ignore"); np.seterr(all="ignore"); inf = np.inf
r = np.random.default_rng(20261231)
place = lambda u, v, x: -inf if x == 0 else inf if x == inf else u * np.sqrt(x) - v / np.sqrt(x)
def lcdf(z): return -inf if z == -inf else 0. if z == inf else float(log_ndtr(z))
def diff(a, b):   # log (Phi(b) - Phi(a))
    if a > 0: a, b = -b, -a
    p, q = lcdf(a), lcdf(b)
    return q + np.log(-np.expm1(p - q)) if q > p else -inf
def ends(q):
    kind, x, y, l, u, n = q
    return (x, x) if kind == 0 else (x, u) if kind == 1 else (l, x) if kind == 2 else (x, y)
def lik(rows, u, v):
    s = 0.
    for q in rows:
        (p, e), l, w, n = ends(q), q[3], q[4], q[5]
        t = -place(u, v, p) ** 2 / 2 - np.log(2 * np.pi) / 2 + np.log((u * np.sqrt(p) + v / np.sqrt(p)) / 2) if q[0] == 0 else diff(place(u, v, p), place(u, v, e))
        s += n * (t - diff(place(u, v, l), place(u, v, w)))
    return s if np.isfinite(s) else -1e9
split = lambda u, v: (u * np.log(u / (u + v)) if u else 0.) + (v * np.log(v / (u + v)) if v else 0.)
def one(f):
    g = np.linspace(-14, 14, 113); i = int(np.argmax([f(x) for x in g]))
    return max(-minimize_scalar(lambda x: -f(x), bounds=(g[max(i - 1, 0)], g[min(i + 1, 112)]), method="bounded", options=dict(xatol=1e-11)).fun, f(-14), f(14))
def top(rows):
    E = [ends(q) for q in rows]; W = [(q[3], q[4]) for q in rows]; N = [q[5] for q in rows]
    s = max([e[0] for e, w in zip(E, W) if w[0] < e[0]], default=-inf); f = min([e[1] for e, w in zip(E, W) if e[1] < w[1]], default=inf); known = any(q[0] == 0 for q in rows)
    out = [one(lambda x: lik(rows, np.exp(x), 0.)), one(lambda x: lik(rows, 0., np.exp(x)))]
    if s == f and not known: out.append(split(sum(n for e, w, n in zip(E, W, N) if e[1] == s < w[1]), sum(n for e, w, n in zip(E, W, N) if w[0] < s == e[0])))
    if all(w[0] > 0 and w[1] < inf for q, e, w in zip(rows, E, W) if e[0] > 0 and e[1] < inf):
        def c(d):
            pl = lambda x: d * np.sqrt(x) - (1 - d) / np.sqrt(x); o = 0.
            for q, e, w, n in zip(rows, E, W, N):
                if w[0] > 0 and w[1] < inf: o += n * (np.log((d * np.sqrt(e[0]) + (1 - d) / np.sqrt(e[0])) / 2 if q[0] == 0 else pl(e[1]) - pl(e[0])) - np.log(pl(w[1]) - pl(w[0])))
                elif w[0] == 0 and w[1] == inf: o += n * np.log(.5)
            return o
        out.append(max(c(0.), c(1.), max(c(d) for d in np.linspace(0, 1, 2001))))
    return s, f, known, max(out)
same = []
for t in range(200):
    rows = []
    for i in range(int(r.integers(2, 6))):
        e = np.sort(r.choice(np.arange(1, 9), 4, replace=False)).astype(float); kind = int(r.choice(4, p=[.3, .3, .2, .2]))
        rows.append((kind, e[1], e[2], e[0] if r.random() < .5 else 0., e[3] if r.random() < .5 else inf, int(r.integers(1, 4))))
    two = any(q[0] == 3 for q in rows)
    x = np.array([[q[1], q[2] if q[0] == 3 else q[1]] for q in rows]) if two else np.array([q[1] for q in rows])
    kw = dict(x=x, c=np.array([[0, 1, -1, 2][q[0]] for q in rows]), n=np.array([q[5] for q in rows]), tl=np.array([q[3] for q in rows]), tr=np.array([q[4] for q in rows]))
    s, f, known, T = top(rows); best = -inf
    if not (s > f or s == f and not known): has = "one time"
    else:
        for a0 in (.3, 1., 3.):
            for b0 in (1., 3., 6., 20.):
                o = minimize(lambda p: 1e9 if max(abs(p[0]), abs(p[1])) > 14 else -lik(rows, *np.exp(p)), [-np.log(a0) - np.log(b0) / 2, np.log(b0) / 2 - np.log(a0)], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000)); best = max(best, -o.fun)
        has = "not clear" if abs(best - T) < 1e-7 else "a member is above" if best > T else "the limit is above"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); told = False
        try: m = sp.BirnbaumSaunders.fit(**kw); told = any("aximum" in str(z.message) for z in w); got = "fits and warns" if told else "fits"; at = float(m.log_likelihood_at(m.params)) if 0 else 0
        except Exception as ex: got = "refuses " + type(ex).__name__
    same.append((has, got))
    if (has, got) in (("a member is above", "fits and warns"), ("the limit is above", "fits"), ("not clear", "fits")) or has == "a member is above" and got.startswith("refuses"):
        print(t, has, got, "best - limit %.2e" % (best - T), None if got.startswith("ref") else m.params, [str(z.message)[:160] for z in w][:1], rows)
print({c: same.count(c) for c in sorted(set(same))})
