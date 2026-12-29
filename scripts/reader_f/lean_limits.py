# the limits, the number of Theorem 9 and the shares as TruncatedLimits, TruncatedEndFailure and TruncatedShares.lean define them, beside SurPyval
import warnings, numpy as np, surpyval as sp
from scipy.optimize import minimize_scalar
from surpyval.univariate.parametric.fitters import _truncated_maximum as T
warnings.simplefilter("ignore"); inf = np.inf
def fade(H, x): return 0. if np.isinf(x) else np.exp(-H * x)
def fallch(H, p, q): return (fade(H, p) - fade(H, q)) / H
def fall(H, R):
    s = 0
    for p, q, l, r, n, ex in R:
        if l == -inf: continue
        # (times exp(H l) above and below, against underflow)
        seen = np.exp(-H * (p - l)) if ex else fallch(H, p - l, q - l)
        with np.errstate(divide="ignore"): s += n * (np.log(seen) - np.log(fallch(H, 0., r - l)))
    return s
def split(u, v): return sum(w * np.log(w / (u + v)) for w in (u, v) if w > 0)
def top(R):
    out = [-inf]
    S = max([p for p, q, l, r, n, e in R if p > l], default=-inf); E = min([q for p, q, l, r, n, e in R if q < r], default=inf)
    if S == E and not any(e for *_, e in R):
        out.append(split(sum(n for p, q, l, r, n, e in R if q == S and q < r), sum(n for p, q, l, r, n, e in R if p == S and p > l)))
    if all(not (np.isfinite(p) and np.isfinite(q)) or (l > -inf and r < inf) for p, q, l, r, n, e in R):
        out.append(sum(n * np.log((1. if e else q - p) / (r - l)) for p, q, l, r, n, e in R if l > -inf and r < inf)
                   + split(sum(n for p, q, l, r, n, e in R if l == -inf and r == inf and p == -inf), sum(n for p, q, l, r, n, e in R if l == -inf and r == inf and q == inf)))
    for M in (R, [(-q, -p, -r, -l, n, e) for p, q, l, r, n, e in R]):
        if all(p == -inf for p, q, l, r, n, e in M if l == -inf) and any(l > -inf for _, _, l, *_ in M):
            g = np.exp(np.linspace(-14, 5, 400)); v = [fall(h, M) for h in g]; i = int(np.nanargmax(v)); a, b = np.log(g[max(i - 1, 0)]), np.log(g[min(i + 1, 399)])
            o = minimize_scalar(lambda t: -fall(np.exp(t), M), bounds=(a, b), method="bounded", options=dict(xatol=1e-12)); out.append(max(-o.fun, v[i]))
    return max(out), S, E
r = np.random.default_rng(20261229); k = bad = und = 0; w = 0.; kinds = {}
while k < 600:
    n = int(r.integers(1, 6)); R = []; ages = np.arange(1., 8.)
    for _ in range(n):
        e = np.sort(r.choice(ages, 4, replace=False)); kind = int(r.integers(0, 4)); l = e[0] if r.random() < .5 else -inf; h = e[3] if r.random() < .5 else inf
        p, q = [(e[1], e[1]), (e[1], h), (l, e[1]), (e[1], e[2])][kind]
        if kind and p == l and q == h: continue
        R.append((p, q, l, h, float(r.integers(1, 4)), kind == 0))
    if not R: continue
    mine, S, E = top(R)
    if not (S > E or (S == E and not any(e for *_, e in R))): continue
    rows = T.Rows(*(np.array([x[i] for x in R]) for i in range(6)))
    L = T.number_to_beat(rows, False); k += 1; kinds[L.kind] = kinds.get(L.kind, 0) + 1
    if mine == L.log_likelihood == -inf: continue
    d = abs(mine - L.log_likelihood) / max(1, abs(mine)); w = max(w, d)
    if not d < 1e-7: bad += 1; print(R, mine, L)
print("limits", k, kinds, "worst %.1e" % w, "apart", bad)
# the number of Theorem 9, with the hazard ratio of Theorem 21
k = 0; w = 0.
for t in range(4000):
    R = []; ages = np.arange(1., 9.)
    for _ in range(int(r.integers(2, 6))):
        e = np.sort(r.choice(ages, 4, replace=False)); kind = int(r.integers(0, 4)); l = e[0] if r.random() < .5 else -inf; h = e[3] if r.random() < .5 else inf
        p, q = [(e[1], e[1]), (e[1], h), (l, e[1]), (e[1], e[2])][kind]
        if kind == 0 and r.random() < .6: h = e[1]
        if kind and p == l and q == h: continue
        R.append((p, q, l, h, float(r.integers(1, 4)), kind == 0))
    if not R: continue
    S = max([p for p, q, l, h, n, e in R if p > l], default=-inf); E = min([q for p, q, l, h, n, e in R if q < h], default=inf)
    if not S > E: continue
    hr = float(r.choice([1., .4, 2.5])); early = sum(n * (E - p) for p, q, l, h, n, e in R if e and p == h and p < E); late = sum(n * (p - max(l, E)) for p, q, l, h, n, e in R if p > l and p > E)
    if not early > 0: continue
    gain, net = T._net_gain(T.Rows(*(np.array([x[i] for x in R]) for i in range(6))), hr, False); k += 1; w = max(w, abs(gain - early), abs(net - (early - hr * late)))
print("theorem 9", k, "worst %.1e" % w)
# shares: ff = f0 + (p - f0) F, so w0 = f0, wi = 1 - p, w = p - f0
from scipy.stats import norm
k = 0; w = 0.; miss = {}
law = {"Weibull": lambda z: -np.expm1(-np.exp(z)), "LogNormal": norm.cdf, "LogLogistic": lambda z: 1 / (1 + np.exp(-z))}
den = {"Weibull": lambda z: np.exp(z - np.exp(z)), "LogNormal": norm.pdf, "LogLogistic": lambda z: np.exp(-z) / (1 + np.exp(-z)) ** 2}
for name in law:
    for t in range(60):
        zi, lfp = [(True, False), (False, True), (True, True)][t % 3]; rows = []
        for _ in range(int(r.integers(4, 9))):
            e = np.sort(r.uniform(.5, 9.5, 4)); kind = int(r.integers(0, 4)); lo = e[0] if r.random() < .4 else -inf; hi = e[3] if r.random() < .4 else inf
            if zi and r.random() < .3: rows.append(("zero", 0., 0., -inf, hi, int(r.integers(1, 4))))
            else: rows.append((kind, e[1], e[2], lo, hi, int(r.integers(1, 4))))
        two = any(q[0] == 3 for q in rows)
        x = np.array([[q[1], q[2] if q[0] == 3 else q[1]] for q in rows]) if two else np.array([q[1] for q in rows]); c = np.array([0 if q[0] in ("zero", 0) else [0, 1, -1, 2][q[0]] for q in rows])
        kw = dict(x=x, c=c, n=np.array([q[5] for q in rows]), tl=np.array([q[3] for q in rows]), tr=np.array([q[4] for q in rows]))
        try: m = getattr(sp, name).fit(**kw, zi=zi, lfp=lfp)
        except Exception as ex: miss[type(ex).__name__] = miss.get(type(ex).__name__, 0) + 1; continue
        f0 = r.uniform(.05, .3) if zi else 0.; p = r.uniform(.5, .95) if lfp else 1.
        th = [r.uniform(2, 8) if name != "LogNormal" else r.uniform(.7, 2), r.uniform(.6, 3)]
        a, b = (th[1], -th[1] * np.log(th[0])) if name != "LogNormal" else (1 / th[1], -th[0] / th[1])
        full = th + ([p] if lfp else []) + ([f0] if zi else [])
        try: got = float(m.log_likelihood_at(full))
        except Exception as ex: miss["at " + type(ex).__name__] = miss.get("at " + type(ex).__name__, 0) + 1; continue
        up = lambda y: 0. if y == -inf else 1. if y == inf else law[name](a * np.log(y) + b); W0, Wi = f0, 1 - p; W = 1 - W0 - Wi
        ch = lambda p, q: W * (up(q) - up(p)) + (W0 if p == -inf else 0) + (Wi if q == inf else 0); ll = 0
        for kind, u, v, lo, hi, n in rows:
            s = W0 if kind == "zero" else W * a * den[name](a * np.log(u) + b) / u if kind == 0 else ch(u, hi) if kind == 1 else ch(lo, u) if kind == 2 else ch(u, v)
            ll += n * (np.log(s) - np.log(ch(lo, hi)))
        k += 1; w = max(w, abs(got - ll) / max(1, abs(ll)))
        if abs(got - ll) > 1e-7 * max(1, abs(ll)): print(name, zi, lfp, got, ll)
print("shares", k, "worst %.1e" % w, "not fitted", miss)
