# the Gompertz as TruncatedGomp.lean defines it, and the limits of TruncatedGompLimits.lean, beside SurPyval
import warnings, numpy as np, surpyval as sp
from scipy.optimize import minimize, minimize_scalar
from scipy.integrate import quad
warnings.simplefilter("ignore"); np.seterr(all="ignore"); inf = np.inf
r = np.random.default_rng(20261230)
haz = lambda a, h, x: h * x if a == 0 else h / a * np.expm1(a * x)
surv = lambda a, h, x: 0. if x == inf else np.exp(-haz(a, h, x))
def diff(a, h, p, q):   # log of (surv p - surv q)
    if q == inf: return -haz(a, h, p)
    return -haz(a, h, p) + np.log(-np.expm1(haz(a, h, p) - haz(a, h, q)))
def line(rows, a, h):
    s = 0.
    for kind, x, y, l, u, n in rows:
        top = np.log(h) + a * x - haz(a, h, x) if kind == 0 else diff(a, h, x, u) if kind == 1 else diff(a, h, l, x) if kind == 2 else diff(a, h, x, y)
        s += n * (top - diff(a, h, l, u))
    return s
split = lambda u, v: (u * np.log(u / (u + v)) if u else 0.) + (v * np.log(v / (u + v)) if v else 0.)
def ends(q):
    kind, x, y, l, u, n = q
    return (x, x) if kind == 0 else (x, u) if kind == 1 else (l, x) if kind == 2 else (x, y)
def grow(a, s, t):
    d = t - s; return a * s + (np.log(d) if abs(a * d) < 1e-12 else np.log(np.expm1(a * d) / a) if a * d < 700 else a * d - np.log(a))
def top(rows):
    E = [ends(q) for q in rows]; W = [(q[3], q[4]) for q in rows]; N = [q[5] for q in rows]; out = [-inf]
    s = max([e[0] for e, w in zip(E, W) if w[0] < e[0]], default=-inf); f = min([e[1] for e, w in zip(E, W) if e[1] < w[1]], default=inf)
    known = any(q[0] == 0 for q in rows)
    if s == f and not known: out.append(split(sum(n for e, w, n in zip(E, W, N) if e[1] == s < w[1]), sum(n for e, w, n in zip(E, W, N) if w[0] < s == e[0])))
    if all(e[1] == inf for e, w in zip(E, W) if w[1] == inf):
        v = lambda a: sum(n * ((a * e[0] if q[0] == 0 else grow(a, *e)) - grow(a, *w)) for q, e, w, n in zip(rows, E, W, N) if w[1] < inf)
        out.append(max(-minimize_scalar(lambda a: -v(a), bounds=(c - 4, c + 4), method="bounded", options=dict(xatol=1e-10)).fun for c in range(-60, 61, 4)))
    run = [(w[0], n) for e, w, n in zip(E, W, N) if w[0] < e[0] and e[1] == inf]; found = [(w[0], n) for e, w, n in zip(E, W, N) if e[0] == w[0] and w[1] == inf]
    if all(e[1] == inf for e, w in zip(E, W) if w[0] < e[0]) and max([l for l, _ in found], default=-inf) <= min([l for l, _ in run], default=inf):
        both = {l for l, _ in found} & {l for l, _ in run}
        out.append(split(sum(n for l, n in found if l in both), sum(n for l, n in run if l in both)) if both else 0.)
    return s, f, known, max(out)
k = miss = none = 0; worst = 0.; same = []; bad = 0
for t in range(300):
    rows = []
    for i in range(int(r.integers(2, 6))):
        e = np.sort(r.choice(np.arange(1, 9), 4, replace=False)).astype(float); kind = int(r.choice(4, p=[.2, .3, .3, .2]))
        rows.append((kind, e[1], e[2], e[0] if r.random() < .5 else 0., e[3] if r.random() < .5 else inf, int(r.integers(1, 4))))
    two = any(q[0] == 3 for q in rows)
    x = np.array([[q[1], q[2] if q[0] == 3 else q[1]] for q in rows]) if two else np.array([q[1] for q in rows])
    kw = dict(x=x, c=np.array([[0, 1, -1, 2][q[0]] for q in rows]), n=np.array([q[5] for q in rows]), tl=np.array([q[3] for q in rows]), tr=np.array([q[4] for q in rows]))
    s, f, known, T = top(rows)
    if not (s > f or s == f and not known): has = False          # one time explains every row
    else:
        best = -inf
        # a rate below exp(-600) has few digits left as a double
        for a0 in (-3., -1., -.3, 0., .3, 1., 3.):
            for h0 in (-6., -2., 0.):
                o = minimize(lambda p: 1e9 if p[1] < -600 else -(lambda v: v if np.isfinite(v) else -1e9)(line(rows, p[0], np.exp(p[1]))), [a0, h0 - max(a0, 0) * 4], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000)); best = max(best, -o.fun)
        has = None if abs(best - T) < 1e-6 else best > T
        if best < T - 1e-3: none += 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); told = False
        try: m = sp.Gompertz.fit(**kw); got = True; told = any("limit" in str(z.message) for z in w)
        except Exception as ex: got = False; why = type(ex).__name__
    if got:
        for a, h in ((r.uniform(-1, 1), r.uniform(.05, 1)), (0. + 1e-9, .3)):
            names = list(sp.Gompertz.parameter_names); g = float(m.log_likelihood_at([a, h])); v = line(rows, a, h); worst = max(worst, abs(g - v) / max(1, abs(v)))
        k += 1
    same.append((has if has is None else bool(has), 'fits, says none is highest' if told else 'fits' if got else 'refuses'))
    if has is not None and has != got: bad += 1; print(t, "Lean's rule", has, "the package", got, "" if got else why, rows)
print(names, k, "worst %.1e" % worst); print({c: same.count(c) for c in set(same)}, "differ", bad)
