# TruncatedLateNormalBeside.lean's numbers in raw units, in 60 digits, beside one_peak.short_of_the_peak (own seed)
import warnings, numpy as np, mpmath as mp, surpyval as sp
from surpyval.univariate.parametric.fitters import one_peak as O
warnings.simplefilter("ignore"); mp.mp.dps = 60; inf = np.inf; r = np.random.default_rng(777001)
def haz(z): return mp.npdf(z) / (mp.erfc(z / mp.sqrt(2)) / 2)
def lean(rows, m, s):
    b, c = 1 / mp.mpf(s), -mp.mpf(m) / mp.mpf(s); Sb = Sc = Bb = Bc = Cc = mp.mpf(0)
    h1 = lambda z: haz(z) * (haz(z) - z)
    for y, u, n, f in rows:
        z = b * y + c; Sb += f * (1 / b + y * (haz(z) - z)) - n * y * haz(z); Sc += f * (haz(z) - z) - n * haz(z)
        Bb += f * (-1 / b**2 + y * y * (h1(z) - 1)) - n * y * y * h1(z); Bc += f * y * (h1(z) - 1) - n * y * h1(z); Cc += f * (h1(z) - 1) - n * h1(z)
        if u is not None: v = b * u + c; Sb += n * u * haz(v); Sc += n * haz(v); Bb += n * u * u * h1(v); Bc += n * u * h1(v); Cc += n * h1(v)
    det = Bb * Cc - Bc**2
    if not (Bb < 0 and det > 0): return None
    size = lambda x, y: mp.sqrt((-Cc * x * x + 2 * Bc * x * y - Bb * y * y) / det)
    short, off = size(Sb, Sc), size(1, 0) / b
    third = mp.mpf("2.8") * sum(f for *_, f in rows) * off**3 + mp.mpf("0.3") * sum((n - f) * size(y, 1)**3 + (n * size(u, 1)**3 if u is not None else 0) for y, u, n, f in rows)
    if not (10 * short * off < 0.1 and short + third * (10 * short)**2 / 2 <= 5 * short): return None
    return short**2 / 2 / (1 - third * 10 * short)
def lik(rows, m, s):
    L = lambda x: mp.log(mp.erfc((x - m) / s / mp.sqrt(2)) / 2)
    return sum(n * ((mp.log(mp.npdf((y - m) / s) / s) if f else L(y)) - (L(u) if u is not None else 0)) for y, u, n, f in rows)
both = none = differ = 0; worst = 0; below = 0; tried = 0
while tried < 250:
    k = int(r.integers(3, 12)); m0, s0 = r.uniform(-20, 20), 10 ** r.uniform(-1, 1); y = m0 + s0 * r.normal(size=k); c = (r.random(k) < .3).astype(int); st = np.where(r.random(k) < .6, y - s0 * r.exponential(1.5, k), -inf); n = r.integers(1, 5, k).astype(float)
    if not (c == 0).any(): continue
    rows = [(mp.mpf(float(a)), None if b == -inf else mp.mpf(float(b)), mp.mpf(float(w)), mp.mpf(float(w)) if d == 0 else mp.mpf(0)) for a, b, w, d in zip(y, st, n, c)]
    try: best = O.prove_one_peak(sp.Normal, sp.SurpyvalData(y, c=c, n=n, tl=st), [y.mean(), y.std() + 1e-9])
    except Exception: best = None
    if best is None: continue
    tried += 1; top = best[0]; e = 10 ** r.uniform(-9, -.5); p = [top[0] + e * top[1] * r.normal(), top[1] * np.exp(e * r.normal())]
    t = O._scaled((y[c == 0], n[c == 0]), (y[c == 1], n[c == 1]), (st, n)); at = np.array([t.width, t.centre - p[0]]) / p[1]
    code = O._short_by(t, at)[0]; me = lean(rows, *p)
    if (code is None) != (me is None): differ += 1; print("differ", e, code, me); continue
    if code is None: none += 1; continue
    both += 1
    if me > 1e-9: worst = max(worst, abs(code / float(me) - 1))
    gap = lik(rows, mp.mpf(float(top[0])), mp.mpf(float(top[1]))) - lik(rows, mp.mpf(p[0]), mp.mpf(p[1])); below += gap <= me + mp.mpf(10)**-12
print("both", both, "neither", none, "differ", differ, "gap apart %.1e" % worst, "the peak is within the gap", below, "of", both)
