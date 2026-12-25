"""python test_ranges_b.py: part 2 against part 1 where both apply, the likelihood and its slopes against mpmath, and the two sides of B."""
import collections
import late, ranges as rg, test_late as tl, numpy as np, mpmath as mp
from ranges import Rows, inf
rng = np.random.default_rng(1); w = 0; T = collections.Counter(); gap = {}
def sample(rng, p, pnew):
    n = rng.integers(p+3, p+9); kind = rng.choice(4, n, p=[.35, .25, .2, .2]); kind[0] = 0; age = rng.integers(1, 12, n); a = rng.integers(1, 12, n); b = rng.integers(1, 12, n)
    l = np.log(age); s = np.where(kind <= 1, np.log(age+a), np.where(kind == 2, l, np.log(age+a))); e = np.where(kind == 0, s, np.where(kind == 1, inf, np.where(kind == 2, np.log(age+a), np.log(age+a+b))))
    new = rng.random(n) < pnew; l = np.where(new, -inf, l); s = np.where(new & (kind == 2), -inf, s); return Rows(s, e, l, np.column_stack([np.ones(n)]+[rng.integers(0, 3, n) for _ in range(p)]))
# same B and likelihood as part 1 where both apply
for i in range(300):
    D = tl.sample(rng, i % 3, .15*(i % 2)); 
    if np.linalg.matrix_rank(D.X) < D.X.shape[1]: continue
    R = Rows(D.y, np.where(D.d, D.y, inf), D.l, D.X); b = 10**rng.uniform(-3, 1); c = rng.normal(size=D.X.shape[1])*2
    for link in ("cloglog", "probit"):
        x, y = late.loglik(D, link, b, c)[0], rg.value(R, link, b, c); w = max(w, abs(x-y)/(1+abs(x)) if np.isfinite(x) else 0)
        if (late.mix(D) is None) != (rg.mix(R) is None): print('mix differs')
        if late.mix(D) is None: x, y = late.bound(D, link)[:2], rg.bound(R, link)[:2]; T['same B' if x[0] == y[0] or abs(x[0]-y[0]) < 1e-8*(1+abs(x[0])) else 'B differs'] += 1
print('part 1 against part 2: likelihood', w, dict(T))
# likelihood and slopes against mpmath
mp.mp.dps = 260; m = mp.mpf; w = [0, 0]
for _ in range(60):
    D = sample(rng, 1, .2); b = 10**rng.uniform(-4, 1); c = rng.normal(size=2)*10**rng.uniform(-1, 3.5)*np.array([1, .3])
    for link in ("cloglog", "probit"):
        if link == "cloglog": c = np.clip(c, -5, 5); b = min(b, 2)
        S = (lambda z: mp.erfc(z/mp.sqrt(2))/2) if link == "probit" else (lambda z: mp.exp(-mp.exp(z)))
        def L(b, c):
            t = m(0)
            for i in range(len(D.s)):
                u = c[0]+c[1]*m(D.X[i, 1]); Z = lambda v: b*m(v)+u; Sl = 1 if D.new[i] else S(Z(D.l[i])); z = Z(D.s[i]) if np.isfinite(D.s[i]) else None
                t += mp.log(((b*(mp.npdf(z) if link == "probit" else mp.exp(z-mp.exp(z)))) if D.F[i] else (1 if z is None else S(z))-(S(Z(D.e[i])) if D.J[i] else 0))/Sl)
            return t
        B, C = m(b), [m(x) for x in c]; t, gb, gc = rg.value(D, link, b, c, True); T = L(B, C); w[0] = max(w[0], abs(float(T)-t)/(1+abs(t))); h = m(10)**-25
        G = [(L(B+h, C)-L(B-h, C))/(2*h), (L(B, [C[0]+h, C[1]])-L(B, [C[0]-h, C[1]]))/(2*h), (L(B, [C[0], C[1]+h])-L(B, [C[0], C[1]-h]))/(2*h)]; w[1] = max([w[1]]+[abs(float(x)-y)/(1+abs(float(x))) for x, y in zip(G, (gb, *gc))])
print('likelihood and slopes, worst relative difference from mpmath', w)
T = collections.Counter()
for i in range(400):
    D = sample(rng, i % 3, [0, .15][i % 2])
    if np.linalg.matrix_rank(D.X) < D.X.shape[1]: continue
    for link in ("cloglog", "probit"):
        try: v = rg.verdict(D, link)
        except ValueError as e: T[link, str(e)] += 1; continue
        T[link, v[0], v[2]] += 1
        if np.isfinite(v[1]) or v[2] in ("slope", "no rise", "a unit at rate 0"): r = rg.bound(D, link); gap[link] = max(gap.get(link, 0), (r[1]-r[0])/(1+abs(r[0]))); 
for k, v in sorted(T.items()): print(k, v)
print('gap', gap)
# far out, b to 1e-9 and c to 1e9
def L(D, link, b, c, digits):
    mp.mp.dps = digits; m = mp.mpf; b = m(b); t = m(0); lS = (lambda z: mp.log(mp.erfc(z/mp.sqrt(2))/2)) if link == "probit" else (lambda z: -mp.exp(z))
    def tail(z): # log S by the asymptotic series far out
        if z < 60: return lS(z)
        s = m(1); a = m(1)
        for k in range(1, 40): a *= -(2*k-1)/z**2; s += a
        return -z*z/2-mp.log(z)-mp.log(2*mp.pi)/2+mp.log(s)
    lS2 = tail if link == "probit" else lS
    for i in range(len(D.s)):
        u = mp.fsum(m(x)*m(y) for x, y in zip(D.X[i], c)); Z = lambda v: b*m(v)+u; base = 0 if D.new[i] else lS2(Z(D.l[i]))
        if D.F[i]: z = Z(D.s[i]); t += mp.log(b)+(-z*z/2-mp.log(2*mp.pi)/2 if link == "probit" else z-mp.exp(z))-base
        else:
            a = 0 if not np.isfinite(D.s[i]) else lS2(Z(D.s[i])); t += a-base
            if D.J[i]: t += mp.log(-mp.expm1(lS2(Z(D.e[i]))-a))
    return t
if __name__ == "__main__":
    print('far out:'); rng = np.random.default_rng(3); w = {}
    for k in range(200):
        D = sample(rng, 1, .15); b = 10**rng.uniform(-9, 2); k_ = rng.normal(size=2)*np.array([1, .3]); k_[0] = abs(k_[0]); c = k_/b if k % 2 else k_*10**rng.uniform(0, 9)
        x, y = float(L(D, "probit", b, c, 120)), rg.value(D, "probit", b, c)
        if np.isfinite(x) and abs(x) < 1e12: e = abs(x-y)/(1+abs(x)); w[k % 2] = max(w.get(k % 2, (0,)), (e, x, y, b, c.tolist()))
    print(w)
