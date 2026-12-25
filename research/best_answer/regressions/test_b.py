"""python test_b.py: the likelihood against mpmath, and how far apart the two sides of B are."""
import mpmath as mp
from test_late import *
if __name__ == "__main__":
    rng = np.random.default_rng(0); mp.mp.dps = 60; m = mp.mpf; w = {"probit": 0, "cloglog": 0}
    for _ in range(300):
        D = sample(rng, 2, .3); b = 10**rng.uniform(-4, 1.5); c = rng.normal(size=3)*10**rng.uniform(-1, 4)*np.array([1, .3, .3])
        for link in w:
            if link == "cloglog": c = np.clip(c, -5, 5); b = min(b, 3)
            S = (lambda z: mp.erfc(z/mp.sqrt(2))/2) if link == "probit" else (lambda z: mp.exp(-mp.exp(z))); t = m(0)
            for i in range(len(D.y)):
                u = mp.fsum(m(x)*m(v) for x, v in zip(D.X[i], c)); z = m(b)*m(D.y[i])+u
                t += (mp.log(b)+(-z*z/2-mp.log(2*mp.pi)/2 if link == "probit" else z-mp.exp(z)) if D.d[i] else mp.log(S(z)))-(0 if D.new[i] else mp.log(S(m(b)*m(D.l[i])+u)))
            w[link] = max(w[link], abs(float(t)-loglik(D, link, b, c)[0])/(1+abs(float(t))))
    print("likelihood, worst relative difference from mpmath", w)
    n = 0; gap = {"probit": 0, "cloglog": 0}; no = 0
    for i in range(2000):
        D = sample(rng, i % 4, [0, .2][i//4 % 2])
        if np.linalg.matrix_rank(D.X) < D.X.shape[1]: continue
        try: mixed = mix(D) is not None
        except ValueError: no += 1; continue
        if mixed: continue
        for link in gap:
            r = bound(D, link)
            if r[1] > -inf: n += 1; gap[link] = max(gap[link], (r[1]-r[0])/(1+abs(r[0])), (r[0]-r[1])/(1+abs(r[0])))
    print(n, "values of B, 0 to 3 covariates; largest relative gap between the two sides", gap, "; programme without an answer", no)
