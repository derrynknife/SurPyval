# the Gamma, the Beta, the InverseGaussian and the BirnbaumSaunders as TruncatedTilt.lean and TruncatedPlanes.lean define them, beside SurPyval
import warnings, numpy as np, surpyval as sp
from scipy.integrate import quad
from scipy.stats import norm
warnings.simplefilter("ignore"); inf = np.inf
A = {"Gamma": lambda y: y, "Beta": lambda y: y - np.logaddexp(0, y), "InverseGaussian": lambda y: -np.exp(-y)}
C = {"Gamma": np.exp, "Beta": lambda y: np.logaddexp(0, y), "InverseGaussian": np.exp}
W = {"Gamma": lambda y: 0., "Beta": lambda y: 0., "InverseGaussian": lambda y: -y / 2}
r = np.random.default_rng(20261229)
def cuts(p, q, f):
    # the integral in pieces about the highest point of the density
    g = np.linspace(-60, 60, 24001); v = f(g); m = g[int(np.argmax(v))]; top = float(np.max(v))
    lo, hi = max(p, m - 60), min(q, m + 60); pts = sorted({lo, hi, *[t for t in (m - 20, m - 8, m - 3, m - 1, m, m + 1, m + 3, m + 8, m + 20) if lo < t < hi]})
    return sum(quad(lambda y: np.exp(f(y) - top), a, b, epsabs=0, epsrel=1e-12, limit=200)[0] for a, b in zip(pts, pts[1:])), top
for name in ("Gamma", "Beta", "InverseGaussian", "BirnbaumSaunders"):
    k = 0; worst = 0.; miss = 0
    for t in range(40):
        rows = []
        for i in range(int(r.integers(3, 7))):
            e = np.sort(r.uniform(.05, .95, 4)) * (1. if name == "Beta" else 10.); kind = int(r.integers(0, 4)); rows.append((kind, e[1], e[2], e[0] if r.random() < .5 else 0., e[3] if r.random() < .5 else inf, int(r.integers(1, 4))))
        two = any(q[0] == 3 for q in rows)
        x = np.array([[q[1], q[2] if q[0] == 3 else q[1]] for q in rows]) if two else np.array([q[1] for q in rows])
        kw = dict(x=x, c=np.array([[0, 1, -1, 2][q[0]] for q in rows]), n=np.array([q[5] for q in rows]), tl=np.array([q[3] for q in rows]), tr=np.array([q[4] for q in rows]))
        try: m = getattr(sp, name).fit(**kw)
        except Exception as ex: miss += 1; continue
        th = [r.uniform(.5, 5), r.uniform(.3, 3)]
        if name in ("InverseGaussian", "BirnbaumSaunders"): th = [r.uniform(1, 8), r.uniform(.5, 8)] if name == "InverseGaussian" else [r.uniform(.2, 1.5), r.uniform(1, 8)]
        names = list(getattr(sp, name).parameter_names)
        got = float(m.log_likelihood_at(th)); L = (lambda v: -inf if v <= 0 else inf if v == inf or v >= 1 and name == "Beta" else np.log(v / (1 - v))) if name == "Beta" else (lambda v: -inf if v <= 0 else inf if v == inf else np.log(v)); ll = 0.
        if name == "BirnbaumSaunders":
            al, be = th; u, v = 1 / (al * np.sqrt(be)), np.sqrt(be) / al; pl = lambda y: u * np.exp(y / 2) - v * np.exp(-y / 2); up = lambda y: 0. if y == -inf else 1. if y == inf else norm.cdf(pl(y))
            mass = lambda p, q: up(q) - up(p); dens = lambda y: norm.pdf(pl(y)) * (u * np.exp(y / 2) + v * np.exp(-y / 2)) / 2
        else:
            u, v = th if name != "InverseGaussian" else (th[1] / 2, th[1] / (2 * th[0] ** 2)); f = lambda y: u * A[name](y) - v * C[name](y) + W[name](y); top = cuts(-inf, inf, f)[1]
            mass = lambda p, q: cuts(p, q, f)[0]; dens = lambda y: np.exp(f(y) - top)
        for kind, a, b, lo, hi, n in rows:
            s = dens(L(a)) if kind == 0 else mass(L(a), L(hi)) if kind == 1 else mass(L(lo), L(a)) if kind == 2 else mass(L(a), L(b))
            jac = 0. if kind else np.log(a * (1 - a)) if name == "Beta" else np.log(a)
            ll += n * (np.log(s) - np.log(mass(L(lo), L(hi))) - jac)
        k += 1; worst = max(worst, abs(got - ll) / max(1, abs(ll)))
        if abs(got - ll) > 1e-6 * max(1, abs(ll)): print(name, t, names, th, got, ll)
    print(name, names, k, "worst %.1e" % worst, "not fitted", miss, flush=True)
