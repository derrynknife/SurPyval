"""python one_peak_count.py SEED SECONDS: stationary points of the LogNormal likelihood without covariates, late entry or from new, failures and running
units: the slope of the profile over b on a fine grid. More than one change of sign would refute the theorem."""
import sys, time, collections
from late import *
from test_late import grad, excess
def h_g(z): x = excess(np.maximum(z, 1e-9)); h = np.where(z > 0, z+x, np.exp(-z*z/2-HL-logS(z))); return h, h-z
def slopes(D, b):
    """at each b of an array: the best c (L is strictly concave in c), and the slope of L in b there"""
    y, l, d, new = D.y, np.where(D.new, 0, D.l), D.d, D.new; f = lambda c: (b[:, None]*y+c[:, None], b[:, None]*l+c[:, None])
    def one(c):
        zy, zl = f(c); hy, gy = h_g(zy); hl, gl = h_g(zl); hl = np.where(new, 0, hl); hgl = np.where(new, 0, hl*gl)
        return (np.where(d, gy, 0)-hy+hl).sum(1), (np.where(d, hy*gy-1, 0)-hy*gy+hgl).sum(1)
    lo = -b*y.max()-40; hi = -b*np.where(new, y, l).min()+np.maximum(40, 60/b)
    for _ in range(200):
        c = (lo+hi)/2; s, _ = one(c); lo, hi = np.where(s > 0, c, lo), np.where(s > 0, hi, c)
        if np.max((hi-lo)/(1+np.abs(c))) < 1e-15: break
    c = (lo+hi)/2; return np.array([grad(D, "probit", bb, np.array([cc]))[0] for bb, cc in zip(b, c)]), c
if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1])); t = time.time(); T = collections.Counter(); bs = np.geomspace(1e-2, 300, 160); bad = []
    while time.time()-t < float(sys.argv[2]):
        n = rng.integers(2, 12); kind = rng.integers(0, 4); d = rng.random(n) < rng.choice([.2, .5, .8]); d[0] = True
        l = np.log(rng.integers(1, 30, n)) if kind != 1 else rng.choice([0., 1., 3.], n)+rng.normal(0, .01, n)      # joined in clumps
        y = l+(rng.exponential(rng.choice([.05, .5, 2.]), n) if kind != 2 else rng.choice([.01, .1, 3.], n))        # short and long stretches
        l = np.where(rng.random(n) < rng.choice([0., 0., .3]), -inf, l); D = Data(d, y, l, np.ones((n, 1))); s, c = slopes(D, bs); big = np.abs(s) > 1e-7*(1+np.abs(D.y).sum()/bs); sg = np.sign(s[big]); k = int((np.diff(sg) != 0).sum())
        T[k, "+ to -" if k == 1 and sg[0] > 0 else "" if k == 0 else "other"] += 1
        if k > 1 or (k == 1 and sg[0] < 0): bad.append((d.tolist(), y.tolist(), l.tolist(), bs[big][:-1][np.diff(sg) != 0].tolist()))
    print(int(sys.argv[1]), "changes of sign of the profile's slope:", dict(T), "against the theorem:", len(bad), bad[:2])
