"""Part 5: LogNormalAFT (y the log age) and a Normal life (y the age) with covariates, every unit an exact failure seen through a window (l, r].

A row is (y, l, r, x), l = -inf or r = inf for no end on that side. z = b v + x'c. In k = b c and s = b^2 a row's log-likelihood is
    -s y^2/2 - u y - log of the integral over (l, r) of exp(-s v^2/2 - u v) dv,    u = x'k
an exponential family, so L is concave in (k, s). verdict() settles whether there is a maximum. The argument is in README.md.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.special import erfcx, log_ndtr
from ranges import cone, inf
from late import _newton, HL
np.seterr(all="ignore"); GX, GW = np.polynomial.legendre.leggauss(40)

class Seen:
    def __init__(o, y, l, r, X):
        o.y, o.l, o.r = (np.asarray(v, float) for v in (y, l, r)); o.X = np.asarray(X, float); assert np.all((o.l <= o.y) & (o.y <= o.r) & (o.l < o.r))
        o.up = np.isfinite(o.l) & np.isposinf(o.r); o.down = np.isneginf(o.l) & np.isfinite(o.r); o.shut = np.isfinite(o.l) & np.isfinite(o.r); o.open = np.isneginf(o.l) & np.isposinf(o.r)
def loglik(D, b, c):
    """accurate far out and next to b = 0: beside its window's nearer end the large exponents cancel in algebra"""
    u = D.X@c; z = b*D.y+u; zl, zr = b*D.l+u, b*D.r+u; R, Lf = zl > 0, zr < 0; side = R | Lf; E = lambda x: erfcx(np.maximum(x, 0)/2**.5)/2
    p, q = np.where(R, zl, -zr), np.where(R, zr, -zl); near = np.where(R, D.l, D.r); near = np.where(side, near, 0); far = np.where(side & D.shut, b*(D.r-D.l), inf)
    gap = b*np.abs(D.y-near)*(np.abs(z)+p)/2; d = np.where(np.isinf(far), inf, far*(p+np.where(np.isinf(far), 0, q))/2); T = np.where(np.isinf(far), E(p), E(p)-np.exp(-d)*E(np.where(np.isinf(q), 0, q)))
    mid = log_ndtr(zr)+np.log(-np.expm1(np.where(np.isneginf(zl), -inf, log_ndtr(zl)-log_ndtr(zr))))
    t = (np.log(b)-HL+np.where(side, -gap-np.log(T), -z*z/2-mid)).sum(); return t if not np.isnan(t) else -inf
def tilt(D, u):
    """at s = 0: each row's value, mean of v and of v^2, variance of v, under the law exp(-u v) on its window"""
    e = np.where(D.up, D.l, np.where(D.down, D.r, 0)); w = np.where(D.shut, D.r-D.l, 1.); a = np.where(D.shut, np.where(u > 0, D.l, D.r), e); q = 1/np.where(u != 0, u, 1)
    one = -np.where(D.y == a, 0, u*(D.y-a))+np.log(np.abs(u)); m1, m2 = a+q, a*a+2*a*q+2*q*q                      # an exponential law from the end where it is highest
    x = np.abs(u)*w; v = np.where(D.shut, D.l, 0)[:, None]+np.where(D.shut, w, 0)[:, None]*(1+GX)/2; big = x > 30
    p = np.exp(-u[:, None]*(v-a[:, None]))*GW; S = p.sum(1); n1, n2 = (p*v).sum(1)/S, (p*v*v).sum(1)/S; val = -u*(D.y-a)-np.log(S*w/2)
    s = D.shut & ~big; val, m1, m2 = np.where(s, val, one), np.where(s, n1, m1), np.where(s, n2, m2); return val, m1, m2, np.maximum(m2-m1*m1, 1e-300)
def edge(D):
    """the highest value at s = 0, over k with x'k > 0 at the rows with no end above and < 0 at those with none below: (B, k), or (-inf, None)"""
    q = D.X.shape[1]
    if D.open.any(): return -inf, None
    S = np.vstack([-D.X[D.up], D.X[D.down]]); k = np.zeros(q)
    if len(S):
        r = linprog([0]*q+[-1], A_ub=np.column_stack([S, np.ones(len(S))]), b_ub=np.zeros(len(S)), bounds=[(-1, 1)]*q+[(None, 1)], method="highs")
        if r.status != 0: raise ValueError("no answer from the programme")
        if r.x[-1] < 1e-9: return -inf, None
        k = r.x[:q]
    def f(k):
        u = D.X@k
        if (u[D.up] <= 0).any() or (u[D.down] >= 0).any(): return -inf, None, None
        v, m, _, V = tilt(D, u); return v.sum(), D.X.T@(m-D.y), -(D.X.T*V)@D.X
    k = _newton(f, k); return f(k)[0], k
def mix(D, way=False):
    """Do the failures each lie where their window comes closest to one age, seen through the covariates? way: the direction in (s, k) as well"""
    i = np.flatnonzero(D.y > D.l); j = np.flatnonzero(D.y < D.r); b, d, hi, hj = cone(D.y[i], D.y[j], D.X[i], D.X[j], True); yes = b > 0 or not (hi.all() and hj.all()); return (yes, b, d) if way else yes
def verdict(D):
    """('none' | 'maximum' | 'compare', B, why)"""
    if np.linalg.matrix_rank(D.X) < D.X.shape[1]: raise ValueError("aliased covariates")
    if mix(D): return "none", inf, "a mix"
    f = np.r_[D.y, D.l[np.isfinite(D.l)], D.r[np.isfinite(D.r)]]; m, W = f.min(), f.max()-f.min(); margin = max(1e-10, 1e-13*np.abs(f).max()/W)+1e-15*W/min((D.r-D.l).min(), W); D = Seen((D.y-m)/W, (D.l-m)/W, (D.r-m)/W, D.X)      # ages on [0, 1]
    B, k = edge(D); B = B-len(D.y)*np.log(W)
    if B == -inf: return "maximum", B, "no edge"
    v, m, m2, _ = tilt(D, D.X@k); s = (m2-D.y**2).sum()/2; near = margin*(m2.sum()+(D.y**2).sum())
    return ("maximum" if s > near else "none" if s < -near else "compare"), B, "slope, one hill"
