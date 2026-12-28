"""Trial of the ceiling over cells of (a, b): how many cells does it take?
Suprema of second derivatives from a table (not yet bounded: a trial)."""
import time
import numpy as np
from scipy import special as sp

def cdfs(law):
    if law == "normal":
        return sp.log_ndtr, lambda v: sp.log_ndtr(-v), lambda v: -0.5*v*v-0.5*np.log(2*np.pi)
    if law == "logistic":
        return sp.log_expit, lambda v: sp.log_expit(-v), lambda v: sp.log_expit(v)+sp.log_expit(-v)
    ll = lambda v: np.where(v < -12, v-np.exp(v)/2, np.log(-np.expm1(-np.exp(np.minimum(v, 700)))))
    if law == "smallest":
        return ll, lambda v: -np.exp(v), lambda v: v-np.exp(v)
    return lambda v: -np.exp(-v), lambda v: ll(-v), lambda v: -v-np.exp(-v)

def rho(law, v):
    return {"normal": lambda: -v, "logistic": lambda: -np.tanh(v/2),
            "smallest": lambda: -np.expm1(v), "largest": lambda: np.expm1(-v)}[law]()

class Psi:
    """psi, psi', psi'', lam=log psi', lam', lam'' of a link and a law"""
    def __init__(s, link, law, V=40.0, h=1/64):
        s.link, s.law = link, law
        s.h, s.V = h, V
        g = np.arange(-V, V+h/2, h)
        with np.errstate(all="ignore"):
            _, _, p2, _, _, l2 = s.at(g)
        p2, l2 = np.nan_to_num(p2, posinf=1e300, neginf=-1e300), np.nan_to_num(l2)
        s.tabs = [s.table(np.maximum(t[1:], t[:-1])) for t in (p2, -p2, l2)]
    def table(s, x):
        out = [x]
        k = 1
        while 2*k <= x.size:
            y = out[-1]
            out.append(np.r_[np.maximum(y[:-k], y[k:]), y[-k:]])
            k *= 2
        return np.array(out)
    def sup(s, which, lo, hi):
        n = s.tabs[which].shape[1]
        i = np.clip(((lo+s.V)/s.h).astype(int), 0, n-1)
        j = np.clip(((hi+s.V)/s.h).astype(int), 0, n-1)
        k = np.frexp((j-i+1).astype(float))[1]-1
        T = s.tabs[which]
        return np.maximum(T[k, i], T[k, j-(1 << k)+1])
    def at(s, v):
        lG, lS, lg = cdfs(s.law)
        G, S, l = lG(v), lS(v), lg(v)
        r = rho(s.law, v)
        # rho' of the law
        r1 = {"normal": -np.ones_like(v), "logistic": -2*np.exp(l),
              "smallest": -np.exp(v), "largest": -np.exp(-v)}[s.law]
        hS, hG = np.exp(l-S), np.exp(l-G)
        if s.link == "PO":
            psi = G-S
            lam = l-G-S
            l1 = r-hG+hS
            hG1, hS1 = hG*(r-hG), hS*(r+hS)
            l2 = r1-hG1+hS1
        else:
            H = np.where(S > -1e-8, np.exp(G), -S)
            psi = np.where(S > -1e-8, G, np.log(H))
            lam = l-S-psi
            q = hS/H
            l1 = r+hS-q
            hS1 = hS*(r+hS)
            l2 = r1+hS1-(hS1/H-q*q)
        p1 = np.exp(lam)
        return psi, p1, p1*l1, lam, l1, l2

class Link:
    """g(z) for exact/right/left: value, slope, second"""
    def __init__(s, link): s.link = link
    def g(s, z, k):
        ex, ri = k == 0, k == 1
        if s.link == "PH":
            w = np.exp(np.minimum(z, 600))
            e = np.exp(-np.minimum(w,700)); 
            L = w*e/np.maximum(-np.expm1(-w), 1e-300); L=np.where(w<1e-8,1-w/2,L)
            val = np.where(ex, z-w, np.where(ri, -w, np.where(w<1e-8,z-w/2,np.log(-np.expm1(-w)))))
            d1 = np.where(ex, 1-w, np.where(ri, -w, L))
            d2 = np.where(ex | ri, -w, L*(1-w-L))
            return val, d1, d2
        F, Sv = sp.expit(z), sp.expit(-z)
        lF, lS = sp.log_expit(z), sp.log_expit(-z)
        val = np.where(ex, lF+lS, np.where(ri, lS, lF))
        d1 = np.where(ex, Sv-F, np.where(ri, -F, Sv))
        d2 = -F*Sv*np.where(ex, 2., 1.)
        return val, d1, d2
    def conj2(s, d1, k):
        """1/|g''| at the slope d1"""
        if s.link == "PH":
            return np.where(k == 0, 1/(1-d1), -1/d1)
        p = np.where(k == 0, (1-d1)/2, np.where(k == 1, -d1, 1-d1))
        return 1/(p*(1-p)*np.where(k == 0, 2, 1))

class Problem:
    def __init__(s, link, law, y, Z, k, n=None):
        s.psi, s.link = Psi(link, law), Link(link)
        s.y, s.Z, s.k = y, Z, k
        s.n = np.ones(len(y)) if n is None else n
        s.d = (k == 0)*1.0
        s.N = float((s.n*s.d).sum())
    def inner(s, a, b, beta=None, tol=1e-13):
        """best beta at each (a,b)"""
        m = len(a); Z, n, k = s.Z, s.n, s.k
        beta = np.zeros((m, Z.shape[1])) if beta is None else beta.copy()
        v = a[:, None]+b[:, None]*s.y
        psi, p1, p2, lam, l1, l2 = s.psi.at(v)
        def f(bt): 
            val, d1, d2 = s.link.g(psi+bt@Z.T, k); return (val@n), d1, d2
        val, d1, d2 = f(beta)
        for it in range(60):
            g = (d1*n)@Z
            H = np.einsum('mi,ij,il->mjl', -d2*n, Z, Z)
            H += 1e-12*np.eye(Z.shape[1])*(1e-3+np.trace(H, axis1=1, axis2=2))[:, None, None]
            st = np.linalg.solve(H, g[:, :, None])[:, :, 0]
            dec = (st*g).sum(1)
            if np.all(dec < tol): break
            t = np.ones(m)
            for _ in range(30):
                nv, n1, n2 = f(beta+t[:, None]*st)
                bad = ~(nv >= val-1e-11*(1+abs(val)))
                if not bad.any(): break
                t[bad] /= 3
            t[bad]=0
            beta = beta+t[:, None]*st; val, d1, d2 = f(beta)
        return beta, val, d1, d2, (v, psi, p1, p2, lam, l1, l2), it
    def P(s, a, b, beta=None):
        beta, val, *_ , fs, it = s.inner(a, b, beta)
        return val+(fs[4]*s.d)@s.n+s.N*np.log(b), beta
    def ceil(s, a, b, E, beta=None):
        """cells: centre (a,b), half-edges E (m,2,2) columns: ceilings"""
        Z, n, y, d = s.Z, s.n, s.y, s.d
        beta, val, d1, d2, (v, psi, p1, p2, lam, l1, l2), it = s.inner(a, b, beta)
        bhi = b+np.abs(E[:, 1]).sum(1)
        b1 = np.where(b > 0.2*bhi, b, 0.5*bhi)
        L = val+(lam*d)@n+s.N*(np.log(b1)+(b-b1)/b1)
        # z' in the two half-edges: Vj = E0j + y E1j
        V = E[:, 0, :, None]+E[:, 1, :, None]*y           # m,2,n
        rad = np.abs(V).sum(1)
        W = -d2*n
        H = np.einsum('mi,ij,il->mjl', W, Z, Z)+1e-300
        pv = p1[:, None]*V
        rhs = np.einsum('mei,ij->mej', pv*W[:, None], Z)
        db = -np.linalg.solve(H[:, None], rhs[..., None])[..., 0]
        T = pv+db@Z.T                                      # dz
        D = d2[:, None]*T                                  # ds
        srad = np.abs(D).sum(1)
        s1 = d1
        slo, shi = s1-srad, s1+srad
        lo, hi = v-rad, v+rad
        up, dn = s.psi.sup(0, lo, hi), s.psi.sup(1, lo, hi)   # sup psi'', sup -psi''
        sl = s.psi.sup(2, lo, hi)
        def spp(sl_, sh_): # sup s psi'' over the box
            return np.maximum(np.maximum(sh_*up, sl_*up), np.maximum(-sh_*dn, -sl_*dn))
        out = []
        grad = np.einsum('mei,mi->me', V, (l1*d+s1*p1)*n)+s.N*E[:, 1]/b1[:, None]
        logb = np.where(b1 == b, -s.N/bhi**2, 0)
        eb = E[:, 1]
        for vary in (True, False):
            if vary:
                with np.errstate(all="ignore"):
                    c = np.maximum(s.link.conj2(slo, s.k), s.link.conj2(shi, s.k))
                ok = np.where(s.k == 0, (shi < 1) & ((slo > -1) | (s.link.link == "PH")),
                      np.where(s.k == 1, (shi < 0) & ((slo > -1) | (s.link.link == "PH")), (slo > 0) & (shi < 1)))
                ok = ok.all(1)
                m2 = sl*d+spp(slo, shi)
                M = np.einsum('mei,mfi->mef', V*(m2*n)[:, None], V)
                C = np.einsum('mei,mfi->mef', D*(p1*n)[:, None], V)
                M = M+C+C.transpose(0, 2, 1)+np.einsum('mei,mfi->mef', D*(np.where(ok[:, None], c, 0)*n)[:, None], D)
            else:
                m2 = sl*d+spp(s1, s1); ok = np.ones(len(a), bool)
                M = np.einsum('mei,mfi->mef', V*(m2*n)[:, None], V)
            M = M+logb[:, None, None]*eb[:, :, None]*eb[:, None, :]
            top = quad_max(grad, M)
            out.append(np.where(ok & np.isfinite(top), L+top, np.inf))
            if vary: Mk = M
        return np.minimum(*out), L, beta, M

def quad_max(g, M):
    """max of g.x+x'Mx/2 on [-1,1]^2"""
    best = np.full(len(g), -np.inf)
    for e in (0, 1):
        o = 1-e
        for sg in (-1., 1.):
            c = sg*g[:, e]+M[:, e, e]/2
            l = g[:, o]+sg*M[:, e, o]; q = M[:, o, o]
            x = np.where(q < 0, np.clip(-l/np.where(q < 0, q, -1), -1, 1), np.sign(l))
            best = np.maximum(best, np.maximum(c+l*x+q*x*x/2, c+np.abs(l)+q/2))
    det = M[:, 0, 0]*M[:, 1, 1]-M[:, 0, 1]**2
    nd = (M[:, 0, 0] < 0) & (det > 0)
    dt = np.where(nd, det, 1)
    x0 = -(M[:, 1, 1]*g[:, 0]-M[:, 0, 1]*g[:, 1])/dt
    x1 = -(M[:, 0, 0]*g[:, 1]-M[:, 0, 1]*g[:, 0])/dt
    ins = nd & (abs(x0) <= 1) & (abs(x1) <= 1)
    return np.where(ins, np.maximum(best, (g[:, 0]*x0+g[:, 1]*x1)/2), best)

def cover(p, a, b, U, tol=1e-6, most=20000, batch=200):
    """cells in units of the profile's curvature at (a,b), |u|<=U"""
    t = np.array([a, b]); beta = None
    P = lambda q: p.P(np.array([q[0]]), np.array([q[1]]))[0][0]
    from scipy.optimize import minimize
    r = minimize(lambda q: -P(q) if q[1] > 0 else 1e300, t, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12))
    t = r.x; top = -r.fun
    h = 1e-3*np.array([1/t[1]*t[1], t[1]])
    H = np.zeros((2, 2)); e = np.diag(h)
    for i in range(2):
        for j in range(2):
            H[i, j] = -(P(t+e[i]+e[j])-P(t+e[i]-e[j])-P(t-e[i]+e[j])+P(t-e[i]-e[j]))/(4*h[i]*h[j])
    w, Q = np.linalg.eigh(H); R = Q/np.sqrt(w)
    cells = np.array([[0., 0., U, U]])
    tot = 0; best = 0; depth = {}
    t0 = time.perf_counter()
    while len(cells) and tot < most:
        c, cells = cells[-batch:], cells[:-batch]
        mid = t+c[:, :2]@R.T
        E = R[None]*c[:, None, 2:]
        blo = mid[:, 1]-np.abs(E[:, 1]).sum(1); bhi = mid[:, 1]+np.abs(E[:, 1]).sum(1)
        keep = bhi > 0
        c, mid, E = c[keep], mid[keep], E[keep]
        if not len(c): continue
        tot += len(c)
        pos = np.ones(len(c), bool)
        C = np.full(len(c), np.inf); M = np.zeros((len(c), 2, 2))
        if pos.any():
            C[pos], L, _, M[pos] = p.ceil(mid[pos, 0], mid[pos, 1], E[pos])
            best = max(best, np.nanmax(np.where(mid[:, 1] > 0, L, -np.inf))-top)
        left = ~(C <= top+tol)
        c, M = c[left], M[left]
        q = np.where((c[:, 2] >= c[:, 3]), 0, 1)
        ch = []
        for sg in (-1, 1):
            n = c.copy(); i = np.arange(len(c))
            n[i, 2+q] /= 2; n[i, q] += sg*n[i, 2+q]; ch.append(n)
        cells = np.concatenate([cells, *ch])
    return tot, len(cells), best, time.perf_counter()-t0, top, t

if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(1)
    for link, law, log in [("PH","normal",1),("PH","normal",0),("PH","logistic",1),("PH","largest",0),("PO","normal",1),("PO","smallest",1),("PO","smallest",0)]:
        for n in (30, 200):
            Z = np.c_[rng.normal(size=n), rng.integers(0, 2, n)][:, :2]
            x = 10*rng.weibull(2, n)*np.exp(-.3*Z[:, 0])+.1; k = (rng.random(n) < .3)*1
            y = np.log(x) if log else x
            y = (y-y.mean())/y.std()
            for U in (6, 100, 10000):
                r = cover(Problem(link, law, y, Z, k), 0., 1., U)
                print(link, law, log, n, U, "cells", r[0], "left", r[1], "higher %.2g" % r[2], "s %.3f" % r[3], r[4], r[5], flush=True)
