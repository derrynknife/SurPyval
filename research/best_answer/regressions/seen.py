"""Part 4: no exact failure. Rows (s, e, l, x) as in ranges.py: found failed between s and e, or still running at s (e = inf).

parts()    the ways out that are left: the flat laws, and the laws that gather where ranges only touch
verdict()  what the data say before a fit. The argument is in README.md.
"""
import numpy as np
from scipy.optimize import linprog
import ranges as rg
from ranges import Rows, inf, excess, l1m, convex, cone
from late import logS, _newton, HL
np.seterr(all="ignore")

def glm(run, fail, link):
    """max over c of sum log S(x'c) over run + sum log F(x'c) over fail, where nothing separates them: (value, c)"""
    X = np.vstack([run, fail]); sg = np.r_[np.zeros(len(run), bool), np.ones(len(fail), bool)]
    if not len(X): return 0., None
    _, sv, Vt = np.linalg.svd(X, full_matrices=False); V = Vt[sv > 1e-9*sv.max()].T; Y = X@V        # columns that the touching rows cannot tell apart
    def f(h):
        z = Y@h
        if link == "cloglog": u = np.exp(z); v = np.where(sg, l1m(u), -u); g = np.where(sg, u/np.expm1(u), -u); c = np.where(sg, g*(1-u-np.where(sg, g, 0)), -u)
        else: w = np.where(sg, -z, z); hz = np.where(w > 0, w+excess(np.maximum(w, 1e-9)), np.exp(-w*w/2-HL-logS(w))); v = logS(w); g = np.where(sg, hz, -hz); c = -hz*(hz-w)
        v = v.sum(); return (v if np.isfinite(v) else -inf), Y.T@g, (Y.T*c)@Y
    h = _newton(f, np.zeros(V.shape[1])); return f(h)[0], V@h

class Part:
    top = False                                    # True: proven that no law at all is above B
    way = None                                     # b -> c, along which L goes to B
    def __init__(o, name, B, at=None, rises=None): o.name, o.B, o.at, o.rises = name, B, at, rises
def parts(D, link):
    """After the mixes with beta = 0 are out: the ways out, each with the highest value there and whether L rises from it (None: not told)."""
    out = []; X = D.X; b, d, hl, hh = cone(D.s[D.A], D.e[D.J], X[D.A], X[D.J], True); iA, iJ = np.flatnonzero(D.A), np.flatnonzero(D.J)
    if b > 0:                                      # gather
        tA, tJ = iA[hl], iJ[hh]; v, c = glm(X[tA], X[tJ], link); d = d/b; up = None
        # the delta with the widest margin off the edge for the other rows (up to 1), those on the edge held there
        rA, rJ = iA[~hl], iJ[~hh]; XT = np.vstack([X[tA], X[tJ]]); vT = -np.r_[D.s[tA], D.e[tJ]]; q = X.shape[1]
        if len(rA)+len(rJ):
            o = linprog(np.r_[np.zeros(q), -1.], A_ub=np.column_stack([np.vstack([X[rA], -X[rJ]]), np.ones(len(rA)+len(rJ))]), b_ub=np.r_[-D.s[rA], D.e[rJ]], A_eq=np.column_stack([XT, np.zeros(len(XT))]) if len(XT) else None,
                        b_eq=vT if len(XT) else None, bounds=[(None, None)]*q+[(None, 1)], method="highs")
            if o.status != 0 or not o.x[-1] > 1e-9: raise ValueError("not clear to within rounding")
            d = o.x[:q]
        if len(XT): d = d+np.linalg.lstsq(XT, vT-XT@d, rcond=None)[0]
        if len(tA):
            w = (D.s-D.l)[tA].min(); E = (D.e-D.s)[tJ].min()               # inf from new
            if w < E*(1-1e-9):                     # can every other row be kept further off than w?
                rA, rJ = iA[~hl], iJ[~hh]; far = np.r_[np.ones(len(rA)), np.ones(len(rJ))*(link == "probit")]
                G = np.vstack([X[rA], -X[rJ]]); r = np.r_[-D.s[rA], D.e[rJ]]; q = X.shape[1]
                if len(G):
                    o = linprog(np.r_[np.zeros(q), -1.], A_ub=np.column_stack([G, far+(far == 0)*1e-3]), b_ub=r, A_eq=np.column_stack([np.vstack([X[tA], X[tJ]]), np.zeros(len(tA)+len(tJ))]), b_eq=np.r_[-D.s[tA], -D.e[tJ]], bounds=[(None, None)]*q+[(None, 1e3)], method="highs")
                    up = True if o.status == 0 and o.x[-1] > w*(1+1e-9) else None
                else: up = True
        g = Part("gather", v, d, up); out.append(g)
        g.way = lambda b, d=d, c=c: b*d+(0 if c is None else c)
        if X.shape[1] == 1 and len(tA): g.top = (D.s-D.l)[tA].min() >= (D.e-D.s)[tJ].max()*(1-1e-12)
    late = ~D.new; lateJ = late & D.J
    if (D.new & D.J & D.A).any(): return out       # an interval from new: b -> 0 is hopeless
    if not lateJ.any():                            # the units found failed were all watched from new: a coin that the age does not touch
        n0, n1 = np.flatnonzero(D.new & D.R), np.flatnonzero(D.new & D.J); _, _, h0, h1 = cone(np.zeros(len(n0)), np.zeros(len(n1)), X[n0], X[n1], False)
        v, c = glm(X[n0[h0]], X[n1[h1]], link); up = None
        if h0.all() and h1.all():
            z = X@c; hz = np.exp(z) if link == "cloglog" else np.where(z > 0, z+excess(np.maximum(z, 1e-9)), np.exp(-z*z/2-HL-logS(z)))
            g1 = np.exp(z)/np.expm1(np.exp(z)) if link == "cloglog" else np.exp(-z*z/2-HL-logS(-z)); sl = (g1*np.where(D.J, D.e, 0))[n1].sum()-(hz*np.where(D.A, D.s, 0))[n0].sum()-(hz*D.w)[late].sum(); up = sl > 1e-9 or None
        o = Part("coin", v, c, up); o.way = (lambda b: c) if h0.all() and h1.all() else None; out.append(o); return out
    E_ = D
    if link == "cloglog" and D.new.any():
        run, seen = (D.new & D.R).any(), (D.new & D.J).any()
        if run and seen and X.shape[1] > 1: raise ValueError("open: units from new, failed and running")
        if run: return out
        lo, hi, k, keep, whole = rg.late_cloglog(D); E_ = Rows(D.s[late], D.e[late], D.l[late], X[late], False)
        if not whole: out.append(Part("flat", hi, None)); return out
        s = rg.slope(E_, link, k); out.append(Part("flat", hi, k, s > 1e-9*(1+np.abs(D.s[D.A]).max()**2*len(D.s)) or None)); return out
    lo, hi, k = rg.flat_cloglog(E_) if link == "cloglog" else rg.flat_probit(E_)
    if hi == -inf: return out
    s = rg.slope(E_, link, k); u = E_.X@k; corner = link == "probit" and (np.abs(u[E_.R | E_.new]) < 1e-7*np.abs(u).max()).any(); o = Part("flat", hi, k, True if s > 1e-9*(1+np.abs(D.s[D.A]).max()**2*len(D.s)) and not corner else None); o.low = lo; out.append(o); return out

def verdict(D, link):
    """('none' | 'maximum' | 'compare', B, why)"""
    b, d, hl, hh = cone(np.zeros(D.A.sum()), np.zeros(D.J.sum()), D.X[D.A], D.X[D.J], False)
    if not (hl.all() and hh.all()): return "none", inf, "a mix of the covariates"
    P = parts(D, link)
    if not P: return "maximum", -inf, "falls on every way out"
    best = max(P, key=lambda p: p.B); B = best.B
    if B > -1e-12: return "none", 0., "every row certain ("+best.name+")"
    if any(p.rises for p in P if p.B >= B-1e-12*(1+abs(B))): return "maximum", B, "rises ("+best.name+")"
    if best.top: return "none", B, "no law is above the one that gathers"
    if D.X.shape[1] == 1 and best.name == "flat" and not D.new.any() and convex(D, best.at, link) <= 1e-12*len(D.s): return "none", B, "the flat law is best of all with a rising convex hazard"
    return "compare", B, best.name
