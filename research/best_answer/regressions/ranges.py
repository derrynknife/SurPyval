"""Part 2: late entry with left and interval censored rows, at least one exact failure, no window that ends.

A row is (s, e, l, x): it failed after s and by e (s = e: exactly then; e = inf: still running at s), first watched at l <= s
(-inf: from new; s = l: found failed by e, nothing else known). Scales, links and B are as in late.py; the argument is in README.md.
"""
import numpy as np
from scipy.optimize import linprog, lsq_linear, brentq
from scipy.special import erfcx, log_ndtr
from late import logS, _newton, R2, HL
np.seterr(all="ignore"); inf = np.inf

class Rows:
    def __init__(o, s, e, l, X, exact=True):
        o.s, o.e, o.l = (np.asarray(v, float) for v in (s, e, l)); o.X = np.asarray(X, float); o.F = o.s == o.e; o.J = ~o.F & np.isfinite(o.e); o.R = np.isposinf(o.e)
        o.new = np.isneginf(o.l); o.A = np.isfinite(o.s) & (o.s > o.l)                                 # A: survived a stretch (l, s)
        assert (o.F.any() or not exact) and np.all(o.l <= o.s) and np.all(o.s <= o.e) and np.all(o.l[o.F] < o.s[o.F]) and np.all(o.A | o.J)
        o.w = np.where(o.A & ~o.new, o.s-np.where(o.new, 0, o.l), 0.); o.E = np.where(o.J & np.isfinite(o.s), o.e-np.where(np.isfinite(o.s), o.s, 0), 0.)
    def take(o, k): return Rows(o.s[k], o.e[k], o.l[k], o.X[k])

# ---------- likelihood and slope of it
def excess(z): return np.where(z > 30, 1/z-2/z**3+10/z**5, (2/np.pi)**.5/erfcx(np.maximum(z, 0)/R2)-z)
def stretch(link, b, u, v1, v2):
    """integral of the hazard over (v1, v2) at z = b v + u, and its slopes in u and b; v1 = -inf allowed. Not used where v1 = v2."""
    lo = np.isneginf(v1); a = np.where(lo, 0, v1); z1, z2 = b*a+u, b*v2+u; W = v2-a
    if link == "cloglog":
        H = np.where(lo, np.exp(z2), np.where(b*W > 1, -np.exp(z2)*np.expm1(-b*W), np.exp(z1)*np.expm1(np.minimum(b*W, 2)))); return H, H, np.where(lo, np.exp(z2)*v2, H*a+np.exp(z2)*W)
    both = ~lo & (z1 > 0); h = lambda z: np.exp(-z*z/2-HL-logS(z)); h2 = np.where(z2 > 0, z2+excess(np.maximum(z2, 1e-9)), h(z2))
    H = np.where(both, b*W*(z1+z2)/2-np.log(erfcx(np.maximum(z2, 0)/R2)/erfcx(np.maximum(z1, 0)/R2)), -logS(z2)+np.where(lo, 0, logS(z1)))
    G = np.where(both, b*W+excess(np.maximum(z2, 1e-9))-excess(np.maximum(z1, 1e-9)), h2-np.where(lo, 0, h(z1)))
    return H, G, np.where(lo, h2*v2, G*a+h2*W)
def value(D, link, b, c, slopes=False):
    u = D.X@c; H, G, K = stretch(link, b, u, D.l, np.where(D.A, D.s, 0.)); A = D.A; t = -np.where(A, H, 0); gu = -np.where(A, G, 0); gb = -np.where(A, K, 0)
    z = b*np.where(D.F, D.s, 0)+u
    if link == "cloglog": lh, g = z, np.ones(len(u))
    else: x = excess(np.maximum(z, 1e-9)); lh = np.where(z > 0, np.log(np.maximum(z, 1e-9)+x), -z*z/2-HL-logS(z)); g = np.where(z > 0, x, np.exp(lh)-z)
    t = t+np.where(D.F, np.log(b)+lh, 0); gu = gu+np.where(D.F, g, 0); gb = gb+np.where(D.F, 1/b+g*np.where(D.F, D.s, 0), 0)
    H, G, K = stretch(link, b, u, D.s, np.where(D.J, D.e, 1.)); q = 1/np.expm1(H)
    t = t+np.where(D.J, np.where(H < .7, np.log(-np.expm1(-H)), np.log1p(-np.exp(-H))), 0); gu = gu+np.where(D.J & (H < 700), q*G, 0); gb = gb+np.where(D.J & (H < 700), q*K, 0)
    t = t.sum(); t = -inf if np.isnan(t) else t
    return (t, gb.sum(), D.X.T@gu) if slopes else t

# ---------- the programme: exact rows stay, a row that survived to s only falls there, a row that failed by e only rises there
def mix(D, tol=1e-11, spread=True):
    fin = np.concatenate([D.s[D.A], D.e[D.J]]); m, sd = fin.mean(), fin.std() or 1.; row = lambda v, k: np.column_stack([(v[k]-m)/sd, D.X[k]])
    Eq = row(D.s, D.F); Ub = np.vstack([row(D.s, D.A & ~D.F), -row(D.e, D.J)]); sc = np.abs(np.vstack([Eq, Ub])).max(0); sc = np.where(sc > 0, sc, 1); Eq, Ub = Eq/sc, Ub/sc
    if np.linalg.matrix_rank(D.X) < D.X.shape[1]: raise ValueError("aliased covariates")
    q = Eq.shape[1]; r = linprog(Ub.sum(0)-np.eye(q)[0]*1e-3, A_ub=Ub if len(Ub) else None, b_ub=np.zeros(len(Ub)) if len(Ub) else None, A_eq=Eq, b_eq=np.zeros(len(Eq)),
                                 bounds=[(0, 1)]+[(-1, 1)]*(q-1), method="highs")
    if r.status != 0: raise ValueError("no answer from the programme")
    if r.fun > -1e-9: return None
    if max(np.abs(Eq@r.x).max(), (Ub@r.x).max() if len(Ub) else 0) > tol: raise ValueError("not clear to within rounding")
    return r.x

# ---------- B
def l1m(x): return np.where(x < .7, np.log(-np.expm1(-x)), np.log1p(-np.exp(-x)))     # log(1 - e^-x)
def flat_cloglog(D):
    """every row late: max over k of sum_F x'k - sum w e^x'k + sum_J log(1 - exp(-E e^x'k)): (low, high, k)"""
    X, w, E, F, J = D.X, D.w, D.E, D.F, D.J
    def f(k):
        r = np.exp(X@k); x = E*r; q = np.where(J, x/np.expm1(x), 0); v = X[F].sum(0)@k-(w*r).sum()+np.where(J, l1m(x), 0).sum()
        g = F-w*r+q; c = w*r-np.where(J, q*(1-x-q), 0); return (v if np.isfinite(v) else -inf), X.T@g, -(X.T*c)@X
    k = np.linalg.lstsq(X, np.full(len(X), np.log((F.sum() or J.sum())/max(w.sum()+E.sum(), 1e-9))), rcond=None)[0]; k = _newton(f, k); low, g, _ = f(k)
    # high: -w e^u <= -p u + p (log(p/w) - 1) for p > 0, and log(1 - exp(-E e^u)) <= a u + (its greatest excess over a u), with sum_F x - sum p x + sum_J a x = 0
    r = np.exp(X@k); x = E*r; p = w*r; a = np.where(J, x/np.expm1(np.where(J, x, 1)), 0); W = np.where(w > 0, p, 0)+np.where(a > 1e-12, a*(1-a), 0)
    st = X@np.linalg.lstsq((X.T*W)@X, g, rcond=None)[0]; pp = p*(1+st); aa = a-np.where(a > 1e-12, a*(1-a), 0)*st
    if (pp[w > 0] <= 0).any() or (aa[J] < 0).any() or (aa[J] >= 1).any() or np.abs(X[F].sum(0)-X.T@pp+X.T@aa).max() > 1e-9: return low, inf, k
    top = 0.
    for ai in aa[J]:
        if ai > 1e-250: xi = brentq(lambda t: np.log(t)-np.log(np.expm1(t))-np.log(ai), 1e-14, 700); top += float(l1m(xi))-ai*np.log(xi)   # (at ai = 0 the excess is 0)
    return low, (np.where(w > 0, pp*(np.log(np.where(w > 0, pp/np.where(w > 0, w, 1), 1))-1), 0)).sum()+top+(aa[J]*np.log(E[J])).sum(), k
def flat_probit(D):
    """max over k, r = x'k, of sum_F log r - sum w max(r, 0) + sum_J log(1 - exp(-E r)); r > 0 at the late exact and J rows, and at the units from new
    found failed; r < 0 at those from new still running. (low, high, k). -inf: no k. ValueError: only on the edge of what is allowed (open)."""
    X, w, E = D.X, D.w, D.E; q = X.shape[1]
    if (D.new & (D.F | (D.J & D.A))).any(): return -inf, -inf, None
    P = ~D.new & (D.F | D.J); N1 = D.new & D.J; N0 = D.new & D.R; R = ~D.new & D.R; S = np.vstack([-X[P], -X[N1], X[N0]]); n = len(S)
    best = linprog([0]*q+[-1], A_ub=np.column_stack([S, np.ones(n)]), b_ub=np.zeros(n), bounds=[(-1, 1)]*q+[(None, 1)], method="highs")
    if best.status != 0: raise ValueError("no answer from the programme")
    if best.x[-1] < 1e-9:
        weak = linprog([0]*q+[-1], A_ub=np.vstack([np.column_stack([-X[P], np.ones(P.sum())]), np.column_stack([-X[N1], np.zeros(N1.sum())]), np.column_stack([X[N0], np.zeros(N0.sum())])]), b_ub=np.zeros(n), bounds=[(-1, 1)]*q+[(None, 1)], method="highs")
        if weak.x[-1] > 1e-9: raise ValueError("open: units from new meet the edge")
        return -inf, -inf, None
    F, J = D.F & P, D.J & P; k = best.x[:q]; k = k*(P.sum()/max((w*np.maximum(X@k, 0)).sum()+(E[J]*(X[J]@k)).sum(), 1e-9)); size0 = np.abs(X@k).max()
    def terms(u):       # value, first and second slope of the smooth terms at rows P
        x = E*u; e = np.where(J, 1/np.expm1(np.where(J, x, 1)), 0); return np.where(F, np.log(np.where(F, u, 1)), 0)+np.where(J, l1m(np.where(J, x, 1)), 0)-np.where(P, w*u, 0), np.where(F, 1/np.where(F, u, 1), 0)+np.where(J, E*e, 0)-np.where(P, w, 0), -np.where(F, 1/np.where(F, u, 1)**2, 0)-np.where(J, E*E*e*(1+e), 0)
    pull = np.where(N1, -1., np.where(N0, 1., np.where(R, 1., 0.))); K = N1 | N0 | R      # rows priced for being on the wrong side of 0
    for mu in size0*10.**-np.arange(0, 8.5, .5):
        price = np.where(R, w, np.where(N1 | N0, 10*P.sum()/size0/(mu/size0)**.5, 0))
        def f(k):
            u = X@k
            if (u[P] <= 0).any(): return -inf, None, None
            v, g, c = terms(u); y = pull*u/mu; p = np.where(K, 1/(1+np.exp(-y)), 0); v = v.sum()-np.where(K, price*mu*np.logaddexp(0, y), 0).sum(); return (v if np.isfinite(v) else -inf), X.T@(g-price*pull*p), (X.T*(c-price*p*(1-p)/mu))@X
        k = _newton(f, k, 60)
    size = np.abs(X@k).max(); out = None
    for cut in (1e-3, 1e-4, 1e-5, 1e-6, 1e-2):
        z = (np.abs(X@k) < cut*size) & ~P; V = np.eye(q)
        if z.any(): _, sv, Vt = np.linalg.svd(X[z]); V = Vt[(sv > 1e-9).sum():].T
        if V.shape[1] == 0: continue
        on = R & ~z & (X@k > 0); XV = X@V
        def f(h):
            u = XV@h
            if (u[P] <= 0).any(): return -inf, None, None
            v, g, c = terms(u); v = v.sum()-(w*u)[on].sum(); return (v if np.isfinite(v) else -inf), XV.T@(g-np.where(on, w, 0)), (XV.T*c)@XV
        h0 = V.T@k
        if not ((XV@h0)[P] > 0).all(): continue
        try: k1 = V@_newton(f, h0)
        except np.linalg.LinAlgError: continue
        u = X@k1; u[z] = 0.
        if (u[N0] > 0).any() or (u[N1] < 0).any() or not (u[P] > 0).all(): continue
        v, g, c = terms(u); low = v.sum()-(w*np.maximum(u, 0))[R].sum()
        # high: log r <= a r - 1 - log a, log(1 - e^-Er) <= a r + (its greatest excess over a r), any a > 0 at the rows P, 0 <= p <= w at R, p >= 0 at the units from new,
        # with sum_P (a - w) x = sum_R p x + sum over the units from new of (+p x running, -p x found failed)
        a = np.where(P, g+w, 0); p = np.where(R & (u > 0), w, 0.); need = X.T@(a-np.where(P, w, 0))-X.T@p
        if z.any(): o = lsq_linear((X[z]*np.where(N1[z], -1, 1)[:, None]).T, need, bounds=(0, np.where(R[z], np.maximum(w[z], 1e-300), 1e30)), tol=1e-15); need = need-(X[z]*np.where(N1[z], -1, 1)[:, None]).T@o.x
        W = -c[P]; st = W*(X[P]@np.linalg.lstsq((X[P].T*W)@X[P], -need, rcond=None)[0]); a[P] += st; left = np.abs(-need-X[P].T@st).max(); high = inf
        if (a[P] > 0).all() and left < 1e-9:
            x = np.log1p(E/np.where(J, a, 1)); high = np.where(F, -1-np.log(np.where(F, a, 1)), 0).sum()+np.where(J, l1m(np.where(J, x, 1))-a*x/np.where(J, E, 1), 0).sum()
        if out is None or high-low < out[1]-out[0]: out = (low, high, k1)
        if high-low < 1e-10*(1+abs(low)): break
    if out is None: raise ValueError("B was not found")
    return out
def cone(low, high, Xl, Xh, spread):
    """The directions (beta, delta) with beta low + x'delta <= 0 and beta high + x'delta >= 0, beta >= 0 (0 if not spread), at one well inside:
    (beta, delta, which low rows are 0 on all of them, which high rows are). A row's margin counts up to 1; the rows that never get one are held."""
    v = np.concatenate([low, high]); m, sd = (v.mean(), v.std() or 1.) if len(v) else (0., 1.); X = np.vstack([Xl, Xh]); q = X.shape[1]; n = len(v); sg = np.r_[np.ones(len(low)), -np.ones(len(high))]
    A = np.column_stack([sg*(v-m)/sd, sg[:, None]*X, np.eye(n), np.zeros(n)]); A = np.vstack([A, np.r_[-1., np.zeros(q+n), 1.]])     # margins t, and beta's own
    r = linprog(np.r_[np.zeros(q+1), -np.ones(n+1)], A_ub=A, b_ub=np.zeros(n+1), bounds=[(0, 1e7 if spread else 0)]+[(-1e7, 1e7)]*q+[(0, 1)]*(n+1), method="highs")
    if r.status != 0: raise ValueError("no answer from the programme")
    t = r.x[q+1:]
    if ((t > 1e-6) & (t < 1-1e-6)).any(): raise ValueError("not clear to within rounding")
    b = r.x[0]/sd; d = r.x[1:q+1].copy(); d[0] -= r.x[0]*m/sd; held = t[:-1] < .5; return (b if t[-1] > .5 else 0.), d, held[:len(low)], held[len(low):]
def late_cloglog(D):
    """Weibull where units from new were found failed and none of them runs: they become certain as b goes to 0, and B is the late rows' own.
    (low, high, k, rows, whole): whole = False where covariates separate some late rows, which become certain too; k is then at infinity."""
    late = ~D.new; i = np.flatnonzero(late & (D.A | D.F)); j = np.flatnonzero(late & (D.J | D.F)); _, _, hi, hj = cone(np.zeros(len(i)), np.zeros(len(j)), D.X[i], D.X[j], False)
    keep = np.zeros(len(late), bool); keep[i[hi]] = True; keep[j[hj]] = True
    if not keep.any(): return 0., 0., None, keep, False
    X = D.X[keep]; _, sv, Vt = np.linalg.svd(X, full_matrices=False); V = Vt[sv > 1e-9*sv.max()].T      # columns that these rows cannot tell apart
    low, high, h = flat_cloglog(Rows(D.s[keep], D.e[keep], D.l[keep], X@V, False)); return low, high, V@h, keep, bool(keep[late].all()) and V.shape[1] == X.shape[1]
def bound(D, link):
    """after mix() found nothing: (low, high, k); k is None where it lies at infinity"""
    if link == "probit": return flat_probit(D)
    if (D.new & (D.F | (D.J & D.A))).any(): return -inf, -inf, None
    seen = D.new & D.J
    if not (D.new & D.R).any() and not seen.any(): return flat_cloglog(D)
    if not seen.any(): return -inf, -inf, None
    if (D.new & D.R).any() and D.X.shape[1] > 1: raise ValueError("open: units from new, failed and running")
    if (D.new & D.R).any(): return -inf, -inf, None
    low, high, k, _, whole = late_cloglog(D); return low, high, k if whole else None
def slope(D, link, k):
    if link == "cloglog" and D.new.any(): late = ~D.new; D = Rows(D.s[late], D.e[late], D.l[late], D.X[late], False)
    u = D.X@k; sq = lambda lo, hi: np.where(np.isfinite(lo) & np.isfinite(hi), (hi**2-lo**2)/2, 0); A = np.where(D.A & ~D.new, sq(D.l, D.s), 0); B = np.where(D.J & ~D.new, sq(D.s, D.e), 0)
    if link == "cloglog": r = np.exp(u); return D.s[D.F].sum()-(r*A).sum()+(np.where(D.J, r*B/np.expm1(r*D.E), 0)).sum()
    on = (u > 0) & ~D.new; t = np.where(D.F, D.s/u+1/u**2, 0)-(A+D.w/u)+np.where(D.J, (B+D.E/u)/np.expm1(np.where(D.J, u*D.E, 1)), 0); return t[on].sum()
def convex(D, k, link):
    """Without covariates, every unit late: is the flat law best among all laws whose hazard rises and is convex? Then no law of the family beats it.
    K(u) = what adding a little of the hazard max(v - u, 0) does, for every u: a quadratic between the ends of the rows."""
    r = (np.exp if link == "cloglog" else float)(k[0]); q = np.where(D.J, 1/np.expm1(np.where(D.J, D.E*r, 1)), 0); hi = lambda a, u: np.maximum(a-u, 0)**2/2
    def K(u):
        t = np.where(D.F, np.maximum(D.s-u, 0)/r, 0)-np.where(D.A, hi(np.where(D.A, D.s, 0), u)-hi(np.where(D.A, D.l, 0), u), 0)+np.where(D.J, q*(hi(np.where(D.J, D.e, 0), u)-hi(np.where(D.J, D.s, 0), u)), 0); return t.sum()
    ends = np.unique(np.concatenate([D.l, D.s, D.e[D.J]])); top = K(ends[0]); 
    for a, b in zip(ends, ends[1:]):
        m = (a+b)/2; ya, ym, yb = K(a), K(m), K(b); top = max(top, ya, yb); A = 2*(ya+yb-2*ym); B = -3*ya-yb+4*ym
        if A < 0 and 0 < -B/(2*A) < 1: top = max(top, ya-B*B/(4*A))
    return top
def verdict(D, link):
    if mix(D) is not None: return "none", inf, "a mix"
    r = bound(D, link); B = r[1]
    if B == -inf: return "maximum", B, "falls on every way out"
    if r[2] is None: return "compare", B, "the best flat law is at infinity"
    s = slope(D, link, r[2]); near = 1e-9*(1+np.abs(D.s[np.isfinite(D.s)]).max()**2*len(D.s)); u = D.X@r[2]
    if link == "probit" and (np.abs(u[D.R | D.new]) < 1e-7*np.abs(u).max()).any(): return "compare", B, "a unit at rate 0"
    if s > near: return "maximum", B, "slope"
    if D.X.shape[1] == 1 and not D.new.any() and convex(D, r[2], link) <= 1e-12*len(D.s): return "none", B, "the flat law is best of all with a rising convex hazard"
    return "compare", B, "no rise"
