"""Part 2: late entry with left and interval censored rows, at least one exact failure, no window that ends.

A row is (s, e, l, x): it failed after s and by e (s = e: exactly then; e = inf: still running at s), first watched at l <= s
(-inf: from new; s = l: found failed by e, nothing else known). Scales, links and B are as in late.py; the argument is in README.md.
"""
import numpy as np
from scipy.optimize import linprog, brentq
from scipy.special import erfcx, log_ndtr
from late import logS, _newton, pulls, R2, HL
np.seterr(all="ignore"); inf = np.inf

class Rows:
    # (the function of_ages makes these from ages)
    def __init__(o, s, e, l, X, exact=True):
        o.s, o.e, o.l = (np.asarray(v, float) for v in (s, e, l)); o.X = np.asarray(X, float); o.F = o.s == o.e; o.J = ~o.F & np.isfinite(o.e); o.R = np.isposinf(o.e)
        o.new = np.isneginf(o.l); o.A = np.isfinite(o.s) & (o.s > o.l)                                 # A: survived a stretch (l, s)
        assert (o.F.any() or not exact) and np.all(o.l <= o.s) and np.all(o.s <= o.e) and np.all(o.l[o.F] < o.s[o.F]) and np.all(o.A | o.J)
        o.w = np.where(o.A & ~o.new, o.s-np.where(o.new, 0, o.l), 0.); o.E = np.where(o.J & np.isfinite(o.s), o.e-np.where(np.isfinite(o.s), o.s, 0), 0.)
    def unit(o):
        """The same rows with their ends on [0, 1], so that a margin means the same whatever the origin and the unit: (rows, margin, what to add to L).
        margin: how far a sum of terms of the size 1 can be off, from the rounding of the ends as they came and from the shortest stretch."""
        v = np.concatenate([x[np.isfinite(x)] for x in (o.s, o.e, o.l)]); m, W = v.min(), v.max()-v.min()
        if not W > 0: return o, 1e-9, 0.
        rough = getattr(o, "rough", None); rough = 4*2.3e-16*np.abs(v).max()/W if rough is None else rough; w = np.r_[o.w[o.w > 0], o.E[o.E > 0]]; short = w.min()/W if len(w) else 1.
        return Rows((o.s-m)/W, (o.e-m)/W, (o.l-m)/W, o.X, bool(o.F.any())), max(1e-10, 100*rough)+1e-15/short, -o.F.sum()*np.log(W)
def of_ages(s, e, l, X, log, exact=True):
    """Rows from ages. log: y is the log age, taken as log(1 + (x - m)/m), m the least age above 0, which keeps the digits that a difference of logs loses."""
    s, e, l = (np.asarray(v, float) for v in (s, e, l)); v = np.concatenate([s, e, l]); v = v[np.isfinite(v) & ((v > 0) | (not log))]; m = v.min(); top = np.abs(v).max()
    f = (lambda x: np.where(x > 0, np.log1p((x-m)/m), -inf)) if log else (lambda x: x-m)
    D = Rows(f(s), f(e), f(l), X, exact); w = np.concatenate([x[np.isfinite(x)] for x in (D.s, D.e, D.l)]); W = w.max()-w.min(); D.rough = 4*2.3e-16*(top/m if log else top)/W if W > 0 else 0.; return D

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
        if z.any(): Z = X[z]*np.where(N1[z], -1, 1)[:, None]; need = need-Z.T@pulls(Z, need, np.where(R[z], np.maximum(w[z], 1e-300), 1e30))
        W = -c[P]; st = W*(X[P]@np.linalg.lstsq((X[P].T*W)@X[P], -need, rcond=None)[0]); a[P] += st; left = np.abs(-need-X[P].T@st).max(); high = inf
        if (a[P] > 0).all() and left < 1e-9:
            x = np.log1p(E/np.where(J, a, 1)); high = np.where(F, -1-np.log(np.where(F, a, 1)), 0).sum()+np.where(J, l1m(np.where(J, x, 1))-a*x/np.where(J, E, 1), 0).sum()
        if out is None or high-low < out[1]-out[0]: out = (low, high, k1)
        if high-low < 1e-10*(1+abs(low)): break
    if out is None: raise ValueError("B was not found")
    return out
def cone(low, high, Xl, Xh, spread):
    """The directions (beta, delta) with beta low + x'delta <= 0 and beta high + x'delta >= 0, beta >= 0 (0 if not spread), at one well inside:
    (beta, delta, which low rows are 0 on all of them, which high rows are). A row's margin counts up to 1; the rows that never get one are held.
    The programme lets a row be broken by 1e-7 or so. So the direction is put back into the rows, its largest entry 1: where one is broken by more than 1e-12
    the programme runs again with that row 1e5 times as strict. ValueError: still broken, or not to be told from the ages' own rounding."""
    v = np.concatenate([low, high]); m, sd = (v.mean(), v.std() or 1.) if len(v) else (0., 1.); X = np.vstack([Xl, Xh]); q = X.shape[1]; n = len(v); sg = np.r_[np.ones(len(low)), -np.ones(len(high))]
    sc = np.abs(X).max(0) if n else np.ones(q); sc = np.where(sc > 0, sc, 1); X = X/sc; row = np.column_stack([sg*(v-m)/sd, sg[:, None]*X]); strict = np.ones(n); rough = 4*2.3e-16*np.abs(v).max()/sd if n and spread else 0.
    for _ in range(4):
        A = np.column_stack([row*strict[:, None], np.eye(n), np.zeros(n)]); A = np.vstack([A, np.r_[-1., np.zeros(q+n), 1.]])     # margins t, and beta's own
        r = linprog(np.r_[np.zeros(q+1), -np.ones(n+1)], A_ub=A, b_ub=np.zeros(n+1), bounds=[(0, 1e7 if spread else 0)]+[(-1e7, 1e7)]*q+[(0, 1)]*(n+1), method="highs")
        if r.status != 0: raise ValueError("no answer from the programme")
        t = r.x[q+1:]; w = r.x[:q+1]; size = np.abs(w).max(); over = row@w/size if size > 0 else np.zeros(n)
        if not (over > 1e-12).any(): break
        if over.max() <= rough: raise ValueError("not clear to within rounding")
        strict = np.where(over > 1e-12, strict*1e5, strict)
    else: raise ValueError("not clear to within rounding")
    if ((t > 1e-6) & (t < 1-1e-6)).any(): raise ValueError("not clear to within rounding")
    b = r.x[0]/sd; d = r.x[1:q+1]/sc; d[0] -= r.x[0]*m/sd; held = t[:-1] < .5; return (b if t[-1] > .5 else 0.), d, held[:len(low)], held[len(low):]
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
def slope(D, link, k, size=False):
    """How L starts from the flat law k, per unit of b (cloglog) or b^2 (probit). size: with the sum of its terms' sizes, for a margin."""
    if link == "cloglog" and D.new.any(): late = ~D.new; D = Rows(D.s[late], D.e[late], D.l[late], D.X[late], False)
    u = D.X@k; sq = lambda lo, hi: np.where(np.isfinite(lo) & np.isfinite(hi), (hi**2-lo**2)/2, 0); A = np.where(D.A & ~D.new, sq(D.l, D.s), 0); B = np.where(D.J & ~D.new, sq(D.s, D.e), 0)
    if link == "cloglog": x = np.exp(u); t = [np.where(D.F, D.s, 0), -x*A, np.where(D.J, x*B/np.expm1(np.where(D.J, x*D.E, 1)), 0)]
    else: on = (u > 0) & ~D.new; w = np.where(on, u, 1); t = [np.where(on & D.F, D.s/w+1/w**2, 0), -np.where(on, A+D.w/w, 0), np.where(on & D.J, (B+D.E/w)/np.expm1(np.where(D.J, w*D.E, 1)), 0)]
    v = sum(x.sum() for x in t); return (v, sum(np.abs(x).sum() for x in t)) if size else v
def convex(D, k, link, margin=1e-10):
    """Without covariates, every unit late, ends on [0, 1] (Rows.unit): is the flat law best among all laws whose hazard rises and is convex?
    K(u) = what adding a little of the hazard max(v - u, 0) does, for every u: a quadratic between two neighbouring ends of rows.
    "below": K is below 0 at every u but the last end, by more than rounding, so no law of the family reaches B. "level": K is 0 throughout, to within
    rounding. "no": neither is certain."""
    r = (np.exp if link == "cloglog" else float)(k[0]); q = np.where(D.J, 1/np.expm1(np.where(D.J, D.E*r, 1)), 0); hi = lambda a, u: np.maximum(a-u, 0)**2/2
    def K(u):
        t = [np.where(D.F, np.maximum(D.s-u, 0)/r, 0), -np.where(D.A, hi(np.where(D.A, D.s, 0), u)-hi(np.where(D.A, D.l, 0), u), 0), np.where(D.J, q*(hi(np.where(D.J, D.e, 0), u)-hi(np.where(D.J, D.s, 0), u)), 0)]
        return sum(x.sum() for x in t), sum(np.abs(x).sum() for x in t)
    ends = np.unique(np.concatenate([D.l, D.s, D.e[D.J]])); ends = ends[np.r_[True, np.diff(ends) > margin]]; say = []; sign = lambda v, size: 0 if abs(v) <= margin*size else 1 if v > 0 else -1
    for a, b in zip(ends[:-2], ends[1:-1]):
        (ya, sa), (ym, sm), (yb, sb) = K(a), K((a+b)/2), K(b); say.append(sign(ya, sa)); A = 2*(ya+yb-2*ym); B = -3*ya-yb+4*ym
        if A < 0 and 0 < -B/(2*A) < 1: say.append(sign(ya-B*B/(4*A), sa+sm))
    M = ends[-1]; say.append(sign(*K(ends[-2])))                                      # K(M) = 0, and K = coefficient (M - u)^2 on the last stretch
    if (D.F & (D.s >= M-margin)).any(): return "no"                                   # an exact failure there: K rises like M - u
    t = np.r_[-.5*(D.A & (D.s >= M-margin)), .5*np.where(D.J & (D.e >= M-margin), q, 0)]; say.append(sign(t.sum(), np.abs(t).sum()))
    return "below" if all(x < 0 for x in say) else "level" if all(x == 0 for x in say) else "no"
def verdict(D, link):
    """('none' | 'maximum' | 'compare', B, why)"""
    D, margin, add = D.unit()
    if mix(D) is not None: return "none", inf, "a mix"
    r = bound(D, link); B = r[1]+add
    if B == -inf: return "maximum", B, "falls on every way out"
    if r[2] is None: return "compare", B, "the best flat law is at infinity"
    s, size = slope(D, link, r[2], True); u = D.X@r[2]
    if link == "probit" and (np.abs(u[D.R | D.new]) < 1e-7*np.abs(u).max()).any(): return "compare", B, "a unit at rate 0"
    if s > margin*size: return "maximum", B, "slope"
    if D.X.shape[1] == 1 and not D.new.any() and convex(D, r[2], link, margin) == "below": return "none", B, "the flat law is best of all with a rising convex hazard"
    return "compare", B, "no rise"
