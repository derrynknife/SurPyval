"""Regressions with units that joined late: exact failures and running units, no window that ends.

A unit is (d, y, l, x): d = 1 failed at y, 0 still running at y; l < y where it was first watched (-inf: from new);
x = (1, covariates). y and l are log ages, or ages for a law on the whole line. z = b v + x'c with b > 0.
    "cloglog"  Weibull (log age), Gumbel (age):      S(z) = exp(-e^z)
    "probit"   LogNormal (log age), Normal (age):    S(z) = Phi(-z)
The log-likelihood here is of y. That of the age itself is lower by the failures' sum of y where y is a log age.

bound()   B, the highest value the likelihood can be brought near as the parameters run off, between two numbers
verdict() what the data say before any fit. The argument is in README.md.
"""
import numpy as np
from scipy.optimize import linprog, lsq_linear
from scipy.special import erfcx, log_ndtr
np.seterr(all="ignore"); inf = np.inf; R2 = 2**.5; HL = .918938533204672742

class Data:
    def __init__(s, d, y, l, X):
        s.d = np.asarray(d, bool); s.y = np.asarray(y, float); s.l = np.asarray(l, float); s.X = np.asarray(X, float)
        s.new = np.isneginf(s.l); s.D = np.where(s.new, inf, s.y-s.l); assert np.all(s.D > 0) and s.d.any()
    def unit(s):
        """the same units with their ages on [0, 1]: (data, margin, what to add to L). margin: the rounding of the ages as they came, on that scale, and what
        a very short stretch does to the slope"""
        v = np.r_[s.y, s.l[~s.new]]; m, W = v.min(), v.max()-v.min()
        if not W > 0: return s, 1e-9, 0.
        rough = getattr(s, "rough", None); rough = 4*2.3e-16*np.abs(v).max()/W if rough is None else rough; short = s.D[~s.new].min()/W if not s.new.all() else 1.
        return Data(s.d, (s.y-m)/W, (s.l-m)/W, s.X), max(1e-10, 100*rough)+1e-15/short, -s.d.sum()*np.log(W)

# ---------- the likelihood, accurate far out: large exponents cancel in algebra, not in numbers
def logS(z): return np.where(z > 0, -z*z/2+np.log(erfcx(np.maximum(z, 0)/R2)/2), log_ndtr(-z))
def loglik(D, link, b, c):
    """L at b (n,) and c (n, q); rows of parameters."""
    b = np.atleast_1d(np.asarray(b, float)); c = np.atleast_2d(np.asarray(c, float)); u = c@D.X.T; B = b[:, None]
    zy = B*D.y+u; zl = np.where(D.new, -inf, B*np.where(D.new, 0, D.l)+u)
    if link == "cloglog":
        W = B*np.where(D.new, 0, D.D); cum = np.where(D.new, np.exp(zy), np.where(W > 1, -np.exp(zy)*np.expm1(-W), np.exp(zl)*np.expm1(np.minimum(W, 2))))
        t = np.where(D.d, np.log(B)+zy, 0)-cum
    else:
        w = B*np.where(D.new, 0, D.D)*(zy+zl)/2                      # (zy^2 - zl^2)/2
        both = ~D.new & (zl > 0)
        run = np.where(both, -w+np.log(erfcx(np.maximum(zy, 0)/R2))-np.log(erfcx(np.maximum(zl, 0)/R2)), logS(zy)-np.where(D.new, 0, logS(zl)))
        fail = np.log(B)-HL+np.where(both, -w-np.log(erfcx(np.maximum(zl, 0)/R2)/2), -zy**2/2-np.where(D.new, 0, logS(zl)))
        t = np.where(D.d, fail, run)
    t = t.sum(1); return np.where(np.isnan(t), -inf, t)

# ---------- the linear programme: can some mix be pushed for ever without any unit losing?
def mix(D, tol=1e-11):
    """(beta, delta), beta >= 0: every failure stays (beta y + x'delta = 0), every running unit falls or stays. None: there is none.
    Raises where it cannot tell to within rounding."""
    Y = np.concatenate([D.y, D.l[~D.new]]); m, s = Y.mean(), Y.std() or 1.
    A = np.column_stack([(D.y-m)/s, D.X]); sc = np.abs(A).max(0); A = A/np.where(sc > 0, sc, 1); F, R = A[D.d], A[~D.d]
    if np.linalg.matrix_rank(A[:, 1:]) < A.shape[1]-1: raise ValueError("aliased covariates")
    g = R.sum(0)-np.eye(A.shape[1])[0]*1e-3
    r = linprog(g, A_ub=R if len(R) else None, b_ub=np.zeros(len(R)) if len(R) else None, A_eq=F, b_eq=np.zeros(len(F)), bounds=[(0, 1)]+[(-1, 1)]*(A.shape[1]-1), method="highs")
    if r.status != 0: raise ValueError("no answer from the programme")
    if r.fun > -1e-9: return None
    if max(np.abs(F@r.x).max(), (R@r.x).max() if len(R) else 0) > tol: raise ValueError("not clear to within rounding")
    return r.x

# ---------- B
def _newton(f, k, steps=200):
    """to the top of a concave f (value, slope, second slope). Near it the gain that a step promises is lost in the rounding of f's values: the last steps are
    taken in full, without comparing values, for as long as that gain falls"""
    v, g, H = f(k); best = None
    for _ in range(steps):
        s = np.linalg.solve(-H+1e-14*np.trace(-H)*np.eye(len(k)), g); dec = g@s
        if not dec > 0: break
        if dec < 1e-11*(1+abs(v)):
            if best is not None and not dec < best[0]: return best[1]
            best = dec, k; n = f(k+s)
            if not np.isfinite(n[0]): break
            k = k+s; v, g, H = n; continue
        t = 1.
        while True:
            n = f(k+t*s)
            if n[0] >= v+t*dec/10: break
            t /= 2
            if t < 1e-14: return k
        k = k+t*s; v, g, H = n; best = None
    return k
def pulls(Z, need, most):
    """weights 0 <= x <= most with sum x_i Z_i = need, as near as can be: lsq_linear stops about 1e-8 short where one is exactly 0 or at its most"""
    x = lsq_linear(Z.T, need, bounds=(0, most), tol=1e-15).x; best = x, np.abs(need-Z.T@x).max(); size = np.abs(need).max()+1e-300
    for cut in (1e-5, 1e-7, 1e-9):
        lo = x < cut*size; hi = ~lo & (x > most-cut*size); on = ~lo & ~hi; y = np.where(hi, most, 0.)
        if on.any(): y[on] = np.linalg.lstsq(Z[on].T, need-Z.T@y, rcond=None)[0]
        left = np.abs(need-Z.T@y).max()
        if (y >= 0).all() and (y <= most).all() and left < best[1]: best = y, left
    return best[0]
def flat_cloglog(D):
    """max over k of sum_F x'k - sum exp(x'k)(y - l): (low, high, k)"""
    X, w = D.X, D.D
    def f(k): r = np.exp(X@k)*w; return X[D.d].sum(0)@k-r.sum(), X[D.d].sum(0)-X.T@r, -(X.T*r)@X
    k0 = np.zeros(X.shape[1]); k0[0] = np.log(D.d.sum()/w.sum()); k = _newton(f, k0); low = f(k)[0]
    # ceiling: if r_i >= 0 with sum r_i x_i = sum_F x_i, then x'k d-terms: L <= sum r_i (log(r_i / w_i) - 1)
    r = np.exp(X@k)*w; r = r+(X@np.linalg.solve((X.T*r)@X, X[D.d].sum(0)-X.T@r))*r
    return low, (np.where(r > 0, r*(np.log(np.maximum(r, 1e-300)/w)-1), 0)).sum() if np.all(r >= 0) else inf, k
def flat_probit(D):
    """max over k of sum_F log x'k - sum (y - l) max(x'k, 0), with x'k > 0 at the failures and <= 0 at units running
    from new: (low, high, k, held, pull), held = the units with x'k = 0 exactly, pull_i = what unit i pulls down with. -inf if no k does."""
    X, q = D.X, D.X.shape[1]; F, R = D.d, ~D.d & ~D.new; N = ~D.d & D.new
    if (F & D.new).any(): return -inf, -inf, None, None, None
    # is there such a k? push the failures' least x'k up
    r = linprog([0]*q+[-1], A_ub=np.vstack([np.column_stack([-X[F], np.ones(F.sum())])]+([np.column_stack([X[N], np.zeros(N.sum())])] if N.any() else [])),
                b_ub=np.zeros(F.sum()+N.sum()), bounds=[(-1, 1)]*q+[(None, 1)], method="highs")
    if r.status != 0: raise ValueError("no answer from the programme")
    if r.x[-1] < 1e-9: return -inf, -inf, None, None, None
    k = r.x[:q]*F.sum()/max((D.D[F]*(X[F]@r.x[:q])).sum()+(D.D[R]*np.maximum(X[R]@r.x[:q], 0)).sum(), 1e-9)
    w = np.where(R, D.D, 0.); wn = 10*F.sum()/max((D.D[F]*(X[F]@k)).sum(), 1e-9)*D.D[F].max()
    def Q(k):                                     # the thing itself
        u = X@k; return np.log(u[F]).sum()-(D.D[F]*u[F]).sum()-(D.D[R]*np.maximum(u[R], 0)).sum() if (u[F] > 0).all() else -inf
    for mu in 10.**-np.arange(0, 8.5, .5):        # max(u, 0) as mu log(1 + e^(u/mu)), and a price for a unit from new above 0
        ww = np.where(N, wn/mu**.5, w)
        def f(k):
            u = X@k
            if (u[F] <= 0).any(): return -inf, None, None
            e = 1/(1+np.exp(-u/mu)); v = np.log(u[F]).sum()-(D.D[F]*u[F]).sum()-(ww*mu*np.logaddexp(0, u/mu))[~F].sum()
            return v, X[F].T@(1/u[F]-D.D[F])-X[~F].T@(ww*e)[~F], -(X[F].T/u[F]**2)@X[F]-(X[~F].T*(ww*e*(1-e)/mu)[~F])@X[~F]
        k = _newton(f, k, 60)
    # the units held at 0, exactly: climb with them held, then see that each pulls with a part of its slope
    size = np.abs(X@k).max(); best = None
    for cut in (1e-3, 1e-4, 1e-5, 1e-6, 1e-2):
        z = (np.abs(X@k) < cut*size) & ~F; V = np.eye(q)
        if z.any(): _, sv, Vt = np.linalg.svd(X[z]); V = Vt[(sv > 1e-9).sum():].T
        if V.shape[1] == 0: continue
        on = R & ~z & (X@k > 0); XV = X@V
        def f(h):
            u = XV@h
            if (u[F] <= 0).any(): return -inf, None, None
            return np.log(u[F]).sum()-(D.D[F]*u[F]).sum()-(D.D[on]*u[on]).sum(), XV[F].T@(1/u[F]-D.D[F])-XV[on].T@D.D[on], -(XV[F].T/u[F]**2)@XV[F]
        h0 = V.T@k
        if not (XV[F]@h0 > 0).all(): continue
        try: k1 = V@_newton(f, h0)
        except np.linalg.LinAlgError: continue
        u = X@k1; u[z] = 0.
        if (u[N] > 0).any() or not (u[F] > 0).all(): continue
        # high: any a_i > 0 at the failures, 0 <= lam_i <= y - l at the running units (0 <= lam_i from new) with
        # sum_F a_i x_i = sum_F (y_i - l_i) x_i + sum lam_i x_i gives B <= -sum_F (1 + log a_i)
        lam = np.where(R & (u > 0), D.D, 0.); a = 1/u[F]; need = X[F].T@(a-D.D[F])-X[~F].T@lam[~F]
        if z.any():
            lam[z] = pulls(X[z], need, np.where(N[z], 1e30, np.maximum(w[z], 1e-300))); need = need-X[z].T@lam[z]
        W = a**2; st = W*(X[F]@np.linalg.lstsq((X[F].T*W)@X[F], -need, rcond=None)[0]); a = a+st; left = np.abs(-need-X[F].T@st).max()
        high = -(1+np.log(a)).sum() if (a > 0).all() and left < 1e-9 else inf; low = Q(k1 if not z.any() else k1)
        if best is None or high-low < best[1]-best[0]: best = (low, high, k1, z, lam)
        if high-low < 1e-10*(1+abs(low)): break
    return best if best is not None else (Q(k), inf, k, None, None)
def bound(D, link):
    """After mix() found nothing: (low, high, k). -inf: the likelihood falls without end on every way out."""
    if link == "cloglog": return flat_cloglog(D) if not D.new.any() else (-inf, -inf, None)
    return flat_probit(D)[:3]
def slope(D, link, k, size=False):
    """How the likelihood starts from the flat law k: per unit of b (cloglog), of b^2 (probit). size: with the sum of its terms' sizes, for a margin."""
    u = D.X@k; sq = np.where(D.new, 0, (D.y**2-np.where(D.new, 0, D.l)**2)/2)
    if link == "cloglog": t = [D.d*D.y, -np.exp(u)*sq]
    else: p = u > 0; w = np.where(p, u, 1); t = [np.where(D.d, D.y/w+1/w**2, 0), -np.where(p, sq+np.where(D.new, 0, D.D)/w, 0)]
    v = sum(x.sum() for x in t); return (v, sum(np.abs(x).sum() for x in t)) if size else v
def early(D, margin=1e-10):
    """The covariates only name groups (as many different rows of X as columns), and in every group the failures' mean y is not above
    the middle of the time watched: no maximum for the LogNormal either (section 3 of the argument)."""
    rows, g = np.unique(D.X, axis=0, return_inverse=True); g = g.ravel()
    if len(rows) != D.X.shape[1] or D.new.any(): return False
    for i in range(len(rows)):
        k = g == i; w = D.y[k & D.d].mean()-((D.y**2-D.l**2)/2)[k].sum()/D.D[k].sum()
        if w > -10*margin: return False                                            # ages on [0, 1]
    return True
def verdict(D, link):
    """('none' | 'maximum' | 'compare', B, why)"""
    D, margin, add = D.unit()
    if mix(D) is not None: return "none", inf, "a mix"
    r = bound(D, link); B = r[1]+add
    if B == -inf: return "maximum", B, "falls on every way out"
    s, size = slope(D, link, r[2], True); near = margin*size                       # a slope this close to 0 has no sign to be sure of
    if link == "cloglog": return ("maximum" if s > near else "none" if s < -near else "compare"), B, "slope, one hill"
    u = D.X@r[2]; edge = (np.abs(u[~D.d]) < 1e-7*np.abs(u).max()).any()
    if s > near and not edge: return "maximum", B, "slope"
    if D.d.all(): return ("none" if s < -near else "compare"), B, "slope, one hill"
    if early(D, margin): return "none", B, "early in every group"
    return "compare", B, "a unit at rate 0" if edge else "no rise"
