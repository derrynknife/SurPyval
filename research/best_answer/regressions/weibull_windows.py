"""Part 6: WeibullAFT, WeibullPH (y the log age) and GumbelPH (y the age): exact failures in windows (l, r], and running units.

groups()   no covariate, or one factor (every group free): whether L has a maximum, decided both ways, in ball arithmetic (python-flint)
limits()   B with one covariate on a line, or none: every way out, each with a floor and a ceiling
A unit is (d, y, l, r, x): l None: from new; r None: no end. d = 0 (running) only with r None. log = True: y is the log of the age given.
The hazard per unit of y is exp(x'k + b y). The argument is in README.md.
"""
import math, heapq
import numpy as np
from scipy.optimize import minimize
from flint import arb
import logistic as lg
from logistic import num, up, dn, Open
one, zero = arb(1), arb(0); inf = math.inf
def I(b, p, q):
    """integral of e^(bv) over (p, q), p None: from minus infinity; and that of v e^(bv)"""
    if p is None: x = (b*q).exp()/b; return x, x*q-x/b
    if float(b) == 0: return q-p, (q*q-p*p)/2
    x = (b*p).exp()*(b*(q-p)).expm1()/b; return x, (q*(b*q).exp()-p*(b*p).exp())/b-x/b
def phi(t):                                                                       # -log(1 - exp(-e^t)), convex and falling
    e = t.exp(); return -(-(-e).expm1()).log() if t < 5 else (-(-e).exp()).log1p()*-1
class Held:
    """units at one covariate value, free in kappa, and beside them units whose hazard has gone to 0: those that failed keep the law e^(bv) on their windows"""
    def __init__(o, rows, minus): o.rows, o.minus = rows, minus
    def at(o, b, k):
        v = zero
        for d, y, l, r in o.minus: v += b*y-I(b, l, r)[0].log() if d else zero
        for d, y, l, r in o.rows:
            v -= k.exp()*I(b, l, y)[0]
            if d: v += k+b*y+(phi(k+I(b, l, r)[0].log()) if r is not None else zero)
        return v
    def cap(o, b0, b1, k0, k1):
        """not passed on the box: a tangent for each concave part; log of the hazard over a window lies above its tangent, and phi of that below a chord"""
        B0, B1, K0, K1 = arb(b0), arb(b1), arb(k0), arb(k1); b, k = (B0+B1)/2, (K0+K1)/2; hb, hk = (B1-B0)/2, (K1-K0)/2; v = gb = gk = zero; e = k.exp()
        for d, y, l, r in o.minus:
            if d: i, j = I(b, l, r); v += b*y-i.log(); gb += y-j/i
        for d, y, l, r in o.rows:
            i, j = I(b, l, y); v -= e*i; gb -= e*j; gk -= e*i
            if d:
                v += k+b*y; gk += 1; gb += y
                if r is not None: i, j = I(b, l, r); m = j/i; t = k+i.log(); h = hk+abs(m)*hb; p, q = phi(t-h), phi(t+h); g = (q-p)/(2*h); v += (p+q)/2; gk += g; gb += g*m
        return up(v+abs(gb)*hb+abs(gk)*hk), float(hb) > float(hk)
class Flat:
    """b = 0: rates e^theta, theta between its values at the least and the greatest covariate"""
    def __init__(o, rows): o.rows = rows                                             # (d, y - l, r - l or None, share of the second value)
    def at(o, s, t):
        v = zero
        for d, D, W, m in o.rows: h = s*(1-m)+t*m; v += (h if d else zero)-h.exp()*D+(phi(h+W.log()) if d and W is not None else zero)
        return v
    def cap(o, s0, s1, t0, t1):
        S0, S1, T0, T1 = arb(s0), arb(s1), arb(t0), arb(t1); s, t = (S0+S1)/2, (T0+T1)/2; hs, ht = (S1-S0)/2, (T1-T0)/2; v = gs = gt = zero
        for d, D, W, m in o.rows:
            h = s*(1-m)+t*m; e = h.exp()*D; v -= e; g = -e; w = hs*(1-m)+ht*m
            if d: v += h; g += 1
            if d and W is not None: a = h+W.log(); p, q = phi(a-w), phi(a+w); v += (p+q)/2; g += (q-p)/(2*w)
            gs += g*(1-m); gt += g*m
        return up(v+abs(gs)*hs+abs(gt)*ht), float(hs) > float(ht)
def tilts(minus, b0, b1):
    """highest over b0 <= b <= b1 of the sum of b y - log of the integral of e^(bv): concave"""
    F = lambda b: sum((b*y-I(b, l, r)[0].log() for d, y, l, r in minus if d), zero); G = lambda b: sum((y-(lambda z: z[1]/z[0])(I(b, l, r)) for d, y, l, r in minus if d), zero)
    if not any(d for d, *_ in minus): return zero, zero, b0
    a, c = max(b0, 1e-9), b1
    for _ in range(200):
        m = math.sqrt(a*c)
        if G(arb(m)) > 0: a = m
        else: c = m
        if c/a < 1+1e-13: break
    b = arb(a); g = G(b); return F(b), F(b)+max(up(g), 0.)*(arb(b1)-b)+max(-dn(g), 0.)*(b-arb(b0)), a
def best(f, starts, low=None):
    """a value that is reached, near the highest that a search finds"""
    top = None
    for q in starts:
        r = minimize(f, q, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=700))
        if np.isfinite(r.fun) and (top is None or r.fun < top.fun): top = r
    return top.x
def quiet(f):
    def g(q):
        try: v = float(f(q)); return -v if math.isfinite(v) else 1e15
        except (ValueError, OverflowError, ZeroDivisionError): return 1e15
    return g
def far_b(rows, minus, low, n):
    """b beyond which every value is below low - 1: each unit is at most log b + 3/2 less b times how far it is from where the law gathers"""
    D = [float(y-l) for d, y, l, r in rows+minus if l is not None]; pts = [float(y) for d, y, l, r in rows]+[float(r) for d, y, l, r in rows if r is not None]
    dist = lambda w: sum((max(min(w, float(r) if r is not None else inf)-float(y), 0) if d else 0)+max(float(y)-w, 0) for d, y, l, r in rows); far = sum(float(r-y) for d, y, l, r in minus if d)
    ends = [dist(w) for w in pts]+([sum(float(r-y) if d else 0 for d, y, l, r in rows)] if all(r is not None or not d for d, y, l, r in rows) else [])
    k = (min(ends) if ends else 0)+far
    if not k > 1e-9: raise Open("a mix, or too near one")
    b = max([1/x for x in D if x > 0]+[n/k, 1.])*1.01
    while n*math.log(b)+1.5*n-b*k*(1-1e-9) > low-1: b *= 1.3
    return b
def pattern(rows, minus, low0, tol=1e-7, most=40000):
    """(floor, ceiling, boxes) of one value held and the others' hazard gone; low0: a value reached elsewhere (or minus infinity)"""
    H = Held(rows, minus); n = sum(d for d, *_ in rows+minus); f = quiet(lambda q: H.at(arb(math.exp(min(q[0], 12))), arb(q[1])))
    q = best(f, [(math.log(b), k-b/2) for b in (.05, .7, 4, 20) for k in (-2, 1, 3)]); at = (arb(math.exp(min(q[0], 12))), arb(q[1])); low = dn(H.at(*at)); goal = max(low, low0) if low0 > -inf else low; b1 = far_b(rows, minus, goal, max(n, 1))
    new = any(d and l is None for d, y, l, r in rows+minus); cap1 = lambda b: sum(math.log(b/-math.expm1(-b*float(y-l))) if l is not None else math.log(b) for d, y, l, r in rows+minus if d); b0 = 0.
    if new:
        b0 = min(1e-3, b1/2)
        while cap1(b0) > goal-1: b0 /= 4
    shut = all(r is not None or not d for d, y, l, r in rows); ends = []; I1 = [(I(arb(b1), l, r)[0] if l is not None else arb(b1*1.0001).exp()/arb(b0)) for d, y, l, r in rows if d and r is not None]
    if shut: a, c, _ = tilts(rows+minus, b0, b1); ends.append((dn(a), up(c))); low = max(low, dn(a)); goal = max(goal, low)
    top = cap1(b1)+n; V = 5.
    while (up(sum(I1, zero)*(-arb(V)).exp()) > tol/4) if shut else (top+b1-V > goal-1): V += 2
    U = 2.
    def beyond(k):                                                                # what one unit is worth for kappa >= k: falls from there
        w = inf
        for d, y, l, r in rows:
            g = math.exp(min(k, 600))*(float(y-l) if l is not None else 1/b1)
            if g > 1.5: w = min(w, (k+b1-g+.3) if d else -g)
        return w
    while top+beyond(U) > goal-1: U += .5
    c, m = lg.search(H, b0, b1, -V, U, goal, tol, most); return low, max([c]+[e[1]+tol/4 for e in ends]), m
def flat(rows, edges, low0, tol=1e-7, most=40000):
    """b = 0 with every kappa finite: (floor, ceiling, boxes). edges: the ceiling of what one end's rate going to 0 gives."""
    F = Flat(rows); f = quiet(lambda q: F.at(arb(q[0]), arb(q[1]))); q = best(f, [(a, b) for a in (-1, 1, 3) for b in (-1, 1, 3)]); low = dn(F.at(arb(q[0]), arb(q[1]))); goal = max(low, low0)
    top = sum(-math.log(float(D)) for d, D, W, m in rows if d)+1; ms = sorted({float(m) for *_, m in rows}); worth = lambda k, end: min([(k-math.exp(min(k, 600))*float(D)+.3 if d else -math.exp(min(k, 600))*float(D)) for d, D, W, m in rows if float(m) == end and math.exp(min(k, 600))*float(D) > 1.5]+[inf])
    U = 2.
    while top+max(worth(U, 0.), worth(U, 1.)) > goal-1: U += .5
    gap = min([m for m in ms if m > 0]+[1-m for m in ms if m < 1]); V = 5.
    while sum(math.exp(-V)*float(W) for d, D, W, m in rows if d and W is not None) > tol/4 or (any(d and W is None for d, D, W, m in rows) and top-V > goal-1): V += 2
    lo = -(V+U)/gap; c, m = lg.search(F, lo, U, lo, U, goal, tol, most); return low, max(c, max(edges, default=-inf)+tol/4), m
def scaled(un, log):
    """ages (or log ages) on [0, 1], and what that adds to L"""
    a = lambda v: None if v is None else num(v).log() if log else num(v); R = [(d, a(y), a(l), a(r), x) for d, y, l, r, x in un]; pts = [v for d, y, l, r, x in R for v in (y, l, r) if v is not None]
    m = min(pts, key=float); W = max(pts, key=float)-m; s = lambda v: None if v is None else (v-m)/W; return [(d, s(y), s(l), s(r), x) for d, y, l, r, x in R], -sum(d for d, *_ in R)*W.log()
def limits(un, log, tol=1e-7):
    """(floor, ceiling, [(name, floor, ceiling, boxes)]) of B, the programme having found no mix"""
    R, add = scaled(un, log)
    vals = sorted({x for *_, x in R}); out = []; can = lambda u: not u[0] or u[3] is not None; best_ = -inf; none = len(vals) == 1; edge = {}
    if none:                                                                       # no covariate: the laws e^(theta v), theta > 0 where every window ends, theta < 0 where every unit joined late
        rows = [u[:4] for u in R]; n = sum(d for d, *_ in rows)
        if all(can(u) for u in R): b1 = far_b([], rows, -1e3*n, n); lo, hi, at = tilts(rows, 0., b1); assert dn(lo) > -1e3*n; out.append(("tilt", dn(lo), up(hi), 0))
        if all(l is not None for d, y, l, r in rows):
            G = lambda k: sum(((k if d else zero)-k.exp()*(y-l)+(phi(k+(r-l).log()) if d and r is not None else zero) for d, y, l, r in rows), zero); q = best(quiet(lambda z: G(arb(z[0]))), [(v,) for v in (-3, 0, 2, 4)]); x = arb(math.exp(q[0])); dr = sum(((1/x if d else zero)-(y-l)-((r-l)/(x*(r-l)).expm1() if d and r is not None else zero) for d, y, l, r in rows), zero)
            top = 1/min(float(y-l) for d, y, l, r in rows if d)*4*n+4*float(x); out.append(("flat", dn(G(arb(q[0]))), up(G(arb(q[0]))+max(up(dr), 0.)*top+max(-dn(dr), 0.)*x), 0))    # concave in the rate, which is not worth more than top
    else:
        for v in vals:
            for side in (1, -1):
                minus = [u for u in R if side*(u[4]-v) < 0]
                if not minus or any(side*(u[4]-v) > 0 for u in R) or not all(can(u) for u in minus): continue
                lo, hi, k = pattern([u[:4] for u in R if u[4] == v], [u[:4] for u in minus], best_, tol); best_ = max(best_, lo); out.append((("held", v), lo, hi, k))
        if all(u[2] is not None for u in R):
            rows = [(d, y-l, None if r is None else r-l, num(x-vals[0])/num(vals[-1]-vals[0])) for d, y, l, r, x in R]; lo, hi, k = flat(rows, [o[2] for o in out], best_, tol); out.append(("flat", lo, hi, k))
    if not out: return -inf, -inf, []
    return max(o[1] for o in out)+dn(add), max(o[2] for o in out)+up(add), out
def span(b0, b1, p, q):
    """integral of e^(bv) over (p, q), 0 <= p, q <= 1: from below and from above over b0 <= b <= b1"""
    if p is None: return (arb(b0)*q).exp()/arb(b1), (arb(b1)*q).exp()/arb(b0)
    return I(arb(b0), p, q)[0], I(arb(b1), p, q)[0]
def lean(rows, b0, b1):
    """D(b), the slope of L in e^kappa at 0, from above over b0 <= b <= b1: the sum of half the integral over (l, r] less the integral over (l, y]"""
    return sum(((span(b0, b1, l, r)[1]/2 if d else zero)-span(b0, b1, l, y)[0] for d, y, l, r in rows), zero)
def tip(rows, b1, k0, k1):
    """slope of L in b from above over 0 <= b <= b1, k0 <= kappa <= k1 (every unit joined late)"""
    v = zero; e0, e1 = arb(k0).exp(), arb(k1).exp(); J = lambda p, q: (q*q-p*p)/2
    for d, y, l, r in rows:
        v -= e0*J(l, y)
        if d: v += y
        if d and r is not None: v -= e0*J(l, r)/(e1*(arb(b1)*r).exp()*(r-l)).expm1()
    return v
class Group:
    """the units of one group: F(b, kappa) with kappa its own"""
    def __init__(o, rows):
        o.rows = rows; o.H = Held(rows, []); o.f = [u for u in rows if u[0]]; o.shut = all(u[3] is not None for u in o.f); o.V = 34.; o.U = 0.
    def dist(o):                                                                    # least over where the law gathers of what the units are away from it
        R = [(d, float(y), inf if r is None else float(r)) for d, y, l, r in o.rows]; D = lambda w: sum((max(min(w, r)-y, 0) if d else 0)+max(y-w, 0) for d, y, r in R)
        return min([D(w) for d, y, r in R for w in (y, r) if w < inf]+([sum(r-y for d, y, r in R if d)] if o.shut else []))
    def hold(o, b):
        """highest F at this b, in floating point: (value, kappa), kappa None if it is the value with no hazard. F is concave in e^kappa"""
        B = arb(b); D = up(lean(o.rows, b, b)) if o.shut else 1.
        if D <= 0: return o.zero(B), None
        lo, hi = -40.-b, o.U+5                                                           # slope of F in kappa
        S = [(d, float(I(B, l, y)[0]), None if r is None or not d else float(I(B, l, r)[0])) for d, y, l, r in o.rows] if b > 0 else [(d, float(y-l), None if r is None or not d else float(r-l)) for d, y, l, r in o.rows]
        for _ in range(60):
            k = (lo+hi)/2; e = math.exp(k); g = sum((1 if d else 0)-e*i-((1 if e*j == 0 else e*j/math.expm1(e*j) if e*j < 700 else 0) if j is not None else 0) for d, i, j in S)
            if g > 0: lo = k
            else: hi = k
        return (o.H.at(B, arb(lo)) if b > 0 else sum(((arb(lo) if d else zero)-arb(lo).exp()*(y-l)+(phi(arb(lo)+(r-l).log()) if d and r is not None else zero) for d, y, l, r in o.rows), zero)), lo
    def zero(o, b): return sum((b*y-(I(b, l, r)[0] if b > 0 else r-l).log() for d, y, l, r in o.f), zero)
    def cap(o, p, q, width):
        """ceiling of F over p <= b <= q and every kappa, and the cells that reach within 1 of it"""
        heap = [(-inf, -o.V-(q if o.shut else 0), o.U)]
        while True:
            c, k0, k1 = heapq.heappop(heap)
            if k1-k0 <= width: heapq.heappush(heap, (c, k0, k1)); break
            m = (k0+k1)/2
            for x in ((k0, m), (m, k1)): heapq.heappush(heap, (-min(o.H.cap(p, q, *x)[0], -c),)+x)
        return -c, heap
    def reaching(o, heap, q, least, width):
        """the cells of cap() that may reach least for 0 <= b <= q, halved until none is wider than width; None: too many, the strip is too wide for that"""
        todo = list(heap); out = []; count = 0
        while todo:
            count += 1
            if count > 600: return None
            c, k0, k1 = todo.pop()
            if -c < least: continue
            if k1-k0 <= width: out.append((k0, k1)); continue
            m = (k0+k1)/2; todo += [(-min(o.H.cap(0., q, *x)[0], -c),)+x for x in ((k0, m), (m, k1))]
        return out
    def tail(o, p, q): return up(tilts(o.rows, p, q)[1]) if o.f else 0.                # ceiling of the value with no hazard
def mixed(un):
    """a mix, where every group has a kappa of its own: told by comparing the ages as given. Some group has no failure inside its window, or in every group no unit is older than
    the youngest such failure"""
    G = {}
    for d, y, l, r, x in un: a = G.setdefault(x, ([], [])); a[0].append(y); a[1].extend([y] if d and (r is None or y < r) else [])
    return any(not hi for lo, hi in G.values()) or all(max(lo) <= min(hi) for lo, hi in G.values())
def groups(un, log, tol=None, most=6000):
    """Every group with a kappa of its own (no covariate, or one factor). ('maximum' | 'none' | 'open', why, floor and ceiling of B, strips)
    tol: how close the ceiling is to come; None: as close as the verdict needs, and no ceiling (None) where the verdict is 'none'"""
    if mixed(un): return "none", "a mix", inf, inf, 0
    R, add = scaled(un, log); G = [Group([u[:4] for u in R if u[4] == v]) for v in sorted({u[4] for u in R})]; late = all(u[2] is not None for u in R); new = any(u[0] and u[2] is None for u in R); n = sum(u[0] for u in R); shift = float(add)
    if not late and not any(g.shut for g in G): return "maximum", "no way out", -inf, -inf, 0
    k = sum(g.dist() for g in G)
    if not k > 1e-9: raise Open("a mix, or too near one")
    fail = [u for u in R if u[0]]; cap1 = lambda b: sum(math.log(b/-math.expm1(-b*float(u[1]-u[2]))) if u[2] is not None else math.log(b) for u in fail)
    b1 = max([1/float(u[1]-u[2]) for u in R if u[2] is not None]+[n/k, 1.])*1.01; far = lambda b: n*math.log(b)+1.5*n-b*k*(1-1e-9)
    # what is reached: M(b), and M with one group's hazard gone
    for g in G: g.U = 60.
    def reach(b):
        P = [g.hold(b) for g in G]; full = sum((p[0] for p in P), zero); gone = [dn(full-p[0]+g.zero(arb(b))) for g, p in zip(G, P) if g.shut]; return dn(full), max(gone, default=-inf), all(p[1] is not None for p in P)
    first = max(reach(1.)[:2])
    while far(b1) > first-1: b1 *= 1.3                                              # nothing higher than what b = 1 gives lies beyond
    grid = [math.exp(t) for t in np.linspace(math.log(1e-3), math.log(b1), 60)]; V = [reach(b) for b in grid]
    def peak(j):
        """the highest of what a search from each local peak of the scan finds"""
        found = []; w = (math.sqrt(5)-1)/2; f = lambda t: reach(math.exp(t))[j]; high = max(v[j] for v in V)
        for i in range(60):
            if not V[i][j] > max(high-3, -inf) or i and V[i-1][j] > V[i][j] or i < 59 and V[i+1][j] > V[i][j]: continue
            lo, hi = math.log(grid[max(i-1, 0)]), math.log(grid[min(i+1, 59)]); a, c = hi-w*(hi-lo), lo+w*(hi-lo); fa, fc = f(a), f(c); found.append((V[i][j], math.log(grid[i])))
            for _ in range(32):
                if fa > fc: hi, c, fc = c, a, fa; a = hi-w*(hi-lo); fa = f(a)
                else: lo, a, fa = a, c, fc; c = lo+w*(hi-lo); fc = f(c)
            found += [(fa, a), (fc, c)]
        return max(found, default=(-inf, 0.))
    B0, t = peak(1); flat = reach(0.) if late else None
    if late: B0 = max(B0, flat[0])
    elif not new: B0 = max(B0, reach(1e-9)[1])
    top, at = peak(0); goal = B0
    while far(b1) > goal-1: b1 *= 1.3
    b0 = min(1e-3, b1/2) if new else 0.
    while new and cap1(b0) > goal-1: b0 /= 4
    high = cap1(b1)+n
    for g in G:                                                                     # kappa outside (-V, U): below B whatever the others do; or, with no hazard at the end, next to that value
        if not g.shut: g.V = max(34., high+b1-goal+2)
        g.U = 2.
        def worth(k):
            w = inf
            for d, y, l, r in g.rows:
                e = math.exp(min(k, 600))*(float(y-l) if l is not None else 1/b1)
                if e > 1.5: w = min(w, (k+b1-e+.3) if d else -e)
            return w
        while high+worth(g.U) > goal-1: g.U += .5
    # the ceiling of B: strips of b, highest first
    def strip(p, q):
        C = []; w = max(q-p, 1e-9)
        for g in G:
            c, cells = g.cap(p, q, w); z = g.tail(p, q) if g.shut else -inf; s = z+up(sum((span(p, q, l, r)[1] for d, y, l, r in g.f), zero)*arb(-g.V-q).exp()/2) if g.shut and (p > 0 or not any(u[2] is None for u in g.f)) else (inf if g.shut else -inf); C.append((max(c, s), z, cells, s))
        return C
    def gone(C): s = sum(c[0] for c in C); return inf if s == inf else max((s-c[0]+c[1] for c, g in zip(C, G) if g.shut), default=-inf)
    count = 0; want = tol if tol else (top-B0)/2; B1 = None
    if tol or want > 1e-8:
        B1 = up(sum((g.hold(0.)[0] for g in G), zero))+1e-9 if late else -inf          # hold() is at the top of a concave function to 1e-15 in kappa
        if any(g.shut for g in G):
            C = strip(b0, b1); heap = [(-gone(C), b0, b1)]
            while -heap[0][0] > B0+want:
                c, p, q = heapq.heappop(heap); count += 1
                if count > most: return "open", "too many strips", B0+shift, -c+shift, count
                m = (p+q)/2 if p == 0 or q/p < 4 else math.sqrt(p*q); B0 = max(B0, reach(m)[1])        # a peak that the scan stepped over
                for x in ((p, m), (m, q)): C = strip(*x); heapq.heappush(heap, (-min(gone(C), -c),)+x)
            B1 = max(B1, B0+want)
        if top > B1+1e-10*(1+abs(B0)+n): return "maximum", "a fit above B", B0+shift, B1+shift, count
    end = None if B1 is None else B1+shift
    eps = 1e-10*(1+abs(B0)+n)                                                       # sums of a few floats, each off by far less
    # none: every strip below B, by a group whose hazard is best gone, by a ceiling, or by the slope at b = 0
    todo = [(b0, b1)]
    while todo:
        p, q = todo.pop(); count += 1
        if count > most: return "open", "too many strips", B0+shift, end, count
        if any(g.shut and lean(g.rows, p, q) < 0 for g in G): continue
        if (p > 0 or not late) and q-p > 1e-3*q and reach((p+q)/2 if p == 0 else math.sqrt(p*q))[0] >= B0: s = inf   # no ceiling can be below B
        else: C = strip(p, q); s = sum(c[0] for c in C)
        if s < B0-eps: continue
        if s < inf and p == 0 and late:
            for width in (1e-1, 1e-2, 1e-3, 1e-4):
                v = zero
                for g, c in zip(G, C):
                    least = B0-eps-s+c[0]; live = None if c[3] >= least else g.reaching(c[2], q, least, width)
                    if live is None: v = None; break
                    v += max((tip(g.rows, q, *x) for x in live), key=up, default=zero)
                if v is None or v < 0: break
            if v is not None and v < 0: continue
        if q-p < 1e-6*max(q, 1e-2): return "open", "next to b = %.4g" % p, B0+shift, end, count
        m = (p+q)/2 if p == 0 or q/p < 4 else math.sqrt(p*q); todo += [(m, q), (p, m)]
    return "none", "", B0+shift, end, count
