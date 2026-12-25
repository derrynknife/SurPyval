"""Part 7: WeibullAFT, WeibullPH (y the log age) and GumbelPH (y the age): any rows, seen through windows (l, r], at least one exact failure.

groups()   no covariate, or one factor (every group free): whether L has a maximum, decided both ways, in ball arithmetic (python-flint)
A unit is (s, e, l, r, x): it failed after s and by e, and would not be known of unless it failed after l and by r. e = s: an exact failure; e None: still running at s,
and r is None too; l None: from new; r None: no end. s = l: found failed by e, nothing else known. A unit still running at s in a window that ends has e = r.
The hazard per unit of y is exp(k + b y). The argument is in README.md; part 6 (weibull_windows.py) is the case of exact failures.
"""
import math, heapq
import numpy as np
from flint import arb
from logistic import num, up, dn, Open
from weibull_windows import I, phi, tilts
one, zero = arb(1), arb(0); inf = math.inf
# x / (e^x - 1). Beyond 1000 it's below 1e-400: as the slope of a tangent 0 does as well, up() adds more than the difference
def ratio(x): return one if x.contains(0) else x/x.expm1() if x < 1000 else zero
def logI(b, p, q): return b*q-b.log() if p is None else I(b, p, q)[0].log()
def least(b0, b1, p, q, at):
    """below the integral of e^(b (v - at)) over (p, q) for every b0 <= b <= b1: at each v the lower of the two ends"""
    v = zero
    if q > at: a = at if p is None or not p > at else p; v += (-b0*at).exp()*I(b0, a, q)[0] if float(b0) > 0 else q-a
    if p is None or p < at: c = at if q > at else q; v += (-b1*at).exp()*I(b1, p, c)[0]
    return v
class Rows:
    """one group's rows, F(b, k) with k its own. sort: 'x' exact, 'j' failed in a range, 'r' running"""
    def __init__(o, rows): o.rows = [("r" if e is None else "x" if s is not None and e is s else "j", s, e, l, r) for s, e, l, r in rows]
    def at(o, b, k):
        v = zero; h = k.exp()
        for t, s, e, l, r in o.rows:
            if s is not None and s is not l: v -= h*I(b, l, s)[0]
            if t == "x": v += k+b*s
            if t == "j": v -= phi(k+logI(b, s, e))
            if t != "r" and r is not None: v += phi(k+logI(b, l, r))
        return v
    def cap(o, b0, b1, u0, u1, at=0.):
        """not passed on the box b0 <= b <= b1, u0 <= u <= u1, where k = u - b at: L's ridge runs along such a line, at being where the law gathers. Tangents for the concave parts. -log(1 - exp(-H)) of the window: log H is above its tangent plane, then a chord. log(1 - exp(-H)) of
        the range: log H is below its chord in b, then a tangent"""
        B0, B1, K0, K1, T = arb(b0), arb(b1), arb(u0), arb(u1), arb(at); b = (B0+B1)/2; k = (K0+K1)/2-b*T; hb, hk = (B1-B0)/2, (K1-K0)/2; v = gb = gk = zero; h = k.exp()
        for t, s, e, l, r in o.rows:
            if s is not None and s is not l:
                i, j = I(b, l, s)
                if up(abs(j/i-T)*hb+hk) < .5: v -= h*i; gb -= h*j; gk -= h*i
                else: v -= K0.exp()*least(B0, B1, l, s, T)                              # a tangent of -exp overshoots there: the highest it gets
            if t == "x": v += k+b*s; gk += 1; gb += s
            if t == "j":
                y0, y1 = logI(B0, s, e), logI(B1, s, e); m = (y1-y0)/(2*hb); q = k+(y0+y1)/2; v -= phi(q); g = ratio(q.exp()); gk += g; gb += g*m
            if t != "r" and r is not None: i, j = I(b, l, r); m = j/i; q = k+i.log(); w = hk+abs(m-T)*hb; p, z = phi(q-w), phi(q+w); g = (z-p)/(2*w); v += (p+z)/2; gk += g; gb += g*m
        return up(v+abs(gb-T*gk)*hb+abs(gk)*hk)
class Group:
    def __init__(o, rows):
        o.R = Rows(rows); o.rows = o.R.rows; o.shut = all(t == "r" or r is not None for t, s, e, l, r in o.rows); o.U = 60.; o.V = 34.
        keep = [u for u, (t, s, e, l, r) in zip(rows, o.rows) if not (t == "j" and s is None)]; o.certain = len(keep) < len(rows)      # found failed, from new: they become certain as b goes to 0
        o.late = Group(keep) if o.certain else o; o.late.sure = [(e, r) for t, s, e, l, r in o.rows if t == "j" and s is None]
    def dist(o):
        """least, over where the law gathers, of what the rows are away from it"""
        def D(w):
            v = 0.
            for t, s, e, l, r in o.rows:
                if t != "r" and w > float(e): v += min(w, inf if r is None else float(r))-float(e)
                if s is not None and (t == "x" or s is not l): v += max(float(s)-w, 0)
            return v
        pts = [float(q) for t, s, e, l, r in o.rows for q in (s, e, r) if q is not None]; return min([D(w) for w in pts]+([D(1e300)] if o.shut else [])) if pts else 0.
    def parts(o, b): return [(t, float(I(b, l, s)[0]) if s is not None and s is not l else 0., float(I(b, s, e)[0]) if t == "j" else None, float(I(b, l, r)[0]) if t != "r" and r is not None else None) for t, s, e, l, r in o.rows]
    def lean(o, p, q):
        """slope of F in e^k at 0, from above over p <= b <= q"""
        v = zero; P, Q = arb(p), arb(q); lo = lambda a, c: (P*c).exp()/Q if a is None else I(P, a, c)[0]; hi = lambda a, c: ((Q*c).exp()/P if p > 0 else arb(inf)) if a is None else I(Q, a, c)[0]
        for t, s, e, l, r in o.rows:
            if s is not None and s is not l: v -= lo(l, s)
            if t != "r": v += hi(l, r)/2
            if t == "j": v -= lo(s, e)/2
        return v
    def lean_top(o, p, q): return [(arb(q)*r).exp()/arb(p) if l is None else I(arb(q), l, r)[0] for t, s, e, l, r in o.rows if t != "r"]
    def gone(o, b): return sum(((b*s if t == "x" else logI(b, s, e))-logI(b, l, r) for t, s, e, l, r in o.rows if t != "r"), zero)
    def hold(o, b):
        """highest F at this b, in floating point: (value, k), k None if it's the value with no hazard"""
        if not o.rows: return zero, 0.
        B = arb(b)
        if o.shut and up(o.lean(b, b)) <= 0: return o.gone(B), None
        lo, hi = -40.-b+min(0., math.log(b) if b > 0 else 0.), o.U+5; S = o.parts(B); x = lambda y: 1. if y == 0 else y/math.expm1(y) if y < 700 else 0.
        for _ in range(64):
            k = (lo+hi)/2; h = math.exp(k); g = sum(-h*a+(1. if t == "x" else 0.)+(x(h*c) if c is not None else 0.)-(x(h*A) if A is not None else 0.) for t, a, c, A in S)
            if g > 0: lo = k
            else: hi = k
        return o.R.at(B, arb(lo)), lo
    def ridge(o, b):
        if b < 1 or not o.rows: return 0.
        k = o.hold(b)[1]; return 0. if k is None else round(min(max((math.log(b)-k)/b, 0.), 2.), 6)
    def cap(o, p, q, width, V, at):
        if not o.rows: return 0., []
        heap = [(-inf, -V+p*at, o.U+q*at)]
        while True:
            c, k0, k1 = heapq.heappop(heap)
            if k1-k0 <= width: heapq.heappush(heap, (c, k0, k1)); return -c, heap
            m = (k0+k1)/2
            for x in ((k0, m), (m, k1)): heapq.heappush(heap, (-min(o.R.cap(p, q, *x, at), -c),)+x)
    def reaching(o, heap, q, least, width):
        todo = list(heap); out = []; count = 0
        while todo:
            count += 1
            if count > 600: return None
            c, k0, k1 = todo.pop()
            if -c < least: continue
            if k1-k0 <= width: out.append((k0, k1)); continue
            m = (k0+k1)/2; todo += [(-min(o.R.cap(0., q, *x), -c),)+x for x in ((k0, m), (m, k1))]
        return out
    def tail(o, p, q):
        """ceiling, over p <= b <= q, of the value with no hazard: tangents for -log I of the windows, chords for log I of the ranges"""
        P, Q = arb(p), arb(q); b = (P+Q)/2; h = (Q-P)/2; v = g = zero
        for t, s, e, l, r in o.rows:
            if t == "r": continue
            if l is None and s is None: v += b*(e-r); g += e-r; continue                  # exactly this
            i, j = I(b, l, r); v -= i.log(); g -= j/i
            if t == "x": v += b*s; g += s
            else: y0, y1 = logI(P, s, e), logI(Q, s, e); v += (y0+y1)/2; g += (y1-y0)/(2*h)
        return up(v+abs(g)*h)
    def tip(o, q, k0, k1):
        """slope of F in b from above over 0 <= b <= q, k0 <= k <= k1, every row late"""
        v = zero; e0, e1 = arb(k0).exp(), arb(k1).exp(); J = lambda a, c: (c*c-a*a)/2; Q = arb(q)
        for t, s, e, l, r in o.rows:
            if s is not l: v -= e0*J(l, s)
            if t == "x": v += s
            if t == "j": v += e1*(Q*e).exp()*J(s, e)/(e0*(e-s)).expm1()
            if t != "r" and r is not None: v -= e0*J(l, r)/(e1*(Q*r).exp()*(r-l)).expm1()
        return v
    def still(o):
        """highest value as b goes to 0, of rows without the certain ones. Where a unit from new runs the hazard has to go to 0"""
        return o.hold(0.)[0] if all(u[3] is not None for u in o.rows) else o.gone(zero)
    def slide(o, q):
        """slope in b, from above over 0 <= b <= q, of the value with no hazard: means of v under e^(bv), which rise with b"""
        v = zero; Q = arb(q); mean = lambda b, a, c: (lambda z: z[1]/z[0])(I(b, a, c)) if float(b) > 0 else (a+c)/2
        for t, s, e, l, r in o.rows:
            if t != "r": v += (s if t == "x" else mean(Q, s, e))-mean(zero, l, r)
        gain = []                                                                   # a unit from new, found failed, needs a hazard, and that costs the others
        for e, r in o.sure:
            if r is None:
                d = -o.lean(0., q)*(-Q*e).exp()
                if d*Q < 1: gain.append(d*(d*Q).log())                              # at most -d b log(1/(d b))
            else:                                                                   # at most -b times the least of d y + R y/(e^y - 1), y the hazard up to r: the first rises, the second falls
                d = -o.lean(0., q)*(-Q*r).exp(); R = (r-e)*(-Q*(r-e)).exp(); w = [arb(k*k)/200 for k in range(64)]
                gain.append(-arb(min([dn(d*a+R*ratio(c)) for a, c in zip(w[:-1], w[1:])]+[dn(d*w[-1])])))
        if gain: v += min(gain, key=up)
        return v
def scaled(un, log):
    a = lambda v: None if v is None else num(v).log() if log else num(v); pts = [float(a(v)) for *u, x in un for v in u if v is not None]; f = {}
    every = {v for *u, x in un for v in u if v is not None}; m, M = a(min(every)), a(max(every)); W = M-m
    for v in every: f[v] = (a(v)-m)/W                                               # one ball for one age, so that "the same age" stays that
    g = lambda v: None if v is None else f[v]; return [tuple(g(v) for v in u)+(x,) for *u, x in un], -sum(e is not None and s == e for s, e, l, r, x in un)*W.log()
def mixed(un):
    """a mix, where every group has a k of its own: told by comparing the ages as given. In some group every row gains if the hazard rises, or every row if it falls; or in every group
    no unit was seen running later than the first age by which another had failed"""
    G = {}
    for s, e, l, r, x in un:
        a = G.setdefault(x, ([], [])); a[0].extend([s] if s is not None and (l is None or s > l) else []); a[1].extend([e] if e is not None and (r is None or e < r) else [])
    return any(not lo or not hi for lo, hi in G.values()) or all(max(lo) <= min(hi) for lo, hi in G.values())
def groups(un, log, tol=None, most=8000, look=None):
    """('maximum' | 'none' | 'open', why, floor of B, ceiling of B or None, strips)"""
    un = [u for u in un if not (u[1] is None and u[0] == u[2]) and not (u[1] is not None and u[1] == u[3] and u[0] == u[2])]                                       # rows that say nothing
    if mixed(un): return "none", "a mix", inf, inf, 0
    R, add = scaled(un, log); G = [Group([u[:4] for u in R if u[4] == v]) for v in sorted({u[4] for u in R})]; every = [u for g in G for u in g.rows]; shift = float(add)
    n = sum(u[0] == "x" for u in every); fails = sum(u[0] != "r" for u in every); assert n > 0
    new = any(u[0] != "r" and u[3] is None and u[1] is not None for u in every); G0 = [g.late for g in G]
    k = sum(g.dist() for g in G)
    if not k > 1e-9: raise Open("a mix, or too near one")
    calm = not new and all(g.shut or all(u[3] is not None for u in g.rows) for g in G0)           # b may go to 0: where a unit from new runs, the hazard goes to 0 with it
    coin = any(any(u[0] == "j" and u[1] is None and u[4] is None for u in g.rows) and any(u[0] == "r" and u[3] is None for u in g.rows) for g in G)
    flat = calm and not coin                                                         # coin: units from new found failed and running in one group share out a chance as b goes to 0
    if not any(g.shut for g in G) and not calm: return "maximum", "no way out", -inf, -inf, 0
    short = [float(a-b) for t, s, e, l, r in every for a, b in ((s, l), (r, l)) if a is not None and b is not None and a is not b]
    def cap1(b):                                                                    # what the exact failures are worth at most, and what a range from new loses
        v = 0.
        for t, s, e, l, r in every:
            if t == "x": v += math.log(b) if l is None else math.log(b/-math.expm1(-b*float(s-l)))
            elif t == "j" and l is None and s is not None: v += min(0., math.log(math.expm1(min(b*float(e-s), 700))))
        return v
    b1 = max([1/x for x in short]+[n/k, 1.])*1.01; far = lambda b: n*math.log(b)+1.5*fails-b*k*(1-1e-9)
    def reach(b):
        P = [g.hold(b) for g in G]; full = sum((p[0] for p in P), zero); out = [dn(full-p[0]+g.gone(arb(b))) for g, p in zip(G, P) if g.shut]; return dn(full), max(out, default=-inf)
    first = max(reach(1.))
    while far(b1) > first-1: b1 *= 1.3
    grid = [math.exp(t) for t in np.linspace(math.log(1e-3), math.log(b1), 60)]; V = [reach(b) for b in grid]
    def peak(j):
        found = []; w = (math.sqrt(5)-1)/2; f = lambda t: reach(math.exp(t))[j]; high = max(v[j] for v in V)
        for i in range(60):
            if not V[i][j] > max(high-3, -inf) or i and V[i-1][j] > V[i][j] or i < 59 and V[i+1][j] > V[i][j]: continue
            lo, hi = math.log(grid[max(i-1, 0)]), math.log(grid[min(i+1, 59)]); a, c = hi-w*(hi-lo), lo+w*(hi-lo); fa, fc = f(a), f(c); found.append((V[i][j], math.log(grid[i])))
            for _ in range(32):
                if fa > fc: hi, c, fc = c, a, fa; a = hi-w*(hi-lo); fa = f(a)
                else: lo, a, fa = a, c, fc; c = lo+w*(hi-lo); fc = f(c)
            found += [(fa, a), (fc, c)]
        return max(found, default=(-inf, 0.))
    B0 = peak(1)[0]; top = peak(0)[0]
    if flat: B0 = max(B0, dn(sum((g.still() for g in G0), zero)))
    elif calm: B0 = max(B0, *(v-1e-6 for v in reach(1e-9)))
    while far(b1) > B0-1: b1 *= 1.3
    b0 = min(1e-3, b1/2) if new else 0.
    while new and cap1(b0) > B0-1: b0 /= 4
    high = max(cap1(b1), 0)+1.5*fails
    for g in G+[g for g in G0 if g not in G]:
        g.U = 2.
        def worth(k):
            w = inf
            for t, s, e, l, r in g.rows:
                if s is None or s is l: continue
                h = math.exp(min(k, 600))*(float(s-l) if l is not None else 1/b1)
                if h > 1.5: w = min(w, k+b1-h+.3 if t == "x" else -h+.3)
            return w
        while g.rows and high+worth(g.U) > B0-1:
            g.U += .5
            if g.U > 2000: raise Open("a group of units found failed only")
    def strip(p, q):
        """for each group: (ceiling, ceiling with no hazard, cells, what lies below the cells)"""
        C = []; w = max(q-p, 1e-9)
        for g in (G0 if p == 0 else G):
            at_ = 0. if p == 0 else g.ridge(math.sqrt(p*q)); V = 34.+q if g.shut else max(34., high+b1-B0+2)-(math.log(min(p, 1.)) if p > 0 else 0.); c, cells = g.cap(p, q, w if at_ == 0 else min(w, 1.), V, at_); z = g.tail(p, q) if g.shut else -inf; s = -inf
            if g.shut: s = z+up(sum((g.lean_top(p, q)), zero)*arb(-V).exp()/2)
            C.append((max(c, s), z, cells, s))
        if look: look(p, q, sum(c[0] for c in C), G)
        return C
    def lose(C, p): s = sum(c[0] for c in C); return s if s == inf or p == 0 and not flat else max((s-c[0]+c[1] for c, g in zip(C, G0 if p == 0 else G) if g.shut), default=-inf)
    eps = 1e-10*(1+abs(B0)+fails); count = 0; want = tol if tol else (top-B0)/2; B1 = None
    if tol or want > 1e-8:
        B1 = up(sum((g.still() for g in G0), zero))+1e-9 if flat else -inf
        C = strip(b0, b1); heap = [(-lose(C, b0), b0, b1)]
        while -heap[0][0] > B0+want:
            c, p, q = heapq.heappop(heap); count += 1
            if count > most: return "open", "too many strips", B0+shift, -c+shift, count
            m = (p+q)/2 if p == 0 or q/p < 4 else math.sqrt(p*q); B0 = max(B0, reach(m)[1])
            for x in ((p, m), (m, q)): C = strip(*x); heapq.heappush(heap, (-min(lose(C, x[0]), -c),)+x)
        B1 = max(B1, B0+want)
        if top > B1+eps: return "maximum", "a fit above B", B0+shift, B1+shift, count
    end = None if B1 is None else B1+shift; todo = [(b0, b1)]
    while todo:
        p, q = todo.pop(); count += 1
        if count > most: return "open", "too many strips", B0+shift, end, count
        if any(g.shut and not (p == 0 and g.certain) and g.lean(p, q) < 0 for g in G): continue
        if (p > 0 or not flat) and q-p > 1e-3*q and reach((p+q)/2 if p == 0 else math.sqrt(p*q))[0] >= B0: s = inf
        else: C = strip(p, q); s = sum(c[0] for c in C)
        if s < B0-eps: continue
        if s < inf and p == 0 and flat:
            for width in (1e-1, 1e-2, 1e-3, 1e-4):
                v = zero
                for g, c in zip(G0, C):
                    if not g.rows: continue
                    if g.shut and g.lean(0., q) < 0: v += g.slide(q); continue          # for every k below its value with no hazard
                    if any(u[3] is None for u in g.rows): v = None; break
                    least = B0-eps-s+c[0]; live = None if c[3] >= least else g.reaching(c[2], q, least, width)
                    if live is None: v = None; break
                    v += max((g.tip(q, *x) for x in live), key=up, default=zero)
                if v is None or v < 0: break
            if v is not None and v < 0: continue
        if q-p < 1e-6*max(q, 1e-2): return "open", "next to b = %.4g" % p, B0+shift, end, count
        m = (p+q)/2 if p == 0 or q/p < 4 else math.sqrt(p*q); todo += [(m, q), (p, m)]
    return "none", "", B0+shift, end, count
