"""Part 3 in numbers: LogisticPO (y the age) and LogLogisticAFT (y the log age) with late entry, exact failures and running units.

pattern()   the highest value of one sign pattern with one covariate value at 0: a floor and a ceiling, in ball arithmetic (python-flint)
limits()    B for no covariate or one, from every pattern
plane()     without covariates: the highest L itself, over every b > 0 and c, and what that says of a maximum
A unit is (d, y, l, x): d = 1 failed; l None: watched from new. Ages are Fractions or floats, taken as they are; log = True for the log age.
"""
import math, heapq
from fractions import Fraction
import numpy as np
from scipy.optimize import minimize
from flint import arb, ctx
ctx.prec = 100
one, zero = arb(1), arb(0)
class Open(Exception): pass
def num(v): v = Fraction(v); return arb(v.numerator)/arb(v.denominator)
def up(x):                                                                        # a float not below the ball: infinite if there's no telling
    v = float(x.upper()); return math.inf if math.isnan(v) or v == math.inf else -1e308 if v < -1e308 else v+abs(v)*1e-15+1e-300
def dn(x): return -up(-x)
def soft(z): return (1+z.exp()).log() if z < 40 else z+(1+(-z).exp()).log()      # log(1 + e^z)

class Group:
    """rows at one covariate value, with F failures and T of exposure beside them whose hazard is b: Lambda(b, u), z = b (v - m) + u"""
    def __init__(o, rows, F, T, log):
        a = lambda v: num(v).log() if log else num(v); ages = [v for d, y, l in rows for v in (y, l) if v is not None]; m = a(min(ages))
        o.rows = [(d, a(y)-m, None if l is None else a(l)-m) for d, y, l in rows]; o.F, o.T = F, T; o.f = sum(d for d, *_ in rows); o.late = sum(l is not None for *_, l in rows)
        o.Tg = sum((y-l for d, y, l in o.rows if l is not None), zero); o.new = o.late < len(rows); o.S = max([float(y) for d, y, l in o.rows]+[0.])
    def at(o, b, u):
        v = (o.F+o.f)*b.log()-b*o.T
        for d, y, l in o.rows: z = b*y+u; v += (z-2*soft(z)) if d else -soft(z); v += soft(b*l+u) if l is not None else zero
        return v
    def fl(o, q):
        b = math.exp(min(q[0], 50)); v = (o.F+o.f)*q[0]-b*float(o.T); s = lambda z: np.logaddexp(0, z)
        for d, y, l in o.rows: z = b*float(y)+q[1]; v += (z-2*s(z)) if d else -s(z); v += s(b*float(l)+q[1]) if l is not None else 0
        return -v
    def cap(o, b0, b1, u0, u1):
        """a number that Lambda does not pass on the box: tangents for the concave parts, a chord for each log(1 + e^z) at an entry"""
        B0, B1, U0, U1 = arb(b0), arb(b1), arb(u0), arb(u1); b, u = (B0+B1)/2, (U0+U1)/2; hb, hu = (B1-B0)/2, (U1-U0)/2; n = o.F+o.f; v = n*b.log()-b*o.T; gb = n/b-o.T; gu = zero
        for d, y, l in o.rows:
            z = b*y+u; e = z.exp() if z < 40 else None; s = e/(1+e) if e is not None else 1/(1+(-z).exp()); g = 1-2*s if d else -s
            v += (z-2*soft(z)) if d else -soft(z); gb += g*y; gu += g
            if l is not None: p, q = B0*l+U0, B1*l+U1; fp, fq = soft(p), soft(q); g = (fq-fp)/(q-p); v += fp+g*(b*l+u-p); gb += g*l; gu += g
        h = float(hb); return up(v+abs(gb)*hb+abs(gu)*hu), max(h*o.S, 2*h/float(b)*math.sqrt(n/len(o.rows))) > float(hu)
def closed(F, T): return F*(arb(F)/T).log()-F if F else zero                      # highest of F log b - b T
def search(G, lo_b, hi_b, lo_u, hi_u, low, tol, most=60000):
    """a ceiling over the box, by halving; low: a value that is reached"""
    heap = [(-math.inf, lo_b, hi_b, lo_u, hi_u)]; n = 0
    while True:
        c, b0, b1, u0, u1 = heap[0]
        if -c <= low+tol: return max(-c, low), n
        heapq.heappop(heap); n += 1
        if n > most: return -c, n
        _, inb = G.cap(b0, b1, u0, u1) if n > 1 else (0, True)
        cut = [(b0, (b0+b1)/2, u0, u1), ((b0+b1)/2, b1, u0, u1)] if inb else [(b0, b1, u0, (u0+u1)/2), (b0, b1, (u0+u1)/2, u1)]
        for x in cut: heapq.heappush(heap, (-min(G.cap(*x)[0], -c),)+x)
def floor(G):
    best = None
    for b in (.1, 1, 5, 20):
        for u in (-8, -2, 2, 8): r = minimize(G.fl, [math.log(b), u-b*G.S/2], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=800)); best = r if best is None or r.fun < best.fun else best
    b, u = math.exp(min(best.x[0], 40)), max(min(best.x[1], 60.), -1e4); return dn(G.at(arb(b), arb(u))), (b, u)
def pattern(rows, F, T, log, tol=1e-7):
    """rows (d, y, l) at the value held, F failures and T > 0 of exposure at hazard b: (floor, ceiling, boxes)"""
    G = Group(rows, F, T, log); ends = []                                         # what u to +-infinity gives, each with its ceiling
    if not G.new: x = closed(F+G.f, T+G.Tg); ends.append((dn(x), x))
    if not G.f: x = closed(F, T); ends.append((dn(x), x))
    low, at = floor(G); low = max([low]+[e[0] for e in ends]); n = F+G.f
    if n == 0: return 0., 0., 0                                                    # no failure at all: b goes to 0
    U = math.log(8*max(G.late, 1)/tol)                                            # u >= U: Lambda <= (F + f) log b - b (T + Tg) + late e^-U - (rows from new) u
    b0 = math.exp((low-1)/n)*.999; b1 = 1.
    while up(n*arb(b1).log()-b1*T) > low-1 or b1 < n/float(T): b1 *= 1.5
    if G.new: U = max(U, up(closed(n, T))-low+1+G.late)                           # a unit from new loses u at least: below the floor by then
    tail = -math.inf if G.new else up(closed(n, T+G.Tg)+G.late*(-arb(U)).exp())
    if G.f: V = b1*G.S+max(0, up(closed(n, T))-low)+1+G.late                      # u <= -V: each failure at most log b + z, each entry at most e^z <= 1
    else: V = max(U, b1*G.S+math.log(8*max(G.late, 1)/tol))                       # only running units: Lambda <= F log b - b T there
    if not G.f: tail = max(tail, up(closed(F, T)))
    c, k = search(G, b0, b1, -V, U, low, tol); return low, max(c, tail), k
def units(D_, y, l, x): return [(int(d), a, b, c) for d, a, b, c in zip(D_, y, l, x)]
def limits(un, log, tol=1e-7):
    """B for one covariate (or none: every x the same) after the programme found no mix: (floor, ceiling, [(value at 0, side, floor, ceiling)])"""
    a = lambda v: num(v).log() if log else num(v); vals = sorted({x for *_, x in un}); out = []
    if len(vals) == 1:
        if any(l is None for _, _, l, _ in un): return -math.inf, -math.inf, []
        x = closed(sum(d for d, *_ in un), sum((a(y)-a(l) for _, y, l, _ in un), zero)); return dn(x), up(x), []
    for v in vals:
        for side in (1, -1):
            plus = [r for r in un if side*(r[3]-v) > 0]; minus = [r for r in un if side*(r[3]-v) < 0]
            if not plus or any(l is None for _, _, l, _ in plus) or any(d for d, *_ in minus): continue
            T = sum((a(y)-a(l) for _, y, l, _ in plus), zero); lo, hi, k = pattern([r[:3] for r in un if r[3] == v], sum(r[0] for r in plus), T, log, tol); out.append((v, side, lo, hi, k))
    return (max(o[2] for o in out), max(o[3] for o in out), out) if out else (-math.inf, -math.inf, [])
def plane(un, log, tol=1e-7, most=60000):
    """No covariates, no mix. ('maximum' | 'none' | 'open', B, floor and ceiling of the highest L, or None, boxes)"""
    G = Group([r[:3] for r in un], 0, zero, log); f, n = G.f, G.late; B = closed(f, G.Tg) if not G.new else None; Blo, Bhi = (dn(B), up(B)) if B is not None else (-math.inf, -math.inf)
    pl = lambda w: sum(((-abs(y+w) if d else -(y+w).max(zero))+((l+w).max(zero) if l is not None else 0) for d, y, l in G.rows), zero)       # L <= f log b + n log 2 + b * pl(u/b)
    k = min([dn(-pl(-v)) for d, y, l in G.rows for v in (y, l) if v is not None]+([dn(G.Tg)] if not G.new else []))
    if not k > 1e-12: raise Open("a mix, or too near one")
    low, at = floor(G); goal = max(low, Blo); b0 = math.exp((goal-1)/f)*.999; b1 = 1.
    while up(f*arb(b1).log()+n*arb(2).log())-b1*k > goal-1 or b1 < f/k: b1 *= 1.5
    most_log = up(f*arb(max(b1, 1.)).log()); V = b1*G.S+max(0, most_log-goal)+2+n
    if low > Bhi+tol or G.new:                                                      # it beats every way out
        U = math.log(8*max(n, 1)/tol) if not G.new else max(1., most_log-low+1+n); tail = Bhi+up(n*(-arb(U)).exp()) if not G.new else -math.inf
        c, m = search(G, b0, b1, -V, U, low, tol, most); return "maximum", Bhi, (low, max(c, tail)), m
    W = lambda b: sum((((-b*l).exp()-(1+d)*(-b*y).exp()) for d, y, l in G.rows), zero); bs = arb(f)/G.Tg; w = W(bs)
    if w > 0: return "maximum", Bhi, None, 0                                          # L comes down to B from above, however little
    if not w < 0: raise Open("the slope at B is 0 to within rounding")
    eta = .5
    while not W(bs*(1+arb(0, eta))) < w/2:
        eta /= 2
        if eta < 1e-9: raise Open("not clear to within rounding")
    gap = dn(f*(arb(eta)-(1+arb(eta)).log())); U = max(1., math.log(4*n/-up(w)), math.log(2*n/gap))   # u >= U: next to b = f/T by W, elsewhere by the closed form
    aim = Blo-dn(-w)*math.exp(-U)/8; c, m = search(G, b0, b1, -V, U, aim, 0., most)
    return ("none", Bhi, None, m) if c < Blo else ("open", Bhi, (low, max(c, Bhi)), m)
