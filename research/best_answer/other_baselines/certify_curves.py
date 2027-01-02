"""The numbers of _baseline_curves (_FOURTH, _SIDES, the monotone claims),
proven on a bounded range of v in ball arithmetic. Each claim is f(v) > 0. On
an interval with the middle c, f(v) = f(c) + f'(w)(v - c) for some w in it, so
f is above 0 there if f(c) - |f'| r is, with f' enclosed on the whole interval.
Else the interval is halved. Outside of the range: notes.md. Needs
python-flint."""
import sys, time
from flint import arb, arb_series, ctx
from surpyval.univariate.regression._baseline_curves import _SIDES, _FOURTH, _STRAIGHT
ctx.prec = 200

def logs(law, x):
    if law == "logistic": return -(1+(-x).exp()).log(), -(1+x.exp()).log()
    if law == "normal":
        r = arb(2).sqrt(); return ((-x/r).erfc()/2).log(), ((x/r).erfc()/2).log()
    if law == "smallest":
        w = x.exp(); return (1-(-w).exp()).log(), -w
    w = (-x).exp(); return -w, (1-(-w).exp()).log()

def psi(link, law, x):
    G, S = logs(law, x)
    return G-S if link == "odds" else (-S).log()

def D(s, k=1):
    for _ in range(k): s = s.derivative()
    return s

def shown(f, need, lo, hi, most=200000):
    """f > 0 on [lo, hi]; f maps a series to a series, losing `need` orders"""
    todo = [(lo+(hi-lo)*i/64, lo+(hi-lo)*(i+1)/64) for i in range(64)]; n = 0
    while todo:
        a, b = todo.pop(); n += 1
        c, r = (a+b)/2, (b-a)/2*(1+1e-12)+1e-15
        at = f(arb_series([arb(c), 1], need+1))[0]
        if at < 0 or n > most or b-a < 1e-9: return False, (a, b, float(at)), n
        slope = f(arb_series([arb(c, r), 1], need+2))[1]
        if at-abs(slope)*arb(r) > 0: continue
        m = (a+b)/2; todo += [(a, m), (m, b)]
    return True, None, n

RANGE = {"normal": (-8., 8.), "logistic": (-12., 12.), "smallest": (-12., 3.), "largest": (-3., 12.)}

def claims(link, law, side, sg):
    P = lambda x: psi(link, law, x); lam = lambda x: D(P(x)).log()
    (n4, t4), l4 = _FOURTH[link, law]
    e = lambda x: (sg*x).exp()
    grow = (lambda x: n4+t4*e(x)) if side.steep else (lambda x: arb_series([n4]))
    one = arb_series([1]); num = lambda v: arb_series([v])
    form = lambda x: ((sg*x)**(side.power-1) if side.power > 1 else one)*(e(x) if side.steep else one) if side.power else num(0)
    out = {"psi4 <": (lambda x: grow(x)-D(P(x), 4), 4), "psi4 >": (lambda x: grow(x)+D(P(x), 4), 4),
           "lam4 <": (lambda x: num(l4)-D(lam(x), 4), 5), "lam4 >": (lambda x: num(l4)+D(lam(x), 4), 5),
           "F rises": (lambda x: 1+x*D(lam(x)), 2)}
    over = lambda x: sg*(D(P(x))-form(x))     # the rest is |v| times this
    out["rest <= high"] = ((lambda x: -over(x)) if side.high == 0 else (lambda x: side.high-sg*x*over(x)), 1)
    out["rest >= low"] = ((lambda x: over(x)) if side.low == 0 else (lambda x: sg*x*over(x)-side.low), 1)
    if side.steep: del out["rest >= low" if side.low == 0 else "rest <= high"]  # by hand
    if side.steep: pass
    elif 0: out["v lam' <= |v|"] = (lambda x: 1-sg*D(lam(x)), 2)
    elif side.most == 0: out["v lam' <= 0"] = (lambda x: -sg*D(lam(x)), 2)
    else: out["v lam' <= most"] = (lambda x: side.most-x*D(lam(x)), 2)
    # the sign of lam' where neither the text nor the claims above give it
    if (link, law, sg) == ("hazard", "largest", -1): out["lam' < 0"] = (lambda x: -D(lam(x)), 2)
    if not side.power: out["v lam' falls"] = (lambda x: -D(x*D(lam(x))), 3)
    return out

if __name__ == "__main__":
    for (link, law), sides in _SIDES.items():
        if sys.argv[1:] and link+law not in sys.argv[1:]: continue
        lo, hi = RANGE[law]; t0 = time.time(); fails = []; done = 0
        if (link, law) == ("odds", "normal"):  # lam' is 0 at 0 (and odd)
            lam = lambda x: D(psi("odds", "normal", x)).log()
            for name, f, need, a, b in (("lam'' > 0", lambda x: D(lam(x), 2), 3, 0., 1.2), ("lam' > 0", lambda x: D(lam(x)), 2, 1., 8.)):
                ok, where, n = shown(f, need, a, b); done += ok
                if not ok: fails.append((name, 1, where))
        for side, sg, a, b in ((sides[0], -1, lo, 0.), (sides[1], 1, 0., hi)):
            for name, (f, need) in claims(link, law, side, sg).items():
                ok, where, n = shown(f, need, a, b); done += ok
                if not ok: fails.append((name, sg, where))
        print(link, law, "on", (lo, hi), done, "claims shown,", "not:" if fails else "all", fails or "", "%.0f s" % (time.time()-t0), flush=True)
