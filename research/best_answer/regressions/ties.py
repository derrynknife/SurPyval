"""python ties.py: near a tie, and ages that the covariates explain nearly but not exactly (the second reader's examples), with the slope in 60 digits"""
import mpmath as mp, numpy as np, ranges as rg, windows as wi
mp.mp.dps = 60; inf = np.inf
def rate(rows):
    """Weibull form, no covariates, every unit late: the best flat rate and the slope there over the sum of its terms' sizes, ages on [0, 1] as in ranges.py"""
    v = [mp.mpf(x) for r in rows for x in r if x != inf]; m, W = min(v), max(v)-min(v); R = [[(mp.mpf(x)-m)/W if x != inf else None for x in r] for r in rows]
    def g(r): return sum((1/r if s == e else 0)-(s-l)+((e-s)/mp.expm1(r*(e-s)) if e is not None and e != s else 0) for s, e, l in R)
    lo, hi = mp.mpf(10)**-6, mp.mpf(10)**14
    for _ in range(260): c = mp.sqrt(lo*hi); lo, hi = (c, hi) if g(c) > 0 else (lo, c)
    t = [x for s, e, l in R for x in ((s if s == e else 0), -lo*(s*s-l*l)/2, (lo*(e*e-s*s)/2/mp.expm1(lo*(e-s)) if e is not None and e != s else 0))]; return lo, sum(t)/sum(abs(x) for x in t)
if __name__ == "__main__":
    for name, rows in (("ordinary", [(2.75, 2.75, 2.5), (7, inf, 6.5), (3.25, inf, .75), (1.25, 7.5, 1.25), (1, 5, 1)]), ("a stretch of 2.4e-9 of the width", [(1, 1, .75), (8.25, 8.250000025, 0), (2.75, inf, .75), (10.521238229734974, inf, 8.250000025)])):
        D = rg.Rows(*zip(*rows), np.ones((len(rows), 1))); U, margin, _ = D.unit(); b = rg.bound(U, "cloglog"); s, size = rg.slope(U, "cloglog", b[2], True); r, t = rate(rows)
        print(name+": rate off by", mp.nstr(mp.exp(mp.mpf(float(b[2][0])))/r-1, 3), "; slope over size", "%.3e" % (s/size), "in 60 digits", mp.nstr(t, 4), "; margin %.1e" % margin, "; verdict", rg.verdict(D, "cloglog")[::2])
    for gap in (1e-5, 1e-7, 1e-8, 1e-9, 1e-11, 0):
        D = wi.Seen([1, 1+gap, 2, 2], [-inf]*4, [inf]*4, np.column_stack([np.ones(4), [0, 0, 1, 1]]))
        try: v = wi.verdict(D)[::2]
        except ValueError as e: v = "it doesn't tell: "+str(e)
        print("ages 1, 1 +", gap, ", 2, 2 in two groups, no windows:", v)
    for unit in (1e-9, 1, 1e9):
        out = []
        for gap in (0, 1e-9, 1e-6):
            D = wi.Seen([1, 1+gap, 2, 2], [-inf]*4, [inf]*4, np.column_stack([np.ones(4), np.array([0, 0, 1, 1])*unit]))
            try: out.append(wi.verdict(D)[0])
            except ValueError as e: out.append("it doesn't tell")
        print("the covariate in units of", unit, "; gaps 0, 1e-9, 1e-6:", out)
