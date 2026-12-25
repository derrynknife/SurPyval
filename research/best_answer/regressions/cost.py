"""python cost.py [PART]: seconds that each function takes, the middle of five samples, by units and covariates. Written for guide.md; numpy on one core"""
import sys, time, warnings
import numpy as np, ranges, seen, windows, logistic, weibull_windows as ww, range_windows as rw
warnings.filterwarnings("ignore"); inf = np.inf; rng = np.random.default_rng(7)
def units(n, p, lines=None):
    """log ages of n units that joined at a random age, covariates in ten levels (lines: that many)"""
    x = rng.integers(0, lines or 10, (n, p)); life = lambda k: np.exp(3+.05*x[k].sum(1)+.4*np.log(rng.weibull(1, len(k)))); y = np.zeros(n); l = rng.uniform(1, 25, n); todo = np.arange(n)
    while len(todo): y[todo] = life(todo); todo = todo[y[todo] <= l[todo]*1.001]
    return np.log(y), np.log(l), np.column_stack([np.ones(n), x]).astype(float)
def took(f, make):
    t = []
    for _ in range(5):
        a = make(); s = time.perf_counter()
        try: f(*a)
        except (ww.Open, rw.Open): pass
        t.append(time.perf_counter()-s)
    return "%9.3f" % np.median(t)
def only(n, p): y, l, X = units(n, p); return ranges.Rows(y, np.where(rng.random(n) < .7, y, inf), l, X)
def rows(n, p, some):
    y, l, X = units(n, p); u = rng.random(n); e = np.where(u < .4 if some else False, y, np.where(u < .7, y+.2, inf)); return ranges.Rows(y, e, l, X, some)
def seen_through(n, p): y, l, X = units(n, p); return windows.Seen(y, l, y+rng.uniform(.05, .6, n), X)
def tuples(n, lines, end):
    y, l, X = units(n, 1, lines); a, b = np.exp(y).round(3), np.exp(l).round(3); d = rng.random(n) < .7; d[:2*lines] = True
    return [(int(d[i]), a[i], b[i])+((round(a[i]*(1+rng.uniform(.05, .6)), 3) if d[i] and rng.random() < .8 else None,) if end else ())+(int(X[i, 1]) if lines > 1 else 0,) for i in range(n)]
def some(un):
    """the same units, a third of the failures known only to a range"""
    out = []
    for i, (d, y, l, r, x) in enumerate(un): e = y if d and (i % 3 or i < 6) else None if not d else round(y*1.2, 3) if r is None or y*1.2 < r else r; out.append((y, e, l, r, x))
    return out
if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""; print("%-44s" % "units", *("%9d" % n for n in (20, 200, 2000)))
    for name, f, make, ps in [("ranges.verdict on A, cloglog", lambda D: ranges.verdict(D, "cloglog"), only, (0, 1, 4)), ("ranges.verdict on A, probit", lambda D: ranges.verdict(D, "probit"), only, (0, 1, 4)), ("ranges.verdict cloglog", lambda D: ranges.verdict(D, "cloglog"), lambda n, p: rows(n, p, True), (0, 1, 4)), ("ranges.verdict probit", lambda D: ranges.verdict(D, "probit"), lambda n, p: rows(n, p, True), (0, 1, 4)),
                              ("seen.verdict cloglog", lambda D: seen.verdict(D, "cloglog"), lambda n, p: rows(n, p, False), (0, 1, 4)), ("seen.verdict probit", lambda D: seen.verdict(D, "probit"), lambda n, p: rows(n, p, False), (0, 1, 4)), ("windows.verdict", windows.verdict, seen_through, (0, 1, 4))]:
        for p in ps if part in name else (): print("%-44s" % (name+", %d covariates" % p), *(took(f, lambda: (make(n, p),)) for n in (20, 200, 2000)), flush=True)
    for name, f, lines, end in [("logistic.plane, no covariate", lambda u: logistic.plane(u, True), 1, False), ("logistic.limits, one covariate, 3 values", lambda u: logistic.limits(u, True), 3, False), ("weibull_windows.groups, no covariate", lambda u: ww.groups(u, True), 1, True), ("weibull_windows.groups, 3 groups", lambda u: ww.groups(u, True), 3, True), ("range_windows.groups, no covariate", lambda u: rw.groups(some(u), True), 1, True), ("range_windows.groups, 3 groups", lambda u: rw.groups(some(u), True), 3, True), ("weibull_windows.limits, one covariate, 3 values", lambda u: ww.limits(u, True), 3, True)]:
        if part in name: print("%-44s" % name, *(took(f, lambda: (tuples(n, lines, end),)) for n in (20, 60)), "(20 and 60 units)", flush=True)
