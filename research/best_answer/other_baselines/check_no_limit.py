"""Where _baseline_exists says that a hazards likelihood has no upper limit: it
is followed, in 400 digits, along the way out itself."""
import sys, numpy as np
from mpmath import mp, mpf, log, exp, erfc, sqrt, expm1, log1p
from scipy.optimize import linprog
from surpyval.univariate.regression import _baseline_cover as C, _baseline_exists as X
mp.dps = 400; seed, reps = map(int, sys.argv[1:3])
def parts(law, v):
    if law == "normal":
        S = erfc(v/sqrt(2))/2; return -log(S), exp(-v*v/2)/sqrt(2*mp.pi)/S
    if law == "logistic": return log1p(exp(v)), 1/(1+exp(-v))
    x = exp(-v); S = -expm1(-x); return -log(S), x*exp(-x)/S
def L(p, law, a, b, g):
    tot = mpf(0)
    for y, k, Z, n in zip(p.y, p.kind, p.Z, p.n):
        # (running before the first age: its hazard goes to 0 as exp(-b))
        if k == 1 and y < X._Told.of(p).y[0]: continue
        H, h = parts(law, a+b*(mpf(y)-mpf(float(X._Told.of(p).y[0])))); e = sum((mpf(z)*c for z, c in zip(Z, g)), mpf(0)); w = exp(e)*H
        tot += mpf(n)*(log(b)+log(h)+e-w if k == 0 else (-w if k == 1 else log(-expm1(-w))))
    return tot
path = []
real = X.linprog
def spy(c, A=None, *a, **k):
    r = real(c, A, *a, **k); path.append(r.x); return r
X.linprog = spy
for i, law in enumerate(("normal", "logistic", "largest")):
    rng = np.random.default_rng([seed, i]); said = wrong = slow = late = 0; slopes = []
    for _ in range(reps):
        n = int(rng.integers(3, 9)); q = int(rng.integers(1, 3)); Z = (rng.integers(1, 6, (n, q))/rng.choice([1., 4.])).astype(float)
        y = rng.integers(1, 7, n).astype(float); k = rng.choice([0, 0, 0, 1, 2], n); k[0] = 0; Z[np.argmin(np.where(k == 1, 99, y))] *= rng.integers(0, 2)
        if len(set(y)) < 2 or not (k == 0).any(): continue
        p = C.Problem("hazard", law, y, Z, k, np.ones(n)); path.clear()
        if not X.no_upper_limit(p, law): continue
        said += 1; g, c, d = path[0][:q], path[0][q], path[0][q + 1]; val = []; slow += d > c + 1e-6; late += (k == 2)[y > np.max(y[k != 2])].any()
        for r in (20, 40, 80, 160):
            lb = mpf(r); fall = c*X._KAPPA[law]*lb
            a = -sqrt(2*fall) if law == "normal" else (-fall if law == "logistic" else -log(1+fall))
            if d > c: a = exp((mpf(d) - mpf(c))*lb)  # v = b^e at the first age
            # (coefficients a little further, as the package has them)
            val.append(L(p, law, a, exp(lb), [X._KAPPA[law]*lb*mpf(x)*(1+mpf(10)**-7) for x in g]))
        up = [float(b-a) for a, b in zip(val, val[1:])]; slopes.append(up[-1]/80); wrong += not (up[1] > 0 and up[2] > 0)
    print(law, "said none:", said, "by 0 < e < 1:", slow, "with a late unit found failed:", late, "not rising:", wrong, "rise per unit of log b, least: %.3f" % min(slopes), flush=True)
