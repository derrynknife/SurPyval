"""How often the best share is 1 (limited.md, section 6): Weibull, shape 2, one end of test, 200 samples a cell, seeds [7, cell, i]. N is chosen for 30 or 100 failures on average.
Every fit is asked for its proof; those without one are counted."""
import sys, warnings
import numpy as np
import surpyval as sp
warnings.simplefilter("ignore")
CELLS = [(r, p, F) for r in (30, 100) for p in (.5, 1.) for F in (.3, .6, .9)]
def main(cells):
    for k in cells:
        r, p, F = CELLS[k]; N = round(r / (p * F)); T = (-np.log1p(-F)) ** .5; ones = low = none = 0; ps = []
        for i in range(200):
            rng = np.random.default_rng([7, k, i]); x = np.where(rng.random(N) < p, rng.weibull(2., N), np.inf); c = (x > T).astype(int)
            m = sp.Weibull.fit(np.minimum(x, T), c=c, lfp=True); ones += m.lfp_p == 1; none += m.maximum != "verified"; ps.append(m.lfp_p)
        print("failures %d, p = %g, F0(T) = %g: best p is 1 in %.0f%%; 10%%, 50%%, 90%% points of the best p: %.2f %.2f %.2f; without a proof: %d" % (r, p, F, ones / 2, *np.percentile(ps, [10, 50, 90]), none), flush=True)
main([int(v) for v in sys.argv[1].split(",")])
