"""One group alone: every frailty law gives the plain fit (needs the branch of the frailty proofs)."""

import warnings, numpy as np

warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter as FF,
)

rng = np.random.default_rng(2)
k = pos = worse = 0
for j in range(12):
    n = int(rng.integers(4, 12))
    x = np.round(rng.weibull(1.5, n) * 10 + 0.1, 2)
    c = (rng.random(n) < 0.3) * 1
    c[0] = 0
    if len(np.unique(x[c == 0])) < 2:
        continue
    for fam in ("gamma", "lognormal", "inverse_gaussian", "positive_stable"):
        for D in (sp.Weibull, sp.Exponential):
            m = FF("f", D, fam).fit(x, c=c, groups=np.zeros(n))
            p = D.fit(x, c=c)
            k += 1
            none = 0 if fam != "positive_stable" else None
            pos += m.theta > 1e-6
            worse += (
                abs(m.neg_ll() - p.neg_ll()) > 1e-6
                if callable(m.neg_ll)
                else 0
            )
            if m.theta > 1e-6 and pos < 4:
                print(fam, m.theta, m.neg_ll(), p.neg_ll())
print("fits", k, "with a frailty", pos, "differ from the plain fit", worse)
