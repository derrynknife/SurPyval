"""The sets where a member is above the limit: is the highest place a peak?
python above.py FILE... : profile of the best value over the coefficient."""

import pickle, sys, warnings
import numpy as np
from scipy.optimize import minimize

warnings.simplefilter("ignore")
np.seterr(all="ignore")
for fn in sys.argv[1:]:
    for key, (r, ex, w) in pickle.load(open(fn, "rb")).items():
        if not ex:
            continue
        lim, was, fun, (best, at) = ex
        if not -best - lim.log_likelihood > 1e-5:
            continue
        KEEP = [key]
        print(
            fn[-6:-4],
            key,
            "fit",
            np.round(r[0], 3),
            "limit",
            round(lim.log_likelihood, 4),
            "best - limit",
            round(-best - lim.log_likelihood, 4),
            at.round(2),
        )
        for q in w:
            print("    says:", q[:230])
