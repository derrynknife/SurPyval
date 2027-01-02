"""How often IntervalCoxPH returns the lower of two peaks: 5 to 10 units, some
of which entered inside another's interval. The truth is the cover's.

    python lower_peaks.py COVARIATES SETS SEED

Fixed before the first run: 400 sets of one covariate with seed 20270201, and
60 of two with seed 20270202. The first gave only 43 fits to
check, none of them lower, so 2500 of one covariate with seed 20270203 were
fixed next.
"""

import collections
import sys
import warnings

import numpy as np

from surpyval import IntervalCoxPH
from surpyval.univariate.regression.proportional_hazards import (
    _profile_cover as profile,
)


def sample(rng, p):
    N = int(rng.integers(5, 11))
    Z = rng.normal(size=(N, p)).round(2)
    low = rng.integers(0, 6, N).astype(float)
    wide = rng.integers(0, 4, N)
    c = np.where(rng.random(N) < 0.3, 1, np.where(wide > 0, 2, 0))
    x = np.column_stack([low, np.where(c == 1, low, low + wide)])
    early = np.maximum(low - rng.integers(0, 4, N), 0)
    return x, Z, c, np.where(rng.random(N) < 0.6, early, -np.inf)


def main(p, sets, seed):
    rng = np.random.default_rng(seed)
    said = collections.Counter()
    for i in range(sets):
        x, Z, c, tl = sample(rng, p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = IntervalCoxPH.fit(x, Z, c=c, tl=tl)
            except ValueError:
                said["refused"] += 1
                continue
            if model.maximum == "verified":
                said["concave, proven at the fit"] += 1
                continue
            out = profile.check(model)
        if out.gap is None:
            said["not covered: " + out.why] += 1
            continue
        short = out.value - model.log_likelihood
        if short > 1e-5:
            said["lower"] += 1
            print(
                i,
                "short",
                round(short, 5),
                model.maximum,
                model.beta,
                out.beta,
                flush=True,
            )
        else:
            said["proven the highest"] += 1
    print(p, sets, seed, dict(said))


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
