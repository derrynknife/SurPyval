"""``python check_at_fit.py``: the local proof at SurPyval's own answer, with no
Newton steps before it, on the 40 offset and 40 mixture samples of
``check_cases.py``."""

from collections import Counter

import check_cases
import numpy as np

from surpyval.utils import box_proof as bp

if __name__ == "__main__":
    prove = bp.local_maximum
    bp.climb = lambda terms, at, *more, **other: np.asarray(at, dtype=float)
    for case, first in (("offset", 4), ("mixture", 5)):
        tally, gaps = Counter(), []
        for seed in range(40):
            rng = np.random.default_rng([first, seed])
            run, _, m = getattr(check_cases, case)(rng)
            found = run()
            tally[found["status"], str(m.maximum)] += 1
            gaps.append(found.get("gap", np.nan))
        print(case, dict(tally), "largest gap", np.nanmax(gaps))
