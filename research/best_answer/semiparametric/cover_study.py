"""How often the interval Cox fit with late entry is at the highest peak, how
often that is proven by the cover of the profile, and what it costs.

    python cover_study.py UNITS COVARIATES SETS SEED
"""

import collections
import sys
import time
import warnings

import numpy as np

from surpyval.univariate.regression.proportional_hazards import (
    _concave_baseline as concave,
)
from surpyval.univariate.regression.proportional_hazards import (
    _profile_cover as profile,
)
from surpyval.univariate.regression.proportional_hazards import (
    interval_cox as fit,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError


def sample(rng, N, p, inspected=True):
    Z = rng.normal(size=(N, p)).round(2)
    t = rng.weibull(1.5, N) * np.exp(-0.5 * Z[:, 0]) * 4
    tl = np.where(rng.random(N) < 0.5, rng.uniform(0, 3, N).round(1), -np.inf)
    keep = t > tl
    Z, t, tl = Z[keep], t[keep], tl[keep]
    start = np.maximum(tl, 0)
    gap = rng.uniform(0.5, 2, t.size)
    k = np.floor((t - start) / gap)
    low = (start + k * gap).round(1)
    high = (start + (k + 1) * gap).round(1)
    c = np.where(low > 6, 1, 2)
    x = np.column_stack([low, np.where(c == 1, low, high)])
    return x, Z, c, tl


def main(N, p, sets, seed):
    rng = np.random.default_rng(seed)
    said, slow, boxes = collections.Counter(), [], []
    ratio = []
    for _ in range(sets):
        x, Z, c, tl = sample(rng, N, p)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                data = fit._validate(x, Z, c, None, tl)
                fit._refuse_runoff(data, np.arange(p))
                start = time.time()
                found = fit._Fit(data, np.arange(p), 1e-10)
                took = time.time() - start
            except NoFiniteMaximumError:
                said["refused"] += 1
                continue
            except ValueError as error:
                said[str(error)[:30]] += 1
                continue
        if found.atoms.verdict != "exists":
            said["baseline " + found.atoms.verdict] += 1
            continue
        if fit._proven_gap(found) is not None:
            said["concave, proven"] += 1
            continue
        rows = concave.rows_of_atoms(found.atoms, data.n)
        start = time.time()
        out = profile.cover(rows, found.lik.Z, found.solution.beta)
        slow.append(time.time() - start)
        ratio.append(slow[-1] / took)
        boxes.append(out.boxes)
        higher = out.value - found.solution.value > 1e-5
        word = "proven" if out.gap is not None else out.why
        said[word + (", fit at a lower peak" if higher else "")] += 1
        if higher:
            print(
                "lower by",
                round(out.value - found.solution.value, 4),
                found.solution.beta,
                out.beta,
                found.solution.converged,
            )
    print(N, p, dict(said))
    if slow:
        print(
            "seconds: middle %.2f most %.2f; boxes %d %d; times the fit %.0f"
            % (
                np.median(slow),
                max(slow),
                np.median(boxes),
                max(boxes),
                np.median(ratio),
            )
        )


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
