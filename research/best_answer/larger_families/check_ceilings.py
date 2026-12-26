"""The proofs of the GeneralizedGamma and the ExpoWeibull against searches of
their own, on random small and middling samples. Usage: FIRST LAST. Seeds are
fixed by the sample's number. Run from the repository's root.

For each sample: the likelihood of the tests (written from the definition),
searched from 5 starts, must not be above the fit plus its gap where a gap is
given, nor above the best limit law where "no" is said."""

import sys
import warnings
from collections import Counter

import numpy as np

from surpyval.tests.univariate.parametric import (
    test_expo_weibull_maximum as ew,
)
from surpyval.tests.univariate.parametric import (
    test_generalized_gamma_censored as gg,
)
from surpyval.univariate.parametric._maximum_on_request import shown
from surpyval.univariate.parametric.distributions._cut_off_laws import (
    best_cut_off_law,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

warnings.simplefilter("ignore")
counts = Counter()
for number in range(int(sys.argv[1]), int(sys.argv[2])):
    kind = gg.KINDS[number % 4]
    size = (7, 12, 20, 40)[number // 4 % 4]
    for name, t, dist, sides in (
        ("GG", gg, gg.GG, (1, -1)),
        ("EW", ew, ew.EW, (-1,)),
    ):
        data = t.sample(kind, size, 1000 + number)
        try:
            with fit_anyway():
                model = dist._fit_from_surpyval_data(data, how="MLE")
        except (NoFiniteMaximumError, ValueError):
            counts[name, kind, "not fitted"] += 1
            continue
        said = shown(dist, data, model.params)
        found = t.searched(data, 1000 + number, 5)
        counts[name, kind, said.exists, said.gap is not None] += 1
        if said.gap is not None and found > model.log_likelihood + said.gap:
            over = found - model.log_likelihood - said.gap
            if over > 1e-7:
                print("ABOVE THE CEILING", name, number, kind, size, over)
        if said.exists is False:
            law = best_cut_off_law(data, True, sides)
            if law is not None and found > law.log_likelihood + 1e-7:
                over = found - law.log_likelihood
                print("ABOVE THE LIMIT", name, number, kind, size, over)
for key, value in sorted(counts.items(), key=str):
    print(*key, value)
