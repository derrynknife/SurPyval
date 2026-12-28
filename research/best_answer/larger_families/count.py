"""Does the count of distinct failures against free parameters refuse data that
have a best answer? Every small sample of a kind, by the proofs. Three free
parameters, so what is asked is data with one or two distinct failures (exact
ages, units found failed, intervals) and up to three running units."""

import itertools
import sys
import warnings
from collections import Counter

import numpy as np

import surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as ew
from surpyval.univariate.parametric import _generalized_gamma_censored as gg
from surpyval.univariate.parametric._maximum_exists import (
    Ranges,
    chance_rises,
    meeting_time,
)
from surpyval.univariate.parametric._shape_profile import scaled

warnings.simplefilter("ignore")
INF = np.inf
AGES = (1.0, 2.0, 3.0, 5.0, 8.0)
FAILED = [(a, a) for a in AGES]
FAILED += [(-INF, a) for a in AGES[1:4]]
FAILED += [(a, b) for a, b in itertools.combinations(AGES, 2)]
RUNNING = [(a, INF) for a in AGES]
PART = int(sys.argv[1])
rng = np.random.default_rng([20261237, PART])
found = {"GeneralizedGamma": Counter(), "ExpoWeibull": Counter()}
shown = {}
for _ in range(70):
    k = int(rng.integers(1, 3))
    pick = rng.choice(len(FAILED), k, replace=False)
    rows = [FAILED[i] for i in pick]
    counts = list(rng.integers(1, 4, k))
    for i in rng.choice(5, int(rng.integers(0, 4)), replace=False):
        rows.append(RUNNING[i])
        counts.append(1)
    start, end = (np.array(v) for v in zip(*rows))
    data = Ranges(start, end, np.array(counts, dtype=float))
    for name, proof in (("GeneralizedGamma", gg), ("ExpoWeibull", ew)):
        if meeting_time(data) is not None:
            said = "none: one age"
        elif data.one_sided and not chance_rises("log", data):
            said = "none: no rise"
        else:
            said = str(proof.exists(scaled(*data)).exists)
        found[name][k, said] += 1
        if said == "True" and (name, k) not in shown:
            shown[name, k] = list(zip(rows, map(int, counts)))
for name, c in found.items():
    for key, n in sorted(c.items()):
        print(name, *key, n)
print(shown)
