"""As count.py for the GeneralizedF (four free parameters): fits with the count
taken away, on two or three distinct failures and some running units, and
whether the fitted member proves that there is a maximum. Usage: PART."""

import sys
import warnings
from collections import Counter

import numpy as np

import surpyval as sp
from surpyval.univariate.parametric import _fit_inputs
from surpyval.univariate.parametric._maximum_on_request import shown

warnings.simplefilter("ignore")
_fit_inputs.too_few_distinct = lambda *args, **kwargs: None
rng = np.random.default_rng([20261238, int(sys.argv[1])])
counts = Counter()
for _ in range(12):
    k = int(rng.integers(2, 4))
    x = list(rng.choice(np.arange(1.0, 9), k, replace=False))
    n = list(rng.integers(1, 12, k))
    m = int(rng.integers(0, 4))
    c = [0] * k + [1] * m
    x += list(rng.choice(np.arange(1.0, 12), m, replace=False))
    n += [1] * m
    data = sp.SurpyvalData(x, c, n)
    try:
        model = sp.GeneralizedF._fit_from_surpyval_data(data, how="MLE")
    except ValueError as err:
        counts[k, type(err).__name__] += 1
        continue
    said = shown(sp.GeneralizedF, data, model.params)
    counts[k, model.maximum, said.exists] += 1
    print(k, model.maximum, said.exists, flush=True)
    if said.exists:
        print(x, c, n, model.params)
print(counts)
