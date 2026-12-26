"""A law of the user's own, called a Weibull, in a repair model: no proof may
be claimed for it. Prints what the fit says, the log-likelihood at the fit and
at larger shapes, and whether the option is seen."""

import warnings

import numpy as np

import surpyval as sp
from surpyval.tests.utils.test_maximum_check import Halved
from surpyval.utils.maximum_check import options_of

warnings.simplefilter("ignore")
law = Halved("Weibull")
for seed in range(100, 106):
    rng = np.random.default_rng(seed)
    x = np.cumsum(np.round(rng.weibull(1.5, 12) * 10 + 0.5, 2))
    model = sp.GeneralizedRenewal.fit(x, dist=law)
    gaps, (a, b) = np.diff(np.r_[0, x]), model.model.params

    def ll(shape):
        age = total = 0.0
        for gap in gaps:
            total += float(
                law.log_df(np.array([age + gap]), a, shape)[0]
                - law.log_sf(np.array([age]), a, shape)[0]
            )
            age += model.q * gap
        return total

    print(
        seed, model.maximum, options_of(model), "fit", round(ll(b), 3),
        "best of larger shapes", round(max(ll(b * 10.0**k) for k in range(1, 7)), 3),
    )
