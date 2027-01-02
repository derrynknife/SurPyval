"""Interval-censored proportional hazards with late entry: a profile with two
peaks, and a search that stops on the lower one.

Found at random. The profile over the one coefficient has a peak of -2.70478
near 0.42, falls to -2.70713 at 0.5 and rises to -1.8 near 12, the highest: the
coefficient is bounded (at 20 the profile is lower again), but only by two units
whose covariates differ by 0.04. With each coefficient held the likelihood is
concave in the baseline's increments, so these are the profile's true values.
"""

import warnings

import numpy as np

from surpyval import CoxPH, IntervalCoxPH
from surpyval.univariate.regression.proportional_hazards import (
    _interval_npmle as engine,
)
from surpyval.univariate.regression.proportional_hazards import (
    interval_cox as fit,
)

inf = np.inf
x = np.array([[5.0, 5], [4, 4], [5, 7], [1, 4], [6, 6], [3, 5], [4, 4]])
z = np.array([-1.03, 1.4, 0.36, 1.76, 0.31, 0.32, 0.21])
c = np.array([1, 1, 2, 2, 1, 2, 1])
tl = np.array([4.0, -inf, 4, 0, 5, -inf, -inf])

if __name__ == "__main__":
    data = fit._validate(x, z, c, None, tl)
    lik = fit._Fit(data, np.array([0]), 1e-10).lik
    with np.errstate(all="ignore"):
        for beta in (0, 0.2, 0.42, 0.5, 0.7, 1, 2, 4, 8, 12, 16, 20):
            top = engine.profile(lik, np.array([float(beta)]), lik.start())
            print(beta, round(top.value, 5), top.converged)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fitter in (IntervalCoxPH, CoxPH):
            model = fitter.fit(x, z, c=c, tl=tl)
            print(model.params, model.log_likelihood, model.maximum)
