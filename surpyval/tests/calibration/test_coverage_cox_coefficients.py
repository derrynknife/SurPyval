"""Coverage of a Cox model's bounds on its coefficients (``param_cb``) and
on the quantiles of a unit's life (``quantile_cb``).

The truth: 100 units, a binary and a normal covariate with log hazard
ratios 1 and -0.5, a Weibull baseline of shape 2, and censoring uniform on
(0.5, 2.5) (about 40% of the units). The quantiles are those at both
covariates 0, ``sqrt(-log(1 - p))``, at ``p`` of 0.25 and 0.5. The data are
simulated from the definition, not with the package.

Checked at 90%: the Wald and the partial likelihood-ratio bounds of both
coefficients and the Wald bounds of the quantiles over 500 replicates; the
bootstrap (199 resamples) of the first coefficient and of the quantiles
over the first 200. A quantile's bound that is open (``nan``: the curve's
band does not reach the probability) reaches the end of time.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.
"""

import warnings

import numpy as np

from surpyval import CoxPH
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/utils/quantile_bounds.py",
    "surpyval/univariate/regression/proportional_hazards/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers("test_coefficients_and_quantiles", "CoxPH", "param_cb", "wald"),
    covers("test_coefficients_and_quantiles", "CoxPH", "param_cb", "lr"),
    covers(
        "test_coefficients_and_quantiles", "CoxPH", "quantile_cb:qf", "wald"
    ),
    covers("test_by_the_bootstrap", "CoxPH", "param_cb", "bootstrap"),
    covers("test_by_the_bootstrap", "CoxPH", "quantile_cb:qf", "bootstrap"),
)

N = 100
REPS = smoke_reps(500)
REPS_BOOT = smoke_reps(200, smoke=8)
SEED = 160201
BETA = np.array([1.0, -0.5])
P = [0.25, 0.5]
QUANTILES = np.sqrt(-np.log1p(-np.array(P)))


def _fit(r):
    rng = np.random.default_rng([SEED, r])
    Z = np.column_stack([np.arange(N) % 2, rng.normal(size=N)])
    t = np.sqrt(rng.exponential(size=N) * np.exp(-Z @ BETA))
    end = rng.uniform(0.5, 2.5, N)
    return CoxPH.fit(np.minimum(t, end), Z, c=(t > end).astype(int))


def _open(bounds):
    ends = np.array(bounds, dtype=float)
    ends[..., 0] = np.nan_to_num(ends[..., 0], nan=0.0)
    ends[..., 1] = np.nan_to_num(ends[..., 1], nan=np.inf)
    return ends


def _one(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(r)
        rows = [
            model.param_cb(f"coef_{k}", alpha_ci=0.1, method=method)
            for method in ("wald", "lr")
            for k in (0, 1)
        ]
        ends = _open(model.quantile_cb(P, [0.0, 0.0], alpha_ci=0.1))
    return np.vstack([rows, ends])


def _boot(r):
    how = {"method": "bootstrap", "n_boot": 199, "random_state": r}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(r)
        first = model.param_cb("coef_0", alpha_ci=0.1, **how)
        ends = _open(model.quantile_cb(P, [0.0, 0.0], alpha_ci=0.1, **how))
    return np.vstack([first, ends])


def test_coefficients_and_quantiles():
    out = replicates(_one, list(range(REPS)))
    labels = [
        *(f"CoxPH {m} coef_{k}" for m in ("Wald", "LR") for k in (0, 1)),
        *(f"CoxPH Wald quantile at {p}" for p in P),
    ]
    check_lines(with_truth(out, [*BETA, *BETA, *QUANTILES]), labels, 0.9)


def test_by_the_bootstrap():
    out = replicates(_boot, list(range(REPS_BOOT)))
    labels = [
        "CoxPH bootstrap coef_0",
        *(f"CoxPH bootstrap quantile at {p}" for p in P),
    ]
    check_lines(with_truth(out, [BETA[0], *QUANTILES]), labels, 0.9)
