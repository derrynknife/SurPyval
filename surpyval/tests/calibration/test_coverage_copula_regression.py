"""Coverage of the bounds of a copula with covariates
(``CopulaRegression``).

Pairs of Weibull lives with proportional hazards on covariates, each
series right-censored at a time of its own drawn uniformly (about a
quarter of each series): the first series on a normal covariate, the
second on it and on a group of its own. The 95% Wald ``param_cb``
interval of every parameter, the dependence's, the baselines' and the
coefficients', the 95% ``kendall_tau_cb`` and ``spearman_rho_cb`` intervals
(at a group of 1 where the dependence follows it), and the 95% ``cb``
interval of the joint survival at one point, n = 200, 200 replications, for
the joint fit of a Clayton and a Frank, the two-stage (IFM) fit of the
Clayton, and the joint fit of a Clayton whose dependence follows the group.

One more study is of the registry's case with covariates on the dependence:
the joint fit of a Frank whose parameter follows the first covariate, with
a proportional hazards margin on that covariate and an accelerated failure
time margin on the group.

Slack 0.01 (``_montecarlo``): with 200 replications the band is the
nominal 95% +- 5.6 points. The seeds, sizes and replication counts were
fixed before any of these were run (the last study was added later, and
its own fixed before it was run).
"""

import warnings

import numpy as np
import pytest

from surpyval import WeibullAFT, WeibullPH
from surpyval import multivariate as mv
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/multivariate/parametric/copula/",
    "surpyval/univariate/regression/_fit_skeleton.py",
    "surpyval/univariate/regression/_penalised_fit.py",
    "surpyval/univariate/regression/_regression_fitter.py",
    "surpyval/univariate/regression/accelerated_failure_time/",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/univariate/regression/regression_data.py",
    "surpyval/univariate/regression/tvc_fit.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_copula_regression_bound_coverage[Clayton (MLE)]",
        "CopulaRegression",
        ("param_cb", "cb:sf", "kendall_tau_cb", "spearman_rho_cb"),
        "wald",
    ),
    covers(
        "test_frank_that_follows_with_ph_and_aft_margins",
        "CopulaRegression[dependence]",
        ("param_cb", "cb:sf"),
        "wald",
    ),
)

N = 200
REPS = smoke_reps(200)
MARGINS = [10.0, 2.0, 0.5, 20.0, 3.0, -0.4, 0.8]
POINT = ([8.0, 18.0], [[0.5], [0.5, 1.0]])

# family, the dependence's entries, how, whether it follows, seed
STUDIES = {
    "Clayton (MLE)": ("Clayton", [2.0], "MLE", False, 61_001),
    "Clayton (IFM)": ("Clayton", [2.0], "IFM", False, 61_002),
    "Frank (MLE)": ("Frank", [5.0], "MLE", False, 61_003),
    "Clayton, dependence follows (MLE)": (
        "Clayton",
        [0.2, 0.9],
        "MLE",
        True,
        61_004,
    ),
}


def _draw(family, entries, follows, rng):
    z = rng.normal(size=N)
    group = rng.binomial(1, 0.5, N).astype(float)
    theta = np.full(N, entries[0])
    if follows:
        theta = np.exp(entries[0] + entries[1] * group)
    uv = np.empty((N, 2))
    for value in np.unique(theta):
        rows = theta == value
        uv[rows] = np.column_stack(
            family.sample_uv(int(rows.sum()), [value], rng)
        )
    a0, b0, g0, a1, b1, g1, h1 = MARGINS
    H = -np.log1p(-uv)
    x = np.column_stack(
        [
            a0 * (H[:, 0] * np.exp(-g0 * z)) ** (1 / b0),
            a1 * (H[:, 1] * np.exp(-g1 * z - h1 * group)) ** (1 / b1),
        ]
    )
    limit = rng.uniform(0, [33.0, 60.0], size=(N, 2))
    Z = [z[:, None], np.column_stack([z, group])]
    c = (x > limit).astype(int)
    return np.minimum(x, limit), c, Z, group[:, None]


@pytest.mark.parametrize("study", list(STUDIES))
def test_copula_regression_bound_coverage(study):
    name, entries, how, follows, seed = STUDIES[study]
    family = getattr(mv, name)
    truth = np.array(entries + MARGINS)
    rng = np.random.default_rng(seed)
    cb = np.empty((REPS, truth.size, 2))
    joint, tau, rho = np.empty((3, REPS, 2))
    at = [1.0] if follows else None
    for r in range(REPS):
        x, c, Z, group = _draw(family, entries, follows, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = mv.CopulaRegression.fit(
                x,
                Z=Z,
                c=c,
                copula=family,
                margins=[WeibullPH, WeibullPH],
                Z_dependence=group if follows else None,
                how=how,
            )
            cb[r] = [model.param_cb(p) for p in model.parameter_names]
            joint[r] = model.cb(*POINT, at)
            tau[r] = model.kendall_tau_cb(at)
            rho[r] = model.spearman_rho_cb(at)
            known = model.with_params(truth)
    for measure, ends in (("kendall_tau", tau), ("spearman_rho", rho)):
        value = getattr(known, measure)(at)
        check_coverage(
            ends[:, 0], ends[:, 1], value, 0.95, f"{study} {measure}"
        )
    _check(study, model, cb, joint, truth, float(known.sf(*POINT, at)))


def _check(study, model, cb, joint, truth, survival):
    for i, p in enumerate(model.parameter_names):
        check_coverage(
            cb[:, i, 0], cb[:, i, 1], truth[i], 0.95, f"{study} {p}"
        )
    check_coverage(joint[:, 0], joint[:, 1], survival, 0.95, f"{study} cb(sf)")


def test_frank_that_follows_with_ph_and_aft_margins():
    """The registry's ``CopulaRegression[dependence]``: theta = 5 + 1.5 z,
    a PH margin on z and an AFT margin on the group."""
    truth = np.array([5.0, 1.5, 10.0, 2.0, 0.5, 20.0, 3.0, -0.4])
    a0, b0, g0, a1, b1, g1 = truth[2:]
    rng = np.random.default_rng(61_005)
    cb = np.empty((REPS, truth.size, 2))
    joint = np.empty((REPS, 2))
    point = ([8.0, 18.0], [[0.5], [1.0]])
    for r in range(REPS):
        z = rng.normal(size=N)
        group = rng.binomial(1, 0.5, N).astype(float)
        uv = np.vstack(
            [
                np.column_stack(mv.Frank.sample_uv(1, [theta], rng))
                for theta in truth[0] + truth[1] * z
            ]
        )
        H = -np.log1p(-uv)
        # (the package's AFT is the baseline's at x exp(coefficient z))
        x = np.column_stack(
            [
                a0 * (H[:, 0] * np.exp(-g0 * z)) ** (1 / b0),
                a1 * H[:, 1] ** (1 / b1) * np.exp(-g1 * group),
            ]
        )
        limit = rng.uniform(0, [33.0, 60.0], size=(N, 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = mv.CopulaRegression.fit(
                np.minimum(x, limit),
                Z=[z[:, None], group[:, None]],
                c=(x > limit).astype(int),
                copula=mv.Frank,
                margins=[WeibullPH, WeibullAFT],
                Z_dependence=z[:, None],
            )
            cb[r] = [model.param_cb(p) for p in model.parameter_names]
            joint[r] = model.cb(*point, [0.5])
            known = model.with_params(truth)
    survival = float(known.sf(*point, [0.5]))
    _check("Frank follows", model, cb, joint, truth, survival)
