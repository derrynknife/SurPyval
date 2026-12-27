"""Coverage of the bounds on a cured share: ``cure_probability_cb`` of the
mixture-cure and the promotion-time cure regressions, and ``param_cb`` of the
one-sample ``PromotionTime(Weibull)``, Wald and likelihood-ratio, at 95%.

The truth: 300 units, half in each of two groups, of which 30% (``z = 0``)
and 50% (``z = 1``) never fail; the lives have a Weibull ``F0`` with scale 10
and shape 2. In the mixture data each other unit fails at a time drawn from
``F0``; in the promotion-time data each unit carries a Poisson number of
causes, mean ``-log(share)``, and fails at the first. The one-sample data are
300 units of the promotion-time law with a share of 30%. Two designs:

- ``long``: everyone followed to 30, past every life (``F0`` is 0.9999);
- ``short``: everyone followed to 8.3255, the median of ``F0``, so that the
  survival is still falling when the study ends.

Every fit is made with the defaults and ``fit_anyway()``. A fit refused, or a
Wald bound refused (no finite maximum), counts as a miss; they are printed.

The likelihood-ratio search takes 10 to 50 s a fit in the short design, so
its coverage is taken from what the bound is: the ends of the values whose
deviance is at most the chi-squared quantile. The true value is inside
exactly where the fit with it held (``fixed=``) loses at most that. The
bound itself is called on the first replicates of the long design, and has to
agree with that on every one.

Replicates: 400 (long) and 250 (short) of each regression, the bound itself
on 60; one sample, 300 and 200, the bound itself on 120. The seed, sizes and
the slack (0.01, the suite's rule) were fixed before any run (25 Dec 2026).

Found: with long follow-up both kinds hold. With short follow-up the
likelihood-ratio bounds hold and the Wald bounds do not, worst for the
mixture (expected failures, with their numbers).
"""

import functools
import os
import warnings

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    process_pool,
    smoke_reps,
    smoke_run,
)
from surpyval.utils.no_maximum import fit_anyway

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/parametric/distributions/promotion_time.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
    "surpyval/univariate/regression/_fit_skeleton.py",
    "surpyval/univariate/regression/distributional/",
    "surpyval/univariate/regression/regression_data.py",
)
#: The bounds this study covers (_covers.py). (``cure_probability_cb`` is not
#: a function of time, and the registry does not declare it.)
COVERS = (
    covers(
        "test_one_sample[long-wald]",
        "PromotionTime(Weibull)",
        "param_cb",
        "wald",
        part="everyone followed past every life; with a short follow-up it "
        "falls short, a known failure",
    ),
    covers(
        "test_one_sample[long-lr]", "PromotionTime(Weibull)", "param_cb", "lr"
    ),
)

pytestmark = pytest.mark.calibration

SEED = 72512
N = 300
SHARES = np.array([0.3, 0.5])
ENDS = {"long": 30.0, "short": 8.3255}
REPS = {"long": smoke_reps(400), "short": smoke_reps(250)}
ONE_REPS = {"long": smoke_reps(300), "short": smoke_reps(200)}
#: The replicates of the long design whose likelihood-ratio bound is called
CALLED, ONE_CALLED = smoke_reps(60, smoke=4), smoke_reps(120, smoke=4)
LEVEL = float(chi2.ppf(0.95, 1))
ROWS = [[0.0], [1.0]]
FITTERS = {
    "mixture": (sp.WeibullMixtureCure, {"lfp_p": 0.7}),
    "promotion": (sp.WeibullPromotionTimeCure, {"theta": -np.log(0.3)}),
}
ONE_TRUTH = {"alpha": 10.0, "beta": 2.0, "theta": -np.log(0.3)}


def _lives(kind, share, rng):
    if kind == "mixture":
        life = 10.0 * rng.weibull(2.0, share.size)
        return np.where(rng.random(share.size) < share, np.inf, life)
    causes = rng.poisson(-np.log(share))
    return np.array(
        [(10.0 * rng.weibull(2.0, k)).min() if k else np.inf for k in causes]
    )


def _bounds(call, shape):
    try:
        return np.asarray(call(), dtype=float).reshape(shape)
    except ValueError:
        return np.full(shape, np.nan)


def _regression(args):
    """(Wald bounds at both rows, the true share's deviance at ``z = 0``,
    the likelihood-ratio bound there where it is called)"""
    kind, design, r = args
    fitter, held = FITTERS[kind]
    rng = np.random.default_rng([SEED, len(kind), len(design), r])
    z = np.repeat([0.0, 1.0], N // 2)
    life = _lives(kind, SHARES[z.astype(int)], rng)
    x = np.minimum(life, ENDS[design])
    c = (life > ENDS[design]).astype(int)
    wald, lr = np.full((2, 2), np.nan), np.full(2, np.nan)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        try:
            model = fitter.fit(x, z, c=c)
            at_truth = fitter.fit(x, z, c=c, fixed=held)
        except ValueError:
            return wald, np.nan, lr
        wald = _bounds(lambda: model.cure_probability_cb(ROWS), (2, 2))
        if design == "long" and r < CALLED:
            lr = _bounds(
                lambda: model.cure_probability_cb(ROWS[:1], method="lr"), 2
            )
    return wald, 2.0 * (at_truth.neg_ll() - model.neg_ll()), lr


def _one_sample(args):
    """As ``_regression``, for each parameter of the one-sample fit."""
    design, r = args
    law = sp.PromotionTime(sp.Weibull)
    rng = np.random.default_rng([SEED, 1, len(design), r])
    life = _lives("promotion", np.full(N, 0.3), rng)
    x = np.minimum(life, ENDS[design])
    c = (life > ENDS[design]).astype(int)
    wald, lr = np.full((3, 2), np.nan), np.full((3, 2), np.nan)
    deviance = np.full(3, np.nan)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        try:
            model = law.fit(x, c=c)
        except ValueError:
            return wald, deviance, lr
        for k, (name, value) in enumerate(ONE_TRUTH.items()):
            if model.maximum != "no finite maximum":
                wald[k] = _bounds(lambda: model.param_cb(name), 2)
            if design == "long" and r < ONE_CALLED:
                lr[k] = _bounds(lambda: model.param_cb(name, method="lr"), 2)
            held = law.fit(x, c=c, fixed={name: value})
            deviance[k] = 2.0 * (held.neg_ll() - model.neg_ll())
    return wald, deviance, lr


@functools.cache
def _run(kind, design):
    """The replicates, shared by the tests of the two kinds of bound."""
    if kind == "one sample":
        function = _one_sample
        tasks = [(design, r) for r in range(ONE_REPS[design])]
    else:
        function = _regression
        tasks = [(kind, design, r) for r in range(REPS[design])]
    with process_pool(max_workers=min(os.cpu_count() or 1, 8)) as pool:
        out = list(pool.map(function, tasks))
    wald, deviance, lr = (np.array(part) for part in zip(*out))
    return wald, deviance.reshape(len(deviance), -1), lr


def _check(kind, design, method, truth, label, called):
    wald, deviance, lr = _run(kind, design)
    if method == "wald":
        missing = np.isnan(wald).any(axis=2).sum(axis=0)
        print(f"{label}: no Wald bound {missing} of {len(wald)}")
        check_coverage(
            wald[..., 0], wald[..., 1], truth, 0.95, f"{label} Wald"
        )
        return
    truth = truth[: deviance.shape[1]]
    if design == "long":
        ends = lr[:called].reshape(called, -1, 2)
        np.testing.assert_array_equal(
            (ends[..., 0] <= truth) & (truth <= ends[..., 1]),
            deviance[:called] <= LEVEL,
        )
    # (as a bound that is the truth, or none)
    held = np.where(deviance <= LEVEL, truth, np.nan)
    check_coverage(held, held, truth, 0.95, f"{label} likelihood ratio")


def _known(kind, found):
    """The short design's Wald bounds: a shortfall, as first run."""
    return pytest.param(
        *kind,
        "short",
        "wald",
        marks=pytest.mark.xfail(strict=not smoke_run(), reason=found),
    )


@pytest.mark.parametrize(
    "kind, design, method",
    [
        ("mixture", "long", "wald"),
        ("mixture", "long", "lr"),
        _known(
            ("mixture",),
            "covers 0.372 (z = 0) and 0.412 (z = 1) for 0.95: 107 of 250 "
            "fits have no Wald bound, and 93 of the other 143 hold the share",
        ),
        ("mixture", "short", "lr"),
        ("promotion", "long", "wald"),
        ("promotion", "long", "lr"),
        _known(
            ("promotion",),
            "covers 0.808 in both groups for 0.95: 24 of 250 fits have no "
            "Wald bound, and 202 of the other 226 hold the share",
        ),
        ("promotion", "short", "lr"),
    ],
)
def test_cured_share(kind, design, method):
    label = f"cured share {kind} {design}"
    _check(kind, design, method, SHARES, label, CALLED)


@pytest.mark.parametrize(
    "design, method",
    [
        ("long", "wald"),
        ("long", "lr"),
        _known(
            (),
            "covers 0.780 (alpha), 0.895 (beta) and 0.785 (theta) for 0.95: "
            "15 of 200 fits have no finite maximum",
        ),
        ("short", "lr"),
    ],
)
def test_one_sample(design, method):
    truth = np.array(list(ONE_TRUTH.values()))
    label = f"PromotionTime(Weibull) {design}"
    _check("one sample", design, method, truth, label, ONE_CALLED)
