"""Coverage of the bounds on the rate at which a cause's failures come
(``iif_cb``) in lives counted in whole units and in units that share a
frailty, and of the latter's on the time to the first failure
(``quantile_cb``).

**Counts** (``DiscreteTimeCompetingRisks``). 150 units, half with a
covariate of 1, that fail on each count from cause ``a`` or ``b`` with the
chance that the complementary log-log link gives the linear predictors
``-2.0 + 0.6 z`` and ``-2.3 - 0.4 z``; watched for 6 counts. Checked: the
chance of failing from ``a`` on the third count at ``z = 1``, by the fit with
a free baseline: the Wald and likelihood-ratio bounds over 400 replicates,
the bootstrap (199) over the first 200.

**Groups** (``CompetingRisksFrailty``). 50 groups of 4 units, whose hazards
of both causes are multiplied by a gamma frailty of mean 1 and variance 0.5:
a Weibull life of scale 10 and shape 2, whose hazard is doubled for half the
units, and an exponential one of mean 20; watched for 14. Checked, for the
population at the doubled hazard: the B10 life and the rate of the first
cause at 5, by the Wald bounds over 400 replicates and the likelihood ratio
over the first 150.

The data are simulated from the definitions, not with the package. All at
90%; the seeds, replicates, sizes and tolerances (the suite's) were fixed
before any run of this file.
"""

import warnings

import numpy as np
from scipy.optimize import brentq

from surpyval import CompetingRisksFrailty, DiscreteTimeCompetingRisks
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/_function_bounds.py",
    "surpyval/_likelihood_ratio/",
    "surpyval/diagnostics/mixin.py",
    "surpyval/univariate/competing_risks/regression/",
    "surpyval/univariate/discrete_time_regression.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            "test_the_rate_on_a_count",
            "DiscreteTimeCompetingRisks",
            "iif_cb:iif",
            method,
        )
        for method in ("wald", "lr")
    ),
    covers(
        "test_the_rate_on_a_count_by_the_bootstrap",
        "DiscreteTimeCompetingRisks",
        "iif_cb:iif",
        "bootstrap",
    ),
    *(
        covers(
            f"test_groups_that_share_a_frailty{also}",
            "CompetingRisksFrailty",
            ("quantile_cb:qf", "iif_cb:iif"),
            method,
        )
        for also, method in (("", "wald"), ("_by_the_ratio", "lr"))
    ),
)

SEED = 160217
REPS = smoke_reps(400)
REPS_BOOT = smoke_reps(200, smoke=8)
REPS_RATIO = smoke_reps(150, smoke=8)

# -- counts -------------------------------------------------------------------
N, LAST = 150, 6


def _chances(z):
    """The chance of each cause on a count, for each covariate."""
    w = np.exp(np.stack([-2.0 + 0.6 * z, -2.3 - 0.4 * z], axis=-1))
    total = w.sum(axis=-1, keepdims=True)
    return w / total * -np.expm1(-total)


def _count(job):
    r, methods, options = job
    rng = np.random.default_rng([SEED, 1, r])
    z = (np.arange(N) % 2).astype(float)
    h = _chances(z)
    x = np.full(N, LAST)
    e = np.full(N, None, dtype=object)
    for k in range(1, LAST + 1):
        u = rng.random(N)
        left = np.equal(e, None)
        for j, cause in enumerate("ab"):
            low = h[:, 0] * j
            failed = left & (low <= u) & (u < low + h[:, j])
            x[failed], e[failed] = k, cause
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DiscreteTimeCompetingRisks.fit(x, z[:, None], e)
        return np.vstack(
            [
                model.iif_cb(
                    3, [1.0], "a", alpha_ci=0.1, method=method, **options
                )
                for method in methods
            ]
        )


def _rate_on_3():
    h = _chances(np.array(1.0))
    return float((1 - h.sum()) ** 2 * h[0])


def test_the_rate_on_a_count():
    jobs = [(r, ("wald", "lr"), {}) for r in range(REPS)]
    labels = [f"DiscreteTimeCompetingRisks {m} rate" for m in ("Wald", "LR")]
    out = with_truth(replicates(_count, jobs), [_rate_on_3()] * 2)
    check_lines(out, labels, 0.9)


def test_the_rate_on_a_count_by_the_bootstrap():
    jobs = [
        (r, ("bootstrap",), {"n_boot": 199, "random_state": r})
        for r in range(REPS_BOOT)
    ]
    out = with_truth(replicates(_count, jobs), [_rate_on_3()])
    check_lines(out, ["DiscreteTimeCompetingRisks bootstrap rate"], 0.9)


# -- groups -------------------------------------------------------------------
GROUPS, SIZE, THETA, END = 50, 4, 0.5, 14.0


def _grouped(job):
    r, method = job
    rng = np.random.default_rng([SEED, 2, r])
    group = np.repeat(np.arange(GROUPS), SIZE)
    u = rng.gamma(1 / THETA, THETA, GROUPS)[group]
    z = (np.arange(group.size) % 2).astype(float)
    a = 10 * np.sqrt(rng.exponential(size=group.size) / (u * 2**z))
    b = 20 * rng.exponential(size=group.size) / u
    x = np.minimum(a, b)
    e = np.where(x > END, None, np.where(a < b, "a", "b"))
    how = {"alpha_ci": 0.1, "method": method}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CompetingRisksFrailty.fit(
            np.minimum(x, END), z[:, None], e, groups=group
        )
        return np.vstack(
            [
                model.quantile_cb(0.1, [1.0], **how),
                model.iif_cb(5.0, [1.0], "a", **how),
            ]
        )


def _of_the_population():
    """The B10 life and the first cause's rate at 5, at the doubled
    hazard, the frailty integrated out."""

    def s(t):
        return 2 * (t / 10) ** 2 + t / 20

    return [
        brentq(
            lambda t: np.log1p(THETA * s(t)) / THETA + np.log(0.9), 1e-9, 100.0
        ),
        2 * 0.1 * (1 + THETA * s(5.0)) ** (-1 / THETA - 1),
    ]


def _groups(method, name, reps):
    out = replicates(_grouped, [(r, method) for r in range(reps)])
    labels = [
        f"CompetingRisksFrailty {name} {what}"
        for what in ("B10 life", "rate of a at 5")
    ]
    check_lines(with_truth(out, _of_the_population()), labels, 0.9)


def test_groups_that_share_a_frailty():
    _groups("wald", "Wald", REPS)


def test_groups_that_share_a_frailty_by_the_ratio():
    _groups("lr", "LR", REPS_RATIO)
