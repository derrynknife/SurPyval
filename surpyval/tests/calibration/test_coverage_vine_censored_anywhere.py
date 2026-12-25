"""Recovery and coverage of a vine copula fitted to rows censored in any
of its series, and one fit with two censored series away from the ends.

**The study.** The D-vine of ``test_coverage_vine_censored.py``: three
series in the order 0, 1, 2 with a Clayton (theta = 2) and a Gaussian
(rho = 0.5) pair-copula in its first tree and a Frank (theta = 3) in its
second, Weibull(10, 1.5), Weibull(20, 2) and Weibull(30, 2.5) margins,
fitted by ``how="IFM"`` (the Godambe covariance) with the families and
order given. Here every series is right-censored at its 70% point, so a
row has none, one, two or all three of its series censored, and the
middle one (series 1, which is not an end of the vine) is integrated by
quadrature in about three rows in ten; n = 300, 200 replications. The
95% ``param_cb`` interval of each pair-copula parameter is checked
(``check_coverage``, slack 0.01), and the estimates' standardised bias
and the reported standard errors against their spread (``check_bias``,
its default slacks).

**The fit.** A D-vine of four series in the order 0, 1, 2, 3 with
Clayton (2), Gaussian (0.5) and Gumbel (1.5) pair-copulas in its first
tree, Frank (3) and Gaussian (0.3) in its second and a Gaussian (0.2)
in its third, Weibull margins (scales 10, 20, 30, 40; shape 2), n = 150.
Series 1 and 2 (neither an end) are right-censored at one time each
(their 75% points) and series 0 at its 80% point, so the rows censored
in both of series 1 and 2 are a quadrature of two dimensions, with an
end in closed form in some. The fitted parameters are within three
standard errors of the truth. One fit, because a likelihood with rows
of two dimensions takes minutes to maximise.

The designs, the seeds (4821, 4822) and the tolerances were fixed, and
this file committed, before any run; the numbers are printed (``-rP``).
In a smoke run (``_montecarlo.smoke_reps``) the study runs its first 20
replicates under the smoke rule; the one fit, which a smoke run cannot
shorten (about 15 minutes on one local core), runs in the weekly run
only (``WEEKLY_ONLY`` in ``.github/calibration_plan.py``).
"""

import warnings

import numpy as np

from surpyval import Weibull
from surpyval.multivariate import Clayton, Frank, Gaussian, Gumbel, Vine
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_bias,
    check_coverage,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/multivariate/parametric/copula/",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_vine_censored_in_every_series_recovery_and_coverage",
        "VineCopula[D=3,censored]",
        "param_cb",
        "wald",
        "censored in every series",
    ),
)

N = 300
REPS = smoke_reps(200)
MARGINS = [
    Weibull.from_params([10.0, 1.5]),
    Weibull.from_params([20.0, 2.0]),
    Weibull.from_params([30.0, 2.5]),
]
FAMILIES = [[Clayton, Gaussian], [Frank]]
TRUTH = np.array([2.0, 0.5, 3.0])


def test_vine_censored_in_every_series_recovery_and_coverage():
    truth = Vine.from_params(TRUTH, MARGINS, families=FAMILIES)
    rng = np.random.default_rng(4821)
    limit = np.array([m.qf(0.7) for m in MARGINS], dtype=float)
    lo, hi = np.empty((REPS, 3)), np.empty((REPS, 3))
    est, se = np.empty((REPS, 3)), np.empty((REPS, 3))
    inner = 0
    for r in range(REPS):
        X = truth.random(N, random_state=rng)
        c = (X > limit).astype(int)
        X = np.minimum(X, limit)
        inner += int(c[:, 1].sum())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = Vine.fit(
                X,
                c=c,
                margins=[Weibull] * 3,
                order=[0, 1, 2],
                families=FAMILIES,
            )
            bounds = [model.param_cb(name) for name in model.parameter_names]
            est[r], se[r] = model.params, model.standard_errors()
        lo[r], hi[r] = np.array(bounds).T
    print(f"rows with the middle series censored: {inner / REPS:.1f} of {N}")
    check_coverage(lo, hi, TRUTH, 0.95, "vine censored anywhere param_cb")
    check_bias(est, TRUTH, "vine censored anywhere", standard_errors=se)


def test_the_fit_takes_rows_censored_in_two_series_away_from_the_ends():
    margins = [Weibull.from_params([10.0 * (d + 1), 2.0]) for d in range(4)]
    families = [[Clayton, Gaussian, Gumbel], [Frank, Gaussian], [Gaussian]]
    theta = np.array([2.0, 0.5, 1.5, 3.0, 0.3, 0.2])
    truth = Vine.from_params(theta, margins, families=families)
    X = truth.random(150, random_state=4822)
    limit = np.array(
        [
            margins[0].qf(0.8),
            margins[1].qf(0.75),
            margins[2].qf(0.75),
            np.inf,
        ]
    )
    c = (X > limit).astype(int)
    X = np.minimum(X, limit)
    both = int(np.sum((c[:, 1] == 1) & (c[:, 2] == 1)))
    print(f"rows censored in both of series 1 and 2: {both} of 150")
    assert both >= 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Vine.fit(
            X,
            c=c,
            margins=[Weibull] * 4,
            order=[0, 1, 2, 3],
            families=families,
        )
        se = model.standard_errors()
    print("estimates", np.round(model.params, 3), "se", np.round(se, 3))
    assert np.all(np.abs(model.params - theta) < 3 * se), (model.params, se)
