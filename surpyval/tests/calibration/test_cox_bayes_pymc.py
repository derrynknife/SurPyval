"""``CoxPH.fit_bayes`` against the same model sampled in PyMC.

The Bayesian Cox fit integrates the baseline's heights out in closed
form and carries the coefficients on the grid
(:mod:`surpyval.bayes.cox`). Here the same model -- a piecewise-constant
baseline hazard with gamma priors on its heights, proportional hazards,
normal priors on the coefficients -- is written out in PyMC with every
height a parameter, from the rows' own times at risk, and sampled with
NUTS. The two posteriors are one posterior, so their summaries agree
within Monte Carlo error.

The data (seed 471001): 80 units in two strata, two covariates (one
binary), a quarter of the units entering late, censoring at the last cut
(12); the grid's cuts at 2, 4, 6, 9 and 12; the baseline's prior a gamma
process centred on ``(t / 10) ** 1.5`` with strength 2; the
coefficients' priors ``Normal(0, 1)``.

The rules were fixed before the first run. NUTS: 4 chains of 2,000 draws
after 2,000 of tuning, ``target_accept`` 0.95, seed 471002; no
divergences and every R-hat below 1.01. Then, for each coefficient, each
stratum's cumulative baseline hazard at 6 and at 12, and ``sf`` at 5 at
covariates ``(0.5, 1)`` in each stratum: the posterior means within 0.1
of the sampler's posterior standard deviation, and the ends of the 95%
intervals within 0.25 of it. (A mean's Monte Carlo standard error is
about 0.02 of a standard deviation for each side, a 2.5% point's about
0.05: four of the two sides' together.)

Runs only where PyMC is installed.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.calibration._covers import no_registered_bound

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/bayes/",
    "surpyval/univariate/parametric/distributions/normal.py",
    "surpyval/univariate/regression/proportional_hazards/",
    "surpyval/univariate/regression/semi_parametric_regression_model.py",
)
#: The bounds this study covers (_covers.py).
COVERS = no_registered_bound("one posterior against a sampler's, not coverage")

pytestmark = pytest.mark.calibration

CUTS = np.array([0.0, 2.0, 4.0, 6.0, 9.0, 12.0])
STRENGTH = 2.0
ROW = np.array([0.5, 1.0])


def guess(t):
    return (np.asarray(t, dtype=float) / 10.0) ** 1.5


def data():
    rng = np.random.default_rng(471001)
    n = 80
    Z = rng.normal(size=(n, 2))
    Z[:, 1] = (Z[:, 1] > 0).astype(float)
    strata = np.arange(n) % 2
    scale = np.where(strata == 0, 7.0, 11.0)
    entry = np.where(np.arange(n) % 4 == 1, 2.5, 0.0)
    life = scale * rng.weibull(1.4, n) * np.exp(-0.5 * Z[:, 0] + 0.4 * Z[:, 1])
    seen = life > entry
    x = np.minimum(life, CUTS[-1])
    c = (life > CUTS[-1]).astype(int)
    return x[seen], Z[seen], c[seen], entry[seen], strata[seen]


def exposure(x, entry):
    """Each row's time at risk in each interval, by a loop."""
    out = np.zeros((len(x), CUTS.size - 1))
    for i in range(len(x)):
        for j in range(CUTS.size - 1):
            out[i, j] = max(
                0.0, min(CUTS[j + 1], x[i]) - max(CUTS[j], entry[i])
            )
    return out


def sample():
    """The model in PyMC, every height a parameter: ``(coefficients,
    heights)`` draws, ``(N, 2)`` and ``(N, 2, 5)``."""
    pm = pytest.importorskip("pymc")
    az = pytest.importorskip("arviz")

    x, Z, c, entry, strata = data()
    at_risk = exposure(x, entry)
    interval = np.searchsorted(CUTS, x, side="left") - 1
    failed = c == 0
    shape = STRENGTH * np.diff(guess(CUTS))
    rate = STRENGTH * np.diff(CUTS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pm.Model():
            beta = pm.Normal("beta", 0.0, 1.0, shape=2)
            height = pm.Gamma("height", alpha=shape, beta=rate, shape=(2, 5))
            eta = pm.math.dot(Z, beta)
            mine = height[strata]
            pm.Potential(
                "failures",
                pm.math.sum(
                    pm.math.log(mine[failed, interval[failed]]) + eta[failed]
                ),
            )
            pm.Potential(
                "at_risk",
                -pm.math.sum(
                    pm.math.exp(eta) * pm.math.sum(mine * at_risk, axis=1)
                ),
            )
            trace = pm.sample(
                draws=2000,
                tune=2000,
                chains=4,
                cores=1,
                target_accept=0.95,
                random_seed=471002,
                progressbar=False,
                compute_convergence_checks=False,
            )
    assert int(np.asarray(trace.sample_stats["diverging"]).sum()) == 0
    rhat = az.rhat(trace)
    assert float(max(np.max(np.asarray(rhat[k])) for k in rhat)) < 1.01
    post = trace.posterior
    return (
        np.asarray(post["beta"]).reshape(-1, 2),
        np.asarray(post["height"]).reshape(-1, 2, 5),
    )


def test_bayesian_cox_is_the_posterior_nuts_samples():
    beta, height = sample()
    x, Z, c, entry, strata = data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.CoxPH.fit_bayes(
            x,
            Z,
            c,
            tl=entry,
            strata=strata,
            priors={
                "coef_0": sp.Normal.from_params([0.0, 1.0]),
                "coef_1": sp.Normal.from_params([0.0, 1.0]),
            },
            breakpoints=CUTS[1:],
            baseline_prior=guess,
            baseline_strength=STRENGTH,
        )
    assert model.method == "grid"
    widths = np.diff(CUTS)
    cum = np.cumsum(height * widths, axis=2)
    failures = []

    def compare(name, draws, mean, lo, hi):
        sd = float(np.std(draws))
        want = (
            float(np.mean(draws)),
            *np.quantile(draws, [0.025, 0.975]),
        )
        gaps = (
            abs(mean - want[0]) / sd,
            abs(lo - want[1]) / sd,
            abs(hi - want[2]) / sd,
        )
        print(
            f"{name}: NUTS mean {want[0]:.4f}, 95% {want[1]:.4f} to "
            f"{want[2]:.4f} (sd {sd:.4f}); fit {mean:.4f}, {lo:.4f} to "
            f"{hi:.4f}; gaps {gaps[0]:.3f}, {gaps[1]:.3f}, {gaps[2]:.3f} sd"
        )
        if gaps[0] > 0.1 or max(gaps[1:]) > 0.25:
            failures.append(name)

    for k, name in enumerate(["coef_0", "coef_1"]):
        lo, hi = model.param_cri(name)
        compare(name, beta[:, k], model.posterior.mean(name), lo, hi)
    for s in (0, 1):
        base = model.baseline(stratum=s)
        for j, t in ((2, 6.0), (4, 12.0)):
            assert base["x"][j] == t
            compare(
                f"H0({t:g}), stratum {s}",
                cum[:, s, j],
                base["H0"][j],
                base["lower"][j],
                base["upper"][j],
            )
        # sf at 5: the first two intervals and half of the third
        H = cum[:, s, 1] + height[:, s, 2] * 1.0
        sf = np.exp(-np.exp(beta @ ROW) * H)
        lo, hi = model.cri(5.0, ROW[None, :], stratum=s)
        compare(
            f"sf(5), stratum {s}",
            sf,
            float(model.sf(5.0, ROW[None, :], stratum=s)),
            lo,
            hi,
        )
    assert not failures, failures
