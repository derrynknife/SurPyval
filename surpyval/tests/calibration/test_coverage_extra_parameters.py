"""Coverage of the likelihood-ratio bounds of offset, limited-failure and
zero-inflated models (``param_cb`` and ``cb`` with ``method="lr"``).

Data: n = 100 Weibull lifetimes (scale 10), right censored by an
independent uniform time, with

- ``lfp``: shape 2, 40% of units that never fail (``lfp_p`` = 0.6);
- ``lfp_edge``: shape 2, every unit can fail (``lfp_p`` = 1, the edge of
  its space), fitted with ``lfp=True``;
- ``zi``: shape 2, 10% dead on arrival (``f0`` = 0.1);
- ``offset``: shape 3, offset 5 (a shape above 2, where the offset's
  likelihood is regular; Smith, 1985).

At each replicate the two-sided 95% bounds on every fitted parameter,
the extra one among them, and on ``sf`` at three true quantiles are
checked against the truth. Slack is 0.01, as for the plain models
(``test_coverage_parametric``).

On the edge, ``lfp_p`` = 1 is in the interval exactly when its profile
deviance there is within the critical value, and it is 0 there whenever
the estimate is on the edge -- asymptotically half the time (Self and
Liang, 1987), and more often at 100 units (82% of 2,000 replicates): the
two-sided 95% interval covers the edge 97.5% of the time asymptotically,
and the one-sided 95% upper bound (towards the edge) 95%. At 100 units
2,000 replicates of the deviance on the edge gave 98.5% and 97.2%, inside
the tolerances here (the study's 300 replicates: 98.7% and 98.3%).

Each study's replicates run on every core (the searches take about two
seconds a replicate); the studies run in a group of their own in CI.

The bootstrap bounds (``method="bootstrap"``, ``n_boot = 200``: the
percentile interval of the case bootstrap since 10 December 2026, #1630;
the BCa interval of the parametric bootstrap before) of the
limited-failure and zero-inflated fits are checked the same way, at 90%
and 95%, on 200 replicates of their own data (seeds 311-314, fixed before
the first run): the Weibull ``lfp``, ``lfp_edge`` and ``zi`` designs above
and a LogNormal (``mu`` 2, ``sigma`` 0.5) with ``lfp_p`` = 0.6, with
bounds on every parameter and on ``sf`` and ``qf`` at three true
quantiles. On the edge the refits of the many samples whose estimate is
on the edge are on it too, so the upper bound on ``lfp_p`` is 1 and the
target there is ``1 - alpha_ci / 2``, as for the likelihood-ratio bound.

The BCa study (``test_bca_coverage``, #1630): ``method="bca"`` on the
designs whose percentile intervals fell outside the rule on 10 December
2026 (``lfp_edge``, ``lognormal_lfp``; ``BCA_STUDIES``), with the same
data seeds, bootstrap seeds, replicates, levels, bounds and rule, and
1000 refits (``BCA_N_BOOT``, the textbook guidance for BCa; the first 200
are the percentile study's). Fixed and committed before its first run.
"""

import os
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.calibration._montecarlo import check_coverage, process_pool

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/parametric/distributions/lognormal.py",
    "surpyval/univariate/parametric/distributions/weibull.py",
)

N = 100
REPS = 300

# (seed, truth: parameters by name, the model, quantiles where sf is
# bounded)
STUDIES = {
    "lfp": (
        301,
        {"alpha": 10.0, "beta": 2.0, "lfp_p": 0.6},
        (0.1, 0.3, 0.5),
    ),
    "lfp_edge": (
        302,
        {"alpha": 10.0, "beta": 2.0, "lfp_p": 1.0},
        (0.1, 0.3, 0.5),
    ),
    "zi": (303, {"alpha": 10.0, "beta": 2.0, "f0": 0.1}, (0.2, 0.4, 0.6)),
    "offset": (
        304,
        {"alpha": 10.0, "beta": 3.0, "gamma": 5.0},
        (0.1, 0.3, 0.5),
    ),
}


def _truth(name):
    _, truth, _ = STUDIES[name]
    extras = {k: v for k, v in truth.items() if k in ("gamma", "lfp_p", "f0")}
    return sp.Weibull.from_params([truth["alpha"], truth["beta"]], **extras)


def _sample(name, rng):
    _, truth, _ = STUDIES[name]
    t = truth["alpha"] * rng.weibull(truth["beta"], N)
    if "lfp_p" in truth:
        t = np.where(rng.uniform(size=N) > truth["lfp_p"], np.inf, t)
        cens = rng.uniform(0, 30, N)
    elif "f0" in truth:
        t = np.where(rng.uniform(size=N) < truth["f0"], 0.0, t)
        cens = rng.uniform(0, 30, N)
    else:
        t = truth["gamma"] + t
        cens = truth["gamma"] + rng.uniform(0, 25, N)
    return np.minimum(t, cens), (cens < t).astype(int)


def _replicate(job):
    name, x, c = job
    _, truth, probs = STUDIES[name]
    kind = {"lfp": "lfp", "lfp_edge": "lfp", "zi": "zi", "offset": "offset"}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(x, c=c, **{kind[name]: True})
        params = [model.param_cb(k, method="lr") for k in truth]
        band = model.cb(_truth(name).qf(np.array(probs)), method="lr")
        upper = np.nan
        if name == "lfp_edge":
            upper = model.param_cb("lfp_p", bound="upper", method="lr")[0]
    return np.array(params), band, upper


def _study(name):
    seed, truth, probs = STUDIES[name]
    rng = np.random.default_rng(seed)
    jobs = [(name, *_sample(name, rng)) for _ in range(REPS)]
    with process_pool(max_workers=os.cpu_count()) as pool:
        out = list(pool.map(_replicate, jobs))
    params = np.array([o[0] for o in out])
    band = np.array([o[1] for o in out])
    one_sided = np.array([o[2] for o in out])
    true = _truth(name)
    return truth, params, band, one_sided, true.sf(true.qf(np.array(probs)))


@pytest.mark.parametrize("name", ["lfp", "zi", "offset"])
def test_likelihood_ratio_coverage(name):
    truth, params, band, _, sf_true = _study(name)
    names = list(truth)
    values = np.array([truth[k] for k in names])
    check_coverage(
        params[:, :, 0], params[:, :, 1], values, 0.95, f"{name} param_cb"
    )
    check_coverage(band[:, :, 0], band[:, :, 1], sf_true, 0.95, f"{name} cb")


def test_likelihood_ratio_coverage_on_the_edge():
    truth, params, band, one_sided, sf_true = _study("lfp_edge")
    values = np.array([truth["alpha"], truth["beta"]])
    check_coverage(
        params[:, :2, 0], params[:, :2, 1], values, 0.95, "edge param_cb"
    )
    check_coverage(
        params[:, 2, 0],
        params[:, 2, 1],
        1.0,
        0.975,
        "edge lfp_p two-sided",
        pooled=False,
    )
    check_coverage(
        np.full_like(one_sided, -np.inf),
        one_sided,
        1.0,
        0.95,
        "edge upper",
        pooled=False,
    )
    check_coverage(band[:, :, 0], band[:, :, 1], sf_true, 0.95, "edge cb")


# The bootstrap studies (#286): (seed, distribution, truth, quantiles).
BOOT_REPS = 200
N_BOOT = 200
#: The BCa study's refits (#1630): B >= 1000, the textbook guidance for
#: BCa (Efron & Tibshirani 1993, sections 14.3 and 19.3). The first 200
#: refits at a seed are the percentile study's 200.
BCA_N_BOOT = 1000
#: The designs the BCa study is run on: those whose percentile
#: intervals fell outside the rule (10 December 2026), so the two
#: intervals are compared where the percentile one falls short.
BCA_STUDIES = ("lfp_edge", "lognormal_lfp")
BOOT_STUDIES = {
    "lfp": (311, "Weibull", STUDIES["lfp"][1], STUDIES["lfp"][2]),
    "lfp_edge": (
        312,
        "Weibull",
        STUDIES["lfp_edge"][1],
        STUDIES["lfp_edge"][2],
    ),
    "zi": (313, "Weibull", STUDIES["zi"][1], STUDIES["zi"][2]),
    "lognormal_lfp": (
        314,
        "LogNormal",
        {"mu": 2.0, "sigma": 0.5, "lfp_p": 0.6},
        (0.1, 0.3, 0.5),
    ),
}
LEVELS = (0.05, 0.10)


def _boot_truth(name):
    _, dist, truth, _ = BOOT_STUDIES[name]
    names = getattr(sp, dist).parameter_names
    extras = {k: v for k, v in truth.items() if k in ("lfp_p", "f0")}
    return getattr(sp, dist).from_params([truth[k] for k in names], **extras)


def _boot_sample(name, rng):
    _, dist, truth, _ = BOOT_STUDIES[name]
    if dist == "Weibull":
        t = truth["alpha"] * rng.weibull(truth["beta"], N)
    else:
        t = np.exp(rng.normal(truth["mu"], truth["sigma"], N))
    if "lfp_p" in truth:
        t = np.where(rng.uniform(size=N) > truth["lfp_p"], np.inf, t)
    else:
        t = np.where(rng.uniform(size=N) < truth["f0"], 0.0, t)
    cens = rng.uniform(0, 30, N)
    return np.minimum(t, cens), (cens < t).astype(int)


def _boot_replicate(job):
    name, r, x, c, method, n_boot = job
    seed, dist, truth, probs = BOOT_STUDIES[name]
    kind = "zi" if "f0" in truth else "lfp"
    true = _boot_truth(name)
    p = np.array(probs)
    boot = {
        "method": method,
        "n_boot": n_boot,
        "random_state": 1000 * seed + r,
    }
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        model = getattr(sp, dist).fit(x, c=c, **{kind: True})
        out = []
        for a in LEVELS:
            params = [model.param_cb(k, alpha_ci=a, **boot) for k in truth]
            band = model.cb(true.qf(p), alpha_ci=a, **boot)
            q = model.quantile_cb(p, alpha_ci=a, **boot)
            out.append((np.array(params), band, q))
    return out


def _boot_study(name, method="bootstrap", n_boot=N_BOOT):
    seed, _, _, _ = BOOT_STUDIES[name]
    rng = np.random.default_rng(seed)
    jobs = [
        (name, r, *_boot_sample(name, rng), method, n_boot)
        for r in range(BOOT_REPS)
    ]
    with process_pool(max_workers=os.cpu_count()) as pool:
        return list(pool.map(_boot_replicate, jobs))


@pytest.mark.parametrize("name", list(BOOT_STUDIES))
def test_bootstrap_coverage(name):
    _, _, truth, probs = BOOT_STUDIES[name]
    out = _boot_study(name)
    true = _boot_truth(name)
    p = np.array(probs)
    sf_true = true.sf(true.qf(p))
    names = list(truth)
    values = np.array([truth[k] for k in names])
    for level, a in enumerate(LEVELS):
        params = np.array([o[level][0] for o in out])
        band = np.array([o[level][1] for o in out])
        q = np.array([o[level][2] for o in out])
        label = f"{name} bootstrap {1 - a:.0%}"
        if name == "lfp_edge":
            # A truth on the edge: lfp_p's target is 1 - alpha / 2.
            check_coverage(
                params[:, :2, 0],
                params[:, :2, 1],
                values[:2],
                1 - a,
                f"{label} param_cb",
            )
            check_coverage(
                params[:, 2, 0],
                params[:, 2, 1],
                1.0,
                1 - a / 2,
                f"{label} lfp_p on the edge",
                pooled=False,
            )
        else:
            check_coverage(
                params[:, :, 0],
                params[:, :, 1],
                values,
                1 - a,
                f"{label} param_cb",
            )
        check_coverage(
            band[:, :, 0], band[:, :, 1], sf_true, 1 - a, f"{label} cb"
        )
        check_coverage(
            q[:, :, 0], q[:, :, 1], true.qf(p), 1 - a, f"{label} quantile_cb"
        )


@pytest.mark.parametrize("name", BCA_STUDIES)
def test_bca_coverage(name):
    # method="bca" (#1630): the BCa interval, its acceleration from the
    # jackknife on the units, on the designs whose percentile intervals
    # fell short. The same data seeds, bootstrap seeds, replicates, levels,
    # bounds and rule as test_bootstrap_coverage, with 1000 refits
    # (BCA_N_BOOT); every cell is checked and printed before a failure is
    # raised. Fixed before its first run.
    _, _, truth, probs = BOOT_STUDIES[name]
    out = _boot_study(name, "bca", BCA_N_BOOT)
    true = _boot_truth(name)
    p = np.array(probs)
    sf_true = true.sf(true.qf(p))
    values = np.array([truth[k] for k in truth])
    failures = []

    def check(*args, **kwargs):
        try:
            check_coverage(*args, **kwargs)
        except AssertionError as error:
            failures.append(str(error))

    for level, a in enumerate(LEVELS):
        params = np.array([o[level][0] for o in out])
        band = np.array([o[level][1] for o in out])
        q = np.array([o[level][2] for o in out])
        label = f"{name} bca {1 - a:.0%}"
        if name == "lfp_edge":
            check(
                params[:, :2, 0],
                params[:, :2, 1],
                values[:2],
                1 - a,
                f"{label} param_cb",
            )
            check(
                params[:, 2, 0],
                params[:, 2, 1],
                1.0,
                1 - a / 2,
                f"{label} lfp_p on the edge",
                pooled=False,
            )
        else:
            check(
                params[:, :, 0],
                params[:, :, 1],
                values,
                1 - a,
                f"{label} param_cb",
            )
        check(band[:, :, 0], band[:, :, 1], sf_true, 1 - a, f"{label} cb")
        check(
            q[:, :, 0], q[:, :, 1], true.qf(p), 1 - a, f"{label} quantile_cb"
        )
    assert not failures, "\n".join(failures)
