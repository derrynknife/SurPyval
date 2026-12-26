"""Coverage of the Bayesian fit of a fleet of degradation paths
(``DegradationAnalysis.fit_bayes``), beside the interval that takes the
fleet as known (``DegradationAnalysis.fit``'s ``predict_rul``).

The designs, seeds and rules were fixed before the first run (25 Dec 2026):

- **calibration** (``test_sbc``): the true parameters are drawn from the
  priors, a fleet from them, and the posterior should put the truth below
  its ``p`` point in a share ``p`` of repetitions. Eight units, read three
  to seven times each at times of their own between 1 and 10; ``a`` normal
  about 1 (sd 0.5), ``b`` normal about 1 (sd 0.3), ``sd_a`` log-normal about
  0.5 and ``sd_b`` about 0.2 (sigma 0.5), ``corr_a_b`` uniform, ``sd_noise``
  log-normal about 0.3 (sigma 0.3). The validation kit's rules for an exact
  engine (50% and 90% coverage within three standard errors, uniformity by
  Kolmogorov-Smirnov at 0.001, no fit refused). 300 repetitions, seed
  2225100.
  The intervals of the shares of the fleet working and failed, and of the
  time by which 10% have failed, are counted on the same fits, under the
  rules of ``_bayes_quantities.py``, which were fixed after the run below
  and before any of them was counted; their results are there.
- **prediction** (``test_a_units_life``): one fleet, fixed, with no priors
  given. ``a`` normal about 10 (sd 3), ``b`` about 0.3 (sd 0.03),
  independent, readings with sd 3 every 100 hours to 1,000, failure at 450.
  Fleets of 5 and of 20 units, 600 repetitions each, seeds 2225400 and
  2226000. Counted at 95%: the failure time of a unit that is not in the
  fleet, read at 100, 200 and 300 hours, by the Bayesian ``predict_rul`` and
  by the fitted model's (``population_method`` ``"moments"``, the default,
  and ``"reml"``); and the life of a unit never read, by the Bayesian ``qf``
  at 2.5% and 97.5%.

  The rules: the Bayesian intervals cover no less than 95% less three
  standard errors. (With flat priors they may cover more: the default priors
  leave room for spreads that a small fleet cannot rule out.) With 5 units
  the fitted model's default interval covers less than 95% less three
  standard errors, which is why there is a Bayesian fit; the others of its
  numbers are reported.

Results of the full run (25 Dec 2026); every rule was met and no fit was
refused. (A first run was stopped unread when a test found the posterior's
points too uneven in the tails, half a percentage point at an interval's end;
this is the run after that was put right, with the same seeds.)

- calibration, the 50% and 90% coverage: ``a`` 0.497, 0.913; ``b`` 0.517,
  0.890; ``sd_a`` 0.477, 0.907; ``sd_b`` 0.450, 0.897; ``corr_a_b`` 0.487,
  0.863; ``sd_noise`` 0.500, 0.900.
- prediction at 95%, 5 units: Bayesian 0.937; the fitted model's 0.775
  (``"moments"``) and 0.763 (``"reml"``); a unit never read 0.988.
- 20 units: Bayesian 0.953; the fitted model's 0.943 and 0.943; a unit never
  read 0.948.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.degradation import DegradationAnalysis
from surpyval.tests.bayes import kit
from surpyval.tests.calibration import _bayes_quantities as quantities
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    process_pool,
    smoke_reps,
    smoke_run,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/bayes/",
    "surpyval/degradation/",
    "surpyval/univariate/parametric/distributions/lognormal.py",
    "surpyval/univariate/parametric/distributions/normal.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_sbc",
        "DegradationAnalysis[bayes]",
        ("param_cri", "cri:sf", "cri:ff", "quantile_cri"),
        "credible",
    ),
    covers(
        "test_a_units_life",
        "DegradationAnalysis[bayes]",
        "predict_rul",
        "default",
        "the interval of the failure time",
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(300)
PREDICTIONS = smoke_reps(600)
SPREADS = {"sd_a": (0.5, 0.5), "sd_b": (0.2, 0.5), "sd_noise": (0.3, 0.3)}


def _truth(rng):
    out = {"a": rng.normal(1.0, 0.5), "b": rng.normal(1.0, 0.3)}
    for k, (m, s) in SPREADS.items():
        out[k] = float(m * np.exp(s * rng.standard_normal()))
    out["corr_a_b"] = float(rng.uniform(-1, 1))
    return out


def _fleet(t, rng):
    x, y, i = [], [], []
    for unit in range(8):
        times = np.sort(rng.uniform(1.0, 10.0, int(rng.integers(3, 8))))
        z = rng.standard_normal(2)
        a = t["a"] + t["sd_a"] * z[0]
        r = t["corr_a_b"]
        b = t["b"] + t["sd_b"] * (r * z[0] + np.sqrt(1 - r * r) * z[1])
        x.append(times)
        y.append(a + b * times + t["sd_noise"] * rng.normal(size=times.size))
        i.append(np.full(times.size, unit))
    return np.concatenate(x), np.concatenate(y), np.concatenate(i)


def _fit(data):
    priors = {
        "a": sp.Normal.from_params([1.0, 0.5]),
        "b": sp.Normal.from_params([1.0, 0.3]),
        **{
            k: sp.LogNormal.from_params([np.log(m), s])
            for k, (m, s) in SPREADS.items()
        },
    }
    return DegradationAnalysis.fit_bayes(*data, threshold=12.0, priors=priors)


def test_sbc():
    names = ["a", "b", "sd_a", "sd_b", "corr_a_b", "sd_noise"]
    also = quantities.Held(quantities.degradation)
    result = kit.sbc(_truth, _fleet, _fit, names, REPS, 2225100, also)
    print(f"\ndegradation paths: {kit.describe_sbc(result)}")
    also.check("degradation paths", exact=True)
    if smoke_run():
        # the intervals' coverage by the smoke rule; the uniformity is the
        # full run's
        assert not result["refused"], result["refused"][:3]
        for k, u in result["pit"].items():
            for level in (0.5, 0.9):
                hits = result["coverage"][k][level] * len(u)
                check_rate(hits, len(u), level, f"{k} {level:.0%}", 0.0)
        return
    kit.check_sbc(result)


NEW = np.array([100.0, 200.0, 300.0])


def _one_prediction(job):
    """Whether each interval holds the unit's failure time."""
    seed, units = job
    rng = np.random.default_rng(seed)
    a = rng.normal(10.0, 3.0, units + 2)
    b = rng.normal(0.3, 0.03, units + 2)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), units)
    i = np.repeat(np.arange(units), 10)
    y = a[i] + b[i] * x + rng.normal(0.0, 3.0, x.size)
    read = a[-1] + b[-1] * NEW + rng.normal(0.0, 3.0, NEW.size)
    life = (450.0 - a) / b
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DegradationAnalysis.fit_bayes(x, y, i, threshold=450.0)
        ours = model.predict_rul(NEW, read, random_state=0)
        lo, hi = ours.failure_time_interval
        out["bayes"] = lo <= life[-1] <= hi
        lo, hi = model.qf([0.025, 0.975])
        out["never read"] = lo <= life[-2] <= hi
        for how in ("moments", "reml"):
            plain = DegradationAnalysis.fit(
                x, y, i, threshold=450.0, population_method=how
            ).predict_rul(NEW, read, random_state=0)
            lo, hi = plain.failure_time_interval
            out[how] = lo <= life[-1] <= hi
    return out


@pytest.mark.parametrize("units, seed", [(5, 2225400), (20, 2226000)])
def test_a_units_life(units, seed):
    with process_pool(4) as pool:
        found = list(
            pool.map(
                _one_prediction,
                [(seed + r, units) for r in range(PREDICTIONS)],
            )
        )
    hits = {k: sum(f[k] for f in found) for k in found[0]}
    for k, n in hits.items():
        print(f"{units} units, {k}: {n / PREDICTIONS:.4f}")
    for k in ("bayes", "never read"):
        check_rate(
            hits[k], PREDICTIONS, 0.95, f"{units} units, {k}", 0.0, "lower"
        )
    if units == 5 and not smoke_run():
        short = 0.95 - 3 * np.sqrt(0.95 * 0.05 / PREDICTIONS)
        assert hits["moments"] / PREDICTIONS < short
