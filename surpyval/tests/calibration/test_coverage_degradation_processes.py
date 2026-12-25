"""Coverage of the bounds of the degradation processes and of destructive
degradation, Wald and likelihood ratio.

- **Wiener process**: 15 units read at 10, 20, ..., 100 from a start at 0,
  drift 0.5 and diffusion 1.0, failing at 100 (mean life 200).
- **Gamma process**: the same readings, shape rate 0.2 and rate 0.4 (the
  same mean path), failing at 100.
- **Destructive degradation**: 40 units, ten broken at each of 10, 20, 30
  and 40, log strength ``4 - 0.02 t`` with a normal spread of 0.15, failing
  below a strength of 20 (the default log-normal response and linear
  time), whose median life is 50.2.

The 95% bounds by ``method="wald"`` and ``"lr"``: ``cb`` on the survival
at three times (180, 200 and 220 for the processes; 40, 50 and 60), and
for the processes ``param_cb`` of both parameters. The processes are
fitted knowing the start (``y0=0``). The true survival is in closed form:
the inverse Gaussian's, the regularised incomplete gamma function and the
normal's.

500 replicates each, replicate ``r`` of model ``k`` from the seed
``[160103, k, r]``, the same data by both methods. The rule is
``check_coverage``'s: within three Monte Carlo standard errors plus 0.01
of 0.95 (0.95 +- 0.039), a nan bound a miss. The designs, seeds,
replicates, times and the rule were fixed before any run.
"""

import warnings

import numpy as np
import pytest
from scipy import stats

from surpyval.degradation import (
    DestructiveDegradation,
    GammaProcess,
    WienerProcess,
)
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import replicates
from surpyval.tests.calibration._montecarlo import check_coverage, smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/degradation/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_process_bounds[{method}-{name}]",
            name,
            ("cb:sf", "param_cb"),
            method,
        )
        for name in ("WienerProcess", "GammaProcess")
        for method in ("wald", "lr")
    ),
    *(
        covers(
            f"test_destructive_bounds[{method}]",
            "DestructiveDegradation",
            "cb:sf",
            method,
        )
        for method in ("wald", "lr")
    ),
)

pytestmark = pytest.mark.calibration

REPS = smoke_reps(500)
SEED = 160103
UNITS, READ = 15, np.arange(1, 11) * 10.0
FAILS_AT = 100.0
#: {process: its parameters, in the model's order}
PROCESSES = {
    "WienerProcess": {"mu": 0.5, "sigma": 1.0},
    "GammaProcess": {"alpha": 0.2, "beta": 0.4},
}
LIFE_TIMES = np.array([180.0, 200.0, 220.0])
AGES = np.repeat([10.0, 20.0, 30.0, 40.0], 10)
START, SLOPE, SPREAD, WEAK = 4.0, -0.02, 0.15, 20.0
WEAR_TIMES = np.array([40.0, 50.0, 60.0])


def _process(job):
    name, method, r = job
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    rng = np.random.default_rng([SEED, list(PROCESSES).index(name), r])
    size = (UNITS, READ.size)
    if name == "WienerProcess":
        steps = rng.normal(0.5 * 10.0, np.sqrt(10.0), size)
        fitter = WienerProcess
    else:
        steps = rng.gamma(0.2 * 10.0, 1 / 0.4, size)
        fitter = GammaProcess
    model = fitter.fit(
        np.tile(READ, UNITS),
        np.cumsum(steps, axis=1).ravel(),
        np.repeat(np.arange(UNITS), READ.size),
        threshold=FAILS_AT,
        y0=0.0,
    )
    curve = np.asarray(model.cb(LIFE_TIMES, method=method))
    params = [model.param_cb(p, method=method) for p in PROCESSES[name]]
    return np.vstack([curve, *(np.ravel(p) for p in params)])


def _process_truth(name):
    if name == "WienerProcess":
        # first passage: inverse Gaussian, mean D / mu, shape D^2 / sigma^2
        mean, shape = FAILS_AT / 0.5, FAILS_AT**2 / 1.0
        sf = stats.invgauss.sf(LIFE_TIMES, mean / shape, scale=shape)
    else:
        sf = stats.gamma.cdf(FAILS_AT, 0.2 * LIFE_TIMES, scale=1 / 0.4)
    return np.concatenate([sf, list(PROCESSES[name].values())])


def _check(out, truth, labels):
    out = np.array(out)
    assert out.shape == (REPS, len(truth), 2)
    missed = []
    for k, label in enumerate(labels):
        lo, hi = out[:, k : k + 1, 0], out[:, k : k + 1, 1]
        try:
            check_coverage(lo, hi, truth[k], 0.95, label)
        except AssertionError as error:  # every line is printed
            missed.append(str(error))
    assert not missed, "\n".join(missed)


@pytest.mark.parametrize("name", list(PROCESSES))
@pytest.mark.parametrize("method", ["wald", "lr"])
def test_process_bounds(name, method):
    out = replicates(_process, [(name, method, r) for r in range(REPS)])
    what = [f"sf({t:g})" for t in LIFE_TIMES]
    what += [f"param_cb {p}" for p in PROCESSES[name]]
    _check(out, _process_truth(name), [f"{name} {method} {w}" for w in what])


def _destructive(job):
    method, r = job
    warnings.simplefilter("ignore")  # (in the replicate's own process)
    rng = np.random.default_rng([SEED, 2, r])
    y = np.exp(START + SLOPE * AGES + rng.normal(0.0, SPREAD, AGES.size))
    model = DestructiveDegradation.fit(AGES, y, threshold=WEAK)
    return np.asarray(model.cb(WEAR_TIMES, method=method))


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_destructive_bounds(method):
    out = replicates(_destructive, [(method, r) for r in range(REPS)])
    # survival: the strength is still above the threshold
    level = (START + SLOPE * WEAR_TIMES - np.log(WEAK)) / SPREAD
    _check(
        out,
        stats.norm.cdf(level),
        [f"DestructiveDegradation {method} sf({t:g})" for t in WEAR_TIMES],
    )
