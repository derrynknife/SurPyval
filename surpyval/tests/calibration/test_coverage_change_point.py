"""Coverage of ``change_point_cb``: how often the interval for an estimated
time of change holds the true one.

Data: one system whose failures come at a constant rate that changes once,
at a time drawn evenly over the middle half of the time watched (from the
slower rate to the quicker one in every second data set, and the other way
in the rest), fitted by ``ChangePoint(HPP)``. Four designs, 1000 data sets
each (data set ``s`` of design ``k`` from the seed ``[20261226, k, s]``):

====== ================ ============== =====================================
design rates            time watched   failures
====== ================ ============== =====================================
0      0.2 and 0.6      100            about 40
1      0.3 and 0.45     100            about 38, a change that hardly shows
2      0.2 and 0.4      1000           about 300
3      0.1 and 1.5      100            about 80, few on the slower side
====== ================ ============== =====================================

Levels 95% and 90%. The cut-off ``-2 log(1 - sqrt(1 - alpha))`` is the limit
for a small change and more than the limit for any other, so the interval
should hold the true time at least as often as it says: a rate below the
level fails by the suite's rule (3 Monte Carlo standard errors of the nominal
rate, and 0.01), and one above it does not.

Design 3 is reported and not checked. The fit looks for a change with 3
failures on each side at least, and in about a fifth of these data sets there
are fewer on the slower side of the true one, which the interval then cannot
hold: known to fall short, whatever the cut-off.

A data set with fewer than 7 failures has no fit, and is left out (the count
is printed). The designs, the seeds and the rules were fixed before the
first run.
"""

import numpy as np
import pytest

from surpyval.recurrent import HPP, ChangePoint, change_point_cb
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import check_rate, smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/recurrent/parametric/",)
#: The bounds this study covers (_covers.py).
COVERS = no_registered_bound(
    "change_point_cb, a function of its own: the time of change is no "
    "parameter that the registry's bound methods take"
)

COVERS = no_registered_bound(
    "change_point_cb, a function of a fit and no model's own bound"
)

SEED = 20261226
#: The two rates, and the time watched.
DESIGNS = [
    (0.2, 0.6, 100.0),
    (0.3, 0.45, 100.0),
    (0.2, 0.4, 1000.0),
    (0.1, 1.5, 100.0),
]


def _data(design, s):
    low, high, end = DESIGNS[design]
    rng = np.random.default_rng([SEED, design, s])
    tau = rng.uniform(end / 4, 3 * end / 4)
    before, after = (low, high) if s % 2 else (high, low)
    early = rng.uniform(0, tau, rng.poisson(before * tau))
    late = rng.uniform(tau, end, rng.poisson(after * (end - tau)))
    return tau, np.sort(np.concatenate([early, late])), end


@pytest.mark.parametrize("design", range(4))
def test_change_point_coverage(design):
    held, widths, few, left_out = [], [], 0, 0
    for s in range(smoke_reps(1000)):
        tau, x, end = _data(design, s)
        if x.size < 7:
            left_out += 1
            continue
        c = np.append(np.zeros(x.size, dtype=int), 1)
        model = ChangePoint(HPP).fit(np.append(x, end), c=c)
        bounds = [change_point_cb(model, alpha) for alpha in (0.05, 0.10)]
        held.append([low <= tau <= high for low, high in bounds])
        widths.append([high - low for low, high in bounds])
        few += min(np.sum(x <= tau), np.sum(x > tau)) < 3
    low, high, end = DESIGNS[design]
    what = f"change_point_cb {low} and {high} a unit, {end:g} units"
    print(
        f"{what}: {left_out} data sets left out; under 3 failures on a side "
        f"of the true change in {few / len(held):.3f}; mean width "
        f"{np.mean(widths, axis=0).round(1).tolist()}"
    )
    for level, hits in zip((0.95, 0.90), np.sum(held, axis=0)):
        label = f"{what}, {level:.0%}"
        if design == 3:
            print(f"{label}: held {hits / len(held):.4f} (not checked)")
        else:
            check_rate(int(hits), len(held), level, label, side="lower")
