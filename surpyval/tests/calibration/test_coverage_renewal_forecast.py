"""Coverage of a renewal model's forecast range by default, which carries
the fit's uncertainty (``uncertainty="fit"``; the default since 25
December 2026).

Data: 6 systems, each a generalized renewal process (Kijima I, ``q =
0.4``; Weibull lifetime ``alpha = 10``, ``beta = 2``), each simulated from
the definition (each gap from the lifetime given survival to the virtual
age it starts at, the virtual age after a failure ``q`` times its time)
from new to 50: the failures by 40 are the data (about 40 in all), those
in (40, 50] the future the forecast is of. 300 data sets, each with its
own seed ``[2329, r]``.

Checked: the 90% range of the fleet's failures in the next 10, by
default (with the fit's uncertainty; ``items=2000``, the default draws),
holds them at least 90% of the time: one sided, as the count is
discrete. Beside it the range at known parameters (``uncertainty=None``,
the same items and seed) is printed, not asserted. A data set whose fit
or forecast fails, or whose range falls back to known parameters,
counts as a miss.

The seeds, the design, the replicates and the tolerance (the suite's: 3
Monte Carlo standard errors plus a slack of 0.01) were fixed before any
run. The first full run (25 December 2026; 145 s on four workers): 0.940
with the fit, 0.763 at known parameters.
"""

import os
import warnings

import numpy as np

import surpyval
from surpyval.recurrent import GeneralizedRenewal
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    process_pool,
    smoke_reps,
)

#: A forecast's range is a prediction interval of a count, not a bound of
#: the registry
COVERS = no_registered_bound(
    "the prediction interval of a fleet's count of failures (forecast), "
    "which is not a bound of the registry"
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/forecasting.py",
    "surpyval/recurrent/renewal/",
)

Q, ALPHA, BETA = 0.4, 10.0, 2.0
SYSTEMS, T_END, AHEAD = 6, 40.0, 10.0
LEVEL = 0.1
REPS = smoke_reps(300)
SEED = 2329
WORKERS = min(os.cpu_count() or 1, 4)


def _paths(rng):
    """Each system's failure times from new to ``T_END + AHEAD``."""
    out = []
    for _ in range(SYSTEMS):
        now, v, times = 0.0, 0.0, []
        while True:
            e = -np.log(rng.uniform())
            gap = ALPHA * ((v / ALPHA) ** BETA + e) ** (1 / BETA) - v
            if now + gap > T_END + AHEAD:
                break
            now += gap
            times.append(now)
            v = Q * now
        out.append(np.array(times))
    return out


def _one(r):
    rng = np.random.default_rng([SEED, r])
    paths = _paths(rng)
    x, i, c = [], [], []
    for k, times in enumerate(paths):
        seen = times[times <= T_END]
        x += [*seen, T_END]
        i += [k] * (seen.size + 1)
        c += [0] * seen.size + [1]
    future = int(sum(np.sum(t > T_END) for t in paths))
    out = np.full((2, 2), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = GeneralizedRenewal.fit(x, i, c, kijima="i")
            # (the default carries the fit's uncertainty)
            for row, how in enumerate(({}, {"uncertainty": None})):
                f = surpyval.forecast(
                    model,
                    horizon=AHEAD,
                    alpha_ci=LEVEL,
                    items=2000,
                    random_state=[SEED, r, 1],
                    **how,
                )
                if row == 0 and f.uncertainty != "fit":
                    continue
                out[row] = f.lower[0], f.upper[0]
        except ValueError:
            pass
    return out, future


def test_renewal_forecast_coverage():
    with process_pool(max_workers=WORKERS) as pool:
        results = list(pool.map(_one, range(REPS)))
    ranges = np.array([o[0] for o in results])
    future = np.array([o[1] for o in results], dtype=float)
    hits = np.sum((ranges[:, 0, 0] <= future) & (future <= ranges[:, 0, 1]))
    rate = check_rate(
        int(hits),
        REPS,
        1 - LEVEL,
        "renewal forecast uncertainty='fit', fleet failures in the next 10",
        side="lower",
    )
    known = np.mean((ranges[:, 1, 0] <= future) & (future <= ranges[:, 1, 1]))
    print(
        f"  (the model taken as known: {known:.4f}; with the fit "
        f"{rate:.4f}; target 0.90, not asserted)"
    )
