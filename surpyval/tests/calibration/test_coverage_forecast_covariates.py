"""Coverage of the default forecast range (``uncertainty="fit"``)
of two Poisson-process models whose range carries more than one fit's
uncertainty: a proportional-intensity model, whose expected counts carry
the coefficients' too, and a cause-specific one, whose causes are fitted
apart.

Data, each simulated from the definition with the replicate's own seed:

- covariates: 12 systems, half with ``z = 1``, each an HPP of rate
  :math:`0.08 e^{0.7 z}`, watched to T = 50 (about 6 failures with
  ``z = 0``, 12 with ``z = 1``: 55 in all); fitted with
  ``ProportionalIntensityHPP``. Seed ``[1093, 1, r]``.
- causes: 5 systems, each with two independent Crow-AMSAA processes,
  :math:`\\Lambda_a(t) = (t / 20)^{1.3}` and :math:`\\Lambda_b(t) = (t /
  35)^{0.9}`, watched to T = 60 (about 5 and 2 failures a system: 33 in
  all); fitted with ``CauseSpecificNHPP`` (Crow-AMSAA causes), forecast
  of every type. Seed ``[1093, 2, r]``.

Then each system's failures in the periods to one and to four test
lengths ahead, drawn Poisson from the truth with the same generator.
1000 data sets each.

Checked, at the 90% level: the default ranges of the fleet's failures to
each horizon and in each period: 4 rates a model. A count is discrete,
so an equal-tailed range holds at least its level: the check is one
sided. A replicate whose fit fails, or whose range falls back to known
parameters, counts as a miss. Beside each, the range of the model taken
as known (``uncertainty=None``) is printed, not asserted.

The seeds, the design, the replicates and the tolerances (the suite's: 3
Monte Carlo standard errors plus a slack of 0.01) were fixed before any
run. The first full run (25 December 2026; 18 s on four workers): with
covariates the default ranges held 0.907 to 0.914, those of the model
taken as known 0.541 to 0.775; with causes 0.912 to 0.922, and 0.184 to
0.514 (the further ahead, the less).
"""

import os
import warnings

import numpy as np
import pytest

import surpyval
from surpyval.recurrent import CauseSpecificNHPP, ProportionalIntensityHPP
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
    "surpyval/recurrent/regression/",
    "surpyval/recurrent/competing_risks/parametric/",
    "surpyval/recurrent/parametric/",
)

LEVEL = 0.1
REPS = smoke_reps(1000)
SEED = 1093
WORKERS = min(os.cpu_count() or 1, 4)

#: The covariates' design
RATE, BETA, T_PI, SYSTEMS_PI = 0.08, 0.7, 50.0, 12
#: The causes' design
CAUSES = {"a": (20.0, 1.3), "b": (35.0, 0.9)}
T_CS, SYSTEMS_CS = 60.0, 5


def _ranges(model, **kw):
    out = np.full((4, 2), np.nan)
    f = model(**kw)
    if "uncertainty" not in kw and f.uncertainty != "fit":
        return out
    out[:, 0] = np.concatenate([f.lower, f.period_lower])
    out[:, 1] = np.concatenate([f.upper, f.period_upper])
    return out


def _covariates(r):
    rng = np.random.default_rng([SEED, 1, r])
    z = np.arange(SYSTEMS_PI) % 2
    rate = RATE * np.exp(BETA * z)
    x, Z, i, c = [], [], [], []
    for k in range(SYSTEMS_PI):
        n = rng.poisson(rate[k] * T_PI)
        times = np.sort(rng.uniform(0.0, T_PI, n))
        x += [*times, T_PI]
        Z += [z[k]] * (n + 1)
        i += [k] * (n + 1)
        c += [0] * n + [1]
    horizon = np.array([1.0, 4.0]) * T_PI
    period = rng.poisson(
        rate[:, None] * np.diff(horizon, prepend=0.0)[None, :]
    ).sum(axis=0)
    future = np.concatenate([np.cumsum(period), period])
    fit = known = np.full((4, 2), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = ProportionalIntensityHPP.fit(
                np.array(x), np.array(Z).reshape(-1, 1), i=i, c=c
            )
        except ValueError:
            return future, fit, known

        def call(**kw):
            return surpyval.forecast(
                model, horizon=horizon, alpha_ci=LEVEL, **kw
            )

        fit = _ranges(call)
        known = _ranges(call, uncertainty=None)
    return future, fit, known


def _causes(r):
    rng = np.random.default_rng([SEED, 2, r])
    horizon = np.array([1.0, 4.0]) * T_CS
    x, i, c, e = [], [], [], []
    period = np.zeros(horizon.size, dtype=int)
    for k in range(SYSTEMS_CS):
        times, types = [], []
        for name, (alpha, beta) in CAUSES.items():
            top = (T_CS / alpha) ** beta
            n = rng.poisson(top)
            times += list(
                alpha * np.sort(rng.uniform(0.0, top, n)) ** (1 / beta)
            )
            types += [name] * n
            ahead = ((T_CS + horizon) / alpha) ** beta - top
            period += rng.poisson(np.diff(ahead, prepend=0.0))
        order = np.argsort(times)
        x += [times[j] for j in order] + [T_CS]
        e += [types[j] for j in order] + [None]
        i += [k] * (len(times) + 1)
        c += [0] * len(times) + [1]
    future = np.concatenate([np.cumsum(period), period])
    fit = known = np.full((4, 2), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
        except ValueError:
            return future, fit, known

        def call(**kw):
            return model.forecast(horizon=horizon, alpha_ci=LEVEL, **kw)

        fit = _ranges(call)
        known = _ranges(call, uncertainty=None)
    return future, fit, known


@pytest.mark.parametrize(
    "name, one", [("covariates", _covariates), ("causes", _causes)]
)
def test_default_forecast_coverage(name, one):
    with process_pool(max_workers=WORKERS) as pool:
        out = list(pool.map(one, range(REPS)))
    future = np.array([o[0] for o in out], dtype=float)
    fit = np.array([o[1] for o in out])
    known = np.array([o[2] for o in out])
    labels = ["to 1 T", "to 4 T", "in (0, 1 T]", "in (1 T, 4 T]"]
    for j, label in enumerate(labels):
        hits = np.sum(
            (fit[:, j, 0] <= future[:, j]) & (future[:, j] <= fit[:, j, 1])
        )
        rate = check_rate(
            int(hits),
            REPS,
            1 - LEVEL,
            f"forecast (default, the fit's) with {name}, failures {label}",
            side="lower",
        )
        plain = np.mean(
            (known[:, j, 0] <= future[:, j]) & (future[:, j] <= known[:, j, 1])
        )
        print(
            f"  (the model taken as known: {plain:.4f}; by default "
            f"{rate:.4f}; target 0.90, not asserted)"
        )
