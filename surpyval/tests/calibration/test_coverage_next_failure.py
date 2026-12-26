"""Coverage of what a fitted Poisson process says of the time ahead: the
ranges of ``forecast`` by default, which carry the fit's uncertainty
(``uncertainty="fit"``), and the bounds on
the time to a unit's next failure, ``next_failure_qf_cb`` and
``next_failure_mean_cb``.

Data: 3 systems tested to T = 100, each a Crow-AMSAA process with
:math:`\\Lambda(t) = (t / 20)^{1.3}` (about 8 failures a system, 24 in
all), simulated from the definition (``_montecarlo.simulate_nhpp``); then
each system's failures in the four periods of 20 after T, drawn Poisson
from the truth with the same generator. 1000 data sets, each with its own
seed ``[1306, r]``.

Checked, at the 90% level:

- the forecast's ranges by default (with the fit's uncertainty, the
  default since 25 December 2026), of the fleet's failures in each
  period and to the end of each: 8 rates. A count is discrete, so an
  equal-tailed range holds at least its level: the check is one sided.
  A forecast whose range falls back to known parameters counts as a
  miss. Beside each, the range of the model taken as known
  (``uncertainty=None``) is printed, not asserted;
- the median time to the next failure of a system at 100, and the mean
  time to it, by the Wald and the likelihood-ratio bounds (two-sided
  90%): 4 coverages. The truths are :math:`20 ((100/20)^{1.3} + \\log
  2)^{1/1.3} - 100` and scipy's quadrature of the survival function of
  the time to it.

A replicate whose fit or bound fails counts as a miss. The seeds, the
design, the replicates and the tolerances (the suite's: 3 Monte Carlo
standard errors plus a slack of 0.01) were fixed before any run.

The first full run (25 December 2026; 4.5 minutes on four workers): the
ranges with the fit held 0.908 to 0.928, those of the model taken as
known 0.564 to 0.849 (the further ahead, the less); the bounds on the
time to the next failure 0.895 to 0.900.
"""

import os
import warnings

import numpy as np
from scipy.integrate import quad

import surpyval
from surpyval.recurrent import CrowAMSAA
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    check_rate,
    process_pool,
    simulate_nhpp,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/forecasting.py",
    "surpyval/recurrent/parametric/",
)

#: The bounds whose coverage the study checks (the forecast's ranges are
#: prediction intervals of a count, not bounds of the registry)
COVERS = tuple(
    covers(
        "test_next_failure_and_forecast_coverage",
        "CrowAMSAA",
        ("next_failure_qf_cb", "next_failure_mean_cb"),
        method,
        "the median time to the next failure, and the mean, of one system "
        "at the end of its test",
    )
    for method in ("wald", "lr")
)

ALPHA, BETA, T_END, SYSTEMS = 20.0, 1.3, 100.0, 3
HORIZON = np.array([20.0, 40.0, 60.0, 80.0])
LEVEL = 0.1
REPS = smoke_reps(1000)
SEED = 1306
WORKERS = min(os.cpu_count() or 1, 4)


def _cif(t):
    return (np.asarray(t, dtype=float) / ALPHA) ** BETA


def _inv_cif(n):
    return ALPHA * np.asarray(n, dtype=float) ** (1.0 / BETA)


#: The truths of the next failure from T
MEDIAN = float(_inv_cif(_cif(T_END) + np.log(2.0)) - T_END)
MEAN = quad(lambda x: np.exp(-(_cif(T_END + x) - _cif(T_END))), 0, np.inf)[0]


def _one(r):
    rng = np.random.default_rng([SEED, r])
    x, i, c = simulate_nhpp(rng, _cif, _inv_cif, SYSTEMS, T_END)
    ahead = _cif(T_END + HORIZON) - _cif(T_END)
    period = rng.poisson(
        np.diff(ahead, prepend=0.0), size=(SYSTEMS, HORIZON.size)
    ).sum(axis=0)
    future = np.concatenate([np.cumsum(period), period])
    out = {
        "future": future,
        "fit": np.full((2 * HORIZON.size, 2), np.nan),
        "known": np.full((2 * HORIZON.size, 2), np.nan),
        "next": np.full((4, 2), np.nan),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = CrowAMSAA.fit(x, i, c=c)
        except ValueError:
            return out
        for key, how in (("fit", {}), ("known", {"uncertainty": None})):
            # (the default carries the fit's uncertainty)
            f = surpyval.forecast(
                model, horizon=HORIZON, alpha_ci=LEVEL, **how
            )
            if key == "fit" and f.uncertainty != "fit":
                continue
            out[key][:, 0] = np.concatenate([f.lower, f.period_lower])
            out[key][:, 1] = np.concatenate([f.upper, f.period_upper])
        for k, method in enumerate(("wald", "lr")):
            try:
                out["next"][k] = model.next_failure_qf_cb(
                    0.5, age=[T_END], alpha_ci=LEVEL, method=method
                )[0]
                out["next"][2 + k] = model.next_failure_mean_cb(
                    age=[T_END], alpha_ci=LEVEL, method=method
                )[0]
            except ValueError:
                pass
    return out


def test_next_failure_and_forecast_coverage():
    with process_pool(max_workers=WORKERS) as pool:
        out = list(pool.map(_one, range(REPS)))
    future = np.array([o["future"] for o in out], dtype=float)
    fit = np.array([o["fit"] for o in out])
    known = np.array([o["known"] for o in out])
    nxt = np.array([o["next"] for o in out])
    names = [f"to {h:g}" for h in HORIZON] + [
        f"in ({a:g}, {b:g}]" for a, b in zip(np.r_[0.0, HORIZON], HORIZON)
    ]
    for j, name in enumerate(names):
        hits = np.sum(
            (fit[:, j, 0] <= future[:, j]) & (future[:, j] <= fit[:, j, 1])
        )
        rate = check_rate(
            hits,
            REPS,
            1 - LEVEL,
            f"forecast uncertainty='fit', fleet failures {name} after T",
            side="lower",
        )
        plain = np.mean(
            (known[:, j, 0] <= future[:, j]) & (future[:, j] <= known[:, j, 1])
        )
        print(
            f"  (the model taken as known: {plain:.4f}; with the fit "
            f"{rate:.4f}; target 0.90, not asserted)"
        )
    for k, (what, truth) in enumerate(
        (
            ("next_failure_qf_cb(0.5) wald", MEDIAN),
            ("next_failure_qf_cb(0.5) lr", MEDIAN),
            ("next_failure_mean_cb wald", MEAN),
            ("next_failure_mean_cb lr", MEAN),
        )
    ):
        check_coverage(nxt[:, k, 0], nxt[:, k, 1], truth, 1 - LEVEL, what)
