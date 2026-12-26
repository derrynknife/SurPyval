"""Coverage of the robust bounds on the semi-parametric recurrent-event
regressions' curves (``RecurrentCoxModel.cif_cb``).

Two truths, each with a binary covariate ``z`` (probability 0.5) and each
unit followed to a uniform time on (4, 8), independent of its events:

* ``mean``: each unit has a gamma frailty ``f`` (mean 1, variance 0.5)
  and its events are a Poisson process with mean function ``f exp(0.5 z)
  Lambda0(t)``, ``Lambda0(t) = 0.2 t^1.5``. Given ``z`` the events are a
  mixed Poisson process, so the Andersen-Gill model is wrong as an
  intensity model and right as a mean model (Lin, Wei, Yang and Ying
  2000): ``E[N(t) | z] = exp(0.5 z) Lambda0(t)``, which its robust bounds
  are for. Checked: ``AndersenGill`` (Efron's ties, the default) at t = 2,
  4 and 6 for z = 0 and 1, on the log and plain scales. The model-based
  bounds (``model.cox.cb(..., on="Hf")``, which take the events as
  independent) are printed beside them for the record, not checked: they
  are expected to fall short.
* ``renewal``: no frailty; the gaps between a unit's events are
  independent with cumulative hazard ``0.25 g^1.3 exp(0.5 z)``, so the
  gap-time Prentice-Williams-Peterson model holds with the same baseline
  for every event number. Checked: ``PrenticeWilliamsPeterson(...,
  time_scale="gap", max_events=3)`` for event numbers 1 and 2 at gaps
  1, 2 and 3 for z = 1, on the log scale.

``n = 150`` units, 400 replicates, 95% two-sided bounds, the seed
20261130 and the slack 0.01 (the suite's rule) fixed before any run.
"""

import os
import warnings

import numpy as np

from surpyval.recurrent import AndersenGill, PrenticeWilliamsPeterson
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    process_pool,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/recurrent/regression/",)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_andersen_gill_robust_bounds_cover_the_mean_function",
        "AndersenGill",
        "cif_cb:cif",
        "wald",
    ),
    covers(
        "test_gap_time_robust_bounds_cover_each_event_numbers_curve",
        "PrenticeWilliamsPeterson[gap]",
        "cif_cb:cif",
        "wald",
    ),
)

N = 150
REPS = smoke_reps(400)
SEED = 20261130
BETA = 0.5
TIMES = np.array([2.0, 4.0, 6.0])
GAPS = np.array([1.0, 2.0, 3.0])


def _lambda0(t):
    return 0.2 * np.asarray(t, dtype=float) ** 1.5


def _gap_H(g):
    return 0.25 * np.asarray(g, dtype=float) ** 1.3


def _sample(r, truth):
    rng = np.random.default_rng([SEED, r, truth == "renewal"])
    x, i, c, z = [], [], [], []
    for k in range(N):
        zk = float(rng.random() < 0.5)
        end = rng.uniform(4.0, 8.0)
        risk = np.exp(BETA * zk)
        if truth == "mean":
            f = rng.gamma(2.0, 0.5)
            count = rng.poisson(f * risk * _lambda0(end))
            # Given the count, the times are iid, cdf Lambda0 / Lambda0(end)
            u = np.sort(rng.random(count))
            events = end * u ** (1 / 1.5)
        else:
            events, t = [], 0.0
            while True:
                e = rng.exponential() / risk
                t += (e / 0.25) ** (1 / 1.3)
                if t >= end:
                    break
                events.append(t)
            events = np.array(events)
        x += list(events) + [end]
        c += [0] * len(events) + [1]
        i += [k] * (len(events) + 1)
        z += [zk] * (len(events) + 1)
    return np.array(x), np.array(z)[:, None], np.array(i), np.array(c)


def _mean_bounds(r):
    x, Z, i, c = _sample(r, "mean")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = AndersenGill.fit(x, Z, i=i, c=c)
    out = []
    for z in (0.0, 1.0):
        out.append(model.cif_cb(TIMES, [z], bound_type="log"))
        out.append(model.cif_cb(TIMES, [z], bound_type="plain"))
        out.append(model.cox.cb(TIMES, [z], on="Hf", bound_type="log-log"))
    return np.array(out)  # (6, times, 2)


def _renewal_bounds(r):
    x, Z, i, c = _sample(r, "renewal")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PrenticeWilliamsPeterson.fit(
            x, Z, i=i, c=c, time_scale="gap", max_events=3
        )
    return np.array(
        [model.cif_cb(GAPS, [1.0], stratum=k) for k in (1, 2)]
    )  # (2, gaps, 2)


def _run(fn):
    with process_pool(max_workers=min(os.cpu_count() or 1, 4)) as pool:
        return np.array(list(pool.map(fn, range(REPS))))


def test_andersen_gill_robust_bounds_cover_the_mean_function():
    out = _run(_mean_bounds)
    for row, (z, scale) in enumerate(
        (z, s) for z in (0.0, 1.0) for s in ("log", "plain", "naive")
    ):
        truth = np.exp(BETA * z) * _lambda0(TIMES)
        label = f"AndersenGill cif_cb[{scale}], z = {z:g}, t = 2, 4, 6"
        if scale == "naive":
            cover = np.mean(
                (out[:, row, :, 0] <= truth) & (truth <= out[:, row, :, 1]),
                axis=0,
            )
            print(f"{label} (model-based, not checked): {cover}")
            continue
        check_coverage(
            out[:, row, :, 0], out[:, row, :, 1], truth, 0.95, label
        )


def test_gap_time_robust_bounds_cover_each_event_numbers_curve():
    out = _run(_renewal_bounds)
    truth = np.exp(BETA) * _gap_H(GAPS)
    for row, k in enumerate((1, 2)):
        check_coverage(
            out[:, row, :, 0],
            out[:, row, :, 1],
            truth,
            0.95,
            f"PrenticeWilliamsPeterson[gap] cif_cb, event {k}, z = 1, "
            "g = 1, 2, 3",
        )
