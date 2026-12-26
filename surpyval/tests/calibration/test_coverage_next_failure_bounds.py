"""Coverage of the bounds on the time to the next failure: of a software
system under the Littlewood-Verrall model (``next_failure_sf_cb``,
``next_failure_qf_cb``, ``current_rate_cb``, ``mtbf_cb``), and of a system
that each repair leaves partly renewed (``GeneralizedRenewal``:
``next_failure_sf_cb``, ``next_failure_qf_cb``).

Littlewood-Verrall: 40 gaps, the ``j``-th exponential with a rate drawn from
a gamma of shape 3 and rate ``10 + 2 j``, so that the next one is Pareto:
``(1 + x / 92)^-3``. Its likelihood has no finite maximum for some samples,
which the fit refuses: those are counted and left out (the coverage is that
of a bound that was given). The mean is bounded where the fit's exists
(``alpha`` above 1).

The repaired system: 6 items on a Weibull lifetime (scale 10, shape 2),
each repair restoring all but 0.3 of the last gap's age (Kijima I), watched
for 50. The truth is the chance that the first item, given its history,
runs a further 3, and its median time to the next failure, which differ
from replicate to replicate. The data are simulated from the definitions,
not with the package.

Checked at 90%: the likelihood-ratio and Wald bounds, over 500 replicates
of the first and 300 of the second; the parametric bootstrap (199) of the
Littlewood-Verrall chance over the first 150.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.
"""

import warnings

import numpy as np

from surpyval.recurrent import GeneralizedRenewal, LittlewoodVerrall
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/_function_bounds.py",
    "surpyval/_likelihood_ratio/",
    "surpyval/recurrent/renewal/",
    "surpyval/recurrent/software/",
)
_NEXT = ("next_failure_sf_cb", "next_failure_qf_cb", "current_rate_cb")
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            "test_littlewood_verrall",
            "LittlewoodVerrall",
            (*_NEXT, "mtbf_cb"),
            method,
        )
        for method in ("lr", "wald")
    ),
    covers(
        "test_littlewood_verrall_by_simulation",
        "LittlewoodVerrall",
        "next_failure_sf_cb",
        "parametric_bootstrap",
    ),
    *(
        covers(
            "test_a_repaired_system", "GeneralizedRenewal", _NEXT[:2], method
        )
        for method in ("lr", "wald")
    ),
)

REPS = smoke_reps(500)
REPS_RENEWAL = smoke_reps(300)
REPS_BOOT = smoke_reps(150, smoke=8)
SEED = 160203
GAPS, ALPHA = 40, 3.0
LAST = 10.0 + 2.0 * (GAPS + 1)
TRUTH = [
    (1 + 20 / LAST) ** -ALPHA,
    LAST * (2 ** (1 / ALPHA) - 1),
    ALPHA / LAST,
    LAST / (ALPHA - 1),
]
KEPT = 0.3


def _gaps(r):
    rng = np.random.default_rng([SEED, 1, r])
    psi = 10.0 + 2.0 * np.arange(1, GAPS + 1)
    return rng.exponential(size=GAPS) / rng.gamma(ALPHA, 1 / psi)


def _software(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = LittlewoodVerrall.fit(_gaps(r), gaps=True)
        except ValueError:
            return None
        rows = []
        for method in ("lr", "wald"):
            how = {"alpha_ci": 0.1, "method": method}
            rows += [
                model.next_failure_sf_cb(20.0, **how),
                model.next_failure_qf_cb(0.5, **how),
                model.current_rate_cb(**how),
                (
                    model.mtbf_cb(**how)
                    if model.alpha > 1
                    else np.full(2, np.nan)
                ),
            ]
    return np.vstack(rows)


def _simulated(r):
    how = {"method": "parametric_bootstrap", "n_boot": 199, "random_state": r}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = LittlewoodVerrall.fit(_gaps(r), gaps=True)
        except ValueError:
            return None
        return np.vstack([model.next_failure_sf_cb(20.0, alpha_ci=0.1, **how)])


def _repaired(r):
    rng = np.random.default_rng([SEED, 2, r])
    x, i, c, first = [], [], [], 0.0
    for item in range(6):
        now = age = 0.0
        while True:
            gap = 10 * np.sqrt((age / 10) ** 2 + rng.exponential()) - age
            if now + gap > 50:
                break
            now, age = now + gap, age + KEPT * gap
            x, i, c = x + [now], i + [item], c + [0]
        x, i, c = x + [50.0], i + [item], c + [1]
        if item == 0:
            first = age + 50.0 - now
    ahead = np.exp((first / 10) ** 2 - ((first + 3) / 10) ** 2)
    half = 10 * np.sqrt((first / 10) ** 2 + np.log(2)) - first
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedRenewal.fit(x, i, c=c)
        for method in ("lr", "wald"):
            how = {"alpha_ci": 0.1, "method": method}
            rows += [
                [ahead, *model.next_failure_sf_cb(3.0, **how)[0]],
                [half, *model.next_failure_qf_cb(0.5, **how)[0]],
            ]
    return np.array(rows)


def _found(out, what):
    kept = [o for o in out if o is not None]
    print(
        f"{what}: no finite maximum in {len(out) - len(kept)} of "
        f"{len(out)} samples, left out"
    )
    return np.array(kept)


def test_littlewood_verrall():
    out = _found(replicates(_software, list(range(REPS))), "LV")
    names = ("sf at 20", "median", "rate now", "mean")
    for k, method in enumerate(("LR", "Wald")):
        labels = [f"LittlewoodVerrall {method} {n}" for n in names]
        rows = with_truth(out[:, 4 * k : 4 * k + 4], TRUTH)
        check_lines(rows[:, :3], labels[:3], 0.9)
        some = ~np.isnan(rows[:, 3]).any(axis=1)
        print(f"{labels[3]}: of the {some.sum()} fits that have a mean")
        check_lines(rows[some][:, 3:], labels[3:], 0.9)


def test_littlewood_verrall_by_simulation():
    out = _found(replicates(_simulated, list(range(REPS_BOOT))), "LV")
    label = "LittlewoodVerrall parametric bootstrap sf at 20"
    check_lines(with_truth(out, TRUTH[:1]), [label], 0.9)


def test_a_repaired_system():
    out = replicates(_repaired, list(range(REPS_RENEWAL)))
    labels = [
        f"GeneralizedRenewal {method} {n}"
        for method in ("LR", "Wald")
        for n in ("sf at 3 ahead", "median ahead")
    ]
    check_lines(out, labels, 0.9)
