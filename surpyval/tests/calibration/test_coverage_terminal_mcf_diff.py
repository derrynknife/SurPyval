"""The size of ``mcf_diff``'s tests of two ``TerminalMCF`` with few units:
the permutation reference (the default), the t reference (``method="t"``)
and the chi-squared one (``method="chi2"``).

Data, from the definition. Unit by unit a frailty ``u``, gamma with mean 1
and variance 0.5; events while it lives at the rate 0.4 ``u``; a terminal
event at the hazard ``u h``, so that the units with more events end sooner.
``h`` is set so that a share ``p`` of units has the terminal event by time
10: ``(1 + 0.5 h 10)^(-2) = 1 - p``. The groups are 5, 10 or 20 units each.

* Cells 0 to 8, checked: every unit watched to 10, ``p`` 0, 0.3 or 0.6, the
  same in both groups. The units are exchangeable between the groups, which
  is what the permutation test assumes.
* Cells 9 to 11, reported: the means are the same function, ``0.5 t``, and
  the terminal hazards are not (0.05 and 0.4;
  ``tests/recurrent/_ghosh_lin_sims.py``), so that the hypothesis holds and
  the units are not exchangeable.
* Cells 12 to 14, reported: ``p = 0.3`` in both groups, group a's units
  watched to a uniform time in (5, 10) and group b's to 10: again the
  hypothesis holds and the units are not exchangeable.

Data set ``r`` of cell ``k`` from the seed ``[2026122502, k, r]``, 2000 data
sets a cell, the random arrangements of the permutation test (999, where
there are more than 10,000) drawn from the same generator after the data.

The rule: in cells 0 to 8, for both weights, the 5% permutation test rejects
at most 5% of the time, within 3 Monte Carlo standard errors (0.0646 at
2000; no other slack, as the test is exact there). Every other rate is
printed and not asserted; one over 7.5% in cells 9 to 14 is to be said in
``mcf_diff``'s docstring.

The design, the seeds and the rule were written before the permutation test
of two ``TerminalMCF`` was, and so before any run (25 December 2026). The
first run (the same day, 7 minutes on four workers) passed. By weight and
cell, the permutation test rejected 2.55% to 5.4% in cells 0 to 8 and 4.2%
to 5.5% in cells 9 to 14; the t test 2.65% to 4.6% and 2.75% to 5.0%; the
chi-squared test with 5, 10 and 20 units 10.85% to 12.85%, 7.15% to 8.05%
and 5.05% to 6.0% in cells 0 to 8, and 11.45% to 14.45%, 8.25% to 9.45% and
5.85% to 7.4% in cells 9 to 14.
"""

import os
import warnings

import numpy as np
import pytest

from surpyval.recurrent import TerminalMCF, mcf_diff
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.calibration._montecarlo import (
    check_rate,
    process_pool,
    smoke_reps,
)
from surpyval.tests.recurrent import _ghosh_lin_sims as sims

#: mcf_diff is a function of two fits, which the conformance registry
#: leaves out of its bounds
COVERS = no_registered_bound(
    "the size of mcf_diff's tests of two TerminalMCF, a function of two "
    "fits and no model's own bound"
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = ("surpyval/recurrent/nonparametric/",)

SEED = 2026122502
RATE, THETA, END = 0.4, 0.5, 10.0
LEVEL = 0.05
WORKERS = min(os.cpu_count() or 1, 4)
METHODS = ("permutation", "t", "chi2")
WEIGHTS = ("constant", "linear")

EXCHANGEABLE = [
    dict(kind="same", n=n, p=p) for n in (5, 10, 20) for p in (0.0, 0.3, 0.6)
]
NOT_EXCHANGEABLE = [
    dict(kind=kind, n=n, p=0.3)
    for kind in ("hazards", "watch")
    for n in (5, 10, 20)
]
CELLS = EXCHANGEABLE + NOT_EXCHANGEABLE


def _group(rng, n, p, stop):
    """``TerminalMCF.fit``'s arrays for ``n`` units watched to ``stop``."""
    h = ((1 - p) ** (-THETA) - 1) / (THETA * END)
    u = rng.gamma(1 / THETA, THETA, n)
    wait = rng.exponential(size=n)
    death = wait / (u * h) if h > 0 else np.full(n, np.inf)
    end = np.minimum(death, stop)
    counts = rng.poisson(RATE * u * end)
    unit = np.repeat(np.arange(n), counts)
    return {
        "x": np.r_[rng.uniform(size=unit.size) * end[unit], end],
        "i": np.r_[unit, np.arange(n)],
        "c": np.r_[np.zeros(unit.size, int), np.ones(n, int)],
        "terminal": np.r_[np.zeros(unit.size, int), death <= stop].astype(int),
    }


def _data(rng, cell):
    n = cell["n"]
    if cell["kind"] == "hazards":
        groups = [
            sims.draw(rng, np.zeros((n, 1)), beta=[0.0], h=np.full(n, h))
            for h in (0.05, 0.4)
        ]
        for d in groups:
            del d["Z"]
        return groups
    ends_a = (
        rng.uniform(5, END, n) if cell["kind"] == "watch" else np.full(n, END)
    )
    return [
        _group(rng, n, cell["p"], ends_a),
        _group(rng, n, cell["p"], np.full(n, END)),
    ]


def _one(args):
    k, r = args
    rng = np.random.default_rng([SEED, k, r])
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [TerminalMCF.fit(**d) for d in _data(rng, CELLS[k])]
        for method in METHODS:
            got = mcf_diff(*fits, method=method, random_state=rng)
            out[method] = [got.tests[w]["p_value"] for w in WEIGHTS]
    return out


@pytest.mark.parametrize("k", range(len(CELLS)))
def test_the_size_of_mcf_diff_s_tests_of_two_terminal_mcf(k):
    reps, cell = smoke_reps(2000), CELLS[k]
    with process_pool(max_workers=WORKERS) as pool:
        out = list(pool.map(_one, [(k, r) for r in range(reps)]))
    name = "{} units a group, {}".format(
        cell["n"],
        {
            "same": "{:g} with the terminal event".format(cell["p"]),
            "hazards": "terminal hazards 0.05 and 0.4",
            "watch": "group a watched for less, 0.3 with the terminal event",
        }[cell["kind"]],
    )
    # (no answer, a nan p-value, is no rejection)
    p = {m: np.array([o[m] for o in out], dtype=float) for m in METHODS}
    for j, weight in enumerate(WEIGHTS):
        rejected = {m: int(np.sum(p[m][:, j] <= LEVEL)) for m in METHODS}
        print(
            "mcf_diff of two TerminalMCF, size at 5%, {} weight, {}: {}; no "
            "p-value in {} data sets".format(
                weight,
                name,
                ", ".join(f"{m} {rejected[m] / reps:.4f}" for m in METHODS),
                {m: int(np.isnan(p[m][:, j]).sum()) for m in METHODS},
            )
        )
        if k < len(EXCHANGEABLE):
            check_rate(
                rejected["permutation"],
                reps,
                LEVEL,
                f"mcf_diff of two TerminalMCF, permutation reference, "
                f"{weight} weight, {name}",
                slack=0.0,
                side="upper",
            )
