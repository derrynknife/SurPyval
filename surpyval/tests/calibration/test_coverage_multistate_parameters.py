"""Coverage of ``param_cb`` of the parametric multi-state models: the
bounds on one transition's parameter.

The truths are the parameters the paths are simulated from (not with the
package):

- Spells: 100 units, all healthy at 0, that fall ill at a Weibull (scale
  10, shape 1.5) or die at a Weibull (15, 1.2), whichever is first, the
  ill dying a further Weibull (5, 1) later; watched to a uniform (5, 20).
  On the reset clock, the four parameters of the two moves an illness has.
- Spells with a covariate: the same units, the hazard of falling ill, and
  of dying, multiplied by ``exp(0.7 z)`` for a binary ``z``: the two
  coefficients.
- Visits: 100 units seen at 0, 1, ..., 6, falling ill at a rate of 0.25,
  dying healthy at 0.08 and dying ill at 0.3 a year: the first and the
  last rate.
- Visits with a covariate: the same, the rate of falling ill multiplied by
  ``exp(0.7 z)``, that of dying unchanged: the first move's coefficient.

Checked at 90%: the Wald and likelihood-ratio bounds over 400 replicates of
the spells, and over 150 of the visits; the bootstrap (199) of the spells'
parameters over the first 150.

The seeds, replicates, sizes and tolerances (the suite's) were fixed before
any run of this file.
"""

import warnings

import numpy as np

from surpyval import Exponential, ExponentialPH, Weibull, WeibullPH
from surpyval.multistate import (
    ParametricMultiState,
    ParametricMultiStateRegression,
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    TransitionMatrix,
)
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._functions import (
    check_lines,
    replicates,
    with_truth,
)
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks (.github/calibration_plan.py).
MODULES = (
    "surpyval/multistate/",
    "surpyval/univariate/parametric/",
    "surpyval/univariate/regression/",
)
#: The bounds this study covers (_covers.py).
COVERS = tuple(
    covers(test, cases, "param_cb", method)
    for test, cases, methods in (
        (
            "test_spells",
            (
                "ParametricMultiState[reset]",
                "ParametricMultiStateRegression[reset]",
            ),
            ("wald", "lr"),
        ),
        (
            "test_visits",
            (
                "ParametricPanelMultiState",
                "ParametricPanelMultiStateRegression",
            ),
            ("wald", "lr"),
        ),
        (
            "test_by_the_bootstrap",
            (
                "ParametricMultiState[reset]",
                "ParametricMultiStateRegression[reset]",
            ),
            ("bootstrap",),
        ),
    )
    for method in methods
)

REPS = smoke_reps(400)
REPS_VISITS = smoke_reps(150, smoke=8)
REPS_BOOT = smoke_reps(150, smoke=8)
SEED = 160208
N = 100
TM = TransitionMatrix(
    [("healthy", "ill"), ("healthy", "dead"), ("ill", "dead")],
    states=["healthy", "ill", "dead"],
)
SPELLS = {
    "healthy -> ill: alpha": 10.0,
    "healthy -> ill: beta": 1.5,
    "ill -> dead: alpha": 5.0,
    "ill -> dead: beta": 1.0,
}
EFFECTS = {"healthy -> ill: z0": 0.7, "healthy -> dead: z0": 0.7}
VISITS = {
    "healthy -> ill: failure_rate": 0.25,
    "ill -> dead: failure_rate": 0.3,
}
EFFECT = {"healthy -> ill: z0": 0.7}


def _spells(r, effect):
    """One sample's rows (``x``, ``Z``, ``e``, ``state``, ``tl``, ``i``)."""
    rng = np.random.default_rng([SEED, 1 + bool(effect), r])
    z = np.arange(N) % 2
    ratio = np.exp(effect * z)
    ill = 10 * (rng.exponential(size=N) / ratio) ** (1 / 1.5)
    dead = 15 * (rng.exponential(size=N) / ratio) ** (1 / 1.2)
    after = 5 * rng.exponential(size=N)
    end = rng.uniform(5, 20, N)
    rows = []
    for k in range(N):
        first = min(ill[k], dead[k])
        if first >= end[k]:
            rows.append((end[k], z[k], None, "healthy", 0.0, k))
        elif dead[k] < ill[k]:
            rows.append((first, z[k], "dead", "healthy", 0.0, k))
        else:
            rows.append((first, z[k], "ill", "healthy", 0.0, k))
            last = first + after[k]
            if last < end[k]:
                rows.append((last, z[k], "dead", "ill", first, k))
            else:
                rows.append((end[k], z[k], None, "ill", first, k))
    x, Z, e, state, tl, i = zip(*rows)
    return x, np.array(Z, float)[:, None], e, state, tl, i


def _visits(r, effect):
    """One sample's visits (``x``, ``Z``, ``s``, ``i``)."""
    rng = np.random.default_rng([SEED, 3 + bool(effect), r])
    rows = []
    for k in range(N):
        z = k % 2
        ill = rng.exponential(1 / (0.25 * np.exp(effect * z)))
        dead = rng.exponential(1 / 0.08)
        if ill < dead:
            dead = ill + rng.exponential(1 / 0.3)
        for visit in range(7):
            state = (
                "dead"
                if visit >= dead
                else "ill" if visit >= ill else "healthy"
            )
            rows.append((float(visit), float(z), state, k))
            if state == "dead":
                break
    x, Z, s, i = zip(*rows)
    return np.array(x), np.array(Z)[:, None], np.array(s, dtype=object), i


def _fits_to_spells(r):
    how = {"transitions": TM, "clock": "reset"}
    x, _, e, state, tl, i = _spells(r, 0.0)
    plain = ParametricMultiState.fit(
        x, e, state, tl=tl, i=i, dist=Weibull, **how
    )
    x, Z, e, state, tl, i = _spells(r, 0.7)
    with_z = ParametricMultiStateRegression.fit(
        x, Z, e, state, tl=tl, i=i, model=WeibullPH, **how
    )
    return (plain, SPELLS), (with_z, EFFECTS)


def _fits_to_visits(r):
    x, _, s, i = _visits(r, 0.0)
    plain = ParametricPanelMultiState.fit(
        x, s, i, transitions=TM, dist=Exponential
    )
    x, Z, s, i = _visits(r, 0.7)
    with_z = ParametricPanelMultiStateRegression.fit(
        x, Z, s, i, transitions=TM, model=ExponentialPH
    )
    return (plain, VISITS), (with_z, EFFECT)


def _bounds(fits, kinds, **kw):
    """The bounds of every parameter asked, a kind at a time."""
    return np.vstack(
        [
            model.param_cb(name, alpha_ci=0.1, method=kind, **kw)
            for kind in kinds
            for model, names in fits
            for name in names
        ]
    )


def _of_spells(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _bounds(_fits_to_spells(r), ("wald", "lr"))


def _of_visits(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _bounds(_fits_to_visits(r), ("wald", "lr"))


def _boot(r):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _bounds(
            _fits_to_spells(r), ("bootstrap",), n_boot=199, random_state=r
        )


def _check(out, asked, kinds):
    labels = [
        f"{what} {kind} {name}"
        for kind in kinds
        for what, names in asked.items()
        for name in names
    ]
    truth = [
        v for _ in kinds for names in asked.values() for v in names.values()
    ]
    check_lines(with_truth(out, truth), labels, 0.9)


def test_spells():
    out = replicates(_of_spells, list(range(REPS)))
    _check(out, {"spells": SPELLS, "spells with z": EFFECTS}, ("Wald", "LR"))


def test_visits():
    out = replicates(_of_visits, list(range(REPS_VISITS)))
    _check(out, {"visits": VISITS, "visits with z": EFFECT}, ("Wald", "LR"))


def test_by_the_bootstrap():
    out = replicates(_boot, list(range(REPS_BOOT)))
    _check(out, {"spells": SPELLS, "spells with z": EFFECTS}, ("bootstrap",))
