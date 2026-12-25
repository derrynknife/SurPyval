"""Coverage of the bounds of ``SplineNHPP`` (``cif_cb``, ``iif_cb`` and
``param_cb``), Wald and likelihood ratio.

Two designs, each a process that the model holds, so that a miss is the
bound's and not the spline's:

- the power law of ``test_coverage_recurrent.py`` (10 systems to T = 50,
  alpha = 10, beta = 1.5, about 11 events a system) fitted with one interior
  knot, which the data place: whatever the knots, the true coefficients are
  ``(-beta log alpha, beta, 0)``;
- a spline that falls and rises again, on given knots (60 systems to T = 50,
  about 3 events a system).

A third, ``JointFrailty`` with ``baseline=SplineNHPP``: 100 systems to T = 50
from a spline that falls and rises again, on given knots, with a gamma frailty
(``theta`` = 0.5, ``alpha`` = 1) and a Weibull terminal event. The registry has
no case of it, so it is not among ``COVERS``. Slack 0.015.

A data set whose best spline falls, which the fit refuses, counts as a miss
at every time; how many there were is printed. Seeds and sizes were fixed
before the results were seen. Slack 0.01, and 0.015 for the likelihood
ratio's fewer replicates.
"""

import warnings

import numpy as np

from surpyval.recurrent import JointFrailty, SplineNHPP
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    simulate_nhpp,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/recurrent/joint_frailty.py",
    "surpyval/recurrent/parametric/",
    "surpyval/utils/splines.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_wald_bounds_of_a_power_law",
        "SplineNHPP",
        ("cif_cb:cif", "iif_cb:iif", "param_cb"),
        "wald",
    ),
    covers(
        "test_wald_bounds_of_a_bathtub",
        "SplineNHPP",
        ("cif_cb:cif", "iif_cb:iif", "param_cb"),
        "wald",
        "with two interior knots, given",
    ),
    covers(
        "test_likelihood_ratio_bounds_of_a_power_law",
        "SplineNHPP",
        ("cif_cb:cif", "iif_cb:iif"),
        "lr",
    ),
)

T_END = 50.0
TIMES = np.array([10.0, 25.0, 50.0])
ALPHA, BETA = 10.0, 1.5


def _power_law(rng):
    return simulate_nhpp(
        rng,
        lambda t: (t / ALPHA) ** BETA,
        lambda n: ALPHA * n ** (1 / BETA),
        10,
        T_END,
    )


def _wald(fitter, draw, rng, reps, truth, label):
    """The coverage of the Wald bounds over ``reps`` data sets; ``truth``
    has the true ``cif``, ``iif`` and coefficients."""
    cif, iif, gamma = truth
    bounds = {
        "cif_cb": np.full((reps, TIMES.size, 2), np.nan),
        "iif_cb": np.full((reps, TIMES.size, 2), np.nan),
        "param_cb": np.full((reps, len(gamma), 2), np.nan),
    }
    refused = 0
    for r in range(reps):
        x, i, c = draw(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = fitter.fit(x, i, c=c)
            except ValueError as error:
                assert "fewer knots" in str(error)
                refused += 1
                continue
            bounds["cif_cb"][r] = model.cif_cb(TIMES)
            bounds["iif_cb"][r] = model.iif_cb(TIMES)
            bounds["param_cb"][r] = [
                np.ravel(model.param_cb(p)) for p in model.parameter_names
            ]
    print(f"{label}: {refused} of {reps} data sets refused, as falling")
    for (name, b), true in zip(bounds.items(), (cif, iif, gamma)):
        check_coverage(b[..., 0], b[..., 1], true, 0.95, f"{label} {name}")


def test_wald_bounds_of_a_power_law():
    _wald(
        SplineNHPP(knots=1),
        _power_law,
        np.random.default_rng(405),
        smoke_reps(1000),
        (
            (TIMES / ALPHA) ** BETA,
            BETA / ALPHA * (TIMES / ALPHA) ** (BETA - 1),
            np.array([-BETA * np.log(ALPHA), BETA, 0.0]),
        ),
        "SplineNHPP power law",
    )


def test_wald_bounds_of_a_bathtub():
    gamma = np.array([-0.7, 0.5, 0.2, -0.25])
    fitter = SplineNHPP(np.log([2.0, 8.0, 20.0, 60.0]))
    true = fitter.from_params(gamma)

    def draw(rng):
        return simulate_nhpp(
            rng,
            lambda t: float(true.cif(t)),
            lambda n: fitter.inv_cif(n, *gamma),
            60,
            T_END,
        )

    _wald(
        fitter,
        draw,
        np.random.default_rng(406),
        smoke_reps(1000),
        (true.cif(TIMES), true.iif(TIMES), gamma),
        "SplineNHPP bathtub",
    )


def test_likelihood_ratio_bounds_of_a_power_law():
    rng = np.random.default_rng(407)
    reps = smoke_reps(400)
    fitter = SplineNHPP(knots=1)
    got = {
        name: np.full((reps, TIMES.size, 2), np.nan)
        for name in ("cif_cb", "iif_cb")
    }
    for r in range(reps):
        x, i, c = _power_law(rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = fitter.fit(x, i, c=c)
            except ValueError as error:
                assert "fewer knots" in str(error)
                continue
            for name, b in got.items():
                b[r] = getattr(model, name)(TIMES, method="lr")
    for (name, b), true in zip(
        got.items(),
        (
            (TIMES / ALPHA) ** BETA,
            BETA / ALPHA * (TIMES / ALPHA) ** (BETA - 1),
        ),
    ):
        check_coverage(
            b[..., 0],
            b[..., 1],
            true,
            0.95,
            f"SplineNHPP power law {name}[lr]",
            slack=0.015,
        )


def test_wald_bounds_of_a_joint_frailty_model():
    knots = SplineNHPP(np.log([2.0, 8.0, 20.0, 60.0]))
    truth = JointFrailty.from_params(
        [-0.4, 0.5, 0.2, -0.25], (60.0, 1.5), 0.5, 1.0, baseline=knots
    )
    rng = np.random.default_rng(408)
    reps = smoke_reps(300)
    got = {
        "mcf_cb": np.full((reps, TIMES.size, 2), np.nan),
        "param_cb": np.full((reps, 8, 2), np.nan),
    }
    edge = refused = 0
    for r in range(reps):
        rows = truth.random(100, end=T_END, random_state=rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = JointFrailty.fit(**rows, baseline=knots)
            except ValueError as error:
                assert "fewer knots" in str(error)
                refused += 1
                continue
            edge += model.theta == 0
            got["mcf_cb"][r] = model.mcf_cb(TIMES)
            got["param_cb"][r] = [
                np.ravel(model.param_cb(p)) for p in model.parameter_names
            ]
    print(f"joint frailty, spline: {refused} refused, theta = 0 in {edge}")
    for (name, b), true in zip(
        got.items(), (truth.mcf(TIMES), np.asarray(truth.params))
    ):
        check_coverage(
            b[..., 0],
            b[..., 1],
            true,
            0.95,
            f"JointFrailty spline {name}",
            slack=0.015,
        )
