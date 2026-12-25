"""Coverage of the parametric recurrent-event bounds (``cif_cb``,
``iif_cb``, ``param_cb``, and Crow's demonstrated-MTBF bounds,
``mtbf_cb(method="exact")``, #578), and of the cause-specific model's
bounds on the total over its causes (``total_cif_cb``, ``total_iif_cb``).

Data: 10 systems observed to T = 50 from a power-law (Crow-AMSAA) process
with alpha = 10 and beta = 1.5 (about 11 events a system), simulated
from the definition (``_montecarlo.simulate_nhpp``) rather than through the
package's own simulator, so a fault there cannot cancel one in the fit.
The log-linear (Cox-Lewis) process and two software reliability growth
models (Goel-Okumoto, Musa-Okumoto) are checked the same way, and
Duane's ``param_cb`` with times in hours, where its scale is about 3e-6. The
intervention test's interval of the rate ratio is checked at the end.

Slack 0.01.
"""

import warnings

import numpy as np
import pytest
from scipy import stats

from surpyval.recurrent import (
    CauseSpecificNHPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GoelOkumoto,
    MusaOkumoto,
    intervention_test,
)
from surpyval.recurrent.intervention import _exact_bound, _Strata
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    check_rate,
    simulate_intervention,
    simulate_nhpp,
    smoke_reps,
)

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/recurrent/competing_risks/parametric/",
    "surpyval/recurrent/intervention.py",
    "surpyval/recurrent/parametric/",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    *(
        covers(
            f"test_nhpp_cif_cb_and_param_cb[{name}]",
            name,
            ("cif_cb:cif", "iif_cb:iif", "param_cb"),
            "wald",
        )
        for name in ("CrowAMSAA", "CoxLewis", "GoelOkumoto", "MusaOkumoto")
    ),
    covers("test_duane_param_cb_in_hours", "Duane", "param_cb", "wald"),
    covers(
        "test_cause_specific_total_bounds",
        "CauseSpecificNHPP",
        ("total_cif_cb:total_cif", "total_iif_cb:total_iif"),
        "wald",
    ),
    covers(
        "test_578_crow_demonstrated_mtbf_bounds",
        "CrowAMSAA",
        "mtbf_cb:mtbf",
        "exact",
        "the two one-sided bounds",
    ),
)

SYSTEMS = 10
T_END = 50.0


# fitter, true params, the true cif and its inverse, seed
PROCESSES = {
    "CrowAMSAA": (
        CrowAMSAA,
        [10.0, 1.5],
        lambda t: (t / 10.0) ** 1.5,
        lambda n: 10.0 * n ** (1 / 1.5),
        401,
    ),
    # Cox-Lewis: iif = exp(alpha + beta t), cif = (e^{alpha + beta t}
    # - e^alpha) / beta.
    "CoxLewis": (
        CoxLewis,
        [-1.0, 0.02],
        lambda t: (np.exp(-1.0 + 0.02 * t) - np.exp(-1.0)) / 0.02,
        lambda n: (np.log(0.02 * n + np.exp(-1.0)) + 1.0) / 0.02,
        402,
    ),
    # The software reliability growth models: 12 faults a system, about
    # 11 found by T = 50 (Goel-Okumoto), and a logarithmic Poisson
    # process with about 14 failures a system.
    "GoelOkumoto": (
        GoelOkumoto,
        [12.0, 0.05],
        lambda t: -12.0 * np.expm1(-0.05 * t),
        lambda n: -np.log1p(-n / 12.0) / 0.05,
        403,
    ),
    "MusaOkumoto": (
        MusaOkumoto,
        [1.0, 0.15],
        lambda t: np.log1p(0.15 * t) / 0.15,
        lambda n: np.expm1(0.15 * n) / 0.15,
        404,
    ),
}


@pytest.mark.parametrize("name", sorted(PROCESSES))
def test_nhpp_cif_cb_and_param_cb(name):
    fitter, params, cif, inv_cif, seed = PROCESSES[name]
    rng = np.random.default_rng(seed)
    t_eval = np.array([10.0, 25.0, 50.0])
    truth = cif(t_eval)
    reps = smoke_reps(1000)
    true_iif = fitter.from_params(params).iif(t_eval)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    ilo, ihi = np.empty((reps, 3)), np.empty((reps, 3))
    plo, phi = np.empty((reps, 2)), np.empty((reps, 2))
    for r in range(reps):
        x, i, c = simulate_nhpp(rng, cif, inv_cif, SYSTEMS, T_END)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(x, i, c=c)
            b = model.cif_cb(t_eval)
            lo[r], hi[r] = b[:, 0], b[:, 1]
            b = model.iif_cb(t_eval)
            ilo[r], ihi[r] = b[:, 0], b[:, 1]
            for j, p in enumerate(model.parameter_names):
                plo[r, j], phi[r, j] = model.param_cb(p)
    check_coverage(lo, hi, truth, 0.95, name + " cif_cb")
    check_coverage(ilo, ihi, true_iif, 0.95, name + " iif_cb")
    check_coverage(plo, phi, np.asarray(params), 0.95, name + " param_cb")


def test_duane_param_cb_in_hours():
    # Duane's interval on its shape where its scale is tiny: 12 systems
    # observed to 15,000 hours from a power law with eta = 3000 h and shape
    # 1.6 (about 13 events a system), so b = 3000 ** -1.6, about 2.8e-6.
    # A finite-difference step that ignores the size of b gave the shape a
    # standard error about five times too small here, or none at all.
    eta, beta, t_end = 3000.0, 1.6, 15_000.0
    rng = np.random.default_rng(403)
    reps = smoke_reps(1000)
    lo, hi = np.empty((reps, 2)), np.empty((reps, 2))
    for r in range(reps):
        x, i, c = simulate_nhpp(
            rng,
            lambda t: (t / eta) ** beta,
            lambda n: eta * n ** (1 / beta),
            12,
            t_end,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = Duane.fit(x, i, c=c)
            for j, p in enumerate(model.parameter_names):
                lo[r, j], hi[r, j] = model.param_cb(p)
    check_coverage(
        lo, hi, np.array([beta, eta**-beta]), 0.95, "Duane param_cb (hours)"
    )


def test_cause_specific_total_bounds():
    # Two independent power-law modes on each of the 10 systems: a rising
    # one (alpha = 10, beta = 1.5, about 11 events a system) and a falling
    # one (alpha = 8, beta = 0.7, about 3.6). The total's bounds add the
    # modes' delta-method variances (``total_cif_cb``, ``total_iif_cb``;
    # ``total_mtbf_cb`` is the reciprocal of the latter, so it covers
    # exactly when that does). Seed, sizes and level fixed before the run.
    modes = {
        "rising": (
            lambda t: (t / 10.0) ** 1.5,
            lambda n: 10.0 * n ** (1 / 1.5),
        ),
        "falling": (
            lambda t: (t / 8.0) ** 0.7,
            lambda n: 8.0 * n ** (1 / 0.7),
        ),
    }
    true_params = {"rising": [10.0, 1.5], "falling": [8.0, 0.7]}
    rng = np.random.default_rng(403)
    t_eval = np.array([10.0, 25.0, 50.0])
    truth = sum(cif(t_eval) for cif, _ in modes.values())
    true_iif = sum(
        CrowAMSAA.from_params(p).iif(t_eval) for p in true_params.values()
    )
    reps = smoke_reps(1000)
    lo, hi = np.empty((reps, 3)), np.empty((reps, 3))
    ilo, ihi = np.empty((reps, 3)), np.empty((reps, 3))
    for r in range(reps):
        xs, ids, cs, es = [], [], [], []
        for name, (cif, inv_cif) in modes.items():
            x, i, c = simulate_nhpp(rng, cif, inv_cif, SYSTEMS, T_END)
            seen = c == 0
            xs.extend(x[seen])
            ids.extend(i[seen])
            cs.extend([0] * int(seen.sum()))
            es.extend([name] * int(seen.sum()))
        xs.extend([T_END] * SYSTEMS)
        ids.extend(range(SYSTEMS))
        cs.extend([1] * SYSTEMS)
        es.extend([None] * SYSTEMS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = CauseSpecificNHPP.fit(xs, ids, cs, e=es)
            b = model.total_cif_cb(t_eval)
            lo[r], hi[r] = b[:, 0], b[:, 1]
            b = model.total_iif_cb(t_eval)
            ilo[r], ihi[r] = b[:, 0], b[:, 1]
    check_coverage(lo, hi, truth, 0.95, "CauseSpecificNHPP total_cif_cb")
    check_coverage(ilo, ihi, true_iif, 0.95, "CauseSpecificNHPP total_iif_cb")


@pytest.mark.parametrize("design", ["time", "failure"])
def test_578_crow_demonstrated_mtbf_bounds(design):
    # A reliability growth test (beta = 0.6, a falling intensity), the
    # 90% lower and upper bounds on the demonstrated MTBF at the end of
    # the test. Failure terminated (one system to its 6th failure) the
    # pivot is exact, so each side covers 90%; time terminated (3 systems
    # to T = 50, about 21 failures in all) the bounds invert a discrete
    # conditional test and cover at least 90% (92% here).
    rng = np.random.default_rng(578 if design == "time" else 579)
    beta, scale = 0.6, 2.0
    model_true = CrowAMSAA.from_params([scale, beta])
    reps = smoke_reps(4000)
    low_hits = up_hits = 0
    for _ in range(reps):
        if design == "time":
            counts = rng.poisson((T_END / scale) ** beta, 3)
            x, i, c = [], [], []
            for unit, k in enumerate(counts):
                u = np.sort(rng.uniform(size=k))
                x += [*(T_END * u ** (1 / beta)), T_END]
                i += [unit] * (k + 1)
                c += [0] * k + [1]
            if sum(counts) < 1:
                low_hits += 1  # no bound, counted as covered
                up_hits += 1
                continue
            end = T_END
        else:
            arrivals = np.cumsum(rng.exponential(size=6))
            x = scale * arrivals ** (1 / beta)
            i, c = [1] * 6, [0] * 6
            end = x[-1]
        truth = float(model_true.mtbf(end))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = CrowAMSAA.fit(x, i, c=c)
            lower = model.mtbf_cb(end, 0.1, "lower", method="exact")
            upper = model.mtbf_cb(end, 0.1, "upper", method="exact")
        low_hits += lower <= truth
        up_hits += truth <= upper
    side = "both" if design == "failure" else "lower"
    for hits, label in ((low_hits, "lower"), (up_hits, "upper")):
        check_rate(
            hits,
            reps,
            0.9,
            f"Crow {design}-terminated {label} bound",
            side=side,
        )


# --- the intervention test's interval of the rate ratio ---------------------
#
# The rate halves at the intervention. One system (rate 0.2 to 50, 0.1 to
# 100): the exact interval's coverage is an exact sum over the outcomes,
# at least 95%, and the simulation must match it; the mid-p interval's is
# near 95%. A fleet with different rates: the stratified exact interval
# covers at least 95%. Five wearing-out systems (shape 1.5): the profile-
# likelihood interval of the power law covers 95%, slack 0.015.


def _exact_interval_coverage(method, ratio, rate, e_before, e_after):
    """The coverage of the conditional interval, summed over the outcomes
    (tails below 1e-9 left out)."""
    midp = method == "mid-p"

    def outcomes(mean):
        k = np.arange(0, stats.poisson.isf(1e-9, mean) + 1)
        return k, stats.poisson.pmf(k, mean)

    covered = 0.0
    for nb, pb in zip(*outcomes(rate * e_before)):
        for na, pa in zip(*outcomes(rate * ratio * e_after)):
            if nb + na == 0:
                covered += pb * pa
                continue
            strata = _Strata(
                np.array([nb + na]), np.array([e_after / e_before]), midp
            )
            lo = _exact_bound(strata, int(na), 0.025, "lower", 0.0)
            hi = _exact_bound(strata, int(na), 0.025, "upper", 0.0)
            covered += pb * pa * (lo <= ratio <= hi)
    return covered


@pytest.mark.parametrize("method", ["exact", "mid-p"])
def test_intervention_hpp_interval(method):
    rng = np.random.default_rng(551 if method == "exact" else 556)
    reps = smoke_reps(6000)
    hits = 0
    for _ in range(reps):
        x, _ = simulate_intervention(rng, 5.0, 1.0, 0.5, [50.0], [100.0])
        lo, hi = intervention_test(
            x, T=100, intervention=50, method=method
        ).ratio_cb
        hits += lo <= 0.5 <= hi
    coverage = _exact_interval_coverage(method, 0.5, 0.2, 50.0, 50.0)
    print(f"{method} analytic coverage {coverage:.4f}")
    if method == "exact":
        assert coverage >= 0.95
    else:
        assert abs(coverage - 0.95) < 0.015
    check_rate(hits, reps, coverage, method + " ratio interval", 0.0)


def test_intervention_per_system_interval_fleet():
    rng = np.random.default_rng(553)
    reps = smoke_reps(3000)
    scales = 1 / np.array([0.05, 0.1, 0.2, 0.4])
    taus = [20.0, 40.0, 60.0, 80.0]
    T = {q: 100.0 for q in range(4)}
    hits = 0
    for _ in range(reps):
        x, i = simulate_intervention(rng, scales, 1.0, 0.5, taus, [100.0] * 4)
        lo, hi = intervention_test(
            x, i, T=T, intervention=dict(enumerate(taus))
        ).ratio_cb
        hits += lo <= 0.5 <= hi
    check_rate(hits, reps, 0.95, "per-system ratio interval", side="lower")


def test_intervention_power_law_interval():
    rng = np.random.default_rng(554)
    reps = smoke_reps(2000)
    scale = 50.0 / 12.0 ** (1 / 1.5)
    taus = [15.0, 20.0, 25.0, 30.0, 35.0]
    T = {q: 50.0 for q in range(5)}
    hits = 0
    for _ in range(reps):
        x, i = simulate_intervention(rng, scale, 1.5, 0.5, taus, [50.0] * 5)
        lo, hi = intervention_test(
            x, i, T=T, intervention=dict(enumerate(taus)), model="power-law"
        ).ratio_cb
        hits += lo <= 0.5 <= hi
    check_rate(hits, reps, 0.95, "power-law profile interval", 0.015)
