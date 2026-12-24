"""The solvers behind the calculated expected count of the imperfect-repair
models (``recurrent/renewal/_repair_counts.py``)."""

from typing import Any

import numpy as np
import pytest
from scipy.stats import poisson

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    ARI,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GeneralizedRenewal,
)
from surpyval.recurrent.renewal import _repair_counts as rc
from surpyval.recurrent.renewal.ari import ari_gaps

X = np.array([0.5, 2.0, 5.0, 10.0, 20.0, 40.0])
#: (the fitters are instances, which mypy reads as their classes)
GRP: Any = GeneralizedRenewal.from_params
ARA_: Any = ARA
ARI_: Any = ARI
LIVES = {
    "Weibull": (sp.Weibull, [10.0, 3.0]),
    "Weibull, infinite hazard at 0": (sp.Weibull, [10.0, 0.5]),
    "Weibull, steep": (sp.Weibull, [10.0, 12.0]),
    "LogNormal": (sp.LogNormal, [2.0, 0.5]),
    "Gamma": (sp.Gamma, [2.0, 0.2]),
    "Normal": (sp.Normal, [10.0, 2.0]),
    "Uniform": (sp.Uniform, [5.0, 10.0]),
    "LogLogistic": (sp.LogLogistic, [10.0, 3.0]),
}
BASELINES = {
    "CrowAMSAA": (CrowAMSAA, [10.0, 1.8]),
    "Duane": (Duane, [1.5, 0.1]),
    "CoxLewis": (CoxLewis, [-2.0, 0.05]),
    "CrowAMSAA, falling": (CrowAMSAA, [1.0, 0.6]),
    "CoxLewis, falling": (CoxLewis, [0.7, -0.1]),
}


def count(model, x=X):
    value, change = rc.expected_count(model, np.asarray(x, dtype=float))
    assert change <= rc.TOL
    return value


def hazard(dist, params, x=X):
    with np.errstate(divide="ignore"):
        model = dist.from_params(params)
        return model.Hf(x) - model.Hf(0.0)


# -- answers known in closed form --------------------------------------------


@pytest.mark.parametrize("life", LIVES)
@pytest.mark.parametrize("kijima", ["i", "ii"])
def test_minimal_repair_is_the_cumulative_hazard(life, kijima):
    dist, params = LIVES[life]
    expected = hazard(dist, params)
    np.testing.assert_allclose(
        count(GRP(params, 1.0, kijima=kijima, dist=dist)), expected
    )
    for m in (1, 2, np.inf):
        np.testing.assert_allclose(
            count(ARA_.from_params(params, 0.0, m=m, dist=dist)), expected
        )


@pytest.mark.parametrize("kijima", ["i", "ii"])
def test_nearly_minimal_repair_tends_to_the_cumulative_hazard(kijima):
    # through the solvers, which q = 1 itself does not use
    model = GRP([10.0, 2.0], 1.0 - 1e-9, kijima=kijima)
    np.testing.assert_allclose(count(model), (X / 10.0) ** 2, rtol=1e-6)


@pytest.mark.parametrize("name", BASELINES)
@pytest.mark.parametrize("m", [1, 3, np.inf])
def test_ari_minimal_repair_is_the_baseline(name, m):
    baseline, params = BASELINES[name]
    model = ARI_.from_params(params, 0.0, m=m, baseline=baseline)
    np.testing.assert_allclose(count(model), baseline.cif(X, *params))


@pytest.mark.parametrize("q", [0.0, 0.3, 2.5])
@pytest.mark.parametrize("kijima", ["i", "ii"])
def test_exponential_life_ignores_repair(q, kijima):
    model = GRP([0.3], q, kijima=kijima, dist=sp.Exponential)
    np.testing.assert_allclose(count(model), 0.3 * X, rtol=rc.TOL)


def test_perfect_repair_closed_forms():
    # Gamma(2, r): M(t) = r t / 2 - (1 - exp(-2 r t)) / 4
    r = 0.2
    expected = r * X / 2 - (1 - np.exp(-2 * r * X)) / 4
    np.testing.assert_allclose(
        count(GRP([2.0, r], 0.0, dist=sp.Gamma)), expected, rtol=1e-7
    )
    # Uniform(0, b): M(t) = exp(t / b) - 1 up to b, and past it, to 2 b,
    # exp(t / b) - 1 - (t / b - 1) exp(t / b - 1)
    u = np.array([0.2, 0.7, 1.0, 1.3, 1.9])
    late = np.where(u > 1, (u - 1) * np.exp(u - 1), 0.0)
    np.testing.assert_allclose(
        count(GRP([0.0, 10.0], 0.0, dist=sp.Uniform), 10 * u),
        np.exp(u) - 1 - late,
        rtol=1e-6,
    )


def test_perfect_repair_over_a_long_horizon():
    # t / mu + (sigma^2 - mu^2) / (2 mu^2), exactly in the limit
    life = sp.Weibull.from_params([10.0, 3.0])
    mu, var = life.mean(), life.var()
    model = GRP([10.0, 3.0], 0.0)
    x = np.array([500.0, 1000.0])
    expected = x / mu + (var - mu**2) / (2 * mu**2)
    np.testing.assert_allclose(count(model, x), expected, rtol=1e-6)


def test_second_failure_under_kijima_i():
    # Uniform(5, 10), q = 0.2: a second failure by 10 needs a first at s in
    # (5, 6.25) and an age of 5 to 10 - 0.8 s at 10 (with 0.2 s < 5 at the
    # repair): int (10 - 0.8 s - 5) / 5 ds / 5 = 0.025
    model = GRP([5.0, 10.0], 0.2, dist=sp.Uniform)
    np.testing.assert_allclose(count(model, [10.0]), 1.025, rtol=1e-6)


# -- the solvers against each other ------------------------------------------


@pytest.mark.parametrize("life", LIVES)
def test_perfect_repair_by_both_solvers(life):
    """q = 0 has the last failure's time and the virtual age as its state:
    two unrelated discretisations of the same count."""
    dist, params = LIVES[life]
    model = GRP(params, 0.0, dist=dist)
    H, _ = rc._virtual_age_functions(model)
    ages = rc.VirtualAgeCount(H, 0.0, X[-1])
    other, change = rc.settle(lambda k: ages.march(k).count(X), 9)
    assert change <= rc.TOL
    np.testing.assert_allclose(count(model), other, rtol=5e-6, atol=1e-8)


@pytest.mark.parametrize("name", BASELINES)
def test_ari_full_repair_by_both_solvers(name):
    baseline, params = BASELINES[name]
    model = ARI_.from_params(params, 1.0, m=np.inf, baseline=baseline)
    cif, rate = rc._baseline_functions(model)
    full = rc.ReductionCount(cif, rate, X[-1])
    other, change = rc.settle(lambda k: full.count(X, 1.0, k), 5)
    assert change <= rc.TOL
    np.testing.assert_allclose(count(model), other, rtol=5e-6)
    for m in (1, 2):
        same = ARI_.from_params(params, 1.0, m=m, baseline=baseline)
        np.testing.assert_array_equal(count(same), count(model))


@pytest.mark.parametrize("life", ["Weibull", "LogNormal", "Normal"])
def test_ara_is_kijima(life):
    dist, params = LIVES[life]
    for m, kijima in ((1, "i"), (np.inf, "ii")):
        ara = ARA_.from_params(params, 0.75, m=m, dist=dist)
        grp = GRP(params, 0.25, kijima=kijima, dist=dist)
        np.testing.assert_array_equal(count(ara), count(grp))


def test_ari_full_memory_falling_against_another_scheme():
    """A first-principles march for a power law of exponent 0.6, rho =
    0.5, on the time at which each system goes dormant, extrapolated from
    grids of 1000, 2000 and 4000 steps: 1.1242163 at 5."""
    model = ARI_.from_params([1.0, 0.6], 0.5, m=np.inf)
    np.testing.assert_allclose(count(model, [5.0]), 1.1242163, rtol=2e-6)


def test_ari_full_memory_with_a_steeply_falling_baseline():
    """The systems that go dormant about the horizon hold a tiny share of
    the early intensity, which points spread evenly over the share miss:
    they gave 1.016720 and 2.247470 here, 48 of them. The references are
    marches with 80 points on two log scales, which agree to 1e-8."""
    power = ARI_.from_params([4.6, 0.43], 0.807, m=np.inf)
    np.testing.assert_allclose(count(power, [540.0]), 1.0163004, rtol=2e-6)
    duane = ARI_.from_params([0.467, 0.0676], 0.133, m=np.inf, baseline=Duane)
    np.testing.assert_allclose(count(duane, [70493.0]), 2.2500542, rtol=2e-6)


# -- properties --------------------------------------------------------------


@pytest.mark.parametrize("kijima", ["i", "ii"])
@pytest.mark.parametrize("life", ["Weibull", "LogNormal"])
def test_the_horizon_does_not_move_an_answer(life, kijima):
    dist, params = LIVES[life]
    model = GRP(params, 0.4, kijima=kijima, dist=dist)
    together = count(model)
    alone = np.array([count(model, [x])[0] for x in X])
    np.testing.assert_allclose(together, alone, rtol=3e-6, atol=3e-9)


@pytest.mark.parametrize("unit", [1e-3, 1e4])
def test_the_unit_of_time_does_not_move_an_answer(unit):
    for q, kijima in ((0.4, "i"), (0.4, "ii")):
        np.testing.assert_allclose(
            count(GRP([10.0 * unit, 3.0], q, kijima=kijima), X * unit),
            count(GRP([10.0, 3.0], q, kijima=kijima)),
            rtol=3e-6,
            atol=3e-9,
        )
    for m in (1, np.inf):
        np.testing.assert_allclose(
            count(ARI_.from_params([unit, 0.6], 0.5, m=m), X * unit),
            count(ARI_.from_params([1.0, 0.6], 0.5, m=m)),
            rtol=3e-6,
        )


def test_a_settling_that_fails_says_so():
    found = iter([1.0, 2.0, 3.0])
    value, change = rc.settle(lambda _: np.array([next(found)]), 3)
    assert value == 3.0 and change == pytest.approx(1 / 3)

    def never(_):
        raise rc.NotResolved

    with pytest.raises(rc.NotResolved):
        rc.settle(never, 3)


# -- the chance of each count ------------------------------------------------


def solved(model):
    solver = rc._last_failure_solver(model, X[-1])
    assert solver is not None
    return solver.solve(1e-6)


def test_count_probabilities_are_poisson_for_an_exponential_life():
    solver = solved(GRP([0.1], 0.4, dist=sp.Exponential))
    n = np.arange(31)
    expected = poisson.pmf(n[None, :], 0.1 * X[:, None])
    np.testing.assert_allclose(
        solver.probabilities(X, 30), expected, atol=1e-10
    )


@pytest.mark.parametrize(
    "model",
    [
        GRP([10.0, 3.0], 0.4),
        GRP([10.0, 0.5], 0.4),
        GRP([5.0, 10.0], 0.2, dist=sp.Uniform),
        ARI_.from_params([10.0, 1.8], 0.6),
        ARI_.from_params([0.7, -0.1], 0.5, baseline=CoxLewis),
    ],
    ids=["Weibull", "infinite hazard", "Uniform", "ARI", "ARI falling"],
)
def test_count_probabilities_have_the_expected_count(model):
    solver = solved(model)
    chance = solver.probabilities(X, 60)
    np.testing.assert_allclose(chance.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        chance @ np.arange(61), solver.count(X), rtol=1e-5, atol=1e-6
    )


# -- where the count is infinite ---------------------------------------------


@pytest.mark.parametrize(
    "dist, params, runs_away",
    [
        (sp.Weibull, [10.0, 3.0], True),
        (sp.Weibull, [1e5, 1.01], True),
        (sp.Normal, [10.0, 2.0], True),
        (sp.Gompertz, [0.01, 0.3], True),
        (sp.Uniform, [2.0, 20.0], True),
        (sp.Weibull, [10.0, 0.5], False),
        (sp.Exponential, [0.1], False),
        (sp.Gamma, [30.0, 0.3], False),
        (sp.LogNormal, [2.0, 0.05], False),
        (sp.LogLogistic, [10.0, 3.0], False),
        (sp.InverseGaussian, [10.0, 20.0], False),
        (sp.Logistic, [10.0, 2.0], False),
    ],
)
def test_kijima_ii_that_ages_runs_away_where_the_hazard_rises(
    dist, params, runs_away
):
    model = GRP(params, 1.05, kijima="ii", dist=dist)
    start = max(float(model.model.support[0]), 0.0)
    if runs_away:
        assert start < rc.infinite_from(model) <= start + 1e-12
        x = np.array([start / 2 + 1e-9 * (start == 0), start + 0.1])
        value, _ = rc.expected_count(model, x[start == 0 :])
        assert np.isinf(value[-1])
        assert start == 0 or value[0] == 0.0
    else:
        assert rc.infinite_from(model) == np.inf
        # the hazard is bounded there, or falls: at most a few a unit time
        assert np.all(np.isfinite(count(model)))


def test_a_bounded_life_is_used_up():
    # Kijima I: the age is q times the time since new, so it reaches the
    # end of the support, 10, at 10 / q
    model = GRP([5.0, 10.0], 0.5, dist=sp.Uniform)
    assert rc.infinite_from(model) == 20.0
    value, _ = rc.expected_count(model, np.array([15.0, 20.0, 30.0]))
    assert np.isfinite(value[0]) and np.all(np.isinf(value[1:]))
    # and with a memory of 2, at 10 / (1 - rho)^2
    ara = ARA_.from_params([5.0, 10.0], 0.5, m=2, dist=sp.Uniform)
    assert rc.infinite_from(ara) == 40.0
    # full memory takes age off for ever
    full = ARA_.from_params([5.0, 10.0], 0.5, m=np.inf, dist=sp.Uniform)
    assert rc.infinite_from(full) == np.inf
    assert np.all(np.isfinite(count(full)))


def test_a_finite_memory_is_refused():
    for model in (
        ARA_.from_params([10.0, 3.0], 0.5, m=2),
        ARI_.from_params([10.0, 1.8], 0.5, m=3),
    ):
        with pytest.raises(rc.NoDirectCount, match="memory of m = "):
            rc.expected_count(model, X)


# -- agreement with simulation -----------------------------------------------

SIMULATED = {
    **{
        f"Kijima {k}, {life}": GRP(p, 0.4, kijima=k, dist=d)
        for life, (d, p) in LIVES.items()
        for k in ("i", "ii")
    },
    **{
        f"ARI m={m}, {name}": ARI_.from_params(p, 0.6, m=m, baseline=b)
        for name, (b, p) in BASELINES.items()
        for m in (1, np.inf)
    },
}


@pytest.mark.parametrize("name", SIMULATED)
def test_calculated_and_simulated_counts_agree(name):
    """To 4 standard errors at each time, from 4000 systems: of the
    corrected estimate, whose own check against the plain one is below."""
    model = SIMULATED[name]
    x = X[(X > 2) & (X < rc.infinite_from(model))]
    value, error, _ = rc.corrected_simulation(model, x, 4000, 2026)
    assert np.all(np.abs(value - count(model, x)) <= 4 * error + 1e-9)


@pytest.mark.parametrize(
    "model",
    [
        GRP([10.0, 3.0], 0.4),
        GRP([10.0, 3.0], 0.4, kijima="ii"),
        ARA_.from_params([10.0, 3.0], 0.6, m=2),
        ARA_.from_params([2.0, 0.5], 0.4, m=3, dist=sp.LogNormal),
        ARI_.from_params([10.0, 1.8], 0.6, m=2),
        ARI_.from_params([1.5, 0.1], 0.4, m=3, baseline=Duane),
        ARI_.from_params([0.7, -0.1], 0.5, m=3, baseline=CoxLewis),
    ],
    ids=["KI", "KII", "ARA2", "ARA3", "ARI2", "ARI3", "ARI3 falling"],
)
def test_the_correction_keeps_the_mean_and_cuts_the_spread(model):
    x = np.array([5.0, 10.0, 20.0, 40.0])
    plain, corrected, claimed = [], [], []
    for seed in range(200):
        value, error, run = rc.corrected_simulation(model, x, 200, seed)
        corrected.append(value)
        claimed.append(error)
        event = run.c == 0
        plain.append([np.sum(run.x[event] <= t) / 200 for t in x])
    a, b = np.array(plain), np.array(corrected)
    gap = (a - b).mean(axis=0)
    assert np.all(np.abs(gap) <= 4 * (a - b).std(axis=0) / np.sqrt(200))
    assert np.all(b.std(axis=0) < 0.8 * a.std(axis=0))
    # and the standard error it reports is the spread it has
    ratio = np.sqrt(np.mean(np.square(claimed), axis=0)) / b.std(axis=0)
    assert np.all((ratio > 0.8) & (ratio < 1.25))


def test_the_correction_before_any_failure():
    # 20 systems, none failed by 0.5: the mean exposure, not 0
    model = GRP([10.0, 3.0], 0.4)
    value, _, _ = rc.corrected_simulation(model, np.array([0.5]), 20, 1)
    np.testing.assert_allclose(value, 0.05**3)


# -- the ARI draws the correction rests on -----------------------------------


def test_reach_peak_finds_every_failure_of_a_falling_baseline():
    """A power law of exponent 1/2 has its peak and its roots in closed
    form: sqrt(t0 + x) - sqrt(t0) - R x = e."""
    rng = np.random.default_rng(5)
    n = 4000
    t0 = 10.0 ** rng.uniform(-6, 2, n)
    R = rng.uniform(0.05, 0.95, n) * 0.5 / np.sqrt(t0)
    peak = 1 / (4 * R) - np.sqrt(t0) + R * t0
    e = peak * rng.uniform(0.0, 2.0, n)
    # with u = sqrt(t0 + x): R u^2 - u + sqrt(t0) - R t0 + e = 0
    comes = e < peak
    with np.errstate(invalid="ignore"):
        u = (1 - 2 * np.sqrt(R * (peak - e))) / (2 * R)
    args = (CrowAMSAA, np.array([1.0, 0.5]), t0, R, e)
    gaps = ari_gaps(*args, reach_peak=True)
    np.testing.assert_allclose(gaps[comes], (u**2 - t0)[comes], rtol=1e-3)
    assert np.all(gaps[~comes] > 1e15)
    # the plain draws lose some of them, and are the same otherwise
    plain = ari_gaps(*args)
    lost = comes & (plain > 1e15)
    assert lost.any()
    np.testing.assert_array_equal(plain[~lost], gaps[~lost])


def test_reach_peak_leaves_a_rising_baseline_alone():
    model = ARI_.from_params([10.0, 1.8], 0.6, m=2)
    rng = np.random.default_rng(3)
    draws = [
        model._sampler_factory(model, 50, reach_peak=peak)
        for peak in (False, True)
    ]
    for _ in range(10):
        u = rng.random(50)
        a, b = (step(np.arange(50), u) for step in draws)
        np.testing.assert_array_equal(a, b)
