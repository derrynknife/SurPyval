"""The solvers behind the calculated expected count of the imperfect-repair
models (``recurrent/renewal/_repair_counts.py``)."""

import tracemalloc
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.stats import poisson

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    ARI,
    HPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GeneralizedRenewal,
    InflectionS,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent.renewal import _repair_counts as rc
from surpyval.recurrent.renewal.ari import ari_gaps
from surpyval.recurrent.renewal.bayes import BayesianRenewal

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


# -- the ARI draws and predictions under a falling baseline ------------------


def test_every_failure_of_a_falling_baseline_is_drawn():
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
    for polish in (False, True):
        gaps = ari_gaps(CrowAMSAA, np.array([1.0, 0.5]), t0, R, e, polish)
        np.testing.assert_allclose(gaps[comes], (u**2 - t0)[comes], rtol=1e-3)
        assert np.all(np.isinf(gaps[~comes]))


def test_a_failure_that_never_comes_is_never():
    one = np.ones(1)
    # a constant intensity all taken off, and a finite total nearly used up
    hpp = ari_gaps(HPP, np.array([0.5]), 3 * one, 0.5 * one, 0.1 * one)
    levels_off = ari_gaps(
        CoxLewis, np.array([0.0, -1.0]), 5 * one, 0 * one, 0.1 * one
    )
    assert np.isinf(hpp[0]) and np.isinf(levels_off[0])
    # but one that comes very late does: (x / 1e9)^0.1 = 30
    late = ari_gaps(
        CrowAMSAA, np.array([1e9, 0.1]), 0 * one, 0 * one, 30 * one
    )
    np.testing.assert_allclose(late, 1e9 * 30.0**10)


@pytest.mark.parametrize(
    "baseline, params",
    [
        (YamadaDelayedS, [20.0, 0.1]),
        (RayleighDefects, [20.0, 12.0]),
        (InflectionS, [20.0, 0.15, 5.0]),
    ],
    ids=["Yamada", "Rayleigh", "Inflection S"],
)
def test_a_baseline_that_starts_and_ends_at_nothing(baseline, params):
    """The first two have no intensity at 0, nor in the end: a new unit
    under them was taken never to fail."""
    p = np.array([0.1, 0.5, 0.99])
    e = -np.log1p(-p)
    gaps = ari_gaps(baseline, np.array(params), 0 * p, 0 * p, e)
    np.testing.assert_allclose(baseline.cif(gaps, *params), e, rtol=1e-9)
    x = np.array([5.0, 20.0, 60.0])
    for m in (1, np.inf):
        model = ARI_.from_params(params, 0.5, m=m, baseline=baseline)
        value, error, _ = rc.corrected_simulation(model, x, 4000, 2026)
        assert np.all(np.abs(value - count(model, x)) <= 4 * error)


def test_units_with_and_without_a_repair_drawn_together():
    """Neither fails again: the first two because the repairs have removed
    all of the intensity, the last for want of any (a falling baseline has a
    finite total). They were settled in different passes, and the second
    counted the units of the first."""
    params = np.array([0.7, -0.1])
    now, taken = np.full(3, 30.0), np.array([0.5, 0.5, 0.0])
    energy = np.array([1.0, 2.0, 3.0])
    gaps = ari_gaps(CoxLewis, params, now, taken, energy)
    assert np.all(np.isinf(gaps))
    left = np.exp(0.7 - 3.0) / 0.1
    energy[2] = 0.5 * left
    gaps = ari_gaps(CoxLewis, params, now, taken, energy)
    assert np.all(np.isinf(gaps[:2]))
    np.testing.assert_allclose(gaps[2], np.log(2.0) / 0.1, rtol=1e-9)


FALLING = {
    "CrowAMSAA": lambda u: ([1.0 * u, 0.6], CrowAMSAA),
    "CoxLewis": lambda u: ([np.log(2.0 / u), -0.1 / u], CoxLewis),
    "Duane": lambda u: ([0.5, 1.2 / u**0.5], Duane),
}


def falling(name, unit, m, rho=0.6):
    params, baseline = FALLING[name](unit)
    return ARI_.from_params(params, rho, m=m, baseline=baseline)


@pytest.mark.parametrize("name", FALLING)
@pytest.mark.parametrize("m", [1, 2, np.inf])
def test_the_simulation_of_a_falling_baseline_has_no_unit(name, m):
    """The same seed draws the same systems whatever the unit."""
    x = np.array([1.0, 10.0, 40.0])
    counts = [
        falling(name, u, m).mcf(x * u, items=2000, random_state=4)
        for u in (1.0, 0.05, 1e3)
    ]
    np.testing.assert_allclose(counts[1], counts[0], rtol=3e-3)
    np.testing.assert_allclose(counts[2], counts[0], rtol=3e-3)


@pytest.mark.parametrize("name", FALLING)
@pytest.mark.parametrize("m", [1, np.inf])
def test_the_plain_simulation_of_a_falling_baseline_agrees(name, m):
    """With the calculated count, to 4 standard errors, in a unit in
    which the old draws lost most of the later failures."""
    unit, items = 0.05, 20_000
    x = np.array([1.0, 10.0, 40.0]) * unit
    model = falling(name, unit, m)
    data = model.time_terminated_simulation_data(
        x[-1], items=items, random_state=11
    )
    event = data.c == 0
    unit_of = data.i[event].astype(int) - 1
    each = np.stack(
        [np.bincount(unit_of[data.x[event] <= t], minlength=items) for t in x]
    )
    error = each.std(axis=1) / np.sqrt(items)
    assert np.all(np.abs(each.mean(axis=1) - count(model, x)) <= 4 * error)


def test_a_square_root_baseline_against_another_simulation():
    # 400,000 paths of a simulation written apart from the package
    model = ARI_.from_params([1.0, 0.5], 0.6)
    np.testing.assert_allclose(
        count(model, [1.0, 10.0, 100.0]), [0.6598, 1.0636, 1.1627], atol=5e-3
    )


@pytest.mark.parametrize("m", [1, 2, np.inf])
def test_the_next_failure_of_a_unit_that_can_go_dormant(m):
    """The predictions from a unit's state agree with each other, and stop
    where the intensity reaches 0: they gave chances above 1."""
    model = falling("CrowAMSAA", 1.0, m)
    states = model.advance(model.states(age=[0.0, 0.0]), np.array([0.1, 2.0]))
    x = np.r_[0.0, np.geomspace(1e-3, 1e4, 60)]
    sf = model.next_failure_sf(x, states=states)
    hf = model.next_failure_hf(x, states=states)
    assert np.all((sf > 0) & (sf <= 1)) and np.all(np.diff(sf) <= 1e-15)
    assert np.all(hf >= 0) and np.all(hf[:, -1] == 0)
    never = sf[:, -1]
    assert np.all((never > 0.5) & (never < 1))
    for k in range(2):
        p = (1 - never[k]) * np.array([0.1, 0.5, 0.9, 1.01])
        gap = model.next_failure_qf(p, states=states)[k]
        assert np.all(np.isfinite(gap[:3])) and np.isinf(gap[3])
        np.testing.assert_allclose(
            model.next_failure_sf(gap[:3], states=states)[k], 1 - p[:3]
        )
    draws = model.next_failure_random(4000, states=states, random_state=2)
    share = np.isinf(draws).mean(axis=1)
    assert np.all(
        np.abs(share - never) <= 4 * np.sqrt(never * (1 - never) / 4000)
    )


def test_the_bayesian_next_failure_of_a_unit_that_can_go_dormant():
    """At each posterior point it is RenewalModel's. The points are given:
    ``fit_bayes`` cannot be relied on to finish on such data."""
    points = np.array([[0.6, 1.0, 0.6], [0.3, 1.5, 0.5], [0.9, 10.0, 1.8]])
    model: Any = SimpleNamespace(
        target=SimpleNamespace(family_name="ARI", option=1, life=CrowAMSAA),
        posterior=SimpleNamespace(points=points),
    )
    failures = [np.array([0.1]), np.array([0.5, 2.0])]
    now = np.array([0.1, 2.5])
    x = np.r_[0.0, np.geomspace(1e-3, 1e3, 12)]
    state = BayesianRenewal._state_rows(model, points, failures, now)
    beside = BayesianRenewal._beside(model, state, failures, now)
    got = BayesianRenewal._sf_given(
        model, state, now, x[None, None, :], beside
    )
    for k, (rho, *params) in enumerate(points):
        plain = ARI_.from_params(params, rho)
        for u, times in enumerate(failures):
            states = plain.states(age=[0.0])
            for gap in np.diff(times, prepend=0.0):
                states = plain.advance(states, np.array([gap]))
            states = plain.advance(
                states, np.array([now[u] - times[-1]]), failed=False
            )
            np.testing.assert_allclose(
                got[k, u], plain.next_failure_sf(x, states=states)[0]
            )
    assert np.all((got >= 0) & (got <= 1))


def test_a_number_of_failures_that_may_never_come_is_refused():
    def simulate(model, events):
        return model.count_terminated_simulation_data(
            events, items=5, random_state=1
        )

    for name in FALLING:
        for m in (1, 2, np.inf):
            with pytest.raises(ValueError, match="time_terminated_simul"):
                simulate(falling(name, 1.0, m), 3)
            with pytest.raises(ValueError, match="time_terminated_simul"):
                falling(name, 1.0, m).count_terminated_simulation(3, 5)
    # all the intensity taken off a constant baseline
    with pytest.raises(ValueError, match="stop failing for good"):
        simulate(ARI_.from_params([0.5], 1.0, baseline=HPP), 1)
    # What always comes still does: a first failure, minimal repair, a
    # rising baseline, and a constant one of which some is left
    for model, events in (
        (falling("CrowAMSAA", 1.0, 1), 0),
        (falling("CrowAMSAA", 1.0, 1, rho=0.0), 3),
        (ARI_.from_params([10.0, 1.8], 1.0), 3),
        (ARI_.from_params([-2.0, 0.05], 0.5, m=np.inf, baseline=CoxLewis), 3),
        (ARI_.from_params([0.5], 0.5, m=np.inf, baseline=HPP), 3),
    ):
        x = simulate(model, events).x
        assert x.size == 5 * (events + 1) and np.all(np.isfinite(x))


def test_a_lifetime_that_never_ends_cannot_reach_a_number_of_failures():
    model = GRP([-0.2, 0.1], 0.5, dist=sp.Gompertz)
    with pytest.raises(ValueError, match="next event never comes"):
        with np.errstate(all="ignore"):
            model.count_terminated_simulation_data(3, 20, random_state=1)


# -- repairs that make a unit older, a falling hazard -----------------------
#: Kijima II from new with a Weibull (1, 0.9) life, by 10, 50 and 100: the
#: grid over the ages and the weighted points agree on them to 2e-5.
OLDER = {
    2.0: [6.85657, 19.88508, 27.92092],
    3.0: [6.30130, 16.21486, 21.72398],
    10.0: [5.10259, 10.87786, 13.71330],
    1e10: [1.60407, 2.30436, 2.59816],
}


def simulated_older(shape, q, times, systems, seed):
    """The numbers of failures by ``times`` of simulated systems with a
    Weibull (1, ``shape``) life under Kijima II, which follow the logarithm
    of the virtual age: exact at any age."""
    rng = np.random.default_rng(seed)
    now, age = np.zeros(systems), np.full(systems, -np.inf)
    found = np.zeros((len(times), systems))
    live = np.arange(systems)
    while live.size:
        spent, old = rng.exponential(size=live.size), age[live]
        new = np.isneginf(old)
        with np.errstate(all="ignore"):
            # log((age + gap) / age)
            grown = np.log1p(spent * np.exp(-shape * old)) / shape
            gap = np.exp(old + np.log(np.expm1(grown)))
            by = np.where(new, np.log(spent) / shape, old + grown)
        now[live] += np.where(new, spent ** (1.0 / shape), gap)
        age[live] = by + np.log(q)
        found[:, live] += now[live] <= np.asarray(times)[:, None]
        live = live[now[live] <= times[-1]]
    return found


@pytest.mark.parametrize("q", OLDER)
def test_a_unit_that_repairs_make_much_older(q):
    """Its age spans more powers of ten than the grid did: at q = 3 the
    count by 100 was 1% too high, at q = 10 14%, and at q = 1e10 four times
    what it is."""
    times = [10.0, 50.0, 100.0]
    model = GRP([1.0, 0.9], q, kijima="ii")
    found = count(model, times)
    np.testing.assert_allclose(found, OLDER[q], atol=1.1e-5)
    # (two unrelated calculations)
    points = rc.memory_solver(model, times[-1])
    other, change = rc._memory_counts.settled(
        lambda level: points.counts(np.array(times), level), 2e-5
    )
    assert change <= 5e-5
    np.testing.assert_allclose(other, found, rtol=5e-5)
    drawn = simulated_older(0.9, q, times, 40_000, 20261225)
    se = drawn.std(axis=1) / np.sqrt(drawn.shape[1])
    np.testing.assert_array_less(np.abs(drawn.mean(axis=1) - found), 4.0 * se)


@pytest.mark.parametrize("q", [3.0, 10.0, 1e10])
def test_the_chance_of_each_number_for_a_unit_repairs_make_older(q):
    model = GRP([1.0, 0.9], q, kijima="ii")
    found, change = rc.at_least(model, 50.0, 2e-5)
    assert change <= 2e-5
    assert found[1:].sum() == pytest.approx(OLDER[q][1], rel=2e-5)
    drawn = simulated_older(0.9, q, [50.0], 40_000, 20261226)[0]
    k = np.arange(found.size)
    share = (drawn >= k[:, None]).mean(axis=1)
    se = np.sqrt(np.maximum(found * (1.0 - found), 1e-4) / drawn.size)
    np.testing.assert_array_less(np.abs(share - found), 4.5 * se)


@pytest.mark.parametrize(
    "dist, params",
    [
        (sp.LogNormal, [0.0, 1.0]),
        (sp.LogLogistic, [1.0, 0.7]),
        (sp.Weibull, [1.0, 0.5]),
        (sp.Weibull, [1.0, 0.99]),
    ],
)
def test_other_falling_hazards_by_both_solvers(dist, params):
    times = np.array([1.0, 5.0, 40.0])
    model = GRP(params, 3.0, kijima="ii", dist=dist)
    points = rc.memory_solver(model, times[-1])
    other, _ = rc._memory_counts.settled(
        lambda level: points.counts(times, level), 2e-5
    )
    np.testing.assert_allclose(count(model, times), other, rtol=5e-5)


def test_the_failures_ahead_of_a_unit_already_very_old():
    """After 15 failures under q = 3 its virtual age is 2e7: the time to the
    next is far shorter than the digits its age is held to can tell."""
    fails = np.arange(1.0, 16.0)
    ahead = np.array([1.0, 10.0, 40.0])
    model = GRP([1.0, 0.9], 3.0, kijima="ii")
    age, last = 0.0, 0.0
    for t in fails:
        age, last = 3.0 * (age + t - last), t
    age += 1.0
    hazard, _ = rc._virtual_age_functions(model)
    aged = rc._aged_hazard(model)
    ages = rc.VirtualAgeCount(hazard, 3.0, 40.0, [age], aged)
    by_age, change = rc.settle(
        lambda level: ages.march(level).count_from(ahead).ravel(), 9
    )
    assert change <= rc.TOL
    points = rc.memory_solver(model, 56.0)
    by_points, _ = rc._memory_counts.settled(
        lambda level: points.march(16.0 + ahead, level, 16.0, fails), 2e-5
    )
    np.testing.assert_allclose(by_age, by_points, rtol=5e-5)
    np.testing.assert_allclose(by_age, [0.1649, 1.53342, 5.03851], atol=2e-5)


def test_ages_no_hazard_can_be_read_at_are_refused():
    """q = 1e30 takes a unit past 1e250 in nine failures, and this hazard
    has not fallen away by then."""
    model = GRP([1.0, 0.99], 1e30, kijima="ii")
    with pytest.raises(rc.NotResolved):
        rc.expected_count(model, np.array([60.0]))
    with pytest.raises(rc.NotResolved):
        rc.at_least(model, 60.0)


def test_the_memory_a_count_takes():
    """One step's equations are held at a time: those of every length of
    step took 1 to 2 GB."""
    model = GRP([1.0, 0.9], 10.0, kijima="ii")
    tracemalloc.start()
    try:
        count(model, [10.0, 50.0, 100.0])
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert most < 400e6


def test_a_mean_that_is_no_number_is_no_check(monkeypatch):
    # The mean by the counts checks the chances. One that came out nan was
    # dropped by Python's max, and the chances passed as checked
    model = GRP([10.0, 3.0], 0.5, kijima="i", dist=sp.Weibull)
    assert rc.at_least(model, 20.0)[1] <= rc.TOL
    true, solving = rc.LastFailureCount.count, []

    def no_count(self, at):
        solving.append(at)
        # (the first says how many numbers of events to follow)
        return true(self, at) * (1.0 if len(solving) == 1 else np.nan)

    monkeypatch.setattr(rc.LastFailureCount, "count", no_count)
    _, change = rc.at_least(model, 20.0)
    assert len(solving) > 1 and not change <= rc.TOL
