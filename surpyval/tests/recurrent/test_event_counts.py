"""The renewal models' expected count (``mcf``) and count probabilities, and
the test of whether G1's expected count is infinite
(``surpyval/recurrent/renewal/event_counts.py`` and ``_g1_counts.py``). The
solvers of the other models are tested in ``test_repair_counts.py``."""

import pickle
import warnings
from itertools import permutations
from typing import Any

import numpy as np
import pytest
from scipy.stats import gamma, poisson

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    ARI,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
)
from surpyval.recurrent.renewal import _g1_counts, _repair_counts
from surpyval.recurrent.renewal.event_counts import NewUnitCount, gap_trend

X = np.array([1e-3, 0.5, 3.0, 10.0, 47.0, 200.0, 1500.0])
DOC_X = np.array([1, 2, 3, 4, 4.5, 5, 5.5, 5.7, 6])

#: A lifetime of every shape near 0: smooth, infinite density, steep,
#: heavy-tailed, bounded, starting after 0.
LIVES = {
    "LogNormal": [2.0, 0.5],
    "Gamma": [0.4, 0.1],
    "LogLogistic": [10.0, 2.0],
    "ExpoWeibull": [10.0, 0.8, 0.5],
    "Weibull": [10.0, 0.6],
    "Exponential": [0.1],
    "Uniform": [1.0, 3.0],
    "Beta": [2.0, 3.0],
    "BirnbaumSaunders": [2.0, 0.5],
    "Hypoexponential": [1.0, 2.0],
}


def g1(name, params, q):
    return GeneralizedOneRenewal.from_params(params, q, dist=getattr(sp, name))


def repair(fitter, name, params, r, **options):
    return fitter.from_params(params, r, dist=getattr(sp, name), **options)


def ari(params, rho):
    return ARI.from_params(params, rho, m=1)


def kijima_ii(name, params, q):
    return repair(GeneralizedRenewal, name, params, q, kijima="ii")


# -- against closed forms ---------------------------------------------------


def test_exponential_renewal_count_is_rate_times_time():
    model = g1("Exponential", [0.1], 0.0)
    assert np.allclose(model.mcf(X), 0.1 * X, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("shape", [0.2, 0.5, 3.0, 50.0])
def test_gamma_renewal_count(shape):
    # S_n is Gamma(n * shape)
    rate = 5.0 if shape > 5 else 0.1
    x = X[:-1]
    expected = sum(gamma.cdf(rate * x, shape * n) for n in range(1, 3000))
    got = g1("Gamma", [shape, rate], 0.0).mcf(x)
    assert np.allclose(got, expected, rtol=2e-6, atol=2e-6)


def test_exponential_renewal_counts_are_poisson():
    n = np.arange(12)
    got = g1("Exponential", [0.1], 0.0).count(X[:-1]).pmf(n)
    expected = poisson.pmf(n, 0.1 * X[:-1, None])
    assert np.allclose(got, expected, atol=1e-6)


@pytest.mark.parametrize("q", [-0.4, -0.05, 0.3, 1.0, 5.0])
def test_exponential_event_times_are_hypoexponential(q):
    # Event n's time is a sum of exponentials of rates rate / r^k
    life = _g1_counts.Lifetime(sp.Exponential.from_params([0.1]))
    x = X[1:-1]
    got = np.zeros((x.size, 7))
    for row, t in zip(got, x):
        table = _g1_counts.at_least(life, 1 + q, t, 6)
        row[: table.size] = table[:7]
    for n in range(2, 7):
        rates = [0.1 / (1 + q) ** k for k in range(n)]
        expected = sp.Hypoexponential.from_params(rates).ff(x)
        assert np.allclose(got[:, n], expected, atol=2e-6), n


def test_geometric_renewal_count_is_exact():
    # A trial at each whole number, with a failure at each of chance 0.2
    model = g1("Geometric", [0.2], 0.0)
    x = np.array([0.0, 0.7, 1.0, 5.0, 5.9, 33.0])
    assert np.allclose(model.mcf(x), 0.2 * np.floor(x), atol=1e-12)


def test_geometric_stretched_count_by_enumeration():
    # q = 0.5: every history with its event times by 9, from the sums
    p, r, x = 0.2, 1.5, np.array([1.0, 4.0, 9.0])
    expected = np.zeros(3)
    held = {0.0: 1.0}
    for k in range(6):
        after: dict = {}
        for t, mass in held.items():
            for m in range(1, 10):
                s = round(t + r**k * m, 9)
                if s <= 9:
                    share = mass * p * (1 - p) ** (m - 1)
                    after[s] = after.get(s, 0.0) + share
        held = after
        for t, mass in held.items():
            expected += mass * (t <= x)
    assert not held
    got = g1("Geometric", [p], 0.5).mcf(x)
    assert np.allclose(got, expected, atol=1e-6)


def test_steep_shape_against_a_convolution():
    # P(3 events by 30) of a Weibull of shape 100 changes over 0.1 or so;
    # the expected value is a midpoint convolution on (7, 11) of 8000
    # cells (2.7749560; 2.7749557 with 4000).
    model = g1("Weibull", [10.0, 100.0], 0.0)
    assert model.mcf(30.0) == pytest.approx(2.774956, abs=2e-6)


def _exponential_life(**extra):
    return _g1_counts.Lifetime(sp.Exponential.from_params([0.1], **extra))


def test_mass_at_zero():
    # Each failure of the Poisson process brings a geometric number of
    # others at once: M = (f0 + rate x) / (1 - f0). No lifetime the model
    # takes has one, so the solver is asked directly.
    life = _exponential_life(f0=0.2)
    x = np.array([0.0, 0.5, 10.0, 200.0])
    got = _g1_counts.expected_count(life, 1.0, x)
    assert np.allclose(got, (0.2 + 0.1 * x) / 0.8, rtol=2e-6)
    # q < 0: infinite from 0 on, and finite at 0 itself
    assert life.infinite_after(0.8) == 0.0
    assert _g1_counts.expected_count(life, 0.8, np.zeros(1))[0] == (
        pytest.approx(0.25)
    )


@pytest.mark.parametrize("r", [0.7, 1.0, 1.4])
def test_lifetimes_that_may_never_end_keep_the_count_finite(r):
    # Each event is followed by another with probability 0.6 at most
    life = _exponential_life(lfp_p=0.6)
    assert life.infinite_after(r) == np.inf
    x = np.array([1.0, 30.0, 1e5, np.inf])
    got = _g1_counts.expected_count(life, r, x)
    assert np.all(np.diff(got) > -1e-6)
    assert got[-1] == pytest.approx(1.5)
    assert got[-2] == pytest.approx(1.5, abs=1e-5)


def test_defective_gompertz_below_zero():
    model = g1("Gompertz", [-1.0, 0.2], -0.2)
    p = -np.expm1(-0.2)
    assert model.mcf(np.inf, method="exact") == pytest.approx(p / (1 - p))
    sim = model.time_terminated_simulation_data(
        12.0, items=20_000, random_state=11
    )
    per_unit = np.bincount(sim.i[sim.c == 0] - 1, minlength=20_000)
    error = per_unit.std() / np.sqrt(20_000)
    assert abs(per_unit.mean() - model.mcf(12.0, method="exact")) < 4 * error


# -- the two equations against each other and the simulation ----------------


@pytest.mark.parametrize("q", [0.3, 3.0])
@pytest.mark.parametrize("name", LIVES)
def test_count_is_the_mean_of_its_probabilities(name, q):
    model = g1(name, LIVES[name], q)
    x = np.array([0.5, 3.0, 20.0])
    n = np.arange(60)
    pmf = model.count(x).pmf(n)
    assert np.all(pmf >= 0)
    assert np.allclose(pmf.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(pmf @ n, model.mcf(x), rtol=5e-6, atol=5e-6)


@pytest.mark.parametrize("q", [0.0, 0.3])
@pytest.mark.parametrize("name", LIVES)
def test_exact_agrees_with_the_simulation(name, q):
    model = g1(name, LIVES[name], q)
    items = 20_000
    x = np.array([2.0, 8.0, 20.0])
    sim = model.time_terminated_simulation_data(
        20.0, items=items, random_state=2024
    )
    units, times = sim.i[sim.c == 0] - 1, sim.x[sim.c == 0]
    exact = model.mcf(x)
    for t, m in zip(x, exact):
        per_unit = np.bincount(units[times <= t], minlength=items)
        error = max(per_unit.std(), 1e-3) / np.sqrt(items)
        assert abs(per_unit.mean() - m) < 4.5 * error, (t, m)


@pytest.mark.parametrize("q", [-0.3, -0.05])
def test_count_probabilities_below_zero_agree_with_the_simulation(q):
    model = g1("LogNormal", [2.0, 0.5], q)
    items = 20_000
    rng = np.random.default_rng(77)
    gaps = rng.lognormal(2.0, 0.5, (items, 6)) * (1 + q) ** np.arange(6)
    counts = np.sum(np.cumsum(gaps, axis=1) <= 15.0, axis=1)
    pmf = model.count(15.0).pmf(np.arange(6))
    for n, p in enumerate(pmf):
        error = np.sqrt(max(p * (1 - p), 1e-5) / items)
        assert abs(np.mean(counts == n) - p) < 4.5 * error, n


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Uniform"])
def test_q_just_above_zero_is_continuous(name):
    x = np.array([0.5, 3.0, 40.0])
    at_zero = g1(name, LIVES[name], 0.0).mcf(x)
    near = g1(name, LIVES[name], 1e-9).mcf(x)
    assert np.allclose(at_zero, near, rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize("name", ["Weibull", "Uniform", "Beta", "Gamma"])
def test_long_horizons(name):
    # The renewal theorem, M(x) = x / mu + (var / mu^2 - 1) / 2: every
    # grid had shared one small error in the mean gap, so they settled
    # together on a count 0.2 out at 10,000 lifetimes.
    model = g1(name, LIVES[name], 0.0)
    mu = float(model.model.mean())
    var = float(model.model.moment(2)) - mu**2
    x = np.array([1e3, 1e4]) * mu
    expected = x / mu + (var / mu**2 - 1) / 2
    assert np.allclose(model.mcf(x), expected, rtol=1e-7, atol=2e-6)


def test_large_q_counts_grow_like_the_logarithm_of_time():
    # Past the first lives M(r x) = 1 + M(x), nearly
    big = g1("Weibull", [1.0, 2.0], 4.0).mcf([1e3, 5e3, 25e3])
    assert np.allclose(np.diff(big), 1.0, atol=2e-3)


def test_kinks_of_a_uniform_lifetime():
    # P(X1 + 1.3 X2 <= 3) on (1, 3)^2 is a triangle's area
    exact = 1 + 0.7 * (0.7 / 1.3) / 2 / 4
    assert g1("Uniform", [1.0, 3.0], 0.3).mcf(3.0) == (
        pytest.approx(exact, abs=1e-6)
    )


# -- the query --------------------------------------------------------------


def test_query_shapes_order_and_missing():
    model = g1("Weibull", [10.0, 2.0], 0.2)
    x = np.array([30.0, 1.0, np.nan, -2.0, 0.0, 7.0])
    got = model.mcf(x)
    assert np.isnan(got[2]) and got[3] == 0.0 and got[4] == 0.0
    # Each time alone gives the same number, to the last digit
    for t, m in zip(x, got):
        assert np.array_equal(model.mcf(t), m, equal_nan=True)
    assert np.shape(model.mcf(3.0)) == ()
    assert model.mcf([]).shape == (0,)
    assert np.array_equal(model.mcf(x.reshape(2, 3)).ravel(), got, True)
    assert model.mcf(np.inf) == np.inf
    fine = model.mcf(np.linspace(0, 100, 4001))
    assert np.all(np.diff(fine) >= 0)


@pytest.mark.parametrize("q", [-0.2, 0.0, 0.3])
@pytest.mark.parametrize("name", ["Weibull", "Uniform", "Geometric"])
def test_an_array_of_durations_is_the_separate_calls(name, q):
    model = g1(name, {**LIVES, "Geometric": [0.4]}[name], q)
    lengths = np.array([9.0, 2.0, 4.5, 9.0])
    k, p = np.arange(-1, 9), np.array([0.05, 0.5, 0.999999])
    with warnings.catch_warnings():
        # (a stretched Geometric stops just short of 1e-6, and says so)
        warnings.filterwarnings("ignore", ".*did not settle")
        several = model.count(lengths)
        assert several.pmf(k).shape == (4, 10)
        assert several.interval().shape == (4, 2)
        for at, length in enumerate(lengths):
            alone = model.count(length)
            assert type(alone.mean) is float
            assert type(alone.interval()) is tuple
            assert several.mean[at] == alone.mean
            assert several.infinite[at] == alone.infinite
            assert np.array_equal(several.pmf(k)[at], alone.pmf(k))
            assert np.array_equal(several.cdf(k)[at], alone.cdf(k))
            assert np.array_equal(several.quantile(p)[at], alone.quantile(p))
            if q >= 0:
                assert alone.mean == model.mcf(length)


def test_count_agrees_with_itself_and_shapes():
    model = g1("Weibull", [10.0, 2.0], 0.3)
    count = model.count([[5.0, 30.0]])
    k = np.arange(40)
    assert count.mean.shape == (1, 2)
    assert count.pmf([[1, 2, 3]]).shape == (1, 2, 1, 3)
    assert count.quantile(0.5).shape == count.pmf(0).shape == (1, 2)
    assert np.allclose(np.cumsum(count.pmf(k), axis=-1), count.cdf(k))
    assert np.allclose(count.pmf(k) @ k, count.mean, rtol=5e-6)
    assert np.all(count.infinite == 0) and np.all(count.cdf(1000) == 1)
    one = model.count(30.0)
    assert one.pmf([-1, 1.5]).tolist() == [0.0, 0.0]
    for p in (0.1, 0.5, 0.9):
        at = one.quantile(p)
        assert one.cdf(at) >= p > one.cdf(at - 1)
    assert model.count([]).pmf(k).shape == (0, 40)


def test_count_with_infinitely_many_events():
    model = g1("Weibull", [10.0, 2.0], -0.2)
    count = model.count(45.0)
    life = _g1_counts.Lifetime(model.model)
    share = count.infinite
    assert count.mean == np.inf
    assert share == pytest.approx(
        _g1_counts.PileUp(life, 0.8).ff(45.0), abs=2e-4
    )
    assert count.pmf(np.arange(300)).sum() == pytest.approx(1 - share)
    assert count.cdf(300) == pytest.approx(1 - share)
    assert count.cdf(np.inf) == 1.0
    assert np.isfinite(count.quantile(1 - share - 1e-3))
    assert count.quantile(1 - share + 1e-3) == np.inf
    assert "P(infinitely many)" in repr(count) and "if finite" in repr(count)
    # It cannot happen: gaps that may never end, or too early for it
    never = g1("Gompertz", [-1.0, 0.2], -0.2).count(100.0)
    assert never.infinite == 0.0 and never.mean < 1
    early = g1("Uniform", [1.0, 3.0], -0.2).count([4.0, 9.0])
    assert early.infinite[0] == 0.0 < early.infinite[1]
    assert np.isfinite(early.mean[0]) and early.mean[1] == np.inf


def test_quantiles_of_a_large_count():
    count = g1("Exponential", [1.0], 0.0).count(200.0)
    p = [1e-6, 0.025, 0.05, 0.5, 0.95, 0.975, 0.9999]
    assert np.array_equal(count.quantile(p), poisson(200.0).ppf(p))
    assert count.interval() == tuple(poisson(200.0).ppf([0.025, 0.975]))


def test_count_refusals():
    model = g1("Weibull", [10.0, 2.0], 0.2)
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="duration must be a positive"):
            model.count(bad)
        with pytest.raises(ValueError, match="1 of the 2 are not"):
            model.count([5.0, bad])
    with pytest.raises(ValueError, match="must be numbers"):
        model.count("a")


def test_change_of_time_unit():
    a = g1("Weibull", [10.0, 0.7], 0.3).mcf([3.0, 40.0])
    b = g1("Weibull", [7310.0, 0.7], 0.3).mcf([3.0 * 731, 40.0 * 731])
    assert np.allclose(a, b, rtol=3e-6)


# -- the choice of method ---------------------------------------------------


def test_simulation_options_still_simulate():
    model = g1("Weibull", [10.0, 2.0], 0.2)
    x = np.array([10.0, 30.0])
    direct = model.time_terminated_simulation(
        30.0, items=400, random_state=3
    ).mcf(x)
    assert np.array_equal(model.mcf(x, 400, 3), direct)
    assert np.array_equal(
        model.mcf(x, items=400, random_state=3, method="simulation"), direct
    )
    # A seed alone simulates the default 10,000 histories
    assert np.array_equal(
        model.mcf(x, random_state=3), model.mcf(x, 10_000, random_state=3)
    )
    with pytest.raises(ValueError, match="takes no items or random_state"):
        model.mcf(x, items=10, method="exact")
    with pytest.raises(ValueError, match="'method' must be one of"):
        model.mcf(x, method="monte carlo")


def test_below_zero_is_infinite_and_says_how_likely():
    model = g1("Weibull", [10.0, 2.0], -0.1)
    by = model.count(60.0)
    assert 1e-3 < by.infinite < 2e-3
    for options in ({}, {"method": "exact"}):
        with pytest.warns(UserWarning, match="infinite at 2") as caught:
            got = model.mcf([0.0, 10.0, 60.0, np.nan], **options)
        assert np.array_equal(got, [0.0, np.inf, np.inf, np.nan], True)
        said = str(caught[0].message)
        assert len(caught) == 1 and "q = -0.1 is below 0" in said
        assert f"probability {by.infinite:.3g}" in said
        assert f"number is {by.finite_mean:.4g}" in said
    # A simulation is still there to ask for, and says that it is cut short
    model = g1("Weibull", [5.0, 1.5], -0.3)
    with pytest.warns(UserWarning, match="possible asymptote"):
        model.mcf(100.0, items=100, random_state=1)
    assert model.mcf([0.0, -1.0], method="exact").tolist() == [0.0, 0.0]


def test_the_mean_of_the_finite_numbers():
    model = g1("Weibull", [10.0, 2.0], -0.2)
    count = model.count([5.0, 45.0])
    pmf = count.pmf(np.arange(400))
    assert np.allclose(
        count.finite_mean, pmf @ np.arange(400) / pmf.sum(axis=1), rtol=1e-6
    )
    usual = g1("Weibull", [10.0, 2.0], 0.2).count(20.0)
    assert usual.infinite == 0 and usual.finite_mean == usual.mean
    certain = _GRP.from_params([0.0, 10.0], 0.5, dist=sp.Uniform).count(21.0)
    assert certain.infinite == 1 and np.isnan(certain.finite_mean)


def test_below_zero_is_exact_before_the_events_can_pile_up():
    # Lives of at least 1: events cannot pile up before 1 / 0.2 = 5
    model = g1("Uniform", [1.0, 3.0], -0.2)
    got = model.mcf([1.5, 2.5], method="exact")
    assert got[0] == pytest.approx(0.25, abs=1e-6)
    pmf = model.count([1.5, 4.5]).pmf(np.arange(20))
    assert np.allclose(
        model.mcf([1.5, 4.5], method="exact"),
        pmf @ np.arange(20),
        atol=1e-5,
    )
    with pytest.warns(UserWarning, match="infinite at 1 of the times"):
        got = model.mcf([1.5, 5.5])
    assert got[0] == pytest.approx(0.25, abs=1e-6) and got[1] == np.inf


#: (the fitters are instances, which mypy reads as their classes)
_GRP: Any = GeneralizedRenewal
_ARA: Any = ARA
_ARI: Any = ARI
REPAIRS = {
    "Kijima I": _GRP.from_params([10.0, 2.0], 0.4),
    "Kijima II": _GRP.from_params([10.0, 2.0], 0.4, "ii"),
    "ARA 1": _ARA.from_params([10.0, 2.0], 0.4),
    "ARA inf": _ARA.from_params([10.0, 2.0], 0.4, m=np.inf),
    "ARI 1": _ARI.from_params([10.0, 2.0], 0.4),
    "ARI inf": _ARI.from_params([10.0, 2.0], 0.4, m=np.inf),
    "ARA 2": _ARA.from_params([10.0, 2.0], 0.4, m=2),
    "ARI 3": _ARI.from_params([10.0, 2.0], 0.4, m=3),
}


@pytest.mark.parametrize("name", REPAIRS)
def test_imperfect_repair_is_calculated_unless_asked_to_simulate(name):
    model = REPAIRS[name]
    x = np.array([5.0, 20.0])
    got = model.mcf(x)
    assert np.array_equal(got, model.mcf(x, method="exact"))
    # The simulation is the one there was, however it is asked for
    direct = model.time_terminated_simulation(
        20.0, items=400, random_state=3
    ).mcf(x)
    assert np.array_equal(model.mcf(x, 400, 3), direct)
    np.random.seed(5)
    a = model.mcf(x, method="simulation")
    np.random.seed(5)
    assert np.array_equal(a, model.mcf(x, items=10_000))
    assert np.allclose(a, got, rtol=0.15)
    with pytest.raises(ValueError, match="takes no items or random_state"):
        model.mcf(x, random_state=3, method="exact")


@pytest.mark.parametrize("fitter", [_ARA, _ARI])
@pytest.mark.parametrize("rho", [0.0, 1.0])
def test_perfect_and_minimal_repair_leave_the_memory_nothing_to_do(
    fitter, rho
):
    x = np.array([5.0, 20.0])
    a, b = (fitter.from_params([10.0, 2.0], rho, m=m) for m in (1, 3))
    assert np.array_equal(a.mcf(x), b.mcf(x, method="exact"))
    assert np.array_equal(a.count(x).pmf([0, 2]), b.count(x).pmf([0, 2]))


@pytest.mark.parametrize("name", REPAIRS)
def test_the_corrected_simulation(name):
    model = REPAIRS[name]
    x = np.array([5.0, 20.0, 40.0])
    got = model.mcf(x, method="corrected", items=2000, random_state=4)
    again = model.mcf(x, method="corrected", items=2000, random_state=4)
    assert np.array_equal(got, again)
    assert np.allclose(got, model.mcf(x), rtol=0.02)
    for bad in (2, 0, 10.5, True):
        with pytest.raises(ValueError, match="items to be a whole number"):
            model.mcf(x, method="corrected", items=bad)


def test_the_corrected_simulation_is_not_for_g1():
    with pytest.raises(ValueError, match="'exact'.*'simulation'"):
        g1("Weibull", [10.0, 2.0], 0.2).mcf(5.0, method="corrected")


@pytest.mark.parametrize("name", REPAIRS)
@pytest.mark.parametrize("method", ["exact", "corrected"])
def test_imperfect_repair_query_shapes(name, method):
    model = REPAIRS[name]
    options = {"method": method}
    if method == "corrected":
        options["random_state"] = 1
    x = np.array([30.0, 1.0, np.nan, -2.0, 0.0, 7.0])
    got = model.mcf(x, **options)
    assert np.isnan(got[2]) and got[3] == 0.0 and got[4] == 0.0
    order = np.array([3, 5, 0, 2, 4, 1])
    assert np.array_equal(model.mcf(x[order], **options), got[order], True)
    assert np.array_equal(
        model.mcf(x.reshape(2, 3), **options).ravel(), got, True
    )
    assert np.shape(model.mcf(3.0, **options)) == ()
    assert model.mcf([], **options).shape == (0,)
    assert np.isnan(model.mcf(np.nan, **options))
    fine = model.mcf(np.linspace(0, 60, 801), **options)
    assert np.all(np.diff(fine) >= 0)
    with pytest.raises(ValueError, match="needs finite times"):
        model.mcf([1.0, np.inf], **options)


COUNTED = {
    **{k: REPAIRS[k] for k in ("Kijima I", "ARA 1", "ARI 1")},
    "perfect": _ARA.from_params([10.0, 2.0], 1.0, m=np.inf),
    "minimal": _ARI.from_params([10.0, 2.0], 0.0, m=3),
    "infinite hazard at 0": _GRP.from_params([10.0, 0.5], 0.3),
    "ages": _GRP.from_params([10.0, 2.0], 1.5),
}


@pytest.mark.parametrize("name", COUNTED)
def test_count_of_an_imperfect_repair_model(name):
    model = COUNTED[name]
    lengths = np.array([20.0, 5.0, 30.0])
    k, p = np.arange(-1, 60), np.array([0.05, 0.5, 0.95])
    several = model.count(lengths)
    assert type(several) is NewUnitCount
    assert several.pmf(k).shape == (3, 61)
    assert several.interval().shape == (3, 2)
    assert np.allclose(several.mean, model.mcf(lengths), rtol=2e-6, atol=2e-6)
    assert np.allclose(several.pmf(k) @ k, several.mean, rtol=5e-6)
    assert np.allclose(np.cumsum(several.pmf(k), axis=1), several.cdf(k))
    assert np.all(several.infinite == 0) and np.all(several.cdf(9999) == 1)
    assert np.all(several.pmf(9999) == 0)
    for at, length in enumerate(lengths):
        alone = model.count(length)
        assert type(alone.mean) is float
        assert alone.mean == several.mean[at] == model.mcf(length)
        assert np.array_equal(alone.pmf(k), several.pmf(k)[at])
        assert np.array_equal(alone.quantile(p), several.quantile(p)[at])
    assert "first 20: mean" in repr(model.count(20.0))
    assert "infinitely" not in repr(several)
    again = pickle.loads(pickle.dumps(model.count(20.0)))
    assert np.array_equal(again.pmf(k), several.pmf(k)[0])
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="duration must be a positive"):
            model.count(bad)


def simulated_run_away(alpha, beta, q, t, units, seed):
    """The number of failures by ``t`` of ``units`` new units under Kijima II
    with Weibull lifetimes, ``inf`` for those that run away: from the gap's
    closed form, in the logarithm of its share of the age."""
    rng = np.random.default_rng(seed)
    age, now = np.zeros(units), np.zeros(units)
    count = np.zeros(units)
    for _ in range(400):
        spent = rng.exponential(size=units)
        with np.errstate(divide="ignore", invalid="ignore"):
            more = np.log1p(spent * (alpha / age) ** beta) / beta
            gap = np.where(
                age > 0, age * np.expm1(more), alpha * spent ** (1 / beta)
            )
        now += gap
        inside = now <= t
        if not inside.any():
            return count
        count += inside
        age = np.minimum(q * (age + gap), 1e100)
    # (by now a unit still inside is so old that it takes no more time)
    return np.where(now <= t, np.inf, count)


@pytest.mark.parametrize(
    "beta, q, t", [(1.8, 1.3, 20.0), (3.0, 1.2, 14.0), (1.3, 1.5, 20.0)]
)
def test_count_where_a_system_may_run_away(beta, q, t):
    # Its expected count is infinite, but any number of events has a chance
    model = _GRP.from_params([10.0, beta], q, "ii")
    count = model.count(t)
    units = 200_000
    drawn = simulated_run_away(10.0, beta, q, t, units, 1)
    k = np.arange(30)
    share = np.array([np.mean(drawn <= j) for j in k])
    cdf = count.cdf(k)
    error = np.sqrt(np.maximum(cdf * (1 - cdf), 1e-5) / units)
    assert np.all(np.abs(share - cdf) <= 4 * error + 1e-4)
    away = np.isinf(drawn).mean()
    error = np.sqrt(max(away * (1 - away), 1e-5) / units)
    assert abs(count.infinite - away) <= 4 * error + 1e-4
    finite = drawn[np.isfinite(drawn)]
    assert count.finite_mean == pytest.approx(
        finite.mean(), abs=4 * finite.std() / np.sqrt(finite.size) + 1e-3
    )
    assert count.mean == np.inf


def test_a_bounded_lifetime_that_repairs_can_run_through():
    # The first failure past 20 / 1.3 leaves the age past the longest life:
    # P(none) and P(one, and time run out before the next) by hand
    q, end, t = 1.3, 20.0, 16.0
    model = _GRP.from_params([0.0, end], q, "ii", dist=sp.Uniform)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        count = model.count([t, end])
        none, one = count.pmf([0, 1])[0]
    first = np.linspace(0.0, end / q, 200_001)
    left = np.clip((end - q * first - (t - first)), 0.0, None)
    alive = left / np.maximum(end - q * first, 1e-300)
    assert none == pytest.approx(1 - t / end, abs=1e-6)
    assert one == pytest.approx(
        np.trapezoid(alive * (first <= t), first) / end, abs=5e-4
    )
    assert np.all(count.infinite == [count.infinite[0], 1.0])


def test_count_agrees_with_the_simulation_under_imperfect_repair():
    items = 20_000
    for name in ("Kijima I", "ARI 1", "Kijima II", "ARA inf", "ARI inf"):
        model = REPAIRS[name]
        data = model.time_terminated_simulation_data(
            20.0, items=items, random_state=12
        )
        units = data.i[data.c == 0].astype(int)
        each = np.bincount(units, minlength=items + 1)
        share = np.bincount(each[1:], minlength=12)[:12] / items
        pmf = model.count(20.0).pmf(np.arange(12))
        error = np.sqrt(pmf * (1 - pmf) / items)
        assert np.all(np.abs(share - pmf) <= 4 * error)


def test_count_of_more_than_64_events():
    # An exponential life ignores repair: Poisson, with means to 200
    model = GeneralizedRenewal.from_params([1.0, 1.0], 0.5)
    x = np.array([3.0, 100.0, 200.0])
    n = np.arange(350)
    assert np.allclose(
        model.count(x).pmf(n), poisson.pmf(n, x[:, None]), atol=1e-6
    )


def test_count_past_the_end_of_a_bounded_lifetime():
    # Kijima I with q = 1/2 reaches the longest lifetime, 10, at 20; and
    # minimal repair at 10
    for q, end in ((0.5, 20.0), (1.0, 10.0)):
        model = _GRP.from_params([0.0, 10.0], q, dist=sp.Uniform)
        count = model.count([0.9 * end, end, 2 * end])
        assert np.isfinite(count.mean[0]) and count.infinite[0] == 0
        assert np.all(count.mean[1:] == np.inf)
        assert np.all(count.infinite[1:] == 1)
        assert np.all(count.pmf(np.arange(50))[1:] == 0)
        assert np.all(count.quantile(0.5)[1:] == np.inf)
        assert "P(infinitely many) 1" in repr(count)


def test_infinite_count_test_is_for_g1():
    for model in REPAIRS.values():
        with pytest.raises(ValueError, match="repair_test"):
            model.infinite_count_test()


def test_repairs_that_age_a_system_without_end():
    model = GeneralizedRenewal.from_params([10.0, 3.0], 1.2, "ii")
    with pytest.warns(UserWarning, match="infinite.*multiplies.*probability"):
        assert model.mcf(5.0) == np.inf
    with pytest.raises(ValueError, match="time after 0.*multiplies.*count"):
        model.mcf(5.0, method="corrected")
    with pytest.warns(UserWarning, match="near-zero|max_events"):
        model.mcf(20.0, items=200, random_state=1)
    # Kijima I, whose age is at most q times the time, does not run away
    kijima_i = GeneralizedRenewal.from_params([10.0, 3.0], 1.2)
    assert np.isfinite(kijima_i.mcf(30.0, method="exact"))


def test_a_longest_lifetime_used_up():
    model = GeneralizedRenewal.from_params([0.0, 10.0], 0.5, dist=sp.Uniform)
    assert np.isfinite(model.mcf(19.0, method="exact"))
    with pytest.warns(UserWarning, match="longest possible.*probability 1"):
        got = model.mcf([5.0, 20.0, 30.0])
    assert np.isfinite(got[0]) and np.all(got[1:] == np.inf)
    with pytest.raises(ValueError, match="from 20, .*longest possible"):
        model.mcf([5.0, 20.0], method="corrected")


def test_a_plot_draws_the_finite_counts():
    import matplotlib.pyplot as plt

    model = GeneralizedOneRenewal.fit([2.0, 7.0, 11.0, 14.0, 16.0, 17.5])
    assert model.q < 0
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.plot(ax=ax)
    x, curve = ax.get_lines()[-1].get_data()
    plt.close(fig)
    x = np.linspace(0.0, x[-1], 9)[1:]
    assert np.all(np.isfinite(curve)) and np.all(np.diff(curve) > -1e-6)
    by = model.count(x).finite_mean
    assert np.allclose(model._finite_curve(np.r_[0.0, x])[1:], by, atol=2e-3)
    assert curve[-1] == pytest.approx(by[-1], abs=2e-3)
    # and the same where units run away under Kijima II, and after they all
    # have, nothing
    model = _GRP.from_params([10.0, 1.8], 1.3, "ii")
    x = np.linspace(0.0, 20.0, 5)
    by = model.count(20.0).finite_mean
    assert model._finite_curve(x)[4] == pytest.approx(by, abs=5e-3)
    model = _GRP.from_params([0.0, 10.0], 0.5, dist=sp.Uniform)
    curve = model._finite_curve(np.linspace(0.0, 25.0, 26))
    assert np.isfinite(curve[19]) and np.all(np.isnan(curve[20:]))


def test_a_discrete_lifetime_simulates():
    model = GeneralizedRenewal.from_params([0.2], 0.5, dist=sp.Geometric)
    with pytest.raises(ValueError, match="continuous lifetimes"):
        model.mcf(5.0, method="exact")
    assert not model._calculates(np.array([5.0]))


def test_repair_counts_warn_when_they_do_not_settle(monkeypatch):
    model = REPAIRS["Kijima II"]
    monkeypatch.setattr(_repair_counts.VirtualAgeCount, "max_size", 30_000)
    x = 800.0
    with pytest.warns(UserWarning, match="did not settle"):
        model.mcf(x)
    monkeypatch.setattr(_repair_counts.VirtualAgeCount, "max_size", 10)
    with pytest.raises(ValueError, match="could not be calculated"):
        model.mcf(x, method="exact")
    with pytest.warns(UserWarning, match="simulated instead"):
        assert model.mcf(x) > 0


def test_plot_of_an_imperfect_repair_model_is_calculated():
    x = np.array([3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60])
    i = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    c = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    model = ARA.fit(x, i, c=c, m=1)
    ax = model.plot()
    curves = [line.get_xydata() for line in ax.get_lines()]
    assert any(
        k.shape == (200, 2) and np.array_equal(k[:, 1], model.mcf(k[:, 0]))
        for k in curves
    )


def test_negative_lifetimes_are_refused():
    model = g1("Uniform", [-1.0, 2.0], 0.2)
    with pytest.raises(ValueError, match="can be negative"):
        model.mcf(3.0)


def test_warns_when_it_does_not_settle(monkeypatch):
    monkeypatch.setattr(_g1_counts, "MAX_CELLS", 2048)
    model = g1("Weibull", [10.0, 0.1], 0.0)
    with pytest.warns(UserWarning, match="did not settle"):
        model.mcf(10.0)


def test_plot_uses_the_exact_curve():
    model = GeneralizedOneRenewal.fit(
        np.array([3, 6, 11, 5, 16, 9, 19, 22]).cumsum()
    )
    assert model.q > 0
    ax = model.plot()
    curves = [line.get_xydata() for line in ax.get_lines()]
    assert any(
        c.shape == (200, 2) and np.array_equal(c[:, 1], model.mcf(c[:, 0]))
        for c in curves
    )


# -- the pile-up time -------------------------------------------------------


@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Uniform"])
def test_pile_up_time_against_simulation(name):
    life = getattr(sp, name).from_params(LIVES[name])
    pile = _g1_counts.PileUp(_g1_counts.Lifetime(life), 0.8)
    rng = np.random.default_rng(404)
    u = rng.random((20_000, 80))
    total = np.asarray(life.qf(u)) @ 0.8 ** np.arange(80)
    for p in (0.05, 0.5, 0.95):
        t = pile.qf(p)
        assert pile.ff(t) == pytest.approx(p, abs=1e-4)
        error = np.sqrt(p * (1 - p) / total.size)
        assert abs(np.mean(total <= t) - p) < 4.5 * error


def test_pile_up_time_with_q_next_to_zero():
    life = _g1_counts.Lifetime(sp.Weibull.from_params([10.0, 2.0]))
    pile = _g1_counts.PileUp(life, 1 - 1e-5)
    assert not pile.available
    assert np.isnan(pile.ff(100.0)) and np.isnan(pile.qf(0.5))
    assert _g1_counts.PileUp(life, 0.995).available


# -- the test ---------------------------------------------------------------


def test_worked_example():
    model = GeneralizedOneRenewal.fit(DOC_X)
    result = model.infinite_count_test(horizon=8, random_state=1)
    assert result.verdict == "shrinking"
    assert result.q == pytest.approx(-0.173, abs=5e-4)
    # Half the two-sided test's p-value, on the side of the estimate
    two_sided = model.repair_test().perfect.p_value
    assert result.p_shrinking == pytest.approx(two_sided / 2)
    assert result.p_growing == pytest.approx(1 - two_sided / 2)
    assert np.allclose(result.q_interval, model.param_cb("q"))
    assert result.infinite_after == 0.0
    mean = float(model.model.mean()) / -model.q
    assert result.pile_up_mean == pytest.approx(mean)
    low, mid, high = result.pile_up_quantiles.values()
    assert (round(low, 1), round(mid, 1), round(high, 1)) == (6.5, 7.4, 8.2)
    assert result.gap_trend.q == pytest.approx(-0.1775, abs=5e-4)
    assert result.gap_trend.p_shrinking < 0.005
    text = " ".join(repr(result).split())
    assert "expected count is infinite after 0" in text


def test_verdicts():
    grows = GeneralizedOneRenewal.fit(
        np.array([3, 6, 11, 5, 16, 9, 19, 22, 37, 23, 31, 45]).cumsum()
    )
    result = grows.infinite_count_test(random_state=1)
    assert result.verdict == "growing" and "finite" in result.conclusion
    assert result.infinite_after == np.inf == result.pile_up_mean
    assert result.pile_up_probability == 0.0
    assert "pile up" not in repr(result)
    level = GeneralizedOneRenewal.fit(
        np.array([5, 8, 6, 7, 5.5, 7.5]).cumsum()
    )
    result = level.infinite_count_test(random_state=1)
    assert result.verdict == "not established"
    assert "do not settle" in result.conclusion


def test_infinite_count_test_refusals():
    built = g1("Weibull", [10.0, 2.0], -0.2)
    with pytest.raises(ValueError, match="fitted from data"):
        built.infinite_count_test()
    model = GeneralizedOneRenewal.fit(DOC_X)
    for bad in (-1.0, np.nan, np.inf, [1.0, 2.0]):
        with pytest.raises(ValueError, match="horizon"):
            model.infinite_count_test(horizon=bad)
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError, match="n_perm"):
            model.infinite_count_test(n_perm=bad)
    with pytest.raises(ValueError, match="alpha_ci"):
        model.infinite_count_test(alpha_ci=2)


def test_gap_trend_every_order():
    # Two units, 3! x 4! = 144 orders: the p-value is the share of them
    gaps = [np.array([3.0, 2.0, 2.5]), np.array([5.0, 4.0, 4.5, 1.0])]
    got = gap_trend(gaps, 9999, None)
    assert got.n_orders == 144 and not got.message
    slopes = [
        np.log(a) @ [-1, 0, 1] + np.log(b) @ [-1.5, -0.5, 0.5, 1.5]
        for a in permutations(gaps[0])
        for b in permutations(gaps[1])
    ]
    seen = np.log(gaps[0]) @ [-1, 0, 1]
    seen += np.log(gaps[1]) @ [-1.5, -0.5, 0.5, 1.5]
    assert got.p_shrinking == np.mean(np.array(slopes) <= seen + 1e-9)
    assert got.p_growing == np.mean(np.array(slopes) >= seen - 1e-9)
    assert got.q == pytest.approx(np.expm1(seen / 7))
    # The units' own scales do not matter
    scaled = gap_trend([gaps[0] * 100, gaps[1]], 9999, None)
    assert scaled.p_shrinking == got.p_shrinking


def test_gap_trend_limits():
    few = gap_trend([np.array([3.0, 2.0, 1.0])], 9999, None)
    assert few.p_shrinking == pytest.approx(1 / 6)
    assert "cannot reach" in few.message
    none = gap_trend([np.array([3.0]), np.array([])], 9999, None)
    assert np.isnan(none.p_shrinking) and "two complete gaps" in none.message
    with pytest.raises(ValueError, match="gaps between events are 0"):
        gap_trend([np.array([3.0, 0.0, 1.0])], 9999, None)
    long = np.exp(-0.05 * np.arange(200))
    assert gap_trend([long], 99, 1).p_shrinking == pytest.approx(0.01)


def test_unfinished_gaps_are_left_out():
    x = np.array([4.0, 7.0, 9.0, 10.5, 30.0, 5.0, 9.0, 12.0, 30.0])
    i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2])
    c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedOneRenewal.fit(x, i, c=c)
        trend = model.infinite_count_test(random_state=1).gap_trend
    assert (trend.n_gaps, trend.n_units, trend.n_orders) == (7, 2, 144)


def test_gap_trend_holds_its_size_for_units_watched_to_a_fixed_time():
    # 1000 data sets of 20 units watched to 2.5 (about 2.5 complete gaps
    # each) at q = 0: seed fixed before the result was seen. Tolerance: 3
    # Monte Carlo standard errors.
    rng = np.random.default_rng(90125)
    rejected = np.zeros(2)
    for _ in range(1000):
        gaps = []
        for _ in range(20):
            g = rng.weibull(2.0, 40)
            gaps.append(g[np.cumsum(g) <= 2.5])
        got = gap_trend(gaps, 199, rng)
        rejected += [got.p_shrinking <= 0.05, got.p_growing <= 0.05]
    assert np.all(np.abs(rejected / 1000 - 0.05) < 3 * 0.0069), rejected


# -- when the expected count becomes infinite -------------------------------


@pytest.mark.parametrize(
    "model, limit",
    [
        # The shortest life, 1, and every gap after it 0.8 of the last
        (g1("Uniform", [1.0, 3.0], -0.2), 5.0),
        (g1("Weibull", [10.0, 2.0], -0.2), 0.0),
        (g1("Uniform", [1.0, 3.0], 0.2), np.inf),
        # Some units never fail
        (g1("Gompertz", [-0.5, 0.1], -0.2), np.inf),
        # The age, half the time since new, reaches the longest life
        (repair(GeneralizedRenewal, "Uniform", [0.0, 10.0], 0.5), 20.0),
        (repair(GeneralizedRenewal, "Uniform", [0.0, 10.0], 1.0), 10.0),
        (repair(GeneralizedRenewal, "Uniform", [0.0, 10.0], 0.0), np.inf),
        (repair(GeneralizedRenewal, "Weibull", [10.0, 2.0], 1.5), np.inf),
        (repair(ARA, "Uniform", [0.0, 10.0], 0.5, m=2), 40.0),
        (repair(ARA, "Uniform", [0.0, 10.0], 0.0, m=2), 10.0),
        (repair(ARA, "Uniform", [0.0, 10.0], 0.5, m=np.inf), np.inf),
        (kijima_ii("Uniform", [0.0, 10.0], 0.5), np.inf),
        (kijima_ii("Weibull", [10.0, 2.0], 1.5), 0.0),
        (kijima_ii("Weibull", [10.0, 0.8], 1.5), np.inf),
        # (its hazard levels off)
        (kijima_ii("Gamma", [2.0, 0.2], 1.5), np.inf),
        (ari([10.0, 2.0], 0.5), np.inf),
    ],
)
def test_infinite_from_is_where_mcf_becomes_infinite(model, limit):
    assert type(model.infinite_from) is float
    assert model.infinite_from == pytest.approx(limit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if np.isfinite(limit):
            assert 0 < model.asymptote(0.01) < model.asymptote(0.99) or (
                model.asymptote(0.01) == model.asymptote(0.99) == limit
            )
            assert model.mcf(1.02 * limit + 1e-6) == np.inf
            assert limit == 0 or np.isfinite(model.mcf(0.98 * limit))
        else:
            assert np.isfinite(model.mcf(30.0))
            assert model.asymptote() == np.inf


def pile_ups(gap, q, units=100_000, rounds=400, seed=3):
    """When each of ``units`` simulated Kijima II units has run away, ``gap``
    the next from an age and an Exp(1) amount of hazard."""
    rng = np.random.default_rng(seed)
    total, age = np.zeros(units), np.zeros(units)
    for _ in range(rounds):
        x = gap(age, rng.exponential(size=units))
        total += x
        age = np.minimum(q * (age + x), 1e100)
    assert x.max() < 1e-6
    return total


def weibull_gap(age, energy):
    # A Weibull(10, 2)'s, without a difference of large numbers
    age = np.maximum(age, 1e-9)
    return age * np.expm1(0.5 * np.log1p(100.0 * energy / age**2))


def gompertz_gap(age, energy):
    # A Gompertz(0.2, 0.05)'s
    return np.log1p(4.0 * energy * np.exp(-0.2 * np.minimum(age, 1e3))) / 0.2


@pytest.mark.parametrize(
    "name, params, q, gap",
    [
        ("Weibull", [10.0, 2.0], 1.5, weibull_gap),
        ("Gompertz", [0.2, 0.05], 1.2, gompertz_gap),
    ],
)
def test_asymptote_and_count_of_kijima_ii_against_simulation(
    name, params, q, gap
):
    model, drawn = kijima_ii(name, params, q), pile_ups(gap, q)
    p = np.array([0.05, 0.5, 0.95])
    # (four standard errors of the simulated share)
    share = [np.mean(drawn <= t) for t in model.asymptote(p)]
    assert np.all(np.abs(share - p) < 4 * np.sqrt(p * (1 - p) / drawn.size))
    x = model.asymptote(0.1)
    infinite = float(model.count(x).infinite)
    assert infinite == pytest.approx(0.1, abs=1e-3)


def test_asymptote_of_g1():
    # The gaps' sum has the mean mu / -q and the variance
    # var / (1 - (1 + q)**2)
    for q in (-0.5, -0.05):
        model = g1("Weibull", [10.0, 2.0], q)
        p = (np.arange(400) + 0.5) / 400
        at = model.asymptote(p)
        assert np.mean(at) == pytest.approx(model.model.mean() / -q, rel=2e-3)
        spread = np.sqrt(model.model.var() / (1 - (1 + q) ** 2))
        assert np.std(at) == pytest.approx(spread, rel=0.01)
    # Too many gaps to follow: their sum is as good as normal
    near = [g1("Weibull", [10.0, 2.0], q) for q in (-2e-3, -5e-4)]
    pile, normal = (m.asymptote(0.05) * -m.restoration for m in near)
    assert not _g1_counts.PileUp(None, 1 - 5e-4).available
    assert pile == pytest.approx(normal, rel=0.03)


def test_asymptote_shapes_and_refusals():
    model = g1("Weibull", [10.0, 2.0], -0.2)
    assert type(model.asymptote()) is float
    assert model.asymptote([[0.1, 0.5]]).shape == (1, 2)
    for p in (0, 1, -0.1, np.nan, [0.5, 2.0]):
        with pytest.raises(ValueError, match="between 0 and 1"):
            model.asymptote(p)
    steps = kijima_ii("Geometric", [0.2], 1.5)
    with pytest.raises(ValueError, match="step function"):
        steps.asymptote()
    with pytest.raises(ValueError, match="step function"):
        steps.infinite_from


def test_finite_mean_is_not_given_where_next_to_no_unit_has_one():
    count = kijima_ii("Weibull", [10.0, 2.0], 1.5).count([15.0, 40.0])
    assert count.infinite[1] > 0.999
    assert np.isfinite(count.finite_mean[0]) and np.isnan(count.finite_mean[1])
    assert "nan" not in repr(count)
