"""Units whose virtual age is far larger than their gaps.

A repair that multiplies the virtual age (Kijima II with q > 1) brings an age
of 1e16 gaps within a few dozen failures. The gap from an age was found as
the difference of two ages, and was then 0: with q = 2 and a constant hazard
of 1 the simulated count by time 50 was 65.3, and nan by 100.
"""

import warnings
from decimal import Decimal, localcontext

import autograd.numpy as anp
import numpy as np
import pytest

import surpyval as sp
import surpyval.recurrent as rc
from surpyval.recurrent import conditional_gaps
from surpyval.recurrent.renewal._repair_counts import corrected_simulation
from surpyval.recurrent.renewal.renewal_model import (
    conditional_gaps_from_energy,
    hazard_gained,
)
from surpyval.recurrent.simulation import simulate_sequences
from surpyval.utils.model_data import event_data

LARGEST = np.finfo(float).max


@pytest.fixture(autouse=True)
def _no_raw_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _kijima(kind, q, beta):
    return rc.GeneralizedRenewal.from_params([1.0, beta], q, kijima=kind)


# -- the expected count ------------------------------------------------------
@pytest.mark.parametrize("q", [1.5, 2.0, 3.0, 4e61])
@pytest.mark.parametrize("kind", ["i", "ii"])
def test_repairs_do_nothing_to_a_constant_hazard(kind, q):
    # The process is Poisson with rate 1, whatever its ages: t events by t
    t = np.array([10.0, 50.0, 100.0])
    model = _kijima(kind, q, 1.0)
    how = dict(items=400, random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        simulated = model.mcf(t, method="simulation", **how)
        corrected = model.mcf(t, method="corrected", **how)
        if q < 10:
            exact = model.mcf(t, method="exact")
            np.testing.assert_allclose(exact, t, rtol=1e-6)
    # The same histories as with no repair at all, not only about t events
    minimal = _kijima(kind, 1.0, 1.0).mcf(t, method="simulation", **how)
    np.testing.assert_allclose(simulated, minimal, rtol=1e-12)
    assert np.all(np.abs(simulated - t) < 4 * np.sqrt(t / 400))
    np.testing.assert_allclose(corrected, t, rtol=1e-9)


@pytest.mark.parametrize(
    "kind, q, beta",
    [
        ("i", 1.5, 1.5),
        ("i", 3.0, 1.5),
        ("ii", 0.5, 1.5),
        ("ii", 2.0, 0.9),
        ("ii", 3.0, 0.5),
    ],
)
def test_the_simulations_agree_with_the_calculation(kind, q, beta):
    t = np.array([5.0, 20.0])
    model = _kijima(kind, q, beta)
    exact = model.mcf(t, method="exact")
    count, error, run = corrected_simulation(model, t, 1000, 3)
    assert np.all(np.abs(count - exact) < 4 * error + 1e-4 * exact)
    assert not run.stalled
    counts = np.array(
        [
            np.sum(run.x[(run.c == 0) & (run.i == k)] <= 20.0)
            for k in range(1000)
        ]
    )
    spread = counts.std() / np.sqrt(1000)
    assert abs(counts.mean() - exact[1]) < 4 * spread


def test_a_falling_hazard_past_the_largest_number():
    # Ages of 1e61, 1e122, ... and then inf. The reference follows the
    # logarithm of the age: 4,000 histories, seed 5.
    t = np.array([10.0, 50.0, 100.0])
    model = _kijima("ii", 4.23e61, 0.994)
    count, error, _ = corrected_simulation(model, t, 1000, 3)
    reference = _by_log_age(0.994, np.log(4.23e61), t, 1000, 5)
    for k in range(3):
        mean, own = reference[:, k].mean(), reference[:, k].std() / 1000**0.5
        assert abs(count[k] - mean) < 4 * np.hypot(own, error[k]) + 0.02


def _by_log_age(beta, log_q, t, items, seed):
    rng = np.random.default_rng(seed)
    counts = np.zeros((items, t.size))
    for k in range(items):
        now, log_age = 0.0, -np.inf
        while True:
            energy = rng.exponential()
            if log_age == -np.inf:
                gap = energy ** (1.0 / beta)
            else:
                # v ((1 + e / H(v))**(1 / beta) - 1), H(v) = v**beta
                share = np.exp(np.log(energy) - beta * log_age)
                gap = (
                    np.exp(log_age + np.log(energy) - beta * log_age) / beta
                    if share < 1e-9
                    else np.exp(log_age) * np.expm1(np.log1p(share) / beta)
                )
            now += gap
            if now > t[-1]:
                break
            counts[k] += now <= t
            log_age = log_q + np.logaddexp(log_age, np.log(gap))
    return counts


def test_a_pile_up_is_said_only_where_there_is_one():
    # Under a rising hazard each repair of q = 2 shortens the gaps for good
    how = dict(items=20, random_state=1)
    with pytest.warns(UserWarning, match="pile up"):
        _kijima("ii", 2.0, 1.5).mcf(100.0, method="simulation", **how)
    for beta in (0.5, 0.9, 1.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _kijima("ii", 2.0, beta).mcf(100.0, method="simulation", **how)


# -- the gap from an age -----------------------------------------------------
def _weibull(beta):
    # H = x**beta, and its inverse
    return (
        lambda x: (Decimal(beta) * x.ln()).exp(),
        lambda H: (H.ln() / Decimal(beta)).exp(),
    )


def _log_logistic(beta):
    H, inverse = _weibull(beta)
    return (
        lambda x: (1 + H(x)).ln(),
        lambda h: inverse(h.exp() - 1),
    )


RATIOS = ("1e-9", "9.99e-7", "1.001e-6", "9.99e-4", "1.001e-3", "0.01")


@pytest.mark.parametrize(
    "life, params, exact",
    [
        (sp.Weibull, [1.0, 1.5], _weibull("1.5")),
        (sp.Weibull, [1.0, 1.0], _weibull("1")),
        (sp.Weibull, [1.0, 0.75], _weibull("0.75")),
        (sp.LogLogistic, [1.0, 1.5], _log_logistic("1.5")),
    ],
)
@pytest.mark.parametrize("age", ["1e8", "1e12", "1e17", "1e100"])
def test_the_gap_is_right_on_both_sides_of_the_join(life, params, exact, age):
    # The hazard is integrated over gaps below a millionth of the age (a
    # thousandth, for the hazard used up), and its integral H inverted above.
    H, _ = exact
    model = life.from_params(params)
    with localcontext() as context:
        context.prec = 80
        v = Decimal(age)
        ratios = [Decimal(r) for r in RATIOS]
        gaps = [v * r for r in ratios]
        energy = [H(v + gap) - H(v) for gap in gaps]
    gaps, energy = np.array(gaps, float), np.array(energy, float)
    ages = np.full(gaps.size, float(age))
    found = conditional_gaps_from_energy(model, ages, energy)
    np.testing.assert_allclose(found, gaps, rtol=1e-8)
    np.testing.assert_allclose(
        hazard_gained(model, ages, gaps), energy, rtol=1e-8
    )


@pytest.mark.parametrize(
    "model, gap",
    [
        (sp.Exponential.from_params([0.5]), 2.0),
        (sp.Weibull.from_params([4.0, 1.0]), 4.0),
        (sp.Gamma.from_params([2.0, 0.25]), 4.0),
        (sp.Weibull.from_params([4.0, 1.5]), 0.0),
        (sp.Rayleigh.from_params([2.0]), 0.0),
        (sp.Normal.from_params([5.0, 1.0]), 0.0),
        (sp.Weibull.from_params([4.0, 0.5]), np.inf),
        (sp.LogNormal.from_params([1.0, 0.8]), np.inf),
        (sp.LogLogistic.from_params([2.0, 1.5]), np.inf),
        # (its rate overflows on the way: that is not a hazard that rises)
        (sp.InverseGaussian.from_params([2.0, 8.0]), 1.0),
    ],
)
def test_the_gap_from_an_age_past_the_largest_number(model, gap):
    # A gap of one unit of hazard: 1 / the rate that the lifetime tends to
    for age in (np.inf, LARGEST, 1e200):
        found = conditional_gaps(model, age, np.exp(-1.0))
        if gap == np.inf:
            assert found > 1e80
        else:
            assert found == pytest.approx(gap, rel=1e-6, abs=1e-60)
    x = np.array([0.0, 1.0])
    gained = hazard_gained(model, np.array([np.inf]), x)
    want = 0.0 if gap == np.inf else np.inf if gap == 0.0 else 1.0 / gap
    np.testing.assert_allclose(gained, [0.0, want], rtol=1e-6, atol=1e-80)


def test_a_whole_number_lifetime():
    # Geometric: each step fails with chance 0.3, at any age
    model = sp.Geometric.from_params([0.3])
    u = np.random.default_rng(0).random(500)
    young = conditional_gaps(model, np.zeros(500), u)
    for age in (1e18, 1e300, np.inf):
        old = conditional_gaps(model, np.full(500, age), u)
        np.testing.assert_array_equal(old, young)


def test_a_mixture_far_into_its_life():
    # The longer-lived half is all that is left, at its rate of 0.1
    model = sp.MixtureModel.from_params(
        sp.Exponential, [[0.1], [1.0]], w=[0.5, 0.5]
    )
    far = np.array([1e3, 1e17, 1e100])
    np.testing.assert_allclose(model.hf(far), 0.1)
    u = np.exp(-np.ones(3))
    np.testing.assert_allclose(conditional_gaps(model, far, u), 10.0)
    for age in far:
        one = conditional_gaps(model, np.array([age]), u[:1])
        np.testing.assert_allclose(one, 10.0)


# -- what else reads it ------------------------------------------------------
def test_an_old_unit_ahead_and_the_residuals():
    # 80 failures a unit of time apart: an age of 1e38 under q = 3
    x = np.arange(1.0, 81.0)
    model = _kijima("ii", 3.0, 1.0)
    data = event_data(rc.HPP.fit(x, np.ones(80)))
    gained = rc.GeneralizedRenewal._rescaled_increments(model, data)
    np.testing.assert_allclose(gained, 1.0)
    state = model._state_of(None, [x], np.array([80.5]))
    assert state.age[0] > 1e37
    ahead = np.array([0.5, 2.0, 10.0])
    sf = model.next_failure_sf(ahead, states=state)
    np.testing.assert_allclose(np.ravel(sf), np.exp(-ahead))
    median = model.next_failure_qf(0.5, states=state)
    np.testing.assert_allclose(np.ravel(median), np.log(2.0))


# -- a next event that cannot be found ---------------------------------------
def test_a_sequence_whose_next_event_is_unknown():
    def step(idx, u):
        times[idx] += 1.0
        return np.where((idx == 1) & (times[idx] > 3), np.nan, 1.0)

    times = np.zeros(3)
    rng = np.random.default_rng(0)
    run = simulate_sequences(step, 3, rng, close=np.full(3, 10.5))
    assert run.lost_from == 3.0
    assert not run.stalled and not run.hit_max_events
    assert np.isfinite(run.x).all()
    np.testing.assert_array_equal(np.bincount(run.i[run.c == 0]), [10, 3, 10])
    times[:] = 0.0
    with pytest.raises(ValueError, match="could not be calculated"):
        simulate_sequences(step, 3, rng, count=np.full(3, 5))


def test_an_unknown_hazard_gives_nan_and_says_so():
    # A lifetime whose hazard is not a number past the age of 1e6: with
    # q = 1000 a unit passes it at its second or third failure
    life = sp.CustomDistribution(
        "Short sighted",
        lambda x, rate: rate * x + 0.0 * anp.sqrt(1e6 - x),
        ["rate"],
        ((0, None),),
        (0, np.inf),
    )
    model = rc.GeneralizedRenewal.from_params(
        [1.0], 1000.0, kijima="ii", dist=life
    )
    t = np.array([0.001, 20.0])
    with pytest.warns(UserWarning, match="could not be calculated"):
        count = model.mcf(t, method="simulation", items=50, random_state=1)
    assert np.isnan(count[1])
    state = model.states(age=[0.0])
    with pytest.raises(ValueError, match="Ask for a shorter time ahead"):
        model._simulate_from_states(state, 20.0, 50, 1)
