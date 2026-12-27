"""The expected count of ARA and ARI with a memory of several failures, and
the chance of each count (``recurrent/renewal/_memory_counts.py``)."""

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
from surpyval.recurrent.renewal import _memory_counts as mc
from surpyval.recurrent.renewal import _repair_counts as rc
from surpyval.recurrent.renewal._ahead_counts import expected_ahead

X = np.array([2.0, 5.0, 10.0, 20.0, 40.0])
#: (the fitters are instances, which mypy reads as their classes)
ARA_: Any = ARA
ARI_: Any = ARI
KIJIMA_: Any = GeneralizedRenewal
#: Twice the change at which a count has settled.
CLOSE = 2 * mc.TOL
LIVES: dict[str, Any] = {
    "Weibull": (sp.Weibull, [10.0, 3.0]),
    "Weibull, infinite hazard at 0": (sp.Weibull, [10.0, 0.5]),
    "LogNormal": (sp.LogNormal, [2.0, 0.5]),
    "Gamma": (sp.Gamma, [2.0, 0.2]),
    "LogLogistic": (sp.LogLogistic, [10.0, 3.0]),
    "ExpoWeibull": (sp.ExpoWeibull, [8.0, 1.5, 0.6]),
}
BASELINES: dict[str, Any] = {
    "CrowAMSAA": (CrowAMSAA, [10.0, 1.8]),
    "Duane": (Duane, [1.5, 0.1]),
    "CoxLewis": (CoxLewis, [-2.0, 0.05]),
    "CrowAMSAA, falling": (CrowAMSAA, [1.0, 0.6]),
    "CoxLewis, falling": (CoxLewis, [0.7, -0.1]),
}
MODELS: dict[str, Any] = {
    **{
        f"ARA, {name}": ARA_.from_params(p, 0.4, m=3, dist=d)
        for name, (d, p) in LIVES.items()
    },
    **{
        f"ARI, {name}": ARI_.from_params(p, 0.4, m=3, baseline=b)
        for name, (b, p) in BASELINES.items()
    },
}


#: Failures close to one time, few of them early on: what a failure leaves
#: matters far more than the failures expected around it would say.
SHARP: Any = ARA_.from_params([10.0, 8.0], 0.5, m=2)


def count(model, x=X):
    value, change = rc.expected_count(model, np.asarray(x, dtype=float))
    assert change <= mc.TOL
    return value


# -- against other calculations ----------------------------------------------


def by_grid(total, rate, rho, x, cells, ari):
    """The count at ``x`` with a memory of two failures, by the trapezium
    rule for the density of a failure at ``t`` whose last was at ``s``."""
    t = np.linspace(0.0, x, cells + 1)
    w = np.full(cells + 1, x / cells)
    w[[0, -1]] /= 2
    q = 1.0 - rho
    mark = rate(t) if ari else t

    def next_failure(j, older):
        """The density at every ``t`` (rows) after a failure at ``t[j]``."""
        reduction = rho * (mark[j] + q * older)
        if ari:
            h = np.maximum(rate(t)[:, None] - reduction, 0.0)
            gain = (total(t) - total(t[j]))[:, None] - reduction * (
                t[:, None] - t[j]
            )
        else:
            age = np.maximum(t[:, None] - reduction, 0.0)
            h, gain = rate(age), total(age) - total(t[j] - reduction)
        return np.where(t[:, None] >= t[j], h * np.exp(-gain), 0.0)

    first = rate(t) * np.exp(-total(t))
    after = np.zeros((cells + 1, cells + 1))  # (at t, the last at s)
    for j in range(cells + 1):
        # the older failure anywhere before, and none
        k = np.arange(j + 1)
        older = w[k].copy()
        older[-1] = x / cells / 2 if j else 0.0
        ahead = next_failure(j, mark[k])
        after[:, j] = ahead[:, :-1] @ (after[j, :j] * older[:-1])
        after[:, j] += next_failure(j, np.zeros(1))[:, 0] * first[j]
        # (the end of the integral is the value at t[j] itself)
        last = older[-1] * ahead[:, -1]
        after[:, j] += last * after[j, j] / (1.0 - last[j])
    density = first.copy()
    for i in range(1, cells + 1):
        s = w[: i + 1].copy()
        s[-1] = x / cells / 2
        density[i] += after[i, : i + 1] @ s
    return w @ density


@pytest.mark.parametrize("fitter, shape", [(ARA_, 2.0), (ARI_, 2.0)])
@pytest.mark.parametrize("rho", [0.2, 0.7])
def test_a_memory_of_two_against_a_grid(fitter, shape, rho):
    model = fitter.from_params([10.0, shape], rho, m=2)
    coarse, fine = (
        by_grid(
            lambda t: (t / 10.0) ** shape,
            lambda t: shape / 10.0 * (t / 10.0) ** (shape - 1),
            rho,
            25.0,
            cells,
            fitter is ARI_,
        )
        for cells in (120, 240)
    )
    exact = fine + (fine - coarse) / 3
    assert abs(exact - fine) < 2e-3
    np.testing.assert_allclose(count(model, [25.0]), exact, rtol=5e-5)


def by_failures(total, rate, rho, x):
    """The chances of a first, a second and a third failure by ``x`` under
    ARA with a memory of two, summed: Gauss quadrature over the first two."""
    node, weight = np.polynomial.legendre.leggauss(200)
    s = x * (node + 1) / 2
    first = rate(s) * np.exp(-total(s)) * weight * x / 2
    left = np.exp(total((1 - rho) * s) - total(x - rho * s))
    found = 1 - np.exp(-total(x)) + first @ (1 - left)
    for s_j, first_j in zip(s, first):
        t = s_j + (x - s_j) * (node + 1) / 2
        age, start = t - rho * s_j, (1 - rho) * s_j
        second = rate(age) * np.exp(total(start) - total(age)) * weight
        reduction = rho * (t + (1 - rho) * s_j)
        left = np.exp(total(t - reduction) - total(x - reduction))
        found += first_j * (x - s_j) / 2 * (second @ (1 - left))
    return found


@pytest.mark.parametrize("before", [[], [4.0, 6.0, 7.0]])
@pytest.mark.parametrize(
    "x, others", [(8.0, 1e-9), (10.0, 1e-8), (12.3, 1e-6)]
)
def test_a_sharp_life_against_its_first_failures(x, others, before):
    """Wherever the cells end. (``others`` allows for a fourth failure.)"""
    exact = by_failures(
        lambda t: (t / 10.0) ** 8, lambda t: 0.8 * (t / 10.0) ** 7, 0.5, x
    )
    solver = rc.memory_solver(SHARP, x)
    found = solver.march(np.array([*before, x]), 5)[-1]
    assert abs(found - exact) < others + 5e-7


@pytest.mark.parametrize(
    "model",
    [MODELS["ARA, Weibull"], MODELS["ARI, CrowAMSAA, falling"], SHARP],
)
def test_a_memory_of_one_against_its_own_solver(model):
    fitter = ARA_ if model.kind.startswith("ARA") else ARI_
    params = model.model.params
    # (by 40 the sharp one expects thousands)
    x = X[:4]
    one = fitter.from_params(params, 0.4, m=1)
    found, change = mc.settled(
        lambda level: rc.memory_solver(one, 20.0).march(x, level), 0.0
    )
    assert change <= mc.TOL
    np.testing.assert_allclose(found, count(one, x), rtol=CLOSE, atol=CLOSE)


@pytest.mark.parametrize("fitter, shape", [(ARA_, 3.0), (ARI_, 1.8)])
def test_a_long_memory_against_a_full_one(fitter, shape):
    # 0.35^18 = 6e-9: nothing is left of the first to be forgotten
    long, full = (
        fitter.from_params([10.0, shape], 0.65, m=m) for m in (18, np.inf)
    )
    assert rc._by_memory(long) and not rc._by_memory(full)
    np.testing.assert_allclose(count(long), count(full), rtol=CLOSE)


def test_an_exponential_life_ignores_the_memory():
    model = ARA_.from_params([0.3], 0.4, m=3, dist=sp.Exponential)
    np.testing.assert_allclose(count(model), 0.3 * X, rtol=CLOSE)


@pytest.mark.parametrize("name", MODELS)
def test_calculated_and_simulated_counts_agree(name):
    """To 4 standard errors at each time, from 4000 systems: of the
    corrected estimate, whose own check is in ``test_repair_counts``."""
    model = MODELS[name]
    value, error, _ = rc.corrected_simulation(model, X, 4000, 2026)
    assert np.all(np.abs(value - count(model)) <= 4 * error + 1e-4)


# -- properties --------------------------------------------------------------


@pytest.mark.parametrize("name", ["ARA, Weibull", "ARI, CrowAMSAA, falling"])
def test_the_horizon_does_not_move_an_answer(name):
    model = MODELS[name]
    alone = np.array([count(model, [x])[0] for x in X])
    np.testing.assert_allclose(count(model), alone, rtol=CLOSE, atol=CLOSE)


@pytest.mark.parametrize(
    "model",
    [
        MODELS["ARA, Weibull, infinite hazard at 0"],
        MODELS["ARA, LogNormal"],
        MODELS["ARI, CrowAMSAA"],
        MODELS["ARI, CoxLewis, falling"],
        SHARP,
    ],
)
def test_many_times_are_read_off_a_curve(model, monkeypatch):
    x = np.linspace(0.0, 40.0, 401)
    curve = count(model, x)
    assert np.all(np.diff(curve) >= 0)
    some = np.r_[3, 47:401:59]
    monkeypatch.setattr(mc.MemoryCount, "_curve", None)
    each = count(model, x[some])
    np.testing.assert_allclose(curve[some], each, rtol=CLOSE, atol=CLOSE)


def test_a_curve_gets_to_its_end(monkeypatch):
    # A cell to the last of the times that was a little too wide was tried
    # again, as wide, until the curve was given up: 300 cells for the 50 of
    # the others, and then one for each time. Whether that came up depended
    # on the processor, so the count here is t + sin(t).
    solver = rc.memory_solver(MODELS["ARA, LogNormal"], 40.0)
    unit = solver._state(0.0, None)
    cells = []

    def cell(held, a, b, least, nodes):
        cells.append((a, b))
        return [(unit[0], unit[2], np.array([b + np.sin(b) - a - np.sin(a)]))]

    monkeypatch.setattr(solver, "_cell", cell)
    monkeypatch.setattr(solver, "_first_cell", lambda *_: 0.3)
    monkeypatch.setattr(solver, "_living", lambda source, t: unit)
    monkeypatch.setattr(
        solver, "_slopes", lambda source, t: (1.0 + np.cos(t), -np.sin(t))
    )
    for last in np.linspace(5.0, 40.0, 701):
        cells.clear()
        times = np.linspace(0.0, last, 401)
        found = solver._curve(times, 3)
        np.testing.assert_allclose(found, times + np.sin(times), atol=1e-4)
        assert len(cells) < 200


@pytest.mark.parametrize("name", ["ARA, LogNormal", "ARI, CrowAMSAA"])
def test_the_start_can_be_one_of_the_times(name, monkeypatch):
    # The step after it was as long as the time gone by, 0, and never ended
    x = np.array([0.0, 5.0, 20.0])
    solver = rc.memory_solver(MODELS[name], 20.0)
    later = solver.march(x[1:], 2)
    whole, cells = solver._cell, []

    def cell(*args):
        cells.append(args)
        assert len(cells) < 1000
        return whole(*args)

    monkeypatch.setattr(solver, "_cell", cell)
    np.testing.assert_array_equal(solver.march(x, 2), np.r_[0.0, later])
    np.testing.assert_array_equal(solver.march(x[:1], 2), [0.0])


def test_a_cell_that_no_width_is_short_enough_for_is_given_up(monkeypatch):
    solver = rc.memory_solver(MODELS["ARA, LogNormal"], 20.0)
    monkeypatch.setattr(solver, "_cell", lambda *_: None)
    with pytest.raises(rc.NotResolved):
        solver.march(np.array([5.0, 20.0]), 2)


def test_a_count_with_corners_is_not_read_off_a_curve():
    """Uniform lives: none fail before 2, and none are left at 12."""
    model = ARA_.from_params([2.0, 12.0], 0.5, m=2, dist=sp.Uniform)
    x = np.linspace(0.0, 14.0, 141)
    solver = rc.memory_solver(model, 14.0)
    assert solver._curve(x[1:], 2) is None
    # (at the finest level: with corners the error of one in the middle is
    # itself 1e-4 to 3e-4, and which depends on the processor)
    finest = len(mc.LEVELS) - 1
    many = solver.counts(x[1:], finest)
    some = np.array([29, 69, 109, 139])
    few = solver.counts(x[1:][some], finest)
    np.testing.assert_allclose(many[some], few, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("unit", [1e-3, 1e4])
@pytest.mark.parametrize("fitter, shape", [(ARA_, 2.0), (ARI_, 0.6)])
def test_the_unit_of_time_does_not_move_an_answer(fitter, shape, unit):
    one, other = (
        fitter.from_params([10.0 * u, shape], 0.4, m=3) for u in (1.0, unit)
    )
    np.testing.assert_allclose(
        count(other, X * unit), count(one), rtol=CLOSE, atol=CLOSE
    )


def test_an_offset_life_and_a_bounded_one():
    # none before the start of the support, and as many as any system can
    # have near the end of it
    model = ARA_.from_params([5.0, 10.0], 0.5, m=2, dist=sp.Uniform)
    x = np.array([4.9, 5.5, 9.0, 12.0])
    found, change = rc.expected_count(model, x)
    assert found[0] == 0.0 and found[1] == pytest.approx(0.1, abs=1e-5)
    value, error, _ = rc.corrected_simulation(model, x, 4000, 2026)
    assert np.all(np.abs(value - found) <= 4 * error + max(change, 1e-4))


# -- the chance of each count ------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
def test_count_probabilities_have_the_expected_count(name):
    model = MODELS[name]
    chance = model.count(20.0)
    n = np.arange(200)
    assert chance.pmf(n).sum() == pytest.approx(1.0, abs=1e-9)
    assert n @ chance.pmf(n) == pytest.approx(chance.mean, rel=2e-4)
    assert chance.mean == pytest.approx(model.mcf(20.0), rel=CLOSE)


@pytest.mark.parametrize("fitter, shape", [(ARA_, 2.0), (ARI_, 0.8)])
def test_a_failure_not_yet_forgotten_leaves_the_chances_alone(fitter, shape):
    """The second gap follows one failure, whatever the memory: the
    chances of one and two failures are those of ``m = 1``, which another
    solver has. And those of up to four are the same with 3 and 5."""
    one, three, five = (
        fitter.from_params([10.0, shape], 0.4, m=m).count([10.0, 30.0])
        for m in (1, 3, 5)
    )
    np.testing.assert_allclose(three.cdf(1), one.cdf(1), atol=3e-5)
    for k in (2, 3):
        np.testing.assert_allclose(three.cdf(k), five.cdf(k), atol=5e-5)
    assert np.any(np.abs(three.cdf(2) - one.cdf(2)) > 1e-3)


@pytest.mark.parametrize("fitter, shape", [(ARA_, 2.0), (ARI_, 0.8)])
@pytest.mark.filterwarnings("error")
def test_count_probabilities_of_a_memory_as_good_as_full(fitter, shape):
    model = fitter.from_params([10.0, shape], 0.6, m=60)
    assert not rc._by_memory(model) and rc.memory_solver(model, 1.0).whole
    chance = model.count(20.0)
    n = np.arange(60)
    assert n @ chance.pmf(n) == pytest.approx(model.mcf(20.0), rel=2e-4)


FULL: dict[str, Any] = {
    "Kijima II": KIJIMA_.from_params([10.0, 2.0], 0.4, "ii"),
    "Kijima II, sharp": KIJIMA_.from_params([10, 8], 0.6, "ii"),
    "Kijima II, worse than old": KIJIMA_.from_params([10.0, 0.7], 1.5, "ii"),
    "Kijima II, infinite hazard at 0": KIJIMA_.from_params(
        [10.0, 0.5], 0.6, "ii"
    ),
    "ARA": ARA_.from_params([2.0, 0.4], 0.7, m=np.inf, dist=sp.LogNormal),
    "ARA, bounded": ARA_.from_params(
        [2.0, 12.0], 0.5, m=np.inf, dist=sp.Uniform
    ),
    "ARI": ARI_.from_params([10.0, 2.0], 0.3, m=np.inf),
    "ARI, falling": ARI_.from_params(
        [0.7, -0.1], 0.3, m=np.inf, baseline=CoxLewis
    ),
}


@pytest.mark.parametrize("name", FULL)
def test_the_points_against_the_solvers_of_full_memory(name):
    """Which follow the one number that is the whole past, on a grid."""
    model = FULL[name]
    x = np.array([8.0, 14.0, 25.0])
    exact, change = rc.expected_count(model, x)
    solver = rc.memory_solver(model, 25.0)
    found, moved = mc.settled(lambda level: solver.march(x, level), 0.0)
    close = CLOSE + change + moved
    np.testing.assert_allclose(found, exact, rtol=close, atol=close)
    n = np.arange(400)
    mean = model.count(14.0).pmf(n) @ n
    np.testing.assert_allclose(mean, exact[1], rtol=close, atol=close)


def test_kijima_ii_is_ara_with_full_memory():
    n = np.arange(12)
    one = FULL["Kijima II"].count(20.0).pmf(n)
    other = ARA_.from_params([10.0, 2.0], 0.6, m=np.inf).count(20.0).pmf(n)
    np.testing.assert_allclose(one, other, atol=1e-9)


def test_count_probabilities_are_poisson_for_an_exponential_life():
    model = ARA_.from_params([0.1], 0.4, m=3, dist=sp.Exponential)
    n = np.arange(20)
    np.testing.assert_allclose(
        model.count(30.0).pmf(n), poisson.pmf(n, 3.0), atol=2e-5
    )


def test_count_probabilities_are_those_of_simulated_units():
    model = MODELS["ARA, Weibull"]
    run = model.time_terminated_simulation_data(
        30, items=20_000, random_state=6
    )
    number = np.bincount(run.i[run.c == 0].astype(int), minlength=20_001)[1:]
    n = np.arange(9)
    share = np.mean(number[:, None] == n, axis=0)
    p = model.count(30.0).pmf(n)
    se = np.sqrt(np.maximum(p * (1 - p), 1e-4) / 20_000)
    assert np.all(np.abs(share - p) <= 4 * se)


# -- from a known past -------------------------------------------------------


def test_only_the_last_failures_of_the_past_matter():
    model = ARA_.from_params([10.0, 2.0], 0.4, m=2)
    span = np.array([[5.0, 20.0]])
    a, b, c = (
        expected_ahead(model, model.states(failures=[f], now=[15.0]), span)
        for f in ([1.0, 9.0, 12.0], [2.0, 4.0, 9.0, 12.0], [1.0, 8.0, 12.0])
    )
    np.testing.assert_array_equal(a, b)
    assert np.all(np.abs(a - c) > 1e-3)


# -- thinning ----------------------------------------------------------------


@pytest.mark.parametrize("sampled", [True, False])
def test_the_points_kept_have_the_moments_of_all(sampled, monkeypatch):
    if not sampled:
        monkeypatch.setattr(mc, "_from_sample", lambda F, w: None)
    rng = np.random.default_rng(8)
    y = np.sort(rng.normal(size=5000))
    F = np.vstack([y**k for k in range(9)])
    w = rng.exponential(size=5000)
    kept, weights = mc._thinned(F, w)
    assert len(kept) <= 9 and np.all(weights > 0)
    np.testing.assert_allclose(F[:, kept] @ weights, F @ w, rtol=1e-9)


def test_the_calculation_without_the_sample(monkeypatch):
    model = MODELS["ARA, Weibull"]
    expected = count(model, [10.0, 20.0])
    monkeypatch.setattr(mc, "_from_sample", lambda F, w: None)
    np.testing.assert_allclose(
        count(model, [10.0, 20.0]), expected, rtol=CLOSE
    )


# -- where it is not resolved ------------------------------------------------


def test_what_is_too_large_to_calculate_is_simulated(monkeypatch):
    monkeypatch.setattr(mc, "_MOST_MOMENTS", (2, 2))
    model = MODELS["ARA, Weibull"]
    with pytest.warns(UserWarning, match="simulated instead"):
        found = model.mcf(20.0)
    assert found == pytest.approx(model.mcf(20.0, items=5000), rel=0.05)
    with pytest.raises(ValueError, match="could not be calculated"):
        model.mcf(20.0, method="exact")
    with pytest.raises(ValueError, match="could not be calculated"):
        model.count(20.0)


def test_more_failures_than_a_history_has_are_not_followed(monkeypatch):
    monkeypatch.setattr(mc, "_MOST_FAILURES", 3)
    solver = rc.memory_solver(MODELS["ARA, Weibull"], 40.0)
    assert solver.march(np.array([10.0]), 1)[0] < 3
    with pytest.raises(rc.NotResolved):
        solver.march(np.array([40.0]), 1)


def test_a_refinement_that_cannot_be_made_is_checked_against_a_coarser():
    def solve(level):
        if level > 1:
            raise rc.NotResolved
        return np.array([1.0 - 0.1 * (level == 0)])

    found, change = mc.settled(solve, 0.0)
    assert found[0] == 1.0 and change == pytest.approx(0.1)


def test_two_answers_that_agree_by_chance_have_not_settled():
    answers = [2.0, 1.5, 1.2, 1.2, 1.1, 1.1, 1.1]
    found, change = mc.settled(lambda k: np.array([answers[k]]), 0.0)
    assert found[0] == 1.1 and change == 0.0
    # (the change before is what is left when there is no more to try)
    answers = [2.0, 1.5, 1.2, 1.2]

    def solve(level):
        if level > 3:
            raise rc.NotResolved
        return np.array([answers[level]])

    found, change = mc.settled(solve, 0.0)
    assert found[0] == 1.2 and change == pytest.approx(0.3 / 1.5 / 3 * 1.25)


def test_a_count_that_never_settles_is_as_good_as_its_answers_agree():
    # errors of 1e-4 or so at every level, whose last moves are smaller than
    # the last error by chance (as a repaired Uniform's were on one processor)
    off = np.array([90.0, 9.0, -4.0, -1.0, 2.6, 1.5, 2.4, 1.7, 2.6]) * 1e-4
    found, change = mc.settled(lambda k: np.array([1.0 + off[k]]), 0.0)
    assert found[0] == 1.0 + off[-1] and len(mc.LEVELS) == len(off)
    assert change == pytest.approx(1.1e-4 / 1.00015, rel=1e-3)
    off[4] = -2.0e-4  # (one of the last five)
    found, change = mc.settled(lambda k: np.array([1.0 + off[k]]), 0.0)
    assert change == pytest.approx(4.6e-4, rel=1e-3)


def test_a_count_that_did_not_settle_warns(monkeypatch):
    monkeypatch.setattr(mc, "LEVELS", mc.LEVELS[:4])
    model = ARA_.from_params([10.0, 2.0], 0.1, m=5)
    with pytest.warns(UserWarning, match="did not settle.*accurate to about"):
        model.mcf(60.0)
