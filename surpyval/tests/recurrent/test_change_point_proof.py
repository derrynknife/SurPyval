"""The proof that a ``ChangePoint`` fit is the best over every time and every
parameter (``parametric/_change_point_proof.py``), against the likelihood
written out here at points drawn at random and by a separate search. The seeds
were fixed before the results were seen."""

import copy

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval.recurrent import (
    ChangePoint,
    CoxLewis,
    GoelOkumoto,
    YamadaDelayedS,
)
from surpyval.recurrent._maximum_checks import _change_check
from surpyval.recurrent.parametric._change_point_proof import (
    Times,
    _convex,
    cover,
    no_best_change,
    prove_change,
    times_of,
    value_at,
)
from surpyval.recurrent.parametric._change_point_search import ChangeTimes
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

SEED = 20261226


def failures(rng):
    """The failures of one system watched from ``start`` to ``end``, their
    rate changing about the middle one."""
    n = int(rng.choice([7, 9, 14, 30]))
    start = 0.0 if rng.random() < 0.5 else 5.0
    x = np.sort(100 * rng.random(n) ** rng.choice([0.7, 1.0, 1.5]))
    half = x[n // 2]
    x = np.where(x > half, half + rng.choice([0.3, 1.0]) * (x - half), x)
    end = x[-1] + (rng.exponential(8.0) if rng.random() < 0.7 else 0.0)
    return start + x, start, start + end


def data_of(x, start, end):
    ended = int(end > x[-1])
    return handle_xicn(
        np.append(x, end) if ended else x,
        c=[0] * x.size + [1] * ended,
        tl=start,
        as_recurrent_data=True,
    )


def log_likelihood(x, start, end, tau, b, c, late=None):
    """At ``b`` before the change and ``c`` after it, either sign (both the
    same), the scale at its best; ``late`` marks the later failures."""
    late = x > tau if late is None else late
    n = x.size
    log_rate = np.where(
        late, np.log(abs(c)) - b * tau - c * (x - tau), np.log(abs(b)) - b * x
    )
    # (over the start's, or the end's where the rate rises)
    top = -b * tau - c * (end - tau)
    expected = np.log(abs(np.expm1(top + b * start))) - b * start
    return log_rate.sum() + n * (np.log(n) - expected) - n


def test_the_formula_is_the_likelihood():
    rng = np.random.default_rng([SEED, 1])
    for _ in range(30):
        x, start, end = failures(rng)
        ends = ChangeTimes(CoxLewis, data_of(x, start, end)).stretches
        at = times_of(x, start, end, ends, True)
        v = rng.exponential(3.0, at.tau.size)
        value = value_at(at, v)
        for k in rng.integers(0, at.tau.size, 6):
            tau = at.tau[k]
            sign = -1 if at.rises[k] else 1
            # The best share of v before the change, by a grid
            p = np.linspace(0, 1, 4003)[1:-1]
            grid = [
                log_likelihood(
                    x,
                    start,
                    end,
                    tau,
                    sign * v[k] * q / (tau - start),
                    sign * v[k] * (1 - q) / (end - tau),
                )
                for q in p
            ]
            assert value[k] == pytest.approx(max(grid), abs=1e-4)
            assert value[k] >= max(grid) - 1e-9


@pytest.mark.parametrize("base", [GoelOkumoto, CoxLewis], ids=lambda b: b.name)
def test_an_estimated_change_is_proven_the_best(base):
    rng = np.random.default_rng([SEED, 2])
    proven = 0
    for _ in range(18):
        x, start, end = failures(rng)
        try:
            model = ChangePoint(base).fit(data_of(x, start, end))
        except NoFiniteMaximumError:
            assert base is GoelOkumoto
            continue
        # (on request: it takes as long as the fit)
        assert (model.maximum, model.maximum_gap) == ("not proven", None)
        check = model.maximum_check()
        assert check.status == "proven" and model.maximum_exists
        assert "Theorems 6, 13 and 14" in check.theorem
        assert 0 <= check.gap <= 1e-6
        proven += 1
        most = -model.neg_ll() + check.gap + 1e-9
        # Any time that leaves three on each side, not only a failure's
        first, last = x[2], np.nextafter(x[-3], 0)
        for tau in rng.uniform(first, last, 12):
            signs = (1, -1) if base is CoxLewis else (1,)
            for sign in signs:
                for b in rng.exponential(0.05, 6):

                    def value(u, tau=tau, sign=sign):
                        rates = sign * np.exp(np.clip(u, -30, 5))
                        with np.errstate(all="ignore"):
                            found = log_likelihood(x, start, end, tau, *rates)
                        return -found if np.isfinite(found) else 1e9

                    here = np.log([b, b * rng.exponential(1.0)])
                    assert -value(here) <= most
                    if b > 0.1:
                        best = minimize(value, here, method="Nelder-Mead")
                        assert -best.fun <= most
    assert proven > 5


def test_a_stretch_is_highest_at_an_end():
    rng = np.random.default_rng([SEED, 3])
    for _ in range(200):
        x, start, end = failures(rng)
        k = rng.integers(1, x.size - 2)
        b, c = rng.exponential(0.05, 2) * rng.choice([-1, 1])
        late = np.arange(x.size) > k
        at = np.linspace(x[k], x[k + 1], 9)
        value = [log_likelihood(x, start, end, tau, b, c, late) for tau in at]
        assert max(value) <= max(value[0], value[-1]) + 1e-9


def test_the_ceilings_are_above_the_likelihood():
    rng = np.random.default_rng([SEED, 4])
    for _ in range(20):
        x, start, end = failures(rng)
        ends = ChangeTimes(CoxLewis, data_of(x, start, end)).stretches
        at = times_of(x, start, end, ends, True)
        # (a grid, and a finer one about its best)
        grid = np.geomspace(1e-3, 300, 400)
        for _ in range(3):
            tops = [value_at(at, np.full(at.tau.size, v)).max() for v in grid]
            best = int(np.argmax(tops))
            grid = np.linspace(grid[best - 1], grid[best + 1], 101)
        most = max(tops)
        top, better = cover(at, most, 1e-3, False)
        assert better is None and most <= top <= most + 1e-3
        top, better = cover(at, most - 0.1, 1e-3, False)
        assert top is None
        k, v = better
        assert value_at(at, np.full(at.tau.size, v))[k] > most - 0.1


def test_a_time_given():
    x = np.array([2.0, 5, 9, 12, 13, 15, 16])
    data = data_of(x, 0.0, 18.0)
    model = ChangePoint(CoxLewis, tau=9.0).fit(data)
    assert model.maximum == "verified"
    # From elsewhere the proof finds something better
    worse = model.params * [1, 1, 1.5]
    value = -model._neg_ll(worse)
    gap, (tau, params) = prove_change(CoxLewis, data, value, tau=9.0)
    assert gap is None and tau == 9.0
    assert -model._neg_ll(params) > value
    # The estimated time is no worse
    best = ChangePoint(CoxLewis).fit(data)
    assert best.neg_ll() <= model.neg_ll()


def test_what_is_not_judged():
    x = np.array([2.0, 5, 9, 12, 13, 15, 16])
    data = data_of(x, 0.0, 18.0)
    assert prove_change(YamadaDelayedS, data, -20.0, tau=9.0) is None
    assert ChangePoint(YamadaDelayedS).fit(data).maximum_gap is None
    two = handle_xicn(
        [2.0, 5, 9, 4, 12],
        i=[1, 1, 1, 2, 2],
        c=[0, 0, 1, 0, 1],
        as_recurrent_data=True,
    )
    assert prove_change(CoxLewis, two, -20.0, tau=4.5) is None


def test_a_refusal_is_proven():
    rng = np.random.default_rng([SEED, 5])
    refused = 0
    for _ in range(30):
        x = np.sort(100 * rng.random(int(rng.integers(8, 25))) ** 0.5)
        data = data_of(x, 0.0, 100.0)
        ends = ChangeTimes(GoelOkumoto, data).stretches
        try:
            model = ChangePoint(GoelOkumoto).fit(data)
        except NoFiniteMaximumError:
            refused += 1
            assert no_best_change(GoelOkumoto, data, ends)
            # A constant rate that changes, at the best of the times
            top = max(
                k * np.log(k / tau)
                + (x.size - k) * np.log((x.size - k) / (100 - tau))
                - x.size
                for a, b in ends
                for tau, k in ((a, np.sum(x <= a)), (b, np.sum(x <= a)))
            )
            for tau in ends.ravel()[:: max(1, ends.size // 8)]:
                for b, c in rng.exponential(0.03, (60, 2)):
                    value = log_likelihood(x, 0.0, 100.0, tau, b, c)
                    assert value < top
            continue
        assert model.maximum_check().status == "proven"
        assert not no_best_change(GoelOkumoto, data, ends)
    assert 3 < refused < 27


def test_a_failure_at_the_time_of_the_change():
    # Times divided by the last and multiplied by it again come back changed
    # (30.87 / 50 * 50 > 30.87), and the failure was counted after the change:
    # the ceiling, of another function, was 0.7 below the fit
    x = [16.98, 20.39, 20.63, 23.57, 28.45, 28.96, 29.06, 30.56, 30.87]
    x += [36.28, 39.04, 39.78, 39.89, 46.71, 50.0]
    model = ChangePoint(CoxLewis).fit(x, c=[0] * 14 + [1])
    assert model.maximum_check().status == "proven" and model.dist.tau == 30.87
    data = handle_xicn(x, c=[0] * 14 + [1], as_recurrent_data=True)
    value = -model.neg_ll()
    gap, better = prove_change(CoxLewis, data, value, tau=30.87)
    assert gap <= 1e-6 and better is None
    assert prove_change(CoxLewis, data, value - 1e-5, tau=30.87)[1] is not None
    # A fit that has less by the proof's own likelihood is not of these data
    fit = (30.87, model.params)
    assert prove_change(CoxLewis, data, value, tau=30.87, fit=fit) == (
        gap,
        None,
    )
    over = prove_change(CoxLewis, data, value + 0.7, tau=30.87, fit=fit)
    assert over == (None, None)


@pytest.mark.parametrize("x", [[5, 9, 12, 20], [5, 5, 9, 12, 20]])
def test_a_burst_at_the_change_has_no_best_fit(x):
    c = [0] * (len(x) - 1) + [1]
    with pytest.raises(NoFiniteMaximumError, match="a burst of failures"):
        ChangePoint(CoxLewis, tau=5.0).fit(x, c=c)
    # The likelihood written out, with beta growing: it has no top
    early, late = np.array([v for v in x[:-1] if v <= 5]), [9.0, 12.0]
    value = []
    for beta in (10.0, 1e3, 1e5):
        ratio = 5.0 / (15.0 * (beta * 5.0))
        n = early.size + 2
        v = beta * (5.0 + ratio * 15.0)
        logs = beta * (early - 5.0).sum()
        logs += sum(beta * ratio * (t - 5.0) + np.log(ratio) for t in late)
        whole = (np.exp(v - 5.0 * beta) - np.exp(-5.0 * beta)) / beta
        value.append(logs - n * np.log(whole))
    assert np.all(np.diff(value) > 4.0)
    # A failure before the change is enough for a best fit
    model = ChangePoint(CoxLewis, tau=5.0).fit([3, *x], c=[0, *c])
    assert model.maximum == "verified"


def test_the_best_share_where_the_roots_are_far_apart():
    # Late failures next to the time watched to: one of the two shares is next
    # to 0, and the highest value was off by 1e-7. Against 50 digits
    mpmath = pytest.importorskip("mpmath")
    rng = np.random.default_rng(20261226)
    with mpmath.workdps(50):
        for _ in range(200):
            n1, n2 = (int(n) for n in rng.integers(1, 30, 2))
            a1, a2 = n2 + n1 * rng.random(), n2 * 10 ** rng.uniform(-11, 0)
            v = 10 ** rng.uniform(-3, 12)
            row = (0.0, n1, n2, a1, a2, 0.0, False)
            at = Times(*(np.array([part]) for part in row))
            found, _, size = _convex(at, np.array([v]))
            d = mpmath.mpf(v) * (mpmath.mpf(a1) - mpmath.mpf(a2))
            root = mpmath.sqrt((n1 + n2 + d) ** 2 - 4 * d * n1)
            p = 2 * n1 / (n1 + n2 + d + root)
            best = n1 * mpmath.log(p) + n2 * mpmath.log(1 - p)
            best -= v * (p * mpmath.mpf(a1) + (1 - p) * mpmath.mpf(a2))
            assert abs(best - float(found[0])) < 8 * 2.3e-16 * float(size[0])


def test_a_change_that_is_not_the_best_is_beaten():
    x = [1, 3, 4, 9, 11, 12, 13, 14, 15]
    model = ChangePoint(CoxLewis).fit(x)
    best = -model.neg_ll()
    moved = copy.copy(model)
    moved.params = np.asarray(model.params) * [1.0, 1.0, 1.3]
    check = _change_check(moved, handle_xicn(x, as_recurrent_data=True))
    assert check.status == "beaten" and "tau = " in check.why
    value = -float(model._neg_ll(moved.params)) + check.by
    assert value <= best + 1e-6
