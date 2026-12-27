"""The proofs that an ``InflectionS`` fit is the best, by likelihood and by
least squares, or that there is none (``parametric/_inflection_cover.py``),
against curves written out here and drawn at random over all shapes. The seeds
were fixed before the results were seen."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import EffortClock, GoelOkumoto, InflectionS
from surpyval.recurrent.parametric import _inflection_cover as cover
from surpyval.recurrent.parametric._growth_proof import CLOSE_WITHIN
from surpyval.recurrent.parametric._shape_cover import watch_of
from surpyval.recurrent.parametric.inflection_s import _hyperbola
from surpyval.tests.recurrent.test_growth_proof import data_of, history
from surpyval.utils.model_data import event_data
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

mp = pytest.importorskip("mpmath")

SEED = 20261226


def shapes(rng, size, last):
    """``b`` and ``psi`` all over: near a constant rate, a hyperbola, a rising
    rate, steps."""
    b = 10 ** rng.uniform(-4, 2.5, size)
    kind = rng.integers(0, 3, size)
    psi = np.where(
        kind == 0,
        np.exp(np.minimum(b * rng.uniform(-0.2, 1.5, size), 300)),
        np.where(
            kind == 1,
            -1 + 10 ** rng.uniform(-9, 1, size),
            -1 + b * 10 ** rng.uniform(-2, 2, size),
        ),
    )
    return b / last, psi


def curve(t, b, psi):
    """The curve at ``t`` (columns), to a scale, for each shape (rows)."""
    b, psi = b[:, None], psi[:, None]
    fall = np.exp(-b * t)
    slowed = np.where(
        psi < 0, (1 + psi) + psi * np.expm1(-b * t), 1 + psi * fall
    )
    return -np.expm1(-b * t) / slowed, slowed


def log_likelihoods(rows, b, psi):
    """At each shape, the scale at its best, without the counts' factorials."""
    a, z = (np.array([r[k] for r in rows], dtype=float) for k in (1, 2))
    n = np.array([1 if r[3] is None else r[3] for r in rows], dtype=float)
    timed = np.array([r[3] is None for r in rows])
    with np.errstate(all="ignore"):
        high, slowed = curve(z, b, psi)
        rise = high - curve(a, b, psi)[0]
        scale = n.sum() / rise.sum(axis=1, keepdims=True)
        rate = np.log(b * (1 + psi))[:, None] - b[:, None] * z
        rate = rate - 2 * np.log(slowed)
        terms = np.where(
            timed,
            rate + np.log(scale),
            np.where(n > 0, n * np.log(scale * rise), 0.0),
        )
        value = terms.sum(axis=1) - n.sum()
        # (a rise with no digits left says nothing)
        sound = np.all(rise > 1e-6 * high, axis=1)
    return value[np.isfinite(value) & sound]


def constant(rows):
    from scipy.special import gammaln

    return sum(gammaln(n + 1) for *_, n in rows if n)


def seen(rows):
    return any(n is None or n > 0 for *_, n in rows)


# ---------------------------------------------------------------------------
# The parts of the argument
# ---------------------------------------------------------------------------
def test_the_two_charts_are_the_rate():
    rng = np.random.default_rng([SEED, 1])
    for _ in range(40):
        b, psi = float(np.exp(rng.normal())), float(rng.uniform(-0.99, 6))
        first = float(rng.choice([0.0, 0.3]))
        t = np.sort(first + (1 - first) * rng.random(5))
        whole = InflectionS.cif(1.0, 1, b, psi) - InflectionS.cif(
            first, 1, b, psi
        )
        rate = InflectionS.log_iif(t, 1, b, psi) - np.log(whole)
        places = [cover._place(b, psi, first)]
        if psi > 0:
            places.append((cover.Late, np.array([b, np.log(psi)])))
        for chart, z in places:
            zero = 0.0 if chart is cover.Late else first
            z = z[None]
            at = np.append(t, [first, 1.0]) - zero
            knots = chart.knots(z, at)[0][0]
            mass = chart.spans(z, np.array([1 - first]))[0][0, 0]
            mass += chart.line(z, np.array([first]))[0, 0]
            mass -= knots[-2] + knots[-1]
            here = chart.line(z, t)[0] - 2 * knots[:-2]
            np.testing.assert_allclose(here - mass, rate, atol=1e-9)
            back = cover._back(chart, z[0], first)
            np.testing.assert_allclose(back, [b, psi], rtol=1e-7)


@pytest.mark.parametrize("chart", [cover.Late, cover.Early])
def test_the_slopes_and_the_bends(chart):
    # The slopes against differences, and convex or concave between any two
    # places, to 40 digits
    def exact(name, z, t):
        x, y = z
        if chart is cover.Late:
            if name == "knots":
                return mp.log(mp.exp(x * t) + mp.exp(y))
            return mp.log(mp.expm1(x * t) / x)
        k = mp.sqrt(x)
        S = mp.sinh(k * t) / k
        return mp.log(S if name == "spans" else mp.cosh(k * t) + y * S)

    rng = np.random.default_rng([SEED, 2])
    with mp.workdps(40):
        for _ in range(150):
            t = float(rng.random())
            p, q = np.exp(rng.uniform(-6, 5, (2, 2)))
            for name in ("knots", "spans"):
                value, slope = getattr(chart, name)(p[None], np.array([t]))
                one = exact(name, [mp.mpf(v) for v in p], mp.mpf(t))
                assert value[0, 0] == pytest.approx(float(one), abs=1e-11)
                for j in range(2):
                    n = [int(j == k) for k in range(2)]
                    true = mp.diff(
                        lambda a, b, name=name: exact(name, (a, b), t),
                        tuple(p.tolist()),
                        tuple(n),
                    )
                    assert slope[0, 0, j] == pytest.approx(
                        float(true), rel=1e-8, abs=1e-12
                    )
                middle = [(mp.mpf(a) + mp.mpf(b)) / 2 for a, b in zip(p, q)]
                two = exact(name, [mp.mpf(v) for v in q], mp.mpf(t))
                bend = exact(name, middle, mp.mpf(t)) - (one + two) / 2
                assert (bend < 1e-30) if chart.convex else (bend > -1e-30)


def _problem(rng):
    while True:
        rows = history(rng)
        if seen(rows):
            break
    data = data_of(rows)
    s = data.split_for_nhpp_likelihood()
    watch = watch_of(s)
    return rows, data, s, watch, float(watch.start.min())


def test_the_ceilings_are_above_the_likelihood():
    rng = np.random.default_rng([SEED, 3])
    fell = tails = 0
    for _ in range(30):
        rows, data, s, watch, first = _problem(rng)
        for chart, zero in ((cover.Late, 0.0), (cover.Early, first)):
            of = cover.Likely(chart, watch, zero)
            cells = np.exp(rng.uniform(-3, 3, (60, 1, 2)))
            cells = cells * (
                1 + rng.random((60, 3, 2)) * rng.random((60, 1, 1))
            )
            cells[::3, 0, 0] = 0.0
            cells[1::6, :, 0] *= 0.01
            share = rng.dirichlet(np.ones(3), size=40)
            inside = np.einsum("pj,kjx->kpx", share, cells)
            value = of.value(inside.reshape(-1, 2)).reshape(60, 40)
            ceiling, _ = of.ceilings(cells)
            known = np.isfinite(ceiling)
            assert np.all(value[known] <= ceiling[known, None] + 1e-8)
            if chart is cover.Early:
                falls = of.falls(cells)
                fell += falls.sum()
                there = inside[falls] * [0, 1]
                there = of.value(there.reshape(-1, 2))
                assert np.all(value[falls].ravel() <= there + 1e-9)
        # Beyond the charts, against every kind of curve
        own = cover.own_of(data, s, watch.last)
        b, psi = shapes(rng, 3000, watch.last)
        late = cover.Likely(cover.Late, watch, 0.0)
        z = np.column_stack([b * watch.last, np.log(np.abs(psi) + 1e-300)])
        for least in (5.0, 20.0, 80.0):
            top = cover.steep(own, least)
            if np.isfinite(top):
                tails += 1
                some = (z[:, 0] >= least) & (psi > 0)
                assert np.all(late.value(z[some]) <= top + 1e-8)
        if first == 0 and (watch.x.size or np.any(watch.low > 0)):
            early = cover.Likely(cover.Early, watch, 0.0)
            top = cover.early_tail(watch, 30.0, 400.0)
            z = np.column_stack(
                [400 * rng.random(500), 30 * np.exp(rng.exponential(2, 500))]
            )
            assert np.all(early.value(z) <= top + 1e-8)
    assert fell > 20 and tails > 20


def test_the_ceilings_are_above_the_closeness():
    rng = np.random.default_rng([SEED, 4])
    for _ in range(30):
        t = np.append(np.sort(rng.random(rng.integers(2, 9))), 1.0)
        y = np.cumsum(rng.random(t.size))
        for chart in (cover.Late, cover.Early):
            of = cover.Close(chart, t, y)
            cells = np.exp(rng.uniform(-3, 3, (60, 1, 2)))
            cells = cells * (
                1 + rng.random((60, 3, 2)) * rng.random((60, 1, 1))
            )
            share = rng.dirichlet(np.ones(3), size=40)
            inside = np.einsum("pj,kjx->kpx", share, cells)
            value = of.value(inside.reshape(-1, 2)).reshape(60, 40)
            assert np.all(value <= of.ceilings(cells)[0][:, None] + 1e-10)
        b, psi = shapes(rng, 4000, 1.0)
        with np.errstate(all="ignore"):
            F = curve(t, b, psi)[0]
            F = F / F.max(axis=1, keepdims=True)
            Q = np.log(F @ y) - 0.5 * np.log(np.sum(F * F, axis=1))
        for least in (3.0, 30.0, 150.0):
            some = (b >= least) & np.isfinite(Q)
            assert np.all(Q[some] <= cover.steep_steps(t, y, least) + 1e-10)


# ---------------------------------------------------------------------------
# The fits
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("part", range(3))
def test_a_likelihood_fit_is_proven_or_runs_off_and_nothing_is_higher(part):
    rng = np.random.default_rng([SEED, 5, part])
    said = {"proven": 0, "none": 0, "open": 0}
    for _ in range(18):
        rows, data, *_ = _problem(rng)
        last = max(z for _, _, z, _ in rows)
        most = log_likelihoods(rows, *shapes(rng, 30_000, last)).max()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = InflectionS.fit(data)
            except NoFiniteMaximumError:
                # (it rises to a rate that grows: compared with after the fit)
                continue
        value = -model.neg_ll() + constant(rows)
        if cover.no_best_inflection(InflectionS, data, 30_000):
            # Every curve is below the limit, and the fit is not a maximum
            said["none"] += 1
            assert model.maximum != "not proven"
            limit = _hyperbola(data.split_for_nhpp_likelihood())
            assert most <= limit + constant(rows) + 1e-9
            assert value <= limit + constant(rows) + 1e-7
            continue
        assert most <= value + 1e-6
        gap, better = cover.prove_inflection(
            InflectionS, data, model.params, 30_000
        )
        # (on the way to a limit a little more can always be found)
        assert better is None or model.maximum == "unverified"
        said["open" if gap is None else "proven"] += 1
        if gap is not None:
            assert 0 <= gap <= 1e-6 and most <= value + gap + 1e-9
    assert min(said["proven"], said["none"]) > 1


@pytest.mark.parametrize("part", range(3))
def test_a_least_squares_fit_is_proven_the_closest_or_warns(part):
    rng = np.random.default_rng([SEED, 6, part])
    said = {"proven": 0, "warned": 0, "open": 0}
    for _ in range(14):
        rows, data, *_ = _problem(rng)
        q, r, d = data.to_xrd()
        y = np.cumsum(d / r)
        if np.unique(y).size < 3:
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = InflectionS.fit(data, how="MSE")
        error, square = np.sum((model.cif(q) - y) ** 2), float(y @ y)
        with np.errstate(all="ignore"):
            F = curve(q, *shapes(rng, 30_000, q.max()))[0]
            a = F @ y / np.sum(F * F, axis=1)
            errors = np.sum((a[:, None] * F - y) ** 2, axis=1)
        least = np.nanmin(errors)
        assert error <= least + 1e-7 * square
        if any("no closest curve" in str(w.message) for w in caught):
            said["warned"] += 1
            continue
        less, closer = cover.prove_closest_inflection(
            InflectionS, data, model.params
        )
        assert closer is None
        said["open" if less is None else "proven"] += 1
        if less is not None:
            assert less <= CLOSE_WITHIN * square * (1 + 1e-6)
            assert error - less <= least + 1e-12 * square
    assert min(said["proven"], said["warned"]) > 1


def test_the_closest_curve_that_was_missed():
    # The search stopped at a squared error of 0.02033, with no warning
    x = np.array([80.0, 90.0, 95.0, 100.0])
    model = InflectionS.fit(x, how="MSE")
    error = np.sum((model.cif(x) - np.arange(1, 5)) ** 2)
    assert error == pytest.approx(0.0111989488, abs=1e-9)
    assert model.params == pytest.approx([12.948, 0.085729, 11749], rel=1e-3)
    less, closer = cover.prove_closest_inflection(
        InflectionS, event_data(model), model.params
    )
    assert less < 1e-6 and closer is None
    # and the one that was returned is not
    stopped = [2.27773155e06, 6.80742231e-02, 5.08014605e08]
    less, closer = cover.prove_closest_inflection(
        InflectionS, event_data(model), stopped
    )
    assert less is None
    assert (
        np.sum((InflectionS.cif(x, *closer) - np.arange(1, 5)) ** 2) < 0.0203
    )


def test_a_curve_on_testing_effort_and_a_worse_one():
    x = [4, 9, 12, 14, 17, 19, 21, 24, 28, 35, 40]
    c = [0] * 10 + [1]
    plain = InflectionS.fit(x, c=c)
    clock = EffortClock(InflectionS, ([40.0], [80.0]))
    model = clock.fit(x, c=c)
    gap, better = cover.prove_inflection(
        clock, event_data(model), model.params
    )
    assert 0 <= gap <= 1e-6 and better is None
    assert model.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-6)
    worse = plain.params * [1, 1.3, 1]
    gap, better = cover.prove_inflection(InflectionS, event_data(plain), worse)
    assert gap is None
    assert plain._neg_ll(better) < plain._neg_ll(worse)


def test_what_is_not_judged():
    cut = handle_xicn(
        [[0, 2], [2, 6]], c=[2, 2], n=[5, 3], tr=8, as_recurrent_data=True
    )
    params = [9.0, 0.3, 1.0]
    assert cover.prove_inflection(InflectionS, cut, params) is None
    assert cover.prove_closest_inflection(InflectionS, cut, params) is None
    assert not cover.no_best_inflection(InflectionS, cut)
    data = handle_xicn([1, 2, 4], as_recurrent_data=True)
    assert cover.prove_inflection(GoelOkumoto, data, params) is None
    assert cover.closest(GoelOkumoto, np.ones(2), np.ones(2)) is None


def test_a_rising_rate_is_proven_better_than_any_curve():
    rng = np.random.default_rng([SEED, 7])
    refused = 0
    for _ in range(25):
        n = int(rng.integers(5, 25))
        x = np.sort(10 * rng.random(n) ** rng.choice([0.25, 0.4]))
        rows = [(0, a, b, None) for a, b in zip(np.append(0, x[:-1]), x)] + [
            (0, x[-1], 10.0, 0)
        ]
        data = data_of(rows)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                InflectionS.fit(data)
            continue
        except NoFiniteMaximumError:
            refused += 1
        assert cover.no_best_inflection(InflectionS, data, 100_000)
        # The rising rate's likelihood, by a grid of its slope
        s = np.linspace(1e-6, 8, 200_001)
        rising = n * np.log(n * s / np.expm1(10 * s)) + s * x.sum() - n
        most = log_likelihoods(rows, *shapes(rng, 20_000, 10.0)).max()
        assert most < rising.max() + 1e-9
    assert refused > 2


def test_a_best_curve_that_the_search_runs_past():
    # The search ends at the exponentially rising limit (-8.365067), and the
    # data were refused; the cover comes upon the curve that is better
    edges = np.linspace(0.0, 1.0, 7)
    model = InflectionS.fit(
        np.column_stack([edges[:-1], edges[1:]]),
        c=[2] * 6,
        n=[0, 2, 0, 1, 4, 4],
    )
    assert model.params == pytest.approx([207.65, 2.98461, 334.7], rel=1e-3)
    assert -model.neg_ll() == pytest.approx(-8.364597, abs=1e-6)
    assert model.maximum_check().status == "proven"
