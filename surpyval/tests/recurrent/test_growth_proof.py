"""The proofs that a growth fit is the best there is
(``parametric/_shape_cover.py`` and ``parametric/_growth_proof.py``), against
likelihoods and squared errors written out here, apart from the package, over
a fine grid of shapes. The seeds were fixed before the results were seen."""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import gammaln

from surpyval.recurrent import (
    HPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    EffortClock,
    GoelOkumoto,
    InflectionS,
    MusaOkumoto,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent.parametric._growth_proof import (
    _likelihood,
    best_answer,
    prove_closest,
    prove_shape,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

MODELS = [
    GoelOkumoto,
    YamadaDelayedS,
    RayleighDefects,
    MusaOkumoto,
    CrowAMSAA,
    Duane,
    CoxLewis,
]
every_model = pytest.mark.parametrize("fitter", MODELS, ids=lambda f: f.name)


# ---------------------------------------------------------------------------
# The data: rows of (system, from, to, count), a count of None for a failure
# at the end of its stretch and 0 for none in it
# ---------------------------------------------------------------------------
def history(rng):
    """One to four systems, watched over times of their own, from 0 or later,
    their failures timed or counted."""
    rows, late = [], rng.random() < 0.3
    counted = rng.random() < 0.5
    for i in range(rng.integers(1, 5)):
        start = float(3 * rng.random()) if late else 0.0
        length = float(rng.exponential(10.0)) + 1.0
        if counted:
            cuts = length * np.sort(rng.random(rng.integers(0, 4)))
            ends = start + np.append(cuts, length)
            for k, end in enumerate(ends):
                rows.append((i, start, end, int(rng.poisson(6 / (k + 1)))))
                start = end
        else:
            many = rng.integers(0, 8) + (i == 0)
            power = rng.choice([1, 2, 3])
            at = start + length * np.sort(rng.random(many)) ** power
            for x in at:
                rows.append((i, start, float(x), None))
                start = float(x)
            rows.append((i, start, start + length - (start - rows[-1][1]), 0))
    return rows


def data_of(rows):
    """The rows as the package reads them."""
    timed = any(n is None for *_, n in rows)
    x, i, c, n, first = [], [], [], [], {}
    for system, a, b, count in rows:
        first.setdefault(system, a)
        i.append(system)
        exact = count is None
        x.append([b, b] if exact or timed else [a, b])
        c.append(0 if exact else 1 if timed else 2)
        n.append(1 if exact or timed else count)
    x = np.array(x)
    return handle_xicn(
        x[:, 0] if timed else x,
        i=i,
        c=c,
        n=n,
        tl=[first[system] for system in i],
        as_recurrent_data=True,
    )


def curve(fitter, t, b):
    """The curve at ``t`` for the shape ``b``, to a scale."""
    if fitter in (CrowAMSAA, Duane):
        return t**b
    if fitter is CoxLewis:
        return np.expm1(b * t) / b
    if fitter is MusaOkumoto:
        return np.log1p(b * t)
    if fitter is GoelOkumoto:
        return -np.expm1(-b * t)
    if fitter is RayleighDefects:
        return -np.expm1(-0.5 * b * t**2)
    u = b * t
    return np.where(
        u < 1e-3, u**2 / 2 - u**3 / 3 + u**4 / 8, 1 - (1 + u) * np.exp(-u)
    )


def rate(fitter, t, b):
    """The slope of :func:`curve`."""
    if fitter in (CrowAMSAA, Duane):
        return b * t ** (b - 1)
    if fitter is CoxLewis:
        return np.exp(b * t)
    if fitter is MusaOkumoto:
        return b / (1 + b * t)
    if fitter is GoelOkumoto:
        return b * np.exp(-b * t)
    if fitter is RayleighDefects:
        return b * t * np.exp(-0.5 * b * t**2)
    return b * b * t * np.exp(-b * t)


def shapes(fitter, last):
    if fitter in (CrowAMSAA, Duane):
        return np.geomspace(1e-3, 60.0, 3000)
    if fitter is CoxLewis:
        rates = np.geomspace(1e-4, 60.0, 1500) / last
        return np.r_[-rates[::-1], rates]
    top = 1e8 if fitter is MusaOkumoto else 300.0
    unit = last**2 if fitter is RayleighDefects else last
    return np.geomspace(1e-4, top, 3000) / unit


def log_likelihoods(fitter, rows):
    """The log-likelihood at each shape, the scale at its best."""
    a = np.array([r[1] for r in rows], dtype=float)
    z = np.array([r[2] for r in rows], dtype=float)
    seen = np.array([1 if r[3] is None else r[3] for r in rows], dtype=float)
    timed = np.array([r[3] is None for r in rows])
    b = shapes(fitter, z.max())[:, None]
    with np.errstate(all="ignore"):
        rise = curve(fitter, z, b) - curve(fitter, a, b)
        scale = seen.sum() / rise.sum(axis=1, keepdims=True)
        terms = np.where(
            timed,
            np.log(scale * rate(fitter, z, b)),
            np.where(
                seen > 0, seen * np.log(scale * rise) - gammaln(seen + 1), 0.0
            ),
        )
        value = terms.sum(axis=1) - seen.sum()
    return value[np.isfinite(value)]


def squared_errors(fitter, data):
    q, r, d = data.to_xrd()
    y = np.cumsum(d / r)
    with np.errstate(all="ignore"):
        f = curve(fitter, q, shapes(fitter, q.max())[:, None])
        scale = f @ y / np.sum(f * f, axis=1)
        value = np.sum((scale[:, None] * f - y) ** 2, axis=1)
    return value[np.isfinite(value)], float(y @ y)


# ---------------------------------------------------------------------------
# Maximum likelihood
# ---------------------------------------------------------------------------
@every_model
def test_a_fit_is_proven_or_refused_and_nothing_is_higher(fitter):
    rng = np.random.default_rng(20261226)
    said = {True: 0, False: 0}
    for _ in range(60):
        rows = history(rng)
        if not any(n is None or n > 0 for *_, n in rows):
            continue
        data = data_of(rows)
        best = log_likelihoods(fitter, rows).max()
        answer = best_answer(fitter, data)
        assert answer.exists is not None, rows
        said[answer.exists] += 1
        if not answer.exists:
            with pytest.raises(NoFiniteMaximumError):
                fitter.fit(data)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = fitter.fit(data)
        assert model.maximum == "verified", rows
        assert 0 <= model.maximum_gap <= 1e-6
        assert best <= -model.neg_ll() + model.maximum_gap + 1e-9, rows
    assert said[True] > 30
    assert said[False] > 0 or fitter is CoxLewis


@every_model
def test_the_ceilings_are_above_the_likelihood(fitter):
    # The lines over a cell, and the ends, at shapes between
    rng = np.random.default_rng(7)
    ends = 0
    for _ in range(25):
        rows = history(rng)
        if not any(n is None or n > 0 for *_, n in rows):
            continue
        for chart in _likelihood(fitter, data_of(rows)).charts:
            of = chart.of

            def profile(s, of=of):
                C, D = of.values(np.asarray(s, dtype=float))
                return C.at - D.at

            low = of.unit * 10.0 ** rng.uniform(-3, 1.5)
            high = low * (1 + rng.random() * 3)
            if chart.upto < np.inf:
                low, high = sorted(rng.random(2))
            C, _ = of.values(np.array([low, high]))
            _, D = of.values(np.array([0.5 * (low + high)]))
            at = np.linspace(low, high, 41)
            line = np.interp(at, [low, high], C.at) - D.at
            line = line - D.slope * (at - 0.5 * (low + high))
            close = 1e-11 * (1 + np.abs(line).max())
            assert np.all(profile(at) <= line + close)
            # The slope is the slope
            step = 1e-6 * low
            for k in (0, 1):
                near = of.values(np.array([low - step, low + step]))[k]
                here = of.values(np.array([low]))[k]
                slope = np.diff(near.at)[0] / (2 * step)
                size = here.size[0] / low
                assert abs(slope - here.slope[0]) < 1e-6 * size
            if of.open:
                found = of.before(low)
                far = profile(low * np.geomspace(1e-12, 1, 60))
                ends += np.isfinite(found)
                assert np.all(far <= found + close)
            if chart.upto == np.inf:
                # (from the first shape that has a ceiling beyond it)
                while not np.isfinite(of.beyond(high)):
                    high = 2 * high
                    assert high < 1e6 * of.unit
                found = of.beyond(high)
                far = profile(high * np.geomspace(1, 1e3, 60))
                ends += 1
                size = 1e3 * sum(
                    v.size[0] for v in of.values(np.array([high]))
                )
                assert np.all(far <= found + 1e-14 * size)
    assert ends > 5 or fitter is MusaOkumoto


@pytest.mark.parametrize("fitter", [YamadaDelayedS, RayleighDefects])
def test_two_curves_that_are_both_the_best(fitter):
    # Two failures between 1 and 3 in one system; 6 and 3 by 5 in two others.
    # Expecting 2 and 4.5 is best, and an S-shaped curve can pass 2 between 1
    # and 3 as it slows, or as it still speeds up
    rows = [(0, 1, 3, 2), (1, 0, 5, 6), (2, 0, 5, 3)]
    value = log_likelihoods(fitter, rows)
    inner = value[1:-1]
    peaks = (inner > value[:-2]) & (inner >= value[2:])
    assert peaks.sum() == 2
    tops = np.sort(inner[peaks])
    assert tops[0] == pytest.approx(tops[1], abs=1e-3)
    data = data_of(rows)
    model = fitter.fit(data)
    assert model.maximum == "verified"
    expected = [model.cif(3) - model.cif(1), model.cif(5)]
    assert np.ravel(expected) == pytest.approx([2, 4.5], rel=1e-3)
    # The dip between the two is not taken for one
    first, second = (np.flatnonzero(peaks) + 1).tolist()
    dip = first + int(np.argmin(value[first:second]))
    b = shapes(fitter, 5.0)[dip]
    last = b if fitter is YamadaDelayedS else 1 / np.sqrt(b)
    scale = 11 / (
        2 * curve(fitter, 5.0, b)
        + curve(fitter, 3.0, b)
        - curve(fitter, 1.0, b)
    )
    gap, better = prove_shape(fitter, data, [scale, last])
    assert gap is None
    assert model._neg_ll(better) < model._neg_ll(np.array([scale, last]))


def test_the_higher_of_two_peaks():
    # Systems watched over times of their own: the search stopped at a peak
    # 4.6 lower, as the likelihood had no value where nothing is expected in
    # an interval in which nothing was seen (0 log 0)
    edges = [
        [0, 1.426, 8.86],
        [0, 5.632, 16.414, 27.072, 31.909],
        [0, 1.875, 2.596, 4.583, 4.974, 6.873],
    ]
    counts = [[6, 5], [9, 3, 0, 0], [8, 5, 4, 1, 1]]
    rows = [
        (i, a, b, n)
        for i, (at, seen) in enumerate(zip(edges, counts))
        for a, b, n in zip(at[:-1], at[1:], seen)
    ]
    model = RayleighDefects.fit(data_of(rows))
    assert model.maximum == "verified"
    best = log_likelihoods(RayleighDefects, rows).max()
    assert -model.neg_ll() == pytest.approx(best, abs=1e-4)
    assert model.params == pytest.approx([14.04, 2.223], rel=1e-3)


@every_model
def test_on_testing_effort(fitter):
    # Twice the speed all along: the same fit, in units of effort
    rows = [(0, 0, 2, 7), (0, 2, 6, 5), (0, 6, 9, 2), (1, 0, 4, 9)]
    data = data_of(rows)
    clock = EffortClock(fitter, ([20.0], [40.0]))
    plain, model = fitter.fit(data), clock.fit(data)
    assert plain.maximum == model.maximum == "verified"
    assert model.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-6)
    assert best_answer(clock, data).exists


def test_what_is_not_judged():
    x = [[0, 2], [2, 6]]
    cut = handle_xicn(x, c=[2, 2], n=[5, 3], tr=8, as_recurrent_data=True)
    assert prove_shape(GoelOkumoto, cut, [9.0, 0.3]) is None
    assert best_answer(GoelOkumoto, cut).exists is None
    data = handle_xicn(x, c=[2, 2], n=[5, 3], as_recurrent_data=True)
    for fitter in (InflectionS, HPP):
        assert prove_shape(fitter, data, [9.0, 0.3, 1.0]) is None
        assert prove_closest(fitter, data, [9.0, 0.3, 1.0]) is None

    # A curve of the user's own may have the name of one here
    class GoelOkumoto_(type(GoelOkumoto)):
        def cif(self, x, *params):
            return 1.0 * super().cif(x, *params)

    assert prove_shape(GoelOkumoto_(), data, [9.0, 0.3]) is None


@pytest.mark.parametrize("fitter", [CrowAMSAA, Duane])
def test_a_power_law_that_falls_to_one_over_t_by_counts(fitter):
    # Most events soon after late starts, over different watches: the fit ran
    # on, and warned
    rows = [(0, 2, 3, 9), (0, 3, 9, 1), (1, 2, 5, 4)]
    value = log_likelihoods(fitter, rows)
    assert np.all(np.diff(value) < 0)
    with pytest.raises(NoFiniteMaximumError, match="rate falling as 1 / t"):
        fitter.fit(data_of(rows))


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------
@every_model
def test_a_least_squares_fit_is_proven_the_closest(fitter):
    rng = np.random.default_rng(31)
    proven = asked = 0
    for _ in range(40):
        rows = history(rng)
        if not any(n is None or n > 0 for *_, n in rows):
            continue
        data = data_of(rows)
        try:
            model = fitter.fit(data, how="MSE")
        except ValueError:
            continue
        asked += 1
        less, closer = prove_closest(fitter, data, model.params)
        assert closer is None
        if less is None:
            continue
        proven += 1
        errors, square = squared_errors(fitter, data)
        q, r, d = data.to_xrd()
        mine = np.sum((model.cif(q) - np.cumsum(d / r)) ** 2)
        assert less <= 1e-9 * square * (1 + 1e-6)
        assert errors.min() >= mine - less - 1e-12 * square
    assert proven > 0.85 * asked > 20


def test_a_curve_that_is_not_the_closest():
    # One early event is a dip of its own (levels off at once), and the
    # other curves are in another
    x, c = [0.01, 1.65, 2.57, 5.57], [0, 0, 0, 1]
    data = handle_xicn(x, c=c, as_recurrent_data=True)
    model = YamadaDelayedS.fit(data, how="MSE")
    less, closer = prove_closest(YamadaDelayedS, data, model.params)
    assert less is not None and closer is None
    less, closer = prove_closest(YamadaDelayedS, data, [3.0, 2.0])
    assert less is None
    q, y = np.array(x), np.array([1.0, 2, 3, 3])
    errors = [
        np.sum((YamadaDelayedS.cif(q, *p) - y) ** 2)
        for p in ([3.0, 2.0], closer, model.params)
    ]
    assert errors[0] > errors[1] >= errors[2] - 1e-9


# ---------------------------------------------------------------------------
# What was once refused, or missed
# ---------------------------------------------------------------------------
def test_a_late_start_whose_rise_is_rounding():
    # Far out the cumulative intensity is 1e18, and its rise over the last
    # inspection the rounding of that: the search took it for 0, and went there
    x = [123.28, 123.74, 124.41, 124.68, 125.25, 125.53, 126.01]
    rows = [[v, v] for v in x] + [[126.01, 126.24]]
    model = CoxLewis.fit(rows, c=[0] * 7 + [2], n=[1] * 7 + [0], tl=123.21)
    same = CoxLewis.fit([*x, 126.24], c=[0] * 7 + [1], tl=123.21)
    assert model.maximum == same.maximum == "verified"
    assert model.neg_ll() == pytest.approx(same.neg_ll(), abs=1e-6)
    assert model.params[1] == pytest.approx(-0.0327, abs=1e-3)


def test_no_fit_is_refused_that_has_a_maximum():
    # One failure soon after a very late start: a curve is 0.28 above the
    # limit, and the search did not find it
    x, start, end = 31372986.048601434, 31372984.968641583, 31372988.6921194
    data = handle_xicn([x, end], c=[0, 1], tl=start, as_recurrent_data=True)
    assert best_answer(RayleighDefects, data).exists
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = RayleighDefects.fit(data)
    # (its likelihood has no digits left there, so that nothing is proven)
    assert model.maximum in ("unverified", "verified", "not proven")


@pytest.mark.parametrize(
    "system, times", [((0, 2), [1]), ((0, 2), [1, 1]), ((1, 6), [3, 4])]
)
def test_a_tie_with_a_constant_rate(system, times):
    # The failures' mean time is just that of a constant rate: the likelihood
    # falls from it by the square of the bend
    rows = [
        (0, a, b, n)
        for a, b, n in zip(
            [system[0], *times], [*times, system[1]], [None] * len(times) + [0]
        )
    ]
    value = log_likelihoods(MusaOkumoto, rows)
    assert np.all(np.diff(value[:2000]) < 0)
    assert best_answer(MusaOkumoto, data_of(rows)).exists is False


def test_truncated_data_at_the_limit_warn():
    # No proof covers them, so they are not refused
    late = dict(x=[8.0, 9.0, 9.5, 9.9], i=[1, 2, 3, 4], tr=10.0)
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = GoelOkumoto.fit(**late)
    assert model.maximum == "no finite maximum"
    assert (
        best_answer(
            GoelOkumoto, handle_xicn(**late, as_recurrent_data=True)
        ).exists
        is None
    )


def test_a_mean_time_that_rounding_hides():
    # The failure is just before the middle, 8e8 units after 0: the mean of its
    # square is late by rounding alone, and the data were refused
    start, x, end = 810922619.1962613, 810922621.8710449, 810922624.823649
    data = handle_xicn([x, end], c=[0, 1], tl=start, as_recurrent_data=True)
    early = Fraction(x) ** 2 < (Fraction(start) ** 2 + Fraction(end) ** 2) / 2
    assert early and best_answer(RayleighDefects, data).exists
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert RayleighDefects.fit(data).params.size == 2
