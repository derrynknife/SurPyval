"""Growth data with no best fit are refused before the search, and no
others are.

Each fitting method has its own test (``parametric/_no_best_fit.py`` and
``parametric/software_growth.py``). They are compared here, on every
small event history and on random ones, with likelihoods and squared errors
written out below, apart from the package: the scale of a curve is best at
a value the data give at once, which leaves one shape parameter, looked
over from one end of its range to the other. The verdicts are exact where
they can be (``fractions.Fraction``; the times are whole numbers), and the
logarithms are in 60 digits.
"""

import itertools
import math
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from surpyval import prior
from surpyval.recurrent import (
    HPP,
    CauseSpecificNHPP,
    CauseSpecificProportionalIntensity,
    ChangePoint,
    CoxLewis,
    CrowAMSAA,
    CrowAMSAADiscrete,
    Duane,
    EffortClock,
    GoelOkumoto,
    InflectionS,
    MusaOkumoto,
    ProportionalIntensityNHPP,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent.parametric.nhpp_fitter import start_from_baseline
from surpyval.utils.no_maximum import PASSED_CHECKS, NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

POWER = [CrowAMSAA, Duane]
GROWTH = [GoelOkumoto, MusaOkumoto, YamadaDelayedS, RayleighDefects]
#: For the growth models: the power of the time that the limiting curve
#: is, and the power of the time that the model bends with
LIMIT = {
    "Goel-Okumoto": (1, 1),
    "Musa-Okumoto": (1, 1),
    "Yamada delayed S-shaped": (2, 1),
    "Rayleigh defects": (2, 2),
}


# ---------------------------------------------------------------------------
# The histories: systems of (first watched, last watched, event times)
# ---------------------------------------------------------------------------
def small_histories(ages, systems, events, entries=(0,)):
    """Every set of up to ``systems`` systems with 1 to ``events`` events
    in all, at the whole ``ages``: ties, quiet systems and events at the
    very end among them."""
    one = [
        (entry, end, times)
        for entry in entries
        for end in ages
        if end > entry
        for k in range(events + 1)
        for times in itertools.combinations_with_replacement(
            [a for a in ages if entry < a <= end], k
        )
    ]
    for m in range(1, systems + 1):
        for h in itertools.combinations_with_replacement(one, m):
            if 1 <= sum(len(times) for *_, times in h) <= events:
                yield h


SMALL = [
    *small_histories((1, 2, 5), 1, 3),
    *small_histories((1, 4), 2, 2),
    *small_histories((3, 4, 6), 1, 2, entries=(1, 2)),
    *small_histories((3, 6), 2, 2, entries=(2,)),
]


def arrays(history):
    """``history`` as ``fit`` takes it, each system closed by a c=1 row."""
    x, i, c, tl = [], [], [], []
    for k, (entry, end, times) in enumerate(history):
        for t, flag in [*((t, 0) for t in times), (end, 1)]:
            x.append(float(t))
            i.append(k)
            c.append(flag)
            tl.append(float(entry))
    out = {"x": x, "i": i, "c": c}
    return {**out, "tl": tl} if any(tl) else out


def events_of(history):
    return [t for *_, times in history for t in times]


# ---------------------------------------------------------------------------
# The verdicts, in exact arithmetic
# ---------------------------------------------------------------------------
def mean_log_time_is_late(history):
    """Whether the events' mean log time is above that of a rate c / t."""
    with localcontext() as context:
        context.prec = 60
        w = [Decimal(s[0]).ln() for s in history]
        y = [Decimal(s[1]).ln() for s in history]
        v = [Decimal(t).ln() for t in events_of(history)]
        square = sum(b * b - a * a for a, b in zip(w, y))
        limit = square / (2 * sum(b - a for a, b in zip(w, y)))
        return sum(v) / len(v) - limit > Decimal("1e-50")


def has_maximum(fitter, history):
    """Whether the likelihood has a maximum (``MusaOkumoto`` apart)."""
    events = events_of(history)
    last = max(end for _, end, _ in history)
    if fitter in (CrowAMSAA, Duane, CoxLewis):
        if all(t == last for t in events):
            return False
        if fitter is CoxLewis or min(s[0] for s in history) == 0:
            return True
        return mean_log_time_is_late(history)
    p, m = LIMIT[fitter.name]
    history = [tuple(map(Fraction, s[:2])) + (s[2],) for s in history]
    seen = sum(Fraction(t) ** m for t in events) / len(events)
    top = sum(b ** (p + m) - a ** (p + m) for a, b, _ in history)
    limit = Fraction(p, p + m) * Fraction(
        top, sum(b**p - a**p for a, b, _ in history)
    )
    return seen < limit


def mcf(history):
    """The times in the data and the mean cumulative function there."""
    q = sorted({*events_of(history), *(end for _, end, _ in history)})
    y, total = [], Fraction(0)
    for t in q:
        at_risk = sum(entry < t <= end for entry, end, _ in history)
        total += Fraction(events_of(history).count(t), at_risk)
        y.append(total)
    return q, y


def best_curve(fitter, history):
    """Whether some curve is the closest to the MCF: ``True``, ``False``,
    or ``None`` where the test does not say (the fit decides)."""
    q, y = mcf(history)
    if len(set(y)) == 1:
        return False
    if fitter in (CrowAMSAA, Duane, CoxLewis):
        return any(v > 0 for v in y[:-1])
    p, m = LIMIT[fitter.name]
    a = sum(t**p * v for t, v in zip(q, y)) / sum(t ** (2 * p) for t in q)
    bend = sum((v - a * t**p) * t ** (p + m) for t, v in zip(q, y))
    return True if bend < 0 else None


# ---------------------------------------------------------------------------
# The direct search
# ---------------------------------------------------------------------------
def unit_curve(fitter, t, b):
    """The curve at ``t`` with its scale at 1 and shape ``b`` (columns
    times, rows shapes)."""
    t = np.asarray(t, dtype=float)
    if fitter in POWER:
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


def log_unit_rate(fitter, t, b):
    t = np.asarray(t, dtype=float)
    if fitter in POWER:
        return np.log(b) + (b - 1) * np.log(t)
    if fitter is CoxLewis:
        return b * t
    if fitter is MusaOkumoto:
        return np.log(b) - np.log1p(b * t)
    if fitter is GoelOkumoto:
        return np.log(b) - b * t
    if fitter is RayleighDefects:
        return np.log(b) + np.log(t) - 0.5 * b * t**2
    return 2 * np.log(b) + np.log(t) - b * t


def shapes(fitter, last, wide=False):
    if fitter in POWER:
        return np.geomspace(1e-4, 200.0, 4000)
    if fitter is CoxLewis:
        rates = np.geomspace(1e-5, 100.0, 2000) / last
        return np.concatenate([-rates[::-1], rates])
    top = 1e10 if fitter is MusaOkumoto else 500.0
    return np.geomspace(1e-5, top, 4000) / last ** LIMIT[fitter.name][1]


def greatest_log_likelihood(fitter, history):
    """The greatest log-likelihood over a fine grid of shapes, the scale at
    its best (the events over the curve's rise while watched)."""
    entry, end = (np.array([s[k] for s in history], float) for k in (0, 1))
    events = events_of(history)
    n = len(events)
    b = shapes(fitter, end.max())[:, None]
    with np.errstate(all="ignore"):
        rise = unit_curve(fitter, end, b) - unit_curve(fitter, entry, b)
        value = (
            log_unit_rate(fitter, events, b).sum(axis=1)
            + n * np.log(n / rise.sum(axis=1))
            - n
        )
    return value[np.isfinite(value)].max()


def least_squares(fitter, history):
    """The least squared distance to the MCF over the same grid."""
    q, y = mcf(history)
    y = np.array([float(v) for v in y])
    b = shapes(fitter, max(q))[:, None]
    with np.errstate(all="ignore"):
        f = unit_curve(fitter, q, b)
        scale = f @ y / np.sum(f * f, axis=1)
        value = np.sum((scale[:, None] * f - y) ** 2, axis=1)
    return value[np.isfinite(value)].min()


def limit_log_likelihood(history):
    """The greatest log-likelihood of Musa-Okumoto's limits: a constant
    rate, and where no system was watched from 0 a rate c / t."""
    entry, end = (np.array([s[k] for s in history], float) for k in (0, 1))
    events = np.array(events_of(history), dtype=float)
    n = events.size
    out = [n * np.log(n / np.sum(end - entry)) - n]
    if np.all(entry > 0):
        rate = n / np.sum(np.log(end / entry))
        out.append(n * np.log(rate) - np.log(events).sum() - n)
    return max(out)


def limit_least_squares(fitter, history):
    q, y = mcf(history)
    y = np.array([float(v) for v in y])
    line = np.array(q, dtype=float) ** LIMIT[fitter.name][0]
    return np.sum((line @ y / (line @ line) * line - y) ** 2)


def fitted(fitter, history, how="MLE"):
    """The fit, or the refusal; no fit may warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            return fitter.fit(**arrays(history), how=how)
        except ValueError as error:
            return error


# ---------------------------------------------------------------------------
# Maximum likelihood
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "fitter",
    [CrowAMSAA, Duane, CoxLewis, GoelOkumoto, YamadaDelayedS, RayleighDefects],
    ids=lambda f: f.name,
)
def test_a_likelihood_with_no_maximum_is_refused_and_no_other(fitter):
    counts = {True: 0, False: 0}
    for history in SMALL:
        exists = has_maximum(fitter, history)
        counts[exists] += 1
        model = fitted(fitter, history)
        if not exists:
            assert type(model) is NoFiniteMaximumError, history
            continue
        assert not isinstance(model, Exception), (history, model)
        assert model.maximum in PASSED_CHECKS, history
        best = greatest_log_likelihood(fitter, history)
        assert -model.neg_ll() > best - 1e-7, history
    assert min(counts.values()) > 10


def musa_okumoto_has_a_maximum(history):
    """Whether the likelihood is proven to have a maximum: it rises from
    each of the limits, a constant rate (the failures' mean time is before
    its) and, where every system starts late, the rate c / t (their mean of
    1 / t is below its)."""
    if not has_maximum(MusaOkumoto, history):
        return False
    if min(entry for entry, _, _ in history) == 0:
        return True
    events = events_of(history)
    mean = sum(1 / Fraction(t) for t in events) / len(events)
    top = sum(1 / Fraction(a) - 1 / Fraction(b) for a, b, _ in history)
    with localcontext() as context:
        context.prec = 60
        logs = sum(Decimal(b).ln() - Decimal(a).ln() for a, b, _ in history)
        ratio = mean / top
        return ratio.numerator * logs < ratio.denominator


def test_musa_okumoto_is_refused_only_where_no_curve_beats_its_limits():
    refused = fits = passes = proven = 0
    for history in SMALL:
        gain = greatest_log_likelihood(MusaOkumoto, history)
        gain -= limit_log_likelihood(history)
        model = fitted(MusaOkumoto, history)
        if musa_okumoto_has_a_maximum(history):
            proven += 1
            assert gain > 0 and not isinstance(model, Exception), history
        # (between the two the grid does not tell)
        if gain < 1e-9:
            refused += 1
            assert type(model) is NoFiniteMaximumError, history
        elif gain > 1e-5:
            fits += 1
            assert not isinstance(model, Exception), (history, model)
            assert model.maximum == "verified", history
            best = greatest_log_likelihood(MusaOkumoto, history)
            assert -model.neg_ll() > best - 1e-7, history
            # Failures that are early on average prove a maximum; late
            # ones do not prove that there is none
            passes += not has_maximum(MusaOkumoto, history)
    assert min(refused, fits, proven) > 10


def test_musa_okumoto_with_late_failures_that_has_a_maximum():
    # One system fails at 8.19 of 8.76, the other at 0.09 of 3.17. The mean
    # failure time, 4.14, is above the 3.64 of a constant rate, but this
    # curve is more likely than any constant rate
    history = [(0, 8.76, (8.19,)), (0, 3.17, (0.09,))]
    assert not has_maximum_of_mean_time(history)
    model = MusaOkumoto.fit(**arrays(history))
    assert model.maximum == "verified"
    assert model.params == pytest.approx([3.1611, 4.2834], rel=1e-4)
    assert -model.neg_ll() == pytest.approx(-5.2126, abs=1e-4)
    assert limit_log_likelihood(history) == pytest.approx(
        2 * math.log(2 / 11.93) - 2
    )


def has_maximum_of_mean_time(history):
    events = events_of(history)
    watched = sum(end - entry for entry, end, _ in history)
    square = sum(end**2 - entry**2 for entry, end, _ in history)
    return sum(events) / len(events) < square / (2 * watched)


@pytest.mark.parametrize(
    "history",
    [
        [(5, 10, (5.1, 5.2, 5.5))],
        [(2, 6, (3, 3))],
        [(1, 3, (1.5,))],
    ],
)
def test_musa_okumoto_runs_off_to_one_over_t_from_a_late_start(history):
    # The likelihood rises all the way as lambda0 grows, to that of a rate
    # c / t, which was called a verified maximum at 1.4e15, 1.1e277 and
    # 1.6e215
    assert has_maximum_of_mean_time(history)
    assert not musa_okumoto_has_a_maximum(history)
    entry, end, events = history[0]
    n = len(events)
    b = np.geomspace(1e-2, 1e8, 60)[:, None]
    rise = np.log1p(b * end) - np.log1p(b * entry)
    rate = np.log(b) - np.log1p(b * np.array(events))
    profile = rate.sum(axis=1) + n * np.log(n / rise[:, 0]) - n
    assert np.all(np.diff(profile) > 0)
    assert profile[-1] < limit_log_likelihood(history)
    with pytest.raises(NoFiniteMaximumError) as error:
        MusaOkumoto.fit(**arrays(history))
    assert "a rate falling as 1 / t" in str(error.value)
    assert "Fit GoelOkumoto or CoxLewis" in str(error.value)
    # The models it names have a maximum there
    for other in (GoelOkumoto, CoxLewis):
        assert has_maximum(other, history)


def test_an_exact_tie_has_no_maximum():
    # Watched from 2 to 6, events at 3 and 4: 3 * 4 = 2 * 6, so their mean
    # log time is exactly that of a rate c / t, and the likelihood falls
    # from the shape 0 up. In double precision the sign is rounding's
    history = [(2, 6, (3, 4))]
    assert not mean_log_time_is_late(history)
    # (and in another unit the data's own)
    for unit in (1.0, 0.1, 1 / 24, 8760.0):
        with pytest.raises(NoFiniteMaximumError):
            CrowAMSAA.fit(np.array([3, 4, 6]) * unit, c=[0, 0, 1], tl=2 * unit)
    # and just above it there is one
    nearly = [(2, 6, (3, 4.2))]
    model = CrowAMSAA.fit(**arrays(nearly))
    assert model.maximum == "verified" and 0 < model.params[1] < 0.5


@pytest.mark.parametrize("seed", range(6))
def test_goel_okumoto_finds_the_peak_its_test_promises(seed):
    # Ordinary data: 1 to 4 systems, 3 to 25 events expected of each. On
    # some the search ran past the peak to a constant rate, and the fit
    # was refused though the failures come early enough
    rng = np.random.default_rng([2043, seed])
    for _ in range(25):
        history = []
        for _ in range(rng.integers(1, 5)):
            end, shape = rng.uniform(20, 200), rng.uniform(0.4, 1.2)
            u = rng.uniform(size=rng.poisson(rng.uniform(3, 25)))
            history.append((0, end, tuple(np.sort(end * u ** (1 / shape)))))
        events = events_of(history)
        if not events:
            continue
        model = fitted(GoelOkumoto, history)
        gain = greatest_log_likelihood(GoelOkumoto, history)
        gain -= limit_log_likelihood([(0, end, t) for _, end, t in history])
        if has_maximum_of_mean_time(history) and gain > 1e-4:
            assert not isinstance(model, Exception), (history, model)
            assert (
                -model.neg_ll()
                > greatest_log_likelihood(GoelOkumoto, history) - 1e-6
            )
        elif not has_maximum_of_mean_time(history):
            assert type(model) is NoFiniteMaximumError


def test_every_event_at_the_end_or_at_the_start():
    end = [(0, 10, (10,))]
    for fitter in (CrowAMSAA, Duane, CoxLewis):
        with pytest.raises(NoFiniteMaximumError) as error:
            fitter.fit(**arrays(end))
        message = str(error.value)
        assert f"The {fitter.name} model has no maximum-likelihood" in message
        assert "every event is at 10, the latest time" in message
        shape = "alpha" if fitter is Duane else "beta"
        assert f"as {shape} grows without bound" in message
        assert "Fit HPP (a constant rate)" in message
    # (an event at 0 is in a Cox-Lewis model's range, and in no power
    # law's)
    with pytest.raises(NoFiniteMaximumError, match="at 0, the earliest"):
        CoxLewis.fit([0, 0, 10], c=[0, 0, 1])
    # An inspection that found nothing is time watched, and no event
    with pytest.raises(NoFiniteMaximumError, match="every event is at 6"):
        CrowAMSAA.fit([[0, 3], [6, 6]], c=[2, 0], n=[0, 1])


def test_a_late_start_is_refused_with_its_numbers():
    late = [(5, 10, (5.1, 5.2, 5.5))]
    for fitter in POWER:
        with pytest.raises(NoFiniteMaximumError) as error:
            fitter.fit(**arrays(late))
        # the logs' means: of the events, and halfway from log 5 to log 10
        seen = np.mean(np.log([5.1, 5.2, 5.5]))
        limit = np.mean(np.log([5, 10]))
        assert f"{seen:.6g}, is not above the {limit:.6g}" in str(error.value)
        assert "Fit CoxLewis or GoelOkumoto" in str(error.value)
    assert has_maximum(CoxLewis, late) and has_maximum(GoelOkumoto, late)
    # A system watched from 0 among them settles it, whatever its events
    both = [*late, (0, 10, ())]
    assert CrowAMSAA.fit(**arrays(both)).maximum == "verified"


def test_counts_and_truncated_data_are_left_to_the_fit():
    # Neither has a likelihood that is concave: nothing is refused on the
    # tests for exact times
    counted = CrowAMSAA.fit([[0, 5], [5, 10]], c=[2, 2], n=[3, 1])
    assert counted.maximum == "verified"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cut = CrowAMSAA.fit([10, 10], i=[1, 2], tr=10)
    assert cut.maximum not in PASSED_CHECKS


def test_inflection_s_with_every_failure_at_the_end():
    # Its limit, an exponentially rising rate, has no greatest likelihood
    with pytest.raises(NoFiniteMaximumError, match="exponentially rising"):
        InflectionS.fit([10, 10, 10], c=[0, 0, 1])


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "fitter", [*POWER, CoxLewis, *GROWTH], ids=lambda f: f.name
)
def test_no_closest_curve_is_refused_and_no_other(fitter):
    counts = {True: 0, False: 0, None: 0}
    for history in SMALL:
        exists = best_curve(fitter, history)
        counts[exists] += 1
        model = fitted(fitter, history, how="MSE")
        if exists is None:
            # The fit decides: refused where no curve is closer than the
            # model's limit
            limit = limit_least_squares(fitter, history)
            exists = least_squares(fitter, history) < limit * (1 - 1e-7)
        if not exists:
            assert type(model) is ValueError, (history, model)
            continue
        assert not isinstance(model, Exception), (history, model)
        assert model.maximum == "not applicable"
        q, y = mcf(history)
        error = np.sum((model.cif(q) - np.array([float(v) for v in y])) ** 2)
        assert error < least_squares(fitter, history) + 1e-6, history
    assert counts[True] > 10 and counts[False] > 10


def test_each_method_has_its_own_test():
    # Failures at 2.59, 4.46 and 8 of 10: their mean time, 5.02, is not
    # before 5, so there is no maximum; the closest curve does level off
    x, i, c = [2.59, 4.46, 10, 8, 10], [1, 1, 1, 2, 2], [0, 0, 1, 0, 1]
    with pytest.raises(NoFiniteMaximumError):
        GoelOkumoto.fit(x, i=i, c=c)
    model = GoelOkumoto.fit(x, i=i, c=c, how="MSE")
    assert model.params == pytest.approx([2.208, 0.1255], rel=1e-3)
    # and one event has a maximum, but no closest curve: a level MCF
    assert GoelOkumoto.fit([4.16, 8.65], c=[0, 1]).maximum == "verified"
    with pytest.raises(ValueError) as error:
        GoelOkumoto.fit([4.16, 8.65], c=[0, 1], how="MSE")
    message = str(error.value)
    assert not isinstance(error.value, NoFiniteMaximumError)
    assert "Goel-Okumoto model has no least squares fit" in message
    assert "is the same, 1, at every time in the data after 0" in message
    assert "how='MLE'" in message


def test_least_squares_with_an_event_at_time_0():
    # Every curve is 0 there, so that time has no say. Events at 0 and 5,
    # watched to 10: the MCF is 1, 2, 2, level after 0, and the squared
    # error only tends to the 1 of time 0
    with pytest.raises(ValueError, match="is the same, 2, .* data after 0"):
        CoxLewis.fit([0, 5, 10], c=[0, 0, 1], how="MSE")
    q, y = np.array([0.0, 5.0, 10.0]), np.array([1.0, 2.0, 2.0])
    errors = [np.sum((2 * -np.expm1(-b * q) - y) ** 2) for b in (0.5, 1, 2, 3)]
    assert np.all(np.diff(errors) < 0) and 1 < errors[-1] < 1 + 1e-5
    # With one more event after it there is a closest curve
    model = CoxLewis.fit([0, 5, 7, 10], c=[0, 0, 0, 1], how="MSE")
    q, y = np.array([0.0, 5, 7, 10]), np.array([1.0, 2, 3, 3])
    f = unit_curve(CoxLewis, q, shapes(CoxLewis, 10)[:, None])
    scale = f @ y / np.sum(f * f, axis=1)
    best = np.min(np.sum((scale[:, None] * f - y) ** 2, axis=1))
    assert np.sum((model.cif(q) - y) ** 2) < best + 1e-6


@pytest.mark.parametrize("fitter", [GoelOkumoto, MusaOkumoto])
def test_a_slope_of_exactly_0_is_no_proof_of_a_closest_curve(fitter):
    # The MCF is 1, 1, 3, 3 at 1, 2, 3, 4: the squared error neither rises
    # nor falls as the straight line starts to bend, and doubles make that
    # -6e-15. No curve is closer than the line, but the slope alone does not
    # prove it, and a fit is refused only on a proof: it warns
    history = [(0, 4, (1, 3, 3)), (1, 2, ())]
    q, y = mcf(history)
    assert (q, y) == ([1, 2, 3, 4], [1, 1, 3, 3])
    assert best_curve(fitter, history) is None
    line = limit_least_squares(fitter, history)
    assert least_squares(fitter, history) > line - 1e-9
    with pytest.warns(UserWarning, match="is no closer to the mean cumul"):
        model = fitter.fit(**arrays(history), how="MSE")
    error = np.sum((model.cif(np.array(q)) - y) ** 2)
    assert error == pytest.approx(line, abs=1e-6)


def test_least_squares_messages():
    with pytest.raises(ValueError, match="is 0 until the last time"):
        CrowAMSAA.fit([5, 10, 10], i=[1, 2, 2], c=[1, 0, 1], how="MSE")
    with pytest.raises(ValueError, match="have one time only"):
        CrowAMSAA.fit([10, 10], c=[0, 1], how="MSE")
    # An MCF on a straight line, 1, 2, 3, 4 at 1, 2, 3, 4
    with pytest.raises(ValueError) as error:
        GoelOkumoto.fit([1, 2, 3, 4], how="MSE")
    message = str(error.value)
    assert "show no reliability growth" in message
    assert "by least squares no Goel-Okumoto curve is closer" in message
    assert "likelihood" not in message


# ---------------------------------------------------------------------------
# The same rules on testing effort, and by stages
# ---------------------------------------------------------------------------
def test_the_tests_run_on_the_effort_clock():
    # 10 units of effort a period, then 40: in time the failures are at 3
    # of 4, in effort at 50 of 90
    effort = ([1, 2, 3, 4], [10, 10, 30, 40])
    with pytest.raises(NoFiniteMaximumError) as error:
        EffortClock(CrowAMSAA, effort).fit([4, 4], c=[0, 1])
    assert "every event is at 90, the latest time" in str(error.value)
    assert "testing effort, not time" in str(error.value)
    # No effort in the last period: an event at the end of the third is at
    # the end of the effort
    idle = ([1, 2, 3, 4], [10, 10, 30, 0])
    x, c = [1.5, 3, 4], [0, 0, 1]
    assert EffortClock(CrowAMSAA, idle).fit(x, c=c).maximum == "verified"
    with pytest.raises(NoFiniteMaximumError, match="every event is at 50"):
        EffortClock(CrowAMSAA, idle).fit([3, 4], c=[0, 1])
    with pytest.raises(ValueError, match="is the same, 2, at every time"):
        EffortClock(GoelOkumoto, effort).fit([1, 1, 4], c=c, how="MSE")
    # HPP has no shape, and always a closest line
    assert EffortClock(HPP, effort).fit([4, 4], c=[0, 1], how="MSE")
    # Musa-Okumoto's second limit, and its fit against both
    clock = EffortClock(MusaOkumoto, ([20.0], [40.0]))
    with pytest.raises(NoFiniteMaximumError, match="a rate falling as 1 / t"):
        clock.fit([5.1, 5.2, 5.5, 10], c=[0, 0, 0, 1], tl=5)
    history = arrays([(0, 8.76, (8.19,)), (0, 3.17, (0.09,))])
    model = clock.fit(**history)
    plain = MusaOkumoto.fit(**history)
    assert model.cif(10.0) == pytest.approx(plain.cif(10.0), rel=1e-4)


def test_a_change_point_still_judges_its_own_limits():
    # A change needs a failure on both sides, not failures before the end
    model = ChangePoint(HPP, tau=5.0).fit([1, 10, 10], c=[0, 0, 1])
    assert model.params == pytest.approx([0.2, 1.0])


@pytest.mark.parametrize("trials", [1, 3])
def test_by_stages_failures_in_the_first_or_the_last_alone(trials):
    for failures in itertools.product(range(trials + 1), repeat=3):
        failed = [k for k, f in enumerate(failures) if f]
        if not failed or min(failures) == trials:
            continue  # every trial succeeded, or failed
        end = {0: "first", 2: "last"}.get(failed[0])
        counts = dict(failures=list(failures), trials=[trials] * 3)
        if len(failed) == 1 and end:
            with pytest.raises(NoFiniteMaximumError) as error:
                CrowAMSAADiscrete.fit(**counts)
            assert f"every failure is in the {end} of the 3" in str(
                error.value
            )
            # The likelihood of that stage alone is above every curve's,
            # and the curves' rises to it
            f = max(failures)
            alone = f * math.log(f / trials)
            if f < trials:
                alone += (trials - f) * math.log(1 - f / trials)
            sign = -1 if end == "first" else 1
            seen = [
                by_stages(failures, trials, 10.0 ** (sign * u))
                for u in (0.5, 1.0, 1.5, 2.0)
            ]
            assert np.all(np.diff([*seen, alone]) > 0)
        else:
            with warnings.catch_warnings():
                # (a stage in which every trial failed is on an edge)
                warnings.simplefilter("ignore")
                model = CrowAMSAADiscrete.fit(**counts)
            best = max(
                by_stages(failures, trials, b)
                for b in np.geomspace(1e-3, 1e2, 400)
            )
            assert model.log_likelihood > best - 1e-6, failures


def by_stages(failures, trials, beta):
    """The greatest log-likelihood of the by-stages model at ``beta``: the
    chance of failure in stage k is lambda (k**beta - (k - 1)**beta), at
    most 1 in every stage."""
    share = np.diff(np.arange(len(failures) + 1.0) ** beta)
    share = share / share.max()
    top = np.linspace(0, 1, 4002)[1:, None]
    p = top * share
    f = np.array(failures)
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = np.where(f > 0, f * np.log(p), 0.0)
        ll = ll + np.where(f < trials, (trials - f) * np.log1p(-p), 0.0)
    return np.max(np.sum(ll, axis=1))


# ---------------------------------------------------------------------------
# Models made of such fits, and those that start from one
# ---------------------------------------------------------------------------
def test_cause_specific_models_with_no_event_at_all():
    x, i, c, e = [10, 10], [1, 2], [1, 1], [None, None]
    with pytest.raises(ValueError) as error:
        CrowAMSAA.fit(x, i=i, c=c)
    message = str(error.value)
    assert "The data has no events" in message
    for fit in (
        lambda: CauseSpecificNHPP.fit(x, i=i, c=c, e=e),
        lambda: CauseSpecificProportionalIntensity.fit(
            x, Z=[[1.0], [0.0]], i=i, c=c, e=e, baseline=CrowAMSAA
        ),
    ):
        with pytest.raises(ValueError) as error:
            fit()
        assert str(error.value) == message


@pytest.mark.filterwarnings("ignore:.*no recorded event type")
def test_cause_specific_models_with_no_typed_event():
    x, c, e = [4, 10], [0, 1], [None, None]
    with pytest.raises(ValueError, match="No event has a type"):
        CauseSpecificNHPP.fit(x, c=c, e=e)
    with pytest.raises(ValueError, match="No event has a type"):
        CauseSpecificProportionalIntensity.fit(x, Z=[1, 1], c=c, e=e)


CAUSES = dict(x=[4, 6, 10, 10], c=[0, 0, 0, 1], e=["a", "a", "b", None])


def test_a_cause_with_no_maximum_is_named():
    with pytest.raises(NoFiniteMaximumError, match="^Cause 'b': The Crow"):
        CauseSpecificNHPP.fit(**CAUSES)
    with pytest.raises(ValueError, match="^Cause 'b': The Crow") as error:
        CauseSpecificNHPP.fit(**CAUSES, how="MSE")
    assert not isinstance(error.value, NoFiniteMaximumError)
    # A constant rate needs an event of each cause, and no more
    model = CauseSpecificNHPP.fit(**CAUSES, dist=HPP)
    assert model.models["b"].params == pytest.approx([0.1])


def test_a_bayesian_fit_does_not_need_a_maximum():
    # With priors on both parameters the posterior is proper, whatever the
    # likelihood does
    priors = {
        "beta": prior.around(1, between=(0.5, 2)),
        "alpha": prior.around(10, between=(3, 30)),
    }
    model = CrowAMSAA.fit_bayes([10, 10], c=[0, 1], priors=priors)
    assert model.mle is None and model.method == "grid"
    low, high = model.param_cri("beta")
    assert 0.3 < low < 1 < high < 4
    # one prior is enough where it is on the parameter that runs off
    held = CrowAMSAA.fit_bayes(
        [10, 10], c=[0, 1], priors={"beta": priors["beta"]}
    )
    assert held.param_cri("beta") == pytest.approx([0.4377, 2.285], rel=1e-3)
    with pytest.raises(ValueError, match="have no prior"):
        CrowAMSAA.fit_bayes([10, 10], c=[0, 1])
    causes = CauseSpecificNHPP.fit_bayes(**CAUSES, priors=priors)
    assert causes.mle is None and causes.models["a"].mle is not None
    assert causes.cri(8.0, "b", on="cif").shape == (2,)


def test_another_models_search_starts_where_the_baselines_stopped():
    data = handle_xicn([10, 10, 10], c=[0, 0, 1], as_recurrent_data=True)
    start = start_from_baseline(data, CrowAMSAA)
    assert np.all(np.isfinite(start)) and start[1] > 100
    with pytest.raises(NoFiniteMaximumError):
        CrowAMSAA.fit(data)
    data = handle_xicn([3, 9, 10], c=[0, 0, 1], as_recurrent_data=True)
    np.testing.assert_array_equal(
        start_from_baseline(data, CrowAMSAA), CrowAMSAA.fit(data).params
    )


def test_a_covariate_can_give_a_late_start_a_maximum():
    # Many failures at young ages and few at old ones: no power law falls
    # fast enough for both systems together. With a rate for each system
    # the failures within each come late, and there is a maximum
    young, old = (100, 150, (120, 135, 140, 148)), (500, 1000, (850, 950))
    rows = arrays([young, old])
    assert not mean_log_time_is_late([young, old])
    assert mean_log_time_is_late([young]) and mean_log_time_is_late([old])
    with pytest.raises(NoFiniteMaximumError):
        Duane.fit(**rows)
    Z = [[float(item)] for item in rows["i"]]
    model = ProportionalIntensityNHPP.fit(**rows, Z=Z, baseline=Duane)
    assert model.maximum == "verified"
    # (each system's rate at its best: its events over the curve's rise)
    b = np.linspace(0.01, 12, 200_001)
    best = np.zeros_like(b)
    for entry, end, times in (young, old):
        n, t = len(times), np.array(times)
        best += n * np.log(b) + (b - 1) * np.log(t).sum() - n
        best += n * np.log(n / (float(end) ** b - float(entry) ** b))
    assert 0 < best.argmax() < b.size - 1
    assert -model.neg_ll() == pytest.approx(best.max(), abs=1e-6)


def late_fleet(seed=0):
    """Three systems watched from 50 to 150, about five events each."""
    rng = np.random.default_rng([2043, seed])
    return [
        (50, 150, tuple(np.sort(rng.uniform(50, 150, size=rng.poisson(5)))))
        for _ in range(3)
    ]


def test_a_bootstraps_refits_that_run_off_are_kept():
    # Left out, they would make the interval narrower: here beta falls to 0
    # on a good share of the refits, and counts at that end
    from surpyval.utils.no_maximum import BootstrapRefitWarning

    model = CrowAMSAA.fit(**arrays(late_fleet()))
    with pytest.warns(BootstrapRefitWarning) as caught:
        low, high = model.param_cb(
            "beta", method="parametric_bootstrap", n_boot=100, random_state=1
        )
    counts = caught[0].message
    assert counts.no_maximum > 5 and counts.no_estimate == 0
    assert low < 0.02 < model.params[1] < high
    # and only there: the fit itself is refused again after
    with pytest.raises(NoFiniteMaximumError):
        CrowAMSAA.fit([10, 10], c=[0, 1])


def test_a_test_of_fit_keeps_them_too():
    # As a bootstrap's bounds: no replicate is drawn again for having no
    # maximum, which would leave out what the model can do
    model = CrowAMSAA.fit(**arrays(late_fleet()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = model.cramer_von_mises(n_boot=40, random_state=2)
    assert 0 <= result.p_value <= 1
