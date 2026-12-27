"""Counted events that are all in the first interval watched, or all in the
last, leave the growth models with no maximum-likelihood fit.

With the scale at its best the log-likelihood is a function of the shape
alone. It is worked out here apart from the package, from the integrals of
each intensity over an interval written with no difference of near numbers,
and compared with what the fits do.
"""

import itertools
import warnings
from fractions import Fraction

import numpy as np
import pytest

from surpyval import prior
from surpyval.recurrent import (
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
from surpyval.recurrent.parametric._no_best_fit import order_of_counts
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

LINES = [CrowAMSAA, Duane, CoxLewis]
GROWTH = [GoelOkumoto, MusaOkumoto, YamadaDelayedS, RayleighDefects]


def log_integral(fitter, a, b, u):
    """The log of the integral over ``(a, b]`` of the intensity of shape
    ``u`` (columns), up to a constant; larger ``u`` is later for the first
    three models and earlier for the others."""
    if fitter in (CrowAMSAA, Duane):
        return u * np.log(b) + np.log(-np.expm1(u * np.log(a / b)))
    if fitter is CoxLewis:
        # (from either end, so that neither exponential overflows)
        size = np.log(-np.expm1(-np.abs(u) * (b - a)))
        return np.where(u > 0, u * b, u * a) + size
    if fitter is MusaOkumoto:
        return np.log(np.log1p(u * (b - a) / (1 + u * a)))
    if fitter is GoelOkumoto:
        return -u * a + np.log(-np.expm1(-u * (b - a)))
    if fitter is RayleighDefects:
        return -0.5 * u * a**2 + np.log(-np.expm1(-0.5 * u * (b**2 - a**2)))
    left = (1 + u * b) / (1 + u * a)
    return (
        np.log1p(u * a) - u * a + np.log(-np.expm1(np.log(left) - u * (b - a)))
    )


def profile(fitter, rows, u):
    """The log-likelihood of the counts ``rows``, ``(start, end, n)``."""
    with np.errstate(divide="ignore"):
        pieces = np.array([log_integral(fitter, a, b, u) for a, b, _ in rows])
    n = np.array([n for *_, n in rows], dtype=float)
    top = pieces.max(axis=0)
    total = top + np.log(np.sum(np.exp(pieces - top), axis=0))
    seen = n > 0
    return n[seen] @ pieces[seen] - n.sum() * total


def shapes(fitter):
    u = np.geomspace(0.05, 20.0, 60)
    return np.r_[-u[::-1], u] if fitter is CoxLewis else u


def fit(fitter, systems):
    """``fitter``'s fit to ``systems``, each ``(cuts, counts)``."""
    x, i, n = [], [], []
    for k, (cuts, counts) in enumerate(systems):
        x += [list(pair) for pair in zip(cuts, cuts[1:])]
        i += [k] * len(counts)
        n += counts
    entry = [systems[k][0][0] for k in i]
    late = {"tl": entry} if any(entry) else {}
    return fitter.fit(x, i=i, c=[2] * len(x), n=n, **late)


def rows_of(systems):
    return [
        (a, b, n)
        for cuts, counts in systems
        for a, b, n in zip(cuts, cuts[1:], counts)
    ]


ONE = [
    ([(0, 1, 2, 4), list(counts)],)
    for counts in itertools.product((0, 1, 3), repeat=3)
    if any(counts)
]
SEVERAL = [
    ([(0, 1, 4), [2, 0]], [(0, 2, 4), [1, 0]]),
    ([(0, 1, 4), [2, 0]], [(0, 4), [0]]),
    ([(0, 1, 4), [2, 0]], [(0, 1), [0]]),
    ([(0, 1, 4), [2, 0]], [(2, 4), [0]]),
    ([(0, 3, 4), [0, 2]], [(0, 2), [0]]),
    ([(0, 3, 4), [0, 2]], [(3.5, 4), [0]]),
    ([(1, 2, 4), [2, 0]], [(1, 3, 4), [1, 0]]),
    ([(1, 4), [2]], [(1, 4), [3]]),
    ([(2, 10), [3]], [(8, 10), [0]]),
]


def order(systems):
    """The order of the counts, by its definition."""
    rows = rows_of(systems)
    low = [a for a, _, n in rows if n]
    high = [b for _, b, n in rows if n]
    begun = [cuts[0] for cuts, _ in systems]
    done = [cuts[-1] for cuts, _ in systems]
    last = max(begun) <= min(low) and max(done) <= min(high)
    first = min(begun) >= max(low) and min(done) >= max(high)
    if last and first:
        return "same"
    return "last" if last else "first" if first else None


@pytest.mark.parametrize("fitter", [*LINES, *GROWTH], ids=lambda f: f.name)
def test_counts_in_the_first_or_the_last_interval_alone(fitter):
    later = 1 if fitter in LINES else -1
    seen = set()
    for systems in [*ONE, *SEVERAL]:
        found = order(systems)
        seen.add(found)
        values = profile(fitter, rows_of(systems), shapes(fitter))
        steps = later * np.diff(values)
        if found == "same":
            assert np.all(np.abs(steps) < 1e-9)
        elif found is not None:
            # (past rounding's reach the profile is at its limit)
            way = 1 if found == "last" else -1
            assert np.all(way * steps > -1e-9)
            assert way * np.sum(steps) > 0.01
        if found is None:
            continue
        with pytest.raises(NoFiniteMaximumError):
            fit(fitter, systems)
    assert seen == {"first", "last", "same", None}


@pytest.mark.parametrize("fitter", LINES, ids=lambda f: f.name)
def test_other_counts_are_fitted(fitter):
    # One event in a later interval is enough, where the profile turns
    for counts in ([5, 1, 0], [0, 2, 0], [0, 1, 5], [3, 2, 1]):
        systems = ([(0, 1, 2, 4), counts],)
        u = np.linspace(*((-9, 9) if fitter is CoxLewis else (0.01, 30)), 9999)
        values = profile(fitter, rows_of(systems), u[u != 0])
        assert 0 < values.argmax() < values.size - 1
        model = fit(fitter, systems)
        assert model.maximum == "not proven"


def test_what_is_said():
    weeks = np.array([[0, 1], [1, 2], [2, 3.0]])
    with pytest.raises(NoFiniteMaximumError) as error:
        CrowAMSAA.fit(weeks, c=[2] * 3, n=[5, 0, 0])
    message = str(error.value)
    assert "every event was in the first interval watched, from 0" in message
    assert "as beta falls to 0" in message
    assert "count the events in more, shorter intervals" in message
    with pytest.raises(NoFiniteMaximumError, match="last interval .* up to 3"):
        CoxLewis.fit(weeks, c=[2] * 3, n=[0, 0, 4])
    # A single interval: any beta, with the scale that goes with it
    with pytest.raises(NoFiniteMaximumError) as error:
        CrowAMSAA.fit(weeks[:1] * 10, c=[2], n=[7])
    assert "one interval, 0 to 10, in which" in str(error.value)
    assert "every beta fits them equally" in str(error.value)
    # The growth models' curves do it all at once at the start
    for fitter, how in (
        (GoelOkumoto, "b grows without bound"),
        (RayleighDefects, "c falls to 0"),
        (MusaOkumoto, "lambda0 grows without bound"),
        (InflectionS, "b grows without bound"),
    ):
        with pytest.raises(NoFiniteMaximumError, match=how):
            fitter.fit(weeks, c=[2] * 3, n=[5, 0, 0])


def test_inflection_s_and_the_effort_clock():
    weeks = np.array([[0, 1], [1, 2], [2, 3.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NoFiniteMaximumError):
            InflectionS.fit(weeks, c=[2] * 3, n=[0, 0, 4])
        # The first two weeks hold no effort, so the third is the first
        clock = EffortClock(CrowAMSAA, ([1, 2, 3, 4], [1, 1, 5, 5]))
        with pytest.raises(NoFiniteMaximumError, match="testing effort"):
            clock.fit(weeks, c=[2] * 3, n=[4, 0, 0])


def test_a_known_time_among_the_counts():
    # An exact time is an interval of no length: one at the very end, and
    # a count of the last interval, have no maximum; one before it does
    x = [[0, 2], [2, 4], [4, 4]]
    with pytest.raises(NoFiniteMaximumError, match="last interval"):
        CrowAMSAA.fit(x, c=[2, 2, 0], n=[0, 2, 1])
    x = [[0, 2], [2, 3], [3, 3], [3, 4]]
    assert CrowAMSAA.fit(x, c=[2, 2, 0, 2], n=[0, 2, 1, 1]).params.size == 2


def test_unequal_watches():
    # Three events in the one interval of a system watched from 2 to 10,
    # beside a quiet system watched from 8 to 10. They are not in the last
    # interval, for the quiet watch starts after theirs does; they are in
    # the first, for no watch starts or ends before it
    events = [(2, 10), [3]]
    quiet = (events, [(8, 10), [0]])
    assert order(quiet) == "first"

    # With the scale at its best, the likelihood is that of the events'
    # share of all that is expected, 1 / (1 + r)
    def r(b):
        return Fraction(10**b - 8**b, 10**b - 2**b)

    # (which falls as the shape grows, from its limit as that falls to 0)
    ratios = [r(b) for b in range(1, 12)]
    assert ratios == sorted(set(ratios))
    assert np.log(10 / 8) / np.log(10 / 2) < ratios[0]
    for fitter in (CrowAMSAA, CoxLewis):
        with pytest.raises(NoFiniteMaximumError, match="first interval"):
            fit(fitter, quiet)
    # Beside one watched from 4 to 6, or from 1 to 20, they are in neither,
    # and nothing is said. That does not prove a maximum: beside the first,
    # the share nears 1 as the shape of either model grows without bound
    assert order((events, [(4, 6), [0]])) is None
    assert order((events, [(1, 20), [0]])) is None
    # Alone, or beside one watched as long, every shape fits equally
    for other in ([], [[(2, 10), [0]]]):
        with pytest.raises(NoFiniteMaximumError, match="fits them equally"):
            fit(CrowAMSAA, (events, *other))


@pytest.mark.parametrize("fitter", GROWTH, ids=lambda f: f.name)
def test_a_late_mean_time_does_not_refuse_systems_watched_apart(fitter):
    # Two events in one system watched to 10, and one in another watched
    # from 1 to 8. Their mean time is later than the model's limit puts it,
    # but a curve that levels off has just 2 and 1 expected: none is more
    # likely, and the limits have a log-likelihood 0.018 lower or more
    model = fit(fitter, ([(0, 10), [2]], [(1, 8), [1]]))
    assert model.maximum == "not proven"
    expected = [model.cif(10), model.cif(8) - model.cif(1)]
    assert np.ravel(expected) == pytest.approx([2, 1], rel=1e-3)
    best = np.log(2) - 3
    assert -model.neg_ll() == pytest.approx(best)
    # (a constant rate, and one rising in proportion to time)
    for share in (7 / 17, 63 / 163):
        limit = np.log(share) + 2 * np.log(1 - share)
        limit += 3 * np.log(3) - np.log(2) - 3
        assert best > limit + 0.018


@pytest.mark.parametrize("fitter", [GoelOkumoto, YamadaDelayedS])
def test_a_late_mean_time_refuses_systems_watched_together(fitter):
    # The slope of the profile only falls, as the shape grows, where all
    # were watched over the same time: from below 0 it cannot come back
    systems = ([(0, 5, 10), [0, 3]], [(0, 2, 10), [0, 2]])
    values = profile(fitter, rows_of(systems), np.linspace(0.01, 3.0, 400))
    assert np.all(np.diff(values) < 0) and np.all(np.diff(values, 2) < 0)
    with pytest.raises(NoFiniteMaximumError, match="is not earlier than"):
        fit(fitter, systems)


def test_a_search_that_ends_where_the_likelihood_has_no_value():
    # The first search ends where nothing is expected in an interval, and
    # nothing was seen: 0 log 0. The data were refused for it
    model = RayleighDefects.fit(
        [[0.5, 0.5], [0.5, 5], [7, 7], [7, 10], [2, 10], [2, 5], [5, 10]],
        i=[0, 0, 0, 0, 1, 2, 2],
        c=[0, 2, 0, 2, 2, 2, 2],
        n=[1, 0, 1, 0, 2, 0, 0],
        tl=[0, 0, 0, 0, 2, 2, 2],
    )
    assert model.maximum == "not proven"
    # (4 expected in all, as many as were seen)
    seen = 2 * (model.cif(10) - model.cif(2)) + model.cif(10)
    assert float(np.ravel(seen)[0]) == pytest.approx(4, rel=1e-4)


def test_nothing_is_said_of_truncated_counts():
    data = handle_xicn(
        [[0, 1], [1, 2]], c=[2, 2], n=[3, 0], tr=5, as_recurrent_data=True
    )
    assert order_of_counts(data.split_for_nhpp_likelihood()) is None


def test_priors_hold_what_the_counts_do_not():
    model = CrowAMSAA.fit_bayes(
        [[0, 1], [1, 2]],
        c=[2, 2],
        n=[5, 0],
        priors={
            "beta": prior.around(1, between=(0.5, 2)),
            "alpha": prior.around(1, between=(0.1, 10)),
        },
    )
    assert model.mle is None
    low, high = model.param_cri("beta")
    assert 0 < low < high < 2
