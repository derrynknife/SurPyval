"""Proportional intensity fits refuse data with no maximum, and no others.

The log-likelihood of events at exact times is concave in the scale, the
shape and the coefficients together, so it has no maximum exactly where it
never falls along some direction: ``da + db v + dg'Z`` is 0 at every event
and not above 0 at either end of any stretch watched (``v`` is the time for
Cox-Lewis; a constant rate has no ``db``). On small whole numbers every
direction there can be is tried here in exact arithmetic, apart from the
package: an extreme one is held by as many rows as leave it free to scale.

For the power laws, whose ``v`` is a logarithm, one covariate of two levels
is the same as a scale for each group, and the verdict is worked out group
by group, in 60 digits.
"""

import itertools
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from surpyval import prior
from surpyval.recurrent import (
    HPP,
    CauseSpecificProportionalIntensity,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GoelOkumoto,
    ProportionalIntensityHPP,
    ProportionalIntensityNHPP,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent.regression._growth_limit import settled
from surpyval.recurrent.regression._separation import no_maximum, watched_of
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

ONE_LEVEL = [(0.0,), (1.0,)]


# ---------------------------------------------------------------------------
# The histories, and the exact verdicts
# ---------------------------------------------------------------------------
def arrays(systems):
    """Systems ``(entry, end, times, z)`` as ``fit`` takes them."""
    out = {"x": [], "i": [], "c": [], "tl": [], "Z": []}
    for k, (entry, end, times, z) in enumerate(systems):
        for t, flag in [*((t, 0) for t in times), (end, 1)]:
            for key, value in zip(out, (t, k, flag, entry, list(z))):
                out[key].append(value)
    if not any(out["tl"]):
        del out["tl"]
    return out


def null_vectors(rows, size):
    """A basis of the vectors at right angles to every one of ``rows``."""
    rows = [[Fraction(v) for v in row] for row in rows]
    pivots = []
    for j in range(size):
        k = len(pivots)
        found = next((r for r in range(k, len(rows)) if rows[r][j]), None)
        if found is None:
            continue
        rows[k], rows[found] = rows[found], rows[k]
        rows[k] = [v / rows[k][j] for v in rows[k]]
        for r in range(len(rows)):
            if r != k and rows[r][j]:
                times = rows[r][j]
                rows[r] = [a - times * b for a, b in zip(rows[r], rows[k])]
        pivots.append(j)
        if len(pivots) == len(rows):
            break
    out = []
    for free in set(range(size)) - set(pivots):
        v = [Fraction(int(j == free)) for j in range(size)]
        for r, j in enumerate(pivots):
            v[j] = -rows[r][free]
        out.append(v)
    return out


def runs_off(events, watched):
    """Whether some direction is 0 on the rows ``events``, not above 0 on
    ``watched``, and below 0 on one of those."""
    size = len(watched[0])

    def along(d, row):
        return sum(a * b for a, b in zip(d, row))

    rows = sorted({*events, *watched})
    for m in range(size):
        for held in itertools.combinations(rows, m):
            for v in null_vectors(held, size):
                for d in (v, [-a for a in v]):
                    moves = [along(d, row) for row in watched]
                    if (
                        not any(along(d, row) for row in events)
                        and max(moves) <= 0
                        and min(moves) < 0
                    ):
                        return True
    return False


def columns(systems, time):
    """The rows ``(1, [time,] Z)`` of the events and of the ends (and
    starts) of what was watched, for :func:`runs_off`."""
    events, watched = [], []
    for entry, end, times, z in systems:
        z = tuple(int(v) for v in z)
        events += [(1, *((t,) if time else ()), *z) for t in times]
        ends = [(entry,), (end,)] if time else [()]
        watched += [(1, *at, *z) for at in ends]
    return events, watched


def power_law_has_a_maximum(systems):
    """With a scale for each group of ``Z``."""
    groups = {}
    for entry, end, times, z in systems:
        groups.setdefault(z, []).append((entry, end, times))
    if any(not any(s[2] for s in own) for own in groups.values()):
        return False  # a quiet group
    if all(
        t == max(s[1] for s in own)
        for own in groups.values()
        for _, _, times in own
        for t in times
    ):
        return False  # every event at the end of its group's watch
    if any(entry == 0 for entry, *_ in systems):
        return True
    with localcontext() as context:
        context.prec = 60
        slope = Decimal(0)
        for own in groups.values():
            w = [Decimal(s[0]).ln() for s in own]
            y = [Decimal(s[1]).ln() for s in own]
            v = [Decimal(t).ln() for s in own for t in s[2]]
            square = sum(b * b - a * a for a, b in zip(w, y))
            span = sum(b - a for a, b in zip(w, y))
            slope += sum(v) - len(v) * square / (2 * span)
        return slope > Decimal("1e-50")


def growth_slope(systems, p, m):
    """The slope of the log-likelihood of a growth model from its limit, a
    rate of ``t**(p - 1)`` with a scale for each group, as the rate comes to
    fall with ``t**m``; ``None`` where a group has no event. There is a
    maximum exactly where it is above 0."""
    groups = {}
    for entry, end, times, z in systems:
        groups.setdefault(z, []).append((entry, end, times))
    slope = Fraction(0)
    for own in groups.values():
        times = [t for s in own for t in s[2]]
        if not times:
            return None
        span = sum(Fraction(b**p - a**p, p) for a, b, _ in own)
        moment = sum(
            Fraction(b ** (p + m) - a ** (p + m), p + m) for a, b, _ in own
        )
        slope += len(times) * moment / span - sum(t**m for t in times)
    return slope


def small_systems(ages, entries, events, levels):
    one = [
        (entry, end, times, z)
        for entry in entries
        for end in ages
        if end > entry
        for k in range(events + 1)
        for times in itertools.combinations_with_replacement(
            [a for a in ages if entry < a <= end], k
        )
        for z in levels
    ]
    return [
        h
        for h in itertools.combinations_with_replacement(one, 2)
        if h[0][3] != h[1][3] and 1 <= len(h[0][2]) + len(h[1][2]) <= events
    ]


SMALL = [
    *small_systems((1, 3), (0,), 2, ONE_LEVEL),
    *small_systems((2, 4), (1,), 3, ONE_LEVEL),
    *small_systems((2, 3, 6), (0, 1), 2, ONE_LEVEL),
]


def said(baseline, systems):
    """The check's own answer (``None`` for a maximum, or not proven)."""
    data = handle_xicn(**arrays(systems), as_recurrent_data=True)
    free = np.arange(len(systems[0][3]))
    return no_maximum(baseline, watched_of(data), free, ["g", "h"])


# ---------------------------------------------------------------------------
# One covariate, and two
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "baseline", [None, Duane, CrowAMSAA, CoxLewis], ids=str
)
def test_two_groups(baseline):
    counts = {True: 0, False: 0}
    for systems in SMALL:
        if baseline in (Duane, CrowAMSAA):
            exists = power_law_has_a_maximum(systems)
        else:
            exists = not runs_off(*columns(systems, baseline is CoxLewis))
        counts[exists] += 1
        assert (said(baseline, systems) is None) == exists, systems
    assert min(counts.values()) > 40


@pytest.mark.parametrize(
    "baseline, p, m",
    [(GoelOkumoto, 1, 1), (YamadaDelayedS, 2, 1), (RayleighDefects, 2, 2)],
    ids=str,
)
def test_two_groups_of_a_growth_model(baseline, p, m):
    counts = {True: 0, False: 0}
    ties = 0
    for systems in SMALL:
        slope = growth_slope(systems, p, m)
        if slope is not None:
            # (what is refused, and what is only not refused, told apart)
            data = handle_xicn(**arrays(systems), as_recurrent_data=True)
            want = "best" if slope > 0 else "limit" if slope else None
            assert settled(baseline, watched_of(data)) == want, systems
        if slope == 0:
            # No maximum, and too near to one for floats to tell
            ties += 1
            assert said(baseline, systems) is None, systems
            continue
        exists = slope is not None and slope > 0
        counts[exists] += 1
        assert (said(baseline, systems) is None) == exists, systems
    # (39 of these histories have a best fit for Goel-Okumoto)
    assert min(counts.values()) > 20
    assert ties > 5 or p == 2


@pytest.mark.parametrize("baseline", [None, CoxLewis], ids=str)
def test_two_covariates_of_three_levels(baseline):
    rng = np.random.default_rng([2043, 21])
    counts = {True: 0, False: 0}
    while sum(counts.values()) < 150:
        systems = []
        for _ in range(rng.integers(3, 6)):
            entry = int(rng.integers(0, 3))
            end = int(rng.integers(entry + 1, 9))
            k = rng.choice([0, 1, 2])
            times = tuple(int(v) for v in rng.integers(entry + 1, end + 1, k))
            z = tuple(int(v) for v in rng.integers(0, 3, 2))
            systems.append((entry, end, times, z))
        events, watched = columns(systems, baseline is CoxLewis)
        whole = np.array([(1, *s[3]) for s in systems])
        if not events or np.linalg.matrix_rank(whole) < 3:
            continue
        exists = not runs_off(events, watched)
        counts[exists] += 1
        assert (said(baseline, systems) is None) == exists, systems
    assert min(counts.values()) > 15


@pytest.mark.parametrize(
    "fitter, baseline",
    [
        (ProportionalIntensityHPP, None),
        (ProportionalIntensityNHPP, Duane),
        (ProportionalIntensityNHPP, CoxLewis),
    ],
    ids=str,
)
def test_the_fits_refuse_and_fit_as_the_check_says(fitter, baseline):
    options = {} if baseline is None else {"baseline": baseline}
    for systems in SMALL[::9]:
        why = said(baseline, systems)
        if why is None:
            model = fitter.fit(**arrays(systems), **options)
            assert model.maximum == "verified", systems
            assert np.max(np.abs(model.coeffs)) < 20
        else:
            with pytest.raises(NoFiniteMaximumError):
                fitter.fit(**arrays(systems), **options)


# ---------------------------------------------------------------------------
# What is said
# ---------------------------------------------------------------------------
QUIET = {
    "x": [4.0, 7, 10, 10, 10, 10],
    "i": [1, 1, 1, 2, 3, 4],
    "c": [0, 0, 1, 1, 1, 1],
    "Z": [[1.0, 3]] * 3 + [[1.0, 5], [0, 4], [0, 2]],
}


def test_the_covariates_that_separate_are_named():
    log = pd.DataFrame(QUIET["Z"], columns=["harsh", "age"])
    log = log.assign(**{k: QUIET[k] for k in "xic"})
    columns = dict(x_col="x", i_col="i", c_col="c")
    with pytest.raises(NoFiniteMaximumError) as error:
        ProportionalIntensityHPP.fit_from_df(log, Z_cols="harsh", **columns)
    message = str(error.value)
    assert "the coefficient of 'harsh' runs off" in message
    assert "as a group of items with no event does" in message
    assert "penalizer=0.1" in message
    assert "priors={'harsh': surpyval.prior.between(-2, 2)}" in message
    # The remedies it names work
    one = {**QUIET, "Z": [z[:1] for z in QUIET["Z"]]}
    pen = ProportionalIntensityHPP.fit(**one, penalizer=0.1)
    assert np.all(np.isfinite(pen.coeffs))
    for fitter in (ProportionalIntensityHPP, ProportionalIntensityNHPP):
        posterior = fitter.fit_bayes(
            **one, priors={"coef_0": prior.between(-2, 2)}
        )
        low, high = posterior.param_cri("coef_0")
        assert -2 < low < 0 < high < 4
        # There is no estimate for the prior to disagree with
        assert posterior.diagnostics["prior_conflict"] == []
        assert "max. lik.   nan\n" in str(posterior.compare())
    # A second covariate that does not separate is not blamed
    more = {
        "x": [*QUIET["x"], 3, 10, 5, 10],
        "i": [*QUIET["i"], 5, 5, 6, 6],
        "c": [*QUIET["c"], 0, 1, 0, 1],
        "Z": [*QUIET["Z"], [1, 5], [1, 5], [1, 2], [1, 2]],
    }
    with pytest.raises(NoFiniteMaximumError, match="of 'coef_0' runs"):
        ProportionalIntensityHPP.fit(**more)


@pytest.mark.parametrize(
    "baseline, shape", [(Duane, "alpha"), (CrowAMSAA, "beta")]
)
def test_the_covariates_alone_are_not_enough(baseline, shape):
    # Two groups watched to 100 and 200, the one event of each at its very
    # end: no covariate separates them, and the shape grows for ever
    data = {
        "x": [100, 100, 200, 200],
        "Z": [[0.0], [0], [1], [1]],
        "i": [1, 1, 2, 2],
        "c": [0, 1, 0, 1],
    }
    assert ProportionalIntensityHPP.fit(**data).maximum == "verified"
    with pytest.raises(NoFiniteMaximumError) as error:
        ProportionalIntensityNHPP.fit(**data, baseline=baseline)
    message = str(error.value)
    assert f"as {shape} runs off, and the coefficient of 'coef_0'" in message
    assert "every event is at the very end of what was watched" in message


def test_late_starts_with_covariates():
    young, old = (5, 10, (5.1, 5.2, 5.5), (0.0,)), (5, 20, (6.0,), (1.0,))
    rows = arrays([young, old])
    with pytest.raises(NoFiniteMaximumError, match="beta falls to 0 .noth"):
        ProportionalIntensityNHPP.fit(**rows, baseline=CrowAMSAA)
    model = ProportionalIntensityNHPP.fit(**rows, baseline=CoxLewis)
    assert model.maximum == "verified"
    # An exact tie, as with no covariates: 2 * 2 = 1 * 4 in each group
    tie = [(1, 4, (2, 2), (0.0,)), (1, 4, (2, 2), (1.0,))]
    assert not power_law_has_a_maximum(tie)
    assert "falls to 0" in said(CrowAMSAA, tie)


# ---------------------------------------------------------------------------
# Covariates that change
# ---------------------------------------------------------------------------
CHANGED = {
    "i": [1, 1, 1, 1],
    "xl": [0, 5, 6, 7],
    "xr": [5, 6, 7, 10],
    "c": [1, 0, 0, 1],
}


def test_a_stretch_with_no_event_of_covariates_that_change():
    # One item, at Z = 1 to 5 with no event and at Z = 0 after it with two:
    # HPP called a coefficient of -12.7 a verified maximum
    Z = [[1.0], [0], [0], [0]]
    b = np.array([0, -2, -5, -10, -20.0])
    rate = 2 / (5 + 5 * np.exp(b))
    assert np.all(np.diff(2 * np.log(rate) - 2) > 0)
    fits = [lambda: ProportionalIntensityHPP.fit_tvc(**CHANGED, Z=Z)]
    for baseline in (Duane, CrowAMSAA, CoxLewis):
        fits.append(
            lambda baseline=baseline: ProportionalIntensityNHPP.fit_tvc(
                **CHANGED, Z=Z, baseline=baseline
            )
        )
    for fit in fits:
        with pytest.raises(NoFiniteMaximumError) as error:
            fit()
        assert "'coef_0' runs off" in str(error.value)
        # (such a fit has no penalty and no Bayesian fit to offer)
        assert "penalizer" not in str(error.value)
        assert "fit_bayes" not in str(error.value)


def test_each_change_is_the_end_of_something_watched():
    # Z rises for a time in which nothing happens, in an item with events
    # before and after it. The ends of its record say nothing of that
    rows = {
        "i": [1] * 5,
        "xl": [0, 2, 4, 6, 8],
        "xr": [2, 4, 6, 8, 10],
        "c": [0, 1, 1, 0, 1],
    }
    with pytest.raises(NoFiniteMaximumError):
        ProportionalIntensityHPP.fit_tvc(**rows, Z=[0, 0, 1, 0, 0])
    # With an event in it there is a maximum; and a row cut in two with
    # the same covariates changes nothing
    rows["c"] = [0, 1, 0, 0, 1]
    model = ProportionalIntensityHPP.fit_tvc(**rows, Z=[0, 0, 1, 0, 0])
    assert model.maximum == "verified"
    assert model.coeffs == pytest.approx([np.log((1 / 2) / (2 / 8))])


def test_fixed_covariates_are_the_same_either_way():
    for systems in SMALL[::17]:
        rows = {k: [] for k in ("i", "xl", "xr", "c", "Z")}
        for k, (entry, end, times, z) in enumerate(systems):
            cuts = sorted({entry, *times, end})
            if len(cuts) != len(times) + 1 + (end not in times):
                break  # (two events at once are not two rows)
            for a, b in zip(cuts, cuts[1:]):
                for key, v in zip(rows, (k, a, b, int(b not in times), z)):
                    rows[key].append(v)
        else:
            if said(None, systems) is None:
                ProportionalIntensityHPP.fit_tvc(**rows)
            else:
                with pytest.raises(NoFiniteMaximumError):
                    ProportionalIntensityHPP.fit_tvc(**rows)


# ---------------------------------------------------------------------------
# What is left alone
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("baseline", [None, CrowAMSAA, CoxLewis, GoelOkumoto])
def test_counts_of_a_group_with_no_event(baseline):
    # Two groups, each inspected twice: there is a maximum for a constant
    # rate exactly where both had an event, whenever they had it. For the
    # others a group with none is as clear, and the rest is left to the fit,
    # but for a growth model, as the groups were watched over the same time:
    # there the events, each at the middle of its interval, come before the
    # middle of the watch, and not all in the first intervals
    def fitted(x, Z, **rows):
        if baseline is None:
            return ProportionalIntensityHPP.fit(x, Z, **rows)
        return ProportionalIntensityNHPP.fit(x, Z, baseline=baseline, **rows)

    x = [[0, 5], [5, 10], [0, 4], [4, 10]]
    rows = {"i": [1, 1, 2, 2], "c": [2] * 4}
    Z = [[1.0], [1], [0], [0]]
    for n in itertools.product((0, 2, 3), repeat=4):
        if not any(n):
            continue
        data = handle_xicn(x, n=n, Z=Z, as_recurrent_data=True, **rows)
        why = no_maximum(baseline, watched_of(data), np.array([0]), ["g"])
        both = sum(n[:2]) > 0 and sum(n[2:]) > 0
        if baseline is GoelOkumoto and both:
            middle = Fraction(sum(np.multiply(n, (5, 15, 4, 14)).tolist()), 2)
            late = middle - 5 * sum(n)
            both = late <= 0 and n[1] + n[3] > 0
        assert (why is None) == both, n
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' runs off"):
        fitted(x, Z, n=[2, 1, 0, 0], **rows)
    if baseline is None:
        model = fitted(x, Z, n=[2, 1, 0, 1], **rows)
        assert model.maximum == "verified"
        assert model.coeffs == pytest.approx([np.log(3)], rel=1e-4)


def test_counts_of_covariates_that_change():
    rows = {"i": [1, 1, 2], "xl": [0, 4, 0], "xr": [4, 9, 9], "c": [2] * 3}
    fit = ProportionalIntensityHPP.fit_tvc
    with pytest.raises(NoFiniteMaximumError, match="'coef_0' runs off"):
        fit(**rows, Z=[0, 1, 0], n=[2, 0, 1])
    model = fit(**rows, Z=[0, 1, 0], n=[2, 1, 1])
    assert model.maximum == "verified"
    assert model.coeffs == pytest.approx(
        [np.log((1 / 5) / (3 / 13))], abs=1e-5
    )


def test_truncated_data_are_left_to_the_fit():
    data = handle_xicn(
        [4, 6], i=[1, 2], tr=10, Z=[[0.0], [1]], as_recurrent_data=True
    )
    assert watched_of(data) is None


def test_an_inspection_that_found_nothing_is_time_watched():
    data = handle_xicn(
        [[0, 3], [5, 5], [0, 9]],
        i=[1, 1, 2],
        c=[2, 0, 2],
        n=[0, 1, 0],
        Z=[[1.0], [1], [0]],
        as_recurrent_data=True,
    )
    watched = watched_of(data)
    assert watched.exact
    assert watched.end.sum() - watched.start.sum() == 5 + 9
    why = no_maximum(None, watched, np.array([0]), ["g"])
    assert "'g' runs off" in why


def test_a_covariate_with_no_coefficient_is_not_blamed():
    # The second column is constant, so aliased: it is out of the fit, and
    # of the check
    Z = [[z[0], 7.0] for z in QUIET["Z"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(NoFiniteMaximumError, match="of 'coef_0' runs"):
            ProportionalIntensityHPP.fit(**{**QUIET, "Z": Z})


def test_a_type_of_event_that_a_group_never_has():
    with pytest.raises(NoFiniteMaximumError, match="^Cause 'b': .*'coef_0'"):
        CauseSpecificProportionalIntensity.fit(
            [4, 6, 10, 5, 10],
            Z=[[1.0], [1], [1], [0], [0]],
            i=[1, 1, 1, 2, 2],
            c=[0, 0, 1, 0, 1],
            e=["a", "b", None, "a", None],
            baseline=HPP,
        )
    # (each type is seen under one value of the covariate alone)
    with pytest.raises(NoFiniteMaximumError, match="^Cause '[ab]': "):
        CauseSpecificProportionalIntensity.fit_tvc(
            **CHANGED,
            Z=[[0.0], [0], [1], [1]],
            e=[None, "b", "a", None],
            baseline=HPP,
        )


def test_a_bootstraps_separated_refits_are_kept():
    # Four systems with two events in a group: resamples with none of the
    # one that had them run off, and count at that end
    data = {
        "x": [4, 10, 7, 10, 3, 10, 5, 8, 10],
        "i": [1, 1, 2, 2, 3, 3, 4, 4, 4],
        "c": [0, 1, 0, 1, 0, 1, 0, 0, 1],
        "Z": [[0.0]] * 4 + [[1.0]] * 5,
    }
    data = {k: [*v, v[-1]] for k, v in data.items()}
    data["i"][-1], data["Z"][-1] = 5, [0.0]
    model = ProportionalIntensityHPP.fit(**data)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        low, high = model.param_cb(
            "coef_0", method="parametric_bootstrap", n_boot=60, random_state=3
        )
    counts = [w.message for w in caught if hasattr(w.message, "no_maximum")]
    assert counts and counts[0].no_maximum > 2
    assert low < model.coeffs[0] < high
