"""The Logistic and the LogLogistic on failures and running units that all
entered at one age: whether there is a best answer is told by two sums
(Theorem 7a of docs/proofs/truncated.rst)."""

import warnings

import numpy as np
import pytest
from mpmath import mp
from scipy.special import log_expit

import surpyval as sp
from surpyval.univariate.parametric.fitters import _truncated_maximum as tm
from surpyval.univariate.parametric.fitters.windowed_check import (
    theorem_of_none,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

#: entry, failures, their counts, running, their counts: worked out by hand
#: and by a program of its own; there is a best answer in the first three
CASES = [
    (2, [3, 4, 5, 6], [1, 1, 1, 1], [], [], True),
    (2, [4, 5], [2, 3], [6], [4], True),
    (0, [1, 2, 3], [1, 1, 1], [], [], True),
    (2, [2.5, 3, 4, 9], [1, 1, 1, 1], [], [], False),
    (2, [2.5, 4], [3, 2], [12], [4], False),
    (2, [2.2, 3, 8], [1, 1, 1], [], [], False),
]


def quietly(dist, **data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(**data)


def given(name, entry, failed, counts, running, more):
    """The data on the ages of ``name``."""
    x, tl = np.array([*failed, *running], float), float(entry)
    if name == "LogLogistic":
        x, tl = np.exp(x), np.exp(tl)
    c = [0] * len(failed) + [1] * len(running)
    return dict(x=x, c=c, n=[*counts, *more], tl=tl)


@pytest.mark.parametrize("name", ["Logistic", "LogLogistic"])
@pytest.mark.parametrize("case", CASES)
def test_two_sums_tell_whether_there_is_a_best_answer(name, case):
    dist, data = getattr(sp, name), given(name, *case[:-1])
    if case[-1]:
        model = quietly(dist, **data)
        assert model.maximum in ("verified", "not proven")
        assert model.maximum_exists is True
        return
    with pytest.raises(NoFiniteMaximumError, match="at the same age") as e:
        dist.fit(**data)
    # what the message advises gives a fit
    spread, value = dist.parameter_names[1], str(e.value).split(" at a value ")
    word, held = value[1].split()[:2]
    assert f"fix {spread}" in str(e.value)
    assert word == ("above" if name == "LogLogistic" else "below")
    held = float(held) * (1.05 if word == "above" else 0.95)
    model = quietly(dist, **data, fixed={spread: held})
    assert model.maximum in ("verified", "not proven")
    # and a fit made all the same runs to the law that the message names
    with fit_anyway():
        model = quietly(dist, **data)
    limit = tm.best_limit(dist, model.surv_data).log_likelihood
    assert tm.likelihood_at(dist, model.surv_data, model.params) < limit
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is False
    named = theorem_of_none(dist, model.surv_data)
    assert named == "proofs/truncated: Theorem 7a"


def test_the_sums_agree_with_a_direct_search():
    """On random samples: where the sums say that there is none, no member of
    a wide grid reaches the limit, and where they say that there is one, some
    member is above it."""
    a = np.geomspace(0.01, 60, 160)[:, None, None]
    # (the log odds to have failed by the entry)
    c = np.linspace(-60, 25, 341)[None, :, None]
    tally = {"early": 0, "late": 0}
    for seed in range(150):
        rng = np.random.default_rng([2026, seed])
        size = int(rng.integers(2, 9))
        t = np.round(rng.weibull(rng.choice([0.5, 1, 2]), size) + 0.05, 2)
        ran = rng.random(size) < rng.choice([0, 0.4])
        ran[0] = False
        n = rng.integers(1, 4, size)
        data = sp.SurpyvalData(3 + t, ran.astype(int), n=n, tl=3.0)
        rows = tm.truncated_rows(sp.Logistic, data)
        if tm.settled(rows) is False:
            continue
        came = tm.one_entry_came(rows, False)[0]
        z = a * t + c
        each = np.where(ran, 0.0, np.log(a) + log_expit(z)) + log_expit(-z)
        found = np.max((each - log_expit(-c)) @ n)
        d = n[~ran].sum()
        limit = d * np.log(d / (n @ t)) - d
        if came == "early":
            assert found < limit + 1e-9
        else:
            assert came == "late"
            hazard, slope = d / (n @ t), tm.one_entry_came(rows, False)[1]
            assert hazard > slope
            # (just past the edge the best is above by next to nothing)
            assert found > limit or hazard < 1.05 * slope
        tally[came] += 1
    assert min(tally.values()) >= 20


def test_what_the_sums_do_not_cover_is_left_to_the_search():
    early = dict(x=[2.5, 3, 4, 9], tl=2)

    def said(**more):
        data = sp.SurpyvalData(**{**early, **more})
        rows = tm.truncated_rows(sp.Logistic, data)
        return tm.one_entry_came(rows, False)[0]

    assert said() == "early"
    # two entry ages, a unit found failed, a window that ends
    assert said(tl=[2, 2, 2, 1.9]) == ""
    assert said(c=[0, 0, -1, 0]) == ""
    assert said(tr=[20, np.inf, np.inf, np.inf]) == ""
    # a known hazard ratio is another family
    data = sp.SurpyvalData(**early)
    assert tm.windows_prove_none(sp.Logistic, data) is not None
    assert tm.windows_prove_none(sp.Logistic, data, 2.0) is None


def side_of_the_edge(t, failed, n):
    """The sign of what the number of units has over the sum that is held to
    it, in 60 digits: above 0 there is a best answer. ``t`` are exact."""
    with mp.workdps(60):
        d = mp.fsum(k for k, f in zip(n, failed) if f)
        hazard = d / mp.fsum(k * v for k, v in zip(n, t))
        return mp.fsum(
            k * (1 - (1 + f) * mp.exp(-hazard * v))
            for k, f, v in zip(n, failed, t)
        )


@pytest.mark.parametrize("logs", [False, True])
def test_next_to_the_edge_the_side_is_right_or_not_told(logs):
    """The last age is moved onto the edge, and off it by 1e-15 to 1e-5 of
    itself: a side that is told is the one that 60 digits give, whatever the
    size of the ages beside their spread, and far enough off it is told."""
    told = 0
    for seed in range(60):
        rng = np.random.default_rng([2027, seed])
        size = int(rng.integers(3, 8))
        entry = float(10.0 ** rng.integers(-3, 7))
        wide = entry if logs else 1.0
        x = entry + wide * rng.uniform(0.05, 1.0, size)
        n = rng.integers(1, 6, size)
        failed = np.ones(size, bool) & (rng.random(size) < 0.7)
        failed[0], failed[-1] = True, False

        def exact(ages):
            ages = [mp.mpf(float(v)) for v in ages]
            first = mp.mpf(entry)
            if logs:
                return [mp.log(v / first) for v in ages]
            return [v - first for v in ages]

        def side(last):
            return side_of_the_edge(exact([*x[:-1], last]), failed, n)

        with mp.workdps(60):
            low, high = entry + 1e-6 * wide, entry + 1e6 * wide
            if side(low) * side(high) > 0:
                continue
            for _ in range(200):
                middle = np.sqrt((low - entry) * (high - entry)) + entry
                if side(low) * side(middle) > 0:
                    low = middle
                else:
                    high = middle
            for off in (
                0,
                *(s * 10.0**-k for k in range(5, 16) for s in (1, -1)),
            ):
                last = entry + (low - entry) * (1 + off)
                data = sp.SurpyvalData(
                    [*x[:-1], last], (~failed).astype(int), n=n, tl=entry
                )
                dist = sp.LogLogistic if logs else sp.Logistic
                rows = tm.truncated_rows(dist, data)
                came = tm.one_entry_came(rows, logs)[0]
                if came:
                    assert (came == "late") == (side(last) > 0)
                    told += 1
                else:
                    assert abs(off) < 1e-5 or entry > 1e5
    assert told > 100
