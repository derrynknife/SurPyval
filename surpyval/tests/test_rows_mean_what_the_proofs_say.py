"""The step from what a user types to the rows the proofs are about
(``docs/proofs/rows.rst``): every order of a row's ages, and what does and
does not change a likelihood."""

import itertools
import json
import math
from collections import Counter

import numpy as np
import pytest

from surpyval import (
    Exponential,
    KaplanMeier,
    NelsonAalen,
    Poisson,
    SurpyvalData,
    Turnbull,
    Weibull,
    WeibullPH,
    life_table,
)
from surpyval.univariate.nonparametric.fleming_harrington import fh_h
from surpyval.univariate.nonparametric.rank_adjust import rank_adjust

INF = math.inf
NAN = math.nan
#: Four finite ages: the ages of a row, with ties, are in one of the orders
#: that four of these and the infinite ones can be in.
AGES = (-INF, 1.0, 2.0, 3.0, 4.0, INF)
FLAGS = (None, -1, 0, 1, 2)
FORMS = ("one", "pair", "xl and xr", "t", "beside a range", "x, xl and xr")


# What a row says, from the documentation alone -------------------------


def said(a, b, c):
    """``("at", x)`` or ``("in", low, high)``, or ``None`` where the ages
    and the flag do not go together."""
    if a > b or a == INF or b == -INF:
        return None
    if a < b:
        if (a, b) == (-INF, INF) or c not in (None, 2):
            return None
        return ("in", a, b)
    if c == 1:
        return ("in", a, INF)
    if c == -1:
        return ("in", -INF, a)
    return ("at", a)


def legal(known, tl, tr):
    """``Row.Legal``: what is known lies in the window ``(tl, tr]``."""
    if known is None or not tl < tr:
        return False
    if known[0] == "at":
        return tl < known[1] <= tr
    _, low, high = known
    low = tl if low == -INF else low
    high = tr if high == INF else high
    return tl <= low < high <= tr


def terms_of(known, tl, tr, n=1):
    """The terms of the log of the chance of what is known, given the
    window, each with how often it is counted."""
    out = Counter()
    if known[0] == "at":
        out[known] += n
    else:
        out["in", max(known[1], tl), min(known[2], tr)] += n
    if (tl, tr) != (-INF, INF):
        out["window", tl, tr] -= n
    return out


def terms(data):
    """The terms that the split gives the likelihood."""
    out = Counter()
    for x, n in zip(data.x_o, data.n_o):
        out["at", x] += n
    for x, n in zip(data.x_r, data.n_r):
        out["in", x, INF] += n
    for x, n in zip(data.x_l, data.n_l):
        out["in", -INF, x] += n
    for low, high, n in zip(data.x_il, data.x_ir, data.n_i):
        out["in", low, high] += n
    for tl, tr, n in zip(data.tl_unique, data.tr_unique, data.n_t_unique):
        out["window", tl, tr] -= n
    return {k: v for k, v in out.items() if v}


# The ways to type a row ------------------------------------------------


def typed(form, a, b, c, tl, tr):
    """The data of the one row, typed in the way ``form``, less the terms
    of a row put beside it."""
    given = {} if c is None else {"c": [c]}
    if form == "t":
        given["t"] = [[tl, tr]]
    else:
        given.update({"tl": [tl]} if tl > -INF else {})
        given.update({"tr": [tr]} if tr < INF else {})
    beside = Counter()
    if form == "one":
        data = SurpyvalData([a], **given)
    elif form in ("pair", "t"):
        data = SurpyvalData([[a, b]], **given)
    elif form == "xl and xr":
        data = SurpyvalData(xl=[a], xr=[b], **given)
    else:
        range_beside = form == "beside a range"
        plain = {"c": 2 if range_beside else 0, "tl": -INF, "tr": INF}
        given = {k: [*v, plain[k]] for k, v in given.items()}
        if range_beside:
            data = SurpyvalData([[a, b], [7.0, 8.0]], **given)
            beside["in", 7.0, 8.0] = 1
        else:
            exact = a == b
            data = SurpyvalData(
                x=[a if exact else NAN, 9.0],
                xl=[NAN if exact else a, NAN],
                xr=[NAN if exact else b, NAN],
                **given,
            )
            beside["at", 9.0] = 1
    got = Counter(terms(data))
    got.subtract(beside)
    return {k: v for k, v in got.items() if v}


def on_purpose(form, a, b, c, tl, known):
    """Why a row that could have been seen is refused all the same."""
    if known == ("in", tl, INF):
        return "running at its own entry"
    if c == 2 and a == b and form in ("one", "x, xl and xr"):
        return "a range flag on one age"
    return None


@pytest.mark.parametrize("form", FORMS)
def test_every_order_of_a_rows_ages(form):
    """Theorem 1: the terms are those of the definition, or the row is
    refused, and only a row that is not legal (or one of two kinds, on
    purpose) is refused."""
    seen = Counter()
    for a, b, tl, tr in itertools.product(AGES, repeat=4):
        if form == "one" and a != b:
            continue
        if a == b and math.isinf(a):
            continue  # Theorem 1 is about ages: a single age is finite
        for c in FLAGS:
            row = (a, b, c, tl, tr)
            known = said(a, b, c)
            one_sided = {(-INF, -1), (INF, 1)}
            if form == "x, xl and xr" and a < b and c in (-1, 1):
                # Here a flag may say what an open range says already
                known = None
                if (a, c) in one_sided or (b, c) in one_sided:
                    known = said(a, b, None)
            try:
                got = typed(form, *row)
            except ValueError:
                got = None
            if not legal(known, tl, tr):
                assert got is None, row
                seen["refused"] += 1
            elif got is None:
                why = on_purpose(form, a, b, c, tl, known)
                assert why is not None, row
                seen[why] += 1
            else:
                assert got == dict(terms_of(known, tl, tr)), row
                seen["right"] += 1
    assert seen["right"] == RIGHT[form]


#: How many of the rows are legal and taken, in each form
RIGHT = {
    "one": 110,
    "pair": 322,
    "xl and xr": 322,
    "t": 322,
    "beside a range": 322,
    "x, xl and xr": 342,
}


def legal_rows():
    """Every legal pair row that is taken, once: ``(a, b, c, tl, tr)``."""
    out = []
    for a, b, tl, tr in itertools.product(AGES, repeat=4):
        for c in (-1, 0, 1) if a == b else (2,):
            known = said(a, b, c)
            if legal(known, tl, tr):
                if on_purpose("pair", a, b, c, tl, known) is None:
                    out.append((a, b, c, tl, tr))
    return out


def as_data(rows, n=None, **more):
    a, b, c, tl, tr = zip(*rows)
    x = np.column_stack([a, b])
    return SurpyvalData(x, c, n, np.column_stack([tl, tr]), **more)


def test_rows_do_not_meet():
    """Theorem 1: the terms of many rows are the sum of each one's, and one
    impossible row is refused whatever stands beside it."""
    rows = legal_rows()
    counts = [i + 1 for i in range(len(rows))]
    want = Counter()
    for (a, b, c, tl, tr), n in zip(rows, counts):
        want.update(terms_of(said(a, b, c), tl, tr, n))
    want = {k: v for k, v in want.items() if v}
    assert terms(as_data(rows, counts)) == want
    ids = list(range(len(rows)))
    assert terms(as_data(rows, counts, ids=ids)) == want
    for bad in [
        (2.0, 2.0, 0, 2.0, INF),
        (3.0, 3.0, 0, -INF, 2.0),
        (2.0, 2.0, 1, -INF, 2.0),
        (2.0, 2.0, -1, 3.0, INF),
        (1.0, 3.0, 2, 2.0, INF),
        (1.0, 3.0, 2, -INF, 2.0),
        (3.0, 1.0, 2, -INF, INF),
        (2.0, 2.0, 0, 3.0, 1.0),
    ]:
        for at in (0, len(rows) // 2, len(rows)):
            with pytest.raises(ValueError):
                as_data([*rows[:at], bad, *rows[at:]])


def test_weights_multiply_the_terms_by_one_scale():
    """Lemma 2 with weights: each row's terms times ``k w``."""
    rows = legal_rows()
    n = np.array([1 + i % 3 for i in range(len(rows))])
    w = np.random.default_rng(5).random(len(rows)) + 0.1
    k = n.sum() / np.sum(n * w)
    want = Counter()
    for (a, b, c, tl, tr), each in zip(rows, n * w * k):
        for term, times in terms_of(said(a, b, c), tl, tr).items():
            want[term] += times * each
    got = terms(as_data(rows, n, w=w))
    assert got.keys() == want.keys()
    for term, times in want.items():
        assert got[term] == pytest.approx(times, rel=1e-12)


def test_a_row_typed_in_two_ways_is_left_out():
    """Lemma 2: neither taken nor refused, and it is said."""
    with pytest.warns(UserWarning):
        data = SurpyvalData([3, NAN], xl=[2, 5], xr=[4, 6])
    assert terms(data) == {("in", 5.0, 6.0): 1}


@pytest.mark.parametrize(
    "ages",
    [
        (5e-324, 1e-323, 1.5e-323, 2e-323),
        (1.0, 1.0 + 2**-52, 1.0 + 2**-51, 1.0 + 3 * 2**-52),
        (-1e308, -1e-308, 0.0, 1e308),
        (-4.0, -3.0, -2.0, -1.0),
    ],
)
@pytest.mark.filterwarnings("ignore:overflow")
def test_only_the_order_of_the_ages_counts(ages):
    """Lemma 1: an increasing change of the ages changes the terms' ages
    and nothing else, however near or far apart the ages are."""
    move = dict(zip(AGES[1:5], sorted(ages))) | {INF: INF, -INF: -INF}
    rows = legal_rows()
    counts = [i + 1 for i in range(len(rows))]
    moved = [
        (move[a], move[b], c, move[tl], move[tr]) for a, b, c, tl, tr in rows
    ]
    want = {
        (k[0], *(move[v] for v in k[1:])): v
        for k, v in terms(as_data(rows, counts)).items()
    }
    assert terms(as_data(moved, counts)) == want


# The likelihood is the log of those chances ----------------------------


def weibull_sf(x):
    return 1.0 if x <= 0 else math.exp(-((x / 2.5) ** 1.3))


def weibull_at(x):
    z = x / 2.5
    return math.log(1.3 / 2.5 * z**0.3) - z**1.3


def poisson_sf(x):
    if x == INF:
        return 0.0
    if x == -INF:
        return 1.0
    return 1.0 - sum(math.exp(poisson_at(k)) for k in range(int(x) + 1))


def poisson_at(k):
    return k * math.log(2.5) - 2.5 - math.lgamma(k + 1)


@pytest.mark.parametrize(
    "dist, params, sf, at",
    [
        (Weibull, (2.5, 1.3), weibull_sf, weibull_at),
        (Poisson, (2.5,), poisson_sf, poisson_at),
    ],
    ids=["Weibull", "Poisson"],
)
def test_the_likelihood_is_the_chance_given_the_window(dist, params, sf, at):
    for a, b, c, tl, tr in legal_rows():
        want = 0.0
        for term, n in terms_of(said(a, b, c), tl, tr).items():
            if term[0] == "at":
                want += n * at(term[1])
            else:
                want += n * math.log(sf(term[1]) - sf(term[2]))
        data = as_data([(a, b, c, tl, tr)])
        got = dist._log_likelihood(data, *params, 0.0, 0.0, 1.0)
        assert got == pytest.approx(want, rel=1e-10, abs=1e-10), (a, b, c)


# Theorem 2 -------------------------------------------------------------


def loglik(data, alpha=2.5, beta=1.3):
    return Weibull._log_likelihood(data, alpha, beta, 0.0, 0.0, 1.0)


def test_order_equal_rows_and_joining():
    rows = legal_rows()
    n = [1 + i % 3 for i in range(len(rows))]
    data = as_data(rows, n)
    order = np.random.default_rng(7).permutation(len(rows))
    mixed = as_data([rows[i] for i in order], [n[i] for i in order])
    apart = as_data([r for r, k in zip(rows, n) for _ in range(k)])
    assert terms(mixed) == terms(apart) == terms(data)
    half = len(rows) // 2
    both = as_data(rows[:half], n[:half]) + as_data(rows[half:], n[half:])
    assert terms(both) == terms(data)
    assert both.equals(data)


def test_joined_weights_share_one_scale():
    """With weights the parts' log-likelihoods are added on one scale:
    each is divided by the scale of its own weights first."""
    x, c = [1.0, 2.0, 3.0, 4.0], [0, 1, 0, 0]
    first = SurpyvalData(x[:2], c[:2], w=[1.0, 3.0])
    last = SurpyvalData(x[2:], c[2:], w=[10.0, 30.0])

    def scale(data):
        return np.sum(data.n) / np.sum(data.n * data.w)

    both = first + last
    parts = [loglik(d) / scale(d) for d in (first, last)]
    assert loglik(both) == pytest.approx(scale(both) * sum(parts), rel=1e-12)
    assert loglik(both) != pytest.approx(
        loglik(first) + loglik(last), rel=0.01
    )


def test_a_life_cut_into_stays():
    """A unit followed on to its failure or to a running age may be typed
    as stays that follow each other: each is running at the end of its own
    and enters the next there."""
    whole = SurpyvalData([5.0, 7.0], c=[0, 1], tl=[1.0, -INF])
    stays = SurpyvalData(
        [2.0, 4.0, 5.0, 3.0, 7.0],
        c=[1, 1, 0, 1, 1],
        tl=[1.0, 2.0, 4.0, -INF, 3.0],
    )
    assert loglik(stays) == pytest.approx(loglik(whole), rel=1e-12)
    at = whole.x
    for fitter in (KaplanMeier, NelsonAalen):
        want, got = (fitter.fit(d).sf(at) for d in (whole, stays))
        np.testing.assert_allclose(got, want, rtol=1e-12)


def test_saved_and_loaded_rows_are_the_same_to_the_last_digit():
    rng = np.random.default_rng(3)
    ages = {k: k + rng.random() / 3 for k in AGES[1:5]} | {
        INF: INF,
        -INF: -INF,
    }
    rows = [
        (ages[a], ages[b], c, ages[tl], ages[tr])
        for a, b, c, tl, tr in legal_rows()
    ]
    for more in ({}, {"w": rng.random(len(rows)) + 0.1}):
        data = as_data(rows, [1 + i % 3 for i in range(len(rows))], **more)
        text = json.dumps(data.to_dict(), allow_nan=False)
        back = SurpyvalData.from_dict(json.loads(text))
        assert terms(back) == terms(data)
        assert loglik(back) == loglik(data)


def test_another_clock():
    """``rescale_time`` divides by the factor: the log-likelihood at the
    parameters of the new clock is more by the log of the factor for each
    exact failure, wherever the parameters are."""
    rows = legal_rows()
    data = as_data(rows)
    exact = sum(c == 0 for _, _, c, _, _ in rows)
    for factor in (24.0, 1 / 7):
        new = data.rescale_time(factor)
        for alpha, beta in ((2.5, 1.3), (1.0, 0.6), (6.0, 4.0)):
            more = loglik(new, alpha / factor, beta) - loglik(
                data, alpha, beta
            )
            assert more == pytest.approx(exact * math.log(factor), rel=1e-9)


@pytest.mark.parametrize("how", ["MLE", "MPS", "MPP", "MSE", "MOM"])
def test_the_other_measures(how):
    """Equal rows put together, their order and another clock: the fit of
    each measure is the same one (its searches to their own digits)."""
    x = [5, 3, 3, 8, 1, 8, 8]
    c = None if how == "MOM" else [0, 0, 0, 1, 0, 0, 1]
    together = SurpyvalData(x, c)
    apart = SurpyvalData(x, c, ids=list("abcdefg"))
    want = Weibull.fit(together, how=how).params
    got = Weibull.fit(apart, how=how).params
    assert got == pytest.approx(want, rel=1e-5)
    new = Weibull.fit(together.rescale_time(24), how=how).params
    assert new == pytest.approx(want / np.array([24, 1]), rel=1e-5)


# Theorem 3 -------------------------------------------------------------


def late_data(rng):
    size = 9
    tl = rng.integers(-1, 5, size).astype(float)
    tl[tl < 0] = -INF
    x = np.maximum(tl, 0) + rng.integers(1, 5, size)
    return x, rng.integers(0, 2, size), rng.integers(1, 4, size), tl


def test_the_numbers_at_risk():
    for seed in range(200):
        x, c, n, tl = late_data(np.random.default_rng(seed))
        data = SurpyvalData(x, c, n, tl=tl)
        ages, r, d = data.to_xrd()
        assert ages.tolist() == sorted(set(x))
        left, came = [], []
        for j, at in enumerate(ages):
            assert r[j] == n[(tl < at) & (at <= x)].sum()
            assert d[j] == n[(x == at) & (c == 0)].sum()
            nxt = ages[j + 1] if j + 1 < len(ages) else INF
            left.append(n[(x == at) & (c == 1)].sum())
            came.append(n[(tl >= at) & (tl < nxt)].sum())
        left, came = np.array(left), np.array(came)
        if (came > left).any():
            with pytest.raises(ValueError, match="late entry"):
                SurpyvalData.from_xrd(ages, r, d)
            continue
        back = SurpyvalData.from_xrd(ages, r, d)
        counts = {
            (at, flag): back.n[(back.x == at) & (back.c == flag)].sum()
            for at in ages
            for flag in (0, 1)
        }
        assert [counts[at, 0] for at in ages] == d.tolist()
        assert [counts[at, 1] for at in ages] == (left - came).tolist()
        if not came.any():
            same = SurpyvalData(x, c, n)
            assert terms(back) == terms(same)
        if d.sum() == 0:
            continue
        for fitter in (KaplanMeier, NelsonAalen):
            np.testing.assert_allclose(
                fitter.fit(back).sf(ages), fitter.fit(data).sf(ages)
            )


def test_two_entries_and_one_table():
    """The table is the same for units that entered at 2 and at 5, and a
    fit is not: no way back from it can be right for both."""
    fits = []
    for entry in (2.0, 5.0):
        data = SurpyvalData([2, 6], c=[1, 0], n=[2, 2], tl=[1, entry])
        ages, r, d = data.to_xrd()
        assert (ages.tolist(), r.tolist(), d.tolist()) == (
            [2.0, 6.0],
            [2, 2],
            [0, 2],
        )
        fits.append(Exponential.fit(data).params[0])
        back = SurpyvalData.from_xrd(ages, r, d)
        assert (back.x.tolist(), back.c.tolist(), back.n.tolist()) == (
            [6.0],
            [0],
            [2],
        )
    # two failures over 2 (2 - 1) + 2 (6 - entry) of age
    assert fits == pytest.approx([2 / 10, 2 / 4], rel=1e-9)
    assert Exponential.fit(back).params[0] == pytest.approx(2 / 12, rel=1e-9)


# Theorem 4 -------------------------------------------------------------


SAYS_NOTHING = [
    dict(x=[0.0], c=[1]),
    dict(x=[0.0], c=[1], tr=[6.0]),
    dict(x=[6.0], c=[-1], tr=[6.0]),
    dict(x=[6.0], c=[-1], tl=[2.0], tr=[6.0]),
    dict(x=[[2.0, 6.0]], tl=[2.0], tr=[6.0]),
    dict(x=[[2.0, INF]], tl=[1.0]),
]


@pytest.mark.parametrize("row", SAYS_NOTHING[:5])
def test_a_row_that_says_nothing(row):
    silent = SurpyvalData(**row)
    for params in ((2.5, 1.3), (0.7, 0.4), (30.0, 5.0)):
        assert loglik(silent, *params) == pytest.approx(0.0, abs=1e-12)
    data = SurpyvalData([1, 3, 4, 6], c=[0, 0, 0, 1])
    more = data + silent
    assert loglik(more) == pytest.approx(loglik(data), rel=1e-12)
    # The search ends at another last digit; the height is the same
    heights = [loglik(data, *Weibull.fit(d).params) for d in (data, more)]
    assert heights[0] == pytest.approx(heights[1], rel=1e-8)


def test_a_row_that_says_something():
    assert loglik(SurpyvalData(**SAYS_NOTHING[5])) < -0.1


def test_the_scale_and_the_table_with_a_silent_row():
    data = SurpyvalData([1, 3, 4, 6], c=[0, 0, 0, 1], w=[1, 2, 3, 4])
    silent = SurpyvalData([0], c=[1], n=[3], w=[30.0])
    more = data + silent
    # the scale of the weights, which moves no maximum
    scale = (7 / 100) / (4 / 10)
    assert loglik(more) == pytest.approx(scale * loglik(data), rel=1e-12)
    # one unit more, at risk at 0 alone
    ages, r, _ = SurpyvalData([0, 1, 3], c=[1, 0, 0]).to_xrd()
    assert (ages.tolist(), r.tolist()) == ([0.0, 1.0, 3.0], [3, 2, 1])


# Theorem 5 -------------------------------------------------------------

LIVES = {"x": [1.0, 3.0, 4.0, 6.0, 7.0], "c": [0, 0, 0, 1, 0]}


def with_silent(count):
    """The five lives, with ``count`` units running at 0 beside them."""
    return SurpyvalData(
        [*LIVES["x"], 0.0], [*LIVES["c"], 1], [1] * 5 + [count]
    )


@pytest.mark.parametrize("fitter", [KaplanMeier, NelsonAalen])
def test_the_numbers_at_risk_do_not_see_a_silent_row(fitter):
    plain = fitter.fit(SurpyvalData(**LIVES))
    more = fitter.fit(with_silent(300))
    ages = LIVES["x"]
    assert np.array_equal(more.sf(ages), plain.sf(ages))
    np.testing.assert_array_equal(more.cb(ages), plain.cb(ages))


@pytest.mark.parametrize("estimator", ["Kaplan-Meier", "Nelson-Aalen"])
def test_turnbulls_masses_do_not_see_a_silent_row(estimator):
    """The masses at rest are the same, and so is the share that failed
    of those at risk."""
    x = [[3, 3], [5, 5], [8, 8], [9, 9], [4, 7], [0, 0]]
    c = [0, 0, 0, 1, 2, 1]
    ages = [3.0, 5.0, 7.0, 8.0]
    plain, more = (
        Turnbull.fit(
            x[:rows], c[:rows], [1] * 5 + n, turnbull_estimator=estimator
        ).sf(ages)
        for rows, n in ((5, []), (6, [300]))
    )
    np.testing.assert_allclose(more, plain, rtol=1e-6)


@pytest.mark.parametrize("share", [0.2, 0.5, 0.9])
def test_fleming_harringtons_step_tends_to_kaplan_meiers(share):
    steps = [fh_h(size, share * size) for size in (10, 1e3, 1e6)]
    off = [abs(math.exp(-h) - (1 - share)) for h in steps]
    assert off[0] > off[1] > off[2]
    assert off[2] < 1e-5


def test_the_adjusted_rank():
    """``i = (N + 1) G``: a silent row changes ``N`` and nothing else."""
    x = np.array(LIVES["x"])
    c = np.array(LIVES["c"])
    left = 1.0
    want = []
    for at, flag in enumerate(c):
        risk = len(x) - at
        if flag == 0:
            left *= risk / (1 + risk)
            want.append(1 - left)
    for silent in (0, 1, 10):
        ranks = rank_adjust(
            np.r_[np.zeros(silent), x], c=np.r_[np.ones(silent, int), c]
        )
        got = ranks[~np.isnan(ranks)] / (len(x) + silent + 1)
        np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize("heuristic", ["Mean", "Weibull", "ECDF_Adj"])
def test_the_positions_that_do_not_see_a_silent_row(heuristic):
    plain, more = (
        Weibull.fit(d, how="MPP", heuristic=heuristic).params
        for d in (SurpyvalData(**LIVES), with_silent(30))
    )
    np.testing.assert_allclose(more, plain, rtol=1e-9)


def test_a_row_that_only_looks_silent():
    """In a life table an age is the start of an interval, and a unit
    withdrawn at 0 was seen for a part of the first."""
    table = life_table(
        [0, 0, 2, 2], [0, 1, 0, 1], [77, 2, 71, 3], intervals=[0, 2, 3]
    )
    assert table["at_risk"].tolist() == [152.0, 72.5]


# The covariates follow -------------------------------------------------


def test_the_covariates_follow_their_rows():
    rows = legal_rows()
    order = np.random.default_rng(11).permutation(len(rows))
    rows = [rows[i] for i in order]
    Z = np.arange(1.0, len(rows) + 1).reshape(-1, 1)
    data = as_data(rows, Z=Z)
    want = Counter()
    for (a, b, c, tl, tr), z in zip(rows, Z[:, 0]):
        for term in terms_of(said(a, b, c), tl, tr):
            want[*term, z] += 1
    got = Counter()
    for x, z in zip(data.x_o, data.Z_o[:, 0]):
        got["at", x, z] += 1
    for x, z in zip(data.x_r, data.Z_r[:, 0]):
        got["in", x, INF, z] += 1
    for x, z in zip(data.x_l, data.Z_l[:, 0]):
        got["in", -INF, x, z] += 1
    for low, high, z in zip(data.x_il, data.x_ir, data.Z_i[:, 0]):
        got["in", low, high, z] += 1
    for tl, tr, z in zip(data.x_tl, data.x_tr, data.Z_t[:, 0]):
        got["window", tl, tr, z] += 1
    assert got == want


def test_a_regressions_likelihood_is_each_rows_own():
    """The regression's log-likelihood is the sum over the rows of the
    distribution's own at that row's covariate."""
    rows = legal_rows()
    z = np.linspace(-1, 1, len(rows))
    data = as_data(rows, Z=z.reshape(-1, 1))
    got = -WeibullPH.neg_ll(data, 2.5, 1.3, 0.4)
    want = 0.0
    for row, at in zip(rows, z):
        scale = 2.5 * math.exp(-0.4 * at / 1.3)
        want += loglik(as_data([row]), scale, 1.3)
    assert got == pytest.approx(want, rel=1e-10)
