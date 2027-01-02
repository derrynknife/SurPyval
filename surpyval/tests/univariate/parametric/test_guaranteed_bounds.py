"""The bounds that hold at least their level (``method="guaranteed"``,
``_guaranteed``; Theorems 1 and 2 of ``docs/proofs/guaranteed_bounds.rst``):
the cut-off against the page's formula worked out the slow way, that a guess
never sees its judges, how often the region holds the truth, and the
refusals."""

import math
import pickle
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._likelihood_ratio.search import critical_value
from surpyval.univariate.parametric import _guaranteed as guaranteed

inf = np.inf
ASK = {"method": "guaranteed", "random_state": 1}

#: Each kind of row: failures, a unit still running, found failed, failed
#: between two ages (from 0, and two close ones), and counts
MIXED = {
    "x": [
        [3.0, 3.0],
        [5.0, 5.0],
        [6.5, 6.5],
        [8.0, 8.0],
        [2.0, 2.0],
        [4.0, 7.0],
        [0.0, 3.5],
        [9.0, 9.001],
    ],
    "c": [0, 0, 0, 1, -1, 2, 2, 2],
    "n": [1, 2, 1, 3, 1, 2, 1, 1],
}
DATA = {
    "failures": {"x": [3.0, 5.0, 6.0, 8.0, 9.0, 12.0]},
    "stopped at 9": {
        "x": [3.0, 5.0, 6.0, 8.0, 9.0, 9.0, 9.0],
        "c": [0, 0, 0, 0, 1, 1, 1],
    },
    "mixed": MIXED,
    "two units": {"x": [3.0, 5.0]},
    "three units": {"x": [3.0, 5.0, 9.0]},
}


def _row_by_hand(low, high, c, scale, shape):
    """The log-likelihood of a row, for an exact one with the log of its age
    added. In logs, as a guess far off gives chances below the smallest
    double."""

    def hazard(t):  # its log
        return shape * (math.log(t) - math.log(scale)) if t else -inf

    def exp(z):  # (a guess so far off that the row has no chance)
        return math.exp(z) if z < 700 else inf

    def log_chance(z):  # log(1 - exp(-exp(z)))
        return z if z < -40 else math.log(-math.expm1(-exp(z)))

    if c == 0:
        return math.log(shape) + hazard(low) - exp(hazard(low))
    if c == 1:
        return -exp(hazard(low))
    if c == -1 or low == 0:
        return log_chance(hazard(high))
    gap = shape * (math.log(high) - math.log(low))
    gap = math.log(math.expm1(gap)) if gap < 40 else gap
    return -exp(hazard(low)) + log_chance(hazard(low) + gap)


@pytest.mark.parametrize("kind", DATA)
def test_the_cut_off_is_the_pages(kind):
    model = sp.Weibull.fit(**DATA[kind])
    rows = guaranteed.rows_of(model.data)
    units = int(rows.n.sum())
    parts = min(guaranteed.PARTS, units)
    got = guaranteed.cut_off(rows, 0.1, model.params, 7)

    rng = guaranteed._generator(rows, 7)
    held = guaranteed._deal(rows, guaranteed.DEALS, rng)
    u, w, ref = guaranteed._guesses(rows, held)
    weights = np.exp(guaranteed._log_weights())
    assert weights.sum() == pytest.approx(1.0, rel=1e-14)
    assert held.shape == (guaranteed.DEALS * parts, len(rows.n))

    ends = np.exp(rows.low), np.exp(rows.high)

    def height(scale, shape, counts):
        return math.fsum(
            k * _row_by_hand(a, b, c, scale, shape)
            for a, b, c, k in zip(*ends, rows.c, counts)
            if k
        )

    logs = np.empty(len(held))
    for k in range(len(held)):
        each = []
        for j in range(u.shape[1]):
            shape = math.exp(u[k, j])
            scale = math.exp(ref[k, j] - w[k, j] / shape)
            each.append(height(scale, shape, rows.n - held[k]))
        top = max(each)
        mean = math.fsum(p * math.exp(e - top) for p, e in zip(weights, each))
        logs[k] = top + math.log(mean)
    means = logs.reshape(-1, parts).mean(axis=1)
    big = means.max()
    evidence = big + math.log(np.mean(np.exp(means - big)))
    want = 2 * (
        height(*model.params, rows.n)
        + parts / (parts - 1) * (math.log(1 / 0.1) - evidence)
    )
    assert got == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("kind", ["failures", "stopped at 9", "mixed"])
def test_every_unit_is_in_one_part_of_each_deal(kind):
    rows = guaranteed.rows_of(sp.Weibull.fit(**DATA[kind]).data)
    held = guaranteed._deal(rows, 11, np.random.default_rng(3))
    each = held.reshape(11, -1, len(rows.n))
    np.testing.assert_array_equal(each.sum(axis=1), np.tile(rows.n, (11, 1)))
    sizes = each.sum(axis=2)
    assert (sizes.max(axis=1) - sizes.min(axis=1) <= 1).all()


def test_very_many_units_are_dealt_too():
    rows = guaranteed.Rows(
        np.log([1.0, 2.0, 3.0]),
        np.log([1.0, 2.0, 3.0]),
        np.array([0, 0, 1]),
        np.array([50_000.0, 60_000.0, 70_000.0]),
    )
    held = guaranteed._deal(rows, 4, np.random.default_rng(3))
    each = held.reshape(4, guaranteed.PARTS, 3)
    np.testing.assert_array_equal(each.sum(axis=1), np.tile(rows.n, (4, 1)))
    # (a fifth each, to within six times what chance gives)
    spread = np.sqrt(rows.n * 0.2 * 0.8)
    assert (np.abs(each - rows.n / 5) < 6 * spread).all()


def test_a_guess_never_sees_its_judges():
    # The judges' ages, kinds and all are changed, and the guess is the same
    # to the last digit
    rng = np.random.default_rng(5)
    x = np.log(10 * rng.weibull(2, 12))
    c = np.array([0, 1, 0, 0, -1, 0, 0, 1, 0, 0, 2, 0])
    rows = guaranteed.Rows(x, np.where(c == 2, x + 0.4, x), c, np.ones(12))
    held = np.zeros((2, 12))
    held[0, [1, 4, 5, 10]] = 1
    held[1, [0, 2]] = 1
    one = guaranteed._guesses(rows, held)
    mine = held[0] > 0
    other = guaranteed.Rows(
        np.where(mine, rows.low, x[::-1] * 3 + 2),
        np.where(mine, rows.high, x[::-1] * 3 + 2),
        np.where(mine, rows.c, 0),
        rows.n,
    )
    two = guaranteed._guesses(other, held[:1])
    for a, b in zip(one, two):
        np.testing.assert_allclose(a[0], b[0], rtol=1e-12)


@pytest.mark.parametrize("n", [6, 30])
def test_a_part_stops_by_itself(n):
    # Each guess is the one that its part comes to with no other part there:
    # the search had gone on until the last part was done, so how far one
    # went hung on the others, its judges
    rng = np.random.default_rng(n)
    x = 10 * rng.weibull(2, n)
    c = (rng.random(n) < 0.3).astype(int)
    rows = guaranteed.rows_of({"x": x, "c": c, "n": np.ones(n)})
    held = guaranteed._deal(rows, 4, rng)
    u, w, ref = guaranteed._guesses(rows, held)
    for k in range(len(held)):
        alone = guaranteed._guesses(rows, held[k : k + 1])
        for got, want in zip((u[k], w[k], ref[k]), alone):
            np.testing.assert_allclose(got, want[0], rtol=1e-13, atol=1e-13)


def test_a_seed_deals_each_data_set_in_its_own_way():
    # The rows are in the order of their ages: a seed that dealt their places
    # alike in every data set would deal by age, which hangs on what was seen
    def deal(x, seed):
        rows = guaranteed.rows_of(
            {"x": np.asarray(x), "c": np.zeros(6), "n": np.ones(6)}
        )
        return guaranteed._deal(rows, 5, guaranteed._generator(rows, seed))

    one = deal([3.0, 5.0, 6.0, 8.0, 9.0, 12.0], 1)
    assert not np.array_equal(one, deal([3.0, 5.0, 6.0, 8.0, 9.0, 12.1], 1))
    assert not np.array_equal(one, deal([3.0, 5.0, 6.0, 8.0, 9.0, 12.0], 2))
    np.testing.assert_array_equal(one, deal([3, 5, 6, 8, 9, 12.0], 1))
    # (the unit of time is no other data set)
    hours = np.array([3.0, 5.0, 6.0, 8.0, 9.0, 12.0]) * 24
    np.testing.assert_array_equal(one, deal(hours, 1))
    # (and the same of a generator that starts anew with every data set)
    fresh = [
        deal([3.0, 5.0, 6.0, 8.0, 9.0, last], np.random.default_rng(1))
        for last in (12.0, 12.1)
    ]
    assert not np.array_equal(*fresh)


def _holds(kind, n, sets, seed):
    """In how many sets the true Weibull, both its parameters at once, is in
    the 80% region; and in how many it is in the ordinary one for both."""
    rng = np.random.default_rng(seed)
    scale, shape = 10.0, 2.0
    inside = ordinary = 0
    for _ in range(sets):
        x = scale * rng.weibull(shape, n)
        c = np.zeros(n, dtype=int)
        if kind == "leave at random":
            out = rng.uniform(4, 20, n)
            x, c = np.minimum(x, out), (x > out).astype(int)
        elif kind == "looks":
            start = np.floor(x / 4) * 4
            x, c = np.column_stack((start, start + 4)), np.full(n, 2)
        failed = np.sum(c != 1)
        if failed < 2:
            # (no fit, and no bound: counted as held, as all is possible)
            inside, ordinary = inside + 1, ordinary + 1
            continue
        rows = guaranteed.rows_of({"x": x, "c": c, "n": np.ones(n)})
        try:
            params = sp.Weibull.fit(x, c=c).params
        except ValueError:
            inside, ordinary = inside + 1, ordinary + 1
            continue
        cut = guaranteed.cut_off(rows, 0.2, params, rng)

        def level(a, b, rows=rows):
            each = guaranteed.log_likelihoods(rows, np.log(b), 0, np.log(a))
            return float(each @ rows.n)

        drop = 2 * (level(*params) - level(scale, shape))
        inside += drop < cut
        ordinary += drop < 2 * math.log(1 / 0.2)
    return inside / sets, ordinary / sets


@pytest.mark.parametrize(
    "kind, n", [("failures", 5), ("leave at random", 10), ("looks", 12)]
)
def test_the_region_holds_the_truth_at_least_as_often_as_it_says(kind, n):
    # At 80%, where a region that is too small would show: by the theorem
    # the share is 0.8 or more in the long run
    held, _ = _holds(kind, n, 150, 20270101)
    assert held >= 0.8


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_the_bounds_are_likelihood_ratio_bounds_at_that_cut_off(bound):
    model = sp.Weibull.fit(**DATA["stopped at 9"])
    rows = guaranteed.rows_of(model.data)
    cut = guaranteed.cut_off(rows, 0.05, model.params, 1)
    level = guaranteed.level_for(cut, bound)
    how = {"bound": bound, "method": "lr", "alpha_ci": level}
    for on in ("sf", "ff", "Hf"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # (past 99%)
            want = model.cb([4.0, 9.0], on=on, **how)
        got = model.cb([4.0, 9.0], on=on, bound=bound, **ASK)
        np.testing.assert_allclose(got, want, rtol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = model.quantile_cb([0.1, 0.5], **how)
        p = [model.param_cb(name, **how) for name in ("alpha", "beta")]
    np.testing.assert_allclose(
        model.quantile_cb([0.1, 0.5], bound=bound, **ASK), q, rtol=1e-9
    )
    for name, want in zip(("alpha", "beta"), p):
        got = model.param_cb(name, bound=bound, **ASK)
        np.testing.assert_allclose(got, want, rtol=1e-9)


def test_wider_than_the_ordinary_bound_and_with_the_level():
    model = sp.Weibull.fit(**MIXED)
    plain = model.param_cb("beta", method="lr")
    last = plain
    for alpha in (0.05, 0.01):
        now = model.param_cb("beta", alpha_ci=alpha, **ASK)
        assert now[0] < last[0] and now[1] > last[1]
        last = now


def test_one_side_is_an_end_of_the_region():
    # The region holds the truth as a whole, so its one end holds the level
    # that both hold
    model = sp.Weibull.fit(**DATA["failures"])
    both = model.cb([4.0, 9.0], **ASK)
    lower = model.cb([4.0, 9.0], bound="lower", **ASK)
    upper = model.cb([4.0, 9.0], bound="upper", **ASK)
    np.testing.assert_allclose(np.column_stack((lower, upper)), both)


def test_the_units_of_time_do_not_matter():
    x = np.array(DATA["failures"]["x"])
    days, hours = sp.Weibull.fit(x), sp.Weibull.fit(x * 24)
    a = days.quantile_cb([0.1, 0.5], **ASK)
    b = hours.quantile_cb([0.1, 0.5], **ASK)
    np.testing.assert_allclose(b, 24 * a, rtol=1e-6)


def test_the_seed():
    one, two, three, four = (
        sp.Weibull.fit(**DATA["failures"]) for _ in range(4)
    )
    a = one.param_cb("beta", **ASK)
    np.testing.assert_array_equal(a, two.param_cb("beta", **ASK))
    np.random.seed(4)
    b = three.param_cb("beta", method="guaranteed")
    np.random.seed(4)
    c = four.param_cb("beta", method="guaranteed")
    np.testing.assert_array_equal(b, c)
    # (another draw moves it a little)
    assert not np.array_equal(a, b)
    np.testing.assert_allclose(np.log(a), np.log(b), atol=0.15)
    with pytest.raises(ValueError, match="non-negative"):
        one.param_cb("beta", method="guaranteed", random_state=-1)


@pytest.mark.parametrize("seed", [None, 3])
def test_the_bounds_of_a_model_are_of_one_region(seed):
    # Drawn once for a model, so its bounds hold together, and the wider
    # level has the wider bound
    model = sp.Weibull.fit(**DATA["failures"])
    how = {"method": "guaranteed", "random_state": seed}
    one = model.param_cb("alpha", **how)
    np.testing.assert_array_equal(one, model.param_cb("alpha", **how))
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(one, again.param_cb("alpha", **how))
    rows = guaranteed.rows_of(model.data)
    evidence = guaranteed._kept_evidence(model, rows, seed)
    cut = guaranteed.cut_off(rows, 0.05, model.params, evidence=evidence)
    level = guaranteed.level_for(cut, "two-sided")
    want = model._param_cb_lr("alpha", level, "two-sided")
    np.testing.assert_allclose(one, want, rtol=1e-9)


def test_the_cut_off_keeps_its_digits():
    # Two ages that all but agree give a high one, whose tail is 4e-15: 1
    # less that had lost it, and the region came out too small
    model = sp.Weibull.fit([5, 5.000003])
    rows = guaranteed.rows_of(model.data)
    cut = guaranteed.cut_off(rows, 0.05, model.params, 1)
    assert cut > 60
    for bound in ("two-sided", "lower"):
        level = guaranteed.level_for(cut, bound)
        assert critical_value(level, bound) == pytest.approx(cut, rel=1e-12)


def test_a_test_stopped_at_a_failure_is_told_of():
    x, c = [3, 5, 6, 8, 8, 8], [0, 0, 0, 0, 1, 1]
    for early in ([], [4]):  # (and with a unit taken out before)
        model = sp.Weibull.fit(x + early, c=c + [1] * len(early))
        with pytest.warns(UserWarning, match="because that unit failed"):
            model.cb(5.0, **ASK)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.Weibull.fit(**DATA["stopped at 9"]).cb(5.0, **ASK)
        sp.Weibull.fit(**DATA["failures"]).cb(5.0, **ASK)


@pytest.mark.parametrize(
    "fit, why",
    [
        (lambda: sp.Weibull.fit([3, 5, 6, 8], tl=1), "truncated data"),
        (lambda: sp.LogNormal.fit([3, 5, 6, 8]), "for a Weibull alone"),
        (
            lambda: sp.Weibull.fit([3, 5, 6, 8], fixed={"beta": 2}),
            "a parameter fixed",
        ),
        (
            lambda: sp.Weibull.fit([3, 5, 6, 8], w=[1, 2.5, 1, 1]),
            "these rows have weights",
        ),
    ],
)
def test_what_is_refused(fit, why):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit()
    with pytest.raises(ValueError, match=why):
        model.cb(5.0, **ASK)


@pytest.mark.parametrize("on", ["hf", "df"])
def test_a_function_that_has_none_says_so(on):
    model = sp.Weibull.fit(**DATA["failures"])
    with pytest.raises(ValueError, match="method='lr'"):
        model.cb(5.0, on=on, **ASK)
