"""Rows that say nothing about the curve leave a Turnbull estimate as it is
without them (#2447): the default estimator fell with units still running at
age 0, shared out as expected deaths over the ages of the failures."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.nonparametric._turnbull_npmle import npmle_existence
from surpyval.univariate.nonparametric.turnbull import _read, _telling
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

ESTIMATORS = ("Fleming-Harrington", "Nelson-Aalen", "Kaplan-Meier")
INF = np.inf
AT = np.array([1.0, 2.5, 4.0, 6.0, 8.0, 9.5])


def _fit(estimator="Fleming-Harrington", **rows):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Turnbull.fit(**rows, turnbull_estimator=estimator)


def _kept(x, c, tl=None, tr=None):
    k = len(c)
    t = np.column_stack(
        [
            np.full(k, -INF) if tl is None else np.asarray(tl, dtype=float),
            np.full(k, INF) if tr is None else np.asarray(tr, dtype=float),
        ]
    )
    read = _read(np.asarray(x, dtype=float), np.asarray(c), t)
    return _telling(read, bool(np.isfinite(t).any())).tolist()


def _same(more, without, at=AT):
    np.testing.assert_array_equal(more.sf(at), without.sf(at))
    at = at[at <= np.max(without.x)]
    np.testing.assert_array_equal(more.cb(at), without.cb(at))


@pytest.mark.parametrize("w", [None, [2.0, 1.0, 3.0, 1.0]])
@pytest.mark.parametrize("algorithm", ["auto", "EM"])
@pytest.mark.parametrize("age", [0, 2])
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_units_running_before_the_first_failure(estimator, age, algorithm, w):
    x, c = [3, 5, 8, 9], [0, 0, 0, 1]
    kw = {"turnbull_algorithm": algorithm}
    more = _fit(
        estimator,
        x=x + [age],
        c=c + [1],
        n=[1, 1, 1, 1, 30],
        w=None if w is None else w + [5.0],
        **kw,
    )
    without = _fit(estimator, x=x, c=c, w=w, **kw)
    np.testing.assert_array_equal(more.sf(AT), without.sf(AT))
    if w is None:
        np.testing.assert_array_equal(more.cb(AT), without.cb(AT))
        assert more.sf(8) == pytest.approx(
            {"Kaplan-Meier": 0.25}.get(estimator, np.exp(-13 / 12)), rel=1e-6
        )
    # the units stay in the data, and their age on the ladder
    assert "34 units" in str(more) and "31 right censored" in str(more)
    assert more.x[0] == age and more.R[0] == 1.0 and more.d[0] == 0.0
    np.testing.assert_array_equal(more.x[1:], without.x)
    for name in ("r", "d", "R"):
        found, known = getattr(more, name), getattr(without, name)
        np.testing.assert_array_equal(found[1:], known)
    assert more.r[0] == more.r[1] and more.R_upper[0] == 1.0
    np.testing.assert_array_equal(more.R_lower[:-1], more.R[1:])
    assert more.R_lower[-1] == without.R_lower[-1]


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize(
    "row",
    [
        dict(x=[2, 6], c=2, tl=2, tr=6),
        dict(x=[6, 6], c=-1, tl=0, tr=6),
        dict(x=[1, 1], c=1, tl=1, tr=6),
    ],
    ids=["a range", "found failed by its tr", "running from its entry"],
)
def test_a_range_as_wide_as_its_window(estimator, row):
    x = [[3, 3], [5, 5], [8, 8], [9, 9], [4, 7]]
    c, tl, tr = [0, 0, 0, 1, 2], [0.0] * 5, [INF] * 5
    assert _kept(
        x + [row["x"]], c + [row["c"]], tl + [row["tl"]], tr + [row["tr"]]
    ) == [True] * 5 + [False]
    if row["c"] == 1:
        return  # (refused as data: it does not run past its entry)
    more = _fit(
        estimator,
        x=x + [row["x"]],
        c=c + [row["c"]],
        n=[1, 1, 1, 1, 1, 3],
        tl=tl + [row["tl"]],
        tr=tr + [row["tr"]],
    )
    _same(more, _fit(estimator, x=x, c=c, tl=tl, tr=tr))


#: Rows, one that says nothing and has a window, and the options of the fit
BESIDE = {
    "the algorithm is chosen by the others' windows": (
        dict(
            x=[3, 5, 8, 9, 12, 14], c=[0, 0, 0, 1, 0, 0], n=[1, 2, 1, 1, 1, 1]
        ),
        ([2, 6], 2, 3, 2, 6),
        {},
    ),
    "and so is what says nothing": (
        dict(
            x=[[0, 4], [4, 4], [6, 12], [11, 11], [8, 8]]
            + [[8, 8], [12, 12], [5, 5], [5, 5], [3, 3]],
            c=[2, 0, 2, -1, 0, 1, 0, -1, 0, 1],
            n=[3, 2, 2, 1, 3, 2, 1, 1, 1, 3],
        ),
        ([4, 4], -1, 37, -INF, 4),
        dict(turnbull_estimator="Nelson-Aalen", turnbull_algorithm="EM"),
    ),
    "one that reaches where nobody else could be seen to fail": (
        dict(
            x=[6, 8, 12, 12, 12],
            c=[1, 0, 0, 1, -1],
            tl=[0, 0, 9, 3, 2],
            n=[1, 1, 1, 1, 2],
        ),
        ([8, 8], -1, 18, -INF, 8),
        {},
    ),
    "one after whose entry some of the curve lies": (
        dict(
            x=[[1, 1], [2, 2], [8, 8], [9, 11], [12, 12], [12, 12]],
            c=[1, -1, 0, 2, -1, 0],
            n=[3, 3, 1, 1, 1, 1],
        ),
        ([7, 12], 2, 14, 7, 12),
        {},
    ),
}


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("which", BESIDE)
def test_the_window_of_a_row_that_says_nothing_says_nothing(which, weighted):
    rows, (x, c, n, tl, tr), how = BESIDE[which]
    k = len(rows["c"])
    ends = np.array([np.broadcast_to(each, 2) for each in rows["x"]], float)
    entry = np.array(rows.get("tl", [-INF] * k), dtype=float)
    others = dict(x=ends, c=rows["c"], n=rows["n"], **how)
    if "tl" in rows:
        others["tl"] = entry
    more = dict(
        x=np.vstack([ends, [x]]),
        c=[*rows["c"], c],
        n=[*rows["n"], n],
        tl=np.append(entry, tl),
        tr=np.append(np.full(k, INF), tr),
        **how,
    )
    if weighted:
        w = np.linspace(1.0, 2.0, k)
        others["w"], more["w"] = w, np.append(w, 9.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, without = sp.Turnbull.fit(**more), sp.Turnbull.fit(**others)
    # (weights are scaled to sum to the units, which moves the last digit)
    close = dict(rtol=1e-6) if weighted else dict(rtol=1e-12)
    np.testing.assert_allclose(model.sf(AT), without.sf(AT), **close)
    assert model.turnbull_algorithm == without.turnbull_algorithm
    # (the verdict is that of all rows: the last age that it reaches is seen by
    # no other in one of these, which leaves more than one best curve)
    reaches = "nobody else" in which
    assert model.npmle == ("not unique" if reaches else without.npmle)
    # and a resample is fitted, with the row or without it
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bounds = model.cb(AT, method="bootstrap", n_boot=20, random_state=1)
    assert np.isfinite(bounds).all()


@pytest.mark.parametrize(
    "rows, kept",
    [
        # every row says as little: none is left out
        (dict(x=[1, 2, 3], c=[1, 1, 1]), [True] * 3),
        (dict(x=[4, 4], c=[0, 0]), [True] * 2),
        (dict(x=[4, 4, 2], c=[0, 0, 1]), [True, True, False]),
        # one running at 3 says when the unit found failed by 5 failed, and
        # beside it one still running at 2 says no more
        (dict(x=[5, 3, 2], c=[-1, 1, 1]), [True, True, False]),
        (dict(x=[5, 2], c=[-1, 1]), [True, True]),
        # one running at 3 is after the failure at 3
        (dict(x=[3, 5, 3], c=[0, 0, 1]), [True] * 3),
        # a range over everything that the others say
        (
            dict(x=[[1, 9], [2, 4], [5, 6], [2, 7]], c=[2, 2, 2, 2]),
            [False, True, True, False],
        ),
        # where nobody else could be seen to fail, how much fails is free,
        # with the row and without it
        (dict(x=[1, 7], c=[0, -1], tr=[2, INF]), [True, False]),
        (dict(x=[1, 6], c=[1, 0], tl=[0, 5]), [False, True]),
        # late entry: running before any that is seen there fails
        (
            dict(x=[4, 6, 7, 5], c=[0, 0, 0, 1], tl=[0, 0, 0, 4.5]),
            [True, True, True, False],
        ),
        (
            dict(x=[4, 6, 7, 6.5], c=[0, 0, 0, 1], tl=[0, 0, 0, 4.5]),
            [True] * 4,
        ),
    ],
)
def test_which_rows_say_something(rows, kept):
    assert _kept(**rows) == kept
    for turn in (slice(None, None, -1), [*range(1, len(kept)), 0]):
        turned = {k: np.asarray(v, dtype=float)[turn] for k, v in rows.items()}
        assert _kept(**turned) == np.asarray(kept)[turn].tolist()


def _sample(seed, truncated):
    rng = np.random.default_rng([2447, seed])
    k = int(rng.choice([3, 5, 8, 15, 40]))
    x = 10 * rng.weibull(1.5, k)
    x = np.ceil(2 * x) / 2 if rng.random() < 0.6 else x
    c = rng.choice([0, 1, -1, 2], size=k, p=[0.45, 0.3, 0.1, 0.15])
    ends = np.column_stack(
        [x, np.where(c == 2, x + rng.choice([0.5, 2, 5], k), x)]
    )
    rows = {"x": ends, "c": c, "n": rng.integers(1, 4, k)}
    if truncated:
        late = rng.random(k) < 0.6
        entry = np.where(late, x * rng.uniform(0, 0.9, k), -INF)
        rows["tl"] = np.where(c == -1, -INF, entry)
    return rows


@pytest.mark.parametrize("truncated", [False, True])
def test_the_estimate_is_that_of_the_rows_that_say_something(truncated):
    """And a unit that says nothing has a chance of 1 beside it."""
    left_out = 0
    for seed in range(150):
        rows = _sample(seed, truncated)
        if np.all(rows["c"] == 1):
            continue
        # (one of them always there)
        rows = {
            "x": np.vstack([rows["x"], [[0.0, 0.0]]]),
            "c": np.append(rows["c"], 1),
            "n": np.append(rows["n"], 7),
            **({"tl": np.append(rows["tl"], -INF)} if truncated else {}),
        }
        told = np.array(_kept(rows["x"], rows["c"], rows.get("tl")))
        if told.all():
            continue
        left_out += 1
        other = {name: value[told] for name, value in rows.items()}
        for estimator in ESTIMATORS:
            try:
                without = _fit(estimator, **other)
            except ValueError:
                continue
            more = _fit(estimator, **rows)
            _same(more, without, np.linspace(0, 30, 31))
            if not truncated:
                # (else that of all rows, which can leave more than one curve)
                assert more.npmle == without.npmle
            silent = ~told & (rows["c"] == 1)
            if estimator == "Kaplan-Meier" and without.converged:
                entry = rows["tl"] if truncated else np.full(told.size, -INF)
                then = more.sf(np.maximum(rows["x"][silent, 0], 0))
                before = more.sf(np.maximum(entry[silent], 0))
                some = before > 1e-6
                np.testing.assert_allclose(then[some], before[some], atol=1e-6)
    assert left_out > 40


def test_a_kaplan_meier_does_not_move():
    """Units running before the first failure never moved that one."""
    for seed in range(30):
        rng = np.random.default_rng([2447, 1, seed])
        x = np.append(np.round(1 + 9 * rng.random(12), 1), [0.5, 0.0])
        c = np.append(rng.integers(0, 2, 12), [1, 1])
        if np.all(c == 1):
            continue
        found = _fit("Kaplan-Meier", x=x, c=c)
        known = sp.KaplanMeier.fit(x, c=c)
        np.testing.assert_allclose(found.sf(AT), known.sf(AT), atol=1e-9)
        np.testing.assert_allclose(found.cb(AT), known.cb(AT), atol=1e-7)


@pytest.mark.parametrize("algorithm", ["auto", "EM"])
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_a_unit_running_at_0_beside_one_found_failed(estimator, algorithm):
    """The range of one found failed by 6 with no entry reaches below 0, but
    no estimate has any of the curve there: others failed in that range."""
    x, c, kw = [3, 5, 8, 6], [0, 0, 0, -1], {"turnbull_algorithm": algorithm}
    more = _fit(estimator, x=x + [0], c=c + [1], n=[1] * 4 + [40], **kw)
    without = _fit(estimator, x=x, c=c, **kw)
    assert without.R[0] == pytest.approx(1.0, abs=1e-9)
    _same(more, without)


def test_a_unit_that_runs_past_some_of_the_curve_is_kept():
    """The iteration of the Nelson-Aalen estimator is not the likelihood's,
    and can leave some of the curve between the ages that two units were
    still running at. The later one then says that it is not there."""
    x, c = [[7.6, 7.6], [1.5, 7.7], [0.8, 0.8], [1.5, 1.5]], [-1, 2, 1, 1]
    read = _read(np.array(x), np.array(c), np.array([[-INF, INF]] * 4))
    assert _telling(read, False).tolist() == [True, True, False, False]
    kept = _telling(read, True)
    assert kept[3]
    kw = {"turnbull_algorithm": "EM", "max_iter": 20000}
    left = _fit("Nelson-Aalen", x=x[:2], c=c[:2], n=[4, 1], **kw)
    asked = _fit("Nelson-Aalen", x=x, c=c, n=[4, 1, 9, 9], **kw)
    alone = _fit(
        "Nelson-Aalen",
        x=np.array(x)[kept],
        c=np.array(c)[kept],
        n=np.array([4, 1, 9, 9])[kept],
        **kw,
    )
    assert left.sf(1.5) < 0.8 < 0.97 < asked.sf(1.5)
    np.testing.assert_array_equal(asked.sf(AT), alone.sf(AT))
    # by the likelihood there is nothing there, and they say nothing
    for estimator in ("Kaplan-Meier", "Nelson-Aalen"):
        np.testing.assert_array_equal(
            _fit(estimator, x=x, c=c, n=[4, 1, 9, 9]).sf(AT),
            _fit(estimator, x=x[:2], c=c[:2], n=[4, 1]).sf(AT),
        )


@pytest.mark.parametrize("truncated", [False, True])
def test_many_units_running_before_the_first_failure(truncated):
    """Each at an age of its own, left out one after another."""
    early = np.linspace(0.01, 0.9, 400)
    x, c = np.array([3.0, 5, 8, 9]), np.array([0, 0, 0, 1])
    kw = {"turnbull_algorithm": "EM"}
    rows = {"x": np.r_[early, x], "c": np.r_[np.ones(400, int), c]}
    other = {"x": x, "c": c}
    if truncated:
        rows["tl"], other["tl"] = np.zeros(404), np.zeros(4)
    more, without = _fit(**rows, **kw), _fit(**other, **kw)
    np.testing.assert_array_equal(more.sf(AT), without.sf(AT))


@pytest.mark.parametrize(
    "rows",
    [
        dict(x=[6], tl=[5]),
        dict(x=[6], tr=[9]),
        dict(x=[6], n=[10], tl=[5]),
        dict(x=[6, 9], c=[0, -1], tl=[5, 5]),
        # the others say nothing, and it is the one failure that is fitted
        dict(x=[6, 5.5], c=[0, 1], tl=[5, 3]),
    ],
)
def test_a_curve_that_falls_at_one_age_has_not_collapsed(rows):
    """It said "The result is unreliable" of a curve that explains the data
    with certainty."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Turnbull.fit(**rows, turnbull_estimator="Kaplan-Meier")
    assert not model.degenerate
    np.testing.assert_array_equal(model.sf([5.5, 6, 7]), [1.0, 0.0, 0.0])


#: Rows of which one fills its window, where the curve of the others has no
#: mass: the units it is of, and the words for how to read the curve
UNSEEN = {
    "at the start": (
        dict(
            x=[[0, 2], [3, 3], [4, 4], [6, 6]],
            c=[2, 0, 0, 0],
            n=[2, 1, 1, 1],
            tl=[0, 2, 2, 2],
            tr=[2, INF, INF, INF],
        ),
        "not unique",
        "2 units are known to have failed after 0 and by 2",
        "for a unit that has reached 2",
    ),
    "at the start, beside ranges": (
        dict(
            x=[[2, 3], [2, 4], [0, 2]],
            c=[2, 2, 2],
            n=[2, 1, 2],
            tl=[1, 0, 0],
            tr=[4, 4, 2],
        ),
        "does not exist",
        "2 units are known to have failed after 0 and by 2",
        "for a unit that has reached 2",
    ),
    "in the middle": (
        dict(
            x=[[1, 1], [6, 6], [3, 5]],
            c=[0, 0, 2],
            n=[2, 1, 1],
            tl=[0, 0, 3],
            tr=[INF, INF, 5],
        ),
        "does not exist",
        "1 unit is known to have failed after 3 and by 5",
        "for a unit that does not fail between 3 and 5",
    ),
    "at the end": (
        dict(
            x=[[1, 1], [2, 2], [4, 6]],
            c=[0, 0, 2],
            n=[1, 1, 3],
            tl=[0, 0, 4],
            tr=[INF, INF, 6],
        ),
        "does not exist",
        "3 units are known to have failed after 4 and by 6",
        "for a unit that",
    ),
}


@pytest.mark.parametrize("algorithm", ["auto", "EM"])
@pytest.mark.parametrize("estimator", ["Kaplan-Meier", "Fleming-Harrington"])
@pytest.mark.parametrize("where", UNSEEN)
def test_a_range_that_the_curve_gives_no_chance_is_spoken_of(
    where, estimator, algorithm
):
    """The curve is that of the others, and the verdict that of all rows."""
    rows, npmle, known, read = UNSEEN[where]
    how = dict(turnbull_estimator=estimator, turnbull_algorithm=algorithm)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with fit_anyway():
            model = sp.Turnbull.fit(**rows, **how)
    message = " ".join(str(w.message) for w in said)
    assert len(said) == 1 and known in message and read in message
    first = {"not unique": "is not unique", "does not exist": "No finite max"}
    assert first[npmle] in message
    assert model.npmle == npmle
    if estimator == "Kaplan-Meier":
        assert model.maximum_exists is (npmle == "not unique")
        # (the curve itself, which gives the window no chance, is no maximum)
        assert model.maximum != "verified" and model.maximum_gap is None
        assert model.maximum_check().status != "proven"
    if npmle == "does not exist":
        assert model.maximum == "no finite maximum"
        assert model.maximum_gap is None
        # (refused by itself, #2554, with the way to the curve of the others)
        with pytest.raises(NoFiniteMaximumError) as refused:
            sp.Turnbull.fit(**rows, **how)
        assert known in str(refused.value)
        assert "Leave those units out" in str(refused.value)

    fills = np.array(
        [x == [a, b] for x, a, b in zip(rows["x"], rows["tl"], rows["tr"])]
    )
    others = {
        k: [v for v, f in zip(each, fills) if not f]
        for k, each in rows.items()
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        without = sp.Turnbull.fit(**others, **how)
    np.testing.assert_allclose(model.sf(AT), without.sf(AT), rtol=1e-12)


@pytest.mark.filterwarnings("ignore")
def test_no_warning_is_lost_of_a_window_without_a_chance():
    """What the structure of all rows says is said wherever the curve gives a
    row's window no chance; and a best curve is not called collapsed."""
    rng = np.random.default_rng(90980)
    unseen = 0
    for _ in range(300):
        wl, a, b, wh = np.sort(rng.integers(0, 4, (4, 4)), axis=1).T
        n = rng.integers(1, 5, 4)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            with fit_anyway():
                model = sp.Turnbull.fit(
                    xl=a,
                    xr=b + 1,
                    c=[2] * 4,
                    n=n,
                    tl=wl,
                    tr=wh + 1,
                    turnbull_estimator="Kaplan-Meier",
                )
        assert not model.degenerate
        curve = np.append(1.0, model.sf([1.0, 2, 3, 4]))
        if np.any(curve[wl] - curve[wh + 1] <= 1e-6):
            unseen += 1
            bare = npmle_existence(a, b, wl, wh, n, 4)[0]
            same = bare == model.npmle or bare == "exists"
            assert (bare == "undetermined" or same) and said
    assert unseen > 20


def test_a_curve_that_falls_by_its_second_age_has_not_collapsed():
    x = dict(x=[[1, 2], [1, 3], [2, 3], [0, 4]], c=[2] * 4, n=[1, 1, 2, 4])
    # (S(1) = 0.75 and S(2) = 0.5 are as likely, and that is all it says)
    with pytest.warns(UserWarning, match="is not unique") as said:
        model = sp.Turnbull.fit(
            **x,
            tl=[1, 1, 1, 0],
            tr=[3, 3, 4, 4],
            turnbull_estimator="Kaplan-Meier",
        )
    assert len(said) == 1
    assert model.maximum == "verified" and not model.degenerate
    np.testing.assert_allclose(model.sf([1, 2, 3]), [1, 2 / 3, 0], atol=1e-9)


@pytest.mark.filterwarnings("ignore")
def test_that_there_is_no_best_curve_is_said_by_every_estimator():
    """A curve that is not the most likely can give every window a chance."""
    rows = dict(
        x=[[1, 3], [2, 3], [0, 1], [1, 2]],
        c=[2] * 4,
        n=[4, 4, 2, 3],
        tl=[0, 2, 0, 0],
        tr=[4, 4, 3, 3],
    )
    for estimator in ("Kaplan-Meier", "Fleming-Harrington", "Nelson-Aalen"):
        with pytest.raises(NoFiniteMaximumError, match="has no maximum"):
            sp.Turnbull.fit(**rows, turnbull_estimator=estimator)
        with pytest.warns(UserWarning, match="No finite max"), fit_anyway():
            model = sp.Turnbull.fit(**rows, turnbull_estimator=estimator)
        assert model.npmle == "does not exist"
        assert model.maximum == "no finite maximum"


@pytest.mark.filterwarnings("ignore")
def test_a_curve_that_gives_a_window_no_chance_is_not_proven():
    """The likelihood of all rows is 0 / 0 at it, though some other curves
    are the most likely."""
    model = sp.Turnbull.fit(
        x=[[2, 3], [1, 3], [0, 2], [0, 3]],
        c=[2] * 4,
        n=[3, 1, 2, 2],
        tl=[1, 1, 0, 0],
        tr=[4, 4, 2, 4],
        turnbull_estimator="Kaplan-Meier",
    )
    assert model.npmle == "not unique" and model.maximum_exists
    assert model.maximum == "not proven" and model.maximum_gap is None
    assert model.maximum_check().status == "exists"


@pytest.mark.parametrize("estimator", ["Kaplan-Meier", "Fleming-Harrington"])
def test_the_verdict_is_on_all_of_the_data(estimator):
    """The unit seen running at 1 leaves the ages up to 5 open, before the
    other entered: that there are more best curves is said, and the curve is
    that of the other."""
    rows = dict(x=[1, 6], c=[1, 0], tl=[0, 5])
    with pytest.warns(UserWarning, match="is not unique for this data"):
        model = sp.Turnbull.fit(**rows, turnbull_estimator=estimator)
    assert model.npmle == "not unique" and not model.degenerate
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        without = sp.Turnbull.fit([6], tl=5, turnbull_estimator=estimator)
    assert without.npmle == "exists"
    np.testing.assert_array_equal(model.sf(AT), without.sf(AT))
