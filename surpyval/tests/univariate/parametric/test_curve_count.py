"""The exact count of the peaks on one curve (``fitters/_curve_count``,
``docs/proofs/counting_peaks.rst``, Theorems 16 to 19): each bound by itself,
and the counts."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import (
    THREE,
    _built,
    _quietly,
)
from surpyval.univariate.parametric import _optima as table
from surpyval.univariate.parametric.fitters import _curve_count as cc
from surpyval.univariate.parametric.fitters import _one_curve as oc
from surpyval.univariate.parametric.fitters._curve_ceiling import side_of
from surpyval.utils import solution

inf = np.inf
MOST = 400_000


def _curve(name="Weibull", **data):
    return oc.curve_of(getattr(sp, name), sp.SurpyvalData(**data))


def _count(curve):
    near = [oc.member_at(curve, t.params)[0] for t in oc.every_peak(curve)]
    return cc.count(curve, near, MOST)


def _sample(k):
    """Few rows of every kind through windows of every kind, many units each:
    every second one is the three-peak data with other counts and ages."""
    rng = np.random.default_rng([2417, k])
    if k % 2:
        x = np.array(THREE["x"], dtype=float)
        x *= np.exp(0.1 * rng.normal(size=(8, 1)))
        n = np.array(THREE["n"]) * np.exp(0.5 * rng.normal(size=8))
        tr = np.maximum(np.array(THREE["tr"]), 1.01 * x[:, 1])
        n = np.maximum(np.round(n), 1).astype(int)
        return {**THREE, "x": x, "n": n, "tr": tr}
    rows = {"x": [], "c": [], "n": [], "tl": [], "tr": []}
    for _ in range(int(rng.integers(3, 9))):
        ages = np.exp(np.sort(rng.normal(size=4)))
        c = int(rng.choice([-1, 0, 1, 2]))
        x = {-1: ages[[2, 2]], 2: ages[[1, 2]]}.get(c, ages[[1, 1]])
        late, shut = rng.random(2) < 0.5
        row = (x, c, int(rng.integers(1, 40)), ages[0] * late)
        row = (*row, ages[3] if shut else inf)
        for name, v in zip(rows, row):
            rows[name].append(v)
    return rows


def _slope(curve, b, log_k, h=1e-6):
    """The two slopes of the log-likelihood, in ``b`` and the log of ``k``."""
    at = np.array([[h, 0], [-h, 0], [0, h], [0, -h]])
    v = oc.likelihood(curve, b + at[:, 0], log_k + at[:, 1])
    return (v[0] - v[1]) / (2 * h), (v[2] - v[3]) / (2 * h)


def test_the_three_peaks_are_three():
    counted = _count(_curve(**THREE))
    assert counted.number == 3 == len(counted.strips)
    curve = _curve(**THREE)
    at = sorted(
        oc.member_at(curve, p)[0]
        for p in ([36.2332, 0.905754], [679.471, 0.128852], [11.2362, 4.57767])
    )
    assert all(a < b < c for b, (a, c) in zip(at, counted.strips))


@pytest.mark.parametrize("name", ["Gumbel", "GumbelLEV"])
def test_the_same_on_other_scales(name):
    y = {k: np.asarray(THREE[k], dtype=float) for k in ("x", "tl", "tr")}
    with np.errstate(divide="ignore"):
        y = {k: np.log(v) for k, v in y.items()}
    c = np.array(THREE["c"])
    if name == "GumbelLEV":
        y = {"x": -y["x"][:, ::-1], "tl": -y["tr"], "tr": -y["tl"]}
        c = np.where(np.abs(c) == 1, -c, c)
    assert _count(_curve(name, **y, c=c, n=THREE["n"])).number == 3


@pytest.mark.parametrize("between", [True, False])
def test_a_peak_that_the_search_misses_is_counted(between, monkeypatch):
    """A shoulder 20 below the best, all but level: the search finds it since
    it looks between the points of its grid, and the count does either way."""
    if not between:
        monkeypatch.setattr(
            oc, "_looked_between", lambda _, b, along: (b, along)
        )
    data = {
        "x": [[4.5, 4.5], [9.7, 9.7], [10.1, 10.1], [139.0, 139.0]]
        + [[5.3, 265.0], [5.5, 275.0], [4.9, 4.9], [10.4, 10.4]],
        "c": THREE["c"],
        "tl": THREE["tl"],
        "tr": THREE["tr"],
    }
    seen = set()
    for some in range(40):
        rng = np.random.default_rng([7, some])
        n = np.array(THREE["n"]) * np.exp(0.5 * rng.normal(size=8))
        curve = _curve(**data, n=np.maximum(np.round(n), 1).astype(int))
        found, counted = len(oc.every_peak(curve)), _count(curve)
        assert counted.number >= found
        seen.add((found, counted.number))
    missed = (2, 3) in seen or (1, 2) in seen
    assert missed != between


@pytest.mark.parametrize("k", range(24))
def test_the_count_is_that_of_a_fine_climb(k):
    curve = _curve(**_sample(k))
    if curve is None:
        pytest.skip("rows that say nothing")
    counted = _count(curve)
    if counted.number is None:
        assert counted.why
        return
    near = [oc.member_at(curve, t.params)[0] for t in oc.every_peak(curve)]
    low, high = cc._first(curve, near)
    along = oc.follow(curve, np.geomspace(max(low, 1e-3), high, 4000))
    v, known = along.value, np.isfinite(along.log_k)
    level = 1e-11 * (1 + np.abs(v[1:-1]))
    top = (v[1:-1] > v[:-2] + level) & (v[1:-1] > v[2:] + level)
    top &= known[:-2] & known[1:-1] & known[2:]
    assert counted.number == np.sum(top)


@pytest.mark.parametrize("k", range(16))
def test_no_level_point_beyond_the_ends(k):
    # Each end by itself: at no k are both slopes zero there
    curve = _curve(**_sample(k))
    ends = "" if curve is None else cc._first(curve, [1.0])
    if isinstance(ends, str):
        pytest.skip("no ends for these rows")
    low, high = ends
    for b, sign in ((low * np.geomspace(0.01, 1, 5), 1),) * (low > 0) + (
        (high * np.geomspace(1, 4, 5), -1),
    ):
        along = oc.follow(curve, b)
        for one, log_k in zip(b, along.log_k):
            if np.isfinite(log_k):
                h = 1e-5 * one
                slope = np.diff(oc.follow(curve, [one - h, one + h]).value)
                assert sign * slope[0] > 0


@pytest.mark.parametrize("k", range(12))
def test_the_slopes_over_a_strip_hold_those_inside(k):
    curve = _curve(**_sample(k))
    if curve is None:
        pytest.skip("rows that say nothing")
    rng = np.random.default_rng([2418, k])
    lo = np.exp(rng.uniform(-1, 3, 40))
    hi = lo * (1 + rng.choice([1e-3, 0.02, 0.1], 40))
    over = cc.slopes_over(side_of(curve), lo, hi)
    seen = 0
    for i in range(40):
        for b in rng.uniform(lo[i], hi[i], 3):
            h = 1e-4 * b
            along = oc.follow(curve, [b - h, b, b + h])
            if not np.isfinite(over.slope.lo[i]):
                continue
            seen += 1
            # (a best k is promised there)
            assert np.all(np.isfinite(along.log_k))
            slope = _slope(curve, b, along.log_k[1])[0]
            off = 1e-4 * (1 + abs(slope))
            assert over.slope.lo[i] - off <= slope <= over.slope.hi[i] + off
            v = along.value
            bend = (v[0] - 2 * v[1] + v[2]) / h**2
            off = 1e-2 * (1 + abs(bend)) + 1e-10 * abs(v[1]) / h**2
            assert over.bend.lo[i] - off <= bend <= over.bend.hi[i] + off
    assert seen or not np.any(np.isfinite(over.slope.lo))


def test_strips_next_to_no_rate_have_no_level_point():
    # Every failure is there only because it came by 20: the best rate is 0 at
    # small shapes
    curve = _curve(x=[4, 7, 9, 12, 15], tr=20)
    side, b = side_of(curve), np.geomspace(0.05, 8, 60)
    none = cc.next_to_no_rate(side, b[:-1], b[1:])
    best = oc.follow(curve, b).log_k
    assert none.any() and not none.all()
    for i in np.flatnonzero(none):
        if np.isfinite(best[i]):
            assert abs(_slope(curve, b[i], best[i])[0]) > 1e-6
    assert _count(curve).number == 1


def test_one_age_that_explains_every_row_has_no_end():
    # (``K`` peaks, and a limit as the shape grows)
    curve = _curve(**_built(3, 40, 2000))
    assert not any(cc.none_above(curve, B) for B in 10.0 ** np.arange(9))
    counted = _count(curve)
    assert counted.number is None and "large slopes" in counted.why


def test_rows_that_say_nothing_at_small_shapes_have_no_end():
    # Looked at once from the start, and more only in windows with two ends
    curve = _curve(
        x=[5, 5, 9, 4], c=[-1, 1, -1, 1], tl=[0, 0, 3, 3], tr=[inf, inf, 20, 9]
    )
    assert not any(cc.none_below(curve, b) for b in 0.1 ** np.arange(1, 9))


def test_other_families_are_not_counted():
    for name in ("Gompertz", "Normal"):
        curve = _curve(name, x=[4, 7, 9, 12, 15], tr=20)
        assert "this family" in _count(curve).why


def test_a_count_is_exact_only_once_its_theorems_are_read(monkeypatch):
    model = _quietly(sp.Weibull.fit, **THREE)
    monkeypatch.setattr(table, "is_read", lambda text: False)
    count = model.solution.count_optima()
    assert (count.number, count.how) == (3, "at least")
    assert "nobody else has read" in count.why
    monkeypatch.setattr(table, "is_read", lambda text: True)
    count = model.solution.count_optima()
    assert (count.number, count.how) == (3, "exactly")
    assert str(count).startswith(
        "exactly 3, worked out (proofs/counting_peaks"
    )


def test_too_much_work_is_said(monkeypatch):
    monkeypatch.setattr(table, "_WORK", 10)
    count = _quietly(sp.Weibull.fit, **THREE).solution.count_optima()
    assert count.how == "at least" and "too much work" in count.why


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
@pytest.mark.parametrize("ages, best", [([1, 2, 3], True), ([7, 8, 9], False)])
def test_one_rate_has_a_best_below_the_middle_of_the_window(name, ages, best):
    # (Theorem 19: failures seen only by 10)
    u = np.array(ages) if name == "Exponential" else np.array(ages) ** 2
    assert best == (np.mean(u) < (10 if name == "Exponential" else 100) / 2)

    class Model:
        dist = getattr(sp, name)
        surv_data = sp.SurpyvalData(ages, tr=10)

    assert table._one_rate_has_a_best(Model) is best


def test_an_exponential_is_known_to_have_one_once_that_is_read(monkeypatch):
    solution = sp.Exponential.fit([1, 2, 3], tr=10).solution
    was = table.is_read
    new = "proofs/counting_peaks: Theorem 19"
    monkeypatch.setattr(table, "is_read", lambda t: t != new and was(t))
    assert solution.count_optima().how == "at most"
    monkeypatch.setattr(table, "is_read", lambda t: t == new or was(t))
    assert str(solution.count_optima()) == (
        "exactly 1, worked out (proofs/counting_peaks: Theorems 2 and 19, "
        "not checked by Lean)"
    )


#: 154 units on which the fit's search misses a shoulder that the data do not
#: rule out: 1.37 below the fit
SHOULDER = {
    "x": [[6.546, 6.546], [8.522, 8.522], [9.297, 9.297], [159.864, 159.864]]
    + [[5.592, 279.583], [4.272, 213.586], [5.561, 5.561], [12.12, 12.12]]
    + [[20.0, 20.0]],
    "c": [-1, -1, -1, -1, 2, 2, 1, 1, 0],
    "n": [3, 15, 6, 30, 7, 18, 48, 26, 1],
    "tl": [0, 0, 0, 0, 0, 2, 2, 2, 0],
    "tr": [600, 30, 600, 600, 600, inf, inf, inf, inf],
}


def test_a_peak_that_was_missed_is_listed_once_it_is_counted():
    model = _quietly(sp.Weibull.fit, **SHOULDER)
    solution = model.solution
    if solution.n_optima == 1:
        # (the search may learn to find it)
        with pytest.warns(UserWarning, match="nearly as well") as said:
            solution.count_optima()
        assert len(said) == 1 and "beta = 0.2849" in str(said[0].message)
    assert solution.n_optima == 2 == solution.compare().shape[1]
    other = solution.optima[1]
    np.testing.assert_allclose(other.params, [31.442, 0.28492], rtol=1e-4)
    assert other.below_best == pytest.approx(1.3738, abs=1e-3)
    # It is a peak: lower at every point about it
    surv, (a, b) = sp.SurpyvalData(**SHOULDER), other.params

    def ll(*p):
        return -float(sp.Weibull._neg_ll_func(surv, *p, 0.0, 0.0, 1.0))

    for turn in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        near = a * np.exp(0.03 * np.cos(turn)), b * (1 + 0.03 * np.sin(turn))
        assert ll(*near) < ll(a, b)
    # Counted again, nothing is added or said, and it is saved
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution.count_optima()
    back = type(model).from_dict(model.to_dict())
    assert solution.n_optima == back.solution.n_optima == 2


def test_a_missed_peak_that_the_data_rule_out_is_not_warned_of():
    model = _quietly(sp.Weibull.fit, **THREE)
    # (as if the search had found the two that are near)
    model._other_peaks, model._n_optima = model._other_peaks[:1], 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.solution.count_optima()
    assert model.solution.n_optima == 3
    assert model.solution.optima[2].below_best == pytest.approx(4.8205, 1e-3)


@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
@pytest.mark.parametrize(
    "rows, best",
    [
        # Found failed at 3, and nobody seen to live to any age: the rate runs
        # off, though the sum of Theorem 19 is above 0
        ({"x": [3], "c": [-1], "tr": [5]}, False),
        # A unit still running in a window that does not end, beside others
        ({"x": [1, 2, 3, 3], "c": [0, 0, 0, 1], "tr": [10] * 3 + [inf]}, True),
        ({"x": [3, 4], "c": [1, 1]}, False),
        ({"x": [3, 4], "c": [-1, 1]}, True),
    ],
)
def test_a_best_rate_needs_both_conditions(name, rows, best):
    class Model:
        dist, surv_data = getattr(sp, name), sp.SurpyvalData(**rows)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert table._one_rate_has_a_best(Model) is best


def test_a_peak_with_hardly_any_rate_is_not_known():
    y = [0.05, 0.12, 0.3, 0.5, 0.8, 1.1, 1.9, 0.2392806196466397]
    curve = _curve(x=np.exp(-np.array(y)), tr=1)
    counted = cc.count(curve, [1.597 * curve.wide], 100_000)
    assert counted.number is None and "too much work" in counted.why


def test_a_count_that_was_made_is_remembered_and_saved(monkeypatch):
    model = _quietly(sp.Weibull.fit, **THREE)
    count = model.solution.count_optima()

    def never(*args):
        raise AssertionError("counted again")

    monkeypatch.setattr(table, "count", never)
    back = type(model).from_dict(model.to_dict())
    days = model.rescale_time(24.0)
    for one in (model, back, days):
        assert "Optima             : exactly 3, worked out" in str(
            one.solution
        )
        again = one.solution.count_optima()
        assert again[:2] == count[:2] and again.theorem == count.theorem
        assert one.solution.n_optima == 3
    # (not for other parameters, nor once the theorems are off the list)
    back.params = np.array([30.0, 1.0])
    assert "proven" not in str(back.solution)
    assert back.to_dict()["optima"]["number"] is None
    monkeypatch.setattr(solution, "is_read", lambda text: False)
    assert "exactly" not in str(days.solution)


def test_the_print_sends_to_a_count_only_where_there_is_one(monkeypatch):
    late = {"x": [4, 7, 9, 12, 15], "c": [-1, 0, 1, 0, 1]}
    late["tl"] = [0, 3, 3, 0, 3]
    can = _quietly(sp.Weibull.fit, **late).solution
    cannot = _quietly(sp.LogNormal.fit, **late).solution
    assert "count_optima() counts them" in str(can)
    assert "there can be more" in str(cannot)
    assert "count_optima" not in str(cannot)
    # (nor again after one that gave up)
    monkeypatch.setattr(table, "_WORK", 10)
    assert can.count_optima().how == "at least"
    assert "count_optima" not in str(can)


def test_a_counted_peak_above_the_fit_is_told_of():
    # (made here: the fit is put at the second of the three peaks)
    model = _quietly(sp.Weibull.fit, **THREE)
    second = model._other_peaks[0]
    top = model.neg_ll()
    # (as a fit that proved nothing)
    model.maximum, model.maximum_gap = "not proven", None
    model._proven_params = None
    model.params = np.array(second.params)
    model._neg_ll, model._optima_of = top + second.below, model.params
    model._other_peaks, model._n_optima = (), 1
    with pytest.warns(UserWarning, match="not at the best optimum") as said:
        model.solution.count_optima()
    text = str(said[0].message)
    assert len(said) == 1 and "0.69 higher" in text and "init=[36.2" in text
    assert model.solution.status == "local maximum"
    best = model.solution.optima[1]
    assert best.below_best == pytest.approx(-0.69035, abs=1e-4)


def test_a_count_that_lists_fewer_than_it_found_is_not_exact(monkeypatch):
    model = _quietly(sp.Weibull.fit, **SHOULDER)
    if model.solution.n_optima == 1:
        monkeypatch.setattr(table, "missing", lambda *args: [])
        count = model.solution.count_optima()
        assert (count.number, count.how) == (1, "at least")
        assert "a count gives 2" in count.why


def test_a_list_longer_than_the_count_is_not_called_known(monkeypatch):
    model = _quietly(sp.Weibull.fit, **THREE)
    # one peak that is there, listed twice
    model._other_peaks = (*model._other_peaks, model._other_peaks[0])
    model._n_optima = 4
    count = model.solution.count_optima()
    assert (count.number, count.how) == (None, "not known")
    assert "4 are listed, and a count gives 3" in count.why


#: A failure at the end of its own window: the start of it, turned round
AT_THE_END = {
    "x": [-0.5, -0.0195, 0.0, 0.5],
    "c": [0, 1, -1, 1],
    "n": [1000, 2046, 119808, 1056],
    "tl": [-inf, -inf, -inf, 0.0],
    "tr": [-0.5, inf, inf, inf],
}


def test_a_failure_at_the_end_of_its_window_is_not_counted():
    """The theorems have each known age after the start of its window. Here
    the range without a peak was taken to start below the one there is."""
    counted = cc.count(_curve("GumbelLEV", **AT_THE_END), [98.0], 20_000_000)
    assert counted.number is None
    assert "at the end of its own window" in counted.why
    model = _quietly(sp.GumbelLEV.fit, **AT_THE_END)
    assert model.solution.count_optima().how != "exactly"


ONE = {"x": [4, 7, 9, 12, 15], "tr": 20}


def _moved(params, data=ONE):
    """A fit that is put at the ``params``, as one that ended there."""
    model = _quietly(sp.Weibull.fit, **data)
    model.maximum, model.maximum_gap = "unverified", None
    model._proven_params = None
    model.params = np.array(params)
    at = (*model.params, 0.0, 0.0, 1.0)
    model._neg_ll = float(model.dist._neg_ll_func(model.surv_data, *at))
    model._optima_of = model.params
    model._other_peaks, model._n_optima = (), 1
    return model


def test_a_fit_that_ended_at_no_peak_is_none_of_the_optima():
    """As many as were counted are listed then, and it is not that one: at
    another shape, or at the peak's shape and another scale."""
    best = _quietly(sp.Weibull.fit, **ONE)
    assert best.solution.count_optima()[:2] == (1, "exactly")
    for params in ([14.0, 1.2], [14.0, best.params[1]]):
        model = _moved(params)
        with pytest.warns(UserWarning, match="not at the best optimum"):
            count = model.solution.count_optima()
        assert count[:2] == (1, "exactly")
        assert "the fit is at none of them" in count.why
        back = type(model).from_dict(model.to_dict())
        for one in (model, back):
            said = one.solution
            assert said.status == "unverified" and said.n_optima == 1
            (peak,) = said.optima
            np.testing.assert_allclose(peak.params, best.params, rtol=1e-4)
            assert peak.below_best == 0.0
            assert "exactly 1, worked out; the fit is at none" in str(said)
        found = model.solution.compare(at=9)
        assert list(found.columns) == [1]
        known = best.solution.compare(at=9)["fit"].astype(float)
        np.testing.assert_allclose(found[1].astype(float), known, rtol=1e-4)
        days = model.rescale_time(2.0).solution.optima[0].params
        np.testing.assert_allclose(days, best.params / [2, 1], rtol=1e-4)


def test_a_fit_with_no_optimum_at_all_has_no_table(monkeypatch):
    model = _moved([14.0, 1.2])
    none = cc.Counted(0, "", 0, ())
    monkeypatch.setattr(table, "count", lambda *args: none)
    assert model.solution.count_optima()[:2] == (0, "exactly")
    assert model.solution.optima == [] and str(model.solution)
    with pytest.raises(sp.utils.errors.NotAvailable, match="give none"):
        model.solution.compare()


def test_each_peak_found_is_shown_to_be_a_counted_one():
    curve = _curve(**THREE)
    near = [oc.member_at(curve, top.params)[0] for top in oc.every_peak(curve)]
    counted = cc.count(curve, near, MOST)
    assert counted.number == 3
    assert sorted(cc.places(curve, counted, near)) == [0, 1, 2]
    # (within what a search is off by, and not further)
    off = [b * (1 + 3e-4) for b in near]
    assert None not in cc.places(curve, counted, off)
    far = [b * 1.1 for b in near]
    assert cc.places(curve, counted, far) == [None] * 3
    assert all(cc.is_at_none(curve, b) for b in far)
    assert not any(cc.is_at_none(curve, b) for b in near)
