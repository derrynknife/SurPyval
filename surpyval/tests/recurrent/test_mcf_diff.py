"""The two-sample MCF comparison, ``mcf_diff``: its properties, its
refusals and its sums against a direct (items x times) computation, and
its permutation and t references against their definitions. The values
against R's ``reda::mcfDiff`` are in ``tests/reference/test_mcf_diff.py``;
the size and power of the tests in
``tests/calibration/test_coverage_mcf_diff.py``."""

import json
import warnings
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import ttest_ind

from surpyval.recurrent import MCFDiffResult, NonParametricCounting, mcf_diff
from surpyval.utils.model_data import event_data

# These tests check the EventHistoryData the fits work on, reading its
# ids and tl as they are there (before model.data becomes a SurpyvalData).


A = dict(x=[2, 5, 9, 10, 4, 10], i=[1, 1, 1, 1, 2, 2], c=[0, 0, 0, 1, 0, 1])
B = dict(x=[6, 10, 3, 8, 10], i=[1, 1, 2, 2, 2], c=[0, 1, 0, 0, 1])


def _fit(d, **kwargs):
    return NonParametricCounting.fit(d["x"], i=d["i"], c=d["c"], **kwargs)


def _poisson_groups(rng, items, rate, end):
    """Each item a homogeneous Poisson process with rate ``rate``,
    observed over ``(0, end)``."""
    x, i, c = [], [], []
    for item in range(items):
        times = np.cumsum(rng.exponential(1 / rate, size=60))
        times = times[times < end]
        x += times.tolist() + [end]
        i += [item] * (times.size + 1)
        c += [0] * times.size + [1]
    return dict(x=x, i=i, c=c)


def _direct(model_a, model_b, weight, variance):
    """The score and its variance by the definitions, item by item and
    time by time, for windows and late entry too."""
    grid = np.union1d(model_a.x, model_b.x)
    parts = []
    for model in (model_a, model_b):
        data = event_data(model)
        entry, exit_ = data.item_observation_windows()
        window_map = data.window_map or {}
        owner = [window_map[k][0] if k in window_map else k for k in data.ids]
        at_risk = (entry[:, None] < grid) & (grid <= exit_[:, None])
        counts = np.zeros(at_risk.shape)
        rows = data.item_rows()[1]
        for row in np.flatnonzero(np.asarray(data.c) == 0):
            counts[rows[row], np.searchsorted(grid, data.x[row])] += 1
        parts.append((at_risk, counts, np.array(owner)))
    r = [p[0].sum(axis=0) for p in parts]
    keep = (r[0] > 0) & (r[1] > 0)
    grid = grid[keep]
    r = [v[keep] for v in r]
    dL = [p[1][:, keep].sum(axis=0) / rk for p, rk in zip(parts, r)]
    w = r[0] * r[1] / (r[0] + r[1])
    if weight == "linear":
        w = w * (grid.max() - grid) / grid.max()
    score = np.sum(w * (dL[0] - dL[1]))
    if variance == "poisson":
        return score, np.sum(w**2 * (dL[0] / r[0] + dL[1] / r[1]))
    total = 0.0
    for (at_risk, counts, owner), rk, dLk in zip(parts, r, dL):
        res = (at_risk[:, keep] / rk * (counts[:, keep] - dLk)) @ w
        for key in np.unique(owner):
            total += np.sum(res[owner == key]) ** 2
    return score, total


def test_docstring_example_by_hand():
    result = mcf_diff(_fit(A), _fit(B))
    # MCF a: 0.5 at 2, 1 at 4, 1.5 at 5, 2 at 9; MCF b: 0.5 at 3, 1 at 6
    # and 8 (half each), so at 3 the difference is 0.5 - 0.5.
    assert_allclose(
        result.diff([1, 2, 3, 4, 5, 6, 8, 9, 10]),
        [0, 0.5, 0, 0.5, 1, 0.5, 0, 0.5, 0.5],
    )
    assert result.n_items == [2, 2]
    assert result.n_events == [4, 3]
    assert np.isnan(result.diff([-1, 11, np.nan])).all()


def test_swapping_the_groups_negates_the_difference_and_keeps_the_tests():
    a, b = _fit(A), _fit(B)
    ab, ba = mcf_diff(a, b), mcf_diff(b, a)
    assert_allclose(ab.difference, -ba.difference)
    assert_allclose(ab.var, ba.var)
    for w in ("constant", "linear"):
        assert_allclose(ab.tests[w]["score"], -ba.tests[w]["score"])
        assert_allclose(ab.tests[w]["statistic"], ba.tests[w]["statistic"])
    assert_allclose(ab.diff_cb([5]), -ba.diff_cb([5])[:, ::-1])


def test_identical_groups_differ_by_nothing():
    result = mcf_diff(_fit(A), _fit(A))
    assert_allclose(result.difference, 0, atol=1e-15)
    for w in ("constant", "linear"):
        assert result.tests[w]["score"] == pytest.approx(0, abs=1e-15)
        assert result.tests[w]["p_value"] == pytest.approx(1)


@pytest.mark.parametrize("variance", ["robust", "poisson"])
def test_the_tests_do_not_depend_on_the_time_scale(variance):
    a, b = _fit(A), _fit(B)
    scaled = [
        NonParametricCounting.fit(np.array(d["x"]) * 37.5, i=d["i"], c=d["c"])
        for d in (A, B)
    ]
    one = mcf_diff(a, b, test_variance=variance)
    two = mcf_diff(*scaled, test_variance=variance)
    for w in ("constant", "linear"):
        assert_allclose(two.tests[w]["statistic"], one.tests[w]["statistic"])
    assert_allclose(two.difference, one.difference)


@pytest.mark.parametrize("variance", ["robust", "poisson"])
@pytest.mark.parametrize("weight", ["constant", "linear"])
def test_sums_match_the_direct_computation_with_late_entry(weight, variance):
    rng = np.random.default_rng(20261105)
    a = _poisson_groups(rng, 9, 0.4, 20.0)
    b = _poisson_groups(rng, 7, 0.6, 16.0)
    # Late entry on some items of each group (no event at or before it).
    tl_a = np.where(np.arange(9) % 3 == 0, 0.5, 0.0)
    tl_b = np.where(np.arange(7) % 2 == 0, 0.25, 0.0)
    for d, tl in ((a, tl_a), (b, tl_b)):
        keep = np.array(d["x"]) > tl[np.array(d["i"])]
        for k in ("x", "i", "c"):
            d[k] = np.array(d[k])[keep]
    ma = _fit(a, tl=tl_a)
    mb = _fit(b, tl=tl_b)
    result = mcf_diff(ma, mb, test_variance=variance, method="chi2")
    score, var = _direct(ma, mb, weight, variance)
    assert_allclose(result.tests[weight]["score"], score, rtol=1e-12)
    assert_allclose(result.tests[weight]["score_var"], var, rtol=1e-12)


@pytest.mark.parametrize("weight", ["constant", "linear"])
def test_windowed_items_are_one_cluster(weight):
    a = NonParametricCounting.fit(
        [1, 3, 12, 15, 2, 7, 18],
        i=[1, 1, 1, 1, 2, 2, 2],
        windows={1: [(0, 5), (10, 20)], 2: [(0, 20)]},
    )
    b = _fit(
        dict(
            x=[4, 9, 14, 20, 6, 20], i=[1, 1, 1, 1, 2, 2], c=[0, 0, 0, 1, 0, 1]
        )
    )
    result = mcf_diff(a, b, method="chi2")
    score, var = _direct(a, b, weight, "robust")
    assert_allclose(result.tests[weight]["score"], score, rtol=1e-12)
    assert_allclose(result.tests[weight]["score_var"], var, rtol=1e-12)
    assert result.n_items == [2, 2]


def test_pointwise_bounds_are_wald_on_the_summed_variance():
    """The robust variance with z (reda's bounds), asked for by name."""
    a, b = _fit(A), _fit(B)
    result = _quietly(a, b, alpha_ci=0.1)
    q = [2, 5, 9]

    def var_at(model):
        idx = np.searchsorted(model.x, q, side="right") - 1
        return np.where(idx < 0, 0.0, model.var[np.maximum(idx, 0)])

    # b has no event before 3: its variance at 2 is 0.
    var = var_at(a) + var_at(b)
    centre = a.mcf(q) - b.mcf(q)
    z = 1.6448536269514722
    robust = dict(variance="robust")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert_allclose(
            result.diff_cb(q, **robust),
            np.column_stack(
                [centre - z * np.sqrt(var), centre + z * np.sqrt(var)]
            ),
        )
        assert_allclose(
            result.diff_cb(q, "upper", **robust),
            centre + 1.2815515655446004 * np.sqrt(var),
        )
        assert_allclose(
            result.diff_cb(q, "lower", alpha_ci=0.1, **robust),
            centre - 1.2815515655446004 * np.sqrt(var),
        )
    assert result.diff_cb(5.0).shape == (2,)
    assert result.diff(5.0).shape == ()


def test_round_trip_through_strict_json():
    result = mcf_diff(_fit(A), _fit(B), test_variance="poisson")
    text = json.dumps(result.to_dict(), allow_nan=False)
    again = MCFDiffResult.from_dict(json.loads(text))
    assert_allclose(again.difference, result.difference)
    assert_allclose(again.var, result.var)
    assert again.tests == result.tests
    assert again.test_variance == "poisson"
    assert repr(again) == repr(result)


def test_repr_reads_plainly():
    text = repr(mcf_diff(_fit(A), _fit(B)))
    assert "Two-sample MCF comparison" in text
    assert "Constant weight" in text and "Linear weight" in text


def test_plot_draws_the_difference_and_its_band():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    out = mcf_diff(_fit(A), _fit(B)).plot(ax=ax)
    assert out is ax
    assert ax.get_ylabel().startswith("Difference in MCF")
    plt.close(fig)


def test_refusals_name_the_argument():
    a = _fit(A)
    with pytest.raises(TypeError, match="model_b"):
        mcf_diff(a, [1, 2, 3])
    with pytest.raises(ValueError, match="model_b.*NonParametricCounting.fit"):
        mcf_diff(a, NonParametricCounting.from_xrd([1.0], [3], [1]))
    with pytest.raises(ValueError, match="test_variance"):
        mcf_diff(a, a, test_variance="naive")
    with pytest.raises(ValueError, match="alpha_ci"):
        mcf_diff(a, a, alpha_ci=1.5)
    late = NonParametricCounting.fit([40, 50], i=[1, 1], c=[0, 1], tl=30)
    with pytest.raises(ValueError, match="never have items"):
        mcf_diff(a, late)


def test_size_under_the_null_with_frailty():
    """The chi-squared reference (``method="chi2"``, the published test;
    the default's size is in ``tests/calibration/test_coverage_mcf_diff.py``).
    Both groups from the same mixed Poisson process (an exponential
    frailty, coefficient of variation 1, so the Poisson variance is
    wrong), 20 items per group, 300 draws; the seed, the count and the
    bound were fixed before the result was seen.

    The robust tests come out somewhat liberal at this size: 26 and 25
    rejections of 300 (8.7% and 8.3%), at the edge of the bound. That is
    the method's, not the code's (the numbers match ``reda`` to rounding):
    the robust variance has no small-sample correction. A separate run of
    1000 draws gave 8.0% and 7.1% with 20 items per group and 5.0% and
    5.1% with 80. The Poisson test rejects 113 times (38%)."""
    rng = np.random.default_rng(235)
    reps = 300
    rejections = {"constant": 0, "linear": 0}
    poisson_rejections = 0
    for _ in range(reps):
        groups = []
        for items in (20, 20):
            x, i, c = [], [], []
            for item in range(items):
                rate = 0.5 * rng.gamma(1.0, 1.0)
                end = rng.uniform(5, 10)
                times = np.cumsum(rng.exponential(1, size=60)) / rate
                times = times[times < end]
                x += times.tolist() + [end]
                i += [item] * (times.size + 1)
                c += [0] * times.size + [1]
            groups.append(NonParametricCounting.fit(x, i=i, c=c))
        result = mcf_diff(*groups, method="chi2")
        for w in rejections:
            rejections[w] += result.tests[w]["p_value"] < 0.05
        poisson_rejections += (
            mcf_diff(*groups, test_variance="poisson").p_value < 0.05
        )
    for w, count in rejections.items():
        # 300 draws: a binomial(300, 0.05) count is in [6, 26] with
        # probability above 0.99.
        assert 6 <= count <= 26, (w, count)
    # With the frailty the Poisson variance is too small, so its test
    # rejects too often.
    assert poisson_rejections > max(rejections.values())


# -- the permutation and t references ---------------------------------------


def _groups(rng, sizes, ends=None):
    """Groups of items, each a Poisson process at rate 0.4 times a gamma
    frailty of variance 1, watched to ``ends`` (10 by default)."""
    out = []
    for k, size in enumerate(sizes):
        x, i, c = [], [], []
        for item in range(size):
            end = 10.0 if ends is None else ends[k][item]
            n = rng.poisson(0.4 * rng.gamma(1.0, 1.0) * end)
            times = np.sort(rng.uniform(0, end, n))
            x += times.tolist() + [end]
            i += [item] * (n + 1)
            c += [0] * n + [1]
        out.append(dict(x=x, i=i, c=c))
    return out


def _items(d):
    """The items of a group's data, each its rows."""
    ids = np.array(d["i"])
    return [
        {k: np.array(d[k])[ids == item].tolist() for k in ("x", "c")}
        for item in np.unique(ids)
    ]


def _joined(items):
    x, i, c = [], [], []
    for k, item in enumerate(items):
        x += item["x"]
        i += [k] * len(item["x"])
        c += item["c"]
    return dict(x=x, i=i, c=c)


def _quietly(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mcf_diff(*args, **kwargs)


@pytest.mark.parametrize("weight", ["constant", "linear"])
def test_the_jackknife_variance_leaves_each_item_out(weight):
    """Each group's part of the score, ``sum w dL``, refitted without
    each of its items in turn, the weights held (and a time at which the
    item left out was the group's only one at risk keeps the group's
    increment): the variance is ``(n - 1) / n`` times the sum of squares
    of those parts about their mean. Unequal watch, so that it is not a
    multiple of the robust one."""
    rng = np.random.default_rng(1226)
    ends = [rng.uniform(5, 10, 5), np.full(6, 10.0)]
    a, b = _groups(rng, (5, 6), ends)
    result = _quietly(_fit(a), _fit(b), method="t")
    grid = np.union1d(_fit(a).x, _fit(b).x)

    def at_risk_and_counts(d):
        r, n = np.zeros(grid.size), np.zeros(grid.size)
        for item in _items(d):
            r += grid <= max(item["x"])
            for t, c in zip(item["x"], item["c"]):
                n[np.searchsorted(grid, t)] += c == 0
        return r, n

    r_a, _ = at_risk_and_counts(a)
    r_b, _ = at_risk_and_counts(b)
    keep = (r_a > 0) & (r_b > 0)
    w = np.where(keep, r_a * r_b / np.where(keep, r_a + r_b, 1), 0.0)
    if weight == "linear":
        tau = grid[keep].max()
        w = w * (tau - grid) / tau
    total = 0.0
    for d in (a, b):
        items = _items(d)
        r_all, n_all = at_risk_and_counts(d)
        whole = np.where(r_all > 0, n_all / np.where(r_all > 0, r_all, 1), 0)
        parts = []
        for k in range(len(items)):
            r, n = at_risk_and_counts(_joined(items[:k] + items[k + 1 :]))
            left = np.where(r > 0, n / np.where(r > 0, r, 1), whole)
            parts.append(np.sum(w * left))
        parts = np.array(parts)
        total += (
            (len(items) - 1) / len(items) * np.sum((parts - parts.mean()) ** 2)
        )
    assert_allclose(result.tests[weight]["score_var"], total, rtol=1e-12)


def test_with_equal_watch_the_jackknife_is_n_over_n_minus_1_times_robust():
    rng = np.random.default_rng(1227)
    a, b = _groups(rng, (4, 7))
    robust = _quietly(_fit(a), _fit(b), method="chi2")
    t = _quietly(_fit(a), _fit(b), method="t")
    # Group b against an identical copy of itself: the score's variance
    # is twice b's part, robust or jackknife, at the weight 7 * 7 / 14;
    # against a, at 4 * 7 / 11. Every item is at risk to the end, so each
    # weight is the same at every time, and b's part goes with its square.
    b_robust = _quietly(_fit(b), _fit(b), method="chi2")
    b_jack = _quietly(_fit(b), _fit(b), method="t")
    scale = (28 / 11 / 3.5) ** 2
    for weight in ("constant", "linear"):
        assert t.tests[weight]["score"] == pytest.approx(
            robust.tests[weight]["score"], rel=1e-12
        )
        assert b_jack.tests[weight]["score_var"] == pytest.approx(
            b_robust.tests[weight]["score_var"] * 7 / 6, rel=1e-12
        )
        part_b = b_robust.tests[weight]["score_var"] / 2 * scale
        part_a = robust.tests[weight]["score_var"] - part_b
        assert t.tests[weight]["score_var"] == pytest.approx(
            part_a * 4 / 3 + part_b * 7 / 6, rel=1e-12
        )


def test_the_t_reference_is_welch_s_t_on_the_items_counts():
    """Every item watched to 10 and the constant weight: the score is the
    weight times the difference of the groups' mean counts, the jackknife
    variance that of Welch's t, and the degrees of freedom Welch's."""
    rng = np.random.default_rng(1228)
    a, b = _groups(rng, (4, 6))
    result = _quietly(_fit(a), _fit(b), method="t")
    counts = [
        [sum(c == 0 for c in item["c"]) for item in _items(d)] for d in (a, b)
    ]
    welch = ttest_ind(counts[0], counts[1], equal_var=False)
    test = result.tests["constant"]
    assert test["reference"] == "t"
    assert np.sqrt(test["statistic"]) == pytest.approx(abs(welch.statistic))
    assert test["p_value"] == pytest.approx(welch.pvalue, rel=1e-10)
    assert test["df"] == pytest.approx(welch.df, rel=1e-10)


def test_the_permutation_p_value_counts_every_arrangement():
    """4 items against 4: all 70 arrangements of the labels, each refitted
    and its studentised score compared with the observed one."""
    rng = np.random.default_rng(1229)
    a, b = _groups(rng, (4, 4))
    result = _quietly(_fit(a), _fit(b))
    items = _items(a) + _items(b)
    statistics = []
    # (the first arrangement, 0 to 3 in group a, is the observed one)
    for chosen in combinations(range(8), 4):
        rest = [k for k in range(8) if k not in chosen]
        got = _quietly(
            _fit(_joined([items[k] for k in chosen])),
            _fit(_joined([items[k] for k in rest])),
            method="t",
        )
        statistics.append({w: got.tests[w]["statistic"] for w in got.tests})
    for w in ("constant", "linear"):
        seen = statistics[0][w]
        count = sum(row[w] >= seen * (1 - 1e-9) for row in statistics)
        test = result.tests[w]
        assert test["reference"] == "permutation"
        assert test["exact"] and test["arrangements"] == 70
        assert test["p_value"] == pytest.approx(count / 70)
    assert result.method == "permutation"
    assert "permutation, all 70 arrangements" in repr(result)


def test_too_few_arrangements_give_the_t_reference_saying_so():
    """3 items against 3: 20 splits, none below 0.1. The t reference
    answers (it holds its level too), and the result, not a warning, says
    why, unless the caller wrote method='permutation'."""
    rng = np.random.default_rng(1230)
    a, b = _groups(rng, (3, 3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = mcf_diff(_fit(a), _fit(b), random_state=1)
    t = _quietly(_fit(a), _fit(b), method="t")
    for w in ("constant", "linear"):
        test = result.tests[w]
        assert test["reference"] == "t" and test["arrangements"] == 20
        assert test["smallest"] == pytest.approx(0.1)
        assert test["p_value"] == t.tests[w]["p_value"]
    assert "the 20 splits cannot give one below 0.1" in repr(result)
    # asked for by name, the permutation test it does not get is warned of
    with pytest.warns(UserWarning, match="leave method out"):
        asked = mcf_diff(_fit(a), _fit(b), method="permutation")
    assert asked.tests == result.tests
    # too few random ones, the caller's choice, are warned of
    rng = np.random.default_rng(1232)
    a, b = _groups(rng, (9, 9))
    with pytest.warns(UserWarning, match="give n_perm of at least 20"):
        mcf_diff(_fit(a), _fit(b), n_perm=10, random_state=1)
    # at a level the arrangements can reach, they are used
    loose = _quietly(_fit(a), _fit(b), alpha_ci=0.2)
    assert loose.tests["constant"]["reference"] == "permutation"


def test_random_arrangements_are_seeded_and_counted_with_the_observed():
    rng = np.random.default_rng(1231)
    a, b = _groups(rng, (9, 9))
    one = mcf_diff(_fit(a), _fit(b), n_perm=199, random_state=5)
    two = mcf_diff(_fit(a), _fit(b), n_perm=199, random_state=5)
    assert one.tests == two.tests
    test = one.tests["constant"]
    assert not test["exact"] and test["arrangements"] == 199
    hits = test["p_value"] * 200
    assert hits == pytest.approx(round(hits)) and hits >= 1


def test_the_references_refuse_what_they_cannot_do():
    a, b = _fit(A), _fit(B)
    with pytest.raises(ValueError, match="method"):
        mcf_diff(a, b, method="exact")
    with pytest.raises(ValueError, match="test_variance='robust'"):
        mcf_diff(a, b, test_variance="poisson", method="t")
    with pytest.raises(ValueError, match="n_perm"):
        mcf_diff(a, b, n_perm=0)
    # the Poisson variance's test is chi-squared, by default
    assert mcf_diff(a, b, test_variance="poisson").method == "chi2"


def test_a_result_saved_before_the_references_reads_as_chi_squared():
    d = _quietly(_fit(A), _fit(B), method="chi2").to_dict()
    del d["method"]
    assert MCFDiffResult.from_dict(d).method == "chi2"


def test_the_chi_squared_warning_names_the_permutation_test():
    with pytest.warns(UserWarning, match="method='permutation'"):
        mcf_diff(_fit(A), _fit(B), method="chi2")


def test_default_bounds_are_jackknife_with_satterthwaite_s_t():
    """Each group's jackknife variance of its MCF, summed, with Student's t
    on Satterthwaite's degrees of freedom, each group's on its items less
    one; the robust variance with z by name."""
    from scipy.stats import t as student

    rng = np.random.default_rng(1234)
    a, b = _groups(rng, (4, 7))
    ma, mb = _fit(a), _fit(b)
    result = mcf_diff(ma, mb, random_state=1)
    q = 5.0

    def at(model, values):
        k = np.searchsorted(model.x, q, side="right") - 1
        return 0.0 if k < 0 else float(np.asarray(values)[k])

    va, vb = at(ma, ma.var_jackknife), at(mb, mb.var_jackknife)
    df = (va + vb) ** 2 / (va**2 / 3 + vb**2 / 6)
    centre = ma.mcf([q])[0] - mb.mcf([q])[0]
    half = student.ppf(0.975, df) * np.sqrt(va + vb)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = result.diff_cb([q])
    assert_allclose(got[0], [centre - half, centre + half], rtol=1e-12)
    assert "jackknife" in repr(result)
    # a result saved before 0.36 has the robust bounds only
    d = result.to_dict()
    del d["var_jackknife"], d["df"]
    old = MCFDiffResult.from_dict(d)
    assert_allclose(
        _quietly_cb(old, [q]), _quietly_cb(result, [q], variance="robust")
    )
    with pytest.raises(ValueError, match="variance='robust'"):
        old.diff_cb([q], variance="jackknife")


def _quietly_cb(result, x, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return result.diff_cb(x, **kwargs)


def _stretch(seed, n, k):
    rng = np.random.default_rng(seed)
    x, i, c = [], [], []
    for item in range(n):
        end = 50.0 if item < k else 10.0
        events = np.sort(rng.uniform(0, end, rng.poisson(0.4 * end)))
        x += [*events, end]
        i += [item] * (events.size + 1)
        c += [0] * events.size + [1]
    return NonParametricCounting.fit(x, i=i, c=c)


def test_diff_cb_takes_each_group_s_count_and_ends_with_one_item():
    """The default's t combines each group's count at the age (its
    ``df_jackknife``, under ``n - 1`` over a stretch watched by a few),
    not its items less one; and from the first age at which either group
    is down to one item at an event its bounds are NaN, with a warning,
    the robust ones kept with one of their own."""
    a, b = _stretch(1250, 10, 3), _stretch(1251, 10, 2)
    result = _quietly(a, b, method="t")
    assert result.lone_from is None
    t = 30.0

    def at(m, values):
        return float(values[np.searchsorted(m.x, t, side="right") - 1])

    parts = [at(m, m.var_jackknife) for m in (a, b)]
    counts = [at(m, m.df_jackknife) for m in (a, b)]
    assert max(counts) < 9
    want = sum(parts) ** 2 / sum(p**2 / k for p, k in zip(parts, counts))
    j = np.searchsorted(result.x, t, side="right") - 1
    assert result.df[j] == pytest.approx(want, rel=1e-12)
    c = _stretch(1252, 10, 1)
    result = _quietly(a, c, method="t")
    assert result.lone_from == c.lone_from
    with pytest.warns(UserWarning, match="one item alone"):
        bounds = result.diff_cb([5.0, t])
    assert np.isfinite(bounds[0]).all() == (result.lone_from > 5.0)
    assert np.isnan(bounds[1]).all()
    with pytest.warns(UserWarning, match="too narrow"):
        assert np.isfinite(result.diff_cb([t], variance="robust")).all()
    # kept by to_dict
    again = type(result).from_dict(result.to_dict())
    assert again.lone_from == result.lone_from
