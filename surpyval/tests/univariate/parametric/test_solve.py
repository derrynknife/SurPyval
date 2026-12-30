"""``fit(..., solve=True)``: the best answer worked out and not searched for
(``docs/proofs/solved_many_peaks.rst``)."""

import json
import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric import _existence, _solve, optimised_fit
from surpyval.univariate.parametric._existence import curve_check
from surpyval.univariate.parametric.fitters import _one_curve
from surpyval.univariate.parametric.fitters import solved_peaks as peaks
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.utils.no_maximum import NoFiniteMaximumError

from ._limit_samples import SAMPLES
from .test_curve_count import SHOULDER

pytestmark = pytest.mark.filterwarnings("ignore")

INF = np.inf
FAMILIES = (surv.Weibull, surv.Gumbel, surv.GumbelLEV)

#: Three peaks (``proofs/counting_peaks``, Theorem 7)
THREE = [
    *((0, 5, 0, 600, 2), (0, 10, 0, 30, 20), (0, 10, 0, 600, 4)),
    *((0, 150, 0, 600, 60), (5, 250, 0, 600, 12), (5, 250, 2, INF, 7)),
    *((5, INF, 2, INF, 65), (10, INF, 2, INF, 30)),
]
#: Late entries, windows that end, a unit found failed and one still running
MIXED = {
    "x": [3, 4, 5, 7],
    "c": [0, -1, 1, 0],
    "tl": [0, 1, 2, 3],
    "tr": [9, 10, INF, 20],
}
#: The best shape is near 400, and the ceilings are needed far beyond it
STEEP = [
    (7.654685192912538, 11.960445613925842, 0, 14.804369147005755, 3),
    (11.990337147033586, 11.990337147033586, 0, 20.289886046119804, 2),
    (6.876165492139227, 26.15882220579433, 0, 26.15882220579433, 5),
]


def of_rows(rows):
    return dict(zip(("xl", "xr", "tl", "tr", "n"), np.array(rows, float).T))


def by_chance(seed):
    """A few rows of any kind in any windows."""
    rng = np.random.default_rng(seed)
    many = int(rng.integers(3, 12))
    ages = 10 * rng.weibull(rng.choice([0.7, 1.5, 4.0]), many) + 0.01
    early, late = rng.random(many) < 0.5, rng.random(many) < 0.5
    tl = np.where(early, ages * rng.uniform(0, 0.9, many), 0.0)
    tr = np.where(late, ages * rng.uniform(1.05, 3, many), INF)
    kind = rng.integers(0, 4, many)
    low = np.where(kind == 1, np.maximum(0.7 * ages, tl), ages)
    low = np.where(kind == 3, tl, low)
    high = np.where(kind == 1, np.minimum(1.5 * ages, tr), ages)
    high = np.where(kind == 2, INF, high)
    n = rng.integers(1, 5, many)
    return {"xl": low, "xr": high, "tl": tl, "tr": tr, "n": n}


def test_three_peaks_are_solved_for():
    model = surv.Weibull.fit(**of_rows(THREE), solve=True)
    assert model.optimizer == DIRECT
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert model.params == pytest.approx([36.2331579, 0.90575284], rel=1e-7)
    optima = model.solution.optima
    assert len(optima) == 3 and optima[0].below_best == 0
    assert optima[1].params == pytest.approx([679.47, 0.12885], rel=1e-3)
    searched = surv.Weibull.fit(**of_rows(THREE))
    assert model.neg_ll() == pytest.approx(searched.neg_ll(), abs=1e-6)
    assert model.covariance() == pytest.approx(searched.covariance(), rel=1e-4)


@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
def test_it_is_the_fit_of_a_search_with_its_covariance(dist):
    solved, searched = dist.fit(**MIXED, solve=True), dist.fit(**MIXED)
    assert solved.optimizer == DIRECT and solved.maximum == "verified"
    assert solved.params == pytest.approx(searched.params, rel=1e-4)
    assert solved.covariance() == pytest.approx(
        searched.covariance(), rel=1e-3
    )
    assert solved.neg_ll() <= searched.neg_ll() + solved.maximum_gap
    if dist is surv.Weibull:
        assert solved.cb([4.0], method="lr") == pytest.approx(
            searched.cb([4.0], method="lr"), rel=1e-4
        )
    assert solved.res.success and solved.res.x.shape == (2,)


def test_a_steep_one_is_proven_that_a_search_leaves_open():
    data = of_rows(STEEP)
    searched = surv.Weibull.fit(**data)
    assert searched.maximum == "not proven"
    model = surv.Weibull.fit(**data, solve=True)
    assert model.maximum == "verified"
    assert model.params == pytest.approx([11.969275, 396.90871], rel=1e-6)
    # (and asked for a proof, the searched one has it by the same way)
    check = curve_check(searched)
    assert check.status == "proven" and check.gap <= 1e-6


def seven_scales():
    """Seven peaks, the best at a shape of 28 million
    (``proofs/counting_peaks``, Theorem 8)."""
    rows = [(0, 1, 0, INF, 8100), (1, INF, 0, INF, 900)]
    for j in range(1, 8):
        size = 20.0**-j
        a, b = np.exp(-size), np.exp(9 * size)
        rows += [(a, 1, a, b, 10), (1, b, a, b, 10)]
    return of_rows(rows)


def test_the_likelihood_ratio_bound_starts_from_the_best_peak():
    # The region about the best of seven peaks, read off the curve: from
    # 10,194,622 to 78,692,967. (The search's own fit is 3e-5 of the shape
    # away, and its lower bound stops at 27 million and says so.)
    model = surv.Weibull.fit(**seven_scales(), solve=True)
    low, high = model.param_cb("beta", method="lr")
    assert low == pytest.approx(10194622.0, rel=2e-4)
    assert high == pytest.approx(78692967.0, rel=2e-4)


def test_seven_scales_are_proven():
    # (How near the search comes hangs on the processor: within the digits
    # that its own proof asks for, or 2e-6 of the log-likelihood off)
    model = surv.Weibull.fit(**seven_scales(), solve=True)
    assert model.maximum == "verified"
    assert model.params[1] == pytest.approx(28160013.0, rel=1e-6)
    assert len(model.solution.optima) == 7


def test_peaks_of_the_same_height_are_all_given():
    # (a weight that makes the two highest of the three peaks level)
    data, w = of_rows(THREE), np.ones(8)
    w[5] = 0.919204952881058
    found = peaks.solve(surv.Weibull, surv.SurpyvalData(**data, w=w))
    assert found.ended and len(found.best) == 2
    assert all(one.one for one in found.best)
    model = surv.Weibull.fit(**data, w=w, solve=True)
    first, second, third = model.solution.optima
    assert first.below_best == 0 and second.below_best < 1e-9
    assert third.below_best > 1
    assert sorted([first.params[0], second.params[0]]) == pytest.approx(
        [36.16887, 1145.03272], rel=1e-6
    )


@pytest.mark.parametrize("seed", range(12))
def test_no_search_is_higher(seed):
    dist = FAMILIES[seed % 3]
    data = by_chance(seed)
    try:
        model = dist.fit(**data, solve=True)
    except NoFiniteMaximumError:
        with pytest.raises(NoFiniteMaximumError):
            dist.fit(**data)
        return
    searched = dist.fit(**data)
    assert model.neg_ll() <= searched.neg_ll() + 2e-5
    if model.maximum == "verified":
        assert model.neg_ll() <= searched.neg_ll() + 1e-6
        assert searched.maximum not in ("no finite maximum", "local maximum")


@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
def test_no_value_is_above_a_ceiling(dist):
    # The two bounds that only this method uses, on pieces of any length
    rng = np.random.default_rng(7)
    looked = 0
    for seed in range(40):
        try:
            data = surv.SurpyvalData(**by_chance(seed))
        except ValueError:
            continue
        curve = peaks.solvable(dist, data)
        limit = None if curve is None else peaks._the_limit(dist, data)
        if limit is None:
            continue
        work = peaks._Work(len(curve.n), INF)
        pieces = peaks._Pieces(peaks._Sides(curve), limit, work)
        lo = np.exp(rng.uniform(-3, 5, 12))
        hi = lo * np.exp(rng.exponential(0.1, 12))
        with np.errstate(all="ignore"):
            top = pieces.over(lo, hi, -INF)
            for part in np.linspace(0, 1, 5):
                b = lo + part * (hi - lo)
                value = _one_curve.follow(curve, b).value
                size = 1e-9 * (1 + np.abs(value))
                assert np.all(value <= top + size)
        looked += int(np.sum(np.isfinite(top)))
    assert looked > 100


def test_without_the_option_nothing_is_other():
    # (the curve that the option uses has a mark, that of a fit has none)
    data = surv.SurpyvalData(**of_rows(STEEP))
    assert not _one_curve.curve_of(surv.Weibull, data).by_rows
    assert peaks.solvable(surv.Weibull, data).by_rows
    for given in (MIXED, {"x": [1, 2, 4], "c": [0, 0, 1]}):
        one = surv.Weibull.fit(**given)
        other = surv.Weibull.fit(**given, solve=False)
        assert np.array_equal(one.params, other.params)
        assert one.optimizer == other.optimizer
        assert one.neg_ll() == other.neg_ll()


@pytest.mark.parametrize(
    "dist, given",
    [
        (surv.Weibull, {}),
        (surv.Gamma, {}),
        (surv.Normal, {"tr": 9}),
        (surv.Exponential, {}),
        (surv.Weibull, {"how": "MPS"}),
        (surv.Weibull, {"how": "MOM"}),
        (surv.Weibull, {"how": "MPP"}),
    ],
    ids=lambda v: v if isinstance(v, dict) else v.name,
)
def test_one_solved_anyway_is_the_same(dist, given):
    x = [1, 2.5, 3, 4]
    one, other = dist.fit(x, **given), dist.fit(x, solve=True, **given)
    assert np.array_equal(one.params, other.params)
    assert one.optimizer == other.optimizer


@pytest.mark.parametrize(
    "dist, given",
    [
        (surv.Gamma, {"tr": 9}),
        (surv.BirnbaumSaunders, {}),
        (surv.LogNormal, {"offset": True}),
        (surv.Weibull, {"offset": True, "tr": 9}),
        (surv.Weibull, {"lfp": True, "c": [0, 0, 1, 1]}),
        (surv.Weibull, {"fixed": {"beta": 2}, "tr": 9}),
        (surv.Weibull, {"how": "MSE"}),
        (surv.Weibull, {"how": "MPP", "offset": True}),
        (surv.Weibull, {"hr": 2.0, "tr": 9}),
    ],
    ids=str,
)
def test_what_only_a_search_finds_is_refused(dist, given):
    with pytest.raises(ValueError, match="no solved method.*Leave `solve`"):
        dist.fit([1, 2.5, 3, 4], solve=True, **given)


def test_data_with_no_best_answer_are_refused_as_ever():
    data = {"x": [1, 2, 3, 4], "c": [-1, -1, 1, -1]}
    with pytest.raises(NoFiniteMaximumError):
        surv.Weibull.fit(**data, solve=True)


#: Samples with nothing above the best limit: failures that gather at one age,
#: a density that falls or rises as a power of the age (a shape next to 0, or
#: a scale without end), and one that is level inside the windows
NOTHING_ABOVE = [
    *((surv.Weibull, 23), (surv.Weibull, 92), (surv.Weibull, 123)),
    *((surv.Gumbel, 3), (surv.Gumbel, 8), (surv.Gumbel, 27)),
    *((surv.GumbelLEV, 3), (surv.GumbelLEV, 6), (surv.GumbelLEV, 37)),
]


def is_that_of_a_search(dist, data):
    """That the fit with the option is the one without, with one sentence
    more, or is refused as that is."""
    found = peaks.solve(dist, data)
    assert not found.exists and found.best == []
    assert found.gap <= 1e-6 or not found.ended
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            plain = dist.fit(data)
        except NoFiniteMaximumError as error:
            with pytest.raises(NoFiniteMaximumError) as refused:
                dist.fit(data, solve=True)
            assert str(refused.value) == str(error)
            return
    with warnings.catch_warnings(record=True) as also:
        warnings.simplefilter("always")
        model = dist.fit(data, solve=True)
    assert np.array_equal(model.params, plain.params)
    assert np.all(np.isfinite(model.params))
    assert (model.maximum, model.maximum_gap, model.optimizer) == (
        *(plain.maximum, plain.maximum_gap, plain.optimizer),
    )
    assert model.neg_ll() == plain.neg_ll() < INF
    *before, last = [str(one.message) for one in also]
    assert before == [str(one.message) for one in said]
    assert "above the best law that" in last


def with_weights(given, weighted):
    """The counts as sampling weights, where ``weighted``."""
    return {**given, "w": 0.7 * given["n"], "n": None} if weighted else given


@pytest.mark.filterwarnings("default")
@pytest.mark.parametrize("weighted", [False, True], ids=["counts", "weights"])
@pytest.mark.parametrize("dist, seed", NOTHING_ABOVE, ids=str)
def test_where_nothing_is_above_a_limit_it_is_the_fit_of_a_search(
    dist, seed, weighted
):
    given = with_weights(by_chance(seed), weighted)
    is_that_of_a_search(dist, surv.SurpyvalData(**given))


@pytest.mark.filterwarnings("default")
@pytest.mark.parametrize("dist", FAMILIES, ids=lambda dist: dist.name)
@pytest.mark.parametrize("which", range(len(SAMPLES)))
def test_a_limit_at_a_shape_of_0_is_the_fit_of_a_search(which, dist):
    given = of_rows(SAMPLES[which])
    if dist is not surv.Weibull:
        # (the same likelihood, on the log of the age or on minus that)
        with np.errstate(divide="ignore"):
            logs = {k: np.log(given[k]) for k in ("xl", "xr", "tl", "tr")}
        given.update(logs)
    if dist is surv.GumbelLEV:
        given.update(xl=-logs["xr"], xr=-logs["xl"])
        given.update(tl=-logs["tr"], tr=-logs["tl"])
    # (every other one by weights)
    given = with_weights(given, which % 2 == 1)
    is_that_of_a_search(dist, surv.SurpyvalData(**given))


@pytest.mark.filterwarnings("default")
def test_at_the_limit_of_its_work_it_says_how_far_it_came(monkeypatch):
    real = peaks.solve
    monkeypatch.setattr(
        peaks, "solve", lambda dist, data: real(dist, data, most=3000.0)
    )
    # A search with a proof would count for more, and on some processors it
    # comes near enough to have one
    the_higher = _solve._the_higher

    def without_its_proof(results, plain):
        def searched():
            model = plain()
            model.maximum = "unverified"
            return model

        return the_higher(results, searched)

    monkeypatch.setattr(_solve, "_the_higher", without_its_proof)
    with pytest.warns(UserWarning, match="not proven to be the best of all"):
        model = surv.Weibull.fit(**seven_scales(), solve=True)
    assert model.maximum == "not proven" and model.maximum_gap is None
    assert model.optimizer == DIRECT
    assert model.params[1] == pytest.approx(28160013.0, rel=1e-5)


def test_stopped_early_it_is_never_worse_than_a_search(monkeypatch):
    # (the search has a proof here, which counts for more)
    real = peaks.solve
    monkeypatch.setattr(
        peaks, "solve", lambda dist, data: real(dist, data, most=3000.0)
    )
    searched = surv.Weibull.fit(**of_rows(THREE))
    model = surv.Weibull.fit(**of_rows(THREE), solve=True)
    assert searched.maximum == model.maximum == "verified"
    assert model.optimizer == searched.optimizer


def test_a_window_end_far_beyond_every_age_is_solved():
    # (the ages were measured from the middle between them and such an end,
    # lost their digits beside 1e17, and the fit was refused before #2515)
    near = surv.Gumbel.fit([3, 4, 5], solve=True)
    for end in (1e6, 1e13, 1e17):
        far = surv.Gumbel.fit([3, 4, 5], tr=end, solve=True)
        assert far.params == pytest.approx(near.params, rel=1e-6)
    # ages that are themselves lost beside another are refused
    with pytest.raises(ValueError, match="cannot tell some of the ages"):
        surv.Gumbel.fit([1e-9, 3e-9, 2e3], tr=1e7, solve=True)
    on_the_log = surv.Weibull.fit([3, 4, 5], tr=1e17, solve=True)
    assert on_the_log.maximum == "verified"


@pytest.mark.parametrize("seed", range(3000, 3030))
def test_the_method_ends_on_a_few_rows(seed):
    dist = FAMILIES[seed % 3]
    try:
        data = surv.SurpyvalData(**by_chance(seed))
        dist.fit(data)
    except ValueError:
        return
    found = peaks.solve(dist, data)
    assert found.ended and found.gap < 1e-6 or not found.exists
    assert found.ended, found.why


def test_where_rounding_hides_the_rest_it_is_not_proven():
    data = {**MIXED, "n": [10**9, 3, 10**7, 5]}
    model = surv.GumbelLEV.fit(**data, solve=True)
    assert model.maximum == "not proven" and model.maximum_gap is None
    searched = surv.GumbelLEV.fit(**data)
    # (the log-likelihood is 2e9: its last digit is 2e-7)
    assert model.neg_ll() <= searched.neg_ll() + 1e-5


def test_sampling_weights_have_their_robust_errors():
    w = [1.0, 2.0, 0.5, 3.0]
    solved = surv.Weibull.fit(**MIXED, w=w, solve=True)
    searched = surv.Weibull.fit(**MIXED, w=w)
    assert solved.maximum == "verified"
    assert solved.params == pytest.approx(searched.params, rel=1e-5)
    assert solved.standard_errors() == pytest.approx(
        searched.standard_errors(), rel=1e-4
    )


def test_equal_rows_are_looked_at_once():
    data = of_rows(THREE)
    apart = {k: np.repeat(v, data["n"].astype(int)) for k, v in data.items()}
    apart["n"] = np.ones(len(apart["n"]))
    dist = surv.Weibull
    one, other = (
        peaks.solve(dist, surv.SurpyvalData(**some)) for some in (data, apart)
    )
    assert one.looks == other.looks and one.work == other.work
    assert one.best[0].b == pytest.approx(other.best[0].b, rel=1e-9)


def test_a_saved_model_keeps_what_it_said():
    model = surv.Weibull.fit(**of_rows(THREE), solve=True)
    again = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap
    assert again.optimizer == DIRECT
    assert len(again.solution.optima) == 3


def test_the_words_give_no_less_than_the_gap():
    assert _solve._up(2.211e-5) == "2.3e-05" and _solve._up(0.0) == "0"


def test_a_fit_at_a_lower_place_is_told_of_the_best():
    model = surv.Weibull.fit(**of_rows(STEEP))
    model.params = np.array([11.969275, 390.0])
    check = _existence._solved_check(model, "", -float(model.neg_ll()) - 1e-3)
    assert check.status == "beaten"
    # (one short of it by less than a search leaves is at it)
    check = _existence._solved_check(model, "", -float(model.neg_ll()) - 1e-10)
    assert check.status == "proven"


def test_a_function_of_ones_own_is_named_and_not_the_ages(monkeypatch):
    own = surv.Weibull.log_df
    monkeypatch.setattr(
        surv.Weibull, "log_df", lambda x, *params: 1.05 * own(x, *params)
    )
    data = {"x": [4, 7, 9, 12, 15], "c": [0, -1, 0, 1, 0], "tr": 20}
    with pytest.raises(ValueError, match="one of its functions .* replaced"):
        surv.Weibull.fit(**data, solve=True)


def test_a_solved_fit_counts_its_peaks():
    # The fit's own look misses the second, 1.37 lower (test_curve_count)
    with pytest.warns(UserWarning, match="nearly as well") as said:
        model = surv.Weibull.fit(**SHOULDER, solve=True)
    # (warned of once, by the fit and not by the count)
    assert len(said) == 1 and "beta = 0.2849" in str(said[0].message)
    assert model.maximum == "verified"
    (other,) = model.other_peaks
    np.testing.assert_allclose(other.params, [31.442, 0.28492], rtol=1e-4)
    assert "exactly 2, proven" in str(model.solution)
    table = model.solution.compare()
    assert table.shape[1] == 2
    share = table.loc["relative_likelihood"].astype(float)
    assert share.iloc[1] == pytest.approx(np.exp(-other.below))


def test_a_solved_fit_lists_four_that_are_as_good():
    # Failures seen because they failed in a window, each group looked at
    # once: four Weibulls give both of the shares seen, 49 of 130 and 1 of 23
    x = [[0, 0.485], [0.485, 1.6], [0.404, 0.424], [0.424, 0.923]]
    n, tl, tr = [49, 81, 1, 22], [0, 0, 0.404, 0.404], [1.6, 1.6, 0.923, 0.923]
    with pytest.warns(UserWarning, match="4 sets of Weibull parameters"):
        model = surv.Weibull.fit(x=x, n=n, tl=tl, tr=tr, solve=True)
    peaks = sorted(
        [model.params, *(p.params for p in model.other_peaks)],
        key=lambda p: p[1],
    )
    np.testing.assert_allclose(
        [p[1] for p in peaks], [1.2022, 2.0315, 2.7609, 11.0038], atol=1e-4
    )
    for alpha, beta in peaks:
        looks = np.array([0.485, 1.6, 0.404, 0.424, 0.923])
        a, b, c, d, e = (looks / alpha) ** beta
        one, two = np.expm1(-a) / np.expm1(-b), np.expm1(c - d) / np.expm1(
            c - e
        )
        assert (one, two) == pytest.approx((49 / 130, 1 / 23), rel=1e-6)
    counted = model.solution.count_optima()
    assert (counted.number, counted.how) == (4, "exactly")


def test_a_fit_without_solve_does_not_count(monkeypatch):
    def refuse(model):
        raise AssertionError("counted")

    monkeypatch.setattr(optimised_fit, "count_at_once", refuse)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surv.Weibull.fit(**SHOULDER)
