"""A unit still running at ``x`` that is in the data only because it failed
by ``tr`` is known to have failed, in ``(x, tr]`` (docs/Conventions.rst).
The same data given with ``c = 1`` and ``tr``, or as that interval, give the
same answers: the likelihood, and whatever counts failures or asks when they
were."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import surpyval as sp
from surpyval import ItemLifetime, SurpyvalData
from surpyval.ml import SurvivalTree
from surpyval.multistate import ParametricMultiState, TransitionMatrix
from surpyval.multivariate import (
    Clayton,
    CopulaRegression,
    MultivariateSurpyvalData,
)
from surpyval.univariate.information_criteria import ic_sample_size
from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.rows_as_read import codes_as_read, rows_as_read
from surpyval.utils.warnings import ignoring_warnings

inf = np.inf


def _both(x, c, tr):
    """The data with units running until their window ends, and the same
    data with those units as intervals."""
    x, c, tr = np.asarray(x, float), np.asarray(c), np.asarray(tr, float)
    made = (c == 1) & np.isfinite(tr)
    pairs = np.column_stack([x, np.where(made, tr, x)])
    return (
        {"x": x, "c": c, "tr": tr},
        {"x": pairs, "c": np.where(made, 2, c), "tr": tr},
    )


#: The data of the issue
X = [2.0, 4, 5, 7, 3, 6, 8, 9]
C = [0, 0, 0, 0, 1, 1, 0, 1]
TR = [inf, 12, inf, 12, 12, 10, inf, 12]
RUNNING, RANGES = _both(X, C, TR)


def _regression():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(30, 1))
    life = np.maximum(8 * np.exp(-0.4 * Z[:, 0]) * rng.weibull(2, 30), 0.2)
    k = np.arange(30)
    c = np.where((k % 3 == 0) | (k % 7 == 1), 1, 0)
    x = np.where(c == 1, 0.7 * life, life).round(2)
    tr = np.where(k % 3 == 0, life + 3, np.where(k % 5 == 2, life + 5, inf))
    running, ranges = _both(x, c, tr.round(2))
    return {**running, "Z": Z}, {**ranges, "Z": Z}


def test_rows_as_read():
    t = np.array([[-inf, 9.0], [-inf, inf], [1.0, inf], [1.0, 9.0]])
    x, c = np.array([3.0, 4.0, 5.0, 6.0]), np.array([1, 1, -1, 0])
    lower, upper, codes = rows_as_read(x, c, t)
    assert codes.tolist() == [2, 1, 2, 0]
    assert lower.tolist() == [3.0, 4.0, 1.0, 6.0]
    assert upper.tolist() == [9.0, 4.0, 5.0, 6.0]
    data = sp.SurpyvalData(x, c, tl=t[:, 0], tr=t[:, 1])
    read = codes_as_read(data.c, data.t)
    np.testing.assert_array_equal(read == 2, data.mask_i)


def test_joint_rows_count_once():
    t = np.full((2, 2, 2), [-inf, inf])
    t[0, 1, 1] = 9.0
    assert ic_sample_size([[1, 1], [1, 1]], [3, 5], t=t) == 3.0


_FITS = {
    "Weibull": lambda d: sp.Weibull.fit(**d),
    "Gamma": lambda d: sp.Gamma.fit(**d),
    "Poisson": lambda d: sp.Poisson.fit(**d),
    "Weibull offset": lambda d: sp.Weibull.fit(**d, offset=True),
    "Weibull lfp": lambda d: sp.Weibull.fit(**d, lfp=True),
    "Mixture": lambda d: sp.MixtureModel.fit(**d, dist=sp.Weibull, m=2),
    "RoystonParmar": lambda d: sp.RoystonParmar.fit(**d, df=1),
}


@pytest.mark.parametrize("name", _FITS)
def test_issue_2441_criteria_of_a_life_distribution(name):
    a, b = _FITS[name](RUNNING), _FITS[name](RANGES)
    assert a.neg_ll() == pytest.approx(b.neg_ll(), abs=1e-6)
    assert a.bic() == pytest.approx(b.bic(), abs=1e-6)
    assert a.aic_c() == pytest.approx(b.aic_c(), abs=1e-6, nan_ok=True)
    if name != "Poisson":
        assert a.rmst()["tau"] == b.rmst()["tau"] == 12.0


def test_issue_2441_the_numbers_of_the_issue():
    model = sp.Weibull.fit(**RUNNING)
    assert model.neg_ll() == pytest.approx(14.110071, abs=1e-5)
    assert model.aic_c() == pytest.approx(34.620143, abs=1e-5)
    assert model.bic() == pytest.approx(32.379026, abs=1e-5)


@pytest.mark.parametrize(
    "name", ["WeibullPH", "WeibullAFT", "WeibullPO", "CoxPH"]
)
def test_issue_2441_criteria_of_a_regression(name):
    running, ranges = _regression()
    a = getattr(sp, name).fit(**running)
    b = getattr(sp, name).fit(**ranges)
    assert a.neg_ll() == pytest.approx(b.neg_ll(), abs=1e-5)
    assert a.bic() == pytest.approx(b.bic(), abs=1e-5)
    assert a.aic_c() == pytest.approx(b.aic_c(), abs=1e-5)


@pytest.mark.parametrize("all_running", [False, True])
def test_issue_2441_turnbull_bounds(all_running):
    running, ranges = RUNNING, RANGES
    if all_running:
        # (with no failure at a known age the variance was 0)
        running, ranges = _both([2.0, 3, 5], [1, 1, 1], [4.0, 6, 9])
    # (the three running units alone have no best curve)
    with fit_anyway():
        a, b = sp.Turnbull.fit(**running), sp.Turnbull.fit(**ranges)
    np.testing.assert_allclose(a.R, b.R, atol=1e-10)
    # (the last piece holds next to no unit: its variance is some 1e8)
    np.testing.assert_allclose(a.greenwood, b.greenwood, rtol=1e-6)
    at = [3.5, 5.5, 8.0]
    np.testing.assert_allclose(a.cb(at), b.cb(at))
    assert np.all(np.diff(a.cb([5.5])) > 0)


def test_issue_2441_the_offset_is_before_a_failure_known_by_its_window():
    # The unit running at 1 failed by 3, before the first failure at a known
    # age: an offset past 3 gives it no chance
    running, ranges = _both([5.0, 6, 8, 1], [0, 0, 0, 1], [inf, inf, inf, 3])
    a = sp.Weibull.fit(**running, offset=True)
    b = sp.Weibull.fit(**ranges, offset=True)
    assert a.bounds[0] == b.bounds[0] == (None, 3.0)
    assert a.maximum == b.maximum
    assert a.gamma < 3
    np.testing.assert_allclose(a.params, b.params, rtol=1e-6)


def test_issue_2441_proportional_hazards_check():
    running, ranges = _regression()
    tables = [
        sp.WeibullPH.fit(**d).diagnose().table for d in (running, ranges)
    ]
    for column in ("statistic", "p"):
        a, b = (t[column].astype(float).to_numpy() for t in tables)
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("kind", ["weibull", "exponential", "non-parametric"])
def test_issue_2441_survival_tree(kind):
    running, ranges = _regression()
    a, b = (SurvivalTree.fit(**d, kind=kind) for d in (running, ranges))
    at = [2.0, 5.0, 9.0]
    Z = running["Z"][:6]
    np.testing.assert_allclose(
        a.sf(at, Z, grid=True), b.sf(at, Z, grid=True), rtol=1e-5
    )
    assert a.describe() == b.describe()


def test_issue_2441_a_leaf_of_failures_has_failures():
    running, _ = _both([2.0, 3, 5, 6], [1] * 4, [4.0, 6, 9, 9])
    tree = SurvivalTree.fit(**running, Z=np.zeros((4, 1)))
    assert "never occurs" not in tree.describe()


def test_issue_2441_copula():
    # (the likelihood, too, gave such a value all the time past ``x``)
    rng = np.random.default_rng(2)
    life = rng.weibull(2, (40, 2)) * 8
    life[:, 1] = life.mean(axis=1)
    c, t = np.zeros((40, 2), int), np.full((40, 2, 2), [-inf, inf])
    x = life.copy()
    c[::3, 0] = 1
    c[3::6, 1] = 1
    made = c == 1
    x[made] *= 0.7
    t[..., 1][made] = life[made] + 2
    xr = np.where(made, t[..., 1], x)
    margins = [sp.Weibull, sp.Weibull]
    a = Clayton.fit(x, margins=margins, c=c, t=t)
    b = Clayton.fit(x, margins=margins, c=2 * c, t=t, xl=x, xr=xr)
    # (the margins are fitted to the data as given, each search to its own
    # stop, some 1e-7 apart in the parameters)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-6)
    assert a.neg_ll() == pytest.approx(b.neg_ll(), abs=1e-4)
    assert a.bic() == pytest.approx(b.bic(), abs=1e-4)
    data = MultivariateSurpyvalData(x, c=c, t=t)
    np.testing.assert_array_equal(data.c, c)
    np.testing.assert_array_equal(data.dimension(0)[1], 2 * c[:, 0])


def test_issue_2441_copula_regression():
    rng = np.random.default_rng(4)
    life = rng.weibull(2, (40, 2)) * 8
    life[:, 1] = life.mean(axis=1)
    c, t = np.zeros((40, 2), int), np.full((40, 2, 2), [-inf, inf])
    # Two pairs of which nothing but the windows says that either failed
    c[:2] = 1
    x = np.where(c == 1, 0.7 * life, life)
    t[:2, :, 1] = life[:2] + 2
    ranges = {"c": 2 * c, "xl": x, "xr": np.where(c == 1, t[..., 1], x)}
    how = {"copula": Clayton, "margins": [sp.WeibullPH] * 2, "t": t}
    Z = [np.linspace(-1, 1, 40)[:, None]] * 2
    a = CopulaRegression.fit(x, Z=Z, c=c, **how)
    b = CopulaRegression.fit(x, Z=Z, **ranges, **how)
    assert a.neg_ll() == pytest.approx(b.neg_ll(), abs=1e-4)
    # (it was of 38 pairs, not 40)
    assert a.bic() == pytest.approx(b.bic(), abs=1e-4)


def test_issue_2441_multi_state():
    running = np.asarray(C) == 1
    moves = np.where(running, None, "failed")
    tm = TransitionMatrix([("on", "failed")])
    args = {"i": np.arange(8), "transitions": tm, "tr": TR}
    a = ParametricMultiState.fit(X, moves, ["on"] * 8, **args)
    b = ParametricMultiState.fit(
        RANGES["x"], ["failed"] * 8, ["on"] * 8, **args
    )
    life = sp.Weibull.fit(**RUNNING)
    np.testing.assert_allclose(a.params, b.params)
    np.testing.assert_allclose(a.params, life.params, rtol=1e-5)
    assert a.bic() == pytest.approx(life.bic(), abs=1e-6)
    again = ParametricMultiState.from_dict(a.to_dict())
    np.testing.assert_allclose(again.params, a.params)


def test_issue_2441_a_unit_that_may_have_been_elsewhere_is_refused():
    tm = TransitionMatrix.illness_death(("well", "ill", "dead"))
    with pytest.raises(ValueError, match="in another state on the way"):
        ParametricMultiState.fit(
            [3.0, 6.0],
            ["dead", None],
            ["well", "well"],
            i=[1, 2],
            transitions=tm,
            tr=9.0,
        )


def _modes(running, by_record):
    """Six items of two failure modes, the third known only to have failed
    in (3, 9]; ``by_record`` gives a reading, which the reshapes on the
    arrays do not take."""
    seen = {"right_censored": 3} if running else {"interval_censored": [3, 9]}
    readings = {"markers": {1: 0.5}} if by_record else {}
    items = [
        ItemLifetime(1, observed=2, event_type="A", right_truncation=8),
        ItemLifetime(2, observed=4, event_type="B", **readings),
        ItemLifetime(3, right_truncation=9, **seen),
        ItemLifetime(4, observed=5, event_type="A"),
        ItemLifetime(5, right_censored=1),
        ItemLifetime(6, left_censored=6, event_type="B"),
    ]
    with ignoring_warnings():
        return SurpyvalData.from_items(items)


def _rows(data):
    x = np.asarray(data.x, dtype=float)
    x = x if x.ndim == 2 else np.column_stack([x, x])
    e = [None] * len(x) if data.e is None else list(data.e)
    return x.tolist(), data.c.tolist(), data.tr.tolist(), e


@pytest.mark.parametrize("by_record", [False, True])
def test_one_mode_of_a_unit_that_failed_by_its_cut_off(by_record):
    running, interval = (_modes(r, by_record) for r in (True, False))
    for masked in ("censor", "count"):
        with warnings.catch_warnings(record=True) as first:
            warnings.simplefilter("always")
            one = running.for_event_type("A", masked=masked)
        with warnings.catch_warnings(record=True) as second:
            warnings.simplefilter("always")
            two = interval.for_event_type("A", masked=masked)
        assert _rows(one) == _rows(two)
        assert [str(w.message) for w in first] == [
            str(w.message) for w in second
        ]
        # Counted: a failure of this mode in (3, 9]; else running at 3
        x, c, _, _ = _rows(one)
        assert (x[2], c[2]) == (
            ([3, 9], 2) if masked == "count" else ([3, 3], 1)
        )
    for data in (running, interval):
        with pytest.raises(ValueError, match="1 failure has no recorded"):
            data.for_event_type("A", masked="refuse")
    named = [d.relabel_event_types({None: "C"}) for d in (running, interval)]
    assert _rows(named[0]) == _rows(named[1])
    assert _rows(named[0])[3] == ["A", "B", "C", "A", None, "B"]
    # A unit still running with no cut-off has not failed, and renaming
    # another mode leaves the running unit as it was given
    assert running.relabel_event_types({"B": "C"}).c.tolist() == (
        running.c.tolist()
    )


# -- each place that asks which units failed ---------------------------------
def _quiet(fit, *args, **kwargs):
    with ignoring_warnings():
        return fit(*args, **kwargs)


#: The last unit failed by 3, before every failure at a known age
EARLY = _both([5.0, 6, 8, 1], [0, 0, 0, 1], [inf, inf, inf, 3])
#: No failure at a known age
NONE_SEEN = _both([2.0, 3, 5, 6], [1] * 4, [4.0, 6, 9, 9])
#: Every unit failed, at a known age or by its cut-off
ALL_FAILED = _both(np.arange(1.0, 25), [0, 0, 1] * 8, [inf, inf, 30.0] * 8)


def _data(d, **more):
    return sp.SurpyvalData(**d, **more)


def _bayes_offset(d):
    from surpyval.bayes.fitting import _offset_upper

    assert _offset_upper(_data(d), False) == 3.0


def _bayes_offset_zeros(d):
    from surpyval.bayes.fitting import _offset_upper

    d = {k: np.append(v, v[:1], axis=0) for k, v in d.items()}
    d["x"][-1] = 0.0
    assert _offset_upper(_data(d), True) == 3.0


def _mpp_offset(d):
    from surpyval.univariate.parametric.fitters.mpp import _offset_cap

    data = _data(d)
    assert _offset_cap(data.x, data.c, data.t) == 3.0


def _held_offset(d):
    from surpyval.univariate.parametric._function_check import plain_problem

    model = _quiet(sp.Weibull.fit, **d, offset=True)
    offset, *_ = plain_problem(model, "sf", 4.0)._make().coordinates
    assert offset.before == 3.0


def _other_fit_lives(d):
    from surpyval.univariate.parametric._likelihood_ratio_extended import (
        ExtendedLikelihoodRatio,
    )
    from surpyval.univariate.parametric._lr_other_fit import ByPlace

    model = _quiet(sp.Weibull.fit, **d, offset=True)
    searches = ExtendedLikelihoodRatio(model)
    lives = ByPlace(searches, searches._core_idx[0], (None,) * 3).lives
    assert sorted(lives) == [2.0, 5.0, 6.0, 8.0]


@pytest.mark.parametrize(
    "check",
    [
        _bayes_offset,
        _bayes_offset_zeros,
        _mpp_offset,
        _held_offset,
        _other_fit_lives,
    ],
)
def test_issue_2441_a_failure_by_the_cut_off_is_before_the_others(check):
    for d in EARLY:
        check(d)


def test_issue_2441_the_share_that_failed():
    from surpyval.univariate.parametric._likelihood_ratio_extended import (
        ExtendedLikelihoodRatio,
    )

    for d in (RUNNING, RANGES):
        model = _quiet(sp.Weibull.fit, **d, lfp=True)
        share = ExtendedLikelihoodRatio(model)._lr_failed_share()
        # (every unit failed, so no share did not)
        assert share is None
    more = _both([*X, 9.0], [*C, 1], [*TR, inf])
    for d in more:
        model = _quiet(sp.Weibull.fit, **d, lfp=True)
        share = ExtendedLikelihoodRatio(model)._lr_failed_share()
        assert share == pytest.approx(8 / 9)


def _bayes_life(d):
    from surpyval.bayes.fitting import _has_failure_information

    assert _has_failure_information(_data(d))


def _bayes_words(d):
    from surpyval.bayes.prior import _data_words

    assert _data_words(_data(d)) == "4 items, 4 with failure information"


#: Improper priors on some parameters, as the checks of a fit see them
FLAT = SimpleNamespace(improper_names=["a"], free_names=["a", "b"])


def _bayes_regression(d):
    from surpyval.bayes.regression import _check_flat

    _check_flat(None, _data(d), FLAT)


def _bayes_spline(d):
    from surpyval.bayes.spline import SplineTarget

    asked = SimpleNamespace(data=_data(d), mle=None)
    SplineTarget.check_flat(asked, FLAT)


def _cox(d):
    from surpyval.univariate.regression.proportional_hazards.cox_npmle import (
        parse,
    )

    Z = np.array([[0.0], [1.0], [0.5], [0.2]])
    _, causes, single = parse(
        d["x"], Z, d["c"], None, None, d["tr"], None, "refuse"
    )
    assert single and causes == [None]


def _survivors(d):
    from surpyval.univariate.regression._fit_skeleton import has_survivors

    assert not has_survivors(_data(d))
    assert has_survivors(_data({"x": [1.0, 2.0], "c": [0, 1]}))


@pytest.mark.parametrize(
    "check",
    [
        _bayes_life,
        _bayes_words,
        _bayes_regression,
        _bayes_spline,
        _cox,
        _survivors,
    ],
)
def test_issue_2441_units_failed_by_their_cut_offs_are_failures(check):
    """Data of units that all failed by their cut-offs is not data with no
    failure: a fit does not refuse it as that."""
    for d in NONE_SEEN:
        check(d)


def test_issue_2441_the_unit_of_an_additive_hazards_prior():
    from surpyval.bayes.regression import _hazard_unit

    a, b = (_hazard_unit(_data(d)) for d in (RUNNING, RANGES))
    assert a == pytest.approx(b, rel=1e-12)


def test_issue_2441_alternatives_of_a_life_distribution(monkeypatch):
    from surpyval.diagnostics.univariate import _alternatives

    def no_ranking(*args, **kwargs):
        raise ValueError

    # (the ranking of every other distribution takes most of the time, and
    # does not ask which units failed)
    monkeypatch.setattr(sp, "fit_best", no_ranking)
    # 24 failures are enough for a mixture, and none is left that never
    # fails
    for d in ALL_FAILED:
        asked = SimpleNamespace(model=_quiet(sp.Weibull.fit, **d))
        kinds = [found["kind"] for found in _alternatives(asked)]
        assert kinds == ["mixture", "offset"]


def _accelerated(d):
    Z = np.repeat([1.0, 2.0, 3.0], 8)
    return _quiet(
        sp.AcceleratedLife(sp.Weibull, sp.life_models.Power).fit, **d, Z=Z
    )


#: At the third stress one failure is at a known age
STRESSES = _both(
    [6.0, 8, 9, 11, 12, 14, 15, 18]
    + [3.0, 4, 5, 5.5, 6, 7, 8, 9]
    + [2.0, 1, 1.5, 2, 2.5, 3, 3.5, 4],
    [0] * 16 + [0] + [1] * 7,
    [inf] * 17 + [2.0, 3, 4, 4, 5, 6, 7],
)


def test_issue_2441_stress_levels_with_failures():
    from surpyval.diagnostics.accelerated_life import _levels

    models = [_accelerated(d) for d in STRESSES]
    for model in models:
        asked = SimpleNamespace(
            model=model, cached=lambda name, compute: compute()
        )
        assert _levels(asked)["failures"].tolist() == [8, 8, 8]
    a, b = (_quiet(m.common_shape_test) for m in models)
    assert a["df"] == b["df"] == 2
    assert a["statistic"] == pytest.approx(b["statistic"], rel=1e-4)


def test_issue_2441_a_far_start():
    from surpyval.univariate.regression._far_start import far_start
    from surpyval.univariate.regression._no_maximum import (
        PROPORTIONAL_HAZARD,
    )

    running, ranges = _regression()
    a, b = (
        far_start(PROPORTIONAL_HAZARD, sp.LogNormal, _data(d), np.ones(2))
        for d in (running, ranges)
    )
    assert a is not None and b is not None
    np.testing.assert_allclose(a.params, b.params, rtol=1e-4)
    assert a.deep == pytest.approx(b.deep, rel=1e-4)


def test_issue_2441_a_feature_is_chosen_with_the_failures_there_are():
    from surpyval.ml.forest.conditional_inference import ctree_select

    # Three failures at each side of the cut, one of them at a known age
    for d in _both(
        [2.0, 3, 4, 7, 8, 9], [0, 1, 1] * 2, [inf, 5, 6, inf, 12, 12]
    ):
        Z = np.array([[0.0], [0], [0], [1], [1], [1]])
        chosen, _ = ctree_select(_data(d), Z, "non-parametric", 1, 3, [0])
        assert chosen == 0


def test_issue_2441_a_group_that_failed_by_its_cut_offs_is_not_quiet():
    pm = pytest.importorskip("pymc")
    from surpyval.pymc import pooled_likelihood

    more = _both([5.0, 6, 8, 2, 3], [0, 0, 0, 1, 1], [inf, inf, inf, 7, 9])
    for d in more:
        with pm.Model(), warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*no failures")
            pooled_likelihood(
                sp.Weibull,
                **d,
                group=["a", "a", "a", "b", "b"],
                pool={"alpha": (2.0, 1.0)},
                shared={"beta": 2.0},
            )
