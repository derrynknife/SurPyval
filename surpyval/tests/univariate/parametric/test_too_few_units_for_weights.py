"""A weighted fit whose units are too few for a robust covariance (#2500).

The scores of the units add up to 0 at the estimates, so those of G different
units have a rank of G - 1 at most: with no more units than parameters the
sandwich is singular, and has no standard errors."""

import json
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.weights import units_too_few

pytestmark = pytest.mark.filterwarnings("ignore:The weights leave")

TWO = [87.93, 69.09]
TWO_PARAMETERS = [
    "Weibull",
    "Gamma",
    "Normal",
    "LogNormal",
    "LogLogistic",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
]
REASON = r"with weights \(w\).*2 different units for 2 parameters.*least 3"


@pytest.mark.parametrize("name", TWO_PARAMETERS)
@pytest.mark.parametrize("w", ([2.5, 2.5], [1.0, 3.0]))
def test_two_ages_for_two_parameters_are_refused_by_everything(name, w):
    model = getattr(sp, name).fit(TWO, w=w)
    one = model.dist.parameter_names[0]
    asked = [
        model.covariance,
        model.standard_errors,
        lambda: model.param_cb(one),
        lambda: model.cb([70.0]),
        lambda: model.cb([70.0], on="Hf"),
        lambda: model.quantile_cb(0.1),
        lambda: model.mean_cb(),
        lambda: model.rmst_cb(80.0),
        lambda: model.cs_cb([75.0], 70.0),
    ]
    for ask in asked:
        with pytest.raises(ValueError, match=REASON):
            ask()
    assert "too few units for standard errors" in repr(model)
    assert "robust covariance" not in repr(model)


def test_the_estimates_and_the_label_stay():
    plain, weighted = sp.Normal.fit(TWO), sp.Normal.fit(TWO, w=[2.5, 2.5])
    np.testing.assert_allclose(weighted.params, plain.params, rtol=1e-6)
    assert weighted.maximum == plain.maximum == "verified"
    # ... and what the refusal says of equal weights holds
    assert np.all(plain.standard_errors() > 0)


def test_a_saved_and_a_rescaled_model_say_the_same():
    model = sp.Weibull.fit(TWO, w=[1.0, 2.0])
    saved = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    for other in (saved, model.rescale_time(2.0), saved.rescale_time(2.0)):
        with pytest.raises(ValueError, match=REASON):
            other.covariance()
        with pytest.raises(ValueError, match=REASON):
            other.cb([30.0])
        assert "too few units" in repr(other)
    assert saved.to_dict() == model.to_dict()
    assert (
        "too_few_units"
        not in sp.Weibull.fit([10.0, 20, 31], w=[1.0, 2, 1]).to_dict()
    )


def test_the_same_unit_twice_is_one_and_a_count_is_no_more():
    x, w = [87.93, 69.09, 87.93, 69.09], [1.0, 2.0, 0.5, 1.5]
    for given in ({}, {"n": [1, 4, 2, 3]}):
        with pytest.raises(ValueError, match=REASON):
            sp.LogNormal.fit(x, w=w, **given).covariance()


def test_a_running_unit_counts():
    model = sp.Weibull.fit([10.0, 20, 30], [0, 0, 1], w=[2.0, 3, 1])
    assert np.all(model.standard_errors() > 0)


def test_a_unit_that_says_nothing_does_not_count():
    model = sp.Weibull.fit([10.0, 20, 0], [0, 0, 1], w=[2.0, 3, 1])
    with pytest.raises(ValueError, match=REASON):
        model.covariance()


def test_a_fixed_parameter_needs_no_unit():
    model = sp.Weibull.fit(TWO, w=[1.0, 2.0], fixed={"beta": 2.0})
    assert model.standard_errors()[0] > 0
    assert model.standard_errors()[1] == 0


def test_one_parameter_needs_two_units():
    two = sp.Exponential.fit(TWO, w=[1.0, 2.0])
    # sum (w s)^2 / (information)^2, with s = 1 / rate - x
    x, w = np.array(TWO), np.array([1.0, 2.0])
    rate = two.params[0]  # (by a search: w.sum() / (w @ x) to 1e-7)
    var = np.sum((w * (1 / rate - x)) ** 2) * rate**4 / w.sum() ** 2
    np.testing.assert_allclose(two.covariance(), [[var]], rtol=1e-9)
    for x in ([10.0], [10.0, 10.0]):
        one = sp.Exponential.fit(x, w=[2.0, 3.0][: len(x)])
        with pytest.raises(ValueError, match="1 different unit for 1 param"):
            one.covariance()


def test_a_share_is_a_parameter_too():
    few = sp.Weibull.fit([0, 10.0, 20], zi=True, w=[1.0, 2, 1])
    with pytest.raises(ValueError, match="3 different units for 3 param"):
        few.covariance()
    enough = sp.Weibull.fit([0, 10.0, 20, 30], zi=True, w=[1.0, 2, 1, 1])
    assert np.all(enough.standard_errors() > 0)


def test_ranges_and_windows_make_units_different():
    ranges = {"xl": [5.0, 5, 12], "xr": [9.0, 14, 20], "w": [1.0, 2, 1]}
    assert np.all(sp.Weibull.fit(**ranges).standard_errors() > 0)
    seen = {"x": [10.0, 20, 20], "tl": [0.0, 0, 5], "w": [1.0, 2, 1]}
    assert np.all(sp.Weibull.fit(**seen).standard_errors() > 0)


@pytest.mark.parametrize("name", TWO_PARAMETERS)
def test_three_ages_are_enough(name):
    model = getattr(sp, name).fit([87.93, 69.09, 75.0], w=[1.0, 2, 1.5])
    assert np.all(model.standard_errors() > 0)
    assert "robust covariance" in repr(model)


def test_the_rank_is_told_from_the_scores_where_the_count_is_enough():
    # the third parameter is told of by one unit alone, whose score is 0
    scores = np.array([[1.0, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0]])
    one, rows = np.ones(4), np.arange(4.0)[:, None]
    few = units_too_few(np.eye(3), scores, one, one, rows)
    assert few == (4, 3, 2)
    assert "tell of only 2 of the 3 parameters" in few.why()
    assert units_too_few(np.eye(3)[:2, :2], scores[:, :2], one, one, rows) is (
        None
    )


def test_a_bread_of_no_use_leaves_the_count():
    scores, one = np.full((2, 2), 1e200), np.ones(2)
    rows = np.array([[1.0], [2.0]])
    for bread in (-np.eye(2), np.eye(2) * np.nan, np.eye(2) * 1e300):
        assert units_too_few(bread, scores, one, one, rows) == (2, 2, 1)
        more = np.vstack([rows, [[3.0]]])
        three = np.vstack([scores, scores[:1]])
        assert units_too_few(bread, three, np.ones(3), np.ones(3), more) is (
            None
        )


X, Z, W = [12.0, 20, 33, 41, 18], [0.0, 1, 0, 1, 1], [1.0, 2, 1.5, 1, 1]


@pytest.mark.parametrize(
    "name", ["WeibullPH", "WeibullAFT", "LogNormalAFT", "WeibullPO"]
)
def test_a_regression_has_no_covariance_and_says_why(name):
    model = getattr(sp, name).fit(X[:3], Z[:3], w=W[:3])
    says = "3 different units for 3 parameters"
    asked = [
        model.covariance,
        model.standard_errors,
        lambda: model.param_cb("coef_0"),
        lambda: model.cb([15.0], [1.0]),
    ]
    for ask in asked:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert np.all(np.isnan(ask()))
        assert len(caught) == 1 and says in str(caught[0].message)
    assert "too few units for standard errors" in repr(model)
    enough = getattr(sp, name).fit(X, Z, w=W)
    assert np.all(enough.standard_errors() > 0)
    assert "robust covariance" in repr(enough)


def _five_sites(seed=2500):
    """400 units of uneven weights at four sites, and one at a fifth."""
    rng = np.random.default_rng(seed)
    site = np.append(rng.integers(0, 4, 400), 4)
    load = rng.normal(size=401)
    x = 50 * np.exp(-0.3 * load) * rng.weibull(1.5, 401)
    c = (rng.random(401) < 0.2).astype(int)
    c[-1] = 0
    Z = np.column_stack([load, *(site == k for k in range(1, 5))])
    return x, Z.astype(float), c, rng.uniform(0.3, 3, 401)


def _quietly(ask):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(ask(), dtype=float)


ALONE = [
    "WeibullPH",
    "WeibullAFT",
    "LogNormalAFT",
    "WeibullPO",
    "ExponentialPH",
]
ELSEWHERE, THERE = [[0.5, 1, 0, 0, 0]], [[0.5, 0, 0, 0, 1]]


def _bounds(model, Z):
    return {
        "cb": lambda: model.cb([10.0, 40.0], Z * 2),
        "hf": lambda: model.cb([10.0], Z, on="hf"),
        "quantile_cb": lambda: model.quantile_cb(0.1, Z),
        "mean_cb": lambda: model.mean_cb(Z),
        "rmst_cb": lambda: model.rmst_cb(30.0, Z),
        "cs_cb": lambda: model.cs_cb([5.0], [10.0], Z),
    }


@pytest.mark.parametrize("name", ALONE)
def test_one_unit_alone_in_its_group_loses_that_group_only(name):
    x, Z, c, w = _five_sites()
    model = getattr(sp, name).fit(x, Z, c, w=w)
    without = getattr(sp, name).fit(x[:-1], Z[:-1, :4], c[:-1], w=w[:-1])
    with pytest.warns(UserWarning, match=r"^coef_4 has no standard error"):
        errors = model.standard_errors()
    assert np.isnan(errors[-1])
    # the unit tells a little of the shape, so they are nearly the same
    np.testing.assert_allclose(
        errors[:-1], without.standard_errors(), rtol=0.02
    )
    # ... and they are the sandwich's own numbers
    whole = np.asarray(_quietly(model._whole_covariance))
    assert np.array_equal(errors[:-1], np.sqrt(np.diag(whole))[:-1])
    cov = _quietly(model.covariance)
    assert np.all(np.isnan(cov[-1])) and np.all(np.isnan(cov[:, -1]))
    assert np.array_equal(cov[:-1, :-1], whole[:-1, :-1])
    assert np.all(np.isnan(_quietly(lambda: model.param_cb("coef_4"))))
    assert np.all(np.isfinite(_quietly(lambda: model.param_cb("coef_1"))))
    saved = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    for one in (model, saved, sp.from_dict(saved.to_dict())):
        for label, ask in _bounds(one, ELSEWHERE).items():
            got = _quietly(ask)
            assert np.all(np.isfinite(got)), label
            near = _quietly(_bounds(without, [ELSEWHERE[0][:4]])[label])
            np.testing.assert_allclose(got, near, rtol=0.03, err_msg=label)
            assert np.array_equal(
                got, _quietly(_bounds(model, ELSEWHERE)[label])
            )
        for label, ask in _bounds(one, THERE).items():
            assert np.all(np.isnan(_quietly(ask))), label
        assert "No standard error   : coef_4 (too few units" in repr(one)
        table = _quietly(lambda: one.summary()["se(coef)"])
        assert np.array_equal(np.isnan(table), np.isnan(errors))
        with pytest.warns(UserWarning, match="^coef_4 has no standard"):
            np.testing.assert_array_equal(one.standard_errors(), errors)


def test_a_robust_one_is_the_same_and_is_said_once():
    # with weights and no clusters it is the same sandwich
    x, Z, c, w = _five_sites()
    model = sp.WeibullPH.fit(x, Z, c, w=w)
    errors = _quietly(model.standard_errors)
    few = sp.WeibullPH.fit(X[:3], Z=[0.0, 1, 0], w=W[:3])
    for one, says in ((model, "coef_4 has no"), (few, "3 different units")):
        want = _quietly(one.standard_errors)
        for ask, isnan in (
            (one.robust_standard_errors, np.isnan(want)),
            (lambda: one.robust_covariance().diagonal(), np.isnan(want)),
            (lambda: one.summary()["se(coef)"], np.isnan(want)),
            (lambda: one.summary(robust=True)["se(coef)"], np.isnan(want)),
            (lambda: one.param_cb(one.parameter_names[-1], robust=True), True),
        ):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                got = np.asarray(ask(), dtype=float)
            assert np.array_equal(
                np.isnan(got), np.broadcast_to(isnan, got.shape)
            )
            assert len(caught) == 1 and says in str(caught[0].message)
    assert np.array_equal(
        _quietly(model.robust_standard_errors), errors, equal_nan=True
    )
    assert np.isnan(_quietly(model.robust_p_values)[-1])


def test_an_average_over_all_units_keeps_its_bounds():
    # the lone unit is one of 401, and moves the average's error by 1/800
    x, Z, c, w = _five_sites()
    treated = np.random.default_rng(1).integers(0, 2, 401).astype(float)
    whole = np.column_stack([treated, Z])
    model = sp.WeibullPH.fit(x, whole, c, w=w)
    keep = np.arange(401) < 400
    without = sp.WeibullPH.fit(x[keep], whole[keep, :5], c[keep], w=w[keep])
    got, near = (
        _quietly(
            lambda: sp.direct_adjustment(one, 0, levels=[0, 1]).cb([20.0], 1)
        )
        for one in (model, without)
    )
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, near, rtol=0.01)


def test_one_unit_alone_in_the_group_compared_with():
    # then the scale and every group are of that unit; the shape and the
    # load are not, and nor is a difference of two others
    x, Z, c, w = _five_sites()
    Z[:, 4] = np.all(Z[:, 1:4] == 0, axis=1) & (Z[:, 4] == 0)
    model = sp.WeibullPH.fit(x, Z, c, w=w)
    with pytest.warns(UserWarning, match="^alpha, coef_1, coef_2, coef_3, co"):
        errors = model.standard_errors()
    assert np.array_equal(np.isfinite(errors), [0, 1, 1, 0, 0, 0, 0])
    for ask in _bounds(model, ELSEWHERE).values():
        assert np.all(np.isfinite(_quietly(ask)))
    for ask in _bounds(model, [[0.5, 0, 0, 0, 0]]).values():
        assert np.all(np.isnan(_quietly(ask)))


def test_a_group_of_two_units_and_two_groups_of_one():
    x, Z, c, w = _five_sites()
    # two units at the fifth site: all numbers stay
    two = Z.copy()
    two[0] = [two[0, 0], 0, 0, 0, 1]
    c[0] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        model = sp.WeibullPH.fit(x, two, c, w=w)
        assert np.all(np.isfinite(model.standard_errors()))
    # a sixth site of one unit too
    six = np.column_stack([Z, np.zeros(401)])
    six[0] = [six[0, 0], 0, 0, 0, 0, 1]
    model = sp.WeibullPH.fit(x, six, c, w=w)
    with pytest.warns(UserWarning, match="^coef_4, coef_5 have no standard"):
        errors = model.standard_errors()
    assert np.array_equal(np.isnan(errors), [0, 0, 0, 0, 0, 0, 1, 1])


def test_a_distributional_group_of_one_unit_too_few():
    # a scale and a shape for each site, and two units at the last: they tell
    # of one direction of its two. The coefficient of its shape rests on the
    # other for 0.87 of its standard error. That of its scale does for 0.03,
    # as nearly all of its error is the 399 units'; the scale itself at the
    # last site has not their error, and rests on it for more than a tenth
    x, Z, c, w = _five_sites()
    z = np.zeros(401)
    z[[0, 1]], c[:2] = 1, 0
    model = sp.WeibullDistributional.fit(x, z, c, w=w)
    errors = _quietly(model.standard_errors)
    assert np.array_equal(np.isnan(errors), [0, 0, 0, 1])
    for name in ("alpha", "beta"):
        got = _quietly(lambda: model.param_cb(name, Z=[[0.0], [1.0]]))
        assert np.array_equal(np.isnan(got), [[0, 0], [1, 1]])


def test_a_parameter_of_a_distributional_fit_has_no_bound_of_no_width():
    x, z = [12.0, 20, 33, 41], [0.0, 1, 0, 1]
    model = sp.WeibullDistributional.fit(x, z, w=[1.0, 2, 1.5, 1])
    with pytest.warns(UserWarning, match="4 different units for 4"):
        assert np.all(np.isnan(model.param_cb("alpha", Z=[[1.0]])))
