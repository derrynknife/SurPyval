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
    assert "tell of 2 of the 3 parameters only" in few.why()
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


def test_a_group_of_one_unit_has_no_standard_error():
    x, z = [12.0, 20, 33, 41, 18], [0.0, 0, 0, 0, 1]
    model = sp.WeibullPH.fit(x, z, w=W)
    with pytest.warns(UserWarning, match="tell of 2 of the 3 parameters"):
        assert np.all(np.isnan(model.covariance()))
