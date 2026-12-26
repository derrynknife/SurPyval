"""A Geometric whose best ``p`` is 1: every row allows a failure on the first
cycle. The data are certain there and under no lower ``p``, so it is the
maximum, reported as one, with no Wald bound."""

import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp

ONES = [
    dict(x=[1, 1, 1, 1, 1]),
    dict(x=[1, 1, 3], c=[0, 0, -1]),
    dict(x=[2, 4], c=[-1, -1]),
    dict(x=[1, 1, 1], w=[1.0, 2.0, 0.5]),
]


@pytest.mark.parametrize("data", ONES)
def test_the_end_of_the_range_is_the_maximum(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message="The weights leave")
        model = sp.Geometric.fit(**data)
    assert model.params.tolist() == [1.0]
    assert model.maximum == "verified" and model.maximum_gap == 0.0
    assert model.neg_ll() == 0.0
    # (every lower p is less likely)
    c = np.asarray(data.get("c", np.zeros(len(data["x"]))))
    for p in (0.5, 0.99, 1 - 1e-9):
        law = stats.geom(p)
        # (what the law gives to other values than each row allows)
        other = np.where(c == 0, 1 - law.pmf(data["x"]), law.sf(data["x"]))
        assert np.sum(np.log1p(-other)) < 0


def test_its_functions_are_those_of_a_life_of_one():
    model = sp.Geometric.fit([1, 1, 1])
    k = [0, 1, 2]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.sf(k).tolist() == [1, 0, 0]
        assert model.ff(k).tolist() == [0, 1, 1]
        assert model.df(k).tolist() == [0, 1, 0]
        assert model.hf(k).tolist() == [0, 1, 1]
        assert model.Hf(k).tolist() == [0, np.inf, np.inf]
        assert model.qf([0.01, 0.5, 1.0]).tolist() == [1, 1, 1]
        assert model.random(4, random_state=1).tolist() == [1] * 4
        assert model.mean() == 1 and model.var() == 0
    restored = sp.from_dict(model.to_dict())
    assert restored.params.tolist() == [1.0]
    assert restored.maximum == "verified"


def test_a_wald_bound_is_nan_and_says_why():
    model = sp.Geometric.fit([1] * 10)
    for bound in (
        lambda: model.param_cb("p"),
        lambda: model.cb([1, 2]),
        lambda: model.mean_cb(),
    ):
        with pytest.warns(UserWarning, match="p = 1, the end of its range"):
            assert np.all(np.isnan(bound()))
    assert np.all(np.isnan(model.covariance()))


def test_the_other_bounds_hold():
    """The likelihood ratio's at the closed form: ``p`` is at least
    ``exp(-chi2(0.95; 1) / 20)`` on ten units."""
    model = sp.Geometric.fit([1] * 10)
    low, high = model.param_cb("p", method="lr")
    assert low == pytest.approx(np.exp(-stats.chi2.ppf(0.95, 1) / 20))
    assert high == 1.0
    lower = model.param_cb("p", method="lr", bound="lower")
    assert lower == pytest.approx(np.exp(-stats.chi2.ppf(0.90, 1) / 20))
    again = model.param_cb("p", method="bootstrap", n_boot=20, random_state=1)
    assert again.tolist() == [1.0, 1.0]


def test_the_saved_fit_has_no_wald_bound_either():
    model = sp.Geometric.fit([1] * 10)
    restored = sp.from_dict(model.to_dict(with_data=True))
    with pytest.warns(UserWarning, match="p = 1, the end of its range"):
        assert np.all(np.isnan(restored.param_cb("p")))


def test_a_unit_that_lasted_leaves_an_ordinary_fit():
    model = sp.Geometric.fit([1, 1, 1, 1], c=[0, 0, 0, 1])
    assert model.maximum == "verified"
    assert model.params == pytest.approx([0.75], rel=1e-5)
    assert np.all(np.isfinite(model.param_cb("p")))
    late = sp.Geometric.fit([1, 2, 2], tl=[0, 1, 1])
    assert late.params[0] < 1 or late.maximum != "verified"
