"""``model.solution`` of a fit by spacings or by moments: its words are of the
product of spacings, or of the moments, and never of a likelihood."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _optima as table
from surpyval.univariate.parametric._other_peaks import OtherPeak
from surpyval.univariate.parametric.fitters import mps as mps_module
from surpyval.utils import solution
from surpyval.utils.errors import NotAvailable

X = [4, 7, 9, 12, 15]
PAGE = "proofs/direct_moments_and_spacings"


@pytest.fixture
def read(monkeypatch):
    """With the page of the direct solutions on the read list."""
    was = table.is_read

    def told(text):
        return text.startswith(PAGE) or was(text)

    monkeypatch.setattr(table, "is_read", told)
    monkeypatch.setattr(solution, "is_read", told)


def _two(monkeypatch, below=0.7):
    real = mps_module.solve_in_a_window
    other = OtherPeak(np.array([20.0, 0.5]), below)
    monkeypatch.setattr(
        mps_module,
        "solve_in_a_window",
        lambda *args: real(*args)._replace(other_peaks=(other,)),
    )
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    return model, str(said[0].message)


def test_the_highest_product_is_named_as_one(read):
    model = sp.Weibull.fit(X, how="MPS")
    said = str(model.solution)
    assert "Solution of a fit by MPS" in said and "likelihood" not in said
    assert "of the best log product of spacings" in said
    assert "Optima             : 1, and no more by a theorem" in said
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "exactly")
    assert count.theorem == f"{PAGE}: Theorem 5"
    check = model.maximum_check()
    assert (check.measure, check.theorem) == ("MPS", f"{PAGE}: Theorem 5")


def test_a_theorem_that_nobody_has_read_proves_no_number(monkeypatch):
    monkeypatch.setattr(table, "is_read", lambda text: False)
    count = sp.Weibull.fit(X, how="MPS").solution.count_optima()
    assert (count.number, count.how) == (1, "at least")


def test_in_a_window_the_search_says_how_many():
    model = sp.Weibull.fit(X, how="MPS", tl=2.0, tr=20.0)
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "at least")
    named = model.maximum_check().theorem
    assert named.startswith(f"{PAGE}: Theorem 6; proofs/counting_peaks: ")


def test_two_peaks_of_the_product_side_by_side(monkeypatch):
    model, warned = _two(monkeypatch)
    assert "model.solution.compare()" in warned
    assert model.solution.n_optima == 2 == len(model.solution.optima)
    said = str(model.solution)
    assert "The next has a log product of spacings 0.7 lower" in said
    assert "relative likelihood" not in said
    found = model.solution.compare(at=9)
    assert list(found.columns) == ["fit", 2]
    assert list(found.index) == [
        *("alpha", "beta", "below_best", "B10", "median", "mean", "sf(9)")
    ]
    np.testing.assert_allclose(found.loc["below_best"], [0.0, 0.7])
    np.testing.assert_allclose(found[2]["sf(9)"], np.exp(-np.sqrt(9 / 20)))
    back = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert back.solution.n_optima == 2
    pd.testing.assert_frame_equal(back.solution.compare(at=9), found)


def test_a_product_that_keeps_rising_ends_at_none():
    with pytest.warns(UserWarning, match="product of spacings keeps"):
        model = sp.Gumbel.fit([3, 5, 8, 9, 14], how="MPS", tl=2.0, tr=20.0)
    said = model.solution
    assert said.n_optima is None and said.optima == []
    assert "the fit ended at none" in str(said)
    with pytest.raises(NotAvailable) as refused:
        said.compare()
    assert "its product of spacings has no finite" in str(refused.value)
    assert "its likelihood" not in str(refused.value)


@pytest.mark.parametrize("law, number", [("Weibull", 1), ("LogLogistic", 3)])
def test_the_one_with_the_samples_mean_and_variance(read, law, number):
    model = getattr(sp, law).fit(X, how="MOM")
    said = str(model.solution)
    assert f"the one {law} with the sample's mean and variance" in said
    assert "1, and no more by a theorem" in said
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "exactly")
    assert count.theorem == f"{PAGE}: Theorem {number}"
    check = model.maximum_check()
    assert check.status == "proven" and 0 <= check.gap < 1e-12
    assert check.measure == "MOM" and check.theorem == count.theorem


def test_moments_that_were_searched_for_are_not_proven():
    for model in (
        sp.Weibull.fit(X, how="MOM", fixed={"beta": 2.0}),
        sp.Gamma.fit(X, how="MOM"),
        sp.Gamma.fit(X, how="MPS"),
    ):
        assert model.solution.count_optima().number is None
        assert model.maximum_check().theorem == ""


def test_a_given_mean_and_standard_deviation_are_no_fit():
    model = sp.Weibull.from_params([10, 2])
    model.method = "given mean and standard deviation"
    assert str(model.solution) == (
        "No solution: made from a given mean and standard deviation"
    )
