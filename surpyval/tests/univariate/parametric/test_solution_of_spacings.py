"""``model.solution`` of a fit by spacings: its words are of the product of
spacings, and never of a likelihood."""

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _optima as table
from surpyval.univariate.parametric._other_peaks import OtherPeak
from surpyval.univariate.parametric.fitters import mps as mps_module
from surpyval.utils.errors import NotAvailable

X = [4, 7, 9, 12, 15]
PAGE = "proofs/direct_moments_and_spacings"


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


def test_the_highest_product_is_named_as_one():
    model = sp.Weibull.fit(X, how="MPS")
    said = str(model.solution)
    assert "Solution of a fit by MPS" in said and "likelihood" not in said
    assert "of the best log product of spacings" in said
    assert "Optima             : 1, and no more by a theorem" in said
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "exactly")
    assert count.theorem == f"{PAGE}: Theorem 5"
    check = model.maximum_check()
    assert (check.measure, check.status) == ("MPS", "proven")


def test_a_theorem_that_nobody_has_read_proves_no_number(monkeypatch):
    monkeypatch.setattr(table, "is_read", lambda text: False)
    count = sp.Weibull.fit(X, how="MPS").solution.count_optima()
    assert (count.number, count.how) == (1, "at least")


def test_in_a_window_the_search_says_how_many():
    model = sp.Weibull.fit(X, how="MPS", tl=2.0, tr=20.0)
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "at least")
    # (the exact count is of the peaks of a likelihood)
    assert not table.can_be_counted(model)
    assert "count_optima()" not in str(model.solution)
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
    assert back.solution.n_optima == 2 == 1 + len(back.other_peaks)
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


def test_moments_that_were_searched_for_are_not_proven():
    for model in (
        sp.Weibull.fit(X, how="MOM", fixed={"beta": 2.0}),
        sp.Gamma.fit(X, how="MOM"),
        sp.Gamma.fit(X, how="MPS"),
    ):
        assert model.solution.count_optima().number is None
        assert model.maximum_check().theorem == ""


def test_it_is_the_same_in_another_unit_and_when_read_back():
    model = sp.Weibull.fit(X, how="MPS")
    saved = json.loads(json.dumps(model.to_dict(with_data=True)))
    for one in (model, model.rescale_time(24.0), sp.from_dict(saved)):
        count = one.solution.count_optima()
        assert (count.number, count.how) == (1, "exactly")
        assert count.theorem == f"{PAGE}: Theorem 5"
        assert one.maximum_check().status == "proven"
        assert "1, and no more by a theorem" in str(one.solution)
    back = sp.from_dict(model.to_dict(with_data=False)).solution
    assert back.count_optima()[:2] == (1, "exactly")


def test_a_window_is_still_one_after_it_is_read_back():
    model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    back = sp.from_dict(model.to_dict(with_data=True))
    for one in (model, model.rescale_time(24.0), back):
        assert one.solution.count_optima().how == "at least"
        assert ": Theorem 6; " in one.maximum_check().theorem


@pytest.mark.parametrize("how", ["MPS", "MOM"])
def test_nothing_is_proven_of_parameters_set_by_hand(how):
    model = sp.Weibull.fit(X, how=how)
    model.params = np.array([30.0, 1.0])
    assert model.maximum_check().status in ("exists", "not known")
    assert model.solution.status == "unknown"
    assert model.solution.n_optima is None


def test_other_peaks_are_saved_also_where_no_number_is_known(monkeypatch):
    model, _ = _two(monkeypatch)
    model._n_optima = None
    monkeypatch.setattr(type(model), "_number_of_optima", lambda self: None)
    back = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert [p.below for p in back.other_peaks] == [0.7]


@pytest.mark.parametrize(
    "law, x, c, n",
    [
        ("LogNormal", [2, 5, 3], [1, 1, -1], [2, 1, 2]),
        ("Weibull", [2, 3, 5, 5], [1, -1, 0, -1], [1, 1, 1, 2]),
    ],
)
def test_the_theorem_is_named_only_where_its_condition_holds(law, x, c, n):
    """No failure, and one alone: the best by a ceiling, and not by that
    theorem."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, law).fit(x, c=c, n=n, how="MPS")
    assert model.maximum == "verified"
    count = model.solution.count_optima()
    assert (count.number, count.how, count.theorem) == (1, "at least", "")


@pytest.mark.parametrize(
    "x, c, n, holds",
    [
        ([3, 5], [0, 0], [1, 1], True),
        ([5], [0], [4], False),
        ([5, 7], [0, 1], [2, 1], True),
        ([5, 7], [0, 1], [1, 1], False),
        ([5, 4], [0, 1], [2, 1], False),
        ([5, 5], [0, 1], [2, 1], False),
        ([5, 4], [0, -1], [2, 1], True),
        ([5, 5], [0, -1], [2, 1], False),
    ],
)
def test_the_condition_of_the_theorem(x, c, n, holds):
    data = {"x": np.array(x), "c": np.array(c), "n": np.array(n)}
    assert table._settled_by_failures(data) is holds


@pytest.mark.parametrize("law, number", [("Weibull", 1), ("LogLogistic", 3)])
def test_just_one_has_the_samples_mean_and_variance(law, number):
    model = getattr(sp, law).fit(X, how="MOM")
    backs = [
        sp.from_dict(json.loads(json.dumps(model.to_dict(with_data=data))))
        for data in (False, True)
    ]
    for one in (model, *backs):
        count = one.solution.count_optima()
        assert (count.number, count.how) == (1, "exactly")
        assert count.theorem == f"{PAGE}: Theorem {number}"
        assert "1, and no more by a theorem" in str(one.solution)
    with pytest.raises(NotAvailable, match=r"another measure \(MOM\)"):
        model.solution.compare()
    model.params = np.array([30.0, 1.0])
    assert model.solution.n_optima is None


@pytest.mark.parametrize(
    "law, options",
    [
        ("Gamma", {}),
        ("LogNormal", {}),
        ("Weibull", {"offset": True}),
        ("Weibull", {"fixed": {"beta": 2.0}}),
    ],
)
def test_no_theorem_says_so_of_other_moments(law, options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, law).fit(X, how="MOM", **options)
    assert model.solution.count_optima().number is None


@pytest.mark.parametrize("law", ["Weibull", "LogNormal", "LogLogistic"])
def test_a_proven_fit_in_a_window_names_what_says_that_one_exists(law):
    model = getattr(sp, law).fit([3, 5, 8, 9, 14], how="MPS", tl=2, tr=20)
    check = model.maximum_check()
    assert check.status == "proven" and check.maximum_exists
    assert check.exists_theorem.startswith(f"{PAGE}: Theorem 6; proofs/")
    assert "Best answer exists : yes, worked out" in str(model.solution)
    assert "argued" not in str(check)
