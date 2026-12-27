"""How many peaks a likelihood has, and what each says (``Parametric.n_peaks``,
``peak_count`` and ``compare_peaks``, #2417)."""

import json
import warnings

import numpy as np
import pytest
from scipy.special import gamma

import surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import (
    THREE,
    _built,
    _quietly,
)
from surpyval.univariate.parametric import _peak_table as table
from surpyval.utils.theorems import is_read

X = [4, 7, 9, 12, 15]
SOME = {"c": [0, 0, 1, 0, 1]}
LATE = {"tl": [0, 3, 3, 0, 3]}


@pytest.fixture(scope="module")
def three():
    return _quietly(sp.Weibull.fit, **THREE)


def test_the_three_peaks_side_by_side(three):
    found = three.compare_peaks(at=[100, 5.5])
    assert list(found.index) == ["fit", 2, 3]
    assert list(found.columns) == [
        *("alpha", "beta", "log_likelihood", "below"),
        *("relative_likelihood", "in_95_region", "B10", "median", "mean"),
        *("sf(100)", "sf(5.5)"),
    ]
    # (every number from its formula, at the parameters that are listed)
    a, b = found["alpha"].to_numpy(), found["beta"].to_numpy()
    np.testing.assert_allclose(a, [36.233, 679.47, 11.236], rtol=1e-4)
    np.testing.assert_allclose(b, [0.90575, 0.12885, 4.5777], rtol=1e-4)
    below = found["below"].to_numpy()
    np.testing.assert_allclose(below, [0, 0.69035, 4.82048], atol=1e-4)
    expected = {
        "log_likelihood": -three.neg_ll() - below,
        "relative_likelihood": np.exp(-below),
        "B10": a * (-np.log(0.9)) ** (1 / b),
        "median": a * np.log(2) ** (1 / b),
        "mean": a * gamma(1 + 1 / b),
        "sf(100)": np.exp(-((100 / a) ** b)),
        "sf(5.5)": np.exp(-((5.5 / a) ** b)),
    }
    for name, values in expected.items():
        np.testing.assert_allclose(found[name], values, rtol=1e-9, atol=1e-300)
    # (5.99 / 2 is what two parameters allow)
    assert list(found["in_95_region"]) == [True, True, False]


@pytest.mark.parametrize("K, R, N", [(3, 40, 2000), (5, 40, 5000)])
def test_as_many_as_were_built_are_counted(K, R, N):
    model = _quietly(sp.Weibull.fit, **_built(K, R, N))
    assert model.n_peaks == K == len(model.compare_peaks())


def test_a_fit_with_one_peak_has_one_row():
    model = sp.Weibull.fit(X, **SOME)
    found = model.compare_peaks()
    assert list(found.index) == ["fit"]
    assert found.loc["fit", "below"] == 0
    assert found.loc["fit", "relative_likelihood"] == 1
    assert found.loc["fit", "mean"] == pytest.approx(model.mean())


def test_every_estimate_has_a_column():
    model = _quietly(sp.Weibull.fit, [*X, 16, 16], c=[0] * 5 + [1, 1], lfp=1)
    row = model.compare_peaks().loc["fit"]
    assert row["lfp_p"] == model.lfp_p < 1
    # (some never fail)
    assert row["mean"] == np.inf


def test_no_region_with_sampling_weights():
    model = sp.Weibull.fit(X, w=[1.0, 2.0, 1.0, 0.5, 1.0])
    found = model.compare_peaks()
    assert found["in_95_region"].isna().all()


@pytest.mark.parametrize("at", ["old", [[1, 2], [3, 4]], [1, np.nan]])
def test_ages_that_are_none_are_refused(at):
    with pytest.raises(ValueError, match="`at` is an age, or a list of ages"):
        sp.Weibull.fit(X).compare_peaks(at=at)


@pytest.mark.parametrize(
    "model",
    [
        lambda: sp.Weibull.from_params([10, 2]),
        lambda: sp.Weibull.fit(X, how="MPS"),
        lambda: sp.Weibull.fit(X, offset=True),
    ],
)
def test_where_there_is_no_peak_there_is_no_table(model):
    model = _quietly(model)
    assert model.n_peaks is None
    with pytest.raises(sp.utils.errors.NotAvailable, match=r"qf\(0.1\)"):
        model.compare_peaks()
    if model.maximum == "not applicable":
        with pytest.raises(sp.utils.errors.NotAvailable, match="likelihood"):
            model.peak_count()
    else:
        assert "ended at no peak" in str(model.peak_count())


FIRST = "Proofs That a Fit Has a Solution: Theorems 1, 2 and 3"
LATE_7, NORMAL = "proofs/truncated: Theorem 7", "proofs/truncated: Theorem 8"
GAMMA = "proofs/gamma_beta_gompertz: Theorem 7"
ONE = "proofs/counting_peaks: Theorem 2"


@pytest.mark.parametrize(
    "name, data, how, theorem",
    [
        *((n, SOME, "exactly", FIRST) for n in ("Weibull", "LogLogistic")),
        *((n, SOME, "exactly", FIRST) for n in ("Normal", "GumbelLEV")),
        *((n, LATE, "exactly", LATE_7) for n in ("Weibull", "Gumbel")),
        ("Weibull", {**SOME, **LATE}, "exactly", LATE_7),
        ("LogNormal", {"tr": 20}, "at most", NORMAL),
        ("Normal", {**SOME, **LATE}, "at most", NORMAL + "a"),
        ("Gompertz", {**SOME, **LATE}, "at most", GAMMA),
        ("Gamma", SOME, "at most", GAMMA),
        ("InverseGaussian", SOME, "at most", GAMMA),
        ("Exponential", {"tr": 40}, "at most", ONE),
        ("Weibull", {"tr": 20}, "at least", ""),
        ("GumbelLEV", LATE, "at least", ""),
    ],
)
def test_one_peak_and_how_that_is_known(name, data, how, theorem):
    model = _quietly(getattr(sp, name).fit, X, **data)
    count = model.peak_count()
    assert (count.number, count.how, count.theorem) == (1, how, theorem)
    assert model.n_peaks == 1
    assert not theorem or is_read(theorem)
    # (a search is never called a proof)
    assert ("proven" in str(count)) == (how != "at least")


@pytest.mark.parametrize(
    "name, data",
    [
        ("LogLogistic", LATE),
        ("Logistic", {"tr": 20}),
        ("Gamma", {"tr": 20}),
        ("Gamma", {"c": [0, 1, 1, 0, 1]}),
        ("InverseGaussian", LATE),
        ("Weibull", {"fixed": {"beta": 2.0}}),
        ("Weibull", {"lfp": True}),
    ],
)
def test_where_nobody_has_looked_it_is_not_known(name, data):
    model = _quietly(getattr(sp, name).fit, X, **data)
    count = model.peak_count()
    assert model.n_peaks is None and count.number is None
    assert count.how == "not known" and "no search" in count.why


def test_a_found_failed_row_ends_the_proof_for_late_entry():
    # (``proofs/truncated``, Theorem 9a: there can be two peaks)
    data = {"x": X, "c": [0, 0, -1, 0, 1], "tl": [0, 3, 3, 0, 3]}
    model = _quietly(sp.Weibull.fit, **data)
    assert model.peak_count().how == "at least"


def test_all_units_seen_late_have_a_best_answer_only_above_the_middle():
    # The mean log age at failure against the middle of the time watched
    # (``proofs/truncated``, Theorem 7), here for a Gumbel
    x, tl = np.array([5.0, 6.0, 9.0]), np.array([1.0, 2.0, 1.0])
    above = np.mean(x) > np.sum(x**2 - tl**2) / (2 * np.sum(x - tl))
    model = _quietly(sp.Gumbel.fit, x, tl=tl)
    assert above and model.peak_count().how == "exactly"
    # Failures early in long windows with a unit that runs on: none
    x, c = np.array([1.5, 2.5, 30.0]), [0, 0, 1]
    assert np.mean(x[:2]) < np.sum(x**2 - tl**2) / (2 * np.sum(x - tl))
    data = sp.SurpyvalData(x, c, tl=tl)

    class Model:
        dist, surv_data = sp.Gumbel, data

    assert not table._late_entry_has_a_best(Model)


def test_a_law_of_the_users_own_is_not_counted_by_ours():
    own = type("Mine", (type(sp.Weibull),), {"__module__": "mine"})("Weibull")
    assert _quietly(own.fit, X).n_peaks is None


def test_the_number_is_saved(three):
    back = type(three).from_dict(json.loads(json.dumps(three.to_dict())))
    assert back.n_peaks == 3 and str(back.peak_count()) == "at least 3 found"
    columns = ["alpha", "beta", "below", "mean", "sf(100)"]
    np.testing.assert_allclose(
        back.compare_peaks(100)[columns], three.compare_peaks(100)[columns]
    )
    # one known by its rows alone, saved with them and without
    model = sp.Weibull.fit(X)
    for with_data in (True, False):
        saved = model.to_dict(with_data=with_data)
        assert ("n_peaks" in saved) == (not with_data)
        assert type(model).from_dict(saved).n_peaks == 1
    # (a file of an earlier version)
    saved.pop("n_peaks")
    old = type(model).from_dict(saved)
    assert old.n_peaks is None and "without its data" in str(old.peak_count())


def test_in_another_unit(three):
    days = three.rescale_time(24.0)
    assert days.n_peaks == 3
    one, other = three.compare_peaks(48), days.compare_peaks(2)
    np.testing.assert_allclose(other["mean"] * 24, one["mean"])
    np.testing.assert_allclose(other["sf(2)"], one["sf(48)"])
    np.testing.assert_allclose(other["below"], one["below"])


def test_nothing_is_said_of_parameters_that_were_changed(three):
    model = type(three).from_dict(three.to_dict())
    model.params = np.array([30.0, 1.0])
    assert model.n_peaks is None and "changed" in str(model.peak_count())
    assert "n_peaks" not in model.to_dict()


def test_the_warning_names_the_table():
    with pytest.warns(UserWarning, match=r"model.compare_peaks\(\)"):
        sp.Weibull.fit(**THREE)


def test_the_number_costs_a_fit_nothing(monkeypatch):
    def refuse(*args):
        raise AssertionError("counted")

    for name in ("one_at_most", "count_of", "number_known"):
        monkeypatch.setattr(table, name, refuse)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.Weibull.fit(X, tr=20)
