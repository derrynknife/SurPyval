"""The answer that a fit found, as one object: ``model.solution`` (#2417)."""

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
from surpyval.univariate.parametric import _optima as table
from surpyval.utils import maximum_check
from surpyval.utils.maximum_check import measure_of
from surpyval.utils.theorems import is_read

X = [4, 7, 9, 12, 15]
SOME = {"c": [0, 0, 1, 0, 1]}
LATE = {"tl": [0, 3, 3, 0, 3]}


def _row(found, name):
    return found.loc[name].to_numpy(dtype=float)


@pytest.fixture(scope="module")
def three():
    return _quietly(sp.Weibull.fit, **THREE)


def test_the_three_peaks_side_by_side(three):
    found = three.solution.compare(at=[100, 5.5])
    assert list(found.columns) == ["fit", 2, 3]
    assert found.columns.name == "optimum"
    assert list(found.index) == [
        # (the relative likelihood right under the likelihood: it stays)
        *("alpha", "beta", "log_likelihood", "relative_likelihood"),
        *("below_best", "in_95_region", "B10", "median", "mean"),
        *("sf(100)", "sf(5.5)"),
    ]
    # (every number from its formula, at the parameters that are listed)
    a, b = _row(found, "alpha"), _row(found, "beta")
    np.testing.assert_allclose(a, [36.233, 679.47, 11.236], rtol=1e-4)
    np.testing.assert_allclose(b, [0.90575, 0.12885, 4.5777], rtol=1e-4)
    below = _row(found, "below_best")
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
        row = _row(found, name)
        np.testing.assert_allclose(row, values, rtol=1e-9, atol=1e-300)
    # (5.99 / 2 is what two parameters allow)
    assert list(found.loc["in_95_region"]) == [True, True, False]


@pytest.mark.parametrize("K, R, N", [(3, 40, 2000), (5, 40, 5000)])
def test_as_many_as_were_built_are_counted(K, R, N):
    model = _quietly(sp.Weibull.fit, **_built(K, R, N))
    assert model.solution.n_optima == K == model.solution.compare().shape[1]


def test_a_fit_with_one_peak_has_one_row():
    model = sp.Weibull.fit(X, **SOME)
    found = model.solution.compare()
    assert list(found.columns) == ["fit"]
    assert found.loc["below_best", "fit"] == 0
    assert found.loc["relative_likelihood", "fit"] == 1
    assert found.loc["mean", "fit"] == pytest.approx(model.mean())


def test_every_estimate_has_a_column():
    model = _quietly(sp.Weibull.fit, [*X, 16, 16], c=[0] * 5 + [1, 1], lfp=1)
    row = model.solution.compare()["fit"]
    assert row["lfp_p"] == model.lfp_p < 1
    # (some never fail)
    assert row["mean"] == np.inf


def test_no_region_with_sampling_weights():
    model = sp.Weibull.fit(X, w=[1.0, 2.0, 1.0, 0.5, 1.0])
    found = model.solution.compare()
    assert found.loc["in_95_region"].isna().all()


@pytest.mark.parametrize("at", ["old", [[1, 2], [3, 4]], [1, np.nan]])
def test_ages_that_are_none_are_refused(at):
    with pytest.raises(ValueError, match="`at` is an age, or a list of ages"):
        sp.Weibull.fit(X).solution.compare(at=at)


@pytest.mark.parametrize(
    "model",
    [
        lambda: sp.Weibull.from_params([10, 2]),
        lambda: sp.ExpoWeibull.fit(X, how="MPS"),
        lambda: sp.GeneralizedF.fit(X),
    ],
)
def test_where_there_is_no_peak_there_is_no_table(model):
    model = _quietly(model)
    assert model.solution.n_optima is None
    with pytest.raises(sp.utils.errors.NotAvailable, match=r"qf\(0.1\)"):
        model.solution.compare()
    count = model.solution.count_optima()
    assert count.number is None and count.why


FIRST = "Proofs That a Fit Has a Solution: Theorems 1, 2 and 3"
LATE_7 = "proofs/truncated: Theorem 7"
NORMAL = "proofs/truncated: Theorems {} and {}"
GAMMA = "proofs/gamma_beta_gompertz: Theorem 7"
GOMPERTZ = f"{GAMMA}; proofs/truncated: Theorem 16"
ONE = "proofs/counting_peaks: Theorems 2 and 19"
COUNTED = "proofs/counting_peaks: Theorems 1, 2, 16, 17 and 18"


@pytest.mark.parametrize(
    "name, data, how, theorem",
    [
        *((n, SOME, "exactly", FIRST) for n in ("Weibull", "LogLogistic")),
        *((n, SOME, "exactly", FIRST) for n in ("Normal", "GumbelLEV")),
        *((n, LATE, "exactly", LATE_7) for n in ("Weibull", "Gumbel")),
        ("Weibull", {**SOME, **LATE}, "exactly", LATE_7),
        ("LogNormal", {"tr": 20}, "exactly", NORMAL.format(2, 8)),
        ("Normal", {**SOME, **LATE}, "exactly", NORMAL.format(7, "8a")),
        ("Gompertz", {**SOME, **LATE}, "exactly", GOMPERTZ),
        (
            "Gamma",
            SOME,
            "exactly",
            "proofs/gamma_beta_gompertz: Theorems 2 and 7",
        ),
        (
            "InverseGaussian",
            SOME,
            "exactly",
            "proofs/gamma_beta_gompertz: Theorems 4 and 7",
        ),
        ("Exponential", {"tr": 40}, "exactly", ONE),
        ("Weibull", {"tr": 20}, "exactly", COUNTED),
        ("GumbelLEV", LATE, "exactly", COUNTED),
        ("LogNormal", {"c": [-1, 0, 1, 0, 1], **LATE}, "at least", ""),
        ("LogLogistic", LATE, "at least", ""),
    ],
)
def test_one_peak_and_how_that_is_known(name, data, how, theorem):
    model = _quietly(getattr(sp, name).fit, X, **data)
    count = model.solution.count_optima()
    assert (count.number, count.how, count.theorem) == (1, how, theorem)
    assert model.solution.n_optima == 1
    assert not theorem or is_read(theorem)
    # (a search is never called a proof)
    known = "checked by Lean)" in str(count)
    assert known == (how != "at least")
    assert ("proven" in str(count)) == count.by_lean


@pytest.mark.parametrize(
    "name, data",
    [
        ("Logistic", {"tr": 20}),
        ("Gamma", {"tr": 20}),
        ("Gamma", {"c": [0, 1, 1, 0, 1]}),
        ("InverseGaussian", LATE),
        ("Weibull", {"fixed": {"beta": 2.0}}),
        ("Weibull", {"lfp": True}),
    ],
)
def test_where_nobody_has_looked_there_is_the_fits_own(name, data):
    model = _quietly(getattr(sp, name).fit, X, **data)
    count = model.solution.count_optima()
    assert model.solution.n_optima == 1 == count.number
    assert str(count) == "at least 1 found, not known whether more"
    assert count.how == "at least" and "no search" in count.why


def test_a_found_failed_row_ends_the_proof_for_late_entry():
    # (``proofs/truncated``, Theorem 9a: there can be two peaks)
    data = {"x": X, "c": [0, 0, -1, 0, 1], "tl": [0, 3, 3, 0, 3]}
    model = _quietly(sp.Weibull.fit, **data)
    assert table.one_at_most(model) == ""
    # (so they are counted, one sample at a time)
    assert model.solution.count_optima().theorem == COUNTED


def test_all_units_seen_late_have_a_best_answer_only_above_the_middle():
    # The mean log age at failure against the middle of the time watched
    # (``proofs/truncated``, Theorem 7), here for a Gumbel
    x, tl = np.array([5.0, 6.0, 9.0]), np.array([1.0, 2.0, 1.0])
    above = np.mean(x) > np.sum(x**2 - tl**2) / (2 * np.sum(x - tl))
    model = _quietly(sp.Gumbel.fit, x, tl=tl)
    assert above and model.solution.count_optima().how == "exactly"
    # Failures early in long windows with a unit that runs on: none
    x, c = np.array([1.5, 2.5, 30.0]), [0, 0, 1]
    assert np.mean(x[:2]) < np.sum(x**2 - tl**2) / (2 * np.sum(x - tl))
    data = sp.SurpyvalData(x, c, tl=tl)

    class Model:
        dist, surv_data = sp.Gumbel, data

    assert not table._late_entry_has_a_best(Model)


def test_a_law_of_the_users_own_is_not_counted_by_ours():
    own = type("Mine", (type(sp.Weibull),), {"__module__": "mine"})("Weibull")
    assert _quietly(own.fit, X).solution.count_optima().how == "at least"


def test_the_number_is_saved(three):
    back = type(three).from_dict(json.loads(json.dumps(three.to_dict())))
    assert (
        back.solution.n_optima == 3
        and str(back.solution.count_optima()) == "at least 3 found"
    )
    rows = ["alpha", "beta", "below_best", "mean", "sf(100)"]
    np.testing.assert_allclose(
        back.solution.compare(100).loc[rows].astype(float),
        three.solution.compare(100).loc[rows].astype(float),
    )
    # one known by its rows alone, saved with them and without
    model = sp.Weibull.fit(X)
    for with_data in (True, False):
        saved = model.to_dict(with_data=with_data)
        assert ("optima" in saved) == (not with_data)
        back = type(model).from_dict(json.loads(json.dumps(saved)))
        assert back.solution.n_optima == 1
        # (as sure as it was, and never that there can be more)
        count = back.solution.count_optima()
        assert count[:2] == (1, "exactly") and count.theorem == FIRST
        assert "1, and no more by a theorem" in str(back.solution)
        again = type(model).from_dict(back.to_dict())
        count = again.solution.count_optima()
        assert count[:2] == (1, "exactly") and count.theorem == FIRST
    # (a file of an earlier version)
    saved.pop("optima")
    old = type(model).from_dict(saved)
    count = old.solution.count_optima()
    assert count.how == "at least" and "without its data" in count.why


def test_in_another_unit(three):
    days = three.rescale_time(24.0)
    assert days.solution.n_optima == 3
    one, other = three.solution.compare(48), days.solution.compare(2)
    np.testing.assert_allclose(_row(other, "mean") * 24, _row(one, "mean"))
    np.testing.assert_allclose(_row(other, "sf(2)"), _row(one, "sf(48)"))
    below = _row(other, "below_best"), _row(one, "below_best")
    np.testing.assert_allclose(*below)


def test_nothing_is_said_of_parameters_that_were_changed(three):
    for model in (type(three).from_dict(three.to_dict()), sp.Weibull.fit(X)):
        model.params = np.array([30.0, 1.0])
        said = model.solution
        assert (said.status, said.gap) == ("unknown", None)
        assert said.n_optima is None and said.optima is None
        assert "changed" in str(said.count_optima())
        assert said.check().status in ("exists", "not known")
        with pytest.raises(sp.utils.errors.NotAvailable, match="changed"):
            said.compare()
        # (nor of a model that is saved then, however often)
        for _ in range(2):
            saved = json.loads(json.dumps(model.to_dict()))
            assert saved["optima"]["number"] is None
            assert "other_peaks" not in saved
            model = type(model).from_dict(saved)
            again = model.solution
            assert again.status == "unknown" and again.n_optima is None
            assert "changed" in str(again.count_optima())


def test_a_model_is_saved_whatever_a_proof_does(monkeypatch):
    def fails(model):
        raise ZeroDivisionError("a bug in a proof")

    model = sp.Weibull.fit(X)
    monkeypatch.setattr(table, "existence", fails)
    assert "optima" not in model.to_dict(with_data=False)


def test_the_warning_names_the_table():
    with pytest.warns(UserWarning, match=r"model.solution.compare\(\)"):
        sp.Weibull.fit(**THREE)


def test_the_number_costs_a_fit_nothing(monkeypatch):
    def refuse(*args):
        raise AssertionError("counted")

    for name in ("one_at_most", "known_of"):
        monkeypatch.setattr(table, name, refuse)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.Weibull.fit(X, tr=20)


def _regression():
    Z = [[0.0], [1.0], [0.0], [1.0], [1.0]]
    return sp.WeibullPH.fit(X, Z)


MODELS = {
    "one sample": lambda: sp.Weibull.fit(X),
    "another measure": lambda: sp.Weibull.fit(X, how="MPS"),
    "given": lambda: sp.Weibull.from_params([10, 2]),
    "ran off": lambda: sp.GeneralizedF.fit(X),
    "regression": _regression,
    "Cox": lambda: sp.CoxPH.fit(X, [[0.0], [1.0], [0.0], [1.0], [1.0]]),
    "recurrent": lambda: sp.CrowAMSAA.fit(X),
    "a curve": lambda: sp.KaplanMeier.fit(X),
    "a posterior": lambda: sp.Exponential.fit_bayes(X),
}


@pytest.mark.parametrize("name", MODELS)
def test_every_model_has_one_and_it_says_what_the_model_says(name):
    model = _quietly(MODELS[name])
    said = model.solution
    if not hasattr(model, "maximum"):
        assert said.status == "not applicable"
        assert said.gap is said.exists is said.optima is said.n_optima is None
        assert str(said).startswith("No solution")
        return
    assert said.status == model.maximum
    assert said.gap == getattr(model, "maximum_gap", None)
    assert said.exists is model.maximum_exists
    assert said.measure == measure_of(model)
    count = said.count_optima()
    if name in ("Cox", "recurrent", "a curve"):
        # (the fit's own, and nobody has looked for others)
        assert str(count) == "at least 1 found, not known whether more"
        assert said.n_optima == 1
    else:
        assert count.how in ("exactly", "at most", "not known")
    assert str(said).startswith(
        "No solution" if said.measure is None else "Solution of a fit by"
    )
    if said.measure is None:
        assert said.optima is None
    elif model.maximum == "no finite maximum":
        assert said.optima == []
    if name == "one sample":
        assert said.check() == model.maximum_check()
    elif name == "regression":
        assert list(said.compare().columns) == ["fit"]
    elif name in ("Cox", "recurrent", "a curve"):
        with pytest.raises(sp.utils.errors.NotAvailable, match="no table|by"):
            said.compare()


def test_nothing_is_kept_on_the_model():
    model = sp.Weibull.fit(X)
    before, saved = set(vars(model)), model.to_dict()
    print(model.solution, model.solution.n_optima)
    assert set(vars(model)) == before and model.to_dict() == saved


def test_the_print(three):
    lines = str(three.solution).splitlines()
    assert lines[1:3] == [
        "  Status             : verified",
        "  Best answer exists : yes, worked out",
    ]
    assert lines[-2].endswith("there can be more: count_optima() counts them")
    assert lines[-1] == (
        "The next has a relative likelihood of 0.50: compare() sets them side "
        "by side."
    )
    assert "1, and no more by a theorem" in str(sp.Weibull.fit(X).solution)
    ran_off = _quietly(sp.GeneralizedF.fit, X)
    assert "ended at none" in str(ran_off.solution)


def test_that_there_is_a_best_is_called_proven_only_by_lean(monkeypatch):
    solution = sp.Weibull.fit(X).solution
    assert "Best answer exists : yes, proven" in str(solution)
    monkeypatch.setattr(maximum_check, "is_by_lean", lambda *a: False)
    assert "Best answer exists : yes, worked out" in str(solution)


@pytest.mark.parametrize(
    "name, how, status",
    [
        ("Weibull", "MPP", "the fit is the best"),
        ("Weibull", "MSE", "the fit is the best"),
        ("Gamma", "MOM", "worked out directly, no search"),
        ("Weibull", "MPS", "verified"),
        ("Weibull", "MOM", "worked out directly, no search"),
    ],
)
def test_a_fit_by_another_measure_says_how_it_was_found(name, how, status):
    said = getattr(sp, name).fit(X, how=how).solution
    # (a fit by spacings can be proven the best of its own measure)
    by_spacings = how == "MPS"
    one = by_spacings or (name, how) == ("Weibull", "MOM")
    assert said.status == ("verified" if by_spacings else "not applicable")
    lines = str(said).splitlines()
    assert lines[0] == f"Solution of a fit by {how}"
    assert lines[1] == f"  Status             : {status}"
    # (Lean has the line of a probability plot)
    known = "proven" if how == "MPP" else "worked out"
    assert lines[2] == f"  Best answer exists : yes, {known}"
    found = "1, and no more by a theorem" if one else "not known"
    assert lines[-1] == f"  Optima             : {found}"
    assert (said.count_optima().how == "exactly") == one
    assert said.n_optima == (1 if one else None)


@pytest.mark.parametrize("data", [{}, SOME, {"tl": 3}, {"tr": 20}])
@pytest.mark.parametrize("name", ["Weibull", "Gumbel", "Normal"])
def test_no_theorem_of_the_likelihood_is_used_for_spacings(name, data):
    model = _quietly(getattr(sp, name).fit, X, how="MPS", **data)
    count = model.solution.count_optima()
    # (without a window there is one of the product of spacings)
    own = {**data, "how": "MPS"}.keys() <= {"how", "c"}
    assert count.how == ("exactly" if own else "at least")
    assert count.theorem == (table._SPACINGS if own else "")


def test_what_it_is_within_is_never_claimed_too_small():
    # (a gap of 1.4e-05, with weights in the thousands)
    model = _quietly(sp.Weibull.fit, X, w=[1000, 2000, 1000, 500, 1000])
    line = next(v for v in str(model.solution).splitlines() if "Within" in v)
    assert float(line.split(":")[1].split("of")[0]) >= model.maximum_gap


def test_an_offset_of_a_probability_plot_is_searched_for():
    x = [14, 17, 19, 22, 25, 40]
    model = sp.Weibull.fit(x, how="MPP", offset=True)
    assert "  Status             : the fit is the best" in str(model.solution)
    # (where nothing is proven of it)
    model._proof = None
    assert "its offset found by a search" in str(model.solution)
