"""``model.solution`` of a parametric regression: how many optima its
likelihood has, and what each says (#2417)."""

import json

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.tests.univariate.regression.test_every_peak import (
    THREE,
    _quietly,
    _two_groups,
)
from surpyval.univariate.regression import AcceleratedLife, Power, _optima
from surpyval.utils.theorems import is_read

X = [4, 7, 9, 12, 15, 19, 22, 30]
Z = [0, 1, 0, 1, 0, 1, 1, 0]
SOME = {"c": [0, 0, 1, 0, 0, 1, 0, 0]}
LATE = {"tl": [0, 3, 3, 0, 3, 5, 0, 0]}
TEN = "proofs/truncated_regressions: Theorem 10"
SIX, SEVEN = (f"proofs/regressions: Theorem {k}" for k in (6, 7))


@pytest.fixture(scope="module")
def three():
    return _quietly(sp.WeibullPH.fit, **_two_groups(THREE))


def _row(found, name):
    return found.loc[name].to_numpy(dtype=float)


def test_the_three_peaks_of_two_groups_side_by_side(three):
    found = three.solution.compare(at=[100], Z=[1])
    assert list(found.columns) == ["fit", 2, 3]
    assert list(found.index) == [
        *("alpha", "beta", "coef_0", "log_likelihood"),
        *("relative_likelihood", "below_best", "in_95_region"),
        *("B10", "median", "mean", "sf(100)"),
    ]
    a, b, g = (_row(found, name) for name in ("alpha", "beta", "coef_0"))
    np.testing.assert_allclose(b, [0.90575, 0.12885, 4.5777], rtol=1e-4)
    # (each from its formula at Z = 1)
    hazard = np.exp(g) * (100 / a) ** b
    np.testing.assert_allclose(_row(found, "sf(100)"), np.exp(-hazard))
    median = a * (np.log(2) * np.exp(-g)) ** (1 / b)
    np.testing.assert_allclose(_row(found, "median"), median, rtol=1e-9)
    # (7.81 / 2 is what three parameters allow)
    assert list(found.loc["in_95_region"]) == [True, True, False]
    assert three.solution.n_optima == 3 == len(three.solution.optima)
    assert str(three.solution.count_optima()) == "at least 3 found"


def test_without_covariates_the_table_has_no_lives(three):
    found = three.solution.compare()
    assert list(found.index)[-1] == "in_95_region"
    with pytest.raises(ValueError, match="give them too, one row"):
        three.solution.compare(at=100)
    with pytest.raises(ValueError, match="got 2 rows"):
        three.solution.compare(at=100, Z=[[0], [1]])
    with pytest.raises(ValueError, match="has no covariates"):
        sp.Weibull.fit(X).solution.compare(Z=[1])


def test_covariates_by_their_names():
    frame = pd.DataFrame({"x": X, "stress": Z})
    model = sp.WeibullPH.fit_from_df(frame, x_col="x", Z_cols=["stress"])
    one = model.solution.compare(10, Z=pd.DataFrame({"stress": [1]}))
    other = model.solution.compare(10, Z=[1])
    assert "stress" in one.index
    pd.testing.assert_frame_equal(one, other)


@pytest.mark.parametrize(
    "fitter, data, theorem",
    [
        *((n, d, TEN) for n in ("WeibullPH",) for d in ({}, SOME, LATE)),
        ("WeibullAFT", {**SOME, **LATE}, TEN),
        ("LogNormalAFT", {"tr": 60}, TEN),
        ("LogisticPO", SOME, TEN),
        ("ExponentialPH", SOME, SIX),
        ("Gompertz", {**SOME, **LATE}, SEVEN),
        # Not covered: one peak is not known
        ("WeibullPH", {"tr": 60}, ""),
        ("LogNormalAFT", {**SOME, **LATE}, ""),
        ("LogisticPO", LATE, ""),
        ("Gompertz", {"tr": 60}, ""),
        ("Gompertz", {"c": [0, 0, -1, 0, 0, 1, 0, 0]}, ""),
        ("WeibullPO", {}, ""),
        ("WeibullPH", {"fixed": {"beta": 1.2}}, ""),
        ("WeibullPH", {"penalizer": 0.1}, ""),
        ("WeibullPH", {"w": np.arange(1.0, 9.0)}, ""),
    ],
)
def test_one_at_most_by_the_rows_and_the_rank(fitter, data, theorem):
    fit = sp.PH(sp.Gompertz) if fitter == "Gompertz" else getattr(sp, fitter)
    model = _quietly(fit.fit, X, Z, **data)
    assert _optima.one_at_most(model) == theorem
    assert not theorem or is_read(theorem)
    count = model.solution.count_optima()
    assert (count.how in ("exactly", "at most")) == bool(theorem)
    if theorem:
        assert model.solution.n_optima == 1 == count.number


def test_an_exponential_seen_late_has_one_once_that_is_read(monkeypatch):
    model = sp.ExponentialPH.fit(X, Z, **SOME, **LATE)
    new = "proofs/truncated_regressions: Corollary 13"
    was = _optima.is_read
    monkeypatch.setattr(_optima, "is_read", lambda t: t == new or was(t))
    assert _optima.one_at_most(model) == new
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "exactly")
    page = "proofs/truncated_regressions"
    assert count.theorem == f"{page}: Corollary 13; {page}: Theorem 8"
    assert model.to_dict()["optima"]["theorem"] == count.theorem
    monkeypatch.setattr(_optima, "is_read", lambda t: t != new and was(t))
    model._optima_proven = None
    assert model.solution.count_optima().how == "at least"
    # (nor with a unit known only to have failed)
    c = [0, 0, -1, 0, 0, 1, 0, 0]
    model = _quietly(sp.ExponentialPH.fit, X, Z, c=c, **LATE)
    monkeypatch.setattr(_optima, "is_read", lambda t: True)
    assert _optima.one_at_most(model) == ""


def test_full_rank_is_of_the_covariates_and_a_constant():
    z = np.arange(6.0)
    assert _optima._full_rank(z) and _optima._full_rank(z, z**2)
    assert not _optima._full_rank(np.ones(6))
    assert not _optima._full_rank(z, 2 * z + 1)
    assert not _optima._full_rank(z, z * (1 + 1e-12))
    # (in any units)
    assert _optima._full_rank(1e9 + z, 1e-9 * z**2)


def test_two_ages_looked_at_that_one_law_explains_are_not_one_peak():
    """``truncated_regressions``, Theorem 10 (c): without a known age the
    covariates and the ages must not hang together."""

    def theorem(x, z):
        c = [-1, 1] * (len(x) // 2)
        # (of these rows, whatever a fit to them reaches)
        fitted = sp.WeibullPH.fit([1, 2, 3, 5], [0, 1, 0, 1])
        fitted.data = _quietly(sp.WeibullPH.fit, x, z, c=c).data
        return _optima.one_at_most(fitted)

    z = [0, 0, 0, 0, 1, 1, 1, 1]
    assert theorem([3, 2, 6, 4, 4, 3, 9, 5], z) == TEN
    # (one age looked at in each group: the shape is free)
    with pytest.raises(ValueError):
        theorem([3, 3, 3, 3, 5, 5, 5, 5], z)


def test_it_is_saved_and_forgotten_when_changed(three):
    back = type(three).from_dict(json.loads(json.dumps(three.to_dict())))
    assert back.solution.n_optima == 3
    pd.testing.assert_frame_equal(
        back.solution.compare(9, [1]).astype(float),
        three.solution.compare(9, [1]).astype(float),
    )
    back.params = np.array([30.0, 1.0, 0.0])
    assert back.solution.n_optima is None
    assert back.solution.status == "unknown"
    saved = back.to_dict()
    assert saved["optima"]["number"] is None and "other_peaks" not in saved
    assert type(three).from_dict(saved).solution.status == "unknown"
    other = three.with_params([30.0, 1.0, 0.0])
    assert other.solution.n_optima is None


def test_one_known_by_a_theorem_is_so_when_it_is_read_back():
    model = sp.WeibullPH.fit(X, Z, **SOME)
    # (no proof is made to save a model)
    assert "optima" not in model.to_dict()
    unasked = type(model).from_dict(model.to_dict()).solution.count_optima()
    assert unasked[:2] == (1, "at least")
    model.solution.count_optima()
    back = type(model).from_dict(json.loads(json.dumps(model.to_dict())))
    count, again = (m.solution.count_optima() for m in (model, back))
    assert again[:2] == count[:2] == (1, "exactly")
    assert again.theorem == count.theorem
    assert "1, and no more by a theorem" in str(back.solution)


HISTORY = {
    "i": [1, 1, 2, 2, 3, 3, 4, 5, 6],
    "xl": [0, 3, 0, 2, 0, 5, 0, 0, 0],
    "xr": [3, 7, 2, 9, 5, 12, 6, 8, 15],
    "c": [1, 0, 1, 0, 1, 1, 0, 0, 1],
    "Z": [0, 1, 1, 0, 0, 1, 1, 0, 1],
}


@pytest.mark.parametrize(
    "fitter, theorem",
    [("WeibullPH", TEN), ("WeibullAFT", ""), ("ExponentialAFT", "")],
)
def test_covariates_that_change_leave_only_hazards_in_rows(
    fitter, theorem, monkeypatch
):
    """Under an accelerated failure time a piece of a unit's history starts
    at an age that depends on the coefficients: no theorem is of such rows."""
    model = _quietly(getattr(sp, fitter).fit_tvc, **HISTORY)
    was = _optima.is_read
    monkeypatch.setattr(
        _optima, "is_read", lambda t: "Corollary 13" in t or was(t)
    )
    assert _optima.one_at_most(model) == theorem


def test_a_model_without_a_search_gives_one_answer():
    for model in (
        sp.CoxPH.fit(X, Z),
        _quietly(sp.WeibullAFT.fit_tvc, **HISTORY),
    ):
        said, count = model.solution, model.solution.count_optima()
        assert said.n_optima == 1 == count.number == len(said.optima)
        assert str(count) == "at least 1 found, not known whether more"
        assert "Optima             : 1 found, not known" in str(said)


@pytest.mark.parametrize("how", ["MOM", "MPS"])
@pytest.mark.parametrize("fitter", ["WeibullPH", "WeibullAFT", "LogNormalAFT"])
def test_no_theorem_of_the_likelihood_is_used_for_another_measure(fitter, how):
    fitter = getattr(sp, fitter)
    assert _optima.one_at_most(_quietly(fitter.fit, X, Z)) == TEN
    model = _quietly(fitter.fit, X, Z, how=how)
    assert _optima.one_at_most(model) == ""
    # (whatever its state is called)
    model.maximum = "verified"
    assert not model.solution.count_optima().theorem


@pytest.mark.parametrize("row", [[0, 1], [], [[0, 1]]])
def test_covariates_that_the_model_cannot_read_are_refused(row):
    model = sp.WeibullPH.fit(X, Z)
    with pytest.raises(ValueError, match="The model has 1 covariate"):
        model.solution.compare(at=5, Z=row)
    with pytest.raises(ValueError, match="The model has 1 covariate"):
        model.solution.compare(Z=row)


def test_a_frame_for_a_model_of_arrays_is_refused_as_by_the_model():
    model, row = sp.WeibullPH.fit(X, Z), pd.DataFrame({"a": [1.0]})
    with pytest.raises(ValueError) as own:
        model.sf([5.0], row)
    with pytest.raises(ValueError) as told:
        model.solution.compare(at=5, Z=row)
    assert str(told.value) == str(own.value)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_covariate_that_is_missing_is_refused(value):
    named = pd.DataFrame({"x": X, "load": Z})
    for model, row in (
        (sp.WeibullPH.fit(X, Z), [value]),
        (
            sp.WeibullPH.fit_from_df(named, x_col="x", Z_cols="load"),
            pd.DataFrame({"load": [value]}),
        ),
    ):
        with pytest.raises(ValueError, match="missing or not finite"):
            model.solution.compare(at=5, Z=row)


def test_the_life_of_an_accelerated_life_model_has_no_row_of_its_own():
    stress = np.array([1.0, 2, 1, 2, 3, 3, 1, 2])
    model = _quietly(AcceleratedLife(sp.Weibull, Power).fit, X, stress)
    assert model.life_parameter == "alpha"
    found = model.solution.compare(at=5, Z=[2.0])
    assert "alpha" not in found.index
    assert list(found.index)[: len(model.params) - 1] == [
        name for name in model.parameter_names if name != "alpha"
    ]
    assert found.loc["sf(5)", "fit"] == pytest.approx(
        float(model.sf([5.0], [2.0])[0])
    )


def test_one_that_is_proven_by_its_count_is_said_to_be_there():
    model = sp.ExponentialPH.fit(X, Z)
    assert model.solution.count_optima().how == "exactly"
    assert "Best answer exists : yes, worked out" in str(model.solution)
