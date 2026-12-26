"""Every penalised fit keeps the same contract (the second wave: Fine-Gray,
Lin and Ying's additive hazards, the semi-parametric proportional odds
model, the parametric shared frailty and the parametric fits with
time-varying covariates).

Each case in :data:`CASES` is one penalised fit on a small seeded data
set, and each test checks one property of it:

- **no inference**: the covariance and standard errors refuse, saying the
  model was fitted with a penalty, and the summary's standard errors are
  ``nan`` (principle 17, the every-bound rule);
- **saving**: the model restored from its JSON dictionary has the same
  penalty and predictions, and still refuses;
- **pickling**: likewise through ``pickle``;
- **row order**: the fit does not depend on the order of the rows;
- **covariate units**: with ``standardise=True`` a covariate given in
  other units changes its coefficient by the factor and nothing else;
- **time units**: the coefficients are log ratios and do not change with
  the unit of time, except Lin and Ying's, rates, which are divided by
  the factor (the penalty is put on them in the unit of the mean
  follow-up);
- **large penalty**: a lasso penalty large enough sets every coefficient
  to 0, and the fit says it reached its minimum.

The references and optimality conditions of each fit are in
``univariate/regression/test_penalised_second_wave.py``.
"""

import importlib
import inspect
import json
import pickle
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.tests.conformance.registry import CASES as MODELS

REFUSED = "fitted with a penalty"


@dataclass
class PenalisedCase:
    name: str
    #: The rows: a dict of the fit's data arguments
    data: Callable[[], dict]
    #: fit(rows, **options) -> model
    fit: Callable[..., Any]
    #: The covariates' key in the rows, and the time keys
    Z: str = "Z"
    times: tuple = ("x",)
    #: Whether the coefficients are rates (1 / time)
    rates: bool = False
    #: The predictions a restored model must give
    predict: Callable[[Any, dict], Any] = lambda m, d: None
    #: model -> its coefficients
    coefficients: Callable[[Any], Any] = field(
        default=lambda m: np.asarray(m.beta, dtype=float)
    )


def _competing():
    rng = np.random.default_rng(31)
    Z = rng.normal(size=(150, 3))
    t_a = rng.exponential(1 / (0.1 * np.exp(0.7 * Z[:, 0])))
    t_b = rng.exponential(1 / 0.05, 150)
    t_c = rng.uniform(0, 20, 150)
    x = np.minimum(np.minimum(t_a, t_b), t_c)
    e = np.where(
        t_c < np.minimum(t_a, t_b), None, np.where(t_a < t_b, "a", "b")
    )
    return {"x": x, "Z": Z, "e": e.astype(object)}


def _survival():
    rng = np.random.default_rng(32)
    Z = rng.normal(size=(150, 3))
    t = 10 * rng.weibull(1.5, 150) * np.exp(-0.5 * Z[:, 0])
    u = rng.uniform(0, 20, 150)
    return {"x": np.minimum(t, u), "Z": Z, "c": (u < t).astype(int)}


def _additive():
    rng = np.random.default_rng(33)
    Z = rng.normal(size=(150, 3))
    t = rng.exponential(1 / (0.2 + 0.05 * Z[:, 0]))
    u = rng.uniform(0, 15, 150)
    return {"x": np.minimum(t, u), "Z": Z, "c": (u < t).astype(int)}


def _frailty():
    rng = np.random.default_rng(34)
    groups = np.repeat(np.arange(25), 6)
    w = rng.gamma(2.0, 0.5, 25)[groups]
    Z = rng.normal(size=(150, 3))
    H = rng.exponential(1, 150) / (w * np.exp(0.5 * Z[:, 0]))
    return {"x": 10 * H**0.5, "Z": Z, "groups": groups}


def _start_stop():
    rng = np.random.default_rng(35)
    n = 120
    z = rng.normal(size=n)
    T = rng.weibull(2.0, n) * 5 * np.exp(-0.5 * z)
    other = rng.normal(size=(n, 2))
    i = np.repeat(np.arange(n), 2)
    xl = np.column_stack([0 * T, T / 2]).ravel()
    xr = np.column_stack([T / 2, T]).ravel()
    c = np.tile([1, 0], n)
    Z = np.column_stack([np.column_stack([z, z + 0.5]).ravel(), other[i]])
    return {"i": i, "xl": xl, "xr": xr, "c": c, "Z": Z}


def _tvc_case(fitter):
    return PenalisedCase(
        f"{fitter}.fit_tvc_penalised",
        _start_stop,
        lambda d, **kw: getattr(sp, fitter)._fit_tvc_penalised(
            d["i"], d["xl"], d["xr"], d["c"], d["Z"], **kw
        ),
        times=("xl", "xr"),
        predict=lambda m, d: m.sf([1.0, 3.0], d["Z"][:2]),
        coefficients=lambda m: np.asarray(m.params, dtype=float)[2:],
    )


CASES = [
    PenalisedCase(
        "FineGray.fit_penalised",
        _competing,
        lambda d, **kw: sp.FineGray._fit_penalised(
            d["x"], d["Z"], d["e"], event="a", **kw
        ),
        predict=lambda m, d: m.cif([2.0, 5.0], d["Z"][:2]),
    ),
    PenalisedCase(
        "AdditiveHazards.fit_penalised",
        _additive,
        lambda d, **kw: sp.AdditiveHazards._fit_penalised(
            d["x"], d["Z"], c=d["c"], **kw
        ),
        rates=True,
        predict=lambda m, d: m.sf([2.0, 5.0], d["Z"][:2]),
    ),
    PenalisedCase(
        "ProportionalOdds.fit_penalised",
        _survival,
        lambda d, **kw: sp.ProportionalOdds._fit_penalised(
            d["x"], d["Z"], c=d["c"], **kw
        ),
        predict=lambda m, d: m.sf([2.0, 5.0], d["Z"][:2]),
    ),
    PenalisedCase(
        "WeibullFrailty.fit_penalised",
        _frailty,
        lambda d, **kw: sp.WeibullFrailty._fit_penalised(
            d["x"], d["Z"], groups=d["groups"], **kw
        ),
        predict=lambda m, d: m.sf([5.0, 10.0], d["Z"][0]),
    ),
    _tvc_case("WeibullPH"),
    _tvc_case("WeibullPO"),
    _tvc_case("WeibullAFT"),
]
IDS = [case.name for case in CASES]
OPTIONS = dict(penalizer=0.03, l1_ratio=0.5)


def _fit(case, data=None, **kw):
    return case.fit(case.data() if data is None else data, **{**OPTIONS, **kw})


@pytest.fixture(scope="module")
def fitted():
    return {case.name: _fit(case) for case in CASES}


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_no_inference(case, fitted):
    model = fitted[case.name]
    assert model.maximum == "not proven"
    for call in (model.covariance, model.standard_errors):
        with pytest.raises(ValueError, match=REFUSED):
            call()
    assert np.all(np.isnan(np.asarray(model.summary()["se(coef)"], float)))
    assert "Penalty" in repr(model)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_saving(case, fitted):
    model = fitted[case.name]
    data = case.data()
    restored = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert restored.penalty.to_dict() == model.penalty.to_dict()
    np.testing.assert_allclose(
        case.predict(restored, data), case.predict(model, data), rtol=1e-12
    )
    with pytest.raises(ValueError, match=REFUSED):
        restored.covariance()


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_pickling(case, fitted):
    model = fitted[case.name]
    data = case.data()
    copy = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        case.predict(copy, data), case.predict(model, data)
    )
    with pytest.raises(ValueError, match=REFUSED):
        copy.covariance()


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_row_order(case, fitted):
    data = case.data()
    rows = len(data[case.Z])
    order = np.random.default_rng(7).permutation(rows)
    shuffled = {k: np.asarray(v)[order] for k, v in data.items()}
    np.testing.assert_allclose(
        case.coefficients(_fit(case, shuffled)),
        case.coefficients(fitted[case.name]),
        rtol=1e-7,
        atol=1e-10,
    )


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_covariate_units(case, fitted):
    data = case.data()
    data[case.Z] = data[case.Z] * np.array([10.0, 1.0, 1.0])
    expected = case.coefficients(fitted[case.name]) / np.array([10.0, 1, 1])
    np.testing.assert_allclose(
        case.coefficients(_fit(case, data)), expected, rtol=1e-6, atol=1e-10
    )


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_time_units(case, fitted):
    data = case.data()
    for key in case.times:
        data[key] = 24.0 * np.asarray(data[key], dtype=float)
    expected = case.coefficients(fitted[case.name])
    if case.rates:
        expected = expected / 24.0
    np.testing.assert_allclose(
        case.coefficients(_fit(case, data)), expected, rtol=1e-6, atol=1e-12
    )


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_large_lasso_penalty_sets_every_coefficient_to_zero(case):
    model = _fit(case, penalizer=1e3, l1_ratio=1.0)
    assert model.maximum == "not proven"
    np.testing.assert_array_equal(case.coefficients(model), 0.0)


def _named_kinds(case, model, name, **options):
    """The kinds of bound that the refusal of ``name`` with ``options``
    says to use, or None where it gives a bound."""
    method = getattr(model, name)
    needed = {"x": 5.0, "p": 0.1, "tau": 5.0, "given": 1.0, "name": "coef_0"}
    asked = {
        k: needed.get(k)
        for k, p in inspect.signature(method).parameters.items()
        if k in needed and p.default is inspect.Parameter.empty
    }
    if "Z" in inspect.signature(method).parameters:
        asked["Z"] = np.zeros(np.size(case.coefficients(model)))
    try:
        method(**asked, **options)
    except ValueError as error:
        return set(re.findall(r"method='(\w+)'", str(error)))
    return None


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_no_refusal_of_a_bound_names_another_refused(case, fitted):
    # FineGray's Wald bound was sent to the bootstrap, refused as well
    model = fitted[case.name]
    for name in ("cb", "quantile_cb", "mean_cb", "param_cb", "cs_cb"):
        method = getattr(model, name, None)
        if (
            method is None
            or "method" not in inspect.signature(method).parameters
        ):
            continue
        for kind in ("wald", "lr", "bootstrap"):
            named = _named_kinds(case, model, name, method=kind) or ()
            for other in named:
                again = _named_kinds(case, model, name, method=other)
                assert again is None, f"{name}: {kind} -> {other}"


# ---------------------------------------------------------------------------
# A fit that takes no penalty
# ---------------------------------------------------------------------------
def _fits():
    """Every registered fitter whose ``fit`` takes covariates, by name."""
    out = {}
    for case in MODELS:
        for path in case.fitters:
            module, _, name = path.rpartition(".")
            fitter = getattr(importlib.import_module(module), name)
            fit = getattr(fitter, "fit", None)
            if fit and "Z" in inspect.signature(fit).parameters:
                out[name] = fitter
    return out


def _penalises(fitter):
    return "penalizer" in inspect.signature(fitter.fit).parameters


#: Trees have no coefficients, and Python's own refusal of the argument.
NO_COEFFICIENTS = ("RandomSurvivalForest", "SurvivalTree")


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name, fitter in _fits().items()
        if not _penalises(fitter) and name not in NO_COEFFICIENTS
    ),
)
def test_a_fit_without_a_penalty_says_which_take_one(name):
    # "got an unexpected keyword argument 'penalizer'"
    fits = _fits()
    fitter = fits[name]
    for given in ({"penalizer": 0.1}, {"penalizer": 0.1, "l1_ratio": 1.0}):
        with pytest.raises(ValueError, match="no penalised fit of") as said:
            fitter.fit([1.0, 2.0, 3.0], **given)
        text = str(said.value)
        assert f"{name}.fit does not take {', '.join(given)} " in text
        others = [
            other
            for other in fits
            if other != name and re.search(rf"\b{other}\b", text)
        ]
        assert others or "PanelMultiState" in name, text
        assert all(_penalises(fits[other]) for other in others), others


@pytest.mark.parametrize("name", ["WeibullAH", "CoxFrailty", "RankAFT"])
def test_nor_does_its_fit_from_a_frame(name):
    df = pd.DataFrame({"x": [1.0, 2, 3, 4], "z": [0.0, 1, 0, 1]})
    fit = getattr(sp, name).fit_from_df
    groups = {"group_col": "z"} if name == "CoxFrailty" else {}
    with pytest.raises(ValueError, match="fit_from_df does not take penal"):
        fit(df, "x", Z_cols="z", penalizer=0.1, **groups)
