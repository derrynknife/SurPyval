"""Landmark data, the landmark Cox models and their dynamic predictions.

The comparison with R (``dynpred``'s landmark data, ``coxph(... +
cluster(id))``'s supermodels and ``survfit``'s predictions) is in
``tests/reference/test_landmark.py``; the coverage of the robust
intervals is in ``tests/calibration/test_coverage_landmark.py``.
"""

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from surpyval import (
    CoxPH,
    ItemLifetime,
    KaplanMeier,
    LandmarkCox,
    Measurements,
    StepSchedule,
    SurpyvalData,
    landmark,
    landmark_kaplan_meier,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _switching(n=150, seed=3):
    """Units with a fixed z1 and a covariate that switches 0 -> 1."""
    rng = np.random.default_rng(seed)
    items = []
    for u in range(n):
        z1 = float(rng.uniform() < 0.5)
        # a fifth of the units start switched
        v = 0.0 if rng.uniform() < 0.2 else round(rng.exponential(3.0), 2)
        v += 0.01 if v else 0.0
        rate = 0.2 * np.exp(0.5 * z1)
        t = rng.exponential(1 / rate)
        if t > v:
            t = v + rng.exponential(1 / (rate * np.exp(0.8)))
        cens = rng.uniform(4, 10)
        time = round(float(min(t, cens)), 2) + 0.005
        outcome = {"observed": time} if t <= cens else {"right_censored": time}
        items.append(
            ItemLifetime(
                u,
                **outcome,
                covariates={"z1": z1},
                time_varying_covariates=(
                    StepSchedule.from_changepoints([0, v], [0, 1])
                    if v
                    else StepSchedule.from_changepoints([0], [1])
                ),
            )
        )
    return SurpyvalData.from_items(items)


LIFE = _switching()


# -- the landmark data --------------------------------------------------------


def test_landmark_keeps_units_at_risk_and_cuts_at_the_horizon():
    life = SurpyvalData(
        x=[1.5, 6, 4, 9],
        c=[0, 0, 1, 0],
        Z=[[1], [0], [1], [0]],
        i=["a", "b", "c", "d"],
        covariate_names=["z"],
    )
    data = landmark(life, at=2, horizon=3)
    assert list(data.i) == ["b", "c", "d"]
    assert_allclose(data.x, [5, 4, 5])
    # b fails at 6, after the horizon 5: censored there
    assert_allclose(data.c, [1, 1, 1])
    assert_allclose(data.tl, 2)
    assert data.covariate_names == ["z"]
    assert data.attributes[0] == {"i": "b", "L": 2.0}


def test_landmark_change_at_the_landmark_is_known():
    schedule = StepSchedule.from_changepoints([0, 2], [0, 1])
    life = SurpyvalData.from_items(
        [ItemLifetime("a", observed=5, time_varying_covariates=schedule)]
    )
    assert landmark(life, at=2, horizon=3).Z[0, 0] == 1
    assert landmark(life, at=1.99, horizon=3).Z[0, 0] == 0


def test_landmark_late_entry_is_not_at_risk_before_it():
    life = SurpyvalData(x=[5, 6], c=[0, 0], tl=[0, 3], Z=[[0], [1]])
    assert len(landmark(life, at=2, horizon=3).x) == 1
    assert len(landmark(life, at=3, horizon=3).x) == 2


def test_stacked_adds_the_landmark_and_interactions():
    life = SurpyvalData(x=[1.5, 6, 4], c=[0, 0, 1], Z=[[1], [0], [1]])
    data = landmark(life, at=[0, 2], horizon=3, interactions=True)
    assert data.covariate_names == ["Z0", "L", "Z0*L"]
    assert data.i is None
    assert_allclose(data.Z[:, 1], [0, 0, 0, 2, 2])
    assert_allclose(data.Z[:, 2], data.Z[:, 0] * data.Z[:, 1])
    assert [a["i"] for a in data.attributes] == [0, 1, 2, 1, 2]


def test_stacked_data_fits_an_ordinary_cox_model():
    # the supermodel by hand: CoxPH on the stacked data, clustered on
    # the unit, is LandmarkCox's with the matching basis
    data = landmark(LIFE, at=[0, 1, 2], horizon=3)
    units = [a["i"] for a in data.attributes]
    lm = [a["L"] for a in data.attributes]
    cox = CoxPH.fit(
        data.x, data.Z[:, :2], data.c, data.n, tl=data.tl, strata=lm
    )
    model = LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3, degree=0)
    assert_allclose(model.params, cox.params, rtol=1e-10)
    robust = np.sqrt(np.diag(cox.robust_covariance(cluster=units)))
    assert_allclose(model.standard_errors(), robust, rtol=1e-10)


def test_measurements_last_reading_at_or_before_the_landmark():
    m = Measurements(
        {"wear": {"a": {0: 1.0, 2: 3.0}, "b": {1: 2.0, 3: 9.0}, "c": {4: 5}}}
    )
    life = SurpyvalData(x=[5, 6, 7], c=[0, 0, 1], i=["a", "b", "c"], m=m)
    with pytest.warns(UserWarning, match="1 at L = 2"):
        data = landmark(life, at=2, horizon=3)
    assert list(data.i) == ["a", "b"]
    assert data.covariate_names == ["wear"]
    assert_allclose(data.Z[:, 0], [3.0, 2.0])


def test_one_unnamed_measurement_is_named_m():
    life = SurpyvalData(
        x=[5, 6], c=[0, 1], i=["a", "b"], m={"a": {0: 1.0}, "b": {1: 4.0}}
    )
    data = landmark(life, at=2, horizon=3)
    assert data.covariate_names == ["m"]
    assert_allclose(data.Z[:, 0], [1.0, 4.0])


def test_stretches_are_time_varying_covariates():
    # A unit's rows, its covariates fixed in each, are the same data as a
    # step schedule
    rows = SurpyvalData(
        x=[2, 5, 3, 1, 6],
        c=[1, 0, 1, 1, 1],
        Z=[[0], [1], [0], [0], [1]],
        i=["a", "a", "b", "c", "c"],
    )
    steps = SurpyvalData.from_items(
        [
            ItemLifetime(
                "a",
                observed=5,
                time_varying_covariates=StepSchedule.from_changepoints(
                    [0, 2], [0, 1]
                ),
            ),
            ItemLifetime(
                "b",
                right_censored=3,
                time_varying_covariates=StepSchedule.from_changepoints(
                    [0], [0]
                ),
            ),
            ItemLifetime(
                "c",
                right_censored=6,
                time_varying_covariates=StepSchedule.from_changepoints(
                    [0, 1], [0, 1]
                ),
            ),
        ]
    )
    for L in (0.5, 1, 2, 2.5):
        a = landmark(rows, at=L, horizon=3)
        b = landmark(steps, at=L, horizon=3)
        assert list(a.i) == list(b.i)
        assert_allclose(a.Z, b.Z)
        assert_allclose(a.x, b.x)
        assert_allclose(a.c, b.c)
    # a change at the landmark is known there
    assert_allclose(landmark(rows, at=2, horizon=3).Z[:, 0], [1, 0, 1])


def test_repeated_events_and_gaps_are_refused():
    events = SurpyvalData(x=[2, 5], c=[0, 0], a=[0, 1], i=["a", "a"])
    with pytest.raises(ValueError, match="recurrent"):
        landmark(events, at=1, horizon=3)
    gap = SurpyvalData(x=[2, 5], c=[1, 0], tl=[0, 3], i=["a", "a"])
    with pytest.raises(ValueError, match="without a break"):
        landmark(gap, at=1, horizon=3)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(at=[], horizon=1), "'at'"),
        (dict(at=[1, 1], horizon=1), "repeated"),
        (dict(at=1, horizon=0), "'horizon'"),
        (dict(at=1, horizon="a"), "'horizon'"),
        (dict(at=100, horizon=1), "No unit is at risk"),
    ],
)
def test_landmark_refusals(kwargs, match):
    life = SurpyvalData(x=[1, 2, 3], c=[0, 0, 1], Z=[[0], [1], [0]])
    with pytest.raises(ValueError, match=match):
        landmark(life, **kwargs)


def test_landmark_refuses_what_it_cannot_take():
    with pytest.raises(TypeError, match="SurpyvalData"):
        landmark([1, 2], at=1, horizon=1)
    with pytest.raises(ValueError, match="left or interval"):
        landmark(SurpyvalData(x=[1, 2], c=[-1, 0]), at=1, horizon=1)
    with pytest.raises(ValueError, match="right truncation"):
        landmark(SurpyvalData(x=[1, 2], tr=[5, 5]), at=1, horizon=1)
    with pytest.raises(ValueError, match="event types"):
        landmark(
            SurpyvalData(x=[1, 2], c=[0, 0], e=["a", "b"]), at=1, horizon=1
        )


# -- the models ---------------------------------------------------------------


def test_single_landmark_is_the_cox_model_of_its_landmark_data():
    model = LandmarkCox.fit(LIFE, at=2, horizon=3)
    assert model.degree == 0
    data = landmark(LIFE, at=2, horizon=3)
    cox = CoxPH.fit(data.x, data.Z, data.c, data.n, tl=data.tl)
    assert_allclose(model.params, cox.params, rtol=1e-10)
    Z = [[1.0, 0.0], [0.0, 1.0]]
    assert_allclose(model.predict(2, Z), cox.ff(5, Z), rtol=1e-10)
    # every unit once: the predicted curve's bounds are close to the
    # model-based ones (the robust variance is another estimate)
    ours = model.cb(5, Z, s=2, on="ff", bound_type="log")
    theirs = 1 - cox.cb(5, Z, bound_type="log")[:, ::-1]
    assert_allclose(ours, theirs, rtol=0.15)


@pytest.mark.parametrize("baseline", ["stratified", "pooled"])
def test_robust_prediction_se_is_the_jackknife_derivative(baseline):
    # The standard error is the infinitesimal jackknife: each unit's
    # influence is the derivative of log H with respect to its count,
    # here by finite differences (counts scaled by 10^5, one unit's
    # raised by 1), with Breslow's ties, for which it is exact.
    model = LandmarkCox.fit(
        LIFE, at=[0, 1, 2], horizon=3, baseline=baseline, tie_method="breslow"
    )
    st, X = model._stack, model._X[:, model._kept]
    s = 1.0 if baseline == "stratified" else 0.5
    H, Xq, tc, _, stratum, s = model._Hf([s + 3], [[1.0, 1.0]], s)
    se = model._log_H_se(Xq, tc, stratum, s)[0]
    strata = st["lm"] if baseline == "stratified" else None

    def log_H(n):
        cox = CoxPH.fit(
            x=st["x"],
            Z=X,
            c=st["c"],
            n=n,
            tl=st["L"],
            tie_method="breslow",
            strata=strata,
        )
        args = () if stratum is None else (stratum,)
        return np.log(cox.Hf([s + 3], Xq, *args) - cox.Hf([s], Xq, *args))[0]

    K = 100000
    n0 = (st["n"] * K).astype(int)
    base = log_H(n0)
    infl = []
    for u in range(len(model._lives.ids)):
        n = n0.copy()
        n[st["unit"] == u] += 1
        infl.append((log_H(n) - base) * K)
    assert_allclose(np.sqrt(np.sum(np.square(infl))), se, rtol=1e-4)


def test_supermodel_robust_differs_from_model_based():
    model = LandmarkCox.fit(LIFE, at=[0, 1, 2, 3], horizon=3)
    assert not np.allclose(
        model.standard_errors(), model.standard_errors(robust=False)
    )
    table = model.summary()
    assert list(table.index) == model.parameter_names
    assert_allclose(table["se(coef)"], model.standard_errors())


def test_predict_shapes_and_table():
    model = LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3, degree=1)
    assert np.shape(model.predict(1, [1, 0])) == ()
    assert model.predict([0, 1], [1, 0]).shape == (2,)
    assert model.predict([0, 1, 2], [[1, 0], [0, 1]]).shape == (3, 2)
    profiles = pd.DataFrame(
        {"z1": [0, 1], "time_varying_0": [1, 1]}, index=["low", "high"]
    )
    table = model.table(profiles)
    assert list(table.columns) == [
        "landmark",
        "profile",
        "probability",
        "lower",
        "upper",
    ]
    assert len(table) == 6
    assert set(table["profile"]) == {"low", "high"}
    assert (table["lower"] <= table["probability"]).all()
    assert (table["probability"] <= table["upper"]).all()
    p = model.predict(2, profiles.to_numpy(dtype=float))
    assert_allclose(table["probability"].to_numpy()[-2:], p)
    # a shorter window is within the fitted one
    assert (
        model.predict(1, [1, 0], window=1) < model.predict(1, [1, 0])
    ).all()
    with pytest.raises(ValueError, match="at most the fitted window"):
        model.predict(1, [1, 0], window=4)


def test_cb_default_is_sf_and_ff_is_its_complement():
    model = LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3)
    sf = model.cb(4.0, [1, 0], s=1)
    ff = model.cb(4.0, [1, 0], s=1, on="ff")
    assert_allclose(ff, 1 - sf[::-1])


def test_dynamic_curve_from_the_landmark():
    model = LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3)
    x = np.array([0.5, 1.0, 2.0, 4.0])
    assert_allclose(model.ff(x[:2], [1, 0], s=1), 0.0)
    assert_allclose(model.sf(x, [1, 0], s=1) + model.ff(x, [1, 0], s=1), 1)
    with pytest.warns(UserWarning, match="past the horizon"):
        late = model.ff([3.0, 5.0], [1, 0], s=1)
    assert np.isfinite(late[0]) and np.isnan(late[1])


def test_stratified_predicts_only_at_its_landmarks():
    model = LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3)
    with pytest.raises(ValueError, match="baseline='pooled'"):
        model.predict(1.5, [1, 0])
    pooled = LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3, baseline="pooled")
    assert np.isfinite(pooled.predict(1.5, [1, 0]))
    with pytest.raises(ValueError, match="from s = 0 to 2"):
        pooled.predict(2.5, [1, 0])


def test_beta_and_its_bounds():
    model = LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3, degree=1)
    b = model.beta([0, 2])
    assert b.shape == (2, 2)
    assert_allclose(b[0], model.params[:2])
    assert_allclose(b[1], model.params[:2] + model.params[2:4])
    cb = model.beta_cb([0, 2])
    assert cb.shape == (2, 2, 2)
    se0 = model.standard_errors()[:2]
    assert_allclose(cb[0, :, 1] - b[0], 1.959963984540054 * se0, rtol=1e-9)
    lower = model.beta_cb(1, alpha_ci=0.1, bound="lower")
    assert_allclose(lower, model.beta_cb(1, alpha_ci=0.2)[..., 0])


def test_varying_and_basis():
    fixed = LandmarkCox.fit(
        LIFE, at=[0, 1, 2], horizon=3, degree=1, varying=["time_varying_0"]
    )
    assert fixed.parameter_names == [
        "z1",
        "time_varying_0",
        "time_varying_0*u",
    ]
    own = LandmarkCox.fit(
        LIFE,
        at=[0, 1, 2],
        horizon=3,
        basis=lambda s: s / 2.0,
        varying=["time_varying_0"],
    )
    # the same model in another basis: the same predictions
    assert_allclose(
        own.predict([0, 1, 2], [[1, 0], [0, 1]]),
        fixed.predict([0, 1, 2], [[1, 0], [0, 1]]),
        rtol=1e-8,
    )
    with pytest.raises(ValueError, match="basis of its own"):
        own.to_dict()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(degree=3), "degree at most 2"),
        (dict(degree=1.5), "whole number"),
        (dict(baseline="smooth"), "baseline"),
        (dict(tie_method="exact"), "tie_method"),
        (dict(varying=["w"]), "not among the covariates"),
        (dict(degree=1, basis=lambda s: s), "not both"),
    ],
)
def test_fit_refusals(kwargs, match):
    with pytest.raises(ValueError, match=match):
        LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3, **kwargs)


def test_fit_needs_covariates():
    with pytest.raises(ValueError, match="landmark_kaplan_meier"):
        LandmarkCox.fit(SurpyvalData(x=[1, 2, 3]), at=0, horizon=2)


def test_to_dict_round_trip():
    model = LandmarkCox.fit(
        LIFE, at=[0, 1, 2], horizon=3, baseline="pooled", degree=1
    )
    text = json.dumps(model.to_dict(), allow_nan=False)
    back = LandmarkCox.from_dict(json.loads(text))
    assert_allclose(back.params, model.params)
    Z = [[1, 0], [0, 1]]
    assert_allclose(back.cb(4.0, Z, s=1.5), model.cb(4.0, Z, s=1.5))
    assert "Landmark Cox model (supermodel)" in repr(back)


def test_counts_are_independent_units():
    # a unit counted twice is two units, for the estimates and the
    # robust errors alike
    life = SurpyvalData(
        x=[2, 3, 5, 6, 7, 8, 4, 9],
        c=[0, 0, 0, 1, 0, 0, 0, 1],
        Z=[[0], [1], [0], [1], [1], [0], [1], [0]],
    )
    double = SurpyvalData(x=life.x, c=life.c, n=[2] * 8, Z=life.Z)
    twice = SurpyvalData(
        x=np.repeat(life.x, 2),
        c=np.repeat(life.c, 2),
        Z=np.repeat(life.Z, 2, 0),
    )
    a = LandmarkCox.fit(double, at=[0, 1, 2], horizon=5, degree=0)
    b = LandmarkCox.fit(twice, at=[0, 1, 2], horizon=5, degree=0)
    assert_allclose(a.params, b.params, rtol=1e-10)
    assert_allclose(a.standard_errors(), b.standard_errors(), rtol=1e-10)
    assert_allclose(a.cb(6, [1], s=1), b.cb(6, [1], s=1), rtol=1e-10)


# -- the landmark Kaplan-Meier ------------------------------------------------


def test_landmark_kaplan_meier_by_group():
    km = landmark_kaplan_meier(LIFE, at=2, horizon=3, by="time_varying_0")
    assert sorted(km) == [0.0, 1.0]
    data = landmark(LIFE, at=2, horizon=3)
    keep = data.Z[:, 1] == 1
    direct = KaplanMeier.fit(
        x=data.x[keep], c=data.c[keep], n=data.n[keep], tl=data.tl[keep]
    )
    t = [2.5, 3.5, 4.5]
    assert_allclose(km[1.0].sf(t), direct.sf(t))
    assert_allclose(km[1.0].cb(t), direct.cb(t))
    every = landmark_kaplan_meier(LIFE, at=2, horizon=3)
    assert list(every) == [None]
    with pytest.raises(ValueError, match="one landmark"):
        landmark_kaplan_meier(LIFE, at=[1, 2], horizon=3)
    with pytest.raises(ValueError, match="not among"):
        landmark_kaplan_meier(LIFE, at=2, horizon=3, by="w")


def test_no_warnings_on_a_plain_fit():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LandmarkCox.fit(LIFE, at=[0, 1, 2], horizon=3)


def test_missing_covariate_is_refused():
    life = SurpyvalData(x=[1, 2, 3], c=[0, 0, 1], Z=[[0], [np.nan], [1]])
    with pytest.raises(ValueError, match="1 row"):
        landmark(life, at=0, horizon=2)


def test_weights_are_refused():
    with pytest.raises(ValueError, match="does not take weights"):
        LandmarkCox.fit(LIFE, at=1, horizon=3, w=[1.0])
    with pytest.raises(TypeError, match="unexpected"):
        LandmarkCox.fit(LIFE, at=1, horizon=3, windows=3)
    with pytest.raises(ValueError, match="weights"):
        landmark(SurpyvalData(x=[1, 2], w=[1.0, 2.0]), at=0, horizon=1)


def test_fit_from_df_is_fit():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "t": rng.exponential(5, 60).round(2) + 0.01,
            "z": rng.integers(0, 2, 60),
            "u": rng.normal(size=60),
        }
    )
    a = LandmarkCox.fit_from_df(
        df, x_col="t", Z_cols=["z", "u"], at=[0, 1], horizon=4
    )
    b = LandmarkCox.fit(
        SurpyvalData(x=df["t"], Z=df[["z", "u"]].to_numpy(dtype=float)),
        at=[0, 1],
        horizon=4,
    )
    assert a.feature_names == ["z", "u"]
    assert_allclose(a.params, b.params)


def test_aliased_covariate_warns_once_naming_it():
    life = SurpyvalData(
        x=LIFE.x, c=LIFE.c, Z=np.c_[LIFE.Z, LIFE.Z[:, :1]], i=LIFE.i
    )
    with pytest.warns(UserWarning, match=r"^Covariate column\(s\) 1 of Z"):
        model = LandmarkCox.fit(life, at=[0, 1, 2], horizon=3, degree=1)
    assert model.aliased.tolist() == [1]
    assert np.isnan(model.params[1])


def _effect_not_estimated(call, name):
    """``call()``'s answer, checking that exactly one of its warnings is
    the one of an effect not estimated, naming ``name`` in the fit
    warning's causes and naming only the remedy that works; and the
    texts of the others."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    texts = [str(w.message) for w in caught]
    found = [t for t in texts if "was not estimated" in t]
    assert len(found) == 1, texts
    assert found[0].startswith(
        f"The effect of the covariate {name!r} was not estimated: the "
        "partial likelihood of the landmark data does not depend on it (a "
        "covariate that repeats others, is constant, or does not vary at "
        "the landmarks; see model.aliased)"
    ), found[0]
    assert found[0].endswith(
        "Remove the covariate and refit to bound the other effects "
        "without this warning."
    ), found[0]
    assert "combine" not in found[0] and "pooled" not in found[0]
    return out, [t for t in texts if t not in found]


@pytest.mark.parametrize("method", ["wald", "bootstrap"])
def test_issue_1946_beta_cb_says_which_effect_is_aliased(method):
    """beta_cb: an aliased covariate's effect is nan with one warning
    naming it (it was nan with none), the others' bounds those of the
    fit without the column, one-sided too."""
    life = SurpyvalData(
        x=LIFE.x, c=LIFE.c, Z=np.c_[LIFE.Z, LIFE.Z[:, :1]], i=LIFE.i
    )
    alone = SurpyvalData(x=LIFE.x, c=LIFE.c, Z=LIFE.Z, i=LIFE.i)
    fit = {"at": [0, 1, 2], "horizon": 3, "degree": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LandmarkCox.fit(life, **fit)
        ref = LandmarkCox.fit(alone, **fit)
    boot = {} if method == "wald" else {"n_boot": 20, "random_state": 0}
    for bound in ("two-sided", "lower"):
        got, other = _effect_not_estimated(
            lambda: model.beta_cb(
                [0.0, 1.0], bound=bound, method=method, **boot
            ),
            "Z1",
        )
        assert not any("'Z1'" in text for text in other), other
        assert np.isnan(got[:, 1]).all()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = ref.beta_cb([0.0, 1.0], bound=bound, method=method, **boot)
        assert_allclose(got[:, :1], want, rtol=1e-6)
    # A fit with no aliased column gives no such warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ref.beta_cb(0.0, method=method, **boot)
    assert not any("not estimated" in str(w.message) for w in caught)


def _common_switch(n=150, seed=3):
    """Units with a fixed z1 and a covariate that steps 0 -> 1 at
    t = 1.5 for every unit: the same for every unit at each landmark."""
    rng = np.random.default_rng(seed)
    items = []
    for u in range(n):
        z1 = float(rng.uniform() < 0.5)
        t = rng.exponential(1 / (0.2 * np.exp(0.5 * z1)))
        cens = rng.uniform(4, 10)
        time = round(float(min(t, cens)), 2) + 0.005
        outcome = {"observed": time} if t <= cens else {"right_censored": time}
        items.append(
            ItemLifetime(
                u,
                **outcome,
                covariates={"z1": z1},
                time_varying_covariates=StepSchedule.from_changepoints(
                    [0, 1.5], [0, 1]
                ),
            )
        )
    return SurpyvalData.from_items(items)


@pytest.mark.parametrize("method", ["wald", "bootstrap"])
def test_issue_1946_a_covariate_equal_at_each_landmark_is_said_so(method):
    """A covariate that is neither constant nor a combination of the
    others, but the same for every unit at each landmark, is aliased
    under the stratified baseline. beta_cb's warning gives the fit
    warning's causes and the one remedy that works, removing it (not
    "combine it with the columns it repeats": it repeats none)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = LandmarkCox.fit(_common_switch(), at=[0, 1, 2], horizon=3)
    assert model.aliased.tolist() == [1]
    assert any(
        "does not vary at the landmarks" in str(w.message) for w in caught
    )
    boot = {} if method == "wald" else {"n_boot": 20, "random_state": 0}
    got, _ = _effect_not_estimated(
        lambda: model.beta_cb(0.0, method=method, **boot), "time_varying_0"
    )
    assert np.isnan(got[1]).all() and np.isfinite(got[0]).all()


def test_issue_1602_landmark_data_refuses_an_infinite_exact_time():
    # It was an event at every landmark.
    import surpyval as sp

    x = np.array([2.0, 3.0, 7.0, np.inf, 9.0, 12.0])
    life = sp.SurpyvalData(x, c=[0, 0, 0, 0, 1, 0], group_and_sort=False)
    with pytest.raises(ValueError, match="must be finite in 'x'"):
        sp.landmark(life, at=[1.0, 2.0], horizon=5.0)


def test_a_landmark_without_events_warns_in_its_own_terms():
    """With baseline='stratified' each landmark has a baseline of its
    own: a landmark in whose window no unit fails warns, once, naming the
    landmark time and its units and saying what to do (not CoxPH's
    strata=None, which LandmarkCox does not take)."""
    rng = np.random.default_rng(470110)
    items = []
    for u in range(80):
        z1 = float(rng.uniform() < 0.5)
        t = float(rng.uniform(0.5, 4.0))
        outcome = (
            {"observed": round(t, 2)}
            if rng.uniform() < 0.7
            else {"right_censored": 20.0}
        )
        items.append(ItemLifetime(u, **outcome, covariates={"z1": z1}))
    life = SurpyvalData.from_items(items)
    with pytest.warns(UserWarning, match="No events within the window") as w:
        LandmarkCox.fit(life, at=[0, 1, 10], horizon=3, degree=0)
    said = [str(x.message) for x in w if "No events" in str(x.message)]
    assert len(said) == 1, said
    assert said[0].startswith(
        "No events within the window of 1 of 3 landmarks: 10 ("
    )
    assert "baseline='pooled'" in said[0] and "strata=None" not in said[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        LandmarkCox.fit(
            life, at=[0, 1, 10], horizon=3, degree=0, baseline="pooled"
        )
    assert not [x for x in caught if "No events" in str(x.message)]


# -- beta_cb(method=...) (#1825) ---------------------------------------------


def _simulated_landmark():
    rng = np.random.default_rng(1)
    z = rng.binomial(1, 0.5, 150).astype(float)
    t = rng.weibull(1.5, 150) * 4 * np.exp(-0.5 * z)
    x, c = np.minimum(t, 6), (t > 6).astype(int)
    life = SurpyvalData(x=x, c=c, Z=z[:, None])
    model = LandmarkCox.fit(life, at=[0, 1, 2], horizon=2, degree=1)
    return model, x, c, z


S_CB = np.array([0.0, 1.0, 2.0])


def test_1825_beta_cb_wald_is_unchanged():
    # The default (robust Wald) bounds, pinned from dev before method=
    # (computed on arm64). The fit and its sandwich covariance sum in an
    # order that depends on the BLAS build, so the same code gives these
    # to about 5e-15 relative on x86-64 Linux, not to the bit. The pins
    # are to rtol=1e-12, far below any change in the bound itself (a
    # different z, variance estimator or landmark moves them by more
    # than 1e-4 relative). On one platform the default and method="wald"
    # are the same computation, so those are equal to the bit.
    model = _simulated_landmark()[0]
    expected = [
        [[0.45872016197074206, 1.5267889386960904]],
        [[0.4684895431981537, 1.2516602385592228]],
        [[0.1861046343722622, 1.2686858284756584]],
    ]
    default = model.beta_cb(S_CB)
    np.testing.assert_allclose(default, expected, rtol=1e-12)
    np.testing.assert_array_equal(model.beta_cb(S_CB, method="wald"), default)
    np.testing.assert_allclose(
        model.beta_cb(1.0, alpha_ci=0.1, bound="lower"),
        [0.6040309944996015],
        rtol=1e-12,
    )


def test_1825_beta_cb_bootstrap_is_the_hand_refits():
    # Each resample's units (each with all its landmark rows) refitted by
    # the public fit, on the engine's stream.
    from surpyval.utils.linalg import bootstrap_quantile

    model, x, c, z = _simulated_landmark()
    rng = np.random.default_rng(3)
    rs = model._resampling()
    draws = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(25):
            units = rs.draw(rng).drawn
            sub = SurpyvalData(x=x[units], c=c[units], Z=z[units][:, None])
            fit = LandmarkCox.fit(sub, at=[0, 1, 2], horizon=2, degree=1)
            draws.append(fit.beta(S_CB).ravel())
    draws = np.asarray(draws)
    expected = np.stack(
        [bootstrap_quantile(draws, 0.025), bootstrap_quantile(draws, 0.975)],
        axis=-1,
    ).reshape(3, 1, 2)
    got = model.beta_cb(S_CB, method="bootstrap", n_boot=25, random_state=3)
    assert_allclose(got, expected, rtol=1e-10)


def test_1825_beta_cb_bootstrap_properties():
    model = _simulated_landmark()[0]
    boot = dict(method="bootstrap", n_boot=200, random_state=5)
    two = model.beta_cb(S_CB, **boot)
    np.testing.assert_array_equal(two, model.beta_cb(S_CB, **boot))
    b = model.beta(S_CB)
    assert np.all((two[..., 0] <= b) & (b <= two[..., 1]))
    for s in (S_CB, 1.0, [[0.0, 2.0]]):
        for side in ("two-sided", "lower", "upper"):
            assert (
                model.beta_cb(s, bound=side, **boot).shape
                == model.beta_cb(s, bound=side).shape
            )
    wide = model.beta_cb(S_CB, alpha_ci=0.1, **boot)
    np.testing.assert_array_equal(
        model.beta_cb(S_CB, bound="lower", **boot), wide[..., 0]
    )
    np.testing.assert_array_equal(
        model.beta_cb(S_CB, bound="upper", **boot), wide[..., 1]
    )
    for bad in (1, 2.5, True):
        with pytest.raises(ValueError, match="'n_boot' must be"):
            model.beta_cb(S_CB, method="bootstrap", n_boot=bad)


def test_1825_beta_cb_refusals():
    model = _simulated_landmark()[0]
    with pytest.raises(ValueError, match="pseudo-likelihood") as error:
        model.beta_cb(S_CB, method="lr")
    assert "beta_cb" in str(error.value)
    assert "Use method='wald'" in str(error.value)
    with pytest.raises(ValueError, match="n_boot is for method='bootstrap'"):
        model.beta_cb(S_CB, n_boot=10)


def test_1825_beta_cb_method_contract():
    # The conformance property cb_method, called directly: the registry's
    # Bound kinds have no "effects at landmark times" to sweep it with.
    from surpyval.tests.conformance.test_options import (
        method_contract_problems,
    )

    model = _simulated_landmark()[0]

    def call(how):
        kw = {} if how is None else {"method": how}
        if how == "bootstrap":
            kw.update(n_boot=5, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.beta_cb(S_CB, **kw)

    assert method_contract_problems(call, {"wald"}, {"bootstrap"}) == []


def test_a_coefficient_that_runs_off_has_no_standard_error():
    # No unit of the second group fails within the window: the partial
    # likelihood rises as its coefficient falls without end. The robust
    # variance of the point where the search stopped was given as its own.
    rng = np.random.default_rng(3)
    z = np.repeat([0.0, 1.0], 30)
    x = np.where(z == 1, 20 + rng.random(60), 5 * rng.weibull(1.5, 60) + 1.5)
    Z = np.column_stack([z, rng.normal(size=60)])
    life = SurpyvalData(x=x, c=(z == 1).astype(int), Z=Z)
    kwargs = dict(at=[1.0, 2.0], horizon=4.0)
    with pytest.raises(NoFiniteMaximumError):
        LandmarkCox.fit(life, **kwargs)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LandmarkCox.fit(life, **kwargs)
    for m in (model, LandmarkCox.from_dict(model.to_dict())):
        assert m.maximum == "no finite maximum"
        for robust in (True, False):
            off = np.isnan(m.standard_errors(robust))
            assert off.tolist() == [True, False, True, False]
    # a fit with a maximum says so
    assert LandmarkCox.fit(LIFE, at=2, horizon=3).maximum == "verified"
