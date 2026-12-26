"""Aalen's additive hazards model, ``surpyval.AalenAdditive``.

References:

- R ``timereg`` 2.0.5, ``aalen(..., robust = 0)``: the cumulative
  coefficients ``cum`` and their variances ``var.cum`` on the additive and
  veteran fixtures, stored in ``tests/diagnostics/data/r_odds_additive.json``
  by ``scripts/reference/reference_r_odds_additive.R``.
- lifelines 0.30.3, ``AalenAdditiveFitter()`` on the Rossi recidivism data
  (``week``, ``arrest``; ``fin``, ``age``, ``prio``): its
  ``cumulative_hazards_``, the intercept's ``cumulative_variance_``,
  ``predict_survival_function`` and ``smoothed_hazards_(bandwidth)``,
  pasted below. (Its covariates' ``cumulative_variance_`` are rescaled by
  each covariate's standard deviation rather than its square, so the
  variances are checked against timereg instead.)

The estimator is closed form, so the agreement is to rounding.
"""

import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm

import surpyval as sp
from surpyval.datasets import load_rossi_static
from surpyval.diagnostics.odds_additive import aalen_cumulative_coefficients
from surpyval.tests.reference._data import fixture
from surpyval.univariate.regression import AalenAdditiveModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXACT = dict(rtol=1e-8, atol=1e-12)
R_DATA = (
    Path(__file__).parents[2] / "diagnostics" / "data" / "r_odds_additive.json"
)


def _timereg(ref_id):
    with open(R_DATA) as f:
        entry = json.load(f)["references"][ref_id]
    return {
        k: np.array(v, dtype=float) if isinstance(v, list) else v
        for k, v in entry["values"].items()
    }


def _rossi():
    df = load_rossi_static()
    df["censored"] = 1 - df["arrest"]
    return df


def _rossi_model(**kw):
    return sp.AalenAdditive.fit_from_df(
        _rossi(),
        x_col="week",
        c_col="censored",
        Z_cols=["fin", "age", "prio"],
        **kw,
    )


def _veteran():
    """R's veteran data with the ties broken as the R script breaks them
    (timereg's aalen takes one event per time)."""
    d = fixture("veteran")
    rows = np.arange(d["time"].size)
    order = np.lexsort((rows, -d["status"], d["time"]))
    d = {k: v[order] for k, v in d.items()}
    t = d["time"]
    rank = np.zeros(t.size)
    for k in range(1, t.size):
        rank[k] = rank[k - 1] + 1 if t[k] == t[k - 1] else 0
    Z = np.column_stack([d["trt"], d["karno"], d["age"], d["celltype"]])
    return t + 0.001 * rank, Z, 1 - d["status"]


# -- against R and lifelines -------------------------------------------------
def test_cumulative_coefficients_match_timereg_additive():
    d = fixture("additive")
    model = sp.AalenAdditive.fit(d["x"], np.c_[d["z1"], d["z2"]], c=d["c"])
    ref = _timereg("aalen_additive")
    assert_allclose(model.x, ref["time"], rtol=0, atol=0)
    assert_allclose(model.B, ref["cum"], **EXACT)
    assert_allclose(model.B_var, ref["var_cum"], **EXACT)


def test_cumulative_coefficients_match_timereg_veteran():
    x, Z, c = _veteran()
    with pytest.warns(UserWarning, match="AalenAdditive stopped at"):
        model = sp.AalenAdditive.fit(x, Z, c=c)
    ref = _timereg("aalen_veteran")
    k = model.x.size
    assert_allclose(model.x, ref["time"][:k], rtol=0, atol=0)
    assert_allclose(model.B, ref["cum"][:k], **EXACT)
    assert_allclose(model.B_var, ref["var_cum"][:k], **EXACT)
    # Past the first risk set too small to separate the covariates
    # timereg holds the estimate; the model stops there and says so.
    assert k < len(ref["time"])
    assert model.stopped_at == model.x[-1]
    later = ref["time"][k:]
    assert np.isnan(model.cumulative_coefficients(later).to_numpy()).all()


def test_unpenalised_fit_is_the_diagnostics_estimator():
    df = _rossi()
    Z = df[["fin", "age", "prio"]].to_numpy(float)
    tl = np.where(np.arange(len(df)) % 3 == 0, 2.0, 0.0)
    for entry in (None, tl):
        ref = aalen_cumulative_coefficients(
            df["week"], Z, c=df["censored"], tl=entry
        )
        model = sp.AalenAdditive.fit(df["week"], Z, c=df["censored"], tl=entry)
        assert_array_equal(model.x, ref["time"])
        assert_array_equal(model.B, ref["cum"])
        assert_array_equal(model.B_var, ref["var"])


# lifelines 0.30.3: AalenAdditiveFitter().fit(rossi, "week", "arrest"),
# columns (fin, age, prio, Intercept).
LIFELINES_B = {
    10: [-0.014986737956609975, 0.0009114060357683264, 0.004194715030605972,
         0.0077321363501417426],
    30: [-0.07488579568062667, -0.0018950659686595814, 0.023218513884787684,
         0.16577081704620644],
    52: [-0.10368542515662754, -0.015193115152489434, 0.03656310897070047,
         0.6314756844907388],
}  # fmt: skip
LIFELINES_INTERCEPT_VAR = {
    10: 0.0021216040120597183,
    30: 0.005997841661848516,
    52: 0.013620354292592257,
}
# predict_survival_function at week 52 of (fin, age, prio) = (0, 25, 3)
# and (1, 25, 3).
LIFELINES_SF_52 = [0.6967440637358252, 0.7728643681491365]
# smoothed_hazards_(bandwidth) at weeks 10 and 30, without the division by
# the bandwidth.
LIFELINES_SMOOTHED = {
    1: [[-0.003523087500643298, -5.107554787080106e-05, 0.0023450061251923202,
         -0.002160037126953991],
        [0.00044355635687668094, -0.0005750728674913773,
         -0.0008553043558481107, 0.020367355358756917]],
    5: [[0.009272909495165876, -0.00024165176369160383, 0.006999523755733271,
         0.0044701436770612744],
        [-0.022470269114608504, -0.001770680711206017, 0.0016127763232882692,
         0.07224904202607024]],
}  # fmt: skip
# lifelines' column order -> the model's (baseline first)
_ORDER = ["fin", "age", "prio", "baseline"]


def test_match_lifelines_on_rossi():
    model = _rossi_model()
    B = model.cumulative_coefficients([10, 30, 52])[_ORDER].to_numpy()
    assert_allclose(B, [LIFELINES_B[t] for t in (10, 30, 52)], rtol=1e-10)
    var = model.B_var[np.searchsorted(model.x, [10, 30, 52]), 0]
    assert_allclose(
        var, [LIFELINES_INTERCEPT_VAR[t] for t in (10, 30, 52)], rtol=1e-10
    )
    # lifelines predicts with the estimate H = B'[1, Z] itself; the model
    # with its running maximum, which is the same where H does not fall
    # (the first row) and above it where it does (the second dips).
    rows = np.array([[1.0, 0, 25, 3], [1.0, 1, 25, 3]])
    raw = rows @ model.cumulative_coefficients([52]).to_numpy()[0]
    assert_allclose(np.exp(-raw), LIFELINES_SF_52, rtol=1e-10)
    sf = model.sf(52, rows[:, 1:])
    assert_allclose(sf[0], LIFELINES_SF_52[0], rtol=1e-10)
    assert sf[1] < LIFELINES_SF_52[1]
    for bw, ref in LIFELINES_SMOOTHED.items():
        b = model.smoothed_coefficients([10, 30], bandwidth=bw)[_ORDER]
        assert_allclose(b.to_numpy() * bw, ref, rtol=1e-10, atol=1e-15)


# -- the estimator ---------------------------------------------------------
def test_ridge_penalty_is_the_closed_form():
    df = _rossi()
    x, c = df["week"].to_numpy(float), df["censored"].to_numpy()
    Z = df[["fin", "age", "prio"]].to_numpy(float)
    lam = 50.0
    model = sp.AalenAdditive.fit(x, Z, c=c, penalizer=lam)
    # By hand: at each event time (X'X + P)^{-1} X'dN over the risk set,
    # P = lam * diag(0, var(Z_j)).
    X = np.c_[np.ones(x.size), Z]
    P = np.diag(np.r_[0.0, lam * Z.var(axis=0, ddof=1)])
    B = np.zeros(4)
    for k, t in enumerate(np.unique(x[c == 0])):
        risk = x >= t
        dN = ((x == t) & (c == 0)).astype(float)
        A = X[risk].T @ X[risk] + P
        B = B + np.linalg.solve(A, X.T @ dN)
        assert_allclose(model.B[k], B, rtol=1e-10, atol=1e-14)
    assert model.penalizer == lam
    # Shrinks every covariate's effect, not the baseline's sign.
    plain = _rossi_model()
    assert np.all(np.abs(model.B[-1, 1:]) < np.abs(plain.B[-1, 1:]))


def test_penalty_does_not_depend_on_units():
    df = _rossi()
    a = _rossi_model(penalizer=10.0)
    df["age"] = df["age"] / 10
    b = sp.AalenAdditive.fit_from_df(
        df,
        x_col="week",
        c_col="censored",
        Z_cols=["fin", "age", "prio"],
        penalizer=10.0,
    )
    assert_allclose(b.B[:, 2], a.B[:, 2] * 10, rtol=1e-9)
    assert_allclose(b.sf([20, 40], [0, 2.5, 3]), a.sf([20, 40], [0, 25, 3]))


def test_delayed_entry_splits_exactly():
    """A unit followed on (0, x] is the same as one censored at a and one
    entering at a and leaving at x: the risk sets are the same."""
    df = _rossi()
    x, c = df["week"].to_numpy(float), df["censored"].to_numpy()
    Z = df[["fin", "age", "prio"]].to_numpy(float)
    a = np.where(x > 20, 20.0, 0.0)
    split = x > 20
    x2 = np.r_[x[~split], np.full(split.sum(), 20.0), x[split]]
    c2 = np.r_[c[~split], np.ones(split.sum(), int), c[split]]
    tl2 = np.r_[np.zeros((~split).sum() + split.sum()), a[split]]
    Z2 = np.r_[Z[~split], Z[split], Z[split]]
    whole = sp.AalenAdditive.fit(x, Z, c=c)
    pieces = sp.AalenAdditive.fit(x2, Z2, c=c2, tl=tl2)
    assert_array_equal(whole.x, pieces.x)
    assert_allclose(pieces.B, whole.B, rtol=1e-10, atol=1e-14)
    assert_allclose(pieces.B_var, whole.B_var, rtol=1e-10, atol=1e-16)


# -- prediction ------------------------------------------------------------
def test_cumulative_hazard_is_the_running_maximum():
    model = _rossi_model()
    # A row the model gives a negative hazard at times: many priors offset
    # by a large age.
    z = [1, 44, 0]
    raw = model.B @ np.r_[1.0, z]
    assert np.any(np.diff(raw) < 0)
    H = model.Hf(model.x, z)
    assert_allclose(H, np.maximum.accumulate(np.maximum(raw, 0.0)))
    s = model.sf(np.linspace(0, 60, 61), z)
    assert np.all(np.diff(s) <= 0) and np.all((s >= 0) & (s <= 1))
    # 0 before the first event, held after the last
    assert model.Hf(0.5, z) == 0.0
    assert model.Hf(1e3, z) == model.Hf(model.x[-1], z)
    assert model.hf(1e3, z) == 0.0 and model.hf(0.0, z) == 0.0


def test_quantile_inverts_the_curve():
    model = _rossi_model()
    z = [0, 25, 3]
    q = model.qf([0.05, 0.1, 0.2], z)
    F = model.ff(q, z)
    assert np.all(F >= [0.05, 0.1, 0.2])
    before = model.ff(np.nextafter(q, 0), z)
    assert np.all(before < [0.05, 0.1, 0.2])
    # never reached: the curve ends above 1 - 0.9
    assert np.isnan(model.qf(0.9, z))


def test_hazard_is_the_smoothed_slope():
    model = _rossi_model()
    z = np.array([0, 25, 3])
    b = model.smoothed_coefficients([20.0, 30.0], bandwidth=4).to_numpy()
    want = np.maximum(b @ np.r_[1.0, z], 0.0)
    assert_allclose(model.hf([20.0, 30.0], z, bandwidth=4), want)
    assert_allclose(
        model.df([20.0, 30.0], z, bandwidth=4),
        want * model.sf([20.0, 30.0], z),
    )


def test_bounds_are_wald_on_the_cumulative_hazard_and_its_log():
    model = _rossi_model()
    z = np.array([0, 25, 3])
    t = np.array([1.0, 30.0, 52.0])
    H = model.Hf(t, z)
    X = np.r_[1.0, z]
    C = model._B_cov[np.searchsorted(model.x, t, side="right") - 1]
    se = np.sqrt(np.einsum("j,ijk,k->i", X, C, X))
    z975 = norm.isf(0.025)
    log = np.c_[np.maximum(H - z975 * se, 0), H + z975 * se]
    log_log = np.c_[H * np.exp(-z975 * se / H), H * np.exp(z975 * se / H)]
    # The default takes H's lower end from H, and the upper from its
    # logarithm, held where H is below z standard errors.
    assert np.any(H < z975 * se) and np.any(H > z975 * se)
    held = np.where(H < z975 * se, np.e * z975 * se, log_log[:, 1])
    for scale, want in (
        ({}, np.c_[log[:, 0], held]),
        ({"bound_type": "log-log"}, log_log),
        ({"bound_type": "log"}, log),
    ):
        got = model.cb(t, z, on="Hf", **scale)
        assert_allclose(got, want, rtol=1e-12, atol=1e-15)
        assert_allclose(
            model.cb(t, z, **scale), np.exp(-want[:, ::-1]), rtol=1e-12
        )
    assert_allclose(model.cb(t, z, on="R"), model.cb(t, z, on="sf"))
    # At Z = 0 the standard error is the baseline's.
    assert_allclose(
        model._H_se(t, np.tile([1.0, 0, 0, 0], (3, 1))),
        np.sqrt(model.B_var[np.searchsorted(model.x, t, "right") - 1, 0]),
    )
    # A one-sided bound at alpha is the two-sided one at 2 alpha.
    two = model.cb(t, z, alpha_ci=0.1)
    assert_allclose(model.cb(t, z, bound="lower", alpha_ci=0.05), two[:, 0])
    assert_allclose(model.cb(t, z, bound="upper", alpha_ci=0.05), two[:, 1])
    two_ff = model.cb(t, z, on="ff", alpha_ci=0.1)
    assert_allclose(
        model.cb(t, z, on="ff", bound="lower", alpha_ci=0.05), two_ff[:, 0]
    )


def test_cumulative_coefficient_bounds_and_summary():
    model = _rossi_model()
    band = model.cumulative_coefficients_cb([52.0])
    se = np.sqrt(model.B_var[-1])
    z975 = norm.isf(0.025)
    assert_allclose(band[0, :, 0], model.B[-1] - z975 * se)
    table = model.summary()
    assert list(table.index) == ["baseline", "fin", "age", "prio"]
    assert_allclose(table["coef"], model.B[-1])
    assert_allclose(table["se(coef)"], se)
    assert_allclose(table["coef lower 95%"], band[0, :, 0])
    assert table["exp(coef)"].isna().all()
    early = model.summary(at=10.0)
    assert_allclose(
        early["coef"], model.cumulative_coefficients([10.0]).iloc[0]
    )


def test_constant_effects_test_is_seeded():
    """Veteran: the same seed gives the same table, and the observed
    statistics are the distances from the straight line. (Its Karnofsky
    score's effect fades over follow-up, and the period trend test
    against timereg rejects it; this test's p-value for it is about 0.05:
    with 137 units, a few of them at risk near the last event time, the
    test has little power.)"""
    x, Z, c = _veteran()
    model = sp.AalenAdditive.fit(
        x, pd.DataFrame(Z, columns=["trt", "karno", "age", "cell"]), c=c
    )
    a = model.constant_effects_test(n_sim=500, random_state=3)
    b = model.constant_effects_test(n_sim=500, random_state=3)
    pd.testing.assert_frame_equal(a, b)
    # The observed statistics are deterministic: the distance from the
    # straight line to the last value.
    B = model.B[:, 2]
    line = model.x / model.x[-1] * B[-1]
    before = np.r_[0.0, B[:-1]]
    ks = max(np.abs(B - line).max(), np.abs(before - line).max())
    assert_allclose(a.loc["karno", "KS"], ks)


def _additive_sample(rng, n, late_z2):
    """``h(t | z) = 0.1 + 0.08 z1 + late_z2 z2`` to t = 4, then
    ``0.1 + 0.08 z1 + 0.1 z2``; follow-up ends uniformly on (2, 14) and
    at 12. ``late_z2 = 0.1`` is a constant effect."""
    z1 = rng.binomial(1, 0.5, n).astype(float)
    z2 = rng.uniform(0.0, 1.0, n)
    early = 0.1 + 0.08 * z1 + late_z2 * z2
    late = 0.1 + 0.08 * z1 + 0.1 * z2
    e = rng.exponential(1.0, n)
    t = np.where(e < 4.0 * early, e / early, 4.0 + (e - 4.0 * early) / late)
    end = np.minimum(rng.uniform(2.0, 14.0, n), 12.0)
    return np.minimum(t, end), (t > end).astype(int), np.c_[z1, z2]


@pytest.mark.parametrize(
    "n, seed, side", [(100, 5, "upper"), (300, 6, "both")]
)
def test_constant_effects_test_has_its_size(n, seed, side):
    """With constant effects the test rejects no more often than its
    level, at moderate sample sizes too: 200 data sets, 200 draws each,
    5% level. (The draws on the martingale residuals rejected 44% of the
    time at n = 100 and 21% at n = 300.) At n = 300 the rate is at the
    level; at n = 100 the test is conservative (0.5% to 3% here), so only
    the upper side is checked there: the lower side, first set for both
    sizes, held there by one rejection, which rounding on another
    platform could move."""
    from surpyval.tests.calibration._montecarlo import check_rate

    rng = np.random.default_rng(seed)
    reps = 200
    rejected = np.zeros((2, 2))
    for r in range(reps):
        x, c, Z = _additive_sample(rng, n, 0.1)
        table = sp.AalenAdditive.fit(x, Z, c=c).constant_effects_test(
            n_sim=200, random_state=r
        )
        rejected += table[["KS p", "CvM p"]].to_numpy()[1:] < 0.05
    for j, term in enumerate(["z1", "z2"]):
        for s, stat in enumerate(["KS", "CvM"]):
            check_rate(
                rejected[j, s],
                reps,
                0.05,
                f"n={n} {term} {stat}",
                slack=0,
                side=side,
            )


def test_constant_effects_test_finds_a_changing_effect():
    """z2's effect is 0.5 to t = 4 and 0.1 after: rejected."""
    x, c, Z = _additive_sample(np.random.default_rng(11), 1000, 0.5)
    table = sp.AalenAdditive.fit(x, Z, c=c).constant_effects_test(
        n_sim=1000, random_state=12
    )
    assert table.loc["coef_1", "KS p"] < 0.01
    assert table.loc["coef_1", "CvM p"] < 0.01


def test_plot_draws_the_steps_and_bands():
    model = _rossi_model()
    axes = model.plot(terms=["fin", "prio"])
    assert len(axes) == 2
    line = axes[1].lines[0]
    assert_allclose(line.get_xdata(), np.r_[0.0, model.x])
    assert_allclose(line.get_ydata(), np.r_[0.0, model.B[:, 3]])
    assert axes[1].get_title() == "prio"
    smooth = model.plot(terms="age", smoothed=True, bandwidth=4)
    t = smooth[0].lines[0].get_xdata()
    assert_allclose(
        smooth[0].lines[0].get_ydata(),
        model.smoothed_coefficients(t, bandwidth=4)["age"],
    )
    plt.close("all")


def test_saved_model_keeps_predictions_and_refuses_the_test():
    model = _rossi_model()
    back = sp.from_json(model.to_json())
    z = [0, 25, 3]
    assert_allclose(back.cb([10, 52], z), model.cb([10, 52], z))
    pd.testing.assert_frame_equal(back.summary(), model.summary())
    with pytest.raises(ValueError, match="refit it"):
        back.constant_effects_test()


# -- refusals ----------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"c": [0, 2, 0, 1]}, "right-censored"),
        ({"x": [-1, 2, 3, 4]}, "non-negative"),
        ({"tl": [0, 3, 0, 0]}, "strictly less than"),
        ({"c": [1, 1, 1, 1]}, "at least one event"),
        ({"penalizer": -1}, "penalizer"),
    ],
)
def test_refusals_say_what_to_do(kwargs, match):
    data = {"x": [1, 2, 3, 4], "Z": [[0], [1], [0], [1]], "c": [0, 0, 1, 0]}
    if "c" in kwargs and 2 in kwargs["c"]:
        data["x"] = [[1, 1], [2, 2.5], [3, 3], [4, 4]]
    data.update(kwargs)
    with pytest.raises(ValueError, match=match):
        sp.AalenAdditive.fit(**data)


def test_prediction_refusals():
    model = _rossi_model()
    with pytest.raises(ValueError, match="no likelihood-ratio bound"):
        model.cb(10, [0, 25, 3], method="lr")
    with pytest.raises(ValueError, match="Unknown term"):
        model.cumulative_coefficients(terms="wexp")
    with pytest.raises(ValueError, match="bandwidth"):
        model.smoothed_coefficients([10], bandwidth=0)
    with pytest.raises(ValueError, match="n_sim"):
        model.constant_effects_test(n_sim=0)


# -- audit gaps: counts, a full round trip, argument checks ----------------
def _small():
    """120 Weibull lifetimes on two normal covariates, about a fifth
    right-censored (fixed seed)."""
    np.random.seed(7)
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(120, 2))
    x = sp.Weibull.random(120, 10, 2) * np.exp(-0.5 * Z[:, 0])
    c = (rng.uniform(size=120) < 0.2).astype(int)
    return x, Z, c


def test_counts_give_the_variance_of_the_rows_repeated():
    """audit R-I: counts are repetition for the variance too: the bounds
    on ``B`` (both ends) and on the survival are the fit's on the rows
    written twice."""
    x, Z, c = _small()
    counted = sp.AalenAdditive.fit(x, Z, c=c, n=np.full(x.size, 2))
    twice = sp.AalenAdditive.fit(np.r_[x, x], np.r_[Z, Z], c=np.r_[c, c])
    band = counted.cumulative_coefficients_cb()
    assert band.shape[-1] == 2
    assert_allclose(band, twice.cumulative_coefficients_cb(), rtol=1e-10)
    assert_allclose(
        counted.cb([3.0, 6.0], Z[:2]),
        twice.cb([3.0, 6.0], Z[:2]),
        rtol=1e-10,
    )
    # The counts are not ignored: one copy of the rows is wider.
    once = sp.AalenAdditive.fit(x, Z, c=c).cumulative_coefficients_cb()
    width = np.diff(band, axis=-1)
    assert np.all(np.diff(once, axis=-1)[-1] > width[-1])


def test_round_trip_of_a_fit_with_every_option():
    """audit R-L: a fit with delayed entry, a penalty and an aliased
    column, saved to strict JSON and pickled, keeps ``aliased``, ``B``
    and every prediction exactly; restored from a dict it refuses the
    constant-effects test, which needs the data."""
    import pickle

    x, Z, c = _small()
    Za = np.c_[Z, Z[:, 0]]
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = sp.AalenAdditive.fit(x, Za, c=c, tl=0.1, penalizer=0.5)
    assert_array_equal(model.aliased, [2])
    rows = Za[:2]
    text = json.dumps(model.to_dict(), allow_nan=False)
    from_dict = sp.from_dict(json.loads(text))
    for back in (from_dict, pickle.loads(pickle.dumps(model))):
        assert_array_equal(back.aliased, model.aliased)
        assert_array_equal(back.B, model.B)  # nan in the aliased column
        assert_array_equal(
            back.sf([3.0, 6.0], rows), model.sf([3.0, 6.0], rows)
        )
        assert_array_equal(
            back.cumulative_coefficients_cb(),
            model.cumulative_coefficients_cb(),
        )
        pd.testing.assert_frame_equal(
            back.summary(at=5.0), model.summary(at=5.0)
        )
        assert_array_equal(
            back.qf([0.1, 0.5], rows), model.qf([0.1, 0.5], rows)
        )
    with pytest.raises(ValueError, match="refit it"):
        from_dict.constant_effects_test()


def test_a_bandwidth_that_is_not_a_number_is_refused_by_name():
    """audit R-K: a non-numeric ``bandwidth`` is refused, naming it."""
    x, Z, c = _small()
    model = sp.AalenAdditive.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="bandwidth"):
        model.smoothed_coefficients([5.0], bandwidth="x")


def test_a_negative_summary_time_is_refused_by_name():
    """audit R-K: ``summary(at=...)`` before time 0 is refused, naming
    ``at``."""
    x, Z, c = _small()
    model = sp.AalenAdditive.fit(x, Z, c=c)
    with pytest.raises(ValueError, match=r"\bat\b"):
        model.summary(at=-1.0)


def test_coef_penalty_was_removed_in_028():
    # Renamed penalizer in v0.27 so the package has one name for a
    # penalty; the old argument and attribute were removed in v0.28 and
    # raise errors naming the new one.
    import json

    df = _rossi()
    x, c = df["week"].to_numpy(float), df["censored"].to_numpy()
    Z = df[["fin", "age", "prio"]].to_numpy(float)
    new = sp.AalenAdditive.fit(x, Z, c=c, penalizer=2.0)
    with pytest.raises(TypeError, match="removed in v0.28; use 'penalizer'"):
        sp.AalenAdditive.fit(x, Z, c=c, coef_penalty=2.0)
    with pytest.raises(TypeError, match="removed in v0.28; use 'penalizer'"):
        sp.AalenAdditive.fit_from_df(
            df,
            x_col="week",
            c_col="censored",
            Z_cols=["fin", "age", "prio"],
            coef_penalty=2.0,
        )
    with pytest.raises(AttributeError, match="use 'penalizer'"):
        new.coef_penalty
    # A dict saved before the rename still loads.
    saved = new.to_dict()
    assert saved["penalizer"] == 2.0
    saved["coef_penalty"] = saved.pop("penalizer")
    restored = sp.from_dict(json.loads(json.dumps(saved)))
    assert restored.penalizer == 2.0
    assert "Penalizer (ridge)" in repr(new)


@pytest.mark.parametrize("z", [[0, 25, 3], [1, 44, 0]])
def test_285_random_follows_sf(z):
    # The second row's raw estimate falls at times: the draws follow the
    # running maximum the model predicts with.
    from surpyval.tests._helpers import KS_BAND_20000, ks_distance

    model = _rossi_model()
    draws, rows = model.random(20_000, [z], random_state=285)
    assert_array_equal(rows, np.repeat([z], 20_000, axis=0))
    assert np.isin(draws[np.isfinite(draws)], model.x).all()
    d = ks_distance(draws, lambda t: model.ff(t, z))
    assert d <= KS_BAND_20000, (d, KS_BAND_20000)
    end = float(model.sf(model.x[-1], z))
    share = np.mean(np.isinf(draws))
    assert abs(share - end) < 4 * np.sqrt(end * (1 - end) / 20_000)


def test_285_random_missing_covariate_and_seeds():
    model = _rossi_model()
    assert np.isnan(
        model.random(3, [[np.nan, 25, 3]], random_state=1)[0]
    ).all()
    a = model.random(5, [[0, 25, 3]], random_state=2)[0]
    assert_array_equal(a, model.random(5, [[0, 25, 3]], random_state=2)[0])
    np.random.seed(9)
    g = model.random(5, [[0, 25, 3]])[0]
    np.random.seed(9)
    assert_array_equal(g, model.random(5, [[0, 25, 3]])[0])


def test_a_fit_that_stops_early_warns_and_predicts_nan_beyond():
    # A binary covariate whose 1 group has all left by t = 3 while the 0
    # group fails on to t = 10: past the 1 group's last exit X'YX is
    # singular. The hazard is 0.18 for both, so the truth at t = 9 is
    # exp(-1.62) = 0.198; held flat after the stop the fit said 0.591.
    rng = np.random.default_rng(0)
    N = 400
    a = rng.binomial(1, 0.5, N).astype(float)
    t = rng.exponential(1 / 0.18, N)
    end = np.where(a == 1, rng.uniform(0.5, 3, N), 10.0)
    x, c = np.minimum(t, end), (t > end).astype(int)
    with pytest.warns(
        UserWarning, match=r"stopped at t = 2\.74576.* 75 later events"
    ):
        model = sp.AalenAdditive.fit(x, a[:, None], c=c)
    stop = model.stopped_at
    assert stop == model.x[-1] < x[c == 0].max()
    times = np.array([1.0, stop, 9.0])
    for out in (
        model.sf(times, [0]),
        model.ff(times, [0]),
        model.Hf(times, [0]),
        model.hf(times, [0]),
    ):
        assert np.all(np.isfinite(out[:2])) and np.isnan(out[2])
    assert np.isnan(model.cb(times, [0])[2]).all()
    assert np.isfinite(model.cb(times, [0])[:2]).all()
    assert np.isnan(model.qf(0.9, [0]))
    assert np.isnan(model.cumulative_coefficients([9.0]).to_numpy()).all()
    assert np.isnan(model.cumulative_coefficients_cb([9.0])).all()
    draws, _ = model.random(200, [[0]], random_state=1)
    assert np.isnan(draws).any() and not np.isinf(draws).any()
    back = AalenAdditiveModel.from_dict(model.to_dict())
    assert back.stopped_at == stop and np.isnan(back.sf(9.0, [0]))


def test_a_fit_that_does_not_stop_holds_its_curve():
    rng = np.random.default_rng(1)
    # A continuous covariate and follow-up ending at 8: units of every
    # kind are at risk to the last event.
    Z = rng.uniform(0, 1, (200, 1))
    t = rng.exponential(5, 200)
    model = sp.AalenAdditive.fit(np.minimum(t, 8), Z, c=(t > 8).astype(int))
    assert np.isnan(model.stopped_at)
    assert np.isfinite(model.sf(1e3, [0]))
    assert np.isnan(AalenAdditiveModel.from_dict(model.to_dict()).stopped_at)


def test_a_stopped_fit_matches_timereg_to_the_stop():
    # scripts/reference/reference_r_aalen_stop.R (timereg 2.0.7): every
    # a = 1 unit has left by 2.2; at the event time 2.4 the ten units at
    # risk all have a = 0. timereg estimates B to 1.9 and then holds it
    # to 5.1; SurPyval agrees to 1.9 and stops there.
    x = np.array(
        [0.4, 0.9, 1.3, 1.8, 1.1, 1.6, 2.0, 2.2]
        + [0.5, 0.7, 1.0, 1.4, 1.9, 2.4, 2.9, 3.3, 3.8, 4.6, 5.1]
        + [1.2, 2.7, 4.0, 5.5, 6.0]
    )
    c = np.r_[np.zeros(4), np.ones(4), np.zeros(11), np.ones(5)]
    a = np.r_[np.ones(8), np.zeros(16)]
    with pytest.warns(
        UserWarning,
        match=r"stopped at t = 1\.9,.*\(2\.4\) the 10 units at risk.*"
        r"so 6 later events",
    ):
        model = sp.AalenAdditive.fit(x, a[:, None], c=c)
    assert model.stopped_at == 1.9
    t = [0.5, 1.0, 1.4, 1.9]
    assert_allclose(
        model.cumulative_coefficients(t).to_numpy(),
        [
            [6.25000000000000e-02, 6.25000000000000e-02],
            [2.00595238095238e-01, 6.72619047619047e-02],
            [2.83928571428571e-01, 1.83928571428571e-01],
            [3.74837662337662e-01, 4.26352813852814e-01],
        ],
        rtol=1e-12,
    )
    assert_allclose(
        model._B_var_at(np.array(t)),
        [
            [3.90625000000000e-03, 1.95312500000000e-02],
            [1.34527352607710e-02, 4.94858985260771e-02],
            [2.03971797052154e-02, 9.64303429705216e-02],
            [2.86616425151328e-02, 2.15805916891550e-01],
        ],
        rtol=1e-12,
    )
    # The changed number: before, sf(4) for a = 0 was held at
    # exp(-0.374838) = 0.687; the a = 0 group's own Nelson-Aalen
    # estimate there is 0.403. It is now nan.
    assert np.isnan(model.sf(4.0, [0]))
    assert_allclose(model.sf(1.9, [0]), np.exp(-0.374837662337662))
    group = sp.NelsonAalen.fit(x[a == 0], c=c[a == 0])
    assert_allclose(group.sf(4.0), 0.403, atol=5e-4)


def test_a_fit_that_estimates_no_time_predicts_nan_after_zero():
    # The one unit with the covariate at 1 is censored first, so at the
    # first event time every unit at risk has it at 0.
    x = np.arange(1.0, 7.0)
    Z = np.r_[1.0, np.zeros(5)][:, None]
    with pytest.warns(UserWarning, match=r"stopped at t = 0,.* 5 later"):
        model = sp.AalenAdditive.fit(x, Z, c=np.r_[1, np.zeros(5)])
    assert model.stopped_at == 0.0 and model.x.size == 0
    assert_array_equal(model.sf([0.0, 0.5, 3.0], [0]), [1.0, np.nan, np.nan])
    assert np.isnan(model.cumulative_coefficients([0.5]).to_numpy()).all()
    assert AalenAdditiveModel.from_dict(model.to_dict()).stopped_at == 0.0


# -- cumulative_coefficients_cb(method=...) (#1825) --------------------------

T_CB = np.array([10.0, 30.0, 52.0])


def _rossi_rows(rows=120):
    df = load_rossi_static().iloc[:rows]
    x = df["week"].values.astype(float)
    Z = df[["fin", "prio"]].values.astype(float)
    return x, 1 - df["arrest"].values, Z


def _hand_percentile(draws, alpha_ci=0.05):
    """The percentile interval of each column of ``draws`` (one refit a
    row), its ``nan`` refits left out, and ``nan`` where more than half
    of them are ``nan`` (the engine's rule)."""
    from surpyval.utils.linalg import bootstrap_quantile

    draws = np.asarray(draws, dtype=float)
    out = np.stack(
        [
            bootstrap_quantile(draws, alpha_ci / 2, nan_skip=True),
            bootstrap_quantile(draws, 1 - alpha_ci / 2, nan_skip=True),
        ],
        axis=-1,
    )
    refused = 2 * np.isnan(draws).sum(axis=0) > draws.shape[0]
    return np.where(refused[..., None], np.nan, out)


def test_1825_cumulative_coefficients_wald_is_unchanged():
    # The default (Wald) bounds, pinned from dev before method= was added
    # (computed on arm64). The fit's least-squares steps and its
    # covariance sum in an order that depends on the BLAS build, so the
    # same code gives these to about 4e-15 relative (1.1e-16 absolute) on
    # x86-64 Linux, not to the bit. The pins are to rtol=1e-12, a
    # hundredfold above that and far below any change in the bound
    # itself (alpha_ci 0.05 -> 0.049, a row dropped or a time moved by
    # 0.1% each move them by more than 7e-2 relative). On one platform
    # the default and method="wald" are the same computation, so those
    # are equal to the bit.
    x, c, Z = _rossi_rows()
    model = sp.AalenAdditive.fit(x, Z, c=c)
    expected = [
        [
            [-0.029700154873552497, 0.09185098069515601],
            [-0.10623409151351189, 0.028542779755625844],
            [-0.01125790219385428, 0.028889147616852663],
        ],
        [
            [-0.012416793597015627, 0.2553846081564627],
            [-0.26932362377232105, 0.023028166028946237],
            [-0.0035638209337081617, 0.0714934991416847],
        ],
        [
            [0.023233685599994447, 0.34359143434914435],
            [-0.322182952165869, 0.05572814311123678],
            [0.002602167940714342, 0.0896872292346805],
        ],
    ]
    default = model.cumulative_coefficients_cb(T_CB)
    assert_allclose(default, expected, rtol=1e-12)
    assert_array_equal(
        model.cumulative_coefficients_cb(T_CB, method="wald"), default
    )
    assert_allclose(
        model.cumulative_coefficients_cb(
            T_CB, alpha_ci=0.1, bound="lower", terms="coef_1"
        ),
        [
            [-0.004309749729714938],
            [0.009426167269471167],
            [0.01767376812235523],
        ],
        rtol=1e-12,
    )


def test_1825_cumulative_coefficients_bootstrap_is_the_hand_refits():
    # Each resample's rows refitted by the public fit, on the engine's
    # stream; a refit's B past its own last observed time is missing.
    x, c, Z = _rossi_rows()
    model = sp.AalenAdditive.fit(x, Z, c=c, penalizer=0.5)
    rng = np.random.default_rng(4)
    rs = model._resampling()
    q = np.minimum(T_CB, x.max())
    draws = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(40):
            rows = rs.draw(rng).drawn
            fit = sp.AalenAdditive.fit(
                x[rows], Z[rows], c=c[rows], penalizer=0.5
            )
            B = fit.cumulative_coefficients(q).to_numpy()
            draws.append(np.where((q > x[rows].max())[:, None], np.nan, B))
    draws = np.asarray(draws).reshape(40, -1)
    got = model.cumulative_coefficients_cb(
        T_CB, method="bootstrap", n_boot=40, random_state=4
    )
    assert_allclose(got, _hand_percentile(draws).reshape(got.shape))


def test_1825_cumulative_coefficients_bootstrap_properties():
    x, c, Z = _rossi_rows()
    model = sp.AalenAdditive.fit(x, Z, c=c)
    boot = dict(method="bootstrap", n_boot=200, random_state=7)
    two = model.cumulative_coefficients_cb(T_CB, **boot)
    # seeded: the same seed, the same bounds
    assert_array_equal(two, model.cumulative_coefficients_cb(T_CB, **boot))
    # brackets the estimate on these well-behaved data
    B = model.cumulative_coefficients(T_CB).to_numpy()
    assert np.all((two[..., 0] <= B) & (B <= two[..., 1]))
    # the shape of the Wald bound's, for each bound
    for side in ("two-sided", "lower", "upper"):
        for terms in (None, "coef_0", [0, 2]):
            assert (
                model.cumulative_coefficients_cb(
                    T_CB, bound=side, terms=terms, **boot
                ).shape
                == model.cumulative_coefficients_cb(
                    T_CB, bound=side, terms=terms
                ).shape
            )
    # one-sided at alpha is an end of the two-sided at 2 alpha
    wide = model.cumulative_coefficients_cb(T_CB, alpha_ci=0.1, **boot)
    lower = model.cumulative_coefficients_cb(T_CB, bound="lower", **boot)
    upper = model.cumulative_coefficients_cb(T_CB, bound="upper", **boot)
    assert_array_equal(lower, wide[..., 0])
    assert_array_equal(upper, wide[..., 1])
    # n_boot is checked as every bootstrap's is
    for bad in (1, 2.5, True):
        with pytest.raises(ValueError, match="'n_boot' must be"):
            model.cumulative_coefficients_cb(
                T_CB, method="bootstrap", n_boot=bad
            )


def test_1825_cumulative_coefficients_bootstrap_a_fit_that_stops_early():
    # Refits whose X'YX is singular past some time have no B there: left
    # out of that time's interval, as cb's bootstrap leaves them; past
    # the model's own stop the bound is nan, as the Wald bound is.
    rng = np.random.default_rng(0)
    N = 400
    a = rng.binomial(1, 0.5, N).astype(float)
    t = rng.exponential(1 / 0.18, N)
    end = np.where(a == 1, rng.uniform(0.5, 3, N), 10.0)
    x, c = np.minimum(t, end), (t > end).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AalenAdditive.fit(x, a[:, None], c=c)
        times = np.array([1.0, model.stopped_at, 9.0])
        got = model.cumulative_coefficients_cb(
            times, method="bootstrap", n_boot=30, random_state=2
        )
        rs = model._resampling()
        gen = np.random.default_rng(2)
        q = np.minimum(times, x.max())
        draws = []
        for _ in range(30):
            rows = rs.draw(gen).drawn
            fit = sp.AalenAdditive.fit(x[rows], a[rows][:, None], c=c[rows])
            B = fit.cumulative_coefficients(q).to_numpy()
            draws.append(np.where((q > x[rows].max())[:, None], np.nan, B))
    expected = _hand_percentile(np.reshape(draws, (30, -1)))
    expected = expected.reshape(got.shape)
    expected[2] = np.nan
    assert_allclose(got, expected)
    assert np.isfinite(got[0]).all() and np.isnan(got[2]).all()


def test_1825_cumulative_coefficients_refusals():
    x, c, Z = _rossi_rows()
    model = sp.AalenAdditive.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="least-squares") as error:
        model.cumulative_coefficients_cb(T_CB, method="lr")
    assert "cumulative_coefficients_cb" in str(error.value)
    assert "Use method='wald'" in str(error.value)
    with pytest.raises(ValueError, match="n_boot is for method='bootstrap'"):
        model.cumulative_coefficients_cb(T_CB, n_boot=10)
    from surpyval.utils.weights import WeightedRefusal

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weighted = sp.AalenAdditive.fit(x, Z, c=c, w=np.linspace(1, 2, x.size))
    with pytest.raises(WeightedRefusal, match="method='wald'"):
        weighted.cumulative_coefficients_cb(T_CB, method="bootstrap")
    restored = AalenAdditiveModel.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="does not keep"):
        restored.cumulative_coefficients_cb(T_CB, method="bootstrap")


def test_1825_cumulative_coefficients_method_contract():
    # The conformance property cb_method, called directly: the registry's
    # Bound kinds have no "function per term" to sweep this method with.
    from surpyval.tests.conformance.test_options import (
        method_contract_problems,
    )

    x, c, Z = _rossi_rows()
    model = sp.AalenAdditive.fit(x, Z, c=c)

    def call(how):
        kw = {} if how is None else {"method": how}
        if how == "bootstrap":
            kw.update(n_boot=5, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.cumulative_coefficients_cb(T_CB, **kw)

    assert method_contract_problems(call, {"wald"}, {"bootstrap"}) == []


@pytest.mark.parametrize("method", ["wald", "bootstrap"])
def test_issue_1946_cumulative_coefficients_cb_says_which_is_aliased(method):
    """cumulative_coefficients_cb: an aliased column's cumulative
    coefficient is nan at every time, before the first event time too,
    with one warning naming it (it was nan with none); the other terms'
    bounds are the fit's without the column. A selection of terms
    without it gives no warning."""
    from surpyval.tests._helpers import aliased_answer

    x, Z, c = _small()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AalenAdditive.fit(x, np.c_[Z, Z[:, 0]], c=c)
        ref = sp.AalenAdditive.fit(x, Z, c=c)
    assert_array_equal(model.aliased, [2])
    t = [0.0, float(np.median(x))]
    boot = {} if method == "wald" else {"n_boot": 20, "random_state": 0}
    for bound in ("two-sided", "lower"):
        got, other = aliased_answer(
            lambda: model.cumulative_coefficients_cb(
                t, bound=bound, method=method, **boot
            ),
            ["coef_2"],
        )
        assert not any("coef_2" in text for text in other), other
        assert np.isnan(got[:, 3]).all()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = ref.cumulative_coefficients_cb(
                t, bound=bound, method=method, **boot
            )
        assert_allclose(got[:, :3], want, rtol=1e-6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cumulative_coefficients_cb(t, terms=["coef_0"])
    assert not any("not estimated" in str(w.message) for w in caught)
