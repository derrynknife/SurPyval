"""The confidence bounds on a Cox model's predicted survival curve
(``SemiParametricRegressionModel.cb``) against stored R ``survival``
results (``scripts/reference/reference_r_cox_curve.R``):
``survfit(fit, newdata = nd)`` with ``conf.type`` "log" (R's default),
"log-log" and "plain", at 95% and (log) 90%.

The fits: ``lung`` (``~ age + sex``) under Efron and Breslow ties,
unweighted and with case weights (R's robust variance); ``lung`` with
``strata(sex)``; ``ovarian``; and the start-stop ``heart`` data. R's
``std.err`` (the standard error of the cumulative hazard) is read back
from the bounds. The coefficients agree with R's to about 3e-9, and the
bounds, smooth functions of them, to about 1e-9; they are tested to
``rtol=1e-6`` (``atol=1e-8`` where a value is near 0).

With case weights only the curves are held to R. R's variance takes a weight
for a count, so that its bounds change when all weights are multiplied by one
number (#2508). The bounds are held to the variance worked out here from its
definition, without the code that they come from: the fit is made again with
each unit's weight moved a little, and the squares of the slopes of the
cumulative hazard are added (``docs/proofs/cox_weights.rst``, Theorem 1).
"""

from functools import lru_cache

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

import surpyval as sp

from ._data import fixture, values

SOURCE = "r_cox_curve"
TOL = dict(rtol=1e-6, atol=1e-8)
BOUND_TYPES = {"log": "log", "log_log": "log-log", "plain": "plain"}


def _lung_weights():
    return 0.5 + (np.arange(1, fixture("lung")["time"].size + 1) % 5) / 4


def _lung(ties, weighted=False, w=None):
    d = fixture("lung")
    Z = np.column_stack([d["age"], d["sex"]])
    if weighted and w is None:
        w = _lung_weights()
    model = sp.CoxPH.fit(d["time"], Z, c=d["c"], w=w, tie_method=ties)
    return model, [[60, 1], [72, 2], [45, 2]], None


def _lung_strata():
    d = fixture("lung")
    keep = ~np.isnan(d["ph_ecog"])
    Z = np.column_stack([d["age"], d["ph_ecog"]])[keep]
    model = sp.CoxPH.fit(
        d["time"][keep], Z, c=d["c"][keep], strata=d["sex"][keep]
    )
    return model, [[60, 1], [70, 2]], [1.0, 2.0]


def _ovarian():
    d = fixture("ovarian")
    Z = np.column_stack([d["age"], d["ecog_ps"]])
    model = sp.CoxPH.fit(d["futime"], Z, c=1 - d["fustat"])
    return model, [[50, 1], [65, 2]], None


def _heart():
    d = fixture("heart")
    Z = np.column_stack([d["age"], d["year"], d["transplant"]])
    model = sp.CoxPH.fit_tvc(d["id"], d["start"], d["stop"], d["c"], Z)
    return model, [[-5, 2, 0], [5, 4, 1]], None


@lru_cache(maxsize=None)
def _se_by_refits(ties, row, t):
    """The standard error of the weighted ``lung`` fit's cumulative hazard for
    the covariates ``row`` at the times ``t``, from its definition."""
    d, w, step = fixture("lung"), _lung_weights(), 1e-5
    # No unit has more than half of the risk at its failure, so that no
    # failure has the variance of its count in place of its slope's
    beta = np.asarray(_lung(ties, True)[0].params)
    risk = w * np.exp(np.column_stack([d["age"], d["sex"]]) @ beta)
    for i in np.flatnonzero(np.asarray(d["c"]) == 0):
        if d["time"][i] <= max(t):
            assert risk[i] < 0.5 * risk[d["time"] >= d["time"][i]].sum()
    slopes = _slopes(ties, step)
    at = [slopes[0].index(tuple(map(float, row)))]
    times = np.searchsorted(slopes[1], t, side="right") - 1
    values = slopes[2][:, at[0], :][:, np.maximum(times, 0)]
    return np.where(times < 0, 0.0, np.sqrt(np.sum(values**2, axis=0)))


@lru_cache(maxsize=None)
def _slopes(ties, step):
    """``(rows, event times, slopes)``: of the cumulative hazard in the log of
    each unit's weight, the coefficients fitted again."""
    w = _lung_weights()
    model, rows, _ = _lung(ties, True)
    grid = np.repeat(np.asarray(rows, float), model.x.size, axis=0)
    times = np.tile(model.x, len(rows))

    def curve(i, by):
        moved = w.copy()
        moved[i] *= 1 + by
        fit = _lung(ties, w=moved)[0]
        return np.asarray(fit.Hf(times, grid)).reshape(len(rows), -1)

    each = [
        (curve(i, step) - curve(i, -step)) / (2 * step) for i in range(w.size)
    ]
    return [tuple(map(float, r)) for r in rows], model.x, np.array(each)


def _with_our_variance(ref_id, row, t, r):
    """R's values with the bounds made again from R's own curve and the
    standard error of :func:`_se_by_refits`."""
    se = _se_by_refits(ref_id.split("_")[-1], tuple(row), tuple(t))
    H, S, out = r["cumhaz"], r["surv"], {**r, "std_err": se}
    for z, end in ((norm.isf(0.025), ""), (norm.isf(0.05), "_90")):
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.exp(z * se / H)
        out["lower_log" + end] = np.exp(-(H + z * se))
        out["upper_log" + end] = np.exp(-np.maximum(H - z * se, 0.0))
        out["lower_log_log" + end] = np.exp(-H * far)
        out["upper_log_log" + end] = np.exp(-H / far)
        out["lower_plain" + end] = np.maximum(S - z * S * se, 0.0)
        out["upper_plain" + end] = np.minimum(S + z * S * se, 1.0)
    return out


def _scaled(ref_id):
    """The same fit with all weights multiplied by 100, for a weighted one."""
    return _lung(ref_id.split("_")[-1], w=100.0 * _lung_weights())[0]


CASES = {
    "lung_efron": lambda: _lung("efron"),
    "lung_breslow": lambda: _lung("breslow"),
    "lung_weighted_efron": lambda: _lung("efron", True),
    "lung_weighted_breslow": lambda: _lung("breslow", True),
    "lung_strata_sex_efron": _lung_strata,
    "ovarian_efron": _ovarian,
    "heart_efron": _heart,
}


def _curves(ref_id):
    """Each newdata row's model, row, stratum, times and R values (for a
    weighted fit with our own variance)."""
    model, rows, strata = CASES[ref_id]()
    ref = values(SOURCE, ref_id)
    assert_allclose(model.params, ref["coef"], rtol=1e-7)
    for k, row in enumerate(rows):
        stratum = None if strata is None else strata[k]
        t = ref["time"][k] if strata is not None else ref["time"]
        r = {
            key: v[k] for key, v in ref.items() if key not in ("time", "coef")
        }
        if "weighted" in ref_id:
            r = _with_our_variance(ref_id, row, t, r)
            # (R's bounds would move here)
            ends = [m.cb(t, row) for m in (model, _scaled(ref_id))]
            assert_allclose(*ends, rtol=1e-9)
        yield model, row, stratum, t, r


@pytest.mark.parametrize("ref_id", list(CASES))
def test_survival_and_standard_error_match_r(ref_id):
    for model, row, stratum, t, r in _curves(ref_id):
        assert_allclose(model.sf(t, row, stratum), r["surv"], **TOL)
        assert_allclose(model.Hf(t, row, stratum), r["cumhaz"], **TOL)
        # R's std.err, the standard error of H, from the log bound:
        # its upper bound on H is H + z se
        z = norm.isf(0.025)
        H = model.Hf(t, row, stratum)
        H_hi = model.cb(t, row, stratum, on="Hf", bound_type="log")[:, 1]
        assert_allclose((H_hi - H) / z, r["std_err"], **TOL)


@pytest.mark.parametrize("ref_id", list(CASES))
@pytest.mark.parametrize("conf_type", list(BOUND_TYPES))
def test_bounds_match_r(ref_id, conf_type):
    for model, row, stratum, t, r in _curves(ref_id):
        got = model.cb(t, row, stratum, bound_type=BOUND_TYPES[conf_type])
        for j, side in enumerate(("lower", "upper")):
            want = r[f"{side}_{conf_type}"]
            # R gives NA for a log-log bound where the survival is 1
            # with a standard error (none here) or 0
            ok = ~np.isnan(want)
            assert_allclose(got[ok, j], want[ok], **TOL)


@pytest.mark.parametrize("ref_id", list(CASES))
def test_90_percent_bounds_match_r(ref_id):
    for model, row, stratum, t, r in _curves(ref_id):
        got = model.cb(t, row, stratum, alpha_ci=0.1, bound_type="log")
        assert_allclose(got[:, 0], r["lower_log_90"], **TOL)
        assert_allclose(got[:, 1], r["upper_log_90"], **TOL)
