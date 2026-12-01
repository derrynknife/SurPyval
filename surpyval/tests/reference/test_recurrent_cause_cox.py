"""``CauseSpecificAndersenGill`` against R's ``coxph(... + cluster(id))``
fitted to each event type's events, every item at risk of each type over
its whole window (``scripts/reference/reference_r_recurrent_cause_cox.R``
simulated the data, kept as the shared fixture ``recurrent_types``, and
wrote the values, R 4.3.3, survival 3.5.8).

Tolerances, set from R's precision before comparing: R's fits converged
to ``eps = 1e-14`` and SurPyval's to ``tol = 1e-10``, so the
coefficients, covariances and partial log-likelihoods are compared at the
tolerances of ``test_recurrent_cox.py`` (1e-7 and 1e-6 relative); the
curves, from ``survfit`` with the coefficients to that precision, at
1e-9. The robust standard errors of the curves are R's estimate
differentiated in each item's weight by central differences (h = 1e-4);
the script records how much they move when the step is doubled (at most
6e-10 relative, four times the error at h = 1e-4), so they are compared
at 1e-7.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from surpyval.recurrent import AndersenGill, CauseSpecificAndersenGill

from ._data import _load, values

SOURCE = "r_recurrent_cause_cox"
TYPES = ("a", "b")
# A one-sided bound at this level is the estimate plus one standard error.
ONE_SE = float(norm.sf(1.0))


def _rows():
    df = pd.DataFrame(_load("fixtures")["recurrent_types"]["columns"])
    df["c"] = 1 - df["event"]
    return df


def _start_stop(Z_cols, ties):
    return CauseSpecificAndersenGill.fit_tvc_from_df(
        _rows(), "id", "start", "stop", "c", Z_cols, "type", tie_method=ties
    )


def _event_log(ties):
    # Each item is followed from 0 without a break, and x1 and x2 do not
    # change, so the stop times are the event log.
    return CauseSpecificAndersenGill.fit_from_df(
        _rows(),
        x_col="stop",
        Z_cols=["x1", "x2"],
        e_col="type",
        i_col="id",
        c_col="c",
        tie_method=ties,
    )


def _check_fits(model, ref):
    assert model.maximum == "verified"
    assert model.event_types == list(TYPES)
    for k in TYPES:
        fit = model.models[k]
        np.testing.assert_allclose(fit.params, ref[f"coef_{k}"], rtol=1e-7)
        np.testing.assert_allclose(
            fit.covariance(), ref[f"robust_covariance_{k}"], rtol=1e-6
        )
        np.testing.assert_allclose(
            fit.naive_covariance(), ref[f"naive_covariance_{k}"], rtol=1e-6
        )
        np.testing.assert_allclose(
            fit.log_likelihood, ref[f"loglik_{k}"], rtol=1e-7
        )
    np.testing.assert_allclose(
        model.log_likelihood,
        sum(ref[f"loglik_{k}"] for k in TYPES),
        rtol=1e-7,
    )


@pytest.mark.parametrize("ties", ["efron", "breslow"])
@pytest.mark.parametrize("layout", ["start_stop", "event_log"])
def test_each_type_is_coxph_with_cluster(ties, layout):
    if layout == "start_stop":
        model = _start_stop(["x1", "x2"], ties)
    else:
        model = _event_log(ties)
    ref = values(SOURCE, f"fixed_{ties}")
    _check_fits(model, ref)
    # Every type's coefficients together: the stacked fit's covariance
    np.testing.assert_allclose(
        model.covariance(), ref["joint_robust_covariance"], rtol=1e-6
    )


def test_covariates_that_change_over_time():
    model = _start_stop(["x1", "x2", "x3"], "efron")
    _check_fits(model, values(SOURCE, "tvc_efron"))


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_curves_and_their_robust_standard_errors(ties):
    model = _start_stop(["x1", "x2"], ties)
    ref = values(SOURCE, f"fixed_{ties}")
    assert ref["jackknife_relative_change"] < 1e-8
    times = ref["times"]
    for j, z in enumerate(ref["newdata"]):
        for k in TYPES:
            curve = model.cif(times, z, k)
            np.testing.assert_allclose(
                curve, ref[f"cumhaz_{k}"][:, j], rtol=1e-9
            )
            upper = model.cif_cb(
                times, z, k, alpha_ci=ONE_SE, bound="upper", bound_type="plain"
            )
            np.testing.assert_allclose(
                upper - curve, ref[f"robust_se_{k}"][:, j], rtol=1e-7
            )
        total = model.total_cif(times, z)
        np.testing.assert_allclose(total, ref["cumhaz_total"][:, j], rtol=1e-9)
        upper = model.total_cif_cb(
            times, z, alpha_ci=ONE_SE, bound="upper", bound_type="plain"
        )
        np.testing.assert_allclose(
            upper - total, ref["robust_se_total"][:, j], rtol=1e-7
        )


def test_a_type_is_andersen_gill_on_its_own_events():
    # The fit of type "a" is AndersenGill's on the same rows, with the
    # rows of type "b"'s events read as ending in nothing.
    df = _rows()
    model = _start_stop(["x1", "x2"], "efron")
    alone = AndersenGill.fit_tvc(
        df["id"],
        df["start"],
        df["stop"],
        np.where((df["c"] == 0) & (df["type"] == "a"), 0, 1),
        df[["x1", "x2"]].to_numpy(),
    )
    np.testing.assert_array_equal(model.models["a"].params, alone.params)
    np.testing.assert_array_equal(
        model.models["a"].covariance(), alone.covariance()
    )
