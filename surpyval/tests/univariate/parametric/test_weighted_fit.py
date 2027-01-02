"""Direct checks of a parametric fit with sampling weights ``w``.

The conformance suite (``conformance/test_weights.py``) checks the
properties every weighted fit keeps; these check the numbers themselves:
the robust (sandwich) covariance against one built by hand, the round trip
of a limited failure population fit, and the weighted plotting positions.
"""

import json
import warnings

import numdifftools as nd  # type: ignore
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import surpyval as sp
from surpyval.tests._helpers import quietly, weighted_reference_data
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)
from surpyval.utils.weights import WeightedRefusal


def _hand_sandwich(x, c, w, tl, params):
    """``H^-1 M H^-1`` from the Weibull's own log density and log
    survival: ``l_i = log df(x_i)`` for a failure, ``log sf(x_i)`` for a
    right censored row, less ``log sf(tl_i)`` for an entry at ``tl_i``;
    ``H`` the negative Hessian of ``sum_i w_i l_i`` (the weights as given)
    and ``M = sum_i w_i^2 s_i s_i'``, ``s_i`` the gradient of ``l_i``."""

    def row(i, theta):
        alpha, beta = theta
        if c[i] == 0:
            value = sp.Weibull.log_df(x[i], alpha, beta)
        else:
            value = sp.Weibull.log_sf(x[i], alpha, beta)
        if tl is not None and tl[i] > 0:
            value = value - sp.Weibull.log_sf(tl[i], alpha, beta)
        return float(value)

    theta = np.asarray(params, dtype=float)
    rows = range(len(x))

    def total(th):
        return sum(w[i] * row(i, th) for i in rows)

    H = -nd.Hessian(total)(theta)
    scores = np.array(
        [nd.Gradient(lambda th: row(i, th))(theta) for i in rows]
    )
    M = (scores * (w**2)[:, None]).T @ scores
    H_inv = np.linalg.inv(H)
    return H_inv @ M @ H_inv


@pytest.mark.parametrize("truncated", [False, True], ids=["no tl", "tl"])
def test_the_sandwich_matches_one_built_by_hand(truncated):
    """audit W-C: the robust covariance of a weighted Weibull fit is
    ``H^-1 M H^-1`` built independently with numdifftools from the
    distribution's log density and log survival. It is free of the scale of
    the weights, so the library's own normalisation of them must not
    matter; a constant factor between the two would be a bug."""
    data = weighted_reference_data()
    x, c, w = data["x"], data["c"], data["w"]
    tl = data["tl"] if truncated else None
    model = sp.Weibull.fit(x, c, w=w, tl=tl)
    expected = _hand_sandwich(x, c, w, tl, model.params)
    assert_allclose(model.covariance(), expected, rtol=1e-4)


def test_the_round_trip_of_a_weighted_lfp_fit_keeps_everything():
    """audit W-B: a weighted limited failure population fit saved and
    restored keeps ``lfp_p``, ``weighted``, ``effective_n``, the 3x3 robust
    covariance and ``cb(sf)`` exactly."""
    data = weighted_reference_data()
    x, c, w, tl = data["x"], data["c"], data["w"], data["tl"]
    model = sp.Weibull.fit(
        np.minimum(x, 8.0), np.where(x > 8.0, 1, c), w=w, tl=tl, lfp=True
    )
    restored = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    assert restored.weighted is True
    assert restored.lfp_p == model.lfp_p
    assert restored.effective_n == model.effective_n
    assert model.covariance().shape == (3, 3)
    assert_array_equal(restored.covariance(), model.covariance())
    query = np.array([1.5, 3.0, 6.0])
    assert_array_equal(restored.cb(query, on="sf"), model.cb(query, on="sf"))


QUERY = np.array([1.5, 3.0, 6.0])


def _weighted_km(**kwargs):
    data = weighted_reference_data()
    return quietly(
        sp.KaplanMeier.fit, data["x"], data["c"], w=data["w"], **kwargs
    )


def test_a_lower_limit_prepends_a_certain_step():
    """audit W-F: ``set_lower_limit=0.0`` on a weighted Kaplan-Meier
    prepends a step at 0 with R = 1 and variance 0, and leaves the rest of
    the estimate as it was."""
    plain, limited = _weighted_km(), _weighted_km(set_lower_limit=0.0)
    assert limited.weighted
    assert limited.x[0] == 0.0 and limited.R[0] == 1.0
    assert limited.greenwood[0] == 0.0
    assert_array_equal(limited.x[1:], plain.x)
    assert_allclose(limited.R[1:], plain.R, rtol=1e-12)
    assert_allclose(limited.greenwood[1:], plain.greenwood, rtol=1e-12)
    assert_allclose(limited.cb(QUERY), plain.cb(QUERY), rtol=1e-12)


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_interpolated_bounds_contain_the_interpolated_estimate(interp):
    """audit W-F: a weighted Kaplan-Meier's interpolated bounds are finite
    and contain its interpolated ``sf``."""
    model = _weighted_km()
    bounds = model.cb(QUERY, interp=interp)
    sf = model.sf(QUERY, interp=interp)
    assert np.isfinite(bounds).all()
    assert (bounds[:, 0] <= sf).all() and (sf <= bounds[:, 1]).all()


def test_conditional_survival_is_the_ratio_of_weighted_sfs():
    """audit W-F: ``cs(x, given)`` of a weighted Kaplan-Meier is
    ``sf(given + x) / sf(given)``."""
    model = _weighted_km()
    expected = model.sf(np.array([2.5, 3.5])) / model.sf(1.5)
    assert_allclose(model.cs([1.0, 2.0], 1.5), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "heuristic, estimator",
    [
        (None, sp.FlemingHarrington),  # the default
        ("Kaplan-Meier", sp.KaplanMeier),
        ("Nelson-Aalen", sp.NelsonAalen),
        ("Fleming-Harrington", sp.FlemingHarrington),
    ],
)
def test_weighted_plotting_positions_are_the_weighted_estimates(
    heuristic, estimator
):
    """audit W-P: the plotting positions of a weighted fit are ``1 - S``
    of the weighted non-parametric estimate of the same name, at every
    time of its ladder (the default heuristic is Fleming-Harrington's)."""
    data = weighted_reference_data()
    x, c, w = data["x"], data["c"], data["w"]
    model = quietly(sp.Weibull.fit, x, c, w=w)
    kwargs = {} if heuristic is None else {"heuristic": heuristic}
    plot = model.get_plot_data(**kwargs)
    assert_array_equal(plot["x_"], np.unique(x))
    estimate = quietly(estimator.fit, x, c, w=w)
    assert_allclose(plot["F"], 1 - estimate.sf(plot["x_"]), rtol=1e-12)


def test_weighted_interval_censored_data_plot_on_weighted_turnbull():
    """audit W-P: a weighted fit of interval censored data plots at the
    weighted Turnbull positions (``1 - R`` of the weighted NPMLE), not
    the unweighted ones; the rank-based heuristics, which have no
    weighted form, still refuse."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from surpyval.univariate.nonparametric.turnbull import turnbull

    data = weighted_reference_data()
    x, w = data["x"], data["w"]
    c = np.full(len(x), 2)
    model = quietly(sp.Weibull.fit, xl=x, xr=x + 1, c=c, w=w)
    plot_data = quietly(model.get_plot_data)

    d = model.data
    weighted = turnbull(d["x"], d["c"], d["n"], d["t"], w=d["w"])
    unweighted = turnbull(d["x"], d["c"], d["n"], d["t"])
    finite = np.isfinite(weighted["x"])
    np.testing.assert_allclose(plot_data["x_"], weighted["x"][finite])
    np.testing.assert_allclose(plot_data["F"], 1 - weighted["R"][finite])
    assert not np.allclose(plot_data["F"], 1 - unweighted["R"][finite])

    assert quietly(model.plot) is not None
    plt.close("all")

    with pytest.raises(WeightedRefusal, match="Turnbull"):
        quietly(model.get_plot_data, heuristic="Blom")


def test_a_weighted_plot_draws_without_warnings():
    """audit W-P: ``plot()`` of a weighted right censored fit draws with
    no warning at all."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = weighted_reference_data()
    model = quietly(sp.Weibull.fit, data["x"], data["c"], w=data["w"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax = model.plot()
    assert ax is not None
    plt.close("all")


def test_a_weighted_regression_robust_covariance_is_its_covariance():
    """audit W-S: a weighted fit's covariance is already the sandwich, so
    ``robust_covariance()`` without ``cluster`` is ``covariance()`` itself,
    ``robust_standard_errors()`` is ``standard_errors()``, and
    ``summary(robust=True)`` has the ``se(coef)`` of ``summary()``."""
    data = weighted_reference_data()
    model = quietly(
        sp.WeibullAFT.fit,
        data["x"],
        data["Z"],
        c=data["c"],
        w=data["w"],
        tl=data["tl"],
    )
    assert_array_equal(model.robust_covariance(), model.covariance())
    assert_array_equal(model.robust_standard_errors(), model.standard_errors())
    assert_array_equal(
        model.summary(robust=True)["se(coef)"], model.summary()["se(coef)"]
    )


def test_a_weighted_cox_robust_covariance_is_its_covariance():
    """audit W-S: the same for a weighted Cox fit. Its docstring does not
    say so; DECISIONS.md ("A weighted regression's robust_covariance
    (cluster) is the weighted sandwich: covariance() without cluster")
    does. Cox's is recomputed from the dfbetas, so it is compared to
    rounding, not bit for bit."""
    data = weighted_reference_data()
    model = quietly(
        sp.CoxPH.fit,
        data["x"],
        data["Z"],
        c=data["c"],
        w=data["w"],
        tl=data["tl"],
    )
    assert_allclose(model.robust_covariance(), model.covariance(), rtol=1e-12)
    assert_allclose(
        model.summary(robust=True)["se(coef)"],
        model.summary()["se(coef)"],
        rtol=1e-12,
    )


def _separated():
    """30 rows where a binary covariate separates the events from the
    survivors: every z = 1 row fails, every z = 0 row is censored, so the
    partial likelihood keeps increasing in z's coefficient."""
    rng = np.random.default_rng(20261030)
    z = np.r_[np.ones(15), np.zeros(15)]
    Z = np.column_stack([z, rng.normal(size=30)])
    x = np.round(rng.uniform(1, 10, 30), 2)
    c = np.where(z == 1, 0, 1)
    w = rng.uniform(0.5, 2, 30)
    return x, Z, c, w


def test_an_unweighted_cox_fit_with_no_maximum_is_refused():
    """audit W-R (the reference for the test below): the unweighted fit
    of separated data is refused; made all the same, it warns and does not
    call its maximum verified."""
    x, Z, c, _ = _separated()
    with pytest.raises(NoFiniteMaximumError, match="column 0 of Z"):
        sp.CoxPH.fit(x, Z, c=c)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.CoxPH.fit(x, Z, c=c)
    assert model.maximum not in PASSED_CHECKS


def test_a_weighted_cox_fit_with_no_maximum_is_refused():
    """audit W-R (principle 13, failure is never silent): a weighted Cox
    fit whose partial likelihood has no finite maximum is refused; made all
    the same, it warns and does not call its maximum verified."""
    x, Z, c, w = _separated()
    with pytest.raises(NoFiniteMaximumError, match="column 0 of Z"):
        sp.CoxPH.fit(x, Z, c=c, w=w)
    with warnings.catch_warnings(record=True) as record, fit_anyway():
        warnings.simplefilter("always")
        model = sp.CoxPH.fit(x, Z, c=c, w=w)
    messages = [str(r.message).lower() for r in record]
    assert any("maximum" in m or "converge" in m for m in messages), messages
    assert model.maximum not in PASSED_CHECKS
    # As the unweighted fit: the verdict, and no standard error for the
    # runaway coefficient
    assert model.maximum == "no finite maximum"
    assert np.isnan(model._se[0]) and np.isfinite(model._se[1])


_AGES = np.array([2.5, 3.0, 4.1, 5.0, 6.2, 7.7, 8.0, 9.4, 11.0, 13.0])
_ENTRY = np.array([1.0, 0.0, 2.0, 0.0, 4.5, 3.0, 0.0, 7.0, 5.0, 2.0])


@pytest.mark.parametrize(
    "window",
    [
        dict(tl=_ENTRY),
        dict(tl=_ENTRY + 0.5),
        dict(tr=_AGES + 3.0),
        dict(tl=_ENTRY, tr=_AGES + 3.0),
    ],
)
@pytest.mark.parametrize(
    "dist, options",
    [
        (sp.Gompertz, {}),
        (sp.Gompertz, dict(offset=True)),
        (sp.Weibull, {}),
        (sp.LogNormal, {}),
        (sp.Gumbel, {}),
        (sp.Logistic, {}),
    ],
)
def test_robust_covariance_in_windows_is_that_of_the_rows(
    dist, options, window
):
    """Of a Gompertz with units that entered late the standard errors were 0:
    its likelihood took the rows' counts from the data, and not those that
    the rows' scores are read by."""
    w = np.linspace(0.6, 1.6, 10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(_AGES, w=w, **window, **options)
    assert not any("independent of input" in str(v.message) for v in caught)
    cov = model._covariance
    if cov is None or model.maximum == "no finite maximum":
        pytest.skip("no maximum, and so no covariance to speak of")
    # each row's score, by central differences of its own log-likelihood
    params = np.asarray(model.params, dtype=float)
    scores = np.zeros((10, params.size))
    for i in range(10):
        row = sp.SurpyvalData(
            _AGES[i : i + 1], **{k: v[i : i + 1] for k, v in window.items()}
        )
        for k, value in enumerate(params):
            step = np.zeros(params.size)
            step[k] = 1e-5 * max(abs(value), 1e-3)
            up, down = (
                dist._neg_ll_func(row, *params + s, model.gamma, 0.0, 1.0)
                for s in (step, -step)
            )
            scores[i, k] = (down - up) / (2 * step[k])
    # (hess_inv has the weights as given, the scores a weight of 1)
    middle = (scores * w[:, None] ** 2).T @ scores
    expected = model.hess_inv @ middle @ model.hess_inv
    size = params.size
    np.testing.assert_allclose(cov[:size, :size], expected, rtol=1e-3)
    assert np.all(np.diag(expected) > 0)
