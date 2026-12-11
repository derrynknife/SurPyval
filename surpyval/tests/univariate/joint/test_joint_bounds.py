"""The joint model's likelihood-ratio and bootstrap bounds (#1637).

**Likelihood ratio.** The region is that of the joint likelihood with
each item's adaptive nodes placed at the estimate and held (the
pseudo-adaptive rule of Rizopoulos 2012, CSDA 56, 491-501). The ends are
checked against an independent profile of that likelihood: rebuilt from
the fit's arguments (``search_space``, the conformance suite's route),
maximised over the internal parameters by SLSQP with the reported
parameter held at the end, where the deviance must be the chi-squared
quantile. The same point's deviance with the nodes placed again there
(fully adaptive) is reported against a bound fixed before it was seen,
0.05: a check of the fixed-node rule, not a tolerance tuned to it.

**Bootstrap.** The engine's refits are checked against fits of the
resampled items by hand (the public ``fit``, on the same draws), and the
interval against the percentile interval of those fits.
"""

import json
import pickle
import re
import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad, hessian
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval
from surpyval import JointPH, Weibull, WeibullJointPH
from surpyval._bootstrap import Resample, Resampling, percentile_interval
from surpyval.degradation import LinearPath
from surpyval.tests.conformance.registry_fixtures import (
    JOINT_ITEM,
    joint_data,
)
from surpyval.tests.univariate.joint._fleet import simulate_path
from surpyval.univariate.joint import _bounds
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint.joint_model import reported_params
from surpyval.univariate.joint.joint_ph import likelihood_parts

CRIT = float(chi2.ppf(0.95, 1))

#: Fixed before the first run: the deviance with the nodes placed again
#: at a likelihood-ratio end may differ from the critical value by this.
REPLACED_TOL = 0.05


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


@pytest.fixture(scope="module")
def data():
    return joint_data()


@pytest.fixture(scope="module")
def model(data):
    return _quiet(WeibullJointPH.fit, **data)


@pytest.fixture(scope="module")
def space(model, data):
    """The fit's likelihood rebuilt from its arguments, independently of
    the bounds' region: ``(f, g, u_hat, reported, placed_again)``, the
    negative log-likelihood over the internal parameters by the nodes at
    the estimate and its gradient, the estimate, the reported parameters
    of an internal point, and the likelihood by nodes placed at it; the
    internal parameters whitened by the inverse Hessian at the
    estimate."""
    lik, arrays, u0 = likelihood_parts(model, **data)
    placed, _ = lk.place(u0, lik, arrays, (None, None))
    layout = lik.layout
    # searched in coordinates whitened by the inverse Hessian at the
    # estimate (SLSQP is not scale free): v = u0 + L w
    H = hessian(lambda v: lk.neg_ll(v, lik, arrays, placed))(u0)
    L = np.linalg.cholesky(np.linalg.inv(0.5 * (H + H.T)))
    u_hat = np.zeros(u0.size)

    def f(w):
        return lk.neg_ll(u0 + L @ w, lik, arrays, placed)

    def reported(w):
        return reported_params(layout.unpack(u0 + L @ w), layout, model._refs)

    def placed_again(w):
        v = u0 + L @ w
        nodes, _ = lk.place(v, lik, arrays, (None, None))
        return float(lk.neg_ll(v, lik, arrays, nodes))

    return f, grad(f), u_hat, reported, placed_again


def _profile_point(space, k, value):
    """The internal point maximising the likelihood with the reported
    parameter ``k`` at ``value`` (SLSQP from the estimate)."""
    f, g, u_hat, reported, _ = space
    con = {
        "type": "eq",
        "fun": lambda v: reported(v)[k] - value,
        "jac": grad(lambda v: reported(v)[k] - value),
    }
    res = minimize(
        lambda v: float(f(v)),
        u_hat,
        jac=lambda v: np.asarray(g(v), float),
        constraints=[con],
        method="SLSQP",
        options={"ftol": 1e-13, "maxiter": 500},
    )
    return res.x


# -- the likelihood -------------------------------------------------------


def test_the_region_is_the_fits_likelihood(model, space):
    """At the estimate the region's likelihood is the fit's, and
    everywhere it is the one rebuilt from the fit's arguments."""
    f, _, u_hat, reported, _ = space
    region = _bounds.region(model)
    assert region.neg_ll(region.params) == pytest.approx(
        model.neg_ll(), abs=1e-9
    )
    v = u_hat + 0.3 * np.cos(np.arange(u_hat.size))
    theta = np.asarray(reported(v), float)
    assert region.neg_ll(theta) == pytest.approx(float(f(v)), abs=1e-8)


# -- param_cb(method="lr") -------------------------------------------------


@pytest.mark.parametrize("name", ["marker_effect", "alpha", "sd_a", "b"])
def test_lr_ends_are_where_an_independent_profile_crosses(model, space, name):
    f, _, u_hat, _, placed_again = space
    k = model.parameter_names.index(name)
    ends = _quiet(model.param_cb, name, method="lr")
    est = model.params[k]
    assert ends[0] < est < ends[1]
    f_hat = float(f(u_hat))
    again_hat = placed_again(u_hat)
    for end in ends:
        point = _profile_point(space, k, end)
        assert 2 * (float(f(point)) - f_hat) == pytest.approx(CRIT, abs=1e-4)
        # the first crossing: halfway out, the deviance is below it
        half = _profile_point(space, k, (est + end) / 2)
        assert 2 * (float(f(half)) - f_hat) < CRIT
        # with the nodes placed again at the end (fully adaptive)
        again = 2 * (placed_again(point) - again_hat)
        assert abs(again - CRIT) < REPLACED_TOL


def test_one_side_is_the_two_sided_end_at_twice_alpha(model):
    two = _quiet(model.param_cb, "marker_effect", alpha_ci=0.1, method="lr")
    lower = _quiet(model.param_cb, "marker_effect", bound="lower", method="lr")
    upper = _quiet(model.param_cb, "marker_effect", bound="upper", method="lr")
    assert lower[0] == pytest.approx(two[0], rel=1e-6)
    assert upper[0] == pytest.approx(two[1], rel=1e-6)


def test_wald_param_cb_is_the_summarys_interval(model):
    table = model.summary()
    for (_, name), row in table.iterrows():
        cb = model.param_cb(name)
        assert cb == pytest.approx(
            [row["coef lower 95%"], row["coef upper 95%"]], rel=1e-12
        )


# -- cb(method="lr") -------------------------------------------------------


def test_lr_cb_is_the_extreme_of_the_survival_over_the_region(model, space):
    f, g, u_hat, reported, _ = space
    x = np.array([600.0])
    est = model._estimated
    log_sf, after, _ = model._log_sf_function(x, [1.0], **JOINT_ITEM)
    f_hat = float(f(u_hat))

    def psi(v):
        return anp.log(-log_sf(reported(v)[est])[0])

    inside = {
        "type": "ineq",
        "fun": lambda v: CRIT - 2 * (f(v) - f_hat),
        "jac": grad(lambda v: CRIT - 2 * (f(v) - f_hat)),
    }
    found = []
    for sign in (1.0, -1.0):
        res = minimize(
            lambda v: sign * float(psi(v)),
            u_hat,
            jac=lambda v: sign * np.asarray(grad(psi)(v), float),
            constraints=[inside],
            method="SLSQP",
            options={"ftol": 1e-13, "maxiter": 500},
        )
        found.append(res.x)
    # the lowest log cumulative hazard is the upper survival bound
    found = found[::-1]
    sf_ends = [float(np.exp(-np.exp(psi(v)))) for v in found]
    cb = _quiet(model.cb, x, [1.0], method="lr", **JOINT_ITEM)[0]
    assert cb == pytest.approx(sf_ends, rel=1e-4)
    # the item's own nodes placed again at the ends' parameters (the
    # model's prediction there)
    for v, end in zip(found, sf_ends):
        full = np.array(model.params, float)
        full[est] = reported(v)
        again = float(model.with_params(full).sf(x, [1.0], **JOINT_ITEM)[0])
        assert abs(again - end) < 1e-3


def test_lr_cb_sides_and_scales(model):
    x = np.array([300.0, 450.0, 900.0])
    sf = _quiet(model.cb, x, [1.0], method="lr", **JOINT_ITEM)
    ff = _quiet(model.cb, x, [1.0], on="ff", method="lr", **JOINT_ITEM)
    lower = _quiet(
        model.cb,
        x,
        [1.0],
        method="lr",
        bound="lower",
        alpha_ci=0.025,
        **JOINT_ITEM,
    )
    # at or before 'given' the item is running: [1, 1]
    assert np.all(sf[0] == 1.0)
    assert np.allclose(ff, 1.0 - sf[:, ::-1], rtol=0, atol=1e-12)
    assert np.allclose(lower, sf[:, 0], rtol=1e-6)
    point = model.sf(x, [1.0], **JOINT_ITEM)
    assert np.all((sf[1:, 0] < point[1:]) & (point[1:] < sf[1:, 1]))


# -- the bootstrap ---------------------------------------------------------


def _hand_fit(model, data, counts):
    keep = counts > 0
    return _quiet(
        WeibullJointPH.fit,
        data["x"][keep],
        c=data["c"][keep],
        n=counts[keep],
        Z=data["Z"][keep],
        markers=[m for m, k in zip(data["markers"], keep) if k],
        marker_reference=model.marker_reference,
    )


def test_the_refits_are_fits_of_the_resampled_items(model, data):
    """The engine's refits on four draws are the public fit of the items
    drawn (an item of count n drawn as n items), to rounding; the
    bootstrap interval is the percentile interval of those fits."""
    refits = _bounds.refit_bounds(model).refits(4, 7)
    assert refits.failed == refits.no_estimate == 0
    rs = Resampling(np.asarray(data["n"]), lambda r: r)
    rng = np.random.default_rng(7)
    hand = [_hand_fit(model, data, rs.draw(rng).counts) for _ in range(4)]
    for ours, theirs in zip(refits.fits, hand):
        assert np.allclose(ours.params, theirs.params, rtol=1e-9, atol=0)
    k = model.parameter_names.index("marker_effect")
    values = np.array([[h.params[k]] for h in hand])
    expected = percentile_interval(
        values, 0.05, "two-sided", [model.params[k]]
    )
    cb = _quiet(
        model.param_cb,
        "marker_effect",
        method="bootstrap",
        n_boot=4,
        random_state=7,
    )
    assert np.array_equal(cb, np.ravel(expected))


def test_an_item_of_count_two_is_two_items(model, data):
    counts = np.asarray(data["n"]).copy()
    twice = _hand_fit(model, data, counts)
    keep = np.ones(counts.size, bool)
    rows = np.repeat(np.arange(counts.size), counts)
    separate = _quiet(
        WeibullJointPH.fit,
        data["x"][rows],
        c=data["c"][rows],
        Z=data["Z"][rows],
        markers=[data["markers"][r] for r in rows],
        marker_reference=model.marker_reference,
    )
    assert keep.all()
    assert np.allclose(twice.params, separate.params, rtol=1e-6)


def test_a_covariate_all_zero_in_a_resample_is_absent_not_fatal(model, data):
    """No item at z = 1: z's coefficients are absent from that refit,
    which is kept for the other parameters; all at z = 1 (z constant but
    not 0, taken by the baseline): left out."""
    rb = _bounds.refit_bounds(model)
    refit = rb.resampling().refit
    z = np.asarray(data["Z"])[:, 0]
    n = np.asarray(data["n"])
    zero = np.where(z == 0, n, 0)
    fit = _quiet(refit, Resample(zero, np.repeat(np.arange(n.size), zero)))
    values = _bounds.refit_params(fit)
    names = model.parameter_names
    for k, name in enumerate(names):
        assert np.isnan(values[k]) == (
            name in ("a_coef_0", "b_coef_0", "coef_0")
        )
    one = np.where(z == 1, n, 0)
    with pytest.raises(ValueError):
        _quiet(refit, Resample(one, np.repeat(np.arange(n.size), one)))


def test_a_refits_correlation_of_a_spread_at_zero_is_missing(model):
    held = type(model).__new__(type(model))
    held.__dict__.update(model.__dict__)
    params = np.array(model.params, float)
    params[model.parameter_names.index("sd_b")] = 0.0
    held.params = params
    values = _bounds.refit_params(held)
    assert held.spreads_at_zero == ["b"]
    k = model.parameter_names.index("corr_a_b")
    assert np.isnan(values[k])
    assert np.sum(np.isnan(values)) == 1


def test_bootstrap_cb_reads_each_refits_prediction(model):
    x = np.array([300.0, 600.0])
    cb = _quiet(
        model.cb,
        x,
        [1.0],
        method="bootstrap",
        n_boot=4,
        random_state=7,
        **JOINT_ITEM,
    )
    refits = _bounds.refit_bounds(model).refits(4, 7)
    draws = np.array([f.sf(x, [1.0], **JOINT_ITEM) for f in refits.fits])
    expected = percentile_interval(
        draws, 0.05, "two-sided", model.sf(x, [1.0], **JOINT_ITEM)
    )
    assert np.array_equal(cb, expected)
    assert np.all(cb[0] == 1.0)


def test_bca_runs_on_param_cb(model):
    cb = _quiet(
        model.param_cb,
        "marker_effect",
        method="bca",
        n_boot=20,
        random_state=1,
    )
    assert cb.shape == (2,) and cb[0] < cb[1]


# -- what is refused -------------------------------------------------------


def _no_issue(message):
    assert not re.search(r"#\d", message)


def test_a_restored_model_refuses_the_bounds_that_need_its_data(model):
    restored = surpyval.from_dict(json.loads(json.dumps(model.to_dict())))
    assert "_fit_data" not in model.to_dict()
    for method in ("lr", "bootstrap"):
        with pytest.raises(ValueError, match="restored from a dict") as caught:
            restored.param_cb("alpha", method=method)
        _no_issue(str(caught.value))
        with pytest.raises(ValueError, match="restored from a dict"):
            restored.cb([600.0], [1.0], method=method, **JOINT_ITEM)
    assert restored.param_cb("alpha") == pytest.approx(model.param_cb("alpha"))


def test_a_model_from_with_params_has_no_bounds(model):
    other = model.with_params(model.params)
    assert other._fit_data is None
    with pytest.raises(ValueError):
        other.param_cb("alpha", method="lr")


def test_pickling_keeps_the_bounds(model):
    before = _quiet(model.param_cb, "beta", method="lr")
    _quiet(
        model.param_cb, "beta", method="bootstrap", n_boot=4, random_state=7
    )
    again = pickle.loads(pickle.dumps(model))
    assert np.array_equal(_quiet(again.param_cb, "beta", method="lr"), before)


def test_a_two_stage_fit_refuses_lr_and_runs_the_bootstrap(data):
    fit = _quiet(WeibullJointPH.fit, **data, how="two-stage")
    with pytest.raises(ValueError) as caught:
        fit.param_cb("marker_effect", method="lr")
    message = str(caught.value)
    assert "two-stage" in message and "no likelihood" in message
    assert "Tsiatis" in message and "method='bootstrap'" in message
    _no_issue(message)
    with pytest.raises(ValueError, match="two-stage"):
        fit.cb([600.0], [1.0], method="lr", **JOINT_ITEM)
    cb = _quiet(
        fit.param_cb, "a", method="bootstrap", n_boot=5, random_state=1
    )
    assert np.all(np.isfinite(cb))


@pytest.fixture(scope="module")
def on_edge():
    """A correlation of -1 held on its edge (test_joint_edges)."""
    data = simulate_path(
        LinearPath, [3.0, 1 / 365], [0.5, 0.0], 0.4, n=150, seed=0
    )
    return _quiet(JointPH(Weibull, LinearPath, varying=("a", "b")).fit, data)


def test_a_parameter_held_on_its_edge_refuses_lr(on_edge):
    assert on_edge.perfect_correlations == ["corr_a_b"]
    with pytest.raises(ValueError) as caught:
        on_edge.param_cb("corr_a_b", method="lr")
    message = str(caught.value)
    assert "Self" in message and "Liang" in message
    assert "method='bootstrap'" in message
    _no_issue(message)
    with pytest.raises(ValueError, match="Liang"):
        on_edge.cb([600.0], method="lr", markers={0.0: 3.0}, given=100.0)
    cb = _quiet(
        on_edge.param_cb,
        "corr_a_b",
        method="bootstrap",
        n_boot=3,
        random_state=1,
    )
    assert cb.shape == (2,)
    # a parameter not held keeps its profile interval
    lo, hi = _quiet(on_edge.param_cb, "sd_noise", method="lr")
    assert lo < on_edge.params[on_edge.parameter_names.index("sd_noise")] < hi
