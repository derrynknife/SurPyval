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

import copy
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
from surpyval.tests._helpers import PAST_TESTED
from surpyval.tests.conformance.registry_fixtures import (
    JOINT_ITEM,
    joint_data,
)
from surpyval.tests.univariate.joint._fleet import (
    TRUTH,
    simulate,
    simulate_path,
)
from surpyval.univariate.joint import _bounds
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint import joint_ph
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


@pytest.fixture
def by_the_search(monkeypatch):
    """Newton's method (``_newton``), asked before the region's search, is to
    leave every bound to it."""
    monkeypatch.setattr(_bounds, "_by_newton", lambda *args: None)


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


def test_a_point_next_to_another_is_worth_what_it_is_alone(model, monkeypatch):
    # A search asks for likelihoods a difference's step apart, a hundred
    # thousand of them for one bound: the modes and the checks of the nodes
    # are taken from the last point that stands with room to spare
    region = _bounds.region(model)
    whole = []
    settled = lk.settled_nodes

    def counted(*args, **kwargs):
        whole.append(1)
        return settled(*args, **kwargs)

    monkeypatch.setattr(lk, "settled_nodes", counted)
    rng = np.random.default_rng(6)
    spread = 3.0 * np.where(np.isnan(se := model.standard_errors()), 0.0, se)
    points = []
    for _ in range(5):
        at = region.params + spread * rng.uniform(-1.0, 1.0, spread.size)
        points.append(at)
        for step in (1e-6, 1e-4, 3e-3):
            moved = at * (1.0 + step * rng.uniform(-1.0, 1.0, at.size))
            points.append(moved)
    # (a region of its own: the fit's keeps the last point it was asked for)
    del model.__dict__["_lr_region"]
    region = _bounds.region(model)
    whole.clear()
    together = [region.neg_ll(at) for at in points]
    assert len(whole) <= 7
    # (and another: that one keeps what it has given)
    monkeypatch.setattr(_bounds, "_NEAR", 0.0)
    del model.__dict__["_lr_region"]
    region = _bounds.region(model)
    whole.clear()
    alone = [region.neg_ll(at) for at in points[1:] + points[:1]]
    assert len(whole) == len(points)
    np.testing.assert_allclose(
        together, alone[-1:] + alone[:-1], rtol=0, atol=1e-9
    )


def test_a_split_or_a_grid_near_its_limit_is_not_passed_on():
    placed = lk.Placed(((), None))
    placed.value, placed.error, placed.grid = 1.0, 0.0, 0.0
    assert placed.sure
    for name, value in (
        ("value", np.inf),
        ("error", lk.AGE_TOL / 2),
        ("coarser", 2 * lk.AGE_TOL),
        ("grid", lk.GRID_LOST / 2),
    ):
        kept = getattr(placed, name)
        setattr(placed, name, value)
        assert not placed.sure
        setattr(placed, name, kept)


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
    """A record of count 2 is two items of their own (the engine's
    resample carries counts), as the same row given twice is."""
    counts = np.asarray(data["n"])
    twice = _hand_fit(model, data, counts)
    rows = np.repeat(np.arange(counts.size), counts)
    separate = _quiet(
        WeibullJointPH.fit,
        data["x"][rows],
        c=data["c"][rows],
        Z=data["Z"][rows],
        markers=[data["markers"][r] for r in rows],
        marker_reference=model.marker_reference,
    )
    assert np.allclose(twice.params, separate.params, rtol=1e-6)


def _resample(n, keep):
    """The resample of the rows ``keep`` (each once, at its count)."""
    counts = np.where(keep, n, 0)
    return Resample(counts, np.repeat(np.arange(n.size), counts))


@pytest.mark.parametrize("which", ["causes", "markers"])
def test_a_refit_subsets_the_causes_and_the_readings(which):
    """A refit of a resample (every third item left out) is the public fit
    of those items: their failure modes, or their readings of each
    marker, kept with them."""
    from surpyval.tests.conformance.registry_fixtures import (
        joint_causes_data,
        joint_markers_data,
    )

    if which == "causes":
        d, fitter = joint_causes_data(), WeibullJointPH
    else:
        d = joint_markers_data()
        fitter = JointPH(
            Weibull,
            {"vibration": LinearPath, "temperature": LinearPath},
            varying=["vibration.a", "temperature.a"],
        )
    fit = _quiet(fitter.fit, **d)
    n = np.asarray(d["n"])
    keep = np.arange(n.size) % 3 != 0
    ours = _quiet(
        _bounds.refit_bounds(fit).resampling().refit, _resample(n, keep)
    )
    kwargs = {
        key: (
            [v for v, k in zip(value, keep) if k]
            if isinstance(value, list)
            else np.asarray(value, dtype=object if key == "e" else None)[keep]
        )
        for key, value in d.items()
    }
    theirs = _quiet(
        fitter.fit, **kwargs, marker_reference=fit.marker_reference
    )
    assert np.allclose(ours.params, theirs.params, rtol=1e-9, atol=0)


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
    boot = _quiet(
        model.param_cb, "beta", method="bootstrap", n_boot=4, random_state=7
    )
    again = pickle.loads(pickle.dumps(model))
    assert np.array_equal(_quiet(again.param_cb, "beta", method="lr"), before)
    assert np.array_equal(
        _quiet(
            again.param_cb,
            "beta",
            method="bootstrap",
            n_boot=4,
            random_state=7,
        ),
        boot,
    )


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


# Weekly only (the calibration mark; .github/calibration_plan.py's
# WEEKLY_ONLY, the maintainer's decision of 16 Dec 2026): 402 s, 499 s
# and over 2,400 s on three runners of one release run (#1837).
@pytest.mark.calibration
def test_a_parameter_held_on_its_edge_has_lr_bounds(on_edge):
    # The region is the whole model's, off the edge too (#1746;
    # test_joint_edge_bounds.py checks it): the correlation's interval is
    # its range (the slope's spread is ~1e-5, so the data hardly inform
    # it).
    assert on_edge.perfect_correlations == ["corr_a_b"]
    lo, hi = _quiet(on_edge.param_cb, "corr_a_b", method="lr")
    assert (lo, hi) == (-1.0, 1.0)
    cb = _quiet(
        on_edge.param_cb,
        "corr_a_b",
        method="bootstrap",
        n_boot=3,
        random_state=1,
    )
    assert cb.shape == (2,)
    assert np.all(np.isfinite(on_edge.param_cb("sd_noise")))


def test_a_refit_without_the_items_level_does_not_predict_for_it(model, data):
    """A refit whose resample has no item at z = 1 has no coefficient of
    z: it cannot predict for an item at z = 1, and is left out of that
    item's bounds (with a warning), not read as a coefficient of 0; it
    predicts for an item at z = 0."""
    from surpyval._bootstrap import Refits

    rb = _bounds.refit_bounds(model)
    n = np.asarray(data["n"])
    z = np.asarray(data["Z"])[:, 0]
    without = _quiet(rb.resampling().refit, _resample(n, z == 0))
    others = rb.refits(2, 7).fits
    fits = [without, *others]
    rb._kept[(3, 99)] = Refits(3, np.empty(0), fits, np.arange(3))
    x = np.array([600.0, 900.0])
    with pytest.warns(UserWarning, match="1 of the 3 bootstrap refits"):
        at_one = model.cb(
            x,
            [1.0],
            method="bootstrap",
            n_boot=3,
            random_state=99,
            **JOINT_ITEM,
        )
    draws = np.array([f.sf(x, [1.0], **JOINT_ITEM) for f in others])
    expected = percentile_interval(
        draws, 0.05, "two-sided", model.sf(x, [1.0], **JOINT_ITEM)
    )
    assert np.array_equal(at_one, expected)
    at_zero = _quiet(
        model.cb,
        x,
        [0.0],
        method="bootstrap",
        n_boot=3,
        random_state=99,
        **JOINT_ITEM,
    )
    draws = np.array([f.sf(x, [0.0], **JOINT_ITEM) for f in fits])
    expected = percentile_interval(
        draws, 0.05, "two-sided", model.sf(x, [0.0], **JOINT_ITEM)
    )
    assert np.array_equal(at_zero, expected)


@pytest.fixture(scope="module")
def causes():
    from surpyval.tests.conformance.registry_fixtures import (
        joint_causes_data,
    )

    return _quiet(WeibullJointPH.fit, **joint_causes_data())


def test_the_cif_bounds(causes):
    """A mode's chance: the likelihood-ratio bound brackets the estimate,
    its one side is the two-sided end at twice the level, and the
    bootstrap is the percentile interval of each refit's chance."""
    x = np.array([600.0])
    mode = causes.causes[0]
    est = causes._prediction(x, [1.0], *JOINT_ITEM.values(), "cif", 0)
    two = _quiet(
        causes.cb,
        x,
        [1.0],
        on="cif",
        mode=mode,
        method="lr",
        alpha_ci=0.1,
        **JOINT_ITEM,
    )[0]
    assert two[0] < est[0] < two[1]
    upper = _quiet(
        causes.cb,
        x,
        [1.0],
        on="cif",
        mode=mode,
        method="lr",
        bound="upper",
        alpha_ci=0.05,
        **JOINT_ITEM,
    )[0]
    assert upper == pytest.approx(two[1], rel=1e-6)
    boot = _quiet(
        causes.cb,
        x,
        [1.0],
        on="cif",
        mode=mode,
        method="bootstrap",
        n_boot=4,
        random_state=7,
        **JOINT_ITEM,
    )
    refits = _bounds.refit_bounds(causes).refits(4, 7)
    draws = np.array(
        [
            f._prediction(x, [1.0], *JOINT_ITEM.values(), "cif", 0)
            for f in refits.fits
        ]
    )
    assert np.array_equal(
        boot, percentile_interval(draws, 0.05, "two-sided", est)
    )


def test_a_point_asked_again_has_the_same_likelihood_to_the_last_bit():
    # A point next to the last one has its modes searched for from there, and
    # its last digits with them: 19 of these 60 points gave another number
    # after other points, or asked twice running
    from surpyval.tests._helpers import fresh_conformance_fit

    model = fresh_conformance_fit("WeibullJointPH[value+slope]")
    region = _bounds.region(model)
    fit = np.array(region.params)
    rng = np.random.default_rng(4)
    for _ in range(60):
        point = fit * (1 + 0.004 * rng.normal(size=fit.size))
        beside = point * (1 + 0.002 * rng.normal(size=fit.size))
        first = region.neg_ll(point)
        assert region.neg_ll(point) == first
        for other in (beside, fit * 1.05, fit):
            region.neg_ll(other)
            assert region.neg_ll(point) == first
    # it is the region's own: no saved model, copy or other region has it
    region.neg_ll(fit)
    assert _bounds.region(model) is region
    for other in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert "_lr_region" not in other.__dict__
    assert "_lr_region" not in str(model.to_dict())


def test_a_likelihood_whose_modes_were_not_found_is_not_kept(monkeypatch):
    # a search counts those (``guard_count``), each time that it asks
    from surpyval.univariate.joint import _likelihood

    count = [0]
    monkeypatch.setattr(_likelihood, "unsettled_searches", lambda: count[0])

    def likelihood(theta):
        count[0] += int(theta[0] > 1)
        return theta[0]

    kept = _bounds._Kept(likelihood)
    for _ in range(2):
        assert [kept([0.5]), kept([2.0])] == [0.5, 2.0]
    assert count[0] == 2


def test_likelihoods_kept_are_let_go_by_the_half(monkeypatch):
    monkeypatch.setattr(_bounds, "_KEPT", 3)
    kept = _bounds._Kept(np.sum)
    for k in range(8):
        kept.put(bytes([k]), float(k))
        assert kept.get(bytes([k])) == k
    assert [kept.get(bytes([k])) for k in range(8)] == [
        *[None] * 3,
        *[3.0, 4.0, 5.0, 6.0, 7.0],
    ]


def test_the_likelihood_does_not_depend_on_the_point_asked_before():
    # Each item's mode is searched from its mode at the fit, whatever was
    # asked for before (#1964). It was searched from the last point's: from
    # this one's, which the search of sf(1200)'s 99% bound asks for, the
    # likelihood read 2.5e99 next to the fit, and the bound asked for next
    # was nan; after the whole search it was the estimate, with no warning.
    from surpyval.tests._helpers import fresh_conformance_fit

    model = fresh_conformance_fit("WeibullJointPH[value+slope]")
    far = {
        "a": 3.02374,
        "a_coef_0": -0.0814302,
        "b": 7.70529,
        "b_coef_0": -7.70163,
        "sd_a": 0.562281,
        "sd_b": 0.00102327,
        "corr_a_b": 0.3477,
        "sd_noise": 0.414661,
        "alpha": 291.882,
        "beta": 1.43834,
        "coef_0": 0.898421,
        "marker_effect": 2.01109,
        "slope_effect": -1089.3,
    }
    far = np.array([far[name] for name in model.parameter_names])
    region = _bounds.region(model)
    fit = np.array(region.params)
    alone = [region.neg_ll(theta) for theta in (fit, fit * 1.001)]
    assert alone == pytest.approx([479.897039, 479.898078], abs=1e-6)
    out = region.neg_ll(far)
    assert out > 1e8
    assert region.neg_ll(fit * 1.001) == alone[1]
    assert region.neg_ll(fit) == alone[0]
    assert region.neg_ll(far) == out
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = model.cb(
            [450.0],
            [1.0],
            markers={0.0: 3.1, 120.0: 3.4, 240.0: 3.6, 360.0: 3.9},
            given=400.0,
            on="sf",
            alpha_ci=0.01,
            bound="lower",
            method="lr",
        )
    # (as on a fit asked nothing before; the estimate is 0.90187844)
    assert lower == pytest.approx([0.8342089050], rel=1e-8)


#: Points far from three fits of ``truth`` below, in the order of
#: ``parameter_names`` (a, b, sd_a, sd_b, corr_a_b, sd_noise, alpha, beta,
#: marker_effect), with the negative log-likelihood there: by the nodes at
#: each item's mode, the mode searched from the last one's in a walk out from
#: the fit, and the cumulative hazard along each node's path in closed form
#: (Kummer's function). By 15 ages over a life, whatever the hazard, they
#: were 335.7217765, 636.0996017 and 8889.9608677: the marker changes it by
#: up to e^123, e^386 and e^157 over one here.
_FAR = {
    (12, 125): (
        [-0.7698, -2.392e-5, 91.38, 2.551e-3, -0.99, 2.726, 1.857e5, 2.873]
        + [92.81],
        335.7438254256,
    ),
    (18, 9): (
        [2.17149, 0.0276131, 2.10073, 0.220082, -0.425708, 0.642343, 1924.36]
        + [3.53632, 66.2208],
        636.5637934171,
    ),
    (12, 1): (
        [2.25799, 0.00476714, 3.06893, 0.00844934, 0.999, 1.36552, 1.20681]
        + [30.2078, 11.0536],
        8888.2908345764,
    ),
}


@pytest.mark.parametrize("n, seed", _FAR)
def test_the_likelihood_far_from_the_fit(n, seed):
    # The search for each item's mode started from its mode at the fit and
    # ended after 200 steps, wherever it was: these read 2e56, 8e54 and
    # 15080. At the second and third 200 steps are not enough from the
    # prior's mean either.
    truth = {**TRUTH, "sd_a": 1.8, "sd_b": 1.5 / 365, "marker_effect": 1.6}
    items, _ = simulate(n=n, seed=seed, every=60.0, truth=truth)
    model = WeibullJointPH.fit(surpyval.SurpyvalData.from_items(items))
    assert model.maximum == "not proven"
    point, expected = _FAR[n, seed]
    got = _bounds.region(model).neg_ll(np.array(point))
    assert got == pytest.approx(expected, rel=1e-8)


def test_a_search_without_end_stops_and_warns(monkeypatch, by_the_search):
    # A 99% bound of a fit to 12 items wanders far outside the region and had
    # no end in reach after 3,000 s, so each side of a search stops at
    # ``_MOST_LIKELIHOODS`` likelihoods. The bound is then the furthest point
    # of the region it has met, and the call says that it is not confirmed.
    from surpyval.tests._helpers import fresh_conformance_fit
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    Z = CASE_BY_NAME["WeibullJointPH"].Z[0]

    def lower(model, most):
        monkeypatch.setattr(_bounds, "_MOST_LIKELIHOODS", most)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            (got,) = model.cb(
                [300.0], Z, on="sf", alpha_ci=0.2, bound="lower", method="lr"
            )
        # (the count is of one search: what comes next has no limit)
        assert _bounds.region(model).likelihoods_left == {}
        return got, [str(r.message) for r in rec]

    model = fresh_conformance_fit("WeibullJointPH")
    whole, said = lower(model, 20_000)
    assert whole == pytest.approx(0.7729477555763922, rel=1e-8) and not said
    # Stopped part of the way it is inside the region, short of its end
    model = fresh_conformance_fit("WeibullJointPH")
    part, said = lower(model, 20)
    assert whole * (1 + 1e-6) < part < model.sf([300.0], Z)[0]
    assert len(said) == 1 and "not confirmed" in said[0]
    # (naming a method that this model has: #2043)
    assert said[0].endswith("Check it with method='bootstrap'.")
    # ... also where no straight line within the region joins the points it
    # met to the estimate: the bound came back as the estimate itself
    with monkeypatch.context() as patch:
        patch.setattr(_bounds._LimitedSearch, "joined", lambda *a: False)
        unjoined, said = lower(fresh_conformance_fit("WeibullJointPH"), 20)
    assert unjoined == pytest.approx(part, rel=1e-6)
    assert len(said) == 1 and "not confirmed" in said[0]
    # ... and a search with enough of them is as on a fit asked nothing
    again, said = lower(model, 20_000)
    assert again == pytest.approx(whole, rel=1e-8) and not said


def test_a_point_a_little_better_than_the_fit_does_not_stop_a_bound():
    # The fit holds the nodes while it searches, and the region places
    # them at each point: beside this fit, a verified maximum, a point's
    # log-likelihood is 9e-5 better. The shared search takes anything more
    # than 3e-6 better for a likelihood that has failed, and the bound
    # raised ("The function value at x=0.0031... is NaN", #1964). The
    # survival at the bound's own parameters is 0.9927907037 by a two
    # dimensional trapezoid on 601 x 601 points, and the deviance there, with
    # the cumulative hazards in closed form, 6.6348967 (its 99% point is
    # 6.6348966). (It was 0.9928106889 with 15 ages for each integral over an
    # item's life, where that deviance is 6.6516; and 0.9929343196 with the
    # prediction on 15 fixed points besides, #2234.)
    truth = {**TRUTH, "sd_a": 1.8, "sd_b": 1.5 / 365, "marker_effect": 1.6}
    items, _ = simulate(n=18, seed=18, every=60.0, truth=truth)
    model = WeibullJointPH.fit(surpyval.SurpyvalData.from_items(items))
    assert model.maximum == "not proven"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", PAST_TESTED)
        upper = model.cb(
            [250.0],
            markers={0.0: 3.0, 60.0: 3.3, 120.0: 3.4},
            given=130.0,
            alpha_ci=0.005,
            bound="upper",
            method="lr",
        )
    assert upper == pytest.approx([0.9927907037], rel=1e-8)


def test_the_check_after_a_search_leaves_the_likelihood_as_it_was(
    by_the_search,
):
    # The searches keep each likelihood they computed, and the check after
    # a search evaluates points of its own: it leaves what they kept as it
    # found it, so the bound at 300 asked with 100 before it is the same
    # as alone to rounding. (It was 0.82664849 with the check changing it,
    # when each item's mode was searched from the last point's, #1964.)
    from surpyval.tests._helpers import fresh_conformance_fit
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME["WeibullJointPH"]

    def lower(times):
        model = fresh_conformance_fit("WeibullJointPH")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.ravel(
                model.cb(
                    times,
                    case.Z[0],
                    on="sf",
                    alpha_ci=0.2,
                    bound="lower",
                    method="lr",
                )
            )

    both = lower([100.0, 300.0])
    assert both[1] == pytest.approx(0.7729477555763922, rel=1e-12)
    assert both[1] == pytest.approx(lower([300.0])[0], rel=1e-12)


# -- the likelihood's gradient (#1775) --------------------------------------


def _by_differences(f, at, step):
    """The gradient of ``f``: central differences in two steps,
    extrapolated."""
    out = np.empty(at.size)
    for j in range(at.size):

        def central(h, j=j):
            up, down = at.copy(), at.copy()
            up[j] += h
            down[j] -= h
            return (f(up) - f(down)) / (2 * h)

        out[j] = (4 * central(step[j] / 2) - central(step[j])) / 3
    return out


@pytest.mark.parametrize(
    "name",
    [
        "WeibullJointPH",
        "WeibullJointAFT",
        "WeibullJointPH[value+slope]",
        "WeibullJointPH[lag]",
        "WeibullJointPH[causes]",
        "WeibullJointPH[markers]",
    ],
)
def test_the_regions_gradient_is_its_likelihoods(name, monkeypatch):
    # The nodes are placed at each point, so the gradient has the modes'
    # and the roots' movement in it. In units of a standard error, off the
    # maximum, it is the differences' to their own round-off. (With the
    # nodes held it is up to 8e-4 off where the slope is followed.)
    from surpyval.tests._helpers import fresh_conformance_fit
    from surpyval.univariate.joint import _gradient

    def not_asked_for(*args):
        raise AssertionError("differences in place of the exact gradient")

    model = fresh_conformance_fit(name)
    region = _bounds.region(model)
    se = np.sqrt(np.diag(model.covariance()))
    away = np.random.default_rng(1).uniform(-1, 1, se.size)
    at = region.params + se * away
    by_differences = _by_differences(region.neg_ll, at, 2e-3 * se)
    monkeypatch.setattr(_gradient, "bounded_differences", not_asked_for)
    exact = region.neg_ll_grad(at)
    assert np.max(np.abs(exact * se)) > 1
    np.testing.assert_allclose(exact * se, by_differences * se, atol=1e-8)


def test_the_gradient_with_every_kind_of_censoring_and_truncation(model):
    # Interval and left censored items, and truncated ones, whose chance of
    # being in the data is an integral with nodes of its own.
    from surpyval.tests.univariate.joint.test_joint_extensions import KINDS
    from surpyval.univariate.joint import _gradient
    from surpyval.univariate.joint.joint_model import internal_theta

    kinds = {**KINDS, "Z": KINDS["Z"][:, :1]}
    lik, arrays, _ = likelihood_parts(model, **kinds)
    assert arrays.truncated.any() and np.isfinite(arrays.U).any()
    prior = (None, None)

    def internal(own):
        return internal_theta(own, lik.layout, model._refs)

    def neg_ll(own):
        th = internal(own)
        found = lk.find_modes(th, lik, arrays, prior, far=True)
        placed = lk.nodes_at(th, lik, arrays, found)
        return float(lk.neg_ll_at(th, lik, arrays, placed))

    se = np.sqrt(np.diag(model.covariance()))
    at = np.array(model.params) + 0.5 * se
    exact = _gradient.neg_ll_gradient(
        at,
        internal,
        lik,
        arrays,
        lk.find_modes(internal(at), lik, arrays, prior, far=True),
        np.maximum(np.abs(at), se),
        model.parameter_bounds,
    )
    by_differences = _by_differences(neg_ll, at, 2e-3 * se)
    np.testing.assert_allclose(exact * se, by_differences * se, atol=1e-8)


def test_a_likelihood_ratio_bound_takes_the_gradient(by_the_search):
    # #1775: with differences in place of the gradient this bound took
    # 20,823 likelihoods, and ended at the same two numbers.
    from surpyval.tests._helpers import fresh_conformance_fit

    model = fresh_conformance_fit("WeibullJointPH")
    region = _bounds.region(model)
    asked = {"neg_ll": 0, "neg_ll_grad": 0}

    def counted(name):
        inner = getattr(region, name)

        def count(theta):
            asked[name] += 1
            return inner(theta)

        return count

    for name in asked:
        setattr(region, name, counted(name))
    ends = _quiet(model.param_cb, "alpha", method="lr")
    assert ends == pytest.approx([809.27997315, 3181.60968995], rel=1e-8)
    assert 0 < asked["neg_ll_grad"] < asked["neg_ll"] < 3000


def test_a_settled_items_steps_are_not_halved_with_the_others(monkeypatch):
    # #1775: a point the check after a search asks for. An item at the
    # limit of its rounding had its step halved about 35 times at every
    # pass the other items had left, and moved nothing: 25,033 evaluations
    # of the modes' objective. The likelihood is the same to the last bit.
    from surpyval.tests._helpers import fresh_conformance_fit

    region = _bounds.region(fresh_conformance_fit("WeibullJointPH"))
    objective, asked = lk._mode_objective, []

    def counted(*args):
        asked.append(1)
        return objective(*args)

    monkeypatch.setattr(lk, "_mode_objective", counted)
    far = [48.0051, 44.8778, -49024.9, -49022.4, 2.26463, 40581200.0]
    far += [-0.99725, 4.85557e-06, 2.77506e181, 1.62346e47, -224.592, -176.204]
    value = region.neg_ll(np.array(far))
    assert value == pytest.approx(1.805112596338512e51, rel=1e-8)
    assert len(asked) < 10_000, len(asked)


# -- a search for a mode that does not end at one (#2043) -------------------


def test_a_mode_not_found_is_counted_for_the_searches(model, monkeypatch):
    region = _bounds.region(model)
    at = np.array(region.params)
    effect = list(model.parameter_names).index("marker_effect")

    def neg_ll(marker_effect):
        there = at.copy()
        there[effect] = marker_effect
        return region.neg_ll(there)

    before = region.guard_count()
    for value in (at[effect], 1.1 * at[effect], 5.0):
        neg_ll(value)
    assert region.guard_count() == before
    # The hazard overflows at both starts of some items' searches
    neg_ll(3000.0)
    assert region.guard_count() == before + 1
    # ... and a search stopped at its limit of steps (away from the points
    # above, next to which it would start from the mode itself)
    monkeypatch.setattr(lk, "_FAR_STEPS", 1)
    neg_ll(4.0)
    assert region.guard_count() == before + 2


def test_the_count_of_modes_not_found_is_each_threads_own(model):
    from concurrent.futures import ThreadPoolExecutor

    region = _bounds.region(model)
    over = np.array(region.params)
    over[list(model.parameter_names).index("marker_effect")] = 3000.0
    before = region.guard_count()
    with ThreadPoolExecutor(1) as pool:

        def there():
            region.neg_ll(over)
            return region.guard_count()

        assert pool.submit(there).result() == 1
    assert region.guard_count() == before


def test_a_likelihood_that_cannot_be_computed_is_outside():
    # #2043: a noise sd whose square is past a double's range raised
    # OverflowError out of a 99% bound (of a verified fit of 12 items), and
    # with several modes a baseline scale of 0 raised ZeroDivisionError.
    from surpyval.tests._helpers import fresh_conformance_fit

    for name, parameter, value in (
        ("WeibullJointPH", "sd_noise", 1e200),
        ("WeibullJointPH[causes]", "a: coef_0", 3000.0),
    ):
        fit = fresh_conformance_fit(name)
        region = _bounds.region(fit)
        at = np.array(region.params)
        at[list(fit.parameter_names).index(parameter)] = value
        assert region.neg_ll(at) == np.inf


def test_a_fit_with_a_mode_not_found_is_not_verified(data, monkeypatch):
    # (no search is as near as this asks)
    monkeypatch.setattr(lk, "_SETTLED", -1.0)
    monkeypatch.setattr(lk, "_SETTLED_SHARE", 0.0)
    # (nor are the ends looked at where a search can run off to, as for any
    # fit that is not verified: 98% of the time, and nothing is found there.
    # test_joint_ends.py is about those)
    looked = []

    def no_end(model, arrays, answer, kept, *_):
        looked.append(answer[3])
        return answer, kept

    monkeypatch.setattr(joint_ph, "_towards_an_end", no_end)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fit = WeibullJointPH.fit(**data)
    assert fit.maximum == "unverified"
    said = [str(r.message) for r in rec]
    assert sum("own path parameters did not settle" in s for s in said) == 1
    assert looked and set(looked) == {"unverified"}
