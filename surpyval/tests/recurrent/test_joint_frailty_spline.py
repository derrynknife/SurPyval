"""``JointFrailty`` with a spline for the recurrent baseline
(``baseline=SplineNHPP(knots)``).

Checked against the Weibull model where the two are the same (no interior
knots, or a spline that is a straight line), a likelihood and an expected
count integrated here, and the truth of simulated fleets.
"""

import json
import pickle

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.stats import gamma as gamma_law

import surpyval as surv
from surpyval.recurrent import (
    CoxLewis,
    CrowAMSAA,
    JointFrailty,
    SplineNHPP,
)
from surpyval.tests._helpers import no_warnings

KNOTS = np.log([2.0, 8.0, 20.0, 60.0])
BATHTUB = [-0.4, 0.5, 0.2, -0.25]
X = np.array([0.5, 5.0, 20.0, 45.0, 80.0])


def _truth(**kw):
    return JointFrailty.from_params(
        BATHTUB,
        (60.0, 1.5),
        0.5,
        1.0,
        [0.4],
        [0.3],
        baseline=SplineNHPP(KNOTS),
        **kw,
    )


@pytest.fixture(scope="module")
def fleet():
    Z = np.tile([[0.0], [1.0]], (40, 1))
    return _truth().random(80, Z, end=50.0, random_state=1)


@pytest.fixture(scope="module")
def model(fleet):
    return no_warnings(
        lambda: JointFrailty.fit(**fleet, baseline=SplineNHPP(2))
    )


def test_a_straight_spline_is_the_weibull_model():
    weibull = JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 0.5, 1.0)
    line = JointFrailty.from_params(
        (-1.2 * np.log(10.0), 1.2, 0.0, 0.0),
        (20.0, 1.5),
        0.5,
        1.0,
        baseline=SplineNHPP(KNOTS),
    )
    for name in ("cif", "iif", "mcf", "sf", "ff", "Hf", "hf", "df"):
        assert_allclose(
            getattr(line, name)(X), getattr(weibull, name)(X), rtol=1e-12
        )
        for u in (0.3, 2.0):
            assert_allclose(
                getattr(line, name)(X, frailty=u),
                getattr(weibull, name)(X, frailty=u),
                rtol=1e-12,
            )
    a = weibull.random(20, end=15.0, random_state=2)
    b = line.random(20, end=15.0, random_state=2)
    for key in a:
        assert_allclose(b[key], a[key], rtol=1e-12)


def test_with_no_knots_it_is_the_weibull_fit(fleet):
    weibull = JointFrailty.fit(**fleet)
    line = JointFrailty.fit(**fleet, baseline=SplineNHPP(0))
    assert_allclose(line.log_likelihood, weibull.log_likelihood, rtol=1e-10)
    assert_allclose(line.params[2:], weibull.params[2:], rtol=1e-4)
    scale, shape = weibull.params[:2]
    assert_allclose(
        line.params[:2], [-shape * np.log(scale), shape], rtol=1e-4
    )
    assert_allclose(line.mcf_cb(X, [1.0]), weibull.mcf_cb(X, [1.0]), rtol=1e-3)
    # CrowAMSAA names the default
    named = JointFrailty.fit(**fleet, baseline=CrowAMSAA)
    assert named.baseline is None
    assert_allclose(named.params, weibull.params, rtol=0)


def test_the_likelihood_is_the_integrated_one(fleet, model):
    p = dict(zip(model.parameter_names, model.params))
    theta, alpha = model.theta, model.alpha
    total = 0.0
    for unit in np.unique(fleet["i"]):
        rows = fleet["i"] == unit
        x, c = fleet["x"][rows], fleet["c"][rows]
        z, died = float(fleet["Z"][rows][0, 0]), fleet["terminal"][rows].max()
        end = float(x[c == 1][0])
        # the intensity and hazard at frailty 1, by the model's functions
        rate = np.asarray(model.iif(x[c == 0], [z], frailty=1.0))
        A = float(model.cif(end, [z], frailty=1.0))
        scale, shape = p["terminal_scale"], p["terminal_shape"]
        effect = np.exp(model.gamma[0] * z)
        B = effect * (end / scale) ** shape
        h = effect * shape / scale * (end / scale) ** (shape - 1)
        n = rate.size + alpha * died

        def of(u):
            return (
                u**n
                * np.exp(-u * A - u**alpha * B)
                * gamma_law.pdf(u, 1 / theta, scale=theta)
            )

        inside = quad(of, 0, 2, epsabs=0, epsrel=1e-10, limit=400)[0]
        inside += quad(of, 2, 60, epsabs=0, epsrel=1e-10, limit=400)[0]
        total += np.sum(np.log(rate)) + died * np.log(h) + np.log(inside)
    assert_allclose(model.log_likelihood, total, rtol=1e-7)


@pytest.mark.parametrize("at", [0.5, 20.0, 45.0, 300.0])
def test_the_expected_count_is_the_integral(model, at):
    u, p = 1.3, dict(zip(model.parameter_names, model.params))

    def of(s):
        H = np.exp(model.gamma[0])
        H *= (s / p["terminal_scale"]) ** p["terminal_shape"]
        return float(model.iif(s, [1.0], frailty=u)) * np.exp(
            -(u**model.alpha) * H
        )

    breaks = [k for k in np.exp(model.baseline.knots) if k < at]
    want = quad(of, 0, at, points=breaks, limit=400, epsabs=0, epsrel=1e-11)
    assert_allclose(model.mcf(at, [1.0], frailty=u), want[0], rtol=1e-9)


def test_a_bathtub_with_a_terminal_event_is_recovered():
    # 400 units: each parameter within 4 standard errors of the truth, on
    # the truth's knots
    truth = _truth()
    Z = np.tile([[0.0], [1.0]], (200, 1))
    rows = truth.random(400, Z, end=50.0, random_state=20261225)
    fit = JointFrailty.fit(**rows, baseline=SplineNHPP(KNOTS))
    assert fit.maximum == "not proven"
    error = np.sqrt(np.diag(fit.covariance()))
    assert np.all(np.abs(fit.params - truth.params) < 4 * error)


def test_names_parts_and_printing(model):
    names = model.parameter_names
    assert names[:4] == ["gamma_0", "gamma_1", "gamma_2", "gamma_3"]
    assert names[4:8] == ["terminal_scale", "terminal_shape", "theta", "alpha"]
    assert model.theta == model.params[6] and model.alpha == model.params[7]
    assert_allclose(model.beta, model.params[8:9])
    assert_allclose(model.gamma, model.params[9:])
    assert "spline (recurrent)" in repr(model)
    assert "Knots (in time)" in repr(model)
    assert len(model.parameter_bounds) == 10


def test_bounds_of_every_kind(model):
    here = float(model.cif(20.0, [1.0]))
    for how in ("wald", "lr"):
        low, high = np.ravel(model.cif_cb(20.0, [1.0], method=how))
        assert low < here < high
        assert_allclose([low, high], [here / 1.3, here * 1.3], rtol=0.1)
    low, high = model.param_cb("gamma_1")
    assert 0 < low < model.params[1] < high
    with pytest.warns(match="few"):
        low, high = np.ravel(
            model.cif_cb(
                20.0, [1.0], method="bootstrap", n_boot=10, random_state=1
            )
        )
    assert low < high
    assert (model.frailty_tests()["p"] < 0.01).all()


def test_saved_and_read_back(fleet, model):
    for again in (
        surv.from_dict(json.loads(json.dumps(model.to_dict()))),
        pickle.loads(pickle.dumps(model)),
    ):
        assert_allclose(again.baseline.knots, model.baseline.knots, rtol=0)
        for name in ("cif", "mcf", "sf"):
            assert_allclose(
                getattr(again, name)(X, [1.0]),
                getattr(model, name)(X, [1.0]),
                rtol=0,
            )
        assert_allclose(again.cif_cb(X, [1.0]), model.cif_cb(X, [1.0]))
    # a Weibull model is saved as it always was
    weibull = JointFrailty.from_params((10.0, 1.2), (20.0, 1.5), 0.5, 1.0)
    saved = weibull.to_dict()
    assert "baseline" not in saved
    assert surv.from_dict(saved).baseline is None


def test_what_it_does_not_take_is_refused(fleet):
    def fit(**kw):
        return JointFrailty.fit(**{**fleet, **kw})

    for call, message in (
        (
            lambda: fit(baseline=SplineNHPP(1), time_scale="gap"),
            "not offered with time_scale='gap'",
        ),
        (lambda: fit(baseline=CoxLewis), "SplineNHPP"),
        (
            lambda: fit(baseline=SplineNHPP(1), init=[1.0]),
            "must have 9 values",
        ),
        (
            lambda: fit(
                baseline=SplineNHPP(KNOTS),
                init=[0, 0.1, 3, -3, 60, 1.5, 0.5, 1, 0, 0],
            ),
            "no cumulative intensity",
        ),
        (
            lambda: JointFrailty.from_params(
                [0, 0.1, 3, -3], (20, 1.5), 0.5, 1, baseline=SplineNHPP(KNOTS)
            ),
            "not a cumulative intensity",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            call()


def test_a_spline_that_falls_is_refused():
    rng = np.random.default_rng(0)
    early, late = rng.weibull(1.5, 8) * 2, 60 + rng.weibull(2, 8) * 10
    events = np.sort(np.r_[early, late])
    x = np.r_[events, events * 1.01, 90.0, 90.0]
    i = np.r_[np.repeat([1, 2], 16), 1, 2]
    c = np.repeat([0, 1], [32, 2])
    ended = np.r_[np.zeros(32, dtype=int), 1, 0]
    with pytest.raises(ValueError, match="Fit with fewer knots"):
        JointFrailty.fit(x, i=i, c=c, terminal=ended, baseline=SplineNHPP(3))
