"""Covariates on the misclassification probabilities of
``PanelMultiStateRegression`` (``misclassification_covariates``, R
``msm``'s ``misccovariates``).

The likelihood and the most likely path are checked against a sum over
every path of true states written here with numpy and scipy alone, the
gradient against finite differences and, at far logits, exact values; a
binary covariate that acts on everything against two separate fits; a
covariate that is 0 throughout, and coefficients at 0, against the model
without them; and the estimates against the truth data were simulated
from. R's ``msm`` was not available to compare with.
"""

import itertools
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm
from scipy.special import expit, logit

from surpyval.multistate import (
    PanelMultiState,
    PanelMultiStateRegression,
    ParametricPanelMultiState,
)
from surpyval.multistate._hidden_covariates import softmax_rows
from surpyval.multistate.panel import _possible_starts
from surpyval.serialisation import SCHEMA_VERSION
from surpyval.tests.multistate._misclassified import simulate
from surpyval.tests.multistate.test_panel_misclassification import (
    MIS,
    PI,
    STATES,
    TINY,
    TINY_CENSORED,
    TRANSITIONS,
    Q,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

INDEX = {st: k for k, st in enumerate(STATES)}
HI, IH = MIS
HI_P = "healthy recorded as ill: probability"
HI_D = "healthy recorded as ill: device"
IH_D = "ill recorded as healthy: device"
#: The tiny example's covariates, at each visit: the device that read it
#: and a dose that acts on the intensities.
TINY_Z = np.column_stack(
    [
        [0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0],
        [0.5, 1.0, -0.3, 0.2, 0.0, 0.7, 0.1, 1.2, 0.4, 0.9, 0.3, -0.5, 0.6, 2],
    ]
).astype(float)


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _tiny(Z=TINY_Z, **kwargs):
    kw = dict(
        transitions=TRANSITIONS,
        censored=TINY_CENSORED,
        exact_entry="dead",
        misclassification=MIS,
        initial_probabilities="estimate",
        misclassification_covariates={HI: [0, 1], IH: 0},
        intensity_covariates=1,
        shared=1,
    )
    kw.update(kwargs)
    return _quiet(
        PanelMultiStateRegression.fit, TINY.x, Z, TINY.s, TINY.i, **kw
    )


def _Em(p_hi, p_ih):
    return np.array([[1 - p_hi, p_hi, 0], [p_ih, 1 - p_ih, 0], [0, 0, 1.0]])


def _enumerate(Q_of, E_of, pi):
    """Each unit's likelihood, and its most likely path, over every
    sequence of true states at its visits: ``Q_of(row)`` the intensities
    over the gap that starts at a row, ``E_of(row)`` the misclassification
    matrix of a row's own reading."""
    like, best = [], []
    for _, unit in TINY.groupby("i", sort=False):
        rows, t, seen = list(unit.index), list(unit.x), list(unit.s)
        total, top, top_path = 0.0, -1.0, None
        for path in itertools.product(range(3), repeat=len(t)):
            p = pi[path[0]]
            for j, (state, lab) in enumerate(zip(path, seen)):
                timed = lab == "dead" and j > 0
                if j > 0:
                    Qm = Q_of(rows[j - 1])
                    P = expm(Qm * (t[j] - t[j - 1]))
                    if timed:
                        off = Qm[:, state].copy()
                        off[state] = 0.0
                        p *= P[path[j - 1]] @ off
                    else:
                        p *= P[path[j - 1], state]
                if lab in TINY_CENSORED:
                    p *= state in [INDEX[v] for v in TINY_CENSORED[lab]]
                elif timed:
                    p *= state == INDEX[lab]
                else:
                    p *= E_of(rows[j])[state, INDEX[lab]]
            total += p
            if p > top:
                top, top_path = p, path
        like.append(total)
        best.extend(top_path)
    return np.array(like), [STATES[k] for k in best]


def test_the_likelihood_and_the_path_are_those_of_every_path():
    model = _tiny()
    assert model.parameter_names == [
        "healthy -> ill: intensity",
        "healthy -> dead: intensity",
        "ill -> healthy: intensity",
        "ill -> dead: intensity",
        "z1",
        HI_P,
        "ill recorded as healthy: probability",
        "healthy recorded as ill: z0",
        "healthy recorded as ill: z1",
        "ill recorded as healthy: z0",
        "ill: initial probability",
    ]
    rng = np.random.default_rng(3)
    for _ in range(3):
        q, beta = rng.uniform(0.05, 0.6, 4), rng.normal()
        e, g, p_ill = rng.uniform(0.05, 0.3, 2), rng.normal(0, 1, 3), 0.35
        at = model.with_params(np.r_[q, beta, e, g, p_ill])
        assert_allclose(at.params, np.r_[q, beta, e, g, p_ill], rtol=1e-12)

        def Q_of(row, q=q, beta=beta):
            a, b, c, d = q * np.exp(beta * TINY_Z[row, 1])
            return np.array([[-(a + b), a, b], [c, -(c + d), d], [0, 0, 0.0]])

        def E_of(row, e=e, g=g):
            z = TINY_Z[row]
            return _Em(
                expit(logit(e[0]) + g[0] * z[0] + g[1] * z[1]),
                expit(logit(e[1]) + g[2] * z[0]),
            )

        like, path = _enumerate(Q_of, E_of, [1 - p_ill, p_ill, 0.0])
        lik = at._likelihood()
        assert_allclose(lik.unit_loglik(at._theta), np.log(like), rtol=1e-12)
        assert_allclose(lik.fun(at._theta), -np.log(like).sum(), rtol=1e-12)
        assert_allclose(
            at.misclassification_matrix(TINY_Z[1]), E_of(1), rtol=1e-12
        )
        assert list(at.viterbi().state) == path


def test_several_readings_of_one_state_and_a_held_one():
    """A state misread two ways, with a third held at a value: the
    multinomial logit over what the held one leaves."""
    model = _quiet(
        PanelMultiStateRegression.fit,
        x=np.tile([0.0, 1, 2, 3], 5),
        Z=np.tile([0.0, 1, 2, 1, 0], 4),
        s=list("aabd" "abca" "bacd" "acbd" "abdc"),
        i=np.repeat(np.arange(5), 4),
        transitions=[("a", "b"), ("b", "c"), ("c", "d")],
        misclassification={
            ("b", "a"): None,
            ("b", "c"): None,
            ("b", "d"): 0.1,
            ("c", "a"): None,
            ("c", "b"): 0.2,
            ("d", "c"): 0.1,
            ("d", "a"): 0.05,
        },
        misclassification_covariates={("b", "a"): 0, ("c", "a"): 0},
        intensity_covariates=[],
        initial_probabilities={"a": 0.8, "b": 0.2},
    )
    v = np.r_[0.4, 0.5, 0.6, 0.2, 0.3, 0.1, 0.7, -1.1]
    at = model.with_params(v)
    assert_allclose(at.params, v, rtol=1e-12)
    z = 1.7
    w = np.array([0.4, 0.2 * np.exp(0.7 * z), 0.3])  # b: correct, a, c
    w *= 0.9 / w.sum()
    c = np.array([0.7, 0.1 * np.exp(-1.1 * z)])  # c: correct, a
    c *= 0.8 / c.sum()
    E = at.misclassification_matrix([z])
    assert_allclose(E[1], [w[1], w[0], w[2], 0.1], rtol=1e-12)
    assert_allclose(E[2], [c[1], 0.2, c[0], 0], rtol=1e-12)
    assert_allclose(E[3], [0.05, 0, 0.1, 0.85], rtol=1e-12)
    _check_gradient(at._likelihood(), at._theta)


def _check_gradient(lik, theta, rtol=1e-6):
    h = 1e-6
    numeric = [
        (lik.fun(theta + h * e) - lik.fun(theta - h * e)) / (2 * h)
        for e in np.eye(theta.size)
    ]
    assert_allclose(lik.jac(theta), numeric, rtol=rtol, atol=1e-7)
    assert_allclose(-lik.scores(theta).sum(axis=0), lik.jac(theta), rtol=1e-12)


def test_gradient_agrees_with_finite_differences():
    model = _tiny()
    rng = np.random.default_rng(4)
    for _ in range(3):
        _check_gradient(
            model._likelihood(), rng.normal(0, 0.7, model._theta.size)
        )


# -- far logits (#1940) ------------------------------------------------------
FAR = (-1e4, -800.0, -400.0, -40.0, 40.0, 360.0, 400.0, 800.0, 1e4)


@pytest.mark.parametrize("far", FAR)
def test_a_far_logit_gives_probabilities_and_never_an_exception(far):
    model = _tiny()
    names = model.parameter_names
    lik = model._likelihood()
    for which in (names.index("healthy recorded as ill: z0"), 5):
        theta = model._theta.copy()
        theta[which] = far
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            value, grad = lik(theta)
        assert value == np.inf or np.isfinite(value)
        assert grad.shape == theta.shape
        if np.isfinite(value):
            assert np.all(np.isfinite(grad))
        hd = model._hidden
        eta_e = hd.split(theta[model._layout.P :])[0]
        E, dE = hd.emission_at(eta_e, TINY_Z)
        assert np.all(np.isfinite(E)) and np.all(np.isfinite(dE))
        eta = hd.effects.logits(
            eta_e[: hd.n_e], eta_e[hd.n_e :], hd.effects.standardise(TINY_Z)
        )
        tiny = np.finfo(float).tiny  # (below it, digits are lost)
        assert_allclose(E[:, 0, 1], expit(eta[:, 0]), rtol=1e-13, atol=tiny)
        assert_allclose(E[:, 0, 0], expit(-eta[:, 0]), rtol=1e-13, atol=tiny)
        assert_allclose(E.sum(axis=2), 1.0, rtol=1e-15)


@pytest.mark.parametrize("which", [5, 7])
@pytest.mark.parametrize("at", [-30.0, 25.0])
def test_the_gradient_at_a_far_logit(which, at):
    """Where the chances are all but 0 or 1 and the likelihood is still a
    number: against central differences."""
    model = _tiny()
    theta = model._theta * 0 - 0.3
    theta[which] = at
    _check_gradient(model._likelihood(), theta, rtol=1e-5)


def test_the_softmax_and_its_derivatives_are_exact_at_any_logit():
    mp = pytest.importorskip("mpmath")
    rows = np.array(
        [
            (0.3, -1.2, 0.8),
            (30.0, 29.0, -3.0),
            (400.0, 399.0, 401.5),
            (800.0, -800.0, 799.0),
            (1e4, 1e4 - 2.0, -1e4),
            (-800.0, -1e4, -400.0),
        ]
    )
    p0, p, dp = softmax_rows(rows)
    with mp.workdps(60):
        for n, row in enumerate(rows):
            w = [mp.mpf(1)] + [mp.exp(mp.mpf(float(v))) for v in row]
            total = mp.fsum(w)
            q = [v / total for v in w]
            tiny = np.finfo(float).tiny  # (below it, digits are lost)
            assert_allclose(p0[n], float(q[0]), rtol=1e-13, atol=tiny)
            for a in range(3):
                assert_allclose(
                    p[n, a], float(q[a + 1]), rtol=1e-13, atol=tiny
                )
                for b in range(3):
                    exact = q[a + 1] * ((a == b) - q[b + 1])
                    assert_allclose(
                        dp[n, b, a], float(exact), rtol=1e-12, atol=tiny
                    )


# -- the special cases -------------------------------------------------------
def _read(rng, true, p_hi, p_ih):
    """A reading of each true state, wrong with the visit's own
    probabilities."""
    u = rng.uniform(size=len(true))
    out = np.array(true, dtype=object)
    out[(true == "healthy") & (u < p_hi)] = "ill"
    out[(true == "ill") & (u < p_ih)] = "healthy"
    return out


# The truth of the simulated data: on device 1 a healthy unit is misread
# more often and an ill one less.
TRUE_G = {HI_D: 1.2, IH_D: -0.8}
TRUE_E = (0.08, 0.2)
TRUE_BETA = 0.5


@pytest.fixture(scope="module")
def sample():
    """600 units (seed 20261223); each visit's device is drawn, and half
    the units have every intensity ``exp(0.5)`` times the others'. Size,
    seed and truth were fixed before the first run."""
    rng = np.random.default_rng(20261223)
    dose = rng.integers(0, 2, 600)
    x, true, i, _ = simulate(
        rng, 600, Q, np.eye(3), PI, STATES, exact="dead",
        multiplier=np.exp(TRUE_BETA * dose),
    )  # fmt: skip
    device = rng.integers(0, 2, x.size)
    s = _read(
        rng,
        true,
        expit(logit(TRUE_E[0]) + TRUE_G[HI_D] * device),
        expit(logit(TRUE_E[1]) + TRUE_G[IH_D] * device),
    )
    return pd.DataFrame(
        {"x": x, "s": s, "i": i, "device": device, "dose": dose[i]}
    )


FIT = dict(
    transitions=TRANSITIONS,
    exact_entry="dead",
    misclassification=MIS,
    initial_probabilities="estimate",
)


def _fit(df, Z=("device", "dose"), **kwargs):
    return PanelMultiStateRegression.fit_from_df(
        df, "x", list(Z), "s", "i", **{**FIT, **kwargs}
    )


@pytest.fixture(scope="module")
def fitted(sample):
    return _fit(
        sample,
        misclassification_covariates="device",
        intensity_covariates="dose",
        shared="dose",
    )


def test_recovers_the_truth_of_simulated_data(fitted):
    """Every true value within 3.5 standard errors (ten
    parameters, so a false alarm in about one run of 200; fixed before
    the first run)."""
    assert fitted.maximum == "not proven"
    truth = {
        "healthy -> ill: intensity": 0.3,
        "healthy -> dead: intensity": 0.05,
        "ill -> healthy: intensity": 0.2,
        "ill -> dead: intensity": 0.25,
        "dose": TRUE_BETA,
        HI_P: TRUE_E[0],
        "ill recorded as healthy: probability": TRUE_E[1],
        **TRUE_G,
        "ill: initial probability": PI[1],
    }
    assert fitted.parameter_names == list(truth)
    error = (fitted.params - list(truth.values())) / fitted.standard_errors()
    assert np.all(np.abs(error) < 3.5), dict(zip(truth, error))


def test_the_fit_is_a_maximum_over_every_parameter(fitted, sample):
    lik = fitted._likelihood()
    assert_allclose(lik.jac(fitted._theta), 0.0, atol=1e-5)
    plain = _fit(sample, ["dose"], shared="dose")
    # (the model without the device is this one with its coefficients 0)
    assert fitted.log_likelihood > plain.log_likelihood
    values = dict(zip(fitted.parameter_names, np.zeros(fitted.params.size)))
    values.update(zip(plain.parameter_names, plain.params))
    at_0 = fitted.with_params(list(values.values()))
    f, g = lik(at_0._theta)
    assert_allclose(f, plain.neg_ll(), rtol=1e-13)
    assert_allclose(
        at_0.misclassification_matrix([1, 0]),
        plain.misclassification_matrix(),
        rtol=1e-13,
    )
    # and with them held there, that model's fit is the maximum
    held = [k for k in range(g.size) if "device" in fitted.parameter_names[k]]
    free = np.setdiff1d(np.arange(g.size), held)
    assert len(held) == 2 and np.max(np.abs(g[held])) > 1.0
    assert_allclose(g[free], 0.0, atol=1e-4)


def test_a_covariate_of_zeros_leaves_the_fit_as_it_was(sample):
    """Aliased with the probabilities, as such a column of the intensities
    is: the fit is that of the model without it, to the last bit."""
    few = sample[sample.i < 200].assign(none=0.0)
    kw = dict(shared="dose", intensity_covariates="dose")
    with pytest.warns(UserWarning, match="'none'.*readings that inform"):
        model = _fit(
            few, ["dose", "none"], misclassification_covariates="none", **kw
        )
    plain = _fit(few, ["dose"], shared="dose")
    assert np.array_equal(model._theta, plain._theta)
    assert np.array_equal(model.covariance(), plain.covariance())
    assert model.parameter_names == plain.parameter_names
    assert model.neg_ll() == plain.neg_ll()
    assert np.isnan(model.misclassification_betas[:, 1]).all()
    assert (model.misclassification_betas[:, 0] == 0).all()
    with pytest.raises(ValueError, match="not estimated.*readings"):
        model.param_cb("healthy recorded as ill: none")
    assert np.array_equal(
        model.misclassification_matrix(), plain.misclassification_matrix()
    )


def test_a_binary_covariate_on_everything_is_two_separate_fits(sample):
    """The covariate one value per unit, the first states' probabilities
    given (the one thing it does not act on)."""
    kw = dict(initial_probabilities=list(PI))
    both = _fit(
        sample.assign(g=sample.dose),
        ["g"],
        misclassification_covariates=[0],
        **kw,
    )
    apart = [
        PanelMultiState.fit_from_df(
            sample[sample.dose == g], "x", "s", "i", **{**FIT, **kw}
        )
        for g in (0, 1)
    ]
    assert_allclose(
        both.log_likelihood, sum(m.log_likelihood for m in apart), rtol=1e-12
    )
    for g, m in enumerate(apart):
        assert_allclose(
            both.intensity_matrix([g]), m.intensity_matrix(), rtol=1e-6
        )
        assert_allclose(
            both.misclassification_matrix([g]),
            m.misclassification_matrix(),
            rtol=1e-6,
        )
        assert_allclose(
            both.misclassification_matrix_se([g]),
            m.misclassification_matrix_se(),
            rtol=1e-4,
        )
        assert_allclose(
            both.cb([1.0, 4.0], [g], "ill"), m.cb([1.0, 4.0], "ill"), rtol=1e-4
        )


def test_a_probability_at_a_row_is_that_of_the_fit_moved_there(sample, fitted):
    """Fitted with the covariates less a row, the probabilities at 0 are
    this fit's at that row, with its standard errors: how to bound one
    away from 0."""
    row = np.array([1.0, 0.0])
    moved = _fit(
        sample.assign(device=sample.device - 1),
        misclassification_covariates="device",
        intensity_covariates="dose",
        shared="dose",
    )
    E = fitted.misclassification_matrix(row)
    assert_allclose(moved.params[5:7], [E[0, 1], E[1, 0]], rtol=1e-6)
    se = fitted.misclassification_matrix_se(row)
    assert_allclose(
        moved.standard_errors()[5:7], [se[0, 1], se[1, 0]], rtol=1e-5
    )
    assert_allclose(se[:2, 0], se[:2, 1], rtol=1e-12)
    # a coefficient does not depend on where 0 is
    assert_allclose(moved.params[7:9], fitted.params[7:9], rtol=1e-6)


def test_the_covariates_are_those_of_the_reading_and_not_of_the_gap(sample):
    """The last visit's covariates, which start no gap, are read; and a
    row that states the true state has no reading for them to act on."""
    model = _tiny()
    lik = model._likelihood()
    # (short of where a probability is 0 or 1 whatever the covariate)
    theta = np.clip(model._theta, -2.0, 2.0) + 0.2
    for row, matters in ((10, True), (3, False), (6, False), (7, False)):
        # (the last visit of unit 3; a death; "alive"; "sure")
        Z = TINY_Z.copy()
        Z[row, 0] = 5.0
        data = _tiny(Z)._data
        other = type(lik)(
            data, model._engine, model._standardise(Z), model._scale,
            model._hidden,
        )  # fmt: skip
        assert (other.fun(theta) != lik.fun(theta)) == matters


# -- bounds ------------------------------------------------------------------
def test_wald_bounds_and_summary(fitted):
    names = fitted.parameter_names
    k = names.index(HI_D)
    est, se = fitted.params[k], fitted.standard_errors()[k]
    lo, hi = fitted.param_cb(HI_D)
    assert_allclose([lo, hi], est + np.array([-1, 1]) * 1.959963984540054 * se)
    lo, hi = fitted.param_cb(HI_P)
    assert 0 < lo < fitted.params[names.index(HI_P)] < hi < 1
    table = fitted.summary()
    assert_allclose(table.loc[HI_D, "ratio"], np.exp(est))
    assert table.loc[[HI_P], "ratio"].isna().all()
    assert fitted.parameter_bounds[k] == (None, None)
    assert fitted.parameter_bounds[k - 1] == (0, 1)
    assert_allclose(fitted.misclassification_betas[0, 0], est)
    assert_allclose(fitted.misclassification_betas[:, 1], 0)
    assert_allclose(fitted.betas[:, 0], 0)
    assert fitted.aliased.size == 0
    assert "Effects on them" in repr(fitted) and HI_D in repr(fitted)
    # the predictions' bounds, of the true state, carry every parameter
    lo, hi = fitted.cb([2.0], [1, 1], "ill")[0]
    assert lo < fitted.occupancy([2.0], [1, 1], "ill")[0] < hi
    assert_allclose(
        fitted.cb([2.0], [0, 1], "ill"), fitted.cb([2.0], [1, 1], "ill")
    )


def test_covariance_is_the_inverse_of_a_numerical_information(fitted):
    """In the reported parameters themselves, from the likelihood alone."""
    v = fitted.params
    lik = fitted._likelihood()

    def f(p):
        return lik.fun(fitted.with_params(p)._theta)

    h = 1e-3 * np.maximum(np.abs(v), 0.05)
    eye = np.diag(h)
    n = v.size
    info = np.empty((n, n))
    for a in range(n):
        for b in range(a + 1):
            info[a, b] = info[b, a] = (
                f(v + eye[a] + eye[b])
                - f(v + eye[a] - eye[b])
                - f(v - eye[a] + eye[b])
                + f(v - eye[a] - eye[b])
            ) / (4 * h[a] * h[b])
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    assert_allclose(fitted.standard_errors(), se, rtol=2e-3)


ONWARD = dict(
    transitions=TRANSITIONS[:2] + TRANSITIONS[3:],
    misclassification=[HI],
    misclassification_covariates="device",
    intensity_covariates=[],
)


def _onward(units, p_hi, seed):
    """Units that do not recover, a healthy one misread with the
    probability ``p_hi`` of the visit's device: one kind of misreading,
    which a later healthy reading gives away."""
    rng = np.random.default_rng(seed)
    onward = np.array([[-0.35, 0.3, 0.05], [0, -0.25, 0.25], [0, 0, 0]])
    x, true, i, _ = simulate(
        rng, units, onward, np.eye(3), PI, STATES, exact="dead"
    )
    device = rng.integers(0, 2, x.size)
    s = _read(rng, true, np.array(p_hi)[device], 0.0)
    return pd.DataFrame({"x": x, "s": s, "i": i, "device": device})


@pytest.fixture(scope="module")
def smaller():
    return _fit(_onward(200, (0.2, 0.4), 7), ["device"], **ONWARD)


def test_likelihood_ratio_bound_of_a_coefficient(smaller):
    """Each end is where the profile deviance, searched here by scipy
    from the likelihood alone, is the critical value."""
    from scipy.optimize import minimize

    assert smaller.maximum == "not proven"
    k = smaller.parameter_names.index(HI_D)
    ends = smaller.param_cb(HI_D, method="lr")
    assert ends[0] < smaller.params[k] < ends[1]
    lik = smaller._likelihood()
    sd = smaller._hidden.effects.sd[0]
    keep = np.delete(np.arange(smaller._theta.size), k)
    for end in ends:

        def held(v, end=end):
            theta = np.empty(smaller._theta.size)
            theta[keep], theta[k] = v, end * sd
            f, g = lik(theta)
            return f, g[keep]

        res = minimize(
            held, smaller._theta[keep], jac=True, options={"gtol": 1e-7}
        )
        deviance = 2 * (res.fun - smaller.neg_ll())
        assert_allclose(deviance, 3.841458820694124, rtol=1e-4)


def test_bootstrap_bounds(smaller):
    kw = dict(method="bootstrap", n_boot=12, random_state=1)
    names = smaller.parameter_names
    got = _quiet(smaller.param_cb, HI_D, **kw)
    assert got[0] < got[1]
    fits = smaller._boot_refits[(12, 1)].fits
    assert all(m.parameter_names == names for m in fits)
    draws = [m.params[names.index(HI_D)] for m in fits]
    assert min(draws) <= got[0] and got[1] <= max(draws)
    lo, hi = _quiet(smaller.cb, [2.0], [1], "ill", **kw)[0]
    assert 0 < lo < hi < 1
    lo, hi = _quiet(smaller.sojourn_cb, "healthy", [1], **kw)
    assert 0 < lo < hi


def test_a_refit_without_the_covariate(sample):
    """A resample whose readings are all on device 0 says nothing of its
    coefficient, which is undefined there; one all on device 1 has it
    aliased with the probability, and is no refit of the model."""
    from surpyval.multistate._panel_bounds import param_of, refit

    few = sample[sample.i < 80]
    one = few.assign(device=np.where(few.i < 40, 0, few.device))
    kw = dict(
        misclassification_covariates={HI: "device"}, intensity_covariates=[]
    )
    model = _quiet(_fit, one, ["device"], **kw)
    fit = _quiet(refit, model, np.arange(40))
    assert np.isnan(param_of(model, fit, HI_D))
    assert np.isfinite(param_of(model, fit, HI_P))
    one = few.assign(device=np.where(few.i < 40, 1, few.device))
    model = _quiet(_fit, one, ["device"], **kw)
    with pytest.raises(NoFiniteMaximumError, match="aliased"):
        _quiet(refit, model, np.arange(40))


# -- saving, and the other paths ---------------------------------------------
def test_saved_and_reloaded(fitted, smaller):
    for model, row in ((fitted, [1, 1]), (smaller, [1])):
        d = model.to_dict()
        assert d["schema"] == 8 <= SCHEMA_VERSION
        again = PanelMultiStateRegression.from_dict(json.loads(json.dumps(d)))
        assert again.to_dict() == d
        assert again.parameter_names == model.parameter_names
        assert np.array_equal(again.params, model.params)
        assert np.array_equal(
            again.misclassification_matrix_se(row),
            model.misclassification_matrix_se(row),
        )
        assert np.array_equal(again.param_cb(HI_D), model.param_cb(HI_D))
        assert np.array_equal(again.betas, model.betas)
        assert again.viterbi().equals(model.viterbi())
        assert repr(again) == repr(model)
    # and refits as the model was (``smaller``, the last)
    kw = dict(method="bootstrap", n_boot=3, random_state=2)
    assert np.array_equal(
        _quiet(again.param_cb, HI_D, **kw), _quiet(model.param_cb, HI_D, **kw)
    )


def test_a_model_without_the_covariates_keeps_its_schema():
    model = _tiny(misclassification_covariates=None, intensity_covariates=None)
    d = model.to_dict()
    assert d["schema"] == 7
    assert "misclassification_covariates" not in d
    assert "intensity_covariates" not in d


def test_a_column_acts_on_the_intensities_too_by_default(sample):
    few = sample[sample.i < 200]
    model = _fit(few, ["device"], misclassification_covariates={HI: 0})
    assert "healthy -> ill: device" in model.parameter_names
    assert HI_D in model.parameter_names
    assert IH_D not in model.parameter_names
    _check_gradient(model._likelihood(), model._theta + 0.1, rtol=1e-5)


# -- no finite maximum -------------------------------------------------------
def test_a_coefficient_that_runs_off_is_no_finite_maximum():
    """No misreading on device 1, in a model without recovery: its
    probability runs to 0 there, and the coefficient to minus infinity,
    though the probability at 0 is an ordinary one. (Device 1 read "ill"
    too, and nothing proves beforehand that it was always right: the fit
    warns.)"""
    df = _onward(150, (0.4, 0.0), 5)
    with pytest.warns(
        UserWarning,
        match="No finite maximum(?s:.*)for some covariate values(?s:.*)"
        "misclassification_covariates",
    ):
        model = _fit(df, ["device"], **ONWARD)
    assert model.maximum == "no finite maximum"
    assert 0.2 < model.misclassification_matrix([0])[0, 1] < 0.6
    assert model.misclassification_matrix([1])[0, 1] < 1e-5
    with pytest.raises(ValueError, match="misclassification_covariates"):
        model.param_cb(HI_D, method="lr")


def test_a_device_that_never_reads_the_state_is_refused():
    """Device 1 never read "ill": a reading of a healthy unit by it is the
    likelier the smaller its chance of misreading, whatever path the unit
    took, so no coefficient is the best. That is proven of the data, which
    are refused; fitted all the same (as a bootstrap's resample is) the
    search ends far out, with a warning."""
    df = _onward(150, (0.4, 0.0), 5)
    df = df[~((df.device == 1) & (df.s == "ill"))]
    with pytest.raises(
        NoFiniteMaximumError,
        match="'device' on 'healthy recorded as ill' run to infinity(?s:.*)"
        "misclassification_covariates",
    ):
        _fit(df, ["device"], **ONWARD)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = _fit(df, ["device"], **ONWARD)
    assert model.maximum == "no finite maximum"
    # along the direction found no unit's likelihood falls, from anywhere,
    # and their product rises
    lik, hidden, data = model._likelihood(), model._hidden, model._data
    starts = (data.first_rows(), _possible_starts(hidden, data))
    ((key, columns, d),) = hidden.run_offs(data.Z, data.readings(), starts)
    assert key == (0, 1) and columns.tolist() == [0]
    along = np.r_[np.zeros(lik.n_params - d.size), d]
    rng = np.random.default_rng(4)
    for _ in range(5):
        at = rng.normal(0, 1, lik.n_params)
        path = [lik.unit_loglik(at + t * along) for t in (0.0, 0.5, 1, 3)]
        assert np.all(np.diff(path, axis=0) >= -1e-10)
        assert path[-1].sum() > path[0].sum() + 1e-3


# -- refusals ----------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(misclassification=None, initial_probabilities=None),
         "is for a model with 'misclassification'"),
        (dict(misclassification_covariates={("ill", "dead"): 0}),
         "not a pair"),
        (dict(misclassification_covariates={"ill": 0}), "not a pair"),
        (dict(misclassification_covariates={5: 0}), "not a pair"),
        (dict(misclassification_covariates={}), "empty dict"),
        (dict(misclassification_covariates={HI: []}), "names no covariate"),
        (dict(misclassification_covariates=[]), "names no covariate"),
        (dict(misclassification_covariates={HI: None}), "takes covariates"),
        (dict(misclassification_covariates=2.5), "takes covariates"),
        (dict(misclassification_covariates={HI: "age"}),
         "names 'age', which is not a covariate"),
        (dict(misclassification_covariates=7), "names column 7"),
        (dict(misclassification={HI: 0.1, IH: None}), "holds at a value"),
        (dict(misclassification={HI: 0.1, IH: 0.2}), "holds every"),
        (dict(misclassification_covariates={HI: 0},
              intensity_covariates=[], shared=None), "act on nothing"),
        (dict(shared=0), "'shared' names 'z0'"),
        (dict(intensity_covariates="age"), "'intensity_covariates' names"),
        (dict(intensity_covariates=1.5), "'intensity_covariates' takes"),
    ],
)  # fmt: skip
def test_refusals_name_the_argument_and_what_to_do(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _tiny(**kwargs)


def test_the_matrix_needs_the_covariates_that_act_on_it(fitted):
    for method in ("misclassification_matrix", "misclassification_matrix_se"):
        with pytest.raises(ValueError, match=f"{method} needs Z"):
            getattr(fitted, method)()
        with pytest.raises(ValueError, match="one row of 2"):
            getattr(fitted, method)([1])


def test_the_parametric_panel_model_refuses_naming_the_model():
    with pytest.raises(ValueError, match="PanelMultiStateRegression"):
        ParametricPanelMultiState.fit(
            [0, 1], ["a", "b"], [1, 1], transitions=[("a", "b")],
            misclassification_covariates=0,
        )  # fmt: skip
