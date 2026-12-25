"""Covariates on the initial state probabilities of
``PanelMultiStateRegression`` (``initial_covariates``, R ``msm``'s
``initcovariates``): the checks of
``test_panel_misclassification_covariates.py``, with the covariates of
each unit's first visit acting on where it starts. R's ``msm`` was not
available to compare with.
"""

import json

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.special import expit, logit

from surpyval.multistate import PanelMultiState, PanelMultiStateRegression
from surpyval.multistate._panel_bounds import param_of, refit
from surpyval.tests.multistate._misclassified import simulate
from surpyval.tests.multistate.test_panel_misclassification import (
    MIS,
    STATES,
    TINY,
    TRANSITIONS,
    E,
    Q,
)
from surpyval.tests.multistate.test_panel_misclassification_covariates import (
    FIT,
    TINY_Z,
    _check_gradient,
    _Em,
    _enumerate,
    _fit,
    _quiet,
    _tiny,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

ILL = "ill: initial probability"
OLD = "ill: initial: old"
FIRSTS = [int(rows[0]) for rows in TINY.groupby("i").groups.values()]


def _tiny_initial(**kwargs):
    kw = dict(
        initial_covariates={"ill": [0, 1]},
        misclassification_covariates=None,
        intensity_covariates=None,
        shared=[0, 1],
    )
    kw.update(kwargs)
    return _tiny(**kw)


def test_the_likelihood_and_the_path_are_those_of_every_path():
    model = _tiny_initial(misclassification_covariates={MIS[0]: 0})
    assert model.parameter_names[-6:] == [
        "healthy recorded as ill: probability",
        "ill recorded as healthy: probability",
        "healthy recorded as ill: z0",
        ILL,
        "ill: initial: z0",
        "ill: initial: z1",
    ]
    rng = np.random.default_rng(3)
    for _ in range(3):
        q, beta = rng.uniform(0.05, 0.6, 4), rng.normal(0, 0.5, 2)
        e, g = rng.uniform(0.05, 0.3, 2), rng.normal()
        p_ill, h = 0.35, rng.normal(0, 1, 2)
        v = np.r_[q, beta, e, g, p_ill, h]
        at = model.with_params(v)
        assert_allclose(at.params, v, rtol=1e-12)

        def Q_of(row, q=q, beta=beta):
            a, b, c, d = q * np.exp(TINY_Z[row] @ beta)
            return np.array([[-(a + b), a, b], [c, -(c + d), d], [0, 0, 0.0]])

        def E_of(row, e=e, g=g):
            return _Em(expit(logit(e[0]) + g * TINY_Z[row, 0]), e[1])

        # one starting vector per unit, at its first visit's covariates
        like, path = [], []
        for u, first in enumerate(FIRSTS):
            p = expit(logit(p_ill) + TINY_Z[first] @ h)
            pi = np.array([1 - p, p, 0.0])
            units, paths = _enumerate(Q_of, E_of, pi)
            like.append(units[u])
            path += list(np.array(paths)[TINY.i == u + 1])
            assert_allclose(
                at.initial_state_probabilities(TINY_Z[first]), pi, rtol=1e-12
            )
        assert_allclose(
            at._likelihood().unit_loglik(at._theta), np.log(like), rtol=1e-12
        )
        assert list(at.viterbi().state) == path


def test_gradients_agree_with_finite_differences():
    model = _tiny_initial(misclassification_covariates=0)
    rng = np.random.default_rng(4)
    for _ in range(3):
        theta = rng.normal(0, 0.7, model._theta.size)
        _check_gradient(model._likelihood(), theta)
        # and a prediction's, which starts from them
        rows = np.array([[1.0, 0.4], [0.0, 1.1]])

        def p(theta, rows=rows, deriv=False):
            from surpyval.multistate._panel_bounds import at_theta

            m = at_theta(model, theta)
            args = (m._u(rows), 0.0, np.array([0.5, 2.0]), 1, None, rows)
            return m._occ_gradient(*args)

        value, G = p(theta)
        h = 1e-6
        numeric = [
            (p(theta + h * e)[0] - p(theta - h * e)[0]) / (2 * h)
            for e in np.eye(theta.size)
        ]
        assert_allclose(G.T, numeric, rtol=1e-6, atol=1e-9)


def test_three_starting_states():
    """The multinomial logit against the first of them, one state's
    coefficient left at 0."""
    model = _quiet(
        PanelMultiStateRegression.fit,
        x=np.tile([0.0, 1, 2], 8),
        Z=np.repeat([0.0, 1, 2, 3, 0, 1, 2, 3], 3),
        s=list("abc" "aab" "bbc" "ccd" "bcd" "abd" "cdd" "bbd"),
        i=np.repeat(np.arange(8), 3),
        transitions=[("a", "b"), ("b", "c"), ("c", "d")],
        misclassification={("b", "a"): 0.1},
        initial_probabilities="estimate",
        initial_covariates={"c": 0},
        intensity_covariates=[],
    )
    v = np.r_[0.4, 0.5, 0.6, 0.3, 0.2, -0.9]
    at = model.with_params(v)
    assert_allclose(at.params, v, rtol=1e-12)
    w = np.array([0.5, 0.3, 0.2 * np.exp(-0.9 * 1.5), 0.0])
    assert_allclose(
        at.initial_state_probabilities([1.5]), w / w.sum(), rtol=1e-12
    )
    assert_allclose(at.initial_betas[:, 0], [0, 0, -0.9, 0], rtol=1e-12)
    _check_gradient(at._likelihood(), at._theta)


@pytest.mark.parametrize("far", (-1e4, -800.0, -400.0, 360.0, 800.0, 1e4))
@pytest.mark.parametrize("which", (-3, -2))
def test_a_far_logit_gives_probabilities_and_never_an_exception(which, far):
    model = _tiny_initial()
    theta = model._theta.copy()
    theta[which] = far
    with np.errstate(over="raise", invalid="raise"):
        pi, dpi = model._hidden.initial_of(
            theta[-3:], model._likelihood().V_initial
        )
    assert np.all(np.isfinite(pi)) and np.all(np.isfinite(dpi))
    assert_allclose(pi.sum(axis=1), 1.0, rtol=1e-15)
    assert_allclose(dpi.sum(axis=2), 0.0, atol=1e-14 * max(1, abs(far)))
    value, grad = model._likelihood()(theta)
    assert value == np.inf or np.isfinite(value)
    assert grad.shape == theta.shape


# -- simulated data ----------------------------------------------------------
TRUE_P, TRUE_H = 0.2, 1.4


def _simulated(units, seed, beta=0.4, Q=Q, E=E):
    """Half the units are old: more of them start ill, and every
    intensity is ``exp(beta)`` times the others'."""
    rng = np.random.default_rng(seed)
    old = np.repeat([0, 1], units // 2)
    parts = []
    for z in (0, 1):
        p = expit(logit(TRUE_P) + TRUE_H * z)
        n = int(np.sum(old == z))
        x, s, i, _ = simulate(
            rng, n, Q, E, np.array([1 - p, p, 0]), STATES, exact="dead",
            multiplier=np.full(n, np.exp(beta * z)),
        )  # fmt: skip
        parts.append(
            pd.DataFrame({"x": x, "s": s, "i": i + z * units, "old": z})
        )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def sample():
    """600 units (seed 20261224); size, seed and truth fixed before the
    first run."""
    return _simulated(600, 20261224)


@pytest.fixture(scope="module")
def fitted(sample):
    return _fit(sample, ["old"], shared="old", initial_covariates="old")


def test_recovers_the_truth_of_simulated_data(fitted):
    """Every true value within 3.5 standard errors (fixed before the
    first run)."""
    assert fitted.maximum == "not proven"
    truth = [0.3, 0.05, 0.2, 0.25, 0.4, 0.1, 0.15, TRUE_P, TRUE_H]
    error = (fitted.params - truth) / fitted.standard_errors()
    assert np.all(np.abs(error) < 3.5), dict(
        zip(fitted.parameter_names, error)
    )


def test_a_binary_covariate_on_everything_is_two_separate_fits(sample):
    """Now with the initial probabilities estimated in each."""
    both = _fit(
        sample,
        ["old"],
        misclassification_covariates="old",
        initial_covariates="old",
    )
    apart = [
        PanelMultiState.fit_from_df(
            sample[sample.old == g], "x", "s", "i", **FIT
        )
        for g in (0, 1)
    ]
    assert_allclose(
        both.log_likelihood, sum(m.log_likelihood for m in apart), rtol=1e-12
    )
    for g, m in enumerate(apart):
        assert_allclose(
            both.intensity_matrix([g]), m.intensity_matrix(), rtol=1e-5
        )
        assert_allclose(
            both.misclassification_matrix([g]),
            m.misclassification_matrix(),
            rtol=1e-5,
        )
        assert_allclose(
            both.initial_state_probabilities([g]),
            m.initial_probabilities,
            rtol=1e-5,
        )
        # (a prediction that starts from them, with its bounds)
        assert_allclose(
            both.cb([0.0, 1.0, 4.0], [g], "ill"),
            m.cb([0.0, 1.0, 4.0], "ill"),
            rtol=1e-4,
        )
        assert_allclose(
            both.sojourn_cb("ill", [g]), m.sojourn_cb("ill"), rtol=1e-4
        )


def test_coefficients_of_0_are_the_model_without_them(sample, fitted):
    plain = _fit(sample, ["old"], shared="old")
    at_0 = fitted.with_params(np.r_[plain.params, 0.0])
    lik = fitted._likelihood()
    f, g = lik(at_0._theta)
    assert_allclose(f, plain.neg_ll(), rtol=1e-13)
    assert_allclose(g[:-1], 0.0, atol=1e-4)
    assert abs(g[-1]) > 1.0
    x = [0.0, 1.0, 3.0]
    assert_allclose(
        at_0.occupancy(x, [1], "ill"), plain.occupancy(x, [1], "ill")
    )
    # a covariate of zeros is aliased, and the fit is that one's own
    few = sample[sample.i % 5 == 0].assign(none=0.0)
    with pytest.warns(UserWarning, match="'none'.*first visits"):
        model = _fit(
            few, ["old", "none"], shared="old", intensity_covariates="old",
            initial_covariates="none",
        )  # fmt: skip
    plain = _fit(few, ["old"], shared="old")
    assert np.array_equal(model._theta, plain._theta)
    assert np.array_equal(model.covariance(), plain.covariance())
    assert np.isnan(model.initial_betas[1, 1])
    with pytest.raises(ValueError, match="not estimated.*first visits"):
        model.param_cb("ill: initial: none")


def test_parameters_bounds_summary_and_saving(fitted):
    assert fitted.parameter_names[-2:] == [ILL, OLD]
    est, se = fitted.params[-1], fitted.standard_errors()[-1]
    half = 1.959963984540054 * se
    assert_allclose(fitted.param_cb(OLD), [est - half, est + half])
    lo, hi = fitted.param_cb(ILL)
    assert 0 < lo < fitted.params[-2] < hi < 1
    assert fitted.parameter_bounds[-2:] == [(0, 1), (None, None)]
    assert_allclose(fitted.summary().loc[OLD, "ratio"], np.exp(est))
    assert_allclose(fitted.initial_betas, [[0], [est], [0]])
    p = fitted.params[-2]
    assert_allclose(fitted.initial_probabilities, [1 - p, p, 0])
    assert_allclose(
        fitted.initial_state_probabilities([1])[1], expit(logit(p) + est)
    )
    assert_allclose(
        fitted.occupancy(0.0, [1], "ill"),
        fitted.initial_state_probabilities([1])[1],
    )
    text = repr(fitted)
    assert "against healthy" in text and OLD in text
    d = fitted.to_dict()
    assert d["schema"] == 8
    again = PanelMultiStateRegression.from_dict(json.loads(json.dumps(d)))
    assert again.to_dict() == d and repr(again) == text
    assert np.array_equal(
        again.cb([1.0, 2.0], [1], "ill"), fitted.cb([1.0, 2.0], [1], "ill")
    )
    assert again.viterbi().equals(fitted.viterbi())


def test_a_probability_at_a_row_is_that_of_the_fit_moved_there(sample, fitted):
    moved = _fit(
        sample.assign(old=sample.old - 1.0),
        ["old"],
        shared="old",
        initial_covariates="old",
    )
    assert_allclose(
        moved.params[-2], fitted.initial_state_probabilities([1])[1], rtol=1e-6
    )
    # (the standard error is that of the occupancy at the start)
    assert_allclose(
        moved.standard_errors()[-2],
        fitted.occupancy_se(0.0, [1], "ill"),
        rtol=1e-5,
    )


@pytest.fixture(scope="module")
def smaller():
    """Units that do not recover, only the healthy misread."""
    onward = np.array([[-0.35, 0.3, 0.05], [0, -0.25, 0.25], [0, 0, 0]])
    return _fit(
        _simulated(200, 8, beta=0.0, Q=onward, E=_Em(0.1, 0.0)),
        ["old"],
        misclassification=[MIS[0]],
        transitions=TRANSITIONS[:2] + TRANSITIONS[3:],
        intensity_covariates=[],
        initial_covariates="old",
    )


def test_likelihood_ratio_bound_of_a_coefficient(smaller):
    """Each end is where the profile deviance, searched here by scipy, is
    the critical value."""
    from scipy.optimize import minimize

    ends = smaller.param_cb(OLD, method="lr")
    assert ends[0] < smaller.params[-1] < ends[1]
    lik = smaller._likelihood()
    sd = smaller._hidden.initial_effects.sd[0]
    for end in ends:

        def held(v, end=end):
            f, g = lik(np.r_[v, end * sd])
            return f, g[:-1]

        res = minimize(
            held, smaller._theta[:-1], jac=True, options={"gtol": 1e-7}
        )
        assert_allclose(
            2 * (res.fun - smaller.neg_ll()), 3.841458820694124, rtol=1e-4
        )


def test_bootstrap_bounds_and_the_refits_left_out(smaller):
    kw = dict(method="bootstrap", n_boot=8, random_state=1)
    lo, hi = _quiet(smaller.param_cb, OLD, **kw)
    assert lo < hi
    lo, hi = _quiet(smaller.cb, [0.0], [1], "ill", **kw)[0]
    assert 0 < lo < hi < 1
    # units that are all young: no coefficient, and no prediction of the
    # old from their own starts
    young = _quiet(refit, smaller, np.arange(100))
    assert np.isnan(param_of(smaller, young, OLD))
    assert np.isfinite(param_of(smaller, young, ILL))
    assert list(young._absent) == [0]
    with pytest.raises(NoFiniteMaximumError, match="aliased"):
        _quiet(refit, smaller, np.arange(100, 200))
    # units that all start with an "ill" reading could still be healthy
    # misread; with none read as ill, no unit can have started ill
    d = smaller._data
    first = np.array(d.labels, dtype=object)[d.first_rows()]
    with pytest.raises(NoFiniteMaximumError, match="have started"):
        _quiet(refit, smaller, np.flatnonzero(first == "healthy"))


def test_a_coefficient_that_runs_off_is_no_finite_maximum(sample):
    """Every young unit starts healthy, read without error."""
    few = sample[sample.i % 4 == 0]
    first = ~few.i.duplicated()
    few = few.assign(
        s=np.where(first & (few.old == 0), "sure", few.s.astype(object))
    )
    kw = dict(
        intensity_covariates=[],
        initial_covariates="old",
        censored={"sure": ["healthy"]},
    )
    with pytest.raises(
        NoFiniteMaximumError,
        match="'old' on 'ill: initial' run to infinity(?s:.*)"
        "out of 'initial_covariates'",
    ):
        _fit(few, ["old"], **kw)
    # (as a bootstrap's resample is fitted)
    with (
        fit_anyway(),
        pytest.warns(
            UserWarning,
            match="No finite maximum(?s:.*)for some covariate values(?s:.*)"
            "initial_covariates",
        ),
    ):
        model = _fit(few, ["old"], **kw)
    assert model.maximum == "no finite maximum"
    assert model.initial_state_probabilities([0])[1] < 1e-5
    with pytest.raises(ValueError, match="initial_covariates"):
        model.param_cb(OLD, method="lr")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(initial_probabilities=None), "'estimate' with it"),
        (dict(initial_probabilities=[0.5, 0.5, 0]), "'estimate' with it"),
        (dict(misclassification=None, initial_probabilities=None),
         "'initial_covariates' is for a model with 'misclassification'"),
        (dict(initial_covariates={}), "empty dict"),
        (dict(initial_covariates={"sick": 0}), "not a state"),
        (dict(initial_covariates={"healthy": 0}), "taken against"),
        (dict(initial_covariates={"dead": 0}), "probability is 0"),
        (dict(initial_covariates={"ill": "age"}), "not a covariate"),
        (dict(initial_covariates=[]), "names no covariate"),
        (dict(initial_covariates=None, intensity_covariates=1,
              shared=None), "act on nothing"),
    ],
)  # fmt: skip
def test_refusals_name_the_argument_and_what_to_do(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _tiny_initial(**kwargs)


def test_one_possible_starting_state_is_refused():
    with pytest.raises(ValueError, match="needs two states"):
        PanelMultiStateRegression.fit(
            [0, 1, 2, 0, 1, 2], [0, 0, 0, 1, 1, 1], list("aabaab"),
            [1, 1, 1, 2, 2, 2], transitions=[("a", "b")],
            misclassification=[("a", "b")], initial_probabilities="estimate",
            initial_covariates=0,
        )  # fmt: skip


def test_a_refit_without_the_reference_state_keeps_the_probabilities():
    """Without covariates: a resample whose units can all have started
    only in "b" has its initial probability at 1, and one whose units can
    have started in "b" or "c" at what "c" leaves. Both were read as 0,
    "b" not being among the refit's own parameters."""
    model = _quiet(
        PanelMultiState.fit,
        x=[0, 1, 2, 3] * 10,
        s=list("aabc" "abbc" "bbcc" "bbbc" "bccc" "aabb" "abcc" "bbbc")
        + list("cccc" "cccc"),
        i=np.repeat(np.arange(10), 4),
        transitions=[("a", "b"), ("b", "c")],
        misclassification={("b", "c"): 0.1},
        initial_probabilities="estimate",
    )
    name = "b: initial probability"
    assert name in model.parameter_names
    # (a "c" reading can be of "b", so the last two may have started there)
    only_b = _quiet(refit, model, np.array([2, 3, 4, 7]))
    assert name not in only_b.parameter_names
    assert param_of(model, only_b, name) == 1.0
    no_a = _quiet(refit, model, np.array([2, 3, 4, 7, 8, 9]))
    assert name not in no_a.parameter_names
    got = param_of(model, no_a, name)
    assert_allclose(got, 1 - no_a.params[-1], rtol=1e-12)
    assert 0.5 < got < 1
    no_b = _quiet(refit, model, np.array([0, 1, 5, 6]))
    assert param_of(model, no_b, name) == 0.0
