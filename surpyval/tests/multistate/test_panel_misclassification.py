"""Misclassified states in the panel-data multi-state models (a hidden
Markov model): ``misclassification`` and ``initial_probabilities`` on
``PanelMultiState`` and ``PanelMultiStateRegression``.

The likelihood is checked against a sum over every path of true states
written here with numpy and scipy alone (no forward recursion), the most
likely path against the same enumeration, the gradient against finite
differences, and the estimates against the truth data were simulated
from. The comparison with R ``msm`` is in
``reference/test_multistate_panel_misclassification.py``.
"""

import itertools
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from surpyval.multistate import PanelMultiState, PanelMultiStateRegression
from surpyval.tests.multistate._misclassified import simulate

STATES = ("healthy", "ill", "dead")
TRANSITIONS = [
    ("healthy", "ill"),
    ("healthy", "dead"),
    ("ill", "healthy"),
    ("ill", "dead"),
]
MIS = [("healthy", "ill"), ("ill", "healthy")]
Q = np.array([[-0.35, 0.3, 0.05], [0.2, -0.45, 0.25], [0.0, 0.0, 0.0]])
E = np.array([[0.9, 0.1, 0.0], [0.15, 0.85, 0.0], [0.0, 0.0, 1.0]])
PI = np.array([0.7, 0.3, 0.0])

# A tiny example for the enumeration: four units, a death timed exactly,
# a last visit that only knows the unit was alive, and a first visit
# whose state is known for certain ("healthy for sure").
TINY = pd.DataFrame(
    {
        "i": [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4],
        "x": [0, 1, 2.5, 3, 0, 2, 3, 0, 1, 2, 2.7, 0, 1.5, 4],
        "s": [
            "healthy", "ill", "healthy", "dead",
            "ill", "ill", "alive",
            "sure", "healthy", "ill", "healthy",
            "healthy", "healthy", "dead",
        ],
    }
)  # fmt: skip
TINY_CENSORED = {"alive": ["healthy", "ill"], "sure": ["healthy"]}


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _tiny(**kwargs):
    kw = dict(
        transitions=TRANSITIONS,
        censored=TINY_CENSORED,
        exact_entry="dead",
        misclassification=MIS,
        initial_probabilities="estimate",
    )
    kw.update(kwargs)
    return _quiet(PanelMultiState.fit, TINY.x, TINY.s, TINY.i, **kw)


def _paths_likelihood(df, Q, E, pi, censored, exact):
    """Each unit's likelihood and most likely path by enumeration: the
    sum, and the largest term, over every sequence of true states at its
    visits of ``pi[first] * prod P or density * prod emission``."""
    K = len(STATES)
    index = {st: k for k, st in enumerate(STATES)}
    like, best = [], []
    for _, unit in df.groupby("i", sort=False):
        t = unit.x.to_numpy(dtype=float)
        seen = list(unit.s)
        total, top, top_path = 0.0, -1.0, None
        for path in itertools.product(range(K), repeat=len(t)):
            p = pi[path[0]]
            for j, (state, lab) in enumerate(zip(path, seen)):
                timed = lab == exact and j > 0
                if j > 0:
                    P = expm(Q * (t[j] - t[j - 1]))
                    if timed:
                        # in some other state just before, then the move
                        off = Q[:, state].copy()
                        off[state] = 0.0
                        p *= P[path[j - 1]] @ off
                    else:
                        p *= P[path[j - 1], state]
                if lab in censored:
                    p *= state in [index[v] for v in censored[lab]]
                elif timed:
                    p *= state == index[lab]
                else:
                    p *= E[state, index[lab]]
            total += p
            if p > top:
                top, top_path = p, path
        like.append(total)
        best.extend(top_path)
    return np.array(like), np.array(best)


def test_likelihood_is_the_sum_over_every_path_of_true_states():
    model = _tiny()
    rng = np.random.default_rng(3)
    for _ in range(3):
        q = rng.uniform(0.05, 0.6, 4)
        e = rng.uniform(0.05, 0.3, 2)
        p_ill = rng.uniform(0.1, 0.6)
        at = model.with_params(np.r_[q, e, p_ill])
        Qm = np.array(
            [
                [-(q[0] + q[1]), q[0], q[1]],
                [q[2], -(q[2] + q[3]), q[3]],
                [0.0, 0.0, 0.0],
            ]
        )
        Em = np.array([[1 - e[0], e[0], 0], [e[1], 1 - e[1], 0], [0, 0, 1.0]])
        pi = np.array([1 - p_ill, p_ill, 0.0])
        like, _ = _paths_likelihood(TINY, Qm, Em, pi, TINY_CENSORED, "dead")
        lik = at._likelihood()
        assert_allclose(lik.unit_loglik(at._theta), np.log(like), rtol=1e-12)
        assert_allclose(lik.fun(at._theta), -np.log(like).sum(), rtol=1e-12)
        assert_allclose(at.intensity_matrix(), Qm, rtol=1e-12)
        assert_allclose(at.misclassification_matrix(), Em, rtol=1e-12)
        assert_allclose(at.initial_probabilities, pi, rtol=1e-12)


def test_viterbi_is_the_most_likely_path_by_enumeration():
    model = _tiny().with_params([0.3, 0.05, 0.2, 0.25, 0.1, 0.15, 0.3])
    _, best = _paths_likelihood(TINY, Q, E, PI, TINY_CENSORED, "dead")
    path = model.viterbi()
    assert list(path.columns) == ["i", "x", "s", "state"]
    assert list(path.state) == [STATES[k] for k in best]
    assert list(path.s) == list(TINY.s)
    # the coded rows hold the truth they state, and a death is a death
    assert path.state[7] == "healthy"
    assert set(path.state[path.s == "dead"]) == {"dead"}


def test_gradient_agrees_with_finite_differences():
    model = _tiny()
    lik = model._likelihood()
    rng = np.random.default_rng(4)
    theta = model._theta * 0 + rng.normal(0, 0.5, model._theta.size)
    g = lik.jac(theta)
    h = 1e-6
    numeric = np.array(
        [
            (lik.fun(theta + h * e) - lik.fun(theta - h * e)) / (2 * h)
            for e in np.eye(theta.size)
        ]
    )
    assert_allclose(g, numeric, rtol=1e-6, atol=1e-8)
    # and the units' scores sum to it
    assert_allclose(-lik.scores(theta).sum(axis=0), g, rtol=1e-12)


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(20261207)
    x, s, i, true = simulate(rng, 600, Q, E, PI, STATES, exact="dead")
    return {"x": x, "s": s, "i": i, "true": true}


@pytest.fixture(scope="module")
def fitted(sample):
    return PanelMultiState.fit(
        sample["x"],
        sample["s"],
        sample["i"],
        transitions=TRANSITIONS,
        exact_entry="dead",
        misclassification=MIS,
        initial_probabilities="estimate",
    )


def test_recovers_the_truth_of_simulated_data(fitted):
    """600 units (seed 20261207, fixed before the first run): every true
    value inside its 99.9% Wald bound."""
    assert fitted.maximum == "not proven"
    truth = [0.3, 0.05, 0.2, 0.25, 0.1, 0.15, 0.3]
    assert fitted.parameter_names == [
        "healthy -> ill: intensity",
        "healthy -> dead: intensity",
        "ill -> healthy: intensity",
        "ill -> dead: intensity",
        "healthy recorded as ill: probability",
        "ill recorded as healthy: probability",
        "ill: initial probability",
    ]
    for name, value in zip(fitted.parameter_names, truth):
        lo, hi = fitted.param_cb(name, alpha_ci=0.001)
        assert lo < value < hi, (name, value, lo, hi, fitted.params)


def test_ignoring_the_misreadings_is_biased_and_fits_worse(sample, fitted):
    """The model without misclassification needs moves the truth does
    not have (a 'recovery' for every misread visit), so its intensities
    between the living states are too high."""
    plain = PanelMultiState.fit(
        sample["x"],
        sample["s"],
        sample["i"],
        transitions=TRANSITIONS,
        exact_entry="dead",
    )
    assert plain.params[0] > 0.3 * 1.3 and plain.params[2] > 0.2 * 1.3
    # the same data, the first rows' factors apart: with them the hidden
    # model still has the higher likelihood per parameter
    first = pd.Series(sample["s"]).groupby(sample["i"]).first()
    share = first.value_counts(normalize=True)
    plain_full = plain.log_likelihood + float(np.log(share[first]).sum())
    assert fitted.log_likelihood > plain_full + 20


def test_viterbi_finds_more_true_states_than_the_readings(sample, fitted):
    path = fitted.viterbi()
    order = np.lexsort((sample["x"], sample["i"]))
    true, seen = sample["true"][order], sample["s"][order]
    assert_allclose(path.x, sample["x"][order])
    assert (path.state == true).mean() > (seen == true).mean()


def test_bounds_of_the_probabilities_stay_in_the_unit_interval(fitted):
    for name in fitted.parameter_names[4:]:
        est = fitted.params[fitted.parameter_names.index(name)]
        lo, hi = fitted.param_cb(name)
        assert 0 < lo < est < hi < 1
        assert fitted.param_cb(name, bound="lower") > lo
        assert fitted.param_cb(name, bound="upper") < hi
    assert fitted.parameter_bounds[4:] == [(0.0, 1.0)] * 3
    summary = fitted.summary()
    assert summary.shape == (7, 7)
    assert summary["ratio"].iloc[4:].isna().all()
    assert_allclose(summary["standard error"], fitted.standard_errors())


def test_misclassification_matrix_and_its_standard_errors(fitted):
    Em = fitted.misclassification_matrix()
    se = fitted.misclassification_matrix_se()
    assert_allclose(Em.sum(axis=1), 1.0)
    assert_allclose(Em[0, 1], fitted.params[4])
    assert_allclose(Em[1, 0], fitted.params[5])
    # one wrong reading a row: the diagonal's standard error is its
    assert_allclose(se[0, 0], se[0, 1])
    assert_allclose(se[[0, 1], [1, 0]], fitted.standard_errors()[4:6])
    assert se[2].tolist() == [0, 0, 0] and Em[2].tolist() == [0, 0, 1]


def test_occupancy_starts_from_the_initial_probabilities(fitted):
    pi = fitted.initial_probabilities
    assert_allclose(pi.sum(), 1.0)
    assert pi[2] == 0.0
    start = [fitted.occupancy(0.0, st) for st in STATES]
    assert_allclose(start, pi)
    P = expm(3.0 * fitted.intensity_matrix())
    assert_allclose(
        [fitted.occupancy(3.0, st) for st in STATES], pi @ P, rtol=1e-10
    )
    assert_allclose(
        fitted.occupancy(3.0, "ill", from_state="healthy"), P[0, 1], rtol=1e-10
    )


def test_occupancy_standard_error_is_the_delta_method_over_everything(
    fitted,
):
    """Against numerical derivatives of the prediction by the reported
    parameters (through ``with_params``) and ``covariance()``: the
    estimated initial probabilities count."""
    params = fitted.params
    C = fitted.covariance()
    for kwargs in ({}, {"from_state": "healthy"}):
        g = np.zeros(params.size)
        for k in range(params.size):
            h = 1e-6 * max(abs(params[k]), 1e-2)
            up, down = params.copy(), params.copy()
            up[k] += h
            down[k] -= h
            g[k] = (
                fitted.with_params(up).occupancy(3.0, "ill", **kwargs)
                - fitted.with_params(down).occupancy(3.0, "ill", **kwargs)
            ) / (2 * h)
        assert_allclose(
            fitted.occupancy_se(3.0, "ill", **kwargs),
            np.sqrt(g @ C @ g),
            rtol=1e-5,
        )
        lo, hi = fitted.cb(3.0, "ill", **kwargs)
        assert lo < fitted.occupancy(3.0, "ill", **kwargs) < hi
    assert g[-1] == 0.0  # from a given state the start is not estimated
    lo, hi = fitted.sojourn_cb("healthy")
    assert lo < fitted.mean_sojourn("healthy") < hi


def test_with_params_round_trips_and_refuses_values_outside(fitted):
    again = fitted.with_params(fitted.params)
    assert_allclose(again._theta, fitted._theta, rtol=1e-10, atol=1e-12)
    bad = fitted.params.copy()
    bad[4] = 1.2
    with pytest.raises(ValueError, match="healthy recorded as ill"):
        fitted.with_params(bad)
    with pytest.raises(ValueError, match="7 values"):
        fitted.with_params(fitted.params[:4])


def test_saved_and_reloaded_model_predicts_the_same(fitted):
    d = json.loads(json.dumps(fitted.to_dict(), allow_nan=False))
    assert d["schema"] == 7
    for again in (
        PanelMultiState.from_dict(d),
        pickle.loads(pickle.dumps(fitted)),
    ):
        assert_allclose(again.params, fitted.params, rtol=1e-12)
        assert again.parameter_names == fitted.parameter_names
        assert again.misclassification == tuple(MIS)
        assert_allclose(again.covariance(), fitted.covariance(), rtol=1e-12)
        assert_allclose(
            again.cb(3.0, "ill"), fitted.cb(3.0, "ill"), rtol=1e-12
        )
        assert again.viterbi().equals(fitted.viterbi())
        assert again.maximum == fitted.maximum
        assert repr(again) == repr(fitted)


def test_a_model_without_misclassification_keeps_its_schema(sample):
    keep = sample["i"] < 40
    plain = PanelMultiState.fit(
        sample["x"][keep],
        sample["true"][keep],
        sample["i"][keep],
        transitions=TRANSITIONS,
        exact_entry="dead",
    )
    assert plain.to_dict()["schema"] < 7
    assert plain.misclassification == ()
    with pytest.raises(ValueError, match="fitted with 'misclassification'"):
        plain.misclassification_matrix()
    with pytest.raises(ValueError, match="fitted with 'misclassification'"):
        plain.misclassification_matrix_se()
    # its path is what was seen: every visit is the truth
    assert list(plain.viterbi().state) == list(plain.viterbi().s)


def test_viterbi_fills_in_a_censored_visit_of_a_plain_model():
    model = _quiet(
        PanelMultiState.fit,
        TINY.x,
        TINY.s.replace("sure", "healthy"),
        TINY.i,
        transitions=TRANSITIONS,
        censored={"alive": ["healthy", "ill"]},
        exact_entry="dead",
    )
    path = model.viterbi()
    assert path.s[6] == "alive" and path.state[6] in ("healthy", "ill")
    known = path.s != "alive"
    assert list(path.state[known]) == list(path.s[known])


def test_fit_from_df_is_fit(sample, fitted):
    df = pd.DataFrame({k: sample[k] for k in ("x", "s", "i")})
    again = PanelMultiState.fit_from_df(
        df,
        "x",
        "s",
        "i",
        transitions=TRANSITIONS,
        exact_entry="dead",
        misclassification=MIS,
        initial_probabilities="estimate",
    )
    assert_allclose(again.params, fitted.params, rtol=1e-12)
    assert again.neg_ll() == fitted.neg_ll()


def test_probabilities_held_at_values_are_not_parameters(sample):
    kw = dict(transitions=TRANSITIONS, exact_entry="dead")
    data = (sample["x"], sample["s"], sample["i"])
    held = PanelMultiState.fit(
        *data,
        **kw,
        misclassification={("healthy", "ill"): 0.1, ("ill", "healthy"): None},
        initial_probabilities={"healthy": 0.7, "ill": 0.3},
    )
    assert held.parameter_names[4:] == ["ill recorded as healthy: probability"]
    assert held.misclassification_matrix()[0, 1] == 0.1
    assert held.misclassification_matrix_se()[0].tolist() == [0, 0, 0]
    assert_allclose(held.initial_probabilities, [0.7, 0.3, 0.0])
    assert held.aic() == 2 * 5 + 2 * held.neg_ll()
    assert "(held)" in repr(held) and "(given)" in repr(held)
    again = PanelMultiState.from_dict(json.loads(json.dumps(held.to_dict())))
    assert_allclose(again.params, held.params, rtol=1e-12)
    # every value as a list is the same as the dict
    listed = PanelMultiState.fit(
        *data,
        **kw,
        misclassification={("healthy", "ill"): 0.1, ("ill", "healthy"): None},
        initial_probabilities=[0.7, 0.3, 0.0],
    )
    assert listed.neg_ll() == held.neg_ll()


def test_no_misreading_and_known_starts_is_the_plain_model(sample):
    """With every misclassification probability held at 0 the readings
    are the truth: the likelihood is the plain model's times the given
    probability of each unit's first state, and the estimates are the
    plain model's."""
    keep = sample["i"] < 150
    data = (sample["x"][keep], sample["true"][keep], sample["i"][keep])
    kw = dict(transitions=TRANSITIONS, exact_entry="dead")
    plain = PanelMultiState.fit(*data, **kw)
    hidden = PanelMultiState.fit(
        *data,
        **kw,
        misclassification={("healthy", "ill"): 0, ("ill", "healthy"): 0},
        initial_probabilities={"healthy": 0.6, "ill": 0.4},
    )
    first = pd.Series(data[1]).groupby(data[2]).first()
    factor = float(np.log(first.map({"healthy": 0.6, "ill": 0.4})).sum())
    assert_allclose(
        hidden.log_likelihood, plain.log_likelihood + factor, rtol=1e-10
    )
    assert_allclose(hidden.params, plain.params, rtol=1e-6)
    assert hidden.parameter_names == plain.parameter_names


def test_a_code_states_the_true_state(sample):
    """A censoring code is a statement about the true state, not a
    reading: every first row recoded as 'known' (one state each) and the
    first states' probabilities estimated gives their shares."""
    keep = sample["i"] < 200
    x, i = sample["x"][keep], sample["i"][keep]
    s, true = sample["s"][keep].copy(), sample["true"][keep]
    first = np.r_[True, i[1:] != i[:-1]]
    s[first] = np.where(true[first] == "healthy", "H for sure", "I for sure")
    model = PanelMultiState.fit(
        x,
        s,
        i,
        transitions=TRANSITIONS,
        exact_entry="dead",
        censored={"H for sure": ["healthy"], "I for sure": ["ill"]},
        misclassification=MIS,
        initial_probabilities="estimate",
    )
    share = float(np.mean(true[first] == "ill"))
    assert_allclose(model.initial_probabilities[1], share, rtol=1e-5)
    path = model.viterbi()
    assert list(path.state[path.s == "H for sure"]) == ["healthy"] * int(
        np.sum(true[first] == "healthy")
    )


def test_regression_with_misclassification(sample):
    rng = np.random.default_rng(12)
    z = rng.integers(0, 2, 500)
    x, s, i, _ = simulate(
        rng, 500, Q, E, PI, STATES, exact="dead", multiplier=np.exp(0.5 * z)
    )
    kw = dict(
        transitions=TRANSITIONS,
        exact_entry="dead",
        misclassification=MIS,
        initial_probabilities="estimate",
        shared=0,
    )
    model = PanelMultiStateRegression.fit(x, z[i], s, i, **kw)
    assert model.maximum == "not proven"
    assert model.parameter_names[4:] == [
        "z0",
        "healthy recorded as ill: probability",
        "ill recorded as healthy: probability",
        "ill: initial probability",
    ]
    lo, hi = model.param_cb("z0")
    assert lo < 0.5 < hi
    assert_allclose(model.betas[:, 0], model.params[4])
    summary = model.summary()
    assert_allclose(summary["ratio"].iloc[4], np.exp(model.params[4]))
    assert summary["ratio"].iloc[5:].isna().all()
    # the gradient of the whole search vector
    lik = model._likelihood()
    theta = model._theta + 0.1
    h = 1e-6
    numeric = [
        (lik.fun(theta + h * e) - lik.fun(theta - h * e)) / (2 * h)
        for e in np.eye(theta.size)
    ]
    assert_allclose(lik.jac(theta), numeric, rtol=1e-5, atol=1e-7)
    df = pd.DataFrame({"x": x, "s": s, "i": i, "z0": z[i]})
    again = PanelMultiStateRegression.fit_from_df(
        df, "x", "z0", "s", "i", **kw
    )
    assert_allclose(again.params, model.params, rtol=1e-12)
    loaded = PanelMultiStateRegression.from_dict(
        json.loads(json.dumps(model.to_dict()))
    )
    assert_allclose(
        loaded.cb(3.0, [1.0], "ill"), model.cb(3.0, [1.0], "ill"), rtol=1e-12
    )
    assert_allclose(
        loaded.sojourn_cb("healthy", [1.0]),
        model.sojourn_cb("healthy", [1.0]),
        rtol=1e-12,
    )
    assert loaded.viterbi().equals(model.viterbi())


def test_piecewise_constant_intensities_with_misclassification(sample):
    keep = sample["i"] < 300
    model = _quiet(
        PanelMultiState.fit,
        sample["x"][keep],
        sample["s"][keep],
        sample["i"][keep],
        transitions=TRANSITIONS,
        exact_entry="dead",
        pci=[3.0],
        misclassification={("healthy", "ill"): 0.1, ("ill", "healthy"): 0.15},
        initial_probabilities={"healthy": 0.7, "ill": 0.3},
    )
    assert len(model.params) == 8
    lik = model._likelihood()
    theta = model._theta + 0.05
    h = 1e-6
    numeric = [
        (lik.fun(theta + h * e) - lik.fun(theta - h * e)) / (2 * h)
        for e in np.eye(theta.size)
    ]
    assert_allclose(lik.jac(theta), numeric, rtol=1e-5, atol=1e-7)


# -- refusals ---------------------------------------------------------------


def _fit_tiny(**kwargs):
    kw = dict(
        transitions=TRANSITIONS,
        censored=TINY_CENSORED,
        exact_entry="dead",
        misclassification=MIS,
        initial_probabilities="estimate",
    )
    kw.update(kwargs)
    return PanelMultiState.fit(TINY.x, TINY.s, TINY.i, **kw)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            {"misclassification": None},
            "'initial_probabilities' is for a model with "
            "'misclassification'",
        ),
        ({"misclassification": []}, "'misclassification' takes the pairs"),
        ({"misclassification": "ill"}, "'misclassification' takes the pairs"),
        (
            {"misclassification": [("healthy", "ill", "dead")]},
            "'misclassification' takes the pairs",
        ),
        ({"misclassification": [("healthy", "healthy")]}, "with itself"),
        (
            {"misclassification": [("healthy", "ill"), ("healthy", "ill")]},
            "twice",
        ),
        (
            {"misclassification": [("healthy", "poorly")]},
            "poorly",
        ),
        (
            {"misclassification": [("ill", "dead")]},
            "'exact_entry': a state whose entry is timed exactly",
        ),
        (
            {"misclassification": {("healthy", "ill"): 1.5}},
            "must be a probability, a number from 0 to 1",
        ),
        (
            {
                "exact_entry": None,
                "misclassification": {
                    ("healthy", "ill"): 0.7,
                    ("healthy", "dead"): 0.4,
                },
            },
            "true state 'healthy' sum to 1.1",
        ),
        ({"initial_probabilities": "fit"}, "'initial_probabilities' is None"),
        (
            {"initial_probabilities": [0.5, 0.5]},
            r"2 value\(s\) for 3 states",
        ),
        (
            {"initial_probabilities": {"healthy": 0.5, "ill": 0.2}},
            "sum to 0.7",
        ),
        (
            {"initial_probabilities": {"healthy": -0.1, "ill": 1.1}},
            "The initial probability of 'healthy' must be a probability",
        ),
    ],
)
def test_invalid_arguments_are_refused_by_name(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _fit_tiny(**kwargs)


def test_an_exactly_timed_move_is_refused_with_what_to_use():
    obstype = ["panel"] * len(TINY)
    obstype[2] = "exact"
    with pytest.raises(ValueError, match="obstype 'exact'.*obstype='panel'"):
        _fit_tiny(obstype=obstype)


def test_first_rows_the_default_start_cannot_explain_are_refused():
    """By default every unit starts in the first state; unit 2's first
    reading, 'ill', can then only be a misreading, and with none allowed
    for 'healthy' the refusal names the argument."""
    with pytest.raises(
        ValueError, match="initial_probabilities='estimate'"
    ) as err:
        _fit_tiny(
            initial_probabilities=None,
            misclassification=[("ill", "healthy")],
        )
    assert "1 unit(s)" in str(err.value) and "[2]" in str(err.value)
    # and allowed, it is a misreading of 'healthy'
    model = _quiet(_fit_tiny, initial_probabilities=None)
    assert model.initial_probabilities.tolist() == [1.0, 0.0, 0.0]
    assert model.viterbi().state[4] == "healthy"


def test_a_probability_that_runs_to_zero_warns_no_finite_maximum(sample):
    """The true states as the data: the misclassification probabilities
    have their maximum at 0, the edge of their range."""
    keep = sample["i"] < 150
    with pytest.warns(UserWarning, match="No finite maximum") as record:
        model = PanelMultiState.fit(
            sample["x"][keep],
            sample["true"][keep],
            sample["i"][keep],
            transitions=TRANSITIONS,
            exact_entry="dead",
            misclassification=MIS,
            initial_probabilities="estimate",
        )
    assert model.maximum == "no finite maximum"
    text = str(record[0].message)
    assert "recorded as" in text and "'misclassification'" in text
    assert model.params[4] < 1e-5 and model.params[5] < 1e-5


@pytest.mark.parametrize(
    "argument, value",
    [
        ("misclassification", MIS),
        ("initial_probabilities", "estimate"),
    ],
)
def test_the_parametric_panel_models_refuse_naming_the_model(argument, value):
    """A ValueError that names the model to use, not Python's TypeError
    for an unknown keyword."""
    from surpyval.multistate import (
        ParametricPanelMultiState,
        ParametricPanelMultiStateRegression,
    )

    data = (TINY.x, TINY.s, TINY.i)
    kw = dict(
        transitions=TRANSITIONS, censored=TINY_CENSORED, exact_entry="dead"
    )
    with pytest.raises(ValueError, match="PanelMultiState.fit") as err:
        ParametricPanelMultiState.fit(*data, **kw, **{argument: value})
    assert argument in str(err.value)
    with pytest.raises(ValueError, match="PanelMultiState.fit"):
        ParametricPanelMultiStateRegression.fit(
            TINY.x,
            np.ones(len(TINY)),
            TINY.s,
            TINY.i,
            **kw,
            **{argument: value},
        )
    df = TINY.assign(z=1.0)
    with pytest.raises(ValueError, match="PanelMultiState.fit"):
        ParametricPanelMultiState.fit_from_df(
            df, "x", "s", "i", **kw, **{argument: value}
        )
    with pytest.raises(ValueError, match="PanelMultiState.fit"):
        ParametricPanelMultiStateRegression.fit_from_df(
            df, "x", "z", "s", "i", **kw, **{argument: value}
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        # a label that is no state: the argument and the valid entries
        (
            {"misclassification": [("healthy", "zz")]},
            "'misclassification' names 'zz', which is not a state.*healthy",
        ),
        (
            {"misclassification": [(None, "ill")]},
            "'misclassification' names None, which is not a state",
        ),
        (
            {"misclassification": [("healthy", float("nan"))]},
            "'misclassification' names nan, which is not a state",
        ),
        (
            {"initial_probabilities": {"zz": 1.0}},
            "'initial_probabilities' names 'zz', which is not a state",
        ),
        (
            {"initial_probabilities": {None: 1.0}},
            "'initial_probabilities' names None, which is not a state",
        ),
        # a nested pair
        (
            {"misclassification": [(["healthy"], "ill")]},
            "'misclassification' names \\['healthy'\\], which is not",
        ),
        (
            {"misclassification": [("healthy", ["ill", "dead"])]},
            "'misclassification' names \\['ill', 'dead'\\], which is not",
        ),
        (
            {"misclassification": [[("healthy", "ill")]]},
            "'misclassification' takes the pairs",
        ),
        # (a 0-d array is not a pair: never numpy's "len() of unsized
        # object")
        (
            {"misclassification": [np.array("healthy")]},
            "'misclassification' takes the pairs",
        ),
        # values that are not numbers
        (
            {"misclassification": {("healthy", "ill"): "0.1"}},
            r"probability of \('healthy', 'ill'\) must be a probability, "
            "a number from 0 to 1; got '0.1'",
        ),
        (
            {"misclassification": {("healthy", "ill"): True}},
            "must be a probability, a number from 0 to 1; got True",
        ),
        (
            {"initial_probabilities": {"healthy": "1"}},
            "The initial probability of 'healthy' must be a probability",
        ),
        (
            {"initial_probabilities": [True, False, False]},
            "The initial probability of 'healthy' must be a probability",
        ),
        (
            {"initial_probabilities": [[0.5, 0.5, 0]]},
            r"'initial_probabilities' is None.*one number each \(1-D\)",
        ),
        (
            {"initial_probabilities": 0.5},
            "'initial_probabilities' is None",
        ),
    ],
)
def test_malformed_entries_are_refused_naming_the_argument(kwargs, match):
    """Never tm.index's bare "Unknown state", numpy's "inhomogeneous
    shape", nor a silent coercion of a string, a bool or a 2-D list."""
    with pytest.raises(ValueError, match=match):
        _fit_tiny(**kwargs)


def test_held_probabilities_that_sum_to_one_leave_no_negative_diagonal():
    """0.3 + 0.2 + 0.5 is 1 in exact arithmetic and leaves -5.6e-17 in
    floats: the probability of a correct reading is 0, not below it."""
    from surpyval.multistate import TransitionMatrix
    from surpyval.multistate._hidden import Hidden, check_misclassification

    tm = TransitionMatrix(
        [("a", "b"), ("b", "c"), ("c", "d")], states=["a", "b", "c", "d"]
    )
    held = {("a", "b"): 0.3, ("a", "c"): 0.2, ("a", "d"): 0.5}
    assert 1.0 - 0.3 - 0.2 - 0.5 < 0
    pairs, values = check_misclassification(held, tm, ())
    hidden = Hidden(tm, pairs, values, [1.0, 0.0, 0.0, 0.0])
    E, _ = hidden.emission(np.zeros(0))
    assert E[0, 0] == 0.0
    assert np.all(E >= 0.0)
    assert_allclose(E.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "held",
    [
        {("a", "b"): 0.3, ("a", "c"): 0.2, ("a", "d"): 0.5},
        {("a", "b"): 0.7, ("a", "c"): 0.2, ("a", "d"): 0.1},
        {("a", "b"): 0.1, ("a", "c"): 0.2, ("a", "d"): 0.7},
        {("a", "b"): 0.2, ("a", "c"): 0.7, ("a", "d"): 0.1},
    ],
)
def test_held_probabilities_that_sum_to_one_leave_none_in_any_order(held):
    """Taken in turn from 1, 0.7 + 0.2 + 0.1 leaves 2.8e-17, not 0 and
    not a negative number: whatever the order, the probability of a
    correct reading is exactly 0."""
    from surpyval.multistate import TransitionMatrix
    from surpyval.multistate._hidden import Hidden, check_misclassification

    tm = TransitionMatrix(
        [("a", "b"), ("b", "c"), ("c", "d")], states=["a", "b", "c", "d"]
    )
    pairs, values = check_misclassification(held, tm, ())
    hidden = Hidden(tm, pairs, values, [1.0, 0.0, 0.0, 0.0])
    E, _ = hidden.emission(np.zeros(0))
    assert E[0, 0] == 0.0
    assert np.all(E >= 0.0)


def test_a_probability_can_be_a_fraction_or_a_decimal():
    """A held probability is any real number: a Fraction and a Decimal
    are taken as their float; a bool and a string are still refused
    (``test_malformed_entries_are_refused_naming_the_argument``)."""
    from decimal import Decimal
    from fractions import Fraction

    from surpyval.multistate._hidden import _probability

    assert _probability(Fraction(1, 4), "p") == 0.25
    assert _probability(Decimal("0.25"), "p") == 0.25
    assert _probability(np.float32(0.5), "p") == 0.5
    for bad in (
        True,
        "0.25",
        Fraction(5, 4),
        Decimal("NaN"),
        Decimal("sNaN"),
        None,
    ):
        with pytest.raises(ValueError, match="must be a probability"):
            _probability(bad, "p")


def test_held_probabilities_within_rounding_of_one_leave_nothing_to_estimate():
    """0.7 + 0.2 + 0.1 sums to 0.9999999999999999 in floats. The emission
    matrix takes that as a full row, so an estimated reading in the same
    row would have nothing left and no identified value: it is refused,
    as it is where the held probabilities sum to exactly 1."""
    from surpyval.multistate import TransitionMatrix
    from surpyval.multistate._hidden import check_misclassification, held_slack

    tm = TransitionMatrix(
        [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")],
        states=["a", "b", "c", "d", "e"],
    )
    held = {("a", "b"): 0.7, ("a", "c"): 0.2, ("a", "d"): 0.1}
    # np.sum, as the check takes it (Python's sum compensates from 3.12)
    total = float(np.sum(np.array(list(held.values()))))
    assert total != 1.0
    assert abs(total - 1.0) < held_slack(3)
    with pytest.raises(ValueError, match="to less than 1 where others"):
        check_misclassification({**held, ("a", "e"): None}, tm, ())
    # held alone, the row is full and accepted
    pairs, _ = check_misclassification(held, tm, ())
    assert len(pairs) == 3
    # a sum over 1 by more than rounding is still refused
    with pytest.raises(ValueError, match="sum to 1.1"):
        check_misclassification({("a", "b"): 0.6, ("a", "c"): 0.5}, tm, ())


def test_a_row_the_check_accepts_leaves_something_in_the_emission_matrix():
    """Found by the review of #1618: the check took a row's remainder as
    1 - nansum and the emission matrix by subtracting from 1 in turn, so
    this row (held probabilities 3 eps short of 1, an estimated reading
    beside them) was accepted and then left nothing, with no derivative
    for the estimated reading. Both now take it from held_rest."""
    from surpyval.multistate import TransitionMatrix
    from surpyval.multistate._hidden import Hidden, check_misclassification

    tm = TransitionMatrix(
        [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")],
        states=["a", "b", "c", "d", "e"],
    )
    held = {
        ("a", "b"): 0.23667685910690278,
        ("a", "c"): 0.7332801195235473,
        ("a", "d"): 0.03004302136954918,
        ("a", "e"): None,
    }
    pairs, values = check_misclassification(held, tm, ())
    hidden = Hidden(tm, pairs, values, [1.0, 0.0, 0.0, 0.0, 0.0])
    E, dE = hidden.emission(np.zeros(hidden.n_e))
    assert E[0, 0] > 0.0
    assert np.any(dE != 0.0)
    assert_allclose(E.sum(axis=1), 1.0)
