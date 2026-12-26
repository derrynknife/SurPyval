"""Likelihood-ratio bounds on a panel multi-state fit with no finite
maximum (#1980).

A likelihood-ratio region is measured from the maximum of the
likelihood. On a fit with covariates whose ``maximum`` is ``"no finite
maximum"`` there is none, and the searches returned finite bounds with no
warning on some parameters, and ``nan`` with a warning naming
``method='wald'`` (itself ``nan`` there) on others, which ones by numpy
build. Every likelihood-ratio route refuses by name, before any search,
with the fit's own remedy; a restored model keeps the refusal.

A model without covariates, periods or misclassification keeps its bounds
where all that ran off is an intensity at 0: the maximum is on that edge of
the closed parameter space, as ``ParametricPanelMultiState``'s is (#1749).
Each is checked here against the refit without that move, or a profile of
the likelihood worked out here. A fit with a maximum keeps its bounds.
"""

import pickle
import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import chi2

from surpyval.multistate import PanelMultiState, PanelMultiStateRegression
from surpyval.tests.conformance.registry import CASES
from surpyval.tests.multistate._misclassified import simulate
from surpyval.utils.no_maximum import fit_anyway

NO_MAXIMUM = "^method='lr' is refused by Panel.*has none"
REMEDY = "leave the transition, covariate or period that runs off"
PAIR = "leave the misclassification pair whose probability runs off out"
INITIAL = "give 'initial_probabilities' as values"

# The bounds on the regression form that #1932's check warns on (3) and
# confirms (4), by numpy build; all of them were finite.
CHECKED = [
    "healthy -> ill: intensity",
    "healthy -> dead: intensity",
    "ill -> healthy: z0",
    "ill -> healthy: z1",
    "ill -> healthy: intensity",
    "ill -> dead: intensity",
    "ill -> dead: z1",
]


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kw)


def _cos_unit(name):
    """#1980's reproducer: the registry fixture with a column cos(unit)."""
    case = next(c for c in CASES if c.name == name)
    data = case.data()
    Z = np.asarray(data["Z"], dtype=float)
    cos = np.cos(np.asarray(data["i"], float))
    return _quiet(case.fit, {**data, "Z": np.c_[Z, cos]})


@pytest.fixture(
    scope="module",
    params=[
        "PanelMultiStateRegression",
        "PanelMultiStateRegression[misclassification]",
    ],
)
def run_off(request):
    model = _cos_unit(request.param)
    assert model.maximum == "no finite maximum"
    return model


def _forms(model):
    """The fit, and the model restored from its dict and from a pickle."""
    return {
        "fit": model,
        "from_dict": type(model).from_dict(model.to_dict()),
        "pickle": pickle.loads(pickle.dumps(model)),
    }


def _routes(model, name):
    z = np.zeros(len(model.covariate_names))
    return {
        "param_cb": lambda: model.param_cb(name, method="lr"),
        "param_cb lower": lambda: model.param_cb(
            name, method="lr", bound="lower"
        ),
        "cb": lambda: model.cb([1.0, 3.0], z, "ill", method="lr"),
        "cb from a state": lambda: model.cb(
            2.0, z, "dead", s=1.0, from_state="ill", method="lr"
        ),
        "sojourn_cb": lambda: model.sojourn_cb("healthy", z, method="lr"),
    }


def test_every_likelihood_ratio_route_refuses(run_off):
    for form, model in _forms(run_off).items():
        assert model.maximum == "no finite maximum", form
        for name in model.parameter_names:
            for route, call in _routes(model, name).items():
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    with pytest.raises(ValueError, match=NO_MAXIMUM) as e:
                        call()
                text = str(e.value)
                assert REMEDY in text, (form, route)
                # no alternative that does not work on this fit
                assert "wald" not in text.lower(), (form, route)
                assert "bootstrap" not in text.lower(), (form, route)


@pytest.mark.parametrize("name", CHECKED)
def test_the_bounds_the_check_warns_on_or_confirms_refuse(run_off, name):
    with pytest.raises(ValueError, match=NO_MAXIMUM):
        run_off.param_cb(name, method="lr")


def test_the_refusal_names_the_method():
    model = _cos_unit("PanelMultiStateRegression")
    for name in ("param_cb", "cb", "sojourn_cb"):
        z = np.zeros(len(model.covariate_names))
        call = {
            "param_cb": lambda: model.param_cb(
                "healthy -> ill: z0", method="likelihood"
            ),
            "cb": lambda: model.cb(1.0, z, "ill", method="lr"),
            "sojourn_cb": lambda: model.sojourn_cb("ill", z, method="LR"),
        }[name]
        with pytest.raises(ValueError) as e:
            call()
        assert f"PanelMultiStateRegression.{name} on this fit" in str(e.value)


def test_wald_is_not_refused(run_off):
    """Only 'lr' is refused here: the Wald bound is as it was (nan with
    its warning where the fit has no covariance, #1976)."""
    for name in run_off.parameter_names:
        out = _quiet(run_off.param_cb, name)
        assert np.shape(out) == (2,)


ILLNESS = [("healthy", "ill"), ("ill", "dead"), ("healthy", "dead")]

# test_panel's visits whose move 'healthy -> dead' has its maximum at an
# intensity of 0
VISITS = {
    "x": [0, 1, 2, 0, 1, 2, 3, 0, 2, 3, 0, 1],
    "s": ["healthy", "ill", "dead", "healthy", "healthy", "ill", "dead"]
    + ["healthy", "ill", "dead", "healthy", "healthy"],
    "i": [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4],
}


def _illness_deviance(direct):
    """The least deviance of ``VISITS`` with the intensity of 'healthy ->
    dead' held at ``direct``, from the likelihood written out: each gap's
    transition probability by ``scipy``'s ``expm``."""
    x, i = np.asarray(VISITS["x"]), np.asarray(VISITS["i"])
    state = [("healthy", "ill", "dead").index(v) for v in VISITS["s"]]
    gaps = [
        (x[k + 1] - x[k], state[k], state[k + 1])
        for k in range(len(x) - 1)
        if i[k] == i[k + 1]
    ]

    def nll(log_rates, held):
        a, b = np.exp(log_rates)
        Q = np.array([[-a - held, a, held], [0, -b, b], [0, 0, 0.0]])
        return -sum(np.log(expm(Q * t)[r, q]) for t, r, q in gaps)

    def least(held):
        tight = {"xatol": 1e-10, "fatol": 1e-13}
        return minimize(
            nll, [-0.3, 0.0], (held,), method="Nelder-Mead", options=tight
        ).fun

    return 2 * (least(direct) - least(0.0))


def test_an_intensity_at_0_keeps_its_bounds():
    model = _quiet(PanelMultiState.fit, **VISITS, transitions=ILLNESS)
    refit = PanelMultiState.fit(**VISITS, transitions=ILLNESS[:2])
    assert model.maximum == "not proven"
    assert model.params[2] == 0.0
    assert refit.maximum == "not proven"
    for form, m in _forms(model).items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            low, high = m.param_cb("healthy -> dead: intensity", method="lr")
            ill = m.param_cb("healthy -> ill: intensity", method="lr")
        # (a searched bound on a function gives one warning, #2016)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stay = m.sojourn_cb("healthy", method="lr")
        (message,) = [str(w.message) for w in caught]
        assert "may stop short of its region" in message, form
        # The bound on the move at 0 runs from 0 to where the profile of
        # the likelihood reaches the critical value.
        assert low == 0, form
        crit = chi2.ppf(0.95, 1)
        assert _illness_deviance(high) == pytest.approx(crit, rel=1e-5), form
        # The others are the bounds of the model without that move.
        for got, name in (
            (ill, "healthy -> ill: intensity"),
            (stay, None),
        ):
            want = (
                refit.param_cb(name, method="lr")
                if name
                else refit.sojourn_cb("healthy", method="lr")
            )
            np.testing.assert_allclose(got, want, rtol=1e-6, err_msg=form)
    got = model.cb(2.0, "dead", method="lr")
    want = refit.cb(2.0, "dead", method="lr")
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_an_intensity_that_runs_to_infinity_refuses():
    # No unit is seen 'ill': the move out of it is as fast as can be, and
    # its upper bound was 8.5e37 with no warning. (Such visits are refused.)
    with fit_anyway():
        model = _quiet(
            PanelMultiState.fit,
            x=[0, 1, 0, 1, 2, 0, 1],
            s=["healthy", "dead", "healthy", "healthy", "dead"]
            + ["healthy"] * 2,
            i=[1, 1, 2, 2, 2, 3, 3],
            transitions=ILLNESS[:2],
        )
    assert model.maximum == "no finite maximum"
    assert model.params[1] > 1e6
    for form, m in _forms(model).items():
        calls = {
            "param_cb": lambda: m.param_cb(
                "ill -> dead: intensity", method="lr"
            ),
            "cb": lambda: m.cb(1.0, "dead", method="lr"),
            "sojourn_cb": lambda: m.sojourn_cb("ill", method="lr"),
        }
        for route, call in calls.items():
            with pytest.raises(ValueError, match=NO_MAXIMUM) as e:
                call()
            assert f"PanelMultiState.{route} on this fit" in str(e.value)
            assert REMEDY in str(e.value), (form, route)


def test_periods_refuse_as_covariates_do():
    model = _quiet(
        PanelMultiState.fit, **VISITS, transitions=ILLNESS[:2], pci=[1.5]
    )
    assert model.maximum == "no finite maximum"
    with pytest.raises(ValueError, match=NO_MAXIMUM) as e:
        model.param_cb("healthy -> ill: intensity", method="lr")
    assert REMEDY in str(e.value)


def _true_states(units, covariate=False, misclassified=True, never=False):
    """A fit to visits with the true states recorded: with
    ``misclassification`` (``misclassified``), its probabilities have
    their maximum at 0. With ``never``, the units with the covariate at 1
    that recover are left out, so that move's intensity runs to 0 for
    that group alone."""
    STATES = ("healthy", "ill", "dead")
    Q = np.array([[-0.35, 0.3, 0.05], [0.2, -0.45, 0.25], [0, 0, 0.0]])
    E = np.array([[0.9, 0.1, 0.0], [0.15, 0.85, 0.0], [0.0, 0.0, 1.0]])
    PI = np.array([0.7, 0.3, 0.0])
    rng = np.random.default_rng(20261207)
    x, _, i, true = simulate(rng, 600, Q, E, PI, STATES, exact="dead")
    keep = i < units
    if never:
        back = (true[:-1] == "ill") & (true[1:] == "healthy")
        back &= i[:-1] == i[1:]
        keep &= ~((i % 2 == 1) & np.isin(i, i[:-1][back]))
    given = {"x": x[keep], "s": true[keep], "i": i[keep]}
    given["transitions"] = [
        ("healthy", "ill"),
        ("healthy", "dead"),
        ("ill", "healthy"),
        ("ill", "dead"),
    ]
    if misclassified:
        given["misclassification"] = [("healthy", "ill"), ("ill", "healthy")]
        given["initial_probabilities"] = "estimate"
    fitter = PanelMultiState
    if covariate:
        fitter = PanelMultiStateRegression
        given["Z"] = (given["i"] % 2).astype(float)[:, None]
    return _quiet(fitter.fit, **given, exact_entry="dead")


def _refusal(model):
    with pytest.raises(ValueError, match=NO_MAXIMUM) as e:
        model.param_cb("healthy -> ill: intensity", method="lr")
    return str(e.value)


def test_a_misclassification_probability_at_0_keeps_the_bounds():
    # The fit with 'healthy' and 'ill' exchanged is as likely, and the
    # lower bound on 'healthy -> ill' was that of 'ill -> healthy', with
    # no warning: the region is that of the readings that are more often
    # right than wrong.
    model = _true_states(25)
    assert model.maximum == "not proven"
    refit = _true_states(25, misclassified=False)
    assert refit.maximum == "not proven"
    np.testing.assert_allclose(model.params[:4], refit.params, rtol=1e-6)
    low, high = refit.param_cb("healthy -> ill: intensity", method="lr")
    for form, m in _forms(model).items():
        # (the probabilities can only widen what the visits allow)
        got = m.param_cb("healthy -> ill: intensity", method="lr")
        assert 0.5 * low < got[0] <= low * (1 + 1e-6), form
        assert high * (1 - 1e-6) <= got[1] < 1.5 * high, form


def test_a_fit_saved_with_a_probability_run_off_refuses():
    # Saved before a probability at 0 was told from one that runs off, with
    # its logits where the search left them.
    d = _true_states(25).to_dict()
    del d["_at_edge"]
    d["maximum"] = "no finite maximum"
    d["theta"][4:6] = [-20.0, -21.0]
    said = _refusal(PanelMultiState.from_dict(d))
    assert PAIR in said
    assert REMEDY not in said and INITIAL not in said


def test_the_remedy_is_for_what_ran_off():
    # The misclassification probabilities are 0, the end of their range:
    # nothing runs off, and no remedy is wanted.
    model = _true_states(40, covariate=True)
    assert model.maximum == "not proven"
    assert model.params[8] == model.params[9] == 0.0

    # A covariate's effect runs off, beside probabilities at 0, and beside an
    # initial one at 0 too: the effect's remedy alone gives the fit a
    # maximum. (With none, as a fit was saved before the ends were told
    # apart, a probability's own.)
    P, theta = model._layout.P, model._theta.copy()
    theta[P : P + 2] = -20.0
    model.maximum, model._at_edge = "no finite maximum", None
    assert model.parameter_names[-1].endswith("initial probability")
    for effect, pair, initial in (
        (True, True, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ):
        changed = theta.copy()
        if effect:
            changed[P - 1] = 30.0
        if not pair:
            changed[P : P + 2] = -2.0
        if initial:
            changed[-1] = -40.0
        model._theta = changed
        said = _refusal(model)
        assert (REMEDY in said) == effect, said
        assert (PAIR in said) == (pair and not effect), said
        assert (INITIAL in said) == (initial and not effect), said


def test_the_remedy_names_a_move_that_runs_off_for_one_group():
    # Probabilities at their edge, and an intensity at 0 for the units
    # with the covariate at 1 alone: its log intensity at the mean
    # covariate and its effect are each inside the run-off limits, and
    # only the log intensities over every gap's covariates, which the fit
    # reads, are past them.
    model = _true_states(60, covariate=True, never=True)
    assert model.maximum == "no finite maximum"
    H, P = model._layout.H, model._layout.P
    assert np.all(np.abs(model._theta[:H]) < 18.0)
    assert np.all(np.abs(model._theta[H:P]) < 25.0)
    for form, m in _forms(model).items():
        said = _refusal(m)
        assert REMEDY in said and PAIR not in said, (form, said)
    # Leaving the pairs out does not give the fit a maximum.
    refit = _true_states(60, covariate=True, misclassified=False, never=True)
    assert refit.maximum == "no finite maximum"
    assert REMEDY in _refusal(refit)


def test_a_fit_with_a_maximum_keeps_its_likelihood_ratio_bounds():
    model = PanelMultiState.fit(
        x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
           "ok", "worn", "failed", "ok", "ok", "worn"],
        i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        transitions=[("ok", "worn"), ("worn", "failed")],
    )  # fmt: skip
    assert model.maximum == "not proven"
    for m in _forms(model).values():
        out = m.param_cb("ok -> worn: intensity", method="lr")
        assert np.all(np.isfinite(out)) and out[0] < out[1]
        assert np.all(np.isfinite(m.sojourn_cb("ok", method="lr")))
        assert np.all(np.isfinite(m.cb(2.0, "failed", method="lr")))
