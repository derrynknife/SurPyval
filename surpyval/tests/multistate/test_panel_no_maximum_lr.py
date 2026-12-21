"""A panel multi-state fit with no finite maximum refuses every
likelihood-ratio bound (#1980).

A likelihood-ratio region is measured from the maximum of the
likelihood. On a fit whose ``maximum`` is ``"no finite maximum"`` there
is none, and the searches returned finite bounds with no warning on some
parameters, and ``nan`` with a warning naming ``method='wald'`` (itself
``nan`` there) on others, which ones by numpy build. Every
likelihood-ratio route refuses by name, before any search, with the fit's
own remedy; a restored model keeps the refusal. A fit with a maximum
keeps its bounds.
"""

import pickle
import warnings

import numpy as np
import pytest

from surpyval.multistate import PanelMultiState
from surpyval.tests.conformance.registry import CASES
from surpyval.tests.multistate._misclassified import simulate

NO_MAXIMUM = "^method='lr' is refused by Panel.*has none"
REMEDY = "leave the transition, covariate or period that runs off"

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


def test_the_plain_model_refuses_too():
    """test_panel's fit whose move 'healthy -> dead' has its maximum at an
    intensity of 0."""
    x = [0, 1, 2, 0, 1, 2, 3, 0, 2, 3, 0, 1]
    s = ["healthy", "ill", "dead", "healthy", "healthy", "ill", "dead"]
    s += ["healthy", "ill", "dead", "healthy", "healthy"]
    i = [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4]
    model = _quiet(PanelMultiState.fit, x, s, i, transitions=ILLNESS)
    assert model.maximum == "no finite maximum"
    for form, m in _forms(model).items():
        calls = {
            "param_cb": lambda: m.param_cb(
                "healthy -> dead: intensity", method="lr"
            ),
            "cb": lambda: m.cb(1.0, "dead", method="lr"),
            "sojourn_cb": lambda: m.sojourn_cb("healthy", method="lr"),
        }
        for route, call in calls.items():
            with pytest.raises(ValueError, match=NO_MAXIMUM) as e:
                call()
            assert f"PanelMultiState.{route} on this fit" in str(e.value)
            assert REMEDY in str(e.value), (form, route)


def test_a_misclassification_probability_at_0_gives_its_remedy():
    """test_panel_misclassification's fit to the true states, whose
    misclassification probabilities have their maximum at 0: the refusal
    gives the fit's remedy for them too."""
    STATES = ("healthy", "ill", "dead")
    Q = np.array([[-0.35, 0.3, 0.05], [0.2, -0.45, 0.25], [0, 0, 0.0]])
    E = np.array([[0.9, 0.1, 0.0], [0.15, 0.85, 0.0], [0.0, 0.0, 1.0]])
    PI = np.array([0.7, 0.3, 0.0])
    rng = np.random.default_rng(20261207)
    x, _, i, true = simulate(rng, 600, Q, E, PI, STATES, exact="dead")
    keep = i < 150
    model = _quiet(
        PanelMultiState.fit,
        x[keep],
        true[keep],
        i[keep],
        transitions=[
            ("healthy", "ill"),
            ("healthy", "dead"),
            ("ill", "healthy"),
            ("ill", "dead"),
        ],
        exact_entry="dead",
        misclassification=[("healthy", "ill"), ("ill", "healthy")],
        initial_probabilities="estimate",
    )
    assert model.maximum == "no finite maximum"
    with pytest.raises(ValueError, match=NO_MAXIMUM) as e:
        model.param_cb("healthy recorded as ill: probability", method="lr")
    assert "out of 'misclassification'" in str(e.value)


def test_a_fit_with_a_maximum_keeps_its_likelihood_ratio_bounds():
    model = PanelMultiState.fit(
        x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
           "ok", "worn", "failed", "ok", "ok", "worn"],
        i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        transitions=[("ok", "worn"), ("worn", "failed")],
    )  # fmt: skip
    assert model.maximum == "verified"
    for m in _forms(model).values():
        out = m.param_cb("ok -> worn: intensity", method="lr")
        assert np.all(np.isfinite(out)) and out[0] < out[1]
        assert np.all(np.isfinite(m.sojourn_cb("ok", method="lr")))
        assert np.all(np.isfinite(m.cb(2.0, "failed", method="lr")))
