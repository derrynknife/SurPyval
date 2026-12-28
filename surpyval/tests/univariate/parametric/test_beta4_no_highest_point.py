"""A Beta4 fit at a peak of its own, on data for which its likelihood has no
upper limit (``_beta4_maximum``), is a "local maximum". Everything else about
the fit is as it was, and nothing more is said. Seeds were fixed before the
first run."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import keeping_likelihoods
from surpyval.univariate.parametric import optimised_fit
from surpyval.utils.no_maximum import state_of_checks

#: (Most of these tests' time is that of the likelihood)
likelihoods_kept = keeping_likelihoods()


def lives(running):
    """Forty lives between 2 and 10, the last few still running or not."""
    rng = np.random.default_rng([20261241, int(running)])
    x = 2 + 8 * rng.beta(2.5, 3.5, 40)
    if not running:
        return x, np.zeros(40, int)
    end = np.quantile(x, 0.85)
    return np.minimum(x, end), (x > end).astype(int)


def told(ask):
    """What ``ask`` gives, and the warnings it gave."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        out = ask()
    return out, [str(w.message) for w in said]


def everything(x, c):
    """The fit, all that is worked out from it, and every warning."""
    model, said = told(lambda: sp.Beta4.fit(x, c=c))
    at = [float(np.median(x))]
    out = [model.params, model.neg_ll(), model.aic(), model.covariance()]
    for ask in (
        lambda: model.cb(at, on="sf"),
        lambda: model.param_cb("alpha"),
        lambda: model.quantile_cb([0.1]),
        lambda: model.cb(at, on="sf", method="lr"),
        lambda: model.cb(
            at, on="sf", method="bootstrap", n_boot=5, random_state=3
        ),
    ):
        bound, more = told(ask)
        out.append(bound)
        said += more
    return model, [np.ravel(v).tolist() for v in out], said


@pytest.mark.parametrize("running", [False, True])
def test_the_fit_is_as_it_was_but_for_the_word(running, monkeypatch):
    x, c = lives(running)
    model, now, said = everything(x, c)
    assert model.maximum == "local maximum" and model._no_highest_point
    assert model.maximum_exists is False
    assert state_of_checks(model) == "not proven"
    text = " ".join(repr(model).split())
    assert "With the ends of the support estimated the likelihood" in text
    monkeypatch.setattr(
        optimised_fit, "support_has_no_ceiling", lambda *args: False
    )
    before, then, said_then = everything(x, c)
    assert before.maximum == "not proven"
    assert now == then
    assert said == said_then


def test_fit_best_ranks_it_as_it_did(monkeypatch):
    x, c = lives(False)
    ask = lambda: sp.fit_best(x, include=["Beta4", "Normal"])  # noqa: E731
    best, said = told(ask)
    assert not any("a limit of it fits better" in text for text in said)
    monkeypatch.setattr(
        optimised_fit, "support_has_no_ceiling", lambda *args: False
    )
    before, said_then = told(ask)
    assert best.dist.name == before.dist.name
    assert np.array_equal(best.params, before.params)
    assert said == said_then


def test_the_label_stays_where_there_is_an_upper_limit():
    """Failures known only to an interval."""
    x, _ = lives(False)
    low = np.floor(2 * x) / 2
    model, _ = told(lambda: sp.Beta4.fit(xl=low, xr=low + 0.5))
    assert model.maximum == "not proven"
    assert not model._no_highest_point
    assert model.maximum_exists is None


@pytest.mark.parametrize(
    "held", [{"a": 0.0, "b": 12.0}, {"alpha": 2.0, "beta": 3.0}]
)
def test_nothing_is_claimed_of_a_fit_with_parameters_held(held):
    x, _ = lives(False)
    model, _ = told(lambda: sp.Beta4.fit(x, fixed=held))
    assert not model._no_highest_point


def test_the_label_is_saved():
    x, _ = lives(False)
    model, _ = told(lambda: sp.Beta4.fit(x))
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "local maximum" and again._no_highest_point
    assert repr(again).split("Data")[0] == repr(model).split("Data")[0]
