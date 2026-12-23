"""The joint fits of additive hazards transitions whose likelihood has no
highest point, the baseline concentrating at a transition's last exactly
known move (``multistate._ridge``), are local maxima, as a transition's own
fit is."""

import json

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.regression.additive_hazards._ridge import RIDGE_PATHS

TWO_WAYS = [("a", "b"), ("a", "c")]


def _lives(rng, z, scale, b):
    """Lives of the hazard ``2 t / scale^2 + b z``."""
    q, e = b * z, rng.exponential(size=z.size)
    return (-q + np.sqrt(q**2 + 4 * e / scale**2)) * scale**2 / 2


def _spells(alive=False, none_added=False):
    """80 units that leave "a" for "b" or "c", 20 of them between two
    times; the last to leave goes to "b"."""
    rng = np.random.default_rng(1)
    z = rng.uniform(0.2, 1.5, 80)
    if none_added:
        z[:12] = 0.0
    t1, t2 = _lives(rng, z, 12, 0.06), _lives(rng, z, 14, 0.05)
    x = np.minimum(t1, t2) + 0.05
    to = np.where(t1 < t2, "b", "c").astype(object)
    order = np.argsort(x)
    if alive:
        to[order[-1]] = None
    k = rng.permutation(order[:-3])[:20]
    xl, xr = x.copy(), x.copy()
    xl[k], xr[k] = 0.85 * x[k], 1.1 * x[k]
    return np.column_stack([xl, xr]), z[:, None], to


def _fit(spells, fitter, **kwargs):
    x, Z, to = spells
    return quietly(
        sp.ParametricMultiStateRegression.fit,
        x,
        Z,
        to,
        np.full(len(to), "a"),
        transitions=TWO_WAYS,
        model=fitter,
        **kwargs,
    )


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("name", ["Weibull", "LogLogistic", "Gompertz"])
def test_interval_censored_moves(name, clock):
    model = _fit(_spells(), sp.AH(getattr(sp, name)), clock=clock)
    assert model.maximum == "local maximum"
    # It is kept with the model, and its covariance is of the peak
    again = type(model).from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.maximum == "local maximum"
    assert np.all(np.diag(model.covariance()) > 0)


def test_the_likelihood_does_climb():
    spells = _spells()
    model = _fit(spells, sp.WeibullAH)
    from surpyval.multistate import _interval
    from surpyval.multistate.parametric import _lows

    lik = _interval.IntervalLikelihood(
        model._data,
        "forward",
        model._row_hazard(spells[1]),
        _lows([sp.WeibullAH] * 2),
    )
    fits = [model.models[k] for k in TWO_WAYS]
    assert lik.neg_ll(fits) == pytest.approx(model.neg_ll(), rel=1e-10)
    last = float(spells[0][:, 0].max())
    path = RIDGE_PATHS["Weibull"]
    found = []
    for eps in (1e-40, 1e-80):
        at = [*path.params(last, eps), fits[0].params[2]]
        found.append(lik.neg_ll([fits[0].with_params(at), fits[1]]))
    assert found[0] - found[1] == pytest.approx(40 * np.log(10), rel=1e-6)
    assert found[1] < model.neg_ll()


@pytest.mark.parametrize("why", ["alive", "none_added"])
def test_no_ridge_where_the_data_rule_it_out(why):
    # a unit still in "a" past the last move, or moves with no covariate
    # effect, which need the baseline
    assert _fit(_spells(**{why: True}), sp.WeibullAH).maximum == "verified"


def test_other_transitions_are_not_judged():
    for fitter in (sp.ExponentialAH, sp.WeibullPH):
        assert _fit(_spells(), fitter).maximum == "verified"


@pytest.mark.parametrize("alive", [False, True])
def test_visits_with_moves_timed_exactly(alive):
    rng = np.random.default_rng(3)
    x, s, i, Z, kind = [], [], [], [], []
    for u in range(80):
        z = rng.uniform(0.2, 1.5)
        t = float(_lives(rng, np.array([z]), 12, 0.06)[0])
        seen = [(v, "a", "panel") for v in np.arange(0, 40, 4.0) if v < t]
        stays = alive and u == 0
        seen.append((39.0, "a", "panel") if stays else (t, "b", "exact"))
        for v, state, how in seen:
            x.append(v), s.append(state), i.append(u)
            Z.append([z]), kind.append(how)
    model = quietly(
        sp.ParametricPanelMultiStateRegression.fit,
        np.array(x),
        np.array(Z),
        np.array(s),
        np.array(i),
        obstype=np.array(kind),
        transitions=[("a", "b")],
        model=sp.WeibullAH,
    )
    assert model.maximum == ("verified" if alive else "local maximum")
