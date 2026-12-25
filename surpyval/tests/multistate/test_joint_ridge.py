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
from surpyval.utils.no_maximum import PASSED_CHECKS

TWO_WAYS = [("a", "b"), ("a", "c")]


def _lives(rng, z, scale, b):
    """Lives of the hazard ``2 t / scale^2 + b z``."""
    q, e = b * z, rng.exponential(size=z.size)
    return (-q + np.sqrt(q**2 + 4 * e / scale**2)) * scale**2 / 2


def _spells(alive=False, none_added=False, past=False):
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
    if past:
        # (the fourth to last, until after the last move)
        late = order[-4]
        xl[late], xr[late] = 0.8 * x[late], 1.2 * x[order[-1]]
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


@pytest.mark.parametrize(
    "name, clock",
    [
        ("Weibull", "forward"),
        ("Weibull", "reset"),
        ("Gumbel", "forward"),
        ("LogNormal", "forward"),
    ],
)
@pytest.mark.parametrize("none_added", [False, True])
def test_an_interval_past_the_last_known_move(name, clock, none_added):
    # The hazard past that move is without limit on the way. Where the
    # likelihood with it is not a number (a Weibull, a Gumbel), it is read
    # with the interval ended at the move
    spells = _spells(past=True, none_added=none_added)
    exact = spells[0][:, 0] == spells[0][:, 1]
    assert spells[0][:, 1].max() > spells[0][exact, 1].max()
    model = _fit(spells, sp.AH(getattr(sp, name)), clock=clock)
    assert model.maximum == ("verified" if none_added else "local maximum")


def test_a_move_cut_back_takes_the_spell_it_began_with_it():
    from surpyval.multistate._ridge import up_to

    model = quietly(
        sp.ParametricMultiState.fit,
        np.array([[2.0, 9.0], [12.0, 12.0], [5.0, 5.0], [6.0, 11.0]]),
        np.array(["b", "c", "b", "c"]),
        np.array(["a", "b", "a", "a"]),
        i=np.array([1, 1, 2, 3]),
        tl=np.array([0.0, 7.0, 0.0, 0.0]),
        transitions=[("a", "b"), ("a", "c"), ("b", "c")],
        dist=sp.Exponential,
    )
    data = model._data
    cut = up_to(data, np.array([1, -1, -1, -1]), "forward")(0, 5.0)
    # the spell in "b" starts by then; (6, 11] does not hold 5
    assert cut.x.tolist() == [5.0, 12.0, 5.0, 11.0]
    assert cut.tl.tolist() == [0.0, 5.0, 0.0, 0.0]
    assert data.x.tolist() == [9.0, 12.0, 5.0, 11.0]


@pytest.mark.parametrize("unit", [1 / 24, 24.0])
def test_the_unit_of_time_does_not_matter(unit):
    x, Z, to = _spells()
    model = _fit((unit * x, Z, to), sp.AH(sp.Gompertz))
    assert model.maximum == "local maximum"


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


def _right_truncated(none_added):
    """30 units seen only because they left "a" by 20."""
    rng = np.random.default_rng(2)
    z = rng.uniform(0.2, 1.5, 34)
    if none_added:
        z[:8] = 0.0
    x = _lives(rng, z, 12, 0.06) + 0.05
    x, z = x[x <= 20][:30], z[x <= 20][:30, None]
    model = quietly(
        sp.ParametricMultiStateRegression.fit,
        x,
        z,
        np.full(30, "b"),
        np.full(30, "a"),
        i=np.arange(30),
        tr=np.full(30, 20.0),
        transitions=[("a", "b")],
        model=sp.WeibullAH,
    )
    return model, quietly(sp.WeibullAH.fit, x, z, tr=20.0)


@pytest.mark.parametrize("none_added", [False, True])
def test_right_truncated_units(none_added):
    # Two states are the univariate model, which judges its own fit
    joint, alone = _right_truncated(none_added)
    assert joint.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-6)
    expected = PASSED_CHECKS if none_added else ("local maximum",)
    assert joint.maximum in expected and alone.maximum in expected
