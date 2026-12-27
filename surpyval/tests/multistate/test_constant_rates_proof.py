"""Which visits have no maximum under constant intensities, and which fits
are proven to have reached it (``surpyval.multistate._constant_rates``)."""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize

import surpyval
from surpyval import (
    Exponential,
    ExponentialPH,
    LogNormal,
    PanelMultiState,
    PanelMultiStateRegression,
    ParametricMultiState,
    ParametricMultiStateRegression,
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    Weibull,
    WeibullPH,
)
from surpyval.multistate import _constant_rates
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

OUT = [("a", "d"), ("a", "w")]
BACK = [("a", "b"), ("b", "a")]
ILL = [("a", "b"), ("a", "d"), ("b", "d")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _visits(seed, units, transitions, rates, gaps=None, beta=0.0):
    """Units seen at visits, each from a state that is left."""
    rng = np.random.default_rng(seed)
    states = sorted({s for pair in transitions for s in pair})
    at = {s: k for k, s in enumerate(states)}
    x, s, i, z = [], [], [], []
    froms = sorted({a for a, _ in transitions})
    for unit in range(units):
        cov = rng.normal()
        Q = np.zeros((len(states), len(states)))
        for (a, b), rate in zip(transitions, rates):
            Q[at[a], at[b]] = rate * np.exp(beta * cov)
        np.fill_diagonal(Q, -Q.sum(axis=1))
        t, now = 0.0, at[froms[unit % len(froms)]]
        for visit in range(5):
            x.append(t)
            s.append(states[now])
            i.append(unit)
            z.append(cov)
            dt = rng.uniform(0.2, 1.5) if gaps is None else gaps
            p = np.clip(expm(Q * dt)[now], 0, None)
            now, t = rng.choice(len(states), p=p / p.sum()), t + dt
    return np.array(x), np.array(s), np.array(i), np.array(z)[:, None]


def _beaten_by(model, seed, starts=4):
    """How far the best of some searches from elsewhere is above the fit."""
    lik = model._likelihood()
    rng = np.random.default_rng(seed)
    best = min(
        minimize(
            lik.fun,
            rng.normal(0, 1.5, model._theta.size),
            jac=lik.jac,
            method="BFGS",
        ).fun
        for _ in range(starts)
    )
    return model.neg_ll() - best


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize(
    "transitions, rates",
    [(OUT, [0.4, 0.2]), ([*OUT, ("b", "d")], [0.4, 0.2, 0.7])],
)
def test_moves_into_states_never_left_are_proven(seed, transitions, rates):
    x, s, i, Z = _visits(seed, 40, transitions, rates, beta=0.3)
    kinds = np.array(["panel", "exact", "exact_entry"])
    first = np.r_[True, i[1:] != i[:-1]]
    gone = np.isin(s, ["d", "w"]) & ~first
    gone &= np.r_[False, s[1:] != s[:-1]]
    how = np.where(gone, kinds[np.arange(s.size) % 3], "panel")
    for obstype in (None, how):
        plain = PanelMultiState.fit(
            x, s, i, transitions=transitions, obstype=obstype
        )
        assert plain.maximum == "verified"
        assert 0 <= plain.maximum_gap <= 1e-6
        assert _beaten_by(plain, seed) <= plain.maximum_gap + 1e-9
        with_z = PanelMultiStateRegression.fit(
            x, Z, s, i, transitions=transitions, obstype=obstype
        )
        assert with_z.maximum == "verified"
        assert _beaten_by(with_z, seed) <= with_z.maximum_gap + 1e-9
    restored = surpyval.from_dict(with_z.to_dict())
    assert restored.maximum == "verified"
    assert restored.maximum_gap == with_z.maximum_gap
    moved = with_z.with_params(with_z.params * 1.1)
    assert (moved.maximum, moved.maximum_gap) == ("not applicable", None)


def test_periods_are_proven_where_no_move_spans_a_change():
    x, s, i, _ = _visits(4, 60, OUT, [0.4, 0.2], gaps=0.5)
    model = PanelMultiState.fit(x, s, i, transitions=OUT, pci=[1.0])
    assert model.maximum == "verified"
    model = PanelMultiState.fit(x, s, i, transitions=OUT, pci=[0.8])
    assert (model.maximum, model.maximum_gap) == ("not proven", None)


def test_a_move_never_seen_is_proven_to_be_best_at_0():
    x, s, i, _ = _visits(5, 40, OUT[:1], [0.5])
    model = PanelMultiState.fit(x, s, i, transitions=OUT)
    assert model.params[1] == 0
    assert model.maximum == "verified"


def test_a_coefficient_far_out_can_be_the_best_one():
    # Two units a hair apart in the covariate: the search's rule of thumb
    # said "no finite maximum" of coefficients that far out.
    x = np.tile([0.0, 1.0, 2.0], 24)
    i = np.repeat(np.arange(24), 3)
    Z = np.where(i % 12 == 0, 1.0, 0.0) + np.where(i == 0, -1e-3, 0.0)
    s = np.where((x > 0) & (i % 2 == 1), "d", "a")
    s[(i == 0) & (x > 1)] = "d"
    model = PanelMultiStateRegression.fit(
        x, Z[:, None], s, i, transitions=OUT[:1]
    )
    assert model.maximum == "verified"


@pytest.mark.parametrize("seed", [11, 12, 13])
def test_two_states_at_equal_gaps(seed):
    x, s, i, _ = _visits(seed, 30, BACK, [0.6, 0.4], gaps=0.5)
    model = PanelMultiState.fit(x, s, i, transitions=BACK)
    assert model.maximum == "verified"
    a, b = s[:-1][i[1:] == i[:-1]], s[1:][i[1:] == i[:-1]]
    p = np.array([np.mean(b[a == "a"] == "b"), np.mean(b[a == "b"] == "a")])
    total = -np.log(1 - p.sum()) / 0.5
    np.testing.assert_allclose(model.params, total * p / p.sum(), rtol=1e-6)
    assert _constant_rates.has_maximum(model._data)[0] is True
    # Seen at unequal gaps the fit is proven on request, and that there is a
    # maximum is known
    x = x + np.where(x > 0, 0.1 * (i % 2), 0.0)
    model = PanelMultiState.fit(x, s, i, transitions=BACK)
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    assert _constant_rates.has_maximum(model._data)[0] is True
    assert _constant_rates.checked_gap(model) <= 1e-6


def test_two_states_that_say_nothing_of_the_next_visit_are_refused():
    # Of the gaps from each, half end in the other
    s = np.array(["a", "b", "a", "a", "b", "b", "b", "a"])
    i, x = np.repeat([0, 1], 4), np.tile(np.arange(4.0), 2)
    data = dict(x=x, s=s, i=i, transitions=BACK)
    with pytest.raises(NoFiniteMaximumError, match="add to 1"):
        PanelMultiState.fit(**data)
    with fit_anyway():
        model = PanelMultiState.fit(**data)
    assert model.maximum != "verified"
    # ... the likelihood rises along the way to its limit
    lik = model._likelihood()
    share = np.log(np.array([0.5, 0.5]) + [1 / 6, -1 / 6])
    along = [lik.fun(share + far) for far in (0.0, 1.0, 2.0, 3.0)]
    assert np.all(np.diff(along) < 0)


def test_a_state_left_by_every_next_visit_is_refused():
    data = dict(
        x=[0, 1, 0, 2, 0, 1],
        s=["a", "d", "a", "w", "a", "d"],
        i=[0, 0, 1, 1, 2, 2],
        transitions=OUT,
    )
    with pytest.raises(NoFiniteMaximumError, match="'a' had left it"):
        PanelMultiState.fit(**data)
    # (known times are enough for one)
    model = PanelMultiState.fit(**data, obstype=["exact"] * 6)
    assert model.maximum == "verified"


def test_a_covariate_that_leaves_no_maximum_is_refused():
    x, s, i, _ = _visits(21, 40, OUT, [0.4, 0.3])
    group = (i % 4 == 0).astype(float)
    # A move nobody made is best at 0, whatever the covariate
    alive = np.where(s == "w", "a", s)
    model = PanelMultiStateRegression.fit(
        x, group[:, None], alive, i, transitions=OUT
    )
    assert model.maximum == "no finite maximum"  # (of its coefficient)
    # In the group nobody withdraws, and others do
    s = np.where((group == 1) & (s == "w"), "d", s)
    data = dict(x=x, Z=group[:, None], s=s, i=i, transitions=OUT)
    with pytest.raises(NoFiniteMaximumError, match="'a -> w"):
        PanelMultiStateRegression.fit(**data)
    with fit_anyway():
        model = PanelMultiStateRegression.fit(**data)
    assert model.maximum == "no finite maximum"


def test_a_state_no_visit_saw_is_refused():
    data = dict(
        x=[0, 1, 0, 1, 2, 0, 1],
        s=["a", "d", "a", "a", "d", "a", "a"],
        i=[1, 1, 2, 2, 2, 3, 3],
    )
    through = [ILL[0], ILL[2]]
    with pytest.raises(NoFiniteMaximumError, match="in state 'b'"):
        PanelMultiState.fit(**data, transitions=through)
    with fit_anyway():
        model = PanelMultiState.fit(**data, transitions=through)
    lik = model._likelihood()
    along = [lik.fun(np.array([0.0, far])) for far in range(5)]
    assert np.all(np.diff(along) < 0)
    # Where the unit can have gone past it, a rate of 0 into the state does
    # as well as leaving it at once, and there is a maximum
    model = PanelMultiState.fit(**data, transitions=ILL)
    past = PanelMultiState.fit(**data, transitions=[ILL[1]])
    assert model.neg_ll() >= past.neg_ll() - 1e-9


def _unseen(transitions, **data):
    checked = surpyval.multistate.panel._check_panel(
        data["x"],
        data["s"],
        data["i"],
        None,
        data.get("obstype"),
        surpyval.multistate.panel._transition_matrix(transitions),
        None,
        None,
        None,
    )
    return _constant_rates.unseen_state(checked)


def test_what_is_said_of_a_state_no_visit_saw():
    x, i, s = [0, 1, 0, 1], [0, 0, 1, 1], ["a", "d", "a", "a"]
    data = dict(x=x, i=i, s=s)
    chain = [("a", "b"), ("b", "c"), ("c", "d")]
    assert _unseen(ILL, **data) is None
    through = [ILL[0], ILL[2]]
    assert _unseen(through, **data) == "b"
    # The last of a chain is; one left for a state that is itself left, or
    # for that it was entered from, is not known to be left at once
    assert _unseen(chain, **data) == "c"
    assert _unseen(chain, **{**data, "s": ["a", "d", "a", "c"]}) is None
    assert _unseen([*ILL, ("b", "a")], **data) is None
    # ... nor where nobody was seen to have gone through it, or the last
    # move was at a known time
    assert _unseen(through, **{**data, "s": ["a", "a", "a", "a"]}) is None
    timed = ["panel", "exact_entry", "panel", "panel"]
    assert _unseen(through, **data, obstype=timed) is None


def test_the_shares_bound_any_chain():
    rng = np.random.default_rng(31)
    x, s, i, _ = _visits(31, 25, [*ILL, ("b", "a")], [0.5, 0.2, 0.4, 0.3])
    x = np.round(x)
    model = PanelMultiState.fit(
        x + 1e-9 * np.arange(x.size),
        s,
        i,
        transitions=[*ILL, ("b", "a")],
    )
    data = model._data
    ends = data.intervals()
    groups = np.unique(
        np.round(data.x[ends] - data.x[ends - 1]), return_inverse=True
    )[1]
    top, _ = _constant_rates.observed_shares(data, groups)
    lik = model._likelihood()
    for _ in range(50):
        assert -lik.fun(rng.normal(0, 1.5, 4)) <= top + 1e-6


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_parametric_fits_to_visits(clock):
    x, s, i, Z = _visits(41, 50, OUT, [0.4, 0.2], beta=0.3)
    markov = PanelMultiState.fit(x, s, i, transitions=OUT)
    model = ParametricPanelMultiState.fit(
        x, s, i, transitions=OUT, dist=Exponential, clock=clock
    )
    assert model.maximum == "verified"
    assert model.neg_ll() == pytest.approx(markov.neg_ll(), abs=2e-6)
    model = ParametricPanelMultiStateRegression.fit(
        x, Z, s, i, transitions=OUT, model=ExponentialPH, clock=clock
    )
    assert model.maximum == "verified"
    restored = surpyval.from_dict(model.to_dict())
    assert restored.maximum == "verified"
    assert restored.maximum_gap == model.maximum_gap
    # One way out of each state: lives with an unknown end
    one = np.where(s == "a", "a", "d")
    for dist in (Weibull, LogNormal):
        model = ParametricPanelMultiState.fit(
            x, one, i, transitions=OUT[:1], dist=dist, clock=clock
        )
        assert model.maximum == "verified"
    model = ParametricPanelMultiStateRegression.fit(
        x, Z, one, i, transitions=OUT[:1], model=WeibullPH, clock=clock
    )
    assert model.maximum == "verified"
    # ... and two, with a shape each, which are tied together: proven on
    # request
    model = ParametricPanelMultiState.fit(
        x, s, i, transitions=OUT, dist=Weibull, clock=clock
    )
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    assert _constant_rates.checked_gap(model) <= 1e-6


def test_parametric_fits_to_visits_with_no_maximum_are_refused():
    # Without the last unit every one had left 'a' by its next visit
    x = [0, 1, 3, 0, 2, 5, 0, 3, 4, 0, 1, 2]
    s = ["a", "d", "d", "a", "d", "d", "a", "d", "d", "a", "a", "d"]
    data = dict(x=x, s=s, i=np.repeat(range(4), 3), transitions=OUT[:1])
    assert PanelMultiState.fit(**data).maximum == "verified"
    data = {key: v[:9] for key, v in data.items() if key != "transitions"}
    data["transitions"] = OUT[:1]
    for dist in (Exponential, Weibull):
        with pytest.raises(NoFiniteMaximumError):
            ParametricPanelMultiState.fit(**data, dist=dist)


def _spells(seed, n):
    rng = np.random.default_rng(seed)
    t, way = rng.exponential(2, n), rng.random(n) < 0.6
    low = np.floor(t)
    x = np.column_stack([low, low + 1])
    x[::5] = t[::5, None]
    e = np.where(way, "d", "w").astype(object)
    e[::7] = None
    x[::7] = low[::7, None] + 0.5
    return x, e, np.array(["a"] * n), rng.normal(size=(n, 1))


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_moves_between_two_times(clock):
    x, e, state, Z = _spells(51, 70)
    model = ParametricMultiState.fit(
        x, e, state, transitions=OUT, dist=Exponential, clock=clock
    )
    assert model.maximum == "verified"
    gone = np.array([v is not None for v in e])
    whole = surpyval.ParametricCompetingRisks.fit(
        x,
        e,
        c=np.where(gone, np.where(x[:, 0] < x[:, 1], 2, 0), 1),
        dist=Exponential,
    )
    assert model.neg_ll() == pytest.approx(whole.neg_ll(), abs=2e-6)
    model = ParametricMultiStateRegression.fit(
        x, Z, e, state, transitions=OUT, model=ExponentialPH, clock=clock
    )
    assert model.maximum == "verified"
    restored = surpyval.from_dict(model.to_dict())
    assert restored.maximum_gap == model.maximum_gap
    # A shape each ties them
    model = ParametricMultiState.fit(
        x, e, state, transitions=OUT, dist=Weibull, clock=clock
    )
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    assert _constant_rates.checked_gap(model) <= 1e-6


def test_transitions_that_stand_apart_keep_their_proofs():
    # One way out and none on: each is an interval-censored life
    x, e, state, _ = _spells(52, 60)
    e = np.where(e == "w", "d", e)
    model = ParametricMultiState.fit(
        x, e, state, transitions=OUT[:1], dist=Weibull
    )
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    restored = surpyval.from_dict(model.to_dict())
    assert restored.maximum == "verified"
