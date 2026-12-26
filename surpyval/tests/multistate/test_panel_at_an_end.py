"""A panel model whose best rate or probability is 0, or 1: the maximum is at
the end of the range, which these parameters can take, and the fit says that
and not that there is none.

The reference is this file's own likelihood, a forward recursion over each
unit's visits in the rates and probabilities themselves, so that 0 is an
ordinary value of them."""

import pickle
import warnings

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.multistate import PanelMultiState

STATES = ["ok", "worn", "failed"]
MOVES = [("ok", "worn"), ("worn", "failed")]
PAIRS = [("ok", "worn"), ("worn", "ok")]
CRIT = chi2.ppf(0.95, 1)


def _visits(seed, units=30):
    """Visits a unit apart of a model with no misreadings, each unit's first
    in ``ok``."""
    rng = np.random.default_rng([64, seed])
    Q = np.array([[-0.3, 0.3, 0.0], [0.0, -0.25, 0.25], [0.0, 0.0, 0.0]])
    P = expm(Q)
    x, s, i = [], [], []
    for unit in range(units):
        state = 0
        for t in range(6):
            x.append(float(t)), s.append(state), i.append(unit)
            if state == 2:
                break
            state = int(rng.choice(3, p=P[state]))
    return np.array(x), np.array(s), np.array(i)


def _nll(p, s, i):
    """Minus the log-likelihood at ``p``: the two rates, the two
    probabilities of a wrong reading and, if it is not 0, that of a start in
    "worn"."""
    a, b, e, f, worn = [*p, 0.0][:5]
    P = expm(np.array([[-a, a, 0.0], [0.0, -b, b], [0.0, 0.0, 0.0]]))
    read = np.array([[1 - e, e, 0.0], [f, 1 - f, 0.0], [0.0, 0.0, 1.0]])
    total = 0.0
    for unit in np.unique(i):
        seen = s[i == unit]
        at = np.array([1.0 - worn, worn, 0.0]) * read[:, seen[0]]
        for k in seen[1:]:
            at = (at @ P) * read[:, k]
        total -= np.log(at.sum())
    return total


def _least(s, i, held, size=4):
    """The least of :func:`_nll` in ``size`` parameters with the one
    ``held[0]`` at ``held[1]``, from three starts."""
    k, v = held
    free = [j for j in range(size) if j != k]

    def f(y):
        p = np.empty(size)
        p[free], p[k] = y, v
        return _nll(p, s, i)

    room = [(1e-6, 5.0)] * 2 + [(0.0, 0.49)] * 3
    starts = [
        [0.3, 0.3, 0.0, 0.0, 0.0],
        [0.2, 0.4, 0.1, 0.1, 0.1],
        [0.4, 0.1, 0.0, 0.2, 0.3],
    ]
    return min(
        minimize(
            f,
            np.array(start)[free],
            method="L-BFGS-B",
            bounds=[room[j] for j in free],
            options={"ftol": 1e-14, "gtol": 1e-8},
        ).fun
        for start in starts
    )


def _fit(x, s, i, match="end", **kwargs):
    with pytest.warns(UserWarning, match=match) as caught:
        model = PanelMultiState.fit(
            x, np.array(STATES)[s], i, transitions=MOVES, **kwargs
        )
    assert len(caught) == 1
    return model


@pytest.fixture(scope="module")
def pair():
    """A fit whose two probabilities of a wrong reading are both 0, the
    visits, and the fit without them."""
    x, s, i = _visits(1)
    model = _fit(x, s, i, misclassification=PAIRS)
    without = PanelMultiState.fit(x, np.array(STATES)[s], i, transitions=MOVES)
    return model, (s, i), without


def test_the_maximum_is_at_the_end(pair):
    model, (s, i), without = pair
    assert model.maximum == "not proven"
    assert model.params[2:].tolist() == [0.0, 0.0]
    assert model.params[:2] == pytest.approx(without.params, rel=1e-6)
    assert model.neg_ll() == pytest.approx(_nll(model.params, s, i))
    # nothing nearby or further off is likelier
    best = min(_least(s, i, (k, 0.0)) for k in (2, 3))
    assert best > model.neg_ll() - 1e-7
    for k in (2, 3):
        assert _least(s, i, (k, 1e-3)) > model.neg_ll() + 1e-3


def test_the_wald_bounds_take_it_as_known(pair):
    model, _, without = pair
    se = model.standard_errors()
    assert np.isnan(se[2:]).all()
    assert se[:2] == pytest.approx(without.standard_errors(), rel=1e-5)
    for name in without.parameter_names:
        assert model.param_cb(name) == pytest.approx(
            without.param_cb(name), rel=1e-5
        )
    with pytest.warns(RuntimeWarning, match="method='lr'") as caught:
        bound = model.param_cb(model.parameter_names[2])
    assert len(caught) == 1 and np.isnan(bound).all()
    # a function of the rates too
    got, want = model.cb(2.0, "failed"), without.cb(2.0, "failed")
    assert np.ravel(got) == pytest.approx(np.ravel(want), rel=1e-5)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_the_likelihood_ratio_bound_starts_at_the_end(pair, k):
    model, (s, i), _ = pair
    least = _nll(model.params, s, i)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = model.param_cb(model.parameter_names[k], method="lr")
    for value in (low, high):
        if value == 0.0:
            assert k >= 2
            continue
        deviance = 2 * (_least(s, i, (k, value)) - least)
        assert deviance == pytest.approx(CRIT, abs=2e-4)
    assert high > model.params[k]


def test_it_is_said_and_kept(pair):
    model, _, _ = pair
    name = model.parameter_names[2]
    for m in (
        sp.from_dict(model.to_dict()),
        pickle.loads(pickle.dumps(model)),
    ):
        assert m.maximum == "not proven"
        assert (
            m._at_edge
            == model._at_edge
            == {n: 0.0 for n in model.parameter_names[2:]}
        )
        assert f"{name} = 0" in repr(m) and "end of their range" in repr(m)
        assert np.isnan(m.standard_errors()[2:]).all()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = m.param_cb(name, method="lr")
        assert got == pytest.approx(model.param_cb(name, method="lr"))


def test_a_start_no_unit_was_seen_in():
    x, s, i = _visits(1)
    model = _fit(
        x,
        s,
        i,
        misclassification=PAIRS,
        initial_probabilities="estimate",
    )
    assert model.maximum == "not proven"
    assert model.parameter_names[-1] == "worn: initial probability"
    assert model.params[-1] == 0.0
    assert model.initial_probabilities.tolist() == [1.0, 0.0, 0.0]
    low, high = model.param_cb("worn: initial probability", method="lr")
    assert low == 0.0
    deviance = 2 * (_least(s, i, (4, high), 5) - _nll(model.params, s, i))
    assert deviance == pytest.approx(CRIT, abs=2e-4)


def test_an_intensity_at_0_and_its_exact_bound():
    # Ten units seen in "ok" twice, a unit apart, and none that moved: the
    # deviance of the rate q is 2 * 10 * q.
    x = np.tile([0.0, 1.0], 12)
    s = np.array([0, 0] * 10 + [1, 2] + [1, 1])
    i = np.repeat(np.arange(12), 2)
    model = _fit(x, s, i, match="'ok -> worn: intensity' is 0")
    assert model.params[0] == 0.0
    low, high = model.param_cb("ok -> worn: intensity", method="lr")
    assert low == 0.0
    assert high == pytest.approx(CRIT / 20, rel=1e-6)


def test_what_is_0_or_1_because_of_it():
    # (the visits of the test above: no unit leaves "ok", so that at any age
    # it is there with a probability of 1, exp(-q t) at the rate q, and its
    # stay has no end)
    x = np.tile([0.0, 1.0], 12)
    s = np.array([0, 0] * 10 + [1, 2] + [1, 1])
    i = np.repeat(np.arange(12), 2)
    model = _fit(x, s, i)
    rate = CRIT / 20
    ages = np.array([1.0, 3.0])
    for state, value in (("ok", 1.0), ("failed", 0.0)):
        at = dict(state=state, from_state="ok")
        assert model.occupancy(ages, **at).tolist() == [value, value]
        with pytest.warns(RuntimeWarning, match="ok -> worn") as caught:
            wald = model.cb(np.r_[0.0, ages], **at)
        assert len(caught) == 1 and "method='lr'" in str(caught[0].message)
        assert "at 2 of the 3 times" in str(caught[0].message)
        # (at the start it is where it is)
        assert wald[0].tolist() == [value, value]
        assert np.isnan(wald[1:]).all()
        with pytest.warns(RuntimeWarning, match="may stop short") as caught:
            found = model.cb(ages, **at, method="lr")
        assert len(caught) == 1
        if value:
            want = np.column_stack([np.exp(-rate * ages), [1.0, 1.0]])
            assert found == pytest.approx(want, rel=1e-6)
        else:
            assert found[:, 0].tolist() == [0.0, 0.0]
            assert np.all((0 < found[:, 1]) & (found[:, 1] < 1))
    assert model.mean_sojourn("ok") == np.inf
    with pytest.warns(RuntimeWarning, match="the stay has no end") as caught:
        assert np.isnan(model.sojourn_cb("ok")).all()
    assert len(caught) == 1
    with pytest.warns(RuntimeWarning, match="may stop short"):
        low, high = model.sojourn_cb("ok", method="lr")
    assert low == pytest.approx(1 / rate, rel=1e-6) and high == np.inf


def test_the_furthest_chance_of_a_move_no_one_made():
    # The likeliest failure by 3 units on from "ok" that the visits do not
    # reject, by this file's likelihood: the two rates at a time.
    x = np.tile([0.0, 1.0], 14)
    s = np.array([0, 0] * 10 + [1, 2] * 2 + [1, 1] * 2)
    i = np.repeat(np.arange(14), 2)
    model = _fit(x, s, i)
    with pytest.warns(RuntimeWarning, match="may stop short"):
        got = model.cb(
            3.0, "failed", from_state="ok", method="lr", bound="upper"
        )
    # (10 q for no move in ten gaps, and two of four in the other's)
    b = np.linspace(0.05, 5.0, 200_001)
    gone = -np.expm1(-b)
    other = -2 * np.log(gone) + 2 * b - 4 * np.log(2)
    level = chi2.ppf(0.9, 1) / 2
    a = (level - other) / 10
    keep = a > 0
    a, b = a[keep], b[keep]
    chance = 1 - (b * np.exp(-3 * a) - a * np.exp(-3 * b)) / (b - a)
    assert np.ravel(got)[0] == pytest.approx(np.max(chance), rel=1e-6)


def _at_1(name, x, s, i, **kwargs):
    """The fit whose parameter ``name`` is 1, and the checks of it."""
    model = _fit(x, s, i, match=f"{name}' is 1, the end", **kwargs)
    assert model.maximum == "not proven"
    assert model._at_edge == {name: 1.0}
    assert model.params[model.parameter_names.index(name)] == 1.0
    with pytest.warns(RuntimeWarning, match="method='lr'"):
        assert np.isnan(model.param_cb(name)).all()
    return model


def test_a_state_that_is_always_read_as_another():
    # No visit reads "worn": it is always read as "ok".
    x, s, i = _visits(1, units=200)
    s = np.where(s == 1, 0, s)
    name = "worn recorded as ok: probability"
    model = _at_1(name, x, s, i, misclassification=[("worn", "ok")])

    def least(f):
        return min(
            minimize(
                lambda q: _nll([q[0], q[1], 0.0, f], s, i),
                start,
                method="L-BFGS-B",
                bounds=[(1e-6, 20.0)] * 2,
                options={"ftol": 1e-14, "gtol": 1e-8},
            ).fun
            for start in ([0.3, 0.3], [0.1, 1.0], [1.0, 0.1])
        )

    assert least(1.0) == pytest.approx(model.neg_ll(), abs=1e-6)
    low, high = model.param_cb(name, method="lr")
    assert high == 1.0
    assert 2 * (least(low) - model.neg_ll()) == pytest.approx(CRIT, abs=2e-4)


def test_every_unit_starts_in_the_second_state():
    # (they recover, so that the visits tell of "ok" as well. It was
    # "unverified": the slope off the end had lost its last digits to 1 - p.)
    rng = np.random.default_rng([64, 2])
    Q = np.array([[-0.3, 0.3, 0.0], [0.4, -0.6, 0.2], [0.0, 0.0, 0.0]])
    P = expm(Q)
    x, s, i = [], [], []
    for unit in range(60):
        state = 1
        for t in range(6):
            x.append(float(t)), s.append(state), i.append(unit)
            if state == 2:
                break
            state = int(rng.choice(3, p=P[state]))
    label = np.array(STATES)[s]
    given = dict(
        transitions=[*MOVES, ("worn", "ok")],
        misclassification={("ok", "worn"): 0.05},
    )
    with pytest.warns(UserWarning, match="is 1, the end") as said:
        model = PanelMultiState.fit(
            x, label, i, initial_probabilities="estimate", **given
        )
    assert len(said) == 1 and model.maximum == "not proven"
    assert model._at_edge == {"worn: initial probability": 1.0}
    # the fit that is told so
    told = PanelMultiState.fit(
        x, label, i, initial_probabilities=[0.0, 1.0, 0.0], **given
    )
    assert model.params[:3] == pytest.approx(told.params, rel=1e-6)
    assert model.neg_ll() == pytest.approx(told.neg_ll(), abs=1e-9)
    low, high = model.param_cb("worn: initial probability", method="lr")
    assert 0 < low < 1 and high == 1.0


@pytest.mark.parametrize("far", [5.0, 40.0, 100.0])
def test_a_derivative_keeps_its_digits_beside_1(far):
    # p = 1 / (1 + exp(-far) + exp(-far - 1)) by its own logit: p (1 - p),
    # with 1 - p from the others
    others = np.exp(-far) * (1 + np.exp(-1.0))
    p = 1.0 / (1.0 + others)
    want = p * p * others
    hidden = PanelMultiState.fit(
        [0.0, 1.0, 2.0] * 3,
        ["a", "b", "c", "a", "a", "b", "b", "c", "c"],
        np.repeat([1, 2, 3], 3),
        transitions=[("a", "b"), ("b", "c")],
        misclassification={("a", "b"): 0.1},
    )._hidden
    hidden.n_e = 2
    hidden.pairs, hidden.held = [(0, 1), (0, 2)], np.full(2, np.nan)
    hidden._rows = [(0, [], [0, 1], np.array([0, 1]))]
    _, dE = hidden.emission(np.array([far, -1.0]))
    assert dE[0, 0, 1] == pytest.approx(want, rel=1e-12, abs=0)
    hidden.n_pi, hidden.initial_free = 2, np.array([0, 1, 2])
    _, dpi = hidden.initial(np.array([far, -1.0]))
    assert dpi[0, 1] == pytest.approx(want, rel=1e-12, abs=0)
