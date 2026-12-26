"""
Transitions out of one state that can happen at the same instant (#1781's
leftover in ``ParametricMultiState``).

The rule is that of the competing-risks models: at one instant the
discrete hazards out of a state add, ``S(t) = S(t-) (1 - sum h_k)``, and
destination k gets ``S(t-) h_k``. So the same data fitted as competing
risks and as one state with several ways out give the same answers. The
product of the transitions' survivals was used before.
"""

import pickle
from fractions import Fraction

import numpy as np
import pytest

from surpyval import (
    DiscreteWeibull,
    ExactEventTime,
    Geometric,
    Poisson,
    Weibull,
)
from surpyval.multistate import DiscreteTimeMultiState, ParametricMultiState
from surpyval.univariate.competing_risks import ParametricCompetingRisks

T = np.array([0.5, 1.0, 1.5, 2.0, 5.0, 12.0])


def spells(size=400):
    rng = np.random.default_rng(1)
    x = rng.geometric(0.3, size).astype(float)
    e = rng.choice(["a", "b"], size)
    return x, e


def fitted(x, e, dist=Geometric, **kwargs):
    state = np.array(["ok"] * len(x))
    return ParametricMultiState.fit(x=x, e=e, state=state, dist=dist, **kwargs)


@pytest.mark.parametrize("dist", [Geometric, DiscreteWeibull])
def test_one_state_to_many_is_competing_risks(dist):
    x, e = spells()
    states = fitted(x, e, dist)
    causes = ParametricCompetingRisks.fit(x, e, dist=dist)
    np.testing.assert_allclose(
        states.occupancy(T, "ok", from_state="ok"), causes.sf(T), rtol=1e-12
    )
    for k in "ab":
        np.testing.assert_allclose(
            states.occupancy(T, k, from_state="ok"),
            causes.cif(T, k),
            rtol=1e-12,
            atol=1e-15,
        )
        # the expected time in a destination is the time lost to the cause
        np.testing.assert_allclose(
            states.length_of_stay([5.0], k, from_state="ok"),
            causes.rmtl(k, 5.0)["rmtl"],
            rtol=1e-10,
        )
    # the covariance, with the term between the two, and so the errors
    np.testing.assert_allclose(
        states.covariance(), causes.covariance(), rtol=1e-6
    )
    assert states.covariance()[0, 1 if dist is Geometric else 2] != 0
    for model, kwargs in (
        (states, {"from_state": "ok"}),
        (causes, {}),
    ):
        with pytest.raises(ValueError, match="method='bootstrap'"):
            model.cb(2.0, "a", method="lr", **kwargs)


def test_bounds_and_saving():
    x, e = spells(200)
    model = fitted(x, e)
    here = model.occupancy(2.0, "a", from_state="ok")
    for method in ("wald", "bootstrap"):
        kwargs = {"method": method, "from_state": "ok"}
        if method == "bootstrap":
            kwargs.update(n_boot=60, random_state=1)
        lower, upper = np.ravel(model.cb(2.0, "a", **kwargs))
        assert lower < here < upper
    for other in (
        pickle.loads(pickle.dumps(model)),
        ParametricMultiState.from_dict(model.to_dict()),
    ):
        np.testing.assert_allclose(other.covariance(), model.covariance())
        np.testing.assert_array_equal(
            other.occupancy(T, "a", from_state="ok"),
            model.occupancy(T, "a", from_state="ok"),
        )


def test_counts_beside_a_time():
    rng = np.random.default_rng(1)
    a = rng.geometric(0.2, 600).astype(float)
    b = rng.geometric(0.1, 600).astype(float)
    w = np.ceil(rng.weibull(2.0, 600) * 6)
    x = np.minimum(np.minimum(a, b), w)
    e = np.where(a <= np.minimum(b, w), "a", np.where(b <= w, "b", "w"))
    dist = {("ok", "a"): Geometric, ("ok", "b"): Geometric}
    dist[("ok", "w")] = Weibull
    states = fitted(x, e, dist)
    causes = ParametricCompetingRisks.from_fitted(
        {k: states.models[("ok", k)] for k in "abw"}
    )
    t = np.array([0.5, 1.0, 2.5, 4.0, 9.0])
    np.testing.assert_allclose(
        states.occupancy(t, "ok", from_state="ok"), causes.sf(t), rtol=1e-10
    )
    for k in "abw":
        np.testing.assert_allclose(
            states.occupancy(t, k, from_state="ok"),
            causes.cif(t, k),
            rtol=1e-10,
            atol=1e-14,
        )


def test_the_reset_clock_refuses_transitions_on_counts():
    x, e = spells(100)
    model = fitted(x, e, clock="reset")
    with pytest.raises(ValueError, match="Fit with clock='forward'"):
        model.occupancy(2.0, "ok", from_state="ok")
    with pytest.raises(ValueError, match="DiscreteTimeMultiState"):
        model.transition_probabilities(2.0)


def chain_history(size=600):
    """ok -> ill -> dead and ok -> dead, one move a count at most."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(size):
        state, t, tl = "ok", 0, 0
        while state != "dead":
            t += 1
            u = rng.uniform()
            if state == "ok" and u < 0.1:
                rows.append((i, t, tl, state, "ill"))
                state, tl = "ill", t
            elif u < (0.15 if state == "ok" else 0.2):
                rows.append((i, t, tl, state, "dead"))
                state = "dead"
    ids, x, tl_, frm, e = (np.array(v) for v in zip(*rows))
    kw = dict(x=x.astype(float), e=e, state=frm, i=ids, tl=tl_.astype(float))
    return kw, rng.uniform(size=size)[ids]


def with_models(model, models):
    """The model with other transition models, to set them exactly."""
    model.models.update(models)
    model._cache = {}
    return model


def test_a_chain_on_counts_is_the_discrete_time_model():
    kw, z = chain_history()
    model = ParametricMultiState.fit(dist=Geometric, **kw)
    discrete = DiscreteTimeMultiState.fit(Z=z, baseline="constant", **kw)
    hazards = {
        pair: float(np.ravel(discrete.hazard(1.0, [0.0], *pair))[0])
        for pair in model.models
    }
    model = with_models(
        model,
        {p: Geometric.from_params([h]) for p, h in hazards.items()},
    )
    t = np.array([0.0, 1, 2, 3, 7, 20])
    for state in ["ok", "ill", "dead"]:
        np.testing.assert_allclose(
            model.occupancy(t, state, from_state="ok"),
            discrete.occupancy(t, [0.0], state, from_state="ok"),
            rtol=1e-10,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            model.length_of_stay([7.0], state, from_state="ok"),
            discrete.length_of_stay([7.0], [0.0], state, from_state="ok"),
            rtol=1e-10,
        )
    # two moves cannot be made at the first count
    assert model.occupancy(1.0, "dead", from_state="ok") == pytest.approx(
        hazards[("ok", "dead")], rel=1e-12
    )


@pytest.mark.parametrize("first_on_counts", [True, False])
def test_a_mixed_chain_against_a_simulation(first_on_counts):
    """ok -> ill -> dead, one transition on counts and one continuous,
    against paths drawn without the engine."""
    counted = DiscreteWeibull.from_params([0.85, 1.3])
    smooth = Weibull.from_params([6.0, 2.0])
    q, b = counted.params
    alpha, beta = smooth.params
    size = 10**6
    rng = np.random.default_rng(1)
    if first_on_counts:
        # ill at a count, then death by the Weibull hazard from there
        ill = np.ceil(
            (np.log(rng.uniform(size=size)) / np.log(q)) ** (1.0 / b)
        )
        need = rng.exponential(size=size) + (ill / alpha) ** beta
        dead = alpha * need ** (1.0 / beta)
    else:
        # ill at a Weibull time, then death at a later count, each with
        # the discrete hazard of that count
        ill = alpha * rng.exponential(size=size) ** (1.0 / beta)
        passed = np.floor(ill) ** b * -np.log(q)
        need = rng.exponential(size=size) + passed
        dead = np.ceil((need / -np.log(q)) ** (1.0 / b))
    models = (counted, smooth) if first_on_counts else (smooth, counted)
    x, e = spells(50)
    model = ParametricMultiState.fit(
        x=np.concatenate([x, x + 1]),
        e=np.array(["ill"] * 50 + ["dead"] * 50),
        state=np.array(["ok"] * 50 + ["ill"] * 50),
        tl=np.concatenate([0 * x, x]),
        i=np.tile(np.arange(50), 2),
        dist=Weibull,
    )
    model = with_models(
        model, {("ok", "ill"): models[0], ("ill", "dead"): models[1]}
    )
    t = np.array([1.0, 2.5, 4.0, 7.0, 12.0])
    for state, drawn in [
        ("ok", [np.mean(ill > v) for v in t]),
        ("dead", [np.mean(dead <= v) for v in t]),
    ]:
        p = model.occupancy(t, state, from_state="ok")
        five = 5 * np.sqrt(p * (1 - p) / size) + 1e-6
        assert np.all(np.abs(p - drawn) < five), (state, p, drawn)
    stay = np.mean(np.clip(np.minimum(dead, 12.0) - ill, 0.0, None))
    np.testing.assert_allclose(
        model.length_of_stay([12.0], "ill", from_state="ok"), stay, rtol=1e-2
    )


def test_a_mass_at_0_is_in_the_occupancy_from_0():
    rng = np.random.default_rng(1)
    a, b = rng.poisson(3.0, (2, 500)).astype(float)
    x = np.minimum(a, b)
    e = np.where(a <= b, "a", "b")
    states = fitted(x, e, Poisson)
    causes = ParametricCompetingRisks.fit(x, e, dist=Poisson)
    t = np.array([0.0, 0.5, 1.0, 3.0, 7.0])
    np.testing.assert_allclose(
        states.occupancy(t, "ok", from_state="ok"), causes.sf(t), rtol=1e-12
    )
    for k in "ab":
        np.testing.assert_allclose(
            states.occupancy(t, k, from_state="ok"),
            causes.cif(t, k),
            rtol=1e-12,
        )
    assert states.occupancy(0.0, "a", from_state="ok") > 0
    np.testing.assert_allclose(
        states.length_of_stay([3.0], "a", from_state="ok"),
        causes.rmtl("a", 3.0)["rmtl"],
        rtol=1e-10,
    )


def test_bounds_of_a_chain_take_one_move_a_count():
    kw, _ = chain_history(200)
    model = ParametricMultiState.fit(dist=Geometric, **kw)
    h = model.models[("ok", "dead")].params[0]
    # at the first count only the direct move can have been made
    for method in ("wald", "bootstrap"):
        kwargs = {"method": method, "from_state": "ok"}
        if method == "bootstrap":
            kwargs.update(n_boot=60, random_state=1)
        lower, upper = np.ravel(model.cb(1.0, "dead", **kwargs))
        assert lower < h < upper
    # and so its bounds are about those of that transition's own hazard
    wald = np.ravel(model.cb(1.0, "dead", from_state="ok"))
    own = model.models[("ok", "dead")].cb(1.0, on="ff")
    np.testing.assert_allclose(wald, np.ravel(own), rtol=0.05)


def test_too_many_counts_are_refused(monkeypatch):
    from surpyval.multistate import _jumps

    monkeypatch.setattr(_jumps, "MOST_COUNTS", 64)
    x, e = spells(100)
    with pytest.raises(ValueError, match="coarser unit"):
        fitted(x, e).occupancy(1000.0, "ok", from_state="ok")


def test_an_exact_time_and_a_mass_at_0_are_competing_risks():
    x, e = spells(50)
    model = fitted(x, e, Weibull)
    models = {
        "a": ExactEventTime.from_params([2.0]),
        "b": Weibull.from_params([5.0, 2.0], f0=0.2),
    }
    model = with_models(model, {("ok", k): m for k, m in models.items()})
    causes = ParametricCompetingRisks.from_fitted(models)
    t = np.array([0.0, 1.0, 2.0, 3.0, 8.0])
    np.testing.assert_allclose(
        model.occupancy(t, "ok", from_state="ok"), causes.sf(t), rtol=1e-8
    )
    for k in "ab":
        np.testing.assert_allclose(
            model.occupancy(t, k, from_state="ok"),
            causes.cif(t, k),
            rtol=1e-8,
        )


def exact_chain(states, hazards, times):
    """The product of ``I + dA`` at each count, in fractions: every
    transition has the same discrete hazard at each count."""
    k = len(states)
    step = [[Fraction(int(a == b)) for b in range(k)] for a in range(k)]
    for (frm, to), p in hazards.items():
        a, b = states.index(frm), states.index(to)
        step[a][b] += Fraction(p)
        step[a][a] -= Fraction(p)
    row = [Fraction(int(a == 0)) for a in range(k)]
    found = {}
    for t in range(max(times) + 1):
        if t:
            row = [
                sum(row[a] * step[a][b] for a in range(k)) for b in range(k)
            ]
        if t in times:
            found[t] = [float(v) for v in row]
    return np.array([found[t] for t in times])


@pytest.mark.parametrize(
    "hazards, times",
    [
        # a chain: nothing can reach d at the first count
        ({("h", "i"): "0.355", ("i", "d"): "0.23"}, [1, 2, 5, 12]),
        # illness and death, with a way back
        (
            {
                ("h", "i"): "0.34",
                ("h", "d"): "0.25",
                ("i", "d"): "0.2",
                ("i", "h"): "0.15",
            },
            [1, 2, 3, 10],
        ),
        # units that reach i long after one that started there would be
        # gone meet the same hazards there
        (
            {
                ("h", "i"): "0.00428",
                ("i", "d"): "0.358",
                ("i", "r"): "0.256",
            },
            [10, 200, 1000],
        ),
    ],
)
def test_chains_on_counts_against_exact_fractions(hazards, times):
    states = list(dict.fromkeys(s for pair in hazards for s in pair))
    states.sort(key="hidr".index)
    # (a fit of anything with these transitions, then the hazards as given)
    frm = [pair[0] for pair in hazards] * 5
    to = [pair[1] for pair in hazards] * 5
    x = [2.0 + j % 5 for j in range(len(frm))]
    model = ParametricMultiState.fit(x=x, e=to, state=frm, dist=Geometric)
    model = with_models(
        model,
        {p: Geometric.from_params([float(v)]) for p, v in hazards.items()},
    )
    expected = exact_chain(states, hazards, times)
    for b, state in enumerate(states):
        np.testing.assert_allclose(
            model.occupancy(times, state, from_state="h"),
            expected[:, b],
            rtol=1e-11,
            atol=1e-15,
        )


def test_the_count_0_is_in_for_units_with_no_entry_and_for_them_only():
    rng = np.random.default_rng(1)
    a, b = rng.poisson(1.0, (2, 400)).astype(float)
    x = np.minimum(a, b)
    e = np.where(a <= b, "a", "b")
    model = fitted(x, e, Poisson)
    causes = ParametricCompetingRisks.fit(x, e, dist=Poisson)
    np.testing.assert_allclose(
        model.occupancy(0.0, "ok", from_state="ok"), causes.sf(0.0)
    )
    # a given s is a unit there at s, the moves at s done
    assert model.occupancy(0.0, "ok", s=0, from_state="ok") == 1.0
    np.testing.assert_allclose(
        model.occupancy(1.0, "ok", s=0, from_state="ok"),
        causes.sf(1.0) / causes.sf(0.0),
    )
    # units entered at 0 are seen only after it, and the fit is of that
    later = x > 0
    entered = fitted(x[later], e[later], Poisson, tl=np.zeros(later.sum()))
    assert entered.occupancy(0.0, "ok", from_state="ok") == 1.0
    hazards = [float(m.hf(1.0)) for m in entered.models.values()]
    np.testing.assert_allclose(
        entered.occupancy(1.0, "ok", from_state="ok"), 1 - sum(hazards)
    )
    other = ParametricMultiState.from_dict(model.to_dict())
    assert other.occupancy(0.0, "ok", from_state="ok") < 1.0
