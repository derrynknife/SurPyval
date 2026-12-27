"""Additive hazards transitions fitted to moves known only to lie between two
times.

An additive hazard ``h_0(t) + beta'Z`` can be negative. A single model keeps
it from that where a life was seen, and where a life's own window opens or
closes only the cumulative hazard. The joint fit of several transitions asked
for a hazard above 0 at every node inside every interval: with intervals from
0 and a protective covariate its starting fits had none, and it gave them back
with a log-likelihood of -1e300 and five to seven warnings.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

import surpyval as sp
from surpyval.multistate import ParametricMultiStateRegression as Model
from surpyval.multistate import TransitionMatrix
from surpyval.multistate import _support as support
from surpyval.multistate._data import check_spells
from surpyval.multistate._interval import IntervalLikelihood
from surpyval.multistate.parametric import _lows
from surpyval.tests._helpers import quietly

mp = pytest.importorskip("mpmath")


def _weibull_ah(alpha, beta, gamma):
    """A WeibullAH of these parameters, whatever it was fitted to."""
    rng = np.random.default_rng(1)
    x, Z = 10 * rng.weibull(2, 30), rng.random((30, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z)
    return model.with_params([alpha, beta, gamma])


def _likelihood(tm, x, Z, e, state, clock="forward", tl=None, i=None):
    data = check_spells(
        x, e, state, tl=tl, i=i, transitions=tm, intervals=True
    )
    hazard = Model._row_hazard(np.asarray(Z, dtype=float), True)
    fitters = [sp.WeibullAH] * data.tm.n_transitions
    return IntervalLikelihood(data, clock, hazard, _lows(fitters))


class _Law:
    """The same hazards in mpmath."""

    def __init__(self, *params):
        self.a, self.b, self.g = (mp.mpf(p) for p in params)

    def h(self, t, z):
        t = mp.mpf(t)
        return self.b / self.a * (t / self.a) ** (self.b - 1) + self.g * z

    def H(self, t, z):
        t = mp.mpf(t)
        return (t / self.a) ** self.b + self.g * z * t


def _between(f, low, high, *cuts):
    return mp.quad(f, [low, *[c for c in cuts if low < c < high], high])


# -- the likelihood ---------------------------------------------------------


@pytest.mark.parametrize(
    "f, g",
    [
        # Both hazards negative at first
        ((15.5, 1.57, -0.0354), (27.0, 1.35, -0.0153)),
        # A steep one: h_f changes sign at 5.6 and goes up by its 7th power
        ((10.0, 8.0, -0.014), (30.0, 1.4, 0.01)),
        ((10.0, 8.0, -0.014), (12.0, 9.0, -0.004)),
    ],
)
def test_the_chance_of_a_move_is_its_integral(f, g):
    """The sum of terms of both signs against 30 digits, one interval at a
    time."""
    tm = TransitionMatrix([("a", "f"), ("a", "g")])
    models = [_weibull_ah(*f), _weibull_ah(*g)]
    laws = [_Law(*f), _Law(*g)]
    seen = 0
    for low, high in ((0, 6), (0, 8), (0, 11), (6, 9), (7, 12)):
        for to in (0, 1):
            lik = _likelihood(tm, [[low, high]], [[1.0]], ["fg"[to]], ["a"])
            value = lik.neg_ll(models)
            with mp.workdps(30):

                def moves(t, to=to):
                    left = mp.exp(-laws[0].H(t, 1) - laws[1].H(t, 1))
                    return left * laws[to].h(t, 1)

                chance = _between(moves, low, high, 3, 5, 7, 9)
                may_be = all(
                    law.h(low, 1) >= 0 for law in laws if low > 0
                ) and all(
                    laws[0].H(t, 1) + laws[1].H(t, 1) >= 0 for t in (low, high)
                )
                may_be = may_be and laws[to].h(high, 1) >= 0
                if may_be and chance > 0:
                    assert_allclose(value, float(-mp.log(chance)), rtol=1e-9)
                    seen += 1
                else:
                    assert value == np.inf
    assert seen >= 3


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_two_moves_in_a_row_are_a_double_integral(clock):
    """From a to b in (0, 8] and on to c in (8, 13], each at an unknown time,
    with hazards negative early in each: the later stay is integrated over
    the time of the first move."""
    tm = TransitionMatrix([("a", "b"), ("a", "c"), ("b", "c")])
    params = [(11.0, 3.0, -0.02), (40.0, 1.5, -0.004), (9.0, 2.5, -0.03)]
    models = [_weibull_ah(*p) for p in params]
    lik = _likelihood(
        tm,
        [[0, 8], [8, 13]],
        [[1.0], [1.0]],
        ["b", "c"],
        ["a", "b"],
        clock,
        tl=[-np.inf, 8],
        i=[1, 1],
    )
    ab, ac, bc = (_Law(*p) for p in params)
    forward = clock == "forward"

    def into_b(u):
        return mp.exp(-ab.H(u, 1) - ac.H(u, 1)) * ab.h(u, 1)

    def out_of_b(u):
        # (seen in b at 8, and in c at 13: a difference of two chances)
        since = 0 if forward else u
        start = bc.H(u, 1) if forward else 0
        return mp.exp(start - bc.H(8 - since, 1)) - mp.exp(
            start - bc.H(13 - since, 1)
        )

    with mp.workdps(20):
        chance = _between(lambda u: into_b(u) * out_of_b(u), 0, 8, 2, 4, 6)
        assert_allclose(lik.neg_ll(models), float(-mp.log(chance)), rtol=1e-9)
        # The hazards are negative in it
        assert ab.h(1, 1) < 0 and bc.h(1, 1) < 0


def test_one_way_out_is_the_single_model():
    """At any parameters, inside the support and out of it."""
    x = [[0, 6], [0, 6], [6, 12], [6, 12], [12, 18], [24, 30], [9, 9], [0, 3]]
    Z = np.array([1, 0, 1, 1, 0, 1, 1, 1.0])[:, None]
    lik = _likelihood(
        TransitionMatrix([("a", "f")]), x, Z, ["f"] * 8, ["a"] * 8
    )
    c = [2, 2, 2, 2, 2, 2, 0, 2]
    single = quietly(sp.WeibullAH.fit, x, Z, c=c)
    defined = []
    for alpha in (8.0, 12.0, 20.0):
        for shape in (0.8, 1.5, 3.0):
            for beta in (-0.1, -0.03, 0.02):
                theta = [alpha, shape, beta]
                ours = lik.neg_ll([_weibull_ah(*theta)])
                with np.errstate(all="ignore"):
                    theirs = float(sp.WeibullAH.neg_ll(single.data, *theta))
                defined.append(np.isfinite(theirs))
                if defined[-1]:
                    assert_allclose(ours, theirs, rtol=1e-12)
                else:
                    assert ours == np.inf
    assert 5 < sum(defined) < 27


def test_a_hazard_is_kept_from_below_0_where_a_unit_was_seen():
    """At every inspection each hazard out of the state, at the end of an
    interval that of the move made, and where the window opens or closes the
    cumulative hazard alone."""
    tm = TransitionMatrix([("a", "f"), ("a", "g")])
    # h_f = 2 t / 100 - 0.06 z: negative until 3, its integral until 6
    f, g = _weibull_ah(10.0, 2.0, -0.06), _weibull_ah(50.0, 1.0, 0.0)

    def defined(x, to, clock="forward", tl=None):
        lik = _likelihood(tm, [x], [[1.0]], [to], ["a"], clock, tl)
        return np.isfinite(lik.neg_ll([f, g]))

    # H_g = t / 50, so the chance of staying is above 1 until 4
    assert defined([0, 7], "f") and defined([0, 7], "g")
    assert defined([0, 4.5], "g") and not defined([0, 3.5], "g")
    # (the chance of a move to f by 5 is an integral below 0)
    assert not defined([0, 5], "f")
    # Seen in the state at 2, or to move at 2 or before
    assert not defined([2, 9], "g") and not defined([2, 9], "f")
    assert not defined([0, 2], "f")
    # The unit's window opens at 5: before it nothing was seen
    assert defined([5, 9], "g", tl=[5.0]) and defined([5, 9], "g")
    # (at 3.5 the hazard is above 0 and the cumulative one below)
    assert not defined([3.5, 9], "g", tl=[3.5])
    # On the reset clock a time is one since the entry
    assert not defined([12, 19], "g", "reset", tl=[10.0])
    assert defined([10, 15], "g", "reset", tl=[10.0])


# -- the fit ------------------------------------------------------------------


def _inspected(left_out=False):
    """120 units, seen every 6 of time from 0, with a covariate that delays
    both of their moves."""
    rng = np.random.default_rng(20261225)
    z = np.repeat([0.0, 1.0], 60)
    t = np.where(z == 0, 12.0, 20.0) * rng.weibull(2, 120)
    to = np.where(np.random.default_rng(5).random(120) < 0.7, "f", "g")
    low = np.floor(t / 6) * 6
    kept = low > 0 if left_out else np.ones(120, dtype=bool)
    x = np.column_stack([low, low + 6])
    return x[kept], z[kept][:, None], to.astype(object)[kept]


def _fit(x, Z, to, model=sp.WeibullAH, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = Model.fit(x, Z, to, ["a"] * len(x), model=model, **kwargs)
    return fit, [str(w.message) for w in caught]


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(60)


def _own_neg_ll(x, Z, to, params):
    """The negative log-likelihood by Gauss-Legendre on ``t = u^2``."""
    (a1, b1, g1), (a2, b2, g2) = np.reshape(params, (2, 3))
    u = (_NODES + 1) / 2
    low, high, z = x[:, :1], x[:, 1:], Z
    t = low + (high - low) * u**2
    weight = (high - low) * 2 * u * _WEIGHTS / 2
    H = (t / a1) ** b1 + (t / a2) ** b2 + (g1 + g2) * z * t
    h_f = b1 / a1 * (t / a1) ** (b1 - 1) + g1 * z
    h_g = b2 / a2 * (t / a2) ** (b2 - 1) + g2 * z
    h = np.where((to == "f")[:, None], h_f, h_g)
    return -np.sum(np.log(np.sum(weight * np.exp(-H) * h, axis=1)))


@pytest.fixture(scope="module")
def protective():
    data = _inspected()
    return (*data, *_fit(*data))


def test_a_protective_covariate_with_intervals_from_0(protective):
    """The fit was the start's, at -1e300. A search of another kind, SLSQP on
    this likelihood from 12 starts, found 263.8950 at these parameters."""
    x, Z, to, model, _ = protective
    f, g = (m.params for m in model.models.values())
    assert_allclose(f, [15.524, 1.567, -0.03539], rtol=1e-3)
    assert_allclose(g, [27.025, 1.346, -0.01527], rtol=1e-3)
    best = model.neg_ll()
    params = np.concatenate([f, g])
    assert_allclose(best, _own_neg_ll(x, Z, to, params), rtol=1e-8)
    assert model.maximum == "not proven"
    # No step of a tenth of a standard error is better
    for j, se in enumerate(model.standard_errors()):
        for way in (-0.1, 0.1):
            near = params.copy()
            near[j] += way * se
            assert _own_neg_ll(x, Z, to, near) > best


def test_one_warning_says_where_it_is_no_distribution(protective):
    *_, model, said = protective
    assert len(said) == 1
    for part in (
        "'a -> f' and 'a -> g' are negative for 60 of the 120 spells",
        "(up to t = 4.271 at the latest)",
        "by a factor of 1.032 at most",
        "proportional hazards model (WeibullPH)",
    ):
        assert part in said[0]
    # The chance of staying is 1 again at 4.29 (the last of 65 times looked
    # at before it is 4.27), and 1.0315 at most
    f, g = (_Law(*m.params) for m in model.models.values())
    stay = [float(mp.exp(-f.H(t, 1) - g.H(t, 1))) for t in (4.27, 4.30)]
    assert stay[0] > 1 > stay[1]


@pytest.mark.parametrize("name", ["WeibullAH", "GammaAH", "ExponentialAH"])
def test_a_covariate_that_raises_the_hazards_mirrors_it(name):
    """``z`` and ``1 - z`` are one model where neither fit is held by the
    support: an Exponential's. (The others' differ, as -z may not take from a
    baseline what is not there.)"""
    x, Z, to = _inspected()
    one, _ = _fit(x, Z, to, getattr(sp, name))
    two, said = _fit(x, 1 - Z, to, getattr(sp, name))
    assert not said and two.maximum == "not proven"
    gammas = [
        [m.params[-1] for m in fit.models.values()] for fit in (one, two)
    ]
    assert max(gammas[0]) < 0 < min(gammas[1])
    if name == "ExponentialAH":
        assert_allclose(gammas[0], np.negative(gammas[1]), rtol=1e-4)
        assert_allclose(one.neg_ll(), two.neg_ll(), rtol=1e-10)


def test_an_additive_hazard_does_not_depend_on_the_unit_of_time():
    """A coefficient is a rate, searched as if of size 1 whatever the unit
    of time: in thousandths of it the fit was "unverified", after 16 s and
    without standard errors."""
    rng = np.random.default_rng(3)
    z = rng.uniform(0.2, 1.5, 80)
    t = rng.exponential(1 / (0.1 + 0.08 * z))
    to = np.where(rng.random(80) < 0.5, "f", "g").astype(object)
    x = np.column_stack([np.where(z < 0.5, 0.85 * t, t), t])
    fits = [_fit(u * x, z[:, None], to, sp.ExponentialAH) for u in (1, 1e3)]
    (one, said), (two, said_two) = fits
    assert said == said_two == []
    assert one.maximum == two.maximum == "not proven"
    for key, m in one.models.items():
        assert_allclose(two.models[key].params, m.params / 1e3, rtol=1e-5)
    assert_allclose(
        two.standard_errors(), one.standard_errors() / 1e3, rtol=1e-4
    )


def test_a_fit_on_the_edge_of_its_support_says_so():
    """Without the units that had moved by 6 every unit was seen at 6, where
    the chance of having stayed is 1 at most: the fit ends there. The start
    was so near that the search from it did not move (220.02), and it was
    called verified."""
    x, Z, to = _inspected(left_out=True)
    model, said = _fit(x, Z, to)
    assert model.maximum == "unverified"
    assert len(said) == 2 and "ended on the boundary" in said[0]
    assert "'a -> f' and 'a -> g'" in said[0]
    params = np.concatenate([m.params for m in model.models.values()])
    assert_allclose(model.neg_ll(), 217.93698, atol=1e-4)
    assert_allclose(model.neg_ll(), _own_neg_ll(x, Z, to, params), rtol=1e-8)
    f, g = (_Law(*m.params) for m in model.models.values())
    assert 0 <= f.H(6, 1) + g.H(6, 1) < 1e-8
    assert np.all(np.isfinite(model.standard_errors()))


@pytest.mark.parametrize("model", [sp.WeibullAH, sp.GammaAH])
def test_the_three_ways_to_say_moved_by_6(model):
    """The interval from 0, a left-censored move, and either with the entry
    at 0 written out."""
    x, Z, to = _inspected()
    left = np.where(x == 0, -np.inf, x)
    fits = [
        _fit(x, Z, to, model)[0],
        _fit(left, Z, to, model)[0],
        _fit(x, Z, to, model, tl=np.zeros(len(x)))[0],
        _fit(left, Z, to, model, tl=np.zeros(len(x)))[0],
    ]
    for fit in fits[1:]:
        assert fit.maximum == fits[0].maximum
        assert_allclose(fit.neg_ll(), fits[0].neg_ll(), rtol=1e-12)
        assert_allclose(fit.params, fits[0].params, rtol=1e-6)


def test_no_log_likelihood_of_minus_1e300_is_given_back(monkeypatch):
    """Where nothing is found at which the likelihood is defined the fit is
    refused, with what to do."""
    monkeypatch.setattr(
        IntervalLikelihood, "neg_ll", lambda self, models, inside=True: np.inf
    )
    x, Z, to = _inspected()
    for model, match in (
        (
            sp.WeibullAH,
            "Fit 'a -> f' and 'a -> g' with a proportional hazards",
        ),
        (sp.WeibullPH, "Use a simpler distribution"),
    ):
        with pytest.raises(ValueError, match="no parameters at which") as said:
            _fit(x, Z, to, model)
        assert match in str(said.value)


def test_the_start_is_moved_towards_no_effect():
    """To the first at which the likelihood is defined; one that is defined,
    and another kind of model, are left alone."""
    x, Z, to = _inspected(left_out=True)
    lik = _likelihood(
        TransitionMatrix([("a", "f"), ("a", "g")]), x, Z, to, ["a"] * len(x)
    )
    far = [_weibull_ah(18.0, 1.9, -0.09), _weibull_ah(31.0, 1.7, -0.01)]
    assert lik.neg_ll(far) == np.inf
    near = support.defined_start(far, lik.neg_ll)
    assert np.isfinite(lik.neg_ll(near))
    assert_allclose(near[0].params, [18.0, 1.9, -0.0225])
    assert_allclose(near[1].params, [31.0, 1.7, -0.0025])
    assert support.defined_start(near, lik.neg_ll) is near


# -- the predictions ----------------------------------------------------------


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_the_probabilities_are_nan_outside_the_support(protective, clock):
    """And the integrals of the density of a move inside it, from 0 through
    the time that the hazards are negative."""
    x, Z, to, model, _ = protective
    if clock == "reset":
        model, _ = _fit(x, Z, to, clock=clock)
    f, g = (_Law(*m.params) for m in model.models.values())

    def chance(law, t):
        def density(u):
            return float(mp.exp(-f.H(u, 1) - g.H(u, 1)) * law.h(u, 1))

        return quad(density, 0, t, epsabs=1e-11)[0]

    times = [0.0, 3.0, 4.0, 5.0, 6.0, 12.0, 20.0]
    # The chance of having moved to f is below 0 until 5.5
    assert chance(f, 5.0) < 0 < chance(f, 6.0)
    for state, law in (("f", f), ("g", g)):
        with pytest.warns(RuntimeWarning) as caught:
            P = model.occupancy(times, [1], state)
        assert len(caught) == 1
        assert "at or before 3 of the 7 queried times" in str(
            caught[0].message
        )
        assert P[0] == 0 and np.all(np.isnan(P[1:4]))
        assert_allclose(P[4:], [chance(law, t) for t in times[4:]], atol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isfinite(model.occupancy(times, [0], "a")))
        inside = model.cb(times[4:], [1], "f")
    assert np.all(inside > 0)
    with pytest.warns(RuntimeWarning) as caught:
        bounds = model.cb(times, [1], "f")
        # (it is an integral over the times before)
        stay = model.length_of_stay([6.0, 12.0], [1], "a")
    assert len(caught) == 2
    assert np.all(np.isnan(bounds[1:4])) and np.all(np.isfinite(bounds[4:]))
    assert np.all(np.isnan(stay))


def test_a_prediction_from_past_the_negative_hazards(protective):
    *_, model, _ = protective
    f, g = (_Law(*m.params) for m in model.models.values())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = model.transition_probabilities([5.0, 12.0], [1], s=5.0)
        stay = model.length_of_stay(12.0, [1], "a", s=5.0)

    def left(t):
        return float(mp.exp(f.H(5, 1) + g.H(5, 1) - f.H(t, 1) - g.H(t, 1)))

    assert_allclose(P[0], np.eye(3), atol=1e-12)
    assert_allclose(P[1, 0, 0], left(12), rtol=1e-7)
    assert_allclose(stay, quad(left, 5, 12)[0], rtol=1e-6)


def test_a_state_of_its_own_is_counted_whole():
    """Units of state a move at known times, to f by an additive hazard that
    ends on the edge of its support, and those of state b between two looks.
    The search takes the first again with the second, and left out what the
    units of a did: the log-likelihood said was -434.3, where the model's is
    -735.2."""
    x, Z, to = _inspected()
    rng = np.random.default_rng(20261225)
    t = np.where(Z[:, 0] == 0, 12.0, 20.0) * rng.weibull(2, 120)
    models = {
        ("a", "f"): sp.WeibullAH,
        ("a", "g"): sp.WeibullPH,
        ("b", "c"): sp.WeibullPH,
        ("b", "d"): sp.WeibullPH,
    }
    known = np.column_stack([t, t])
    looks = np.where(to == "f", "c", "d").astype(object)

    def fit(x, Z, e, state, pairs):
        return quietly(
            Model.fit,
            x,
            Z,
            e,
            state,
            transitions=TransitionMatrix(pairs),
            model={pair: models[pair] for pair in pairs},
        )

    pairs = list(models)
    whole = fit(
        np.vstack([known, x]),
        np.vstack([Z, 1 - Z]),
        np.r_[to, looks],
        ["a"] * 120 + ["b"] * 120,
        pairs,
    )
    one = fit(known, Z, to, ["a"] * 120, pairs[:2])
    two = fit(x, 1 - Z, looks, ["b"] * 120, pairs[2:])
    assert_allclose(whole.neg_ll(), one.neg_ll() + two.neg_ll(), rtol=1e-8)
    own = whole._interval_likelihood().neg_ll(whole._models())
    assert_allclose(whole.neg_ll(), own, rtol=1e-12)
    # (a -> f, fitted on its own, is held on the boundary of its support)
    assert whole.maximum == "not proven"
    assert whole.held_at == one.held_at and list(one.held_at) == [("a", "f")]
