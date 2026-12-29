"""The predictions of a Bayesian multi-state model, for whose draws the
hazards and the forward equations are evaluated together
(``multistate._draws``, ``_forward.of_many``), against the loop over the draws
that they replace (``_matrices``, one draw's models at a time)."""

import functools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import (
    ParametricMultiState,
    ParametricMultiStateRegression,
    TransitionMatrix,
    _draws,
    _forward,
)
from surpyval.multistate.parametric import _ParametricMultiStateBase

PARAMS = {
    "Beta": [2.0, 3.0],
    "Exponential": [0.2],
    "ExpoWeibull": [5.0, 1.5, 0.8],
    "Gamma": [2.0, 0.3],
    "GeneralizedGamma": [2.0, 1.5, 1.0],
    "Gompertz": [0.1, 0.2],
    "Gumbel": [5.0, 2.0],
    "GumbelLEV": [5.0, 2.0],
    "LogLogistic": [5.0, 2.0],
    "LogNormal": [1.0, 0.7],
    "Logistic": [5.0, 2.0],
    "Normal": [5.0, 2.0],
    "Rayleigh": [5.0],
    "Weibull": [5.0, 1.5],
}
TIMES = np.concatenate([[0.0], np.geomspace(1e-12, 1e4, 40)])
MOVES = [("well", "ill"), ("well", "dead"), ("ill", "well"), ("ill", "dead")]


def _own(model, t, z, rate):
    f = model.hf if rate else model.Hf
    if z.size:
        return f(t, np.repeat(z[None, :], t.size, axis=0))
    return f(t)


def _both(models, z, rtol):
    """The hazards of the ``models`` read together, and one by one."""
    together = _draws.Together([[m] for m in models], z, None)
    assert together.read[0] is not None
    for rate in (False, True):
        with np.errstate(all="ignore"):
            each = [np.ravel(_own(m, TIMES, z, rate)) for m in models]
        np.testing.assert_allclose(
            together(TIMES, rate)[:, :, 0], np.array(each), rtol=rtol
        )


def test_every_distribution_that_is_read_together_is_tested():
    assert set(PARAMS) == set(_draws.TAKE_ARRAYS)


@pytest.mark.parametrize("spread", [0.2, 3.0])
@pytest.mark.parametrize("name", sorted(PARAMS))
def test_distributions(name, spread):
    """The same number near the fit and far from it, but for the rounding of
    a power, which numpy can take in another way in a longer array."""
    rng = np.random.default_rng(1)
    dist = getattr(sp, name)
    models = [
        dist.from_params(list(PARAMS[name] * np.exp(spread * e)))
        for e in rng.normal(size=(30, len(PARAMS[name])))
    ]
    _both(models, np.zeros(0), 1e-12)


def test_a_distribution_with_an_offset():
    offsets = np.linspace(-3.0, 4.0, 8)
    models = [sp.Weibull.from_params([5.0, 1.5], gamma=g) for g in offsets]
    _both(models, np.zeros(0), 1e-12)


def _regression(family, name, center=False):
    rng = np.random.default_rng(3)
    Z = rng.normal([1.0, 20.0], [1.0, 3.0], size=(40, 2))
    x = sp.Weibull.random(40, 10.0, 1.5, random_state=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, family)(getattr(sp, name)).fit(x, Z, center=center)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("family", ["PH", "AFT", "PO"])
@pytest.mark.parametrize("name", ["Exponential", "Weibull", "LogNormal"])
def test_regressions(family, name, center):
    """At one row of covariates, the baseline at 0 or kept at the means of
    the data's. (``beta'z`` is a sum of the same products, in another
    call.)"""
    rng = np.random.default_rng(2)
    fit = _regression(family, name, center)
    assert np.any(fit.center) == center
    models = []
    for spread in (0.1, 2.0):
        for _ in range(20):
            params = np.array(fit.params)
            k = fit.k_dist
            params[:k] *= np.exp(spread * rng.normal(size=k))
            params[k:] += spread * rng.normal(size=2)
            models.append(fit.with_params(params))
    _both(models, np.array([0.7, 18.0]), 1e-10)


@pytest.mark.parametrize(
    "model",
    [
        lambda: sp.Uniform.from_params([0.0, 9.0]),
        lambda: sp.Weibull.from_params([5.0, 1.5], lfp_p=0.6),
        lambda: sp.Weibull.from_params([5.0, 1.5], f0=0.1),
        lambda: _regression("AH", "Weibull"),
    ],
)
def test_the_others_are_asked_one_by_one(model):
    assert _draws.Together([[model()]], np.zeros(0), None).read == [None]


@pytest.mark.parametrize("last", [-744.0, -760.0])
def test_a_draw_next_to_one_that_is_far_off(last):
    """The first draw's scale is past where a law of the logarithm is used,
    which would leave the second, whose covariates' factor is 0 or almost 0
    in a double, without its own."""
    fit = _regression("AFT", "Weibull")
    draws = [
        [fit.with_params(np.array(p))]
        for p in ([1e305, 1.5, 0.1, 0.0], [1e-299, 0.01, last, 0.0])
    ] + [[fit]]
    z = np.array([1.0, 0.0])
    together = _draws.Together(draws, z, _own)
    np.testing.assert_array_equal(together.far, [True, True, False])
    for rate in (False, True):
        with np.errstate(all="ignore"):
            each = [np.ravel(_own(m, TIMES[1:], z, rate)) for [m] in draws]
        assert np.all(each[1] > 0)
        np.testing.assert_allclose(
            together(TIMES[1:], rate)[:, :, 0], np.array(each), rtol=1e-12
        )


# -- the predictions ----------------------------------------------------------
def _spells(n=120, seed=4):
    rng = np.random.default_rng(seed)
    ways = dict(
        well=[("ill", 6.0, 1.3), ("dead", 20.0, 1.2)],
        ill=[("well", 5.0, 1.0), ("dead", 8.0, 1.4)],
    )
    x, e, state, tl, Z = [], [], [], [], []
    for _ in range(n):
        z, t, now = float(rng.integers(0, 2)), 0.0, "well"
        while now != "dead" and t < 12:
            lives = [
                a * (rng.exponential() * np.exp(-0.4 * z)) ** (1 / b)
                for _, a, b in ways[now]
            ]
            k = int(np.argmin(lives))
            end = t + lives[k]
            state.append(now)
            tl.append(t)
            Z.append([z])
            x.append(min(end, 12.0))
            e.append(ways[now][k][0] if end < 12 else None)
            t, now = end, ways[now][k][0]
    return dict(x=np.array(x), e=e, state=state, tl=np.array(tl)), np.array(Z)


PRIORS = {
    "Exponential": None,
    "Weibull": {
        "alpha": sp.prior.around(8, between=(2, 40)),
        "beta": sp.prior.around(1.3, between=(0.6, 2.5)),
    },
}


@functools.cache
def _posterior(name, clock="forward"):
    """A posterior of an illness-death model with recovery, by the name of
    its distribution, or of its regression (``PH`` and so on after it).
    Shared: a test makes its own copy of the predictions (``_fresh``)."""
    data, Z = _spells()
    kind = next((k for k in ("PH", "AFT", "PO") if name.endswith(k)), "")
    own = PRIORS[name.removesuffix(kind)]
    priors = own and {pair: own for pair in MOVES}
    kw = dict(clock=clock, priors=priors, **data)
    if kind:
        model = getattr(sp, kind)(getattr(sp, name.removesuffix(kind)))
        return ParametricMultiStateRegression.fit_bayes(Z=Z, model=model, **kw)
    return ParametricMultiState.fit_bayes(dist=getattr(sp, name), **kw)


def _fresh(model, draws=40):
    """The ``model`` with no draw made and no prediction kept."""
    import copy

    out = copy.copy(model)
    out.draws, out._cache, out._joint = draws, {}, None
    return out


def _one_by_one(monkeypatch):
    def loop(self, draws, z, s, uniq, what):
        return np.stack([self._matrices(m, z, s, uniq, what) for m in draws])

    monkeypatch.setattr(_ParametricMultiStateBase, "_matrices_of", loop)


def _predictions(model):
    # (0, a time asked twice, one before the start and one past the data)
    x = np.array([0.0, 0.7, 3.0, 3.0, 11.0, 40.0])
    args = ([1.0],) if "Regression" in type(model).__name__ else ()
    out = [model.transition_probabilities(x, *args)]
    for state in ("well", "ill", "dead"):
        out += [
            model.occupancy(x, *args, state),
            model.occupancy(x, *args, state, s=0.5, from_state="ill"),
            model.occupancy_cri(x, *args, state),
            model.length_of_stay(x, *args, state),
            model.length_of_stay_cri(x, *args, state, s=0.5, from_state="ill"),
        ]
    return out


@pytest.mark.parametrize(
    "name",
    ["Exponential", "Weibull", "ExponentialPH", "WeibullAFT", "WeibullPO"],
)
def test_the_predictions_are_the_loops(name, monkeypatch):
    model = _posterior(name)
    made = []
    real = _forward.of_many
    monkeypatch.setattr(
        _forward, "of_many", lambda *a, **k: made.append(1) or real(*a, **k)
    )
    got = _predictions(_fresh(model))
    assert made
    with monkeypatch.context() as patch:
        _one_by_one(patch)
        want = _predictions(_fresh(model))
    for a, b in zip(got, want):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_the_reset_clock_is_solved_a_draw_at_a_time(monkeypatch):
    def not_here(*args, **kwargs):
        raise AssertionError("one grid for the reset clock")

    monkeypatch.setattr(_forward, "of_many", not_here)
    model = _fresh(_posterior("Exponential", "reset"), 4)
    P = model.transition_probabilities([1.0, 5.0], s=0.0)
    np.testing.assert_allclose(P.sum(axis=-1), 1.0, rtol=1e-10)


def test_draws_with_a_rate_of_almost_0_or_far_off(monkeypatch):
    """Rates of 1e-300 to 1e40 a unit of time, in one piece."""
    model = _posterior("Exponential").mle
    rates = 10.0 ** np.array(
        [[-300, 2, -1, -1], [40, -1, 0, 41], [0, 0, 0, 0], [-1, 30, 30, -300]]
    )
    draws = [[sp.Exponential.from_params([r]) for r in row] for row in rates]
    x = np.array([0.0, 0.5, 9.0])
    for what in ("P", "los"):
        got = model._matrices_of(draws, np.zeros(0), 0.0, x, what)
        want = [model._matrices(d, np.zeros(0), 0.0, x, what) for d in draws]
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_a_mass_and_a_hazard_below_0_are_solved_one_by_one(monkeypatch):
    """Where the solver steps over a mass (a share that fails at 0), and an
    additive hazard, which can be below 0."""

    def not_here(*args, **kwargs):
        raise AssertionError("no such hazard here")

    monkeypatch.setattr(_forward, "of_many", not_here)
    fit = _posterior("Exponential").mle
    masses = [
        [sp.Weibull.from_params([9.0, 1.2], f0=f) for _ in MOVES]
        for f in (0.1, 0.2)
    ]
    x = np.array([1.0, 5.0])
    got = fit._matrices_of(masses, np.zeros(0), 0.0, x, "P")
    want = [fit._matrices(d, np.zeros(0), 0.0, x, "P") for d in masses]
    np.testing.assert_array_equal(got, want)
    fit = _posterior("ExponentialPH").mle
    additive = sp.ExponentialAH.fit([3.0, 5.0, 9.0, 4.0], [0.0, 1.0, 0.0, 1.0])
    got = fit._matrices_of([[additive] * 4], np.ones(1), 0.0, x, "P")
    np.testing.assert_array_equal(
        got[0], fit._matrices([additive] * 4, np.ones(1), 0.0, x, "P")
    )


def test_pieces_of_the_draws(monkeypatch):
    """No more numbers at a time than the limit, but one draw at least, and
    the same prediction."""
    draws = list(range(450))
    sizes = [len(p) for p in _draws.in_pieces(draws, 900)]
    assert sizes == [200, 200, 50]
    assert sum(_draws.in_pieces(draws, 900), []) == draws
    sizes = [len(p) for p in _draws.in_pieces(draws, 10_000)]
    assert max(sizes) == _draws.MOST_NUMBERS // 10_000 and sum(sizes) == 450
    assert [len(p) for p in _draws.in_pieces(draws[:3], 10**9)] == [1, 1, 1]
    model = _posterior("Exponential")
    whole = _predictions(_fresh(model))
    monkeypatch.setattr(_draws, "MOST_NUMBERS", 5_000)
    for a, b in zip(_predictions(_fresh(model)), whole):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_the_first_draw_without_a_hazard_is_refused_as_alone():
    """The same words, of the same draw, time and transition."""
    from surpyval.multistate._hazards import TransitionHazards

    tm = TransitionMatrix(MOVES)
    grid = _forward.plan(
        lambda t, rate: np.ones((t.size, 4)) * (1.0 if rate else t[:, None]),
        0.0,
        np.array([2.0]),
        2.0,
        tm.from_index(),
        tm.to_index(),
        3,
    )

    def hazards(late):
        def values(t, rate):
            out = np.ones((t.size, 4)) * (1.0 if rate else t[:, None])
            out[t > late, 2] = np.nan if rate else 1.0
            return out

        models = [sp.Exponential.from_params([1.0])] * 4
        return TransitionHazards(values, models, tm.transition_names())

    each = [hazards(9.0), hazards(1.0), hazards(0.5)]
    move = (tm.from_index(), tm.to_index(), 3)
    with pytest.raises(ValueError, match="ill -> well") as alone:
        _forward.evaluate(each[1], grid, *move)
    with pytest.raises(ValueError) as many:
        _forward.of_many(
            lambda t, rate: np.stack([c(t, rate) for c in each]),
            each,
            grid,
            *move,
        )
    assert str(many.value) == str(alone.value)
