"""The joint likelihood where the hazard is steep over an item's life: a
shape near 0 or far above 1, or a marker with a large effect.

15 points then missed most of the cumulative hazard. Too low a hazard is too
high a likelihood, and searches were drawn there: fits of a dozen items ended
at log-likelihoods of 300 to 1e10, where it is about 20. The references are
closed forms (Kummer's function, an exponential), and a likelihood written
here.
"""

import json
import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from autograd import grad
from autograd.scipy.special import logsumexp

import surpyval as sp
from surpyval.tests.univariate.joint._few_items import few_items, one_law_items
from surpyval.tests.univariate.joint.test_joint_steep import by_hand
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint.joint_ph import (
    _evaluator,
    _say_no_predictions,
    likelihood_parts,
)
from surpyval.utils.no_maximum import PASSED_CHECKS

mp = pytest.importorskip("mpmath")

SHAPES = (1e-4, 0.01, 0.1, 0.3, 0.6, 1.0, 3.0, 8.0, 20.0, 50.0, 200.0)
#: The effect times the slope times the age.
STEEP = (-200.0, -40.0, -10.0, 0.0, 3.0, 10.0, 20.0, 40.0, 80.0, 200.0)


def _exact(shape, q):
    """``log int_0^1 shape t^(shape - 1) exp(q t) dt``."""
    with mp.workdps(40):
        value = mp.hyp1f1(mp.mpf(shape), mp.mpf(shape) + 1, mp.mpf(q))
        return float(mp.log(value))


def likelihood_by_hand(model, data, theta=None):
    """The log-likelihood of a fit of items failed or running, by a likelihood
    that knows nothing of the package's: at its parameters, or at the internal
    ones ``theta``."""
    lik, _, u = likelihood_parts(model, **data)
    records = [
        (
            np.array(list(m)),
            np.array(list(m.values())),
            np.asarray(z) - model._zbar,
            life,
            life if c == 0 else np.inf,
        )
        for m, z, life, c in zip(
            data["markers"], data["Z"], data["x"], data["c"], strict=True
        )
    ]
    theta = lik.layout.unpack(u) if theta is None else theta
    return by_hand(records, theta, lik.layout.survival, lik.centre).sum()


def _by_the_rule(shape, q, finer):
    rule = lk.age_rule(np.zeros(1), np.ones(1), (), finer)
    log_h = np.log(shape) + (shape - 1) * np.log(rule.ages) + q * rule.ages
    return float(logsumexp((rule.logw + rule.shift(shape) + log_h)[0]))


def _chosen(shape, q):
    """``(finer, error it says, error it has)`` of the rule that a fit
    takes."""
    true = float(_log_age_integral(shape, np.array([q]))[0])
    at = [_by_the_rule(shape, q, k) for k in range(len(lk.SPLITS))]
    errors = []
    for k in lk.FINER:
        said = max(abs(at[k] - at[j]) for j in lk.closer_splits(k))
        errors.append(said)
        slow = said <= lk.AGE_LOST and lk._gains_little(errors)
        if said <= lk.AGE_TOL or slow:
            break
    return k, said, abs(at[k] - true)


def test_the_references_agree():
    for shape in SHAPES:
        for q in STEEP:
            by_pieces = _log_age_integral(shape, np.array([q]))[0]
            assert by_pieces == pytest.approx(_exact(shape, q), abs=1e-11)


def test_the_rule_that_is_taken_is_within_what_a_verified_fit_may_be_off():
    rng = np.random.default_rng(12)
    shapes = 10 ** rng.uniform(-4, 4, 1500)
    steep = rng.choice([-1, 1], 1500) * 10 ** rng.uniform(-1, 3.3, 1500)
    at = [(s, q) for s in SHAPES for q in STEEP] + [*zip(shapes, steep)]
    # (a peak between the ends, which a rule that is only graded to them
    # does not see, nor the next such rule)
    at += [(621.0, -1570.0), (306.0, -1530.0), (122.0, -1830.0)]
    unsure = 0
    for shape, q in at:
        _, said, off = _chosen(shape, q)
        # (as far as a fit may pass its checks)
        assert off <= 1e-6 or said > 1e-6, (shape, q, said, off)
        unsure += said > 1e-6
    # ... which all but a few may, at a hazard that changes by e^800
    assert unsure <= 0.01 * len(at)


def test_an_ordinary_hazard_takes_the_points_it_always_took():
    for shape in (0.3, 0.6, 1.0, 3.0, 8.0):
        for q in (-3.0, 0.0, 3.0):
            assert _chosen(shape, q)[0] == 0
    assert _chosen(50.0, 0.0)[0] > 0 and _chosen(1.0, 200.0)[0] > 1


@pytest.mark.parametrize("shape", [0.05, 0.4, 0.97, 1.3])
@pytest.mark.parametrize(
    "lo, hi, cuts, finer",
    [
        (0.0, 1.0, (), 0),
        (0.0, 0.2, (), 3),
        (1.0, 3.0, (), 0),
        (1e-6, 2.0, (), 1),
        (0.0, 2.0, (0.7,), 0),
        (0.9, 2.0, (0.7, 1.5), 1),
    ],
)
def test_the_mass_near_age_0_and_its_derivatives(shape, lo, hi, cuts, finer):
    rule = lk.age_rule(np.array([lo]), np.array([hi]), cuts, finer)

    def by_the_rule(b):
        log_h = (b - 1) * np.log(rule.ages) + 0.8 * rule.ages
        return logsumexp((rule.logw + rule.shift(b) + log_h)[0])

    def exact(b):
        def to(t):
            q = mp.mpf(8) / 10 * mp.mpf(t)
            return mp.mpf(t) ** b / b * mp.hyp1f1(b, b + 1, q)

        return mp.log(to(hi) - (to(lo) if lo else 0))

    with warnings.catch_warnings(), mp.workdps(30):
        warnings.simplefilter("error")
        assert float(by_the_rule(shape)) == pytest.approx(
            float(exact(shape)), abs=1e-8
        )
        slope = grad(by_the_rule)(shape)
        assert slope == pytest.approx(float(mp.diff(exact, shape)), abs=1e-6)
        curve = grad(grad(by_the_rule))(shape)
        assert curve == pytest.approx(
            float(mp.diff(exact, shape, 2)), abs=1e-4, rel=1e-6
        )


# -- fits ---------------------------------------------------------------------


def _log_age_integral(shape, q):
    """``log int_0^1 shape t^(shape - 1) exp(q t) dt``, by 40 points a piece
    halved towards both ends sixty times."""
    x, w = np.polynomial.legendre.leggauss(40)
    halves = 0.5 ** np.arange(1, 60)
    edges = np.unique([*halves, *(1 - halves[:45]), 1.0])
    parts = [np.full(np.shape(q), shape * np.log(edges[0]))]
    for a, b in zip(edges[:-1], edges[1:]):
        t = a + (b - a) * (x + 1) / 2
        logs = np.log(w / 2 * (b - a) * shape) + (shape - 1) * np.log(t)
        parts.append(logsumexp(logs + np.asarray(q)[..., None] * t, axis=-1))
    return logsumexp(np.stack(parts), axis=0)


def _log_likelihood(data, params, accelerated):
    """The log-likelihood of ``data`` at reported ``params``, for a line and
    an effect of its value: by Bayes' rule, with the path parameters given
    the readings on a fine even grid."""
    Z = np.asarray(data["Z"])
    p = Z.shape[1]
    a, a_z, b, b_z = params[0], params[1 : 1 + p], params[1 + p], None
    b_z = params[2 + p : 2 + 2 * p]
    sd_a, sd_b, corr, noise, alpha, beta = params[2 + 2 * p : 8 + 2 * p]
    gamma, zeta = params[8 + 2 * p : 8 + 3 * p], params[8 + 3 * p]
    centre = np.mean([v for m in data["markers"] for v in m.values()])
    L = np.array([[sd_a, 0.0], [corr * sd_b, 0.0]])
    L[1, 1] = np.sqrt(max(1 - corr**2, 0.0)) * sd_b
    grid = np.linspace(-8.0, 8.0, 161)
    z = np.stack([v.ravel() for v in np.meshgrid(grid, grid)])
    log_dz = 2 * np.log(grid[1] - grid[0]) - np.log(2 * np.pi)
    total = 0.0
    for t, c, row, marker in zip(data["x"], data["c"], Z, data["markers"]):
        ages, y = np.array([*marker]), np.array([*marker.values()])
        X = np.c_[np.ones(ages.size), ages]
        mean = np.array([a + a_z @ row, b + b_z @ row])
        left, K = y - X @ mean, X @ L
        precision = np.eye(2) + K.T @ K / noise**2
        at = np.linalg.solve(precision, K.T @ left) / noise**2
        root = np.linalg.cholesky(np.linalg.inv(precision))
        V = K @ K.T + noise**2 * np.eye(ages.size)
        total -= 0.5 * left @ np.linalg.solve(V, left)
        total -= 0.5 * np.linalg.slogdet(2 * np.pi * V)[1]
        level, rate = mean[:, None] + L @ (at[:, None] + root @ z)
        lin = gamma @ row + zeta * (level - centre)
        q = zeta * rate * t
        if accelerated:
            small = np.abs(q) < 1e-9
            safe = np.where(small, 1.0, np.abs(q))
            log_age = np.where(
                small, 0.0, np.maximum(q, 0) + np.log(-np.expm1(-safe) / safe)
            )
            log_age = lin + np.log(t) + log_age - np.log(alpha)
            log_H = beta * log_age
            log_h = np.log(beta / alpha) + (beta - 1) * log_age + lin + q
        else:
            log_H = lin + beta * np.log(t / alpha)
            log_H = log_H + _log_age_integral(beta, q)
            log_h = np.log(beta / alpha) + (beta - 1) * np.log(t / alpha)
            log_h = log_h + lin + q
        with np.errstate(over="ignore", divide="ignore"):
            H = np.exp(log_H)
            term = {0: log_h - H, 1: -H, -1: np.log(-np.expm1(-H))}[c]
        total += logsumexp(term - 0.5 * np.sum(z**2, axis=0)) + log_dz
    return float(total)


def _fit(k):
    data = few_items(k)
    accelerated = bool(k % 2)
    fitter = sp.WeibullJointAFT if accelerated else sp.WeibullJointPH
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(**data)
    return data, model, _log_likelihood(data, model.params, accelerated)


@pytest.mark.parametrize(
    "k, shape, effect",
    [
        (0, 6.0376, -1.4039),  # (nothing steep about it)
        (1, 3.2799, 0.0817),
        (6, 34.03, -3.998),  # was 34.40 and -4.041
        (70, 54.92, -7.282),  # was 55,000 and -7,900, at 4,482
        (148, 0.0944, 3.804),  # was 0.0648 and 3.840
    ],
)
def test_a_verified_fit_has_the_likelihood_it_says(k, shape, effect):
    data, model, own = _fit(k)
    assert model.maximum in PASSED_CHECKS
    assert -model.neg_ll() == pytest.approx(own, abs=2e-6)
    found = dict(zip(model.parameter_names, model.params))
    assert found["beta"] == pytest.approx(shape, rel=2e-3)
    assert found["marker_effect"] == pytest.approx(effect, rel=2e-3)


@pytest.mark.parametrize("k, was", [(209, 5993), (279, 7077)])
def test_a_fit_that_runs_off_has_a_likelihood_that_is_true(k, was):
    # At shapes of 5e-34 and 5e-7, with effects of 22,700 and 30,100
    data, model, own = _fit(k)
    assert model.maximum not in PASSED_CHECKS
    assert -model.neg_ll() == pytest.approx(own, abs=2e-3)
    assert 5 < own < 40 and abs(own - was) > 1000


@pytest.mark.parametrize("alpha", [0.0, np.inf])
def test_a_scale_that_is_no_number_is_said(alpha):
    # (a fit of several causes of failure can still end at one)
    names = ["wear: alpha", "wear: beta", "marker_effect"]
    with pytest.warns(UserWarning, match="Do not use its predictions") as said:
        _say_no_predictions(names, np.array([alpha, 1e-6, 0.0]))
    assert f"The joint fit's wear: alpha is {alpha:g}, past" in str(
        said[0].message
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _say_no_predictions(names, np.array([1e-300, 1e-6, 0.0]))


def test_a_likelihood_that_is_not_known_is_not_verified(monkeypatch):
    # Without the finer rules a shape of 34 is 0.007 out in the log of the
    # cumulative hazard: too much for a fit to be called verified
    data = few_items(6)
    assert sp.WeibullJointPH.fit(**data).maximum in PASSED_CHECKS
    monkeypatch.setattr(lk, "SHAPES", ((np.inf, 0),))
    monkeypatch.setattr(lk, "FINER", (0,))
    monkeypatch.setattr(lk, "AGE_LOST", 1.0)
    with pytest.warns(UserWarning, match="known no better than to 0.0"):
        model = sp.WeibullJointPH.fit(**data)
    assert model.maximum == "unverified"


def test_ordinary_nodes_are_not_split():
    data = few_items(0)
    model = sp.WeibullJointPH.fit(**data)
    lik, arrays, u = likelihood_parts(model, **data)
    theta = lik.layout.unpack(u)
    at, _, placed = lk.settled_nodes(theta, lik, arrays, (None, None))
    assert at is lik and placed.finer == 0
    assert placed.error < 1e-9 and placed.grid < 1e-6 and not placed.lost
    assert placed.value == lk.neg_ll_at(theta, lik, arrays, placed)


def test_a_point_outside_every_region_is_not_split():
    # Most of a bound's search can be far out, where each likelihood took ten
    # times as long: a 5 minute one took half an hour
    data = few_items(0)
    model = sp.WeibullJointPH.fit(**data)
    lik, arrays, u = likelihood_parts(model, **data)
    theta = dict(lik.layout.unpack(u))
    theta["zeta"] = theta["zeta"] + 80.0
    theta["log_alpha"] = theta["log_alpha"] + np.log(0.1)
    none = (None, None)
    at, _, placed = lk.settled_nodes(theta, lik, arrays, none)
    value = float(lk.neg_ll_at(theta, lik, arrays, placed))
    far = model.neg_ll() + 1000.0
    assert value > far and placed.finer > 0
    at, _, placed = lk.settled_nodes(theta, lik, arrays, none, beyond=far)
    assert at is lik and placed.finer == 0 and not placed.lost
    assert float(lk.neg_ll_at(theta, lik, arrays, placed)) > far
    # nearer than that it is split as ever
    _, _, near = lk.settled_nodes(theta, lik, arrays, none, beyond=2 * value)
    assert near.finer > 0


def test_a_prediction_at_a_large_shape():
    # The same rule for the chance of surviving: 4e-4 off at a shape of 34
    data = few_items(6)
    model = sp.WeibullJointPH.fit(**data)
    params = dict(zip(model.parameter_names, model.params))
    alpha, beta = params["alpha"], params["beta"]
    centre = np.mean([v for m in data["markers"] for v in m.values()])
    x, w = np.polynomial.hermite_e.hermegauss(61)
    z = np.stack([v.ravel() for v in np.meshgrid(x, x, indexing="ij")])
    weight = np.outer(w, w).ravel() / (2 * np.pi)
    corr = params["corr_a_b"]
    level = params["a"] + params["sd_a"] * z[0]
    rate = corr * z[0] + np.sqrt(1 - corr**2) * z[1]
    rate = params["b"] + params["sd_b"] * rate
    p = data["Z"].shape[1]
    for t in np.array([0.8, 0.95, 1.0]) * alpha:
        lin = params["marker_effect"] * (level - centre)
        q = params["marker_effect"] * rate * t
        log_H = lin + beta * np.log(t / alpha) + _log_age_integral(beta, q)
        true = float(weight @ np.exp(-np.exp(log_H)))
        assert model.sf(t, Z=np.zeros(p)) == pytest.approx(true, abs=1e-6)
    # (and from a dict, which holds no more than the parameters)
    again = type(model).from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.sf(alpha, Z=np.zeros(p)) == model.sf(alpha, Z=np.zeros(p))


@pytest.mark.parametrize("shape", [30, 2000, 7000, 20000, 100000])
def test_a_hazard_that_every_point_misses_is_not_agreed_on(shape):
    # All of the hazard of a shape of 20,000 is in the last 20,000th of an
    # item's life, between the last of 15 points, or of 30, and its end. Both
    # splits gave a cumulative hazard of nothing, and agreed, where it is 1
    data = few_items(0)
    model = sp.WeibullJointPH.fit(**data)
    lik, arrays, u = likelihood_parts(model, **data)
    n = len(arrays.T)
    # every item running at the age that is alpha, and a marker of no effect
    arrays = replace(
        arrays, T=np.full(n, 4.0), d=np.zeros(n), U=np.full(n, np.inf)
    )
    theta = dict(
        lik.layout.unpack(u),
        beta=float(shape),
        log_alpha=np.log(4.0),
        gamma=np.zeros(lik.layout.p),
        zeta=np.zeros(1),
    )
    at, _, placed = lk.settled_nodes(theta, lik, arrays, (None, None))
    b, logw = placed[0]
    params = lk._path_params(theta, lik.layout, arrays.Z, b)
    terms = lk.log_readings(theta, lik.path, params, arrays) + logw
    terms = terms + lk.log_prior(theta, lik.layout, arrays.Z, b)
    true = float(np.sum(logsumexp(terms, axis=1))) - n
    # as near as it says it is
    assert -placed.value == pytest.approx(true, abs=2 * placed.error + 1e-9)
    assert placed.error < (0.02 if shape > 50000 else 1e-7)


@pytest.mark.parametrize(
    "shape, effect", [(742.9, -8191.6), (742.9, -37095.0), (1500.0, -29980.0)]
)
def test_a_peak_that_every_point_misses_is_not_agreed_on(
    shape, effect, monkeypatch
):
    # The hazard s^(shape - 1) exp(effect s) over (0, 1], a peak inside the
    # life a hundredth of it wide, scaled to a cumulative hazard of 5. By 15
    # and by 30 points it was nothing
    data = few_items(0)
    model = sp.WeibullJointPH.fit(**data)
    lik, arrays, u = likelihood_parts(model, **data)
    n = len(arrays.T)
    arrays = replace(arrays, T=np.ones(n), d=np.zeros(n), U=np.full(n, np.inf))
    # paths that are the age itself, or as good as
    theta = dict(
        lik.layout.unpack(u),
        mu=np.array([0.0, 1.0]),
        Delta=np.zeros((2, lik.layout.p)),
        L=1e-12 * np.eye(2),
        sigma=100.0,
        beta=shape,
        gamma=np.zeros(lik.layout.p),
        zeta=np.array([effect]),
    )
    peak, width = -(shape - 1) / effect, np.sqrt(shape) / -effect
    s = np.linspace(-12, 12, 4001) * width + peak
    s = s[(s > 0) & (s <= 1)]
    log_h = (shape - 1) * np.log(s) + effect * (s - lik.centre)
    log_H = np.log(shape) + logsumexp(log_h) + np.log(s[1] - s[0])
    theta["log_alpha"] = (log_H - np.log(5.0)) / shape

    def seen():
        at, _, placed = lk.settled_nodes(theta, lik, arrays, (None, None))
        params = lk._path_params(theta, lik.layout, arrays.Z, placed[0][0])
        H = lk.log_cumhaz(theta, at.path, params, arrays, arrays.T, lik.centre)
        return np.exp(np.asarray(H)), placed

    H, placed = seen()
    np.testing.assert_allclose(H, 5.0, rtol=1e-5)
    assert placed.error < 1e-3 and not placed.lost
    # with neither the hazards compared nor the split the shape needs
    monkeypatch.setattr(lk, "_missed", lambda coarse, fine: False)
    monkeypatch.setattr(lk, "split_for", lambda theta: 0)
    H, placed = seen()
    assert np.all(H < 1.0) and placed.error <= lk.AGE_TOL


@pytest.mark.parametrize("k, was", [(0, 110.79), (3, 259.88)])
def test_failures_close_to_one_law_end_at_a_likelihood_that_is_true(k, was):
    # Failures within a thousandth of one Weibull law: the fits ended at
    # shapes of 3e4, at the log-likelihoods ``was`` where it was -1e8 and less
    data = one_law_items(k, 1e-3)
    model = sp.WeibullJointPH.fit(**data)
    assert model.maximum in PASSED_CHECKS
    given = dict(zip(model.parameter_names, model.params, strict=True))
    assert 1500 < given["beta"] < 3000
    true = likelihood_by_hand(model, data)
    assert model.log_likelihood == pytest.approx(true, abs=1e-3)
    assert true < was - 40


@pytest.mark.parametrize("rise", [0, 1, 30, -30])
@pytest.mark.parametrize("shape", [21_000, 60_000, 10**6, 10**8])
def test_a_shape_past_every_age_has_its_mass_given(shape, rise):
    # int_0^1 shape s^(shape - 1) e^(rise (s - 1)) ds: with 1 - s a beta
    # variable, the sum of (-rise)^k / ((shape + 1) ... (shape + k))
    term, true = Fraction(1), Fraction(0)
    for k in range(1, 9):
        true += term
        term *= Fraction(-rise, shape + k)
    got = [_by_the_rule(shape, rise, finer) - rise for finer in (3, 4, 5)]
    errors = np.abs(np.array(got) - float(np.log1p(float(true - 1))))
    # nothing with no rise; else as far as the ages next to the end are from
    # it, and less by a finer split
    assert np.all(errors < 1e-3 * 0.1 ** np.arange(3) * abs(rise) + 1e-9)
    # (the points alone give nothing at a shape of 1e6)
    rule = lk.age_rule(np.zeros(1), np.ones(1), (), 4)
    alone = logsumexp(rule.logw[0] + (shape - 1) * np.log(rule.ages[0]))
    assert (alone + np.log(shape) < -1.0) == (shape >= 10**6)


def test_a_step_to_a_noise_past_any_double_is_no_error():
    # A search near failures on one law steps to a noise of e^400, whose
    # square was an OverflowError
    data = few_items(0)
    model = sp.WeibullJointPH.fit(**data)
    lik, arrays, u = likelihood_parts(model, **data)
    evaluated = _evaluator(lik, arrays, u)
    layout, far = lik.layout, u.copy()
    far[layout.P + layout.n_shifts + layout.n_spread] = 400.0
    assert evaluated(far, (None, None))[0] == np.inf
    assert np.isfinite(evaluated(u, (None, None))[0])
