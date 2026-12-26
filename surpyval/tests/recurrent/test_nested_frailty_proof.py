"""What is proven of a nested-frailty fit, against searches of the model's own
likelihood. Seeds were fixed first."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval.recurrent import (
    CoxLewis,
    CrowAMSAA,
    ProportionalIntensityNHPP,
    _nested_frailty_proof,
)
from surpyval.recurrent._frailty_proof import shared_histories
from surpyval.recurrent._nested_frailty_proof import (
    Nested,
    _above_chord,
    _next_to_0,
    check_nested,
    prove_nested,
)
from surpyval.recurrent.nested_frailty import nested_log_moment
from surpyval.utils.maximum_proof import PROVEN_WITHIN


def fit(rng, dist, clusters, items=3, covariate=False, spread=(0.8, 0.5)):
    x, i, c, z = [], [], [], []
    for j in range(clusters * items):
        if j % items == 0:
            v = rng.gamma(1 / spread[0], spread[0])
        w, end = rng.normal(), rng.uniform(50, 100)
        mean = 6 * v * rng.gamma(1 / spread[1], spread[1])
        n = rng.poisson(mean * np.exp(0.4 * w * covariate))
        x += [*np.sort(end * rng.uniform(size=n) ** (1 / 1.3)), end]
        i += [j] * (n + 1)
        c += [0] * n + [1]
        z += [[w]] * (n + 1)
    how = {
        "frailty": "gamma",
        "cluster": {j: j // items for j in range(clusters * items)},
        "nested": True,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if covariate:
            return ProportionalIntensityNHPP.fit(
                x, z, i, c, baseline=dist, **how
            )
        return dist.fit(x, i, c, **how)


def parts(model):
    lik, k = model._lik, model._lik.k
    sd = lik.Z.std(axis=0)
    h, line = shared_histories(lik.dist, lik.layout, lik.Z / sd)
    phi = np.r_[line.to(model.params[:k]), model.params[k + 2 :] * sd]
    return h, lik.of_cluster, phi, model.params[k : k + 2]


def test_the_integral_and_its_derivatives():
    rng = np.random.default_rng(20270105)
    model = fit(rng, CrowAMSAA, 5, covariate=True)
    h, of, phi, _ = parts(model)
    nested = Nested(h, of)
    for theta in ([0.02, 0.5], [0.7, 0.01], [3.0, 2.0], [40.0, 0.3]):
        at = np.array([theta])
        points = h.at(phi[None])
        expected = float(h.events(phi[None])[0]) + np.sum(
            nested_log_moment(h.n, points.A[0], of, *theta)
        )
        np.testing.assert_allclose(
            nested.value(points, at)[0], expected, rtol=1e-11
        )
        slope, minus = nested.slopes(points, at)
        step, d = 1e-5, phi.size
        near = phi + step * np.vstack([np.eye(d), -np.eye(d)])
        there = np.repeat(at, 2 * d, axis=0)
        value = nested.value(h.at(near), there)
        slopes = nested.slopes(h.at(near), there)[0]
        np.testing.assert_allclose(
            slope[0], (value[:d] - value[d:]) / (2 * step), atol=1e-4
        )
        np.testing.assert_allclose(
            minus[0], (slopes[d:] - slopes[:d]) / (2 * step), rtol=1e-4
        )


@pytest.mark.parametrize(
    "theta", [(85.8, 0.00255), (1e3, 1e-4), (1e-5, 0.3), (1e-7, 1e-3), (1, 1)]
)
def test_the_rule_is_as_near_as_the_proof_takes_it_to_be(monkeypatch, theta):
    """The proof leaves 1e-11 free for each cluster. Against a rule with
    steps of a quarter, at variances where the first one was 7.6e-10 off."""
    rng = np.random.default_rng(20270109)
    model = fit(rng, CrowAMSAA, 5)
    h, of, phi, _ = parts(model)
    nested, at = Nested(h, of), np.array([theta], dtype=float)
    A = h.at(phi[None]).A
    value = nested.posterior(A, at).value[0]
    monkeypatch.setattr(_nested_frailty_proof, "_STEP", 0.15 / 4)
    finer = nested.posterior(A, at).value[0]
    np.testing.assert_allclose(value, finer, rtol=0, atol=5e-12)


def test_the_two_bounds_that_reach_every_variance():
    """Between the corners of a cell, and next to a variance of 0."""
    rng = np.random.default_rng(20270106)
    model = fit(rng, CoxLewis, 4)
    h, of, phi, _ = parts(model)
    nested = Nested(h, of)
    n = h.n.sum()
    for _ in range(25):
        low = np.exp(rng.normal(-1, 1.5, 2))
        high = low * np.exp(rng.exponential(1.0, 2))
        inside = low * (high / low) ** rng.uniform(size=2)
        near = phi + 0.3 * rng.normal(size=phi.size)
        pairs = [(a, b) for a in (low[0], high[0]) for b in (low[1], high[1])]
        pairs = np.array([*pairs, inside])
        value = nested.value(h.at(np.tile(near, (5, 1))), pairs)
        more = nested.C * _above_chord(1 / high[0], 1 / low[0])
        more += h.G * _above_chord(1 / high[1], 1 / low[1])
        assert value[4] <= value[:4].max() + more + 1e-9
        more = n * (_next_to_0(high[0]) + _next_to_0(high[1]))
        assert value[4] <= value[3] + more + 1e-9


@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("dist", [CrowAMSAA, CoxLewis])
def test_no_search_finds_a_higher_point(dist, covariate):
    rng = np.random.default_rng([20270107, dist is CrowAMSAA, covariate])
    proven = 0
    for _ in range(3):
        model = fit(rng, dist, int(rng.integers(5, 9)), covariate=covariate)
        told = check_nested(model)
        assert told.better is None
        if np.any(model.params[2:4] == 0):
            assert told.gap is None
            continue
        assert 0 <= told.gap <= PROVEN_WITHIN
        proven += 1
        at = model.params.copy()
        up = np.r_[True, dist is CrowAMSAA, True, True, [False] * covariate]
        up = up.astype(bool)

        def lower(p):
            q = at.copy()
            q[up], q[~up] = at[up] * np.exp(p[up]), at[~up] + p[~up]
            with np.errstate(all="ignore"):
                value = float(model._neg_ll(q))
            return value if np.isfinite(value) else 1e10

        scale = np.where(up, 1.0, 0.02 if dist is CoxLewis else 0.5)
        found = min(
            minimize(
                lower,
                rng.normal(size=at.size) * scale,
                method="Nelder-Mead",
                options={"maxiter": 600, "maxfev": 600},
            ).fun
            for _ in range(4)
        )
        assert -found <= model.log_likelihood + told.gap + 1e-9
    assert proven


def test_a_worse_point_is_found_out():
    """From a point off the maximum the better one is told."""
    rng = np.random.default_rng(20270108)
    model = fit(rng, CrowAMSAA, 7)
    h, of, phi, theta = parts(model)
    assert np.all(theta > 0)
    for factor in ([1.3, 1.0], [1.0, 0.7], [0.3, 3.0]):
        told = prove_nested(h, of, phi, theta * factor)
        assert told.gap is None and told.better is not None
    better = check_nested(model)
    assert better.better is None and better.gap is not None
