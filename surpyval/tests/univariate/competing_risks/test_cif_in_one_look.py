"""The cumulative incidence by one fixed rule (``_assembly._in_one_look``),
made before the adaptive one: the same number, and no answer where the
integrand is not smooth."""

import itertools

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import _assembly
from surpyval.univariate.competing_risks._assembly import (
    _in_one_look,
    _in_steps,
    incidence_on_probability_scale,
)

NONE = np.empty((1, 0))
FAMILIES = {
    "Weibull": sp.Weibull.from_params([10.0, 1.5]),
    "Weibull, falling hazard": sp.Weibull.from_params([12.0, 0.6]),
    "Exponential": sp.Exponential.from_params([0.08]),
    "LogNormal": sp.LogNormal.from_params([2.0, 0.8]),
    "Gamma": sp.Gamma.from_params([2.5, 0.25]),
    "LogLogistic": sp.LogLogistic.from_params([9.0, 2.0]),
    "Gompertz": sp.Gompertz.from_params([0.02, 0.15]),
}


def _integrand(cause, others):
    def g(p):
        t = np.asarray(cause.qf(p), dtype=float)
        out = np.ones(t.size)
        for other in others:
            s = np.asarray(other.sf(t), dtype=float)
            out = out * np.where(np.isposinf(t), 0.0, s)
        return out

    return g


@pytest.mark.parametrize(
    "names", list(itertools.permutations(FAMILIES, 2)), ids=", ".join
)
def test_it_is_the_adaptive_rules_number(names):
    cause, other = (FAMILIES[name] for name in names)
    upper = np.asarray(cause.ff(np.array([0.5, 4.0, 11.0, 30.0, 90.0])))
    known = np.empty((upper.size, 0))
    g = _integrand(cause, [other])
    found, settled = _in_one_look(upper, g, known)
    steps, failed = _in_steps(upper, g, known)
    assert not failed.any()
    assert settled[:3].all()
    assert found[settled] == pytest.approx(steps[settled], rel=5e-14)


def test_closed_forms():
    # exponential causes of rates 1 and 2, and Weibull ones of one shape
    t = np.linspace(0.01, 6.0, 40)
    seen = []

    def quantile(p):
        seen.append(p.size)
        return -np.log1p(-p)

    found = incidence_on_probability_scale(
        -np.expm1(-t), quantile, [lambda s: np.exp(-2 * s)]
    )
    assert found == pytest.approx(-np.expm1(-3 * t) / 3, rel=1e-14)
    # (all of them in one call of the integrand)
    assert len(seen) == 1


def test_a_vector_is_its_single_values():
    g = _integrand(
        FAMILIES["Weibull"], [FAMILIES["LogNormal"], FAMILIES["Gamma"]]
    )
    upper = np.linspace(0.001, 0.999, 57)
    whole, _ = _in_one_look(upper, g, np.empty((57, 0)))
    single = [_in_one_look(upper[i : i + 1], g, NONE)[0][0] for i in range(57)]
    assert np.array_equal(whole, single)


@pytest.mark.parametrize(
    "g, known",
    [
        # a jump, a kink, and a steep fall that no one has named
        (lambda p: np.where(p < 0.3, 1.0, 0.2), NONE),
        (lambda p: np.minimum(1.0, np.maximum(0.0, 1.6 - 2 * p)), NONE),
        (lambda p: 1 / (1 + np.exp((p - 0.4) * 1e4)), NONE),
        # a smooth one with a named place inside its range
        (lambda p: np.exp(-p), np.array([[0.5]])),
        # one that ends long before the cause's mass (#1766)
        (lambda p: np.exp(-p * 1e9), NONE),
        # not a number
        (lambda p: np.where(p > 0.2, np.nan, 1.0), NONE),
    ],
    ids=["jump", "kink", "fall", "named", "early end", "nan"],
)
def test_what_is_not_smooth_is_left_to_the_adaptive_rule(g, known):
    _, settled = _in_one_look(np.array([0.9]), g, known)
    assert not settled.any()


def test_what_it_does_not_settle_is_taken_in_steps(monkeypatch):
    """Of several points, only those: with a break at 0.5 the points below
    it are smooth."""
    asked = []
    steps = _assembly._in_steps

    def counted(upper, *args):
        asked.append(upper.tolist())
        return steps(upper, *args)

    monkeypatch.setattr(_assembly, "_in_steps", counted)
    upper = np.array([0.2, 0.9, 0.4, 0.7])
    found = incidence_on_probability_scale(
        upper,
        lambda p: p,
        [lambda t: np.where(t < 0.5, 1.0, 0.25)],
        kinks=[0.5],
    )
    assert asked == [[0.9, 0.7]]
    assert found == pytest.approx([0.2, 0.6, 0.4, 0.55], rel=1e-13)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_a_kink_that_no_one_names(order):
    """Jumps in the integrand or in its first, second or third slope, at
    places and of sizes drawn at random: none that is passed is far out."""
    rng = np.random.default_rng(2521 + order)
    smooth = -np.expm1(-1.0)
    passed = 0
    for _ in range(1000):
        at, size = rng.uniform(0.001, 0.999), 10 ** rng.uniform(-6, -0.5)

        def g(p, at=at, size=size):
            return np.exp(-p) - size * np.where(p > at, (p - at) ** order, 0.0)

        found, settled = _in_one_look(np.ones(1), g, NONE)
        if settled[0]:
            passed += 1
            exact = smooth - size * (1 - at) ** (order + 1) / (order + 1)
            assert found[0] == pytest.approx(exact, rel=2e-10)
    # (a jump is always seen, and nearly every kink in the slope)
    assert passed <= (0, 5, 60, 300)[order]
