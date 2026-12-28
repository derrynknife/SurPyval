"""The cumulative incidence by one fixed rule (``_assembly._in_one_look``),
made before the adaptive one: the same number, and no answer where the
integrand is not smooth."""

import itertools

import autograd.numpy as anp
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


def _against_time(model, event, others, t, *row, cuts=()):
    """The incidence as the integral over time of the cause's hazard times
    every cause's survival, by a rule on each piece between ``cuts`` and
    pieces that halve towards 0, where a power of the time starts."""
    nodes, weights = np.polynomial.legendre.leggauss(60)
    edges = np.unique(
        np.clip(
            [
                -40.0,
                *np.arange(-30, 61, 1.5),
                *2.0 ** np.arange(-60, 1),
                *cuts,
            ],
            None,
            t,
        )
    )
    mid = 0.5 * (edges[1:] + edges[:-1])[:, None]
    half = 0.5 * np.diff(edges)[:, None]
    x = (mid + half * nodes).ravel()
    out = np.asarray(model.models[event].df(x, *row), dtype=float)
    for name in others:
        out = out * np.asarray(model.models[name].sf(x, *row), dtype=float)
    return float((half * weights).ravel() @ np.where(np.isnan(out), 0.0, out))


def test_a_law_made_by_the_user_whose_hazard_changes():
    """A kink in time that no one names: a hazard of 0.05 until 20 and one of
    ``late`` from then on, beside an ordinary Weibull. (With the sums over all
    nodes and every other one alone, some were passed up to 1e-4 out.)"""

    def law(late):
        def H(x, rate):
            return rate * (
                anp.minimum(x, 20.0) + late / 0.05 * anp.maximum(x - 20.0, 0.0)
            )

        return sp.CustomDistribution(
            f"changes to {late}", H, ["rate"], [(0, None)], (0, np.inf)
        )

    weibull = sp.Weibull.from_params([25.0, 1.4])
    for late in (0.01, 0.2, 1.0):
        other = law(late).from_params([0.05])
        model = sp.ParametricCompetingRisks.from_fitted(
            {"w": weibull, "o": other}
        )
        times = np.linspace(15.0, 60.0, 46)
        for t, found in zip(times, model.cif(times, "w")):
            exact = _against_time(model, "w", ["o"], t, cuts=[0.0, 20.0])
            assert found == pytest.approx(exact, rel=1e-10), (late, t)


@pytest.mark.parametrize("df", [2, 3])
def test_beside_a_spline(df):
    """A Royston-Parmar cause has a jump in the third slope at each knot."""
    x = sp.Weibull.random(60, 10, 2, random_state=1)
    spline = sp.RoystonParmar.fit(x, df=df)
    cause = sp.Weibull.from_params([12.0, 1.3])
    knots = np.exp(spline.knots)
    g = _integrand(cause, [spline])
    times = np.linspace(4.0, 25.0, 60)
    upper = np.asarray(cause.ff(times), dtype=float)
    found, settled = _in_one_look(upper, g, np.empty((60, 0)))
    known = np.tile(np.asarray(cause.ff(knots), dtype=float), (60, 1))
    exact, failed = _in_steps(upper, g, known)
    assert not failed.any()
    assert found[settled] == pytest.approx(exact[settled], rel=1e-11)


def test_a_positive_life_beside_one_on_the_whole_line():
    """The place where the positive one can begin to fail is a kink of the
    other's incidence, which no one names."""
    rng = np.random.default_rng(4)
    Z = rng.integers(0, 2, 150).astype(float)[:, None]
    a = np.abs(rng.normal(4.0, 5.0, 150))
    b = 9.0 * rng.weibull(1.1, 150)
    x, e = np.minimum(a, b), np.where(a < b, "n", "w").astype(object)
    model = sp.ParametricCompetingRisksRegression.fit(
        x, Z, e, model={"n": sp.NormalPH, "w": sp.WeibullPH}
    )
    row = np.array([[1.0]])
    for t in np.linspace(0.5, 15.0, 30):
        exact = _against_time(model, "n", ["w"], t, row, cuts=[0.0])
        found = float(model.cif(t, row, "n"))
        assert found == pytest.approx(exact, rel=1e-9)


def test_a_change_in_the_hazard_between_the_nodes():
    """At this age the sums over all nodes and over every other one agree,
    and both are 2e-4 out: 0.4711987."""
    change = sp.CustomDistribution(
        "Change",
        lambda x, a, b: a * x + b * anp.maximum(x - 20.0, 0.0),
        ["a", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    model = sp.ParametricCompetingRisks.from_fitted(
        {
            "k": sp.Weibull.from_params([30.0, 1.6]),
            "o": change.from_params([0.02, 0.05]),
        }
    )
    assert model.cif(38.50289595, "k") == pytest.approx(0.4712798, abs=1e-7)
