"""The distributions on counts between two whole counts.

Nothing fails there: ``sf``, ``ff`` and ``Hf`` hold steady at the count
below, and ``df`` and ``hf`` are 0. ``Geometric``, ``DiscreteWeibull``,
``NegativeBinomial``, ``BetaGeometric`` and ``Discretize`` ran on smoothly
instead (``Geometric.sf(0.5)`` was 0.84, where every unit still runs), and all
but ``Binomial`` had a mass between the counts. The references are sums of
exact fractions and scipy's own distributions, which step."""

from __future__ import annotations

from fractions import Fraction

import autograd
import autograd.numpy as anp
import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.parametric import (
    DiscreteParametricFitter,
    MixtureModel,
)

FAMILIES = {
    "Geometric": (sp.Geometric, [0.3]),
    "DiscreteWeibull": (sp.DiscreteWeibull, [0.8, 1.3]),
    "NegativeBinomial": (sp.NegativeBinomial, [2.0, 0.4]),
    "BetaGeometric": (sp.BetaGeometric, [6.0, 4.0]),
    "Discretize(Weibull)": (sp.Discretize(sp.Weibull), [4.0, 1.5]),
    "Discretize(Gamma)": (sp.Discretize(sp.Gamma), [2.0, 0.5]),
    "Poisson": (sp.Poisson, [3.0]),
    "Binomial": (sp.Binomial, [7, 0.4]),
}
HELD = ("sf", "ff", "Hf", "log_sf", "log_ff")
NONE = {"df": 0.0, "hf": 0.0, "log_df": -np.inf}
COUNTS = np.array([0.0, 1.0, 2.0, 3.0, 6.0, 40.0])

every_family = pytest.mark.parametrize("name", FAMILIES)


@every_family
def test_functions_hold_between_counts(name):
    dist, params = FAMILIES[name]
    for between in (
        COUNTS + 0.5,
        np.nextafter(COUNTS, np.inf),
        np.nextafter(COUNTS + 1.0, 0.0),
    ):
        for f in HELD:
            np.testing.assert_array_equal(
                getattr(dist, f)(between, *params),
                getattr(dist, f)(COUNTS, *params),
            )
        for f, none in NONE.items():
            np.testing.assert_array_equal(
                getattr(dist, f)(between, *params), none
            )


def test_the_values_are_those_of_exact_fractions():
    # 1 - 3/10 to the power of the cycles finished
    q = Fraction(7, 10)
    for t, cycles in [(0.5, 0), (1.0, 1), (2.9999999999999996, 2), (3.0, 3)]:
        assert float(sp.Geometric.sf(t, 0.3)) == pytest.approx(
            float(q**cycles), rel=1e-15
        )
    assert sp.Geometric.sf(0.5, 0.3) == 1.0


@pytest.mark.parametrize(
    "name, other",
    [
        ("Geometric", stats.geom(0.3)),
        ("NegativeBinomial", stats.nbinom(2, 0.4, loc=1)),
        ("BetaGeometric", None),
        ("Poisson", stats.poisson(3.0)),
        ("Binomial", stats.binom(7, 0.4)),
    ],
)
def test_scipy_steps_too(name, other):
    dist, params = FAMILIES[name]
    t = np.linspace(-1.3, 12.7, 141)
    if other is None:
        # P(T > k) = B(a, b + k) / B(a, b), by the product of its hazards
        a, b = (Fraction(int(v)) for v in params)
        sf = [Fraction(1)]
        for k in range(1, 14):
            sf.append(sf[-1] * (b + k - 1) / (a + b + k - 1))
        exact = [float(sf[max(int(np.floor(v)), 0)]) for v in t]
    else:
        exact = other.sf(t)
    np.testing.assert_allclose(dist.sf(t, *params), exact, rtol=1e-12)


@every_family
def test_the_ends(name):
    # as the Poisson has always had them
    dist, params = FAMILIES[name]
    ends = np.array([-np.inf, -2.5, -1.0, -0.5, np.inf, np.nan])
    sf = dist.sf(ends, *params)
    np.testing.assert_array_equal(sf, [1.0, 1.0, 1.0, 1.0, 0.0, np.nan])
    np.testing.assert_array_equal(dist.ff(ends, *params), 1.0 - sf)
    np.testing.assert_array_equal(
        dist.df(ends, *params), [0.0, 0.0, 0.0, 0.0, 0.0, np.nan]
    )
    np.testing.assert_array_equal(
        dist.Hf(ends, *params), [0.0, 0.0, 0.0, 0.0, np.inf, np.nan]
    )


@every_family
def test_shapes_and_containers(name):
    dist, params = FAMILIES[name]
    for f in ("sf", "df"):
        function = getattr(dist, f)
        assert np.ndim(function(2.5, *params)) == 0
        assert isinstance(function(2.5, *params), float)
        both = function([[2.0, 2.5]], *params)
        assert both.shape == (1, 2)
        np.testing.assert_array_equal(both[0], function([2.0, 2.5], *params))
        assert both[0, 0] == function(2, *params)


def _fitted(name, **options):
    dist, params = FAMILIES[name]
    x = np.asarray(dist.random(150, *params, random_state=11), dtype=float)
    x, c = np.minimum(x, 6.0), (x > 6.0).astype(int)
    if options.get("zi"):
        x, c = np.append(np.zeros(20), x), np.append(np.zeros(20, int), c)
    return quietly(dist.fit, x, c=c, **options)


@pytest.mark.parametrize("options", [{}, {"lfp": True}, {"zi": True}])
@pytest.mark.parametrize("name", [n for n in FAMILIES if n != "Binomial"])
def test_fitted_models(name, options):
    if options.get("zi") and name == "Poisson":
        pytest.skip("a Poisson has its own mass at 0")
    model = _fitted(name, **options)
    k = np.array([0.0, 1.0, 2.0, 5.0])
    for f in ("sf", "ff", "Hf"):
        held = getattr(model, f)
        np.testing.assert_array_equal(held(k + 0.5), held(k))
    assert np.all(model.df(k + 0.5) == 0) and np.all(model.hf(k + 0.5) == 0)
    np.testing.assert_array_equal(model.cs(k + 0.5, 2.0), model.cs(k, 2.0))
    np.testing.assert_array_equal(model.cb(k[1:] + 0.5), model.cb(k[1:]))
    np.testing.assert_array_equal(
        model.cs_cb(k[1:] + 0.5, 2.0), model.cs_cb(k[1:], 2.0)
    )


@pytest.mark.parametrize("method", ["lr", "bootstrap", "bca"])
@pytest.mark.parametrize("name", ["Geometric", "DiscreteWeibull"])
def test_every_bound_holds_too(name, method):
    model = _fitted(name)
    kw = {} if method == "lr" else dict(n_boot=20, random_state=1)
    bounds = [
        quietly(model.cb, np.array(x), method=method, **kw)
        for x in ([2.0, 5.0], [2.5, 5.9])
    ]
    np.testing.assert_array_equal(*bounds)


def test_mixtures_and_hazard_ratios():
    x = np.concatenate(
        [
            sp.Geometric.random(80, p, random_state=s)
            for s, p in enumerate((0.5, 0.05))
        ]
    )
    models = [
        quietly(MixtureModel(dist=sp.Geometric, m=2).fit, x),
        sp.Geometric.from_params([0.2], hr=2.5),
        sp.DiscreteWeibull.from_params([0.9, 1.4], hr=0.4, lfp_p=0.7, f0=0.1),
    ]
    k = np.array([0.0, 1.0, 4.0])
    for model in models:
        for f in ("sf", "ff", "Hf"):
            held = getattr(model, f)
            np.testing.assert_array_equal(held(k + 0.5), held(k))
        assert np.all(model.df(k + 0.5) == 0)


@every_family
def test_what_is_asked_of_counts_does_not_move(name):
    # (sums over the whole counts, whose values are as they were)
    dist, params = FAMILIES[name]
    model = dist.from_params(params)
    k = np.arange(0.0, 200_000.0)
    mass = dist.df(k, *params)
    np.testing.assert_allclose(model.mean(), mass @ k, rtol=1e-6)
    np.testing.assert_allclose(
        model.var(), mass @ (k - mass @ k) ** 2, rtol=1e-4
    )
    after = dist.sf(k, *params)
    np.testing.assert_allclose(
        model.mrl(2.0), after[2:].sum() / after[2], rtol=1e-6
    )
    # half a cycle in, half of it is over
    np.testing.assert_allclose(model.mrl(2.5), model.mrl(2.0) - 0.5, rtol=1e-6)
    u = np.array([0.1, 0.5, 0.95])
    q = model.qf(u)
    assert np.all(q == np.floor(q))
    assert np.all(model.ff(q) >= u) and np.all(model.ff(q - 0.5) < u)
    draws = model.random(50, random_state=1)
    assert np.all(draws == np.floor(draws))


@every_family
def test_a_fits_derivatives_are_in_the_parameters(name):
    # Those at a whole count are the formulas' own; between two the value is
    # that of the count below, so its derivatives are too.
    dist, params = FAMILIES[name]
    if name == "Binomial":
        pytest.skip("n is not differentiated")

    def total(p, x):
        return anp.sum(dist.sf(x, *p))

    slope = autograd.grad(total)
    k = np.array([1.0, 2.0, 5.0])
    p = np.array(params, dtype=float)
    np.testing.assert_array_equal(slope(p, k + 0.5), slope(p, k))
    assert np.all(np.isfinite(slope(p, k)))
    assert np.all(
        autograd.grad(lambda p: anp.sum(dist.df(k + 0.5, *p)))(p) == 0
    )


def test_a_distribution_of_ones_own_holds_too():
    class Thirds(DiscreteParametricFitter):
        """Uniform on 1, 2 and 3, by formulas right at those only."""

        def sf(self, x, p):
            return np.clip(1.0 - x / 3.0, 0.0, 1.0)

        def df(self, x, p):
            return np.where((x >= 1.0) & (x <= 3.0), 1.0 / 3.0, 0.0)

    dist = Thirds(
        name="Thirds",
        k=1,
        bounds=((0, 1),),
        support=(0, np.inf),
        parameter_names=["p"],
        param_map={"p": 0},
        plot_x_scale="linear",
    )
    x = [0.9, 1.0, 1.9, 2.0, 3.5]
    np.testing.assert_allclose(dist.sf(x, 0.5), [1, 2 / 3, 2 / 3, 1 / 3, 0])
    np.testing.assert_allclose(dist.df(x, 0.5), [0, 1 / 3, 0, 1 / 3, 0])


def test_the_two_that_are_not_on_counts():
    # an outcome is refused between 0 and 1, and a fixed probability is the
    # same at every age
    with pytest.raises(ValueError, match="x = 0 and x = 1 only"):
        sp.Bernoulli.sf(0.5, 0.3)
    np.testing.assert_array_equal(
        sp.FixedEventProbability.sf([0.0, 0.5, 7.0], 0.3), 0.7
    )
