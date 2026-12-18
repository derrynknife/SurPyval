"""The cumulative incidence of ``ParametricCompetingRisks`` calls a plain
distribution's formulas without its checks, the functions its ``qf`` and
``sf`` reach after them (#1695): the same values, bit for bit, as over the
models' own functions, and the models' own functions for any cause that
is not a plain continuous distribution.

A vector call integrates each time on its own but shares the integrand's
evaluations over every time (#1898): each time's value is its single
call's, bit for bit, against the closed forms of exponential causes and of
Weibull causes with a common shape, and an integral stopped before its
target warns."""

import functools
import warnings

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

import surpyval as sp
from surpyval.univariate.competing_risks import (
    ParametricCompetingRisks,
    ParametricCompetingRisksRegression,
    _assembly,
)
from surpyval.univariate.competing_risks._assembly import (
    incidence_on_probability_scale,
)
from surpyval.univariate.competing_risks.parametric import (
    parametric_competing_risks as pcr,
)
from surpyval.univariate.parametric.distributions.weibull import Weibull_


def _reference(model, t, event):
    """The incidence over the causes' own ``qf`` and ``sf``, as before
    #1695."""
    cause = model.models[event]
    others = [model.models[k] for k in model.causes if k != event]
    t = np.atleast_1d(np.asarray(t, dtype=float))
    tops = np.asarray(cause.ff(t), dtype=float)
    tops = np.where(np.isinf(t), pcr._ff_limit(cause), tops)
    tops = np.clip(tops, 0.0, 1.0)
    out = np.zeros(t.shape)
    todo = tops > 0
    out[todo] = [
        incidence_on_probability_scale(
            np.array([top]),
            cause.qf,
            [m.sf for m in others],
            [1.0 - pcr._ff_limit(m) for m in others],
            pcr._known_points(cause, others),
        )[0]
        for top in tops[todo]
    ]
    return out


# Each kind of cause the integrand meets: smooth (Weibull); a heavy tail
# (LogNormal); an infinite density at 0 (a Weibull of shape 0.6); an
# infinite quantile above lfp_p (a cure fraction); a bounded support,
# whose survival has a kink (Uniform, Beta); a Gumbel's double-exponential
# tail; and an ExpoWeibull.
PAIRS = {
    "weibull": (sp.Weibull.from_params([10.0, 1.5]), [0.3, 4.0, 15.0, 80.0]),
    "lognormal": (sp.LogNormal.from_params([2.0, 2.5]), [0.3, 4.0, 80.0]),
    "shape_below_1": (sp.Weibull.from_params([12.0, 0.6]), [0.3, 15.0]),
    "cure": (sp.Weibull.from_params([8.0, 2.0], lfp_p=0.7), [4.0, 80.0]),
    "normal_uniform": (sp.Normal.from_params([5.0, 4.0]), [2.0, 50.0]),
    "gumbel": (sp.Gumbel.from_params([3.0, 4.0]), [1.0, 5.0]),
    "expo_weibull": (sp.ExpoWeibull.from_params([5.0, 0.8, 0.7]), [50.0]),
}
OTHER = {
    "normal_uniform": sp.Uniform.from_params([0.5, 6.0]),
    "gumbel": sp.Gumbel.from_params([2.0, 1.0]),
}


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_the_incidence_is_the_same_bit_for_bit(name):
    cause, times = PAIRS[name]
    other = OTHER.get(name, sp.Weibull.from_params([14.0, 2.2]))
    model = ParametricCompetingRisks.from_fitted({"k": cause, "o": other})
    for event in ("k", "o"):
        # one time (each step of a likelihood-ratio search) and several
        for t in times:
            np.testing.assert_array_equal(
                np.atleast_1d(model.cif(t, event)),
                _reference(model, t, event),
            )
        np.testing.assert_array_equal(
            model.cif(np.array(times), event), _reference(model, times, event)
        )


@pytest.mark.parametrize("name", ["normal_uniform", "gumbel", "expo_weibull"])
def test_no_warning_from_the_integral(name):
    cause, times = PAIRS[name]
    other = OTHER.get(name, sp.Weibull.from_params([14.0, 2.2]))
    model = ParametricCompetingRisks.from_fitted({"k": cause, "o": other})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for event in ("k", "o"):
            for t in times:
                model.cif(t, event)


@pytest.mark.parametrize(
    "model",
    [
        sp.Weibull.from_params([10.0, 0.6]),
        sp.Normal.from_params([-2.0, 3.0]),
        sp.Uniform.from_params([0.5, 6.0]),
        sp.Beta.from_params([2.0, 3.0]),
        sp.Gumbel.from_params([-3.0, 4.0]),
        sp.LogNormal.from_params([2.0, 2.5]),
        sp.Gamma.from_params([0.4, 1.0]),
    ],
    ids=lambda m: type(m.dist).__name__,
)
def test_a_plain_distribution_takes_its_formula(model):
    u = np.array([0.0, 1e-300, 1e-10, 0.3, 0.5, 1 - 1e-16, 1.0])
    x = np.array([-np.inf, -5.0, -0.0, 0.0, 1e-300, 0.7, 3.0, 1e300, np.inf])
    fast = pcr._formula(model, "qf")
    assert fast != model.qf
    with np.errstate(all="ignore"):
        np.testing.assert_array_equal(fast(u), model.qf(u))
        got, want = pcr._formula(model, "sf")(x), model.sf(x)
    np.testing.assert_array_equal(got, want)
    assert np.array_equal(np.signbit(got), np.signbit(want))


def _offset():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Weibull.fit(
            np.arange(3.0, 20.0), offset=True, fixed={"beta": 2.0}
        )


class _NotParametric:
    """A stand-in for a cause that is not a ``Parametric``."""

    def qf(self, p):
        return -np.log1p(-np.asarray(p))

    def sf(self, x):
        return np.exp(-np.asarray(x))


def _halve(f):
    @functools.wraps(f)
    def wrapper(self, x, *params):
        return f(self, x, *params) / 2

    return wrapper


class _DecoratedWeibull(Weibull_):
    """A distribution whose functions decorate its parent's: it copies
    the parent's unchecked pair, whose formula skips the decorator."""

    sf = _halve(Weibull_.sf)
    qf = _halve(Weibull_.qf)


def _instance_override():
    model = sp.Weibull.from_params([10.0, 1.5])
    dist = Weibull_("Weibull")
    dist.sf = lambda x, *params: np.ones_like(np.asarray(x, float))
    dist.qf = lambda u, *params: np.zeros_like(np.asarray(u, float))
    model.dist = dist
    return model


@pytest.mark.parametrize(
    "kind, build",
    [
        ("hazard ratio", lambda: sp.Weibull.from_params([10.0, 1.5], hr=2)),
        ("offset", _offset),
        ("cure", lambda: sp.Weibull.from_params([10.0, 1.5], lfp_p=0.7)),
        (
            "zero-inflation",
            lambda: sp.Weibull.from_params([10.0, 1.5], f0=0.1),
        ),
        ("discrete", lambda: sp.Geometric.from_params([0.3])),
        ("not Parametric", lambda: _NotParametric()),
        (
            "decorated subclass",
            lambda: _DecoratedWeibull("W").from_params([10.0, 1.5]),
        ),
        ("set on the instance", _instance_override),
    ],
)
def test_any_other_cause_takes_its_own_functions(kind, build):
    model = build()
    for name in ("qf", "sf"):
        assert pcr._formula(model, name) == getattr(model, name), kind


# Times unsorted, repeated, at 0, in the far tail and infinite.
TIMES_1898 = np.array([7.0, 0.3, 7.0, 0.0, 2.5, 0.3, 40.0, 1e3, np.inf, 1.1])


def _closed_form_1898(rate, total, t):
    """CIF_k(t) of causes with proportional hazards: the cause's share
    ``rate / total`` of the all-cause failure probability
    ``1 - exp(-total t)`` (``t`` already on the hazards' scale)."""
    return rate / total * -np.expm1(-total * t)


@pytest.mark.parametrize(
    "rates", [(0.2, 0.05), (1.0, 2.0, 0.5)], ids=["two", "three"]
)
def test_issue_1898_exponential_causes_have_the_closed_form(rates):
    model = ParametricCompetingRisks.from_fitted(
        {k: sp.Exponential.from_params([r]) for k, r in enumerate(rates)}
    )
    total = sum(rates)
    for k, rate in enumerate(rates):
        got = model.cif(TIMES_1898, k)
        np.testing.assert_allclose(
            got,
            _closed_form_1898(rate, total, TIMES_1898),
            rtol=1e-10,
            atol=0,
        )
        # each time its single call's value, bit for bit
        single = np.array([model.cif(t, k) for t in TIMES_1898])
        np.testing.assert_array_equal(got, single)


def test_issue_1898_weibull_causes_with_a_common_shape():
    # h_k = beta t^(beta - 1) / alpha_k^beta: proportional hazards, the
    # cause's share alpha_k^-beta of their sum.
    beta, alphas = 1.7, (10.0, 6.0)
    model = ParametricCompetingRisks.from_fitted(
        {k: sp.Weibull.from_params([a, beta]) for k, a in enumerate(alphas)}
    )
    shares = [a**-beta for a in alphas]
    total = sum(shares)
    for k, share in enumerate(shares):
        got = model.cif(TIMES_1898, k)
        np.testing.assert_allclose(
            got,
            _closed_form_1898(share, total, TIMES_1898**beta),
            rtol=1e-10,
            atol=0,
        )
        single = np.array([model.cif(t, k) for t in TIMES_1898])
        np.testing.assert_array_equal(got, single)


def test_issue_1898_regression_pairs_are_their_single_calls():
    rng = np.random.default_rng(3)
    n = 120
    Z = rng.normal(size=(n, 1))
    t_a = 10 * rng.weibull(2.0, n) * np.exp(-0.4 * Z[:, 0])
    t_b = rng.exponential(15, n)
    x = np.minimum(t_a, t_b)
    e = np.where(t_a < t_b, "a", "b").astype(object)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricCompetingRisksRegression.fit(x, Z, e)
    t = np.array([3.0, 0.5, 3.0, 12.0, 0.0, 40.0])
    rows = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [-0.5]])
    for k in ("a", "b"):
        got = model.cif(t, rows, k)
        single = np.array(
            [model.cif(ti, row[None, :], k) for ti, row in zip(t, rows)]
        )
        np.testing.assert_array_equal(got, single)
        np.testing.assert_array_equal(got[0], got[2])


def test_issue_1898_a_vector_call_shares_the_evaluations():
    # Two exponential causes, rates 1 and 2: each of 200 times is
    # integrated on its own, but the integrand is called once a step over
    # every time, not once a node a time.
    calls = []

    def quantile(p):
        calls.append(np.size(p))
        return -np.log1p(-p)

    t = np.linspace(0.01, 5.0, 200)
    got = incidence_on_probability_scale(
        -np.expm1(-t), quantile, [lambda s: np.exp(-2 * s)]
    )
    np.testing.assert_allclose(got, -np.expm1(-3 * t) / 3, rtol=1e-11)
    assert len(calls) < 200


def test_issue_1898_an_integral_stopped_at_its_limit_warns(monkeypatch):
    # Starved: no subinterval may be split. Each point's value is then the
    # rule's first estimate, which must not be returned silently.
    monkeypatch.setattr(_assembly, "_LIMIT", 1)
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": sp.Weibull.from_params([10.0, 2.0]),
            "b": sp.LogNormal.from_params([2.5, 0.6]),
        }
    )
    with pytest.warns(IntegrationWarning, match=r"at 3 of 3 point\(s\)"):
        model.cif(np.array([2.0, 8.0, 30.0]), "a")
    with pytest.warns(IntegrationWarning, match="limit of 1 subintervals"):
        incidence_on_probability_scale(
            np.array([0.5]),
            lambda p: -np.log1p(-p),
            [lambda s: np.exp(-2 * s)],
        )


def test_issue_1898_an_integral_that_settles_does_not_warn():
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": sp.Weibull.from_params([10.0, 2.0]),
            "b": sp.LogNormal.from_params([2.5, 0.6]),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.cif(np.linspace(0.0, 60.0, 50), "a")
