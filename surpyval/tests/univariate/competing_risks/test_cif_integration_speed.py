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
from collections.abc import Callable

import numpy as np
import pytest
from scipy.integrate import quad_vec

import surpyval as sp
from surpyval.life_models import GeneralLogLinear as GLL
from surpyval.life_models import Power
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
from surpyval.univariate.competing_risks.regression import (
    parametric_competing_risks_regression as pcrr,
)
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.univariate.regression.kinds import ACCELERATED_LIFE


@pytest.fixture
def in_steps(monkeypatch):
    """The adaptive rule alone, as where the fixed rule that is made before
    it (``test_cif_in_one_look.py``) settles no point."""
    monkeypatch.setattr(
        _assembly,
        "_in_one_look",
        lambda upper, *args: (
            np.full(upper.shape, np.nan),
            np.zeros(upper.shape, dtype=bool),
        ),
    )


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
    ],
)
def test_any_other_cause_takes_its_own_functions(kind, build):
    model = build()
    for name in ("qf", "sf"):
        assert pcr._formula(model, name) == getattr(model, name), kind


def test_a_cause_with_functions_put_on_its_distribution_takes_those():
    # (they are of the class that the object has then, whose formula is the
    # user's)
    model, p = _instance_override(), np.array([0.1, 0.5, 0.9])
    x = np.array([1.0, 10.0, 40.0])
    assert pcr._formula(model, "sf")(x).tolist() == [1.0] * 3
    assert model.sf(x).tolist() == [1.0] * 3
    assert pcr._formula(model, "qf")(p).tolist() == [0.0] * 3
    assert model.qf(p).tolist() == [0.0] * 3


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


@pytest.mark.usefixtures("in_steps")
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
    with pytest.warns(RuntimeWarning, match=r"at 3 of 3 point\(s\)"):
        model.cif(np.array([2.0, 8.0, 30.0]), "a")
    with pytest.warns(RuntimeWarning, match="limit of 1 subintervals"):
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


def _warned(call):
    """The incidence warning ``call`` raised, or None."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    found = [
        w
        for w in caught
        if "cumulative incidence's integral" in str(w.message)
    ]
    return found[0] if found else None


@pytest.mark.usefixtures("in_steps")
def test_issue_1898_the_warning_counts_the_points_that_stopped(monkeypatch):
    # A limit that some points' integrals reach and others do not: the
    # warning counts exactly the points whose single call warns.
    monkeypatch.setattr(_assembly, "_LIMIT", 4)
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": sp.Weibull.from_params([10.0, 2.0]),
            "b": sp.LogNormal.from_params([2.5, 0.6]),
        }
    )
    t = np.array([0.01, 0.1, 1.0, 2.0, 8.0, 30.0, 100.0])
    alone = [_warned(lambda v=v: model.cif(v, "a")) is not None for v in t]
    stopped = sum(alone)
    assert 0 < stopped < t.size
    found = _warned(lambda: model.cif(t, "a"))
    assert found is not None
    assert found.category is RuntimeWarning
    assert f"at {stopped} of {t.size} point(s)" in str(found.message)


def _one_at_a_time(f):
    """``f`` evaluated value by value, as dev evaluated the integrand (one
    node a call)."""

    def g(v):
        v = np.asarray(v, dtype=float)
        return np.array(
            [np.asarray(f(v[i : i + 1])).ravel()[0] for i in range(v.size)]
        )

    return g


# Causes whose quantile or survival is solved for by an iteration that stops
# on the whole call, so that it is asked for one node at a time, and the
# times to integrate to (each node is a solve, so few of them; at 25 and
# 25.713 the InverseGaussian's vector call was not its single calls when
# the nodes were asked for together).
SOLVED_1898 = {
    "inverse_gaussian": (
        sp.InverseGaussian.from_params([10.0, 20.0]),
        [25.0, 25.713],
    ),
    "hypoexponential": (sp.Hypoexponential.from_params([0.5, 1.5]), [3.0]),
    "generalized_gamma": (
        sp.GeneralizedGamma.from_params([2.0, 0.5, 1.5]),
        [3.0, 25.0],
    ),
    "large_shape_gamma": (
        sp.Gamma.from_params([150.0, 10.0]),
        [15.0, 25.0],
    ),
}


def _fitted(fitter, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(**kwargs)


def _regression(fitter, q=5):
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(80, q))
    x = 10 * rng.weibull(2.0, 80) * np.exp(-0.1 * Z.sum(axis=1)) + 0.1
    return _fitted(fitter, x=x, Z=Z)


#: A covariate row of :func:`_regression`: with several covariates its
#: product with the coefficients can round differently beside other rows.
ROW_1898 = np.array([[1.3, -0.7, 0.21, 0.9, -1.1]])


# At least one of each distribution whose evaluations are shared, at more
# than one shape where it matters, then what a model adds to one.
SHARED_1898: dict[str, list[tuple]] = {
    "BirnbaumSaunders": [(0.5, 10.0), (3.0, 1.0)],
    "Exponential": [(0.2,)],
    "ExpoWeibull": [(10.0, 2.0, 0.5), (10.0, 0.5, 20.0), (1.0, 0.3, 300.0)],
    "Gamma": [(0.05, 1.0), (3.0, 1.0), (50.0, 2.0), (99.9, 2.0)],
    "Gompertz": [(0.1, 0.2), (-0.1, 0.2)],
    "Gumbel": [(10.0, 2.0)],
    "GumbelLEV": [(10.0, 2.0)],
    "LogLogistic": [(10.0, 0.7), (10.0, 3.0)],
    "LogNormal": [(1.0, 0.5), (3.0, 2.0)],
    "Logistic": [(10.0, 2.0)],
    "Normal": [(10.0, 2.0)],
    "Rayleigh": [(3.0,)],
    "Uniform": [(2.0, 9.0)],
    "Weibull": [(10.0, 0.5), (10.0, 3.0)],
}
SHARED_MODELS_1898: dict[str, Callable] = {
    **{
        f"{name}{params}": functools.partial(
            getattr(sp, name).from_params, list(params)
        )
        for name, points in SHARED_1898.items()
        for params in points
    },
    "offset": _offset,
    "cure": lambda: sp.Weibull.from_params([10.0, 1.5], lfp_p=0.7),
    "zero-inflation": lambda: sp.Weibull.from_params([10.0, 1.5], f0=0.1),
    **{
        name: functools.partial(_regression, getattr(sp, name))
        for name in (
            "ExponentialPH",
            "GammaPH",
            "GumbelPH",
            "WeibullPH",
            "GammaAFT",
            "LogNormalAFT",
            "LogisticPO",
            "NormalPO",
            "WeibullPO",
            "ExponentialAH",
        )
    },
    # (an accelerated life model at one row is its distribution, #1956)
    **{
        f"{name}, accelerated life": functools.partial(
            _regression, sp.AcceleratedLife(getattr(sp, name), GLL)
        )
        for name in ("Exponential", "Gamma", "LogNormal", "Normal", "Weibull")
    },
}


def test_every_shared_family_is_checked():
    assert sorted(SHARED_1898) == sorted(_assembly._ELEMENTWISE)


@pytest.mark.parametrize("name", SHARED_MODELS_1898)
def test_a_shared_cause_gives_each_value_the_same_alone(name):
    # What the sharing rests on: a node's value is, bit for bit, the one
    # it has asked alone, into both tails.
    model = SHARED_MODELS_1898[name]()
    assert _assembly.shares_evaluations(model)
    if isinstance(model, sp.Parametric):
        qf, sf = model.qf, model.sf
        alone_qf, alone_sf = qf, sf
    else:
        # (as the regression's incidence takes them, against qf itself)
        qf = pcrr._quantile_at(model, ROW_1898)
        alone_qf = functools.partial(model.qf, Z=ROW_1898)
        if model.kind == ACCELERATED_LIFE:
            # (its ``qf`` is solved for: compared to its tolerance below)
            alone_qf = qf
        sf = pcrr._survival_at(model, ROW_1898)
        alone_sf = functools.partial(model.sf, Z=ROW_1898)
    rng = np.random.default_rng(1898)
    p = rng.permutation(
        np.concatenate(
            [
                rng.uniform(0, 1, 100),
                10 ** -rng.uniform(1, 300, 40),
                1 - 10 ** -rng.uniform(1, 15, 30),
                [0.0, 0.5, 1.0],
            ]
        )
    )
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = np.asarray(qf(p), dtype=float)
        # (the times the integral asks for, and some past them)
        x = np.concatenate([q, 3.0 * q[:40], [0.0, 1e300, np.inf]])
        np.testing.assert_array_equal(q, _one_at_a_time(alone_qf)(p))
        np.testing.assert_array_equal(sf(x), _one_at_a_time(alone_sf)(x))


@pytest.mark.parametrize("name", ["Exponential", "LogNormal", "Weibull"])
def test_an_accelerated_life_quantile_is_the_solved_one(name):
    # #1956: at one row the distribution's own quantile, where ``qf``
    # solves for it to a relative 1e-12.
    model = _regression(sp.AcceleratedLife(getattr(sp, name), GLL))
    p = np.array([0.0, 1e-9, 0.01, 0.3, 0.5, 0.9, 1 - 1e-9, 1.0])
    np.testing.assert_allclose(
        pcrr._quantile_at(model, ROW_1898)(p),
        model.qf(p, ROW_1898),
        rtol=1e-11,
    )


@pytest.mark.parametrize("model", ["additive", "accelerated"])
def test_issue_1956_regression_causes_with_a_closed_form(model):
    # Constant hazards h_a and h_b at a row: the incidence of a cause is
    # h_k / h (1 - exp(-h t)). Each asked for many nodes at once: an
    # additive hazards cause was asked for one a call (0.25 s an
    # incidence, 200 s a likelihood-ratio band), an accelerated life one
    # solved for each of them too (2 s an incidence).
    rng = np.random.default_rng(1956)
    Z = rng.uniform(0.5, 1.5, (150, 1))
    t_a = rng.exponential(10 / (1 + Z[:, 0]))
    t_b = rng.exponential(12, 150)
    fitter = {
        "additive": sp.ExponentialAH,
        "accelerated": sp.AcceleratedLife(sp.Exponential, Power),
    }[model]
    fitted = _fitted(
        ParametricCompetingRisksRegression,
        x=np.minimum(t_a, t_b),
        Z=Z,
        e=np.where(t_a < t_b, "a", "b").astype(object),
        model=fitter,
    )
    for m in fitted.models.values():
        assert _assembly.shares_evaluations(m)
    t = np.array([0.1, 2.0, 9.0, 60.0])
    for z in (0.6, 1.0, 1.4):
        at = np.array([[z]])
        h = {
            k: float(m.hf(np.array([1.0]), at)[0])
            for k, m in fitted.models.items()
        }
        total = sum(h.values())
        for k in "ab":
            np.testing.assert_allclose(
                fitted.cif(t, at, k),
                -h[k] / total * np.expm1(-total * t),
                rtol=1e-11,
            )


def test_issue_1956_a_row_outside_an_additive_causes_support():
    # lambda + beta'Z < 0: no closed form, and ``sf`` and ``qf`` are asked
    # as the model answers them there (nan).
    model = _regression(sp.ExponentialAH, 1)
    rate, beta = model.params
    at = np.array([[-2.0 * rate / beta]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for got, want in (
            (pcrr._survival_at(model, at), model.sf),
            (pcrr._quantile_at(model, at), model.qf),
        ):
            v = np.array([0.2, 0.7])
            np.testing.assert_array_equal(got(v), want(v, at))


@pytest.mark.parametrize(
    "build",
    [
        *(lambda m=m: m for m, _ in SOLVED_1898.values()),
        lambda: sp.Gamma.from_params([100.0, 2.0]),
        lambda: sp.Beta.from_params([2.0, 3.0]),
        lambda: sp.GeneralizedF.from_params([1.0, 0.5, 1.0, 1.0]),
        lambda: sp.Geometric.from_params([0.3]),
        lambda: _NotParametric(),
        lambda: _DecoratedWeibull("W").from_params([10.0, 1.5]),
        _instance_override,
        lambda: _regression(sp.WeibullAH),
        # (solved for: a small hazard ratio, a baseline with no closed form)
        lambda: sp.LogNormal.from_params([1.0, 0.5], hr=0.01),
        lambda: _regression(sp.PH(sp.ExpoWeibull), 1),
    ],
)
def test_any_other_cause_is_asked_one_value_at_a_time(build):
    model = build()
    assert not _assembly.shares_evaluations(model)
    sizes = []

    def f(v):
        sizes.append(np.size(v))
        return np.asarray(v) + 1.0

    v = np.array([0.3, 0.1, 0.7])
    np.testing.assert_array_equal(
        _assembly.integrand_function(model, f)(v), v + 1.0
    )
    assert sizes == [1, 1, 1]
    weibull = sp.Weibull.from_params([10.0, 1.5])
    assert _assembly.integrand_function(weibull, f) is f


class _InRangeOnly:
    """A cause (normal, 30 and 1) whose ``qf`` takes a probability in
    [0, 1] only, as a model a user brings may."""

    def __init__(self):
        self._model = sp.Normal.from_params([30.0, 1.0])

    def __getattr__(self, name):
        return getattr(self._model, name)

    def qf(self, p):
        p = np.asarray(p, dtype=float)
        if np.any((p < 0) | (p > 1)):
            raise ValueError("a probability outside [0, 1]")
        return self._model.qf(p)


STEEP_1898 = {
    "cure": lambda: sp.Normal.from_params([30.0, 1.0], lfp_p=0.7),
    "offset": lambda: sp.LogNormal.from_params([3.4, 0.03], gamma=2.0),
    "mass at 0": lambda: sp.LogNormal.from_params([3.4, 0.03], f0=1e-3),
    "raises outside [0, 1]": _InRangeOnly,
}


@pytest.mark.parametrize("name", STEEP_1898)
def test_a_cause_is_asked_for_probabilities_in_0_to_1_only(name):
    # The other cause leaves one end of the integral many decades deep and
    # the other a few: the shallow end is not sampled past its own range,
    # where the cause's qf warned of (or refused) probabilities outside
    # [0, 1] that the integral did not use.
    model = ParametricCompetingRisks.from_fitted(
        {"a": STEEP_1898[name](), "b": sp.Exponential.from_params([1.0])}
    )
    times = [5.0, 12.0, 20.0, 29.0, 33.0, 60.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        single = [model.cif(t, "a") for t in times]
        np.testing.assert_array_equal(model.cif(times, "a"), single)


def test_issue_1898_chunks_change_no_value(monkeypatch):
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": sp.Weibull.from_params([10.0, 2.0]),
            "b": sp.LogNormal.from_params([2.5, 0.6]),
        }
    )
    t = np.linspace(0.0, 60.0, 23)
    whole = model.cif(t, "a")
    monkeypatch.setattr(_assembly, "_CHUNK", 5)
    np.testing.assert_array_equal(model.cif(t, "a"), whole)


def _fidelity_integrands():
    """Integrands that take scipy's quad_vec through each of its paths:
    end singularities, steps, NaN and inf at a node, oscillation, a hidden
    spike, extreme scales, and breakpoints repeated or out of range."""
    return [
        (lambda w: 1.0 / (1e-4 + (w - 0.3) ** 2), 0.0, 1.0, None),
        (lambda w: w**-0.5, 0.0, 1.0, None),
        (lambda w: np.log(w), 0.0, 1.0, None),
        (lambda w: np.where(w < 0.37, 1.0, 0.0), 0.0, 1.0, None),
        (lambda w: np.where(w < 0.37, 1.0, 0.0), 0.0, 1.0, [0.37]),
        (lambda w: np.where(w == 0.5, np.nan, np.exp(-w)), 0.0, 1.0, None),
        (lambda w: np.where(w == 0.25, np.inf, w), 0.0, 0.5, None),
        (lambda w: 0.0 * w, 0.0, 1.0, None),
        (lambda w: np.sin(200 * w), 0.0, 1.0, None),
        (lambda w: np.sin(1 / (w + 1e-3)), 0.0, 1.0, None),
        (lambda w: np.exp(-w * w), -2.0, 3.0, [0.0, 1.0, 1.0, 5.0]),
        (lambda w: np.abs(w - np.floor(w) - 0.5), 0.0, 4.0, [1, 2, 3]),
        (
            lambda w: np.exp(-(((w - 0.123456) / 1e-7) ** 2)),
            0.0,
            1.0,
            None,
        ),
        (lambda w: 1e300 * np.exp(w), 0.0, 1.0, None),
        (lambda w: 1e-310 * np.exp(w), 0.0, 1.0, None),
    ]


@pytest.mark.parametrize(
    "limit, epsabs, epsrel",
    [
        (2000, 1e-13, 1e-11),
        (50, 1e-13, 1e-11),
        (3, 1e-13, 1e-11),
        (1, 1e-13, 1e-11),
        (2000, 0.0, 1e-11),
        (2000, "graded", 1e-6),
    ],
)
def test_issue_1898_the_shared_integrator_is_scipys_quad_vec(
    monkeypatch, limit, epsabs, epsrel
):
    # Every job of one mixed batch is scipy's quad_vec on that job alone:
    # the same value bit for bit, the same subintervals, and failed exactly
    # where scipy's status is 1 (the limit) or 3 (not finite).
    monkeypatch.setattr(_assembly, "_LIMIT", limit)
    cases = _fidelity_integrands()
    funcs = [c[0] for c in cases]
    eps = (
        np.geomspace(1e-14, 1e-2, len(cases))
        if epsabs == "graded"
        else np.full(len(cases), epsabs)
    )

    def batch(job, w):
        out = np.empty(w.shape)
        for j in np.unique(job):
            at = job == j
            out[at] = funcs[j](w[at])
        return out

    with np.errstate(all="ignore"):
        got = _assembly._quad_vec_points(
            batch,
            np.array([c[1] for c in cases], dtype=float),
            np.array([c[2] for c in cases], dtype=float),
            [c[3] for c in cases],
            eps,
            epsrel,
        )
    statuses = set()
    for j, (f, a, b, points) in enumerate(cases):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value, _, info = quad_vec(
                lambda w, f=f: np.array([f(np.array([w]))[0]]),
                a,
                b,
                epsabs=float(eps[j]),
                epsrel=epsrel,
                norm="max",
                limit=limit,
                points=points,
                full_output=True,
            )
        value = float(np.asarray(value)[0])
        statuses.add(info.status)
        assert value == got.value[j] or (
            np.isnan(value) and np.isnan(got.value[j])
        ), j
        assert got.failed[j] == (info.status in (1, 3)), (j, info.status)
        assert [
            tuple(map(float, z)) for z in np.asarray(info.intervals)
        ] == got.intervals[j], j
    # every status is reached somewhere: 0 and 3 everywhere, 1 at the
    # low limits and 2 (the rounding floor) with no absolute tolerance
    want = {2000: {0, 3}, 50: {0, 1, 3}, 3: {0, 1, 3}, 1: {1}}[limit]
    if epsabs == 0.0:
        want = {0, 1, 2, 3}
    assert statuses == want


@pytest.mark.usefixtures("in_steps")
@pytest.mark.parametrize("name", sorted(PAIRS) + sorted(SOLVED_1898))
def test_issue_1898_the_incidence_is_the_one_point_rule_bit_for_bit(name):
    # The incidence of a vector call against the integral as it was before
    # #1898 (one point a call over scipy's quad_vec, the integrand one node
    # a call): the same value at every time, bit for bit.
    from surpyval.tests.univariate.competing_risks import (
        _incidence_reference as reference,
    )

    if name in PAIRS:
        cause, times = PAIRS[name]
        other = OTHER.get(name, sp.Weibull.from_params([14.0, 2.2]))
    else:
        cause, times = SOLVED_1898[name]
        other = sp.Weibull.from_params([14.0, 2.2])
    model = ParametricCompetingRisks.from_fitted({"k": cause, "o": other})
    times = np.asarray(times, dtype=float)
    for event, (own, rival) in (("k", (cause, other)), ("o", (other, cause))):
        got = model.cif(times, event)
        with np.errstate(all="ignore"):
            tops = np.asarray(own.ff(times), dtype=float)
        tops = np.where(np.isinf(times), pcr._ff_limit(own), tops)
        tops = np.clip(tops, 0.0, 1.0)
        want = np.zeros(times.shape)
        for i, top in enumerate(tops):
            if top > 0:
                want[i] = reference.incidence_on_probability_scale(
                    np.array([top]),
                    pcr._formula(own, "qf"),
                    [pcr._formula(rival, "sf")],
                    [1.0 - pcr._ff_limit(rival)],
                    pcr._known_points(own, [rival]),
                )[0]
        np.testing.assert_array_equal(got, want, err_msg=event)


@pytest.mark.usefixtures("in_steps")
@pytest.mark.parametrize("name", ["WeibullPH", "LogNormalAFT", "WeibullPO"])
def test_a_regressions_incidence_is_the_one_point_rule_bit_for_bit(name):
    # As above, at one row of five covariates, whose product with the
    # coefficients rounds differently beside other rows.
    from surpyval.tests.univariate.competing_risks import (
        _incidence_reference as reference,
    )

    rng = np.random.default_rng(3)
    Z = rng.normal(size=(120, 5))
    t_a = 10 * rng.weibull(2.0, 120) * np.exp(-Z @ [0.4, -0.3, 0.2, 0.1, 0.3])
    t_b = rng.exponential(15, 120)
    e = np.where(t_a < t_b, "a", "b").astype(object)
    model = _fitted(
        ParametricCompetingRisksRegression,
        x=np.minimum(t_a, t_b),
        Z=Z,
        e=e,
        model=getattr(sp, name),
    )
    times = np.array([0.5, 3.0, 8.0, 12.0, 25.0, 40.0])
    for at in (ROW_1898, Z[:1], Z[7:8]):
        for k, other in (("a", "b"), ("b", "a")):
            own, rival = model.models[k], model.models[other]
            want = [
                reference.incidence_on_probability_scale(
                    np.ravel(own.ff(t, at)),
                    functools.partial(own.qf, Z=at),
                    [functools.partial(rival.sf, Z=at)],
                )[0]
                for t in times
            ]
            np.testing.assert_array_equal(model.cif(times, at, k), want)


def _all_warned(call):
    """Every incidence warning ``call`` raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [
        w
        for w in caught
        if "cumulative incidence's integral" in str(w.message)
    ]


@pytest.mark.usefixtures("in_steps")
def test_issue_1898_chunks_carry_the_count_into_one_warning(monkeypatch):
    # Failures spread over several chunks: one warning, with the count of
    # every chunk's, naming the first time that stopped.
    monkeypatch.setattr(_assembly, "_LIMIT", 4)
    model = ParametricCompetingRisks.from_fitted(
        {
            "a": sp.Weibull.from_params([10.0, 2.0]),
            "b": sp.LogNormal.from_params([2.5, 0.6]),
        }
    )
    t = np.array([100.0, 0.01, 30.0, 0.1, 1.0, 2.0, 8.0, 100.0, 0.5])
    alone = np.array(
        [_warned(lambda v=v: model.cif(v, "a")) is not None for v in t]
    )
    monkeypatch.setattr(_assembly, "_CHUNK", 2)
    found = _all_warned(lambda: model.cif(t, "a"))
    stopped = np.flatnonzero(alone)
    # (failures in more than one chunk of two)
    assert len(set(stopped // 2)) > 1
    assert len(found) == 1
    message = str(found[0].message)
    assert f"at {stopped.size} of {t.size} point(s)" in message
    assert f"the first at {t[stopped[0]]:.6g}:" in message


@pytest.mark.usefixtures("in_steps")
def test_issue_1898_a_regression_warns_once_a_call(monkeypatch):
    # Pairs over several covariate rows, each row integrated apart: one
    # warning for the call, with the count over every row.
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
    monkeypatch.setattr(_assembly, "_LIMIT", 4)
    t = np.array([3.0, 40.0, 0.5, 40.0, 12.0])
    rows = np.array([[0.0], [0.0], [1.0], [1.0], [-0.5]])
    alone = [
        _warned(lambda ti=ti, r=r: model.cif(ti, r[None, :], "a")) is not None
        for ti, r in zip(t, rows)
    ]
    found = _all_warned(lambda: model.cif(t, rows, "a"))
    assert sum(alone) > 0
    assert len(found) == 1
    assert f"at {sum(alone)} of {t.size} point(s)" in str(found[0].message)
