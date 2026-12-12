"""The cumulative incidence of ``ParametricCompetingRisks`` calls a plain
distribution's formulas without its checks, the functions its ``qf`` and
``sf`` reach after them (#1695): the same values, bit for bit, as over the
models' own functions, and the models' own functions for any cause that
is not a plain continuous distribution."""

import functools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import ParametricCompetingRisks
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
