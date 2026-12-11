"""The cumulative incidence of ``ParametricCompetingRisks`` at one point
takes QUADPACK's ``quad`` and the causes' formulas called directly
(#1695): the same values as ``quad_vec`` over the models' own functions,
the path every other call takes, and the same functions for any cause
that is not a plain distribution."""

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


def _reference(model, t, event):
    """The incidence by ``quad_vec`` (two points, so the vector path)
    over the causes' own ``qf`` and ``sf``, as before #1695."""
    cause = model.models[event]
    others = [model.models[k] for k in model.causes if k != event]
    tops = np.clip(np.asarray(cause.ff(np.array([t, t])), float), 0, 1)
    return incidence_on_probability_scale(
        tops,
        cause.qf,
        [m.sf for m in others],
        [1.0 - pcr._ff_limit(m) for m in others],
    )[0]


# Each kind of cause the integrand meets: a Weibull; a heavy-tailed
# LogNormal; a Weibull of shape below 1 (an infinite density at 0); and
# a cause with a cure fraction (an infinite quantile above lfp_p).
CAUSES = {
    "weibull": sp.Weibull.from_params([10.0, 1.5]),
    "lognormal": sp.LogNormal.from_params([2.0, 2.5]),
    "weibull_shape_below_1": sp.Weibull.from_params([12.0, 0.6]),
    "cure": sp.Weibull.from_params([8.0, 2.0], lfp_p=0.7),
}


@pytest.mark.parametrize("name", sorted(CAUSES))
@pytest.mark.parametrize("t", [0.3, 4.0, 15.0, 80.0])
def test_one_point_matches_the_vector_quadrature(name, t):
    model = ParametricCompetingRisks.from_fitted(
        {"k": CAUSES[name], "other": sp.Weibull.from_params([14.0, 2.2])}
    )
    for event in ("k", "other"):
        got = model.cif(t, event)
        want = _reference(model, t, event)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", sorted(CAUSES))
def test_many_points_are_unchanged(name):
    # From two points the vector path is taken, as before.
    model = ParametricCompetingRisks.from_fitted(
        {"k": CAUSES[name], "other": sp.Weibull.from_params([14.0, 2.2])}
    )
    t = np.array([0.3, 4.0, 15.0, 80.0, np.inf])
    for event in ("k", "other"):
        got = model.cif(t, event)
        want = [
            _reference(model, v, event) if np.isfinite(v) else got[-1]
            for v in t
        ]
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


def test_a_plain_distribution_takes_its_formula():
    model = sp.Weibull.from_params([10.0, 1.5])
    for name in ("qf", "sf"):
        fast = pcr._formula(model, name)
        assert fast != getattr(model, name)
        v = np.array([0.0, 0.25, 0.5, 0.999])
        if name == "sf":
            v = v * 30
        np.testing.assert_array_equal(fast(v), getattr(model, name)(v))


def _offset():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Weibull.fit(
            np.arange(3.0, 20.0), offset=True, fixed={"beta": 2.0}
        )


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
        ("not Parametric", lambda: _NotParametric()),
    ],
)
def test_any_other_cause_takes_its_own_functions(kind, build):
    model = build()
    for name in ("qf", "sf"):
        assert pcr._formula(model, name) == getattr(model, name), kind


class _NotParametric:
    """A stand-in for a cause that is not a ``Parametric``."""

    def qf(self, p):
        return -np.log1p(-np.asarray(p))

    def sf(self, x):
        return np.exp(-np.asarray(x))


def test_a_discrete_distribution_takes_its_own_functions():
    model = sp.Geometric.from_params([0.3])
    for name in ("qf", "sf"):
        assert pcr._formula(model, name) == getattr(model, name)
