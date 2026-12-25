"""An additive hazards fit whose maximum is on the boundary of its support
(the cumulative hazard, or the hazard, 0 at an observation) ends at that
maximum, in any unit of time (#2190, #2043). It stopped wherever its
derivative-free steps met the boundary: 0.6 short in the log-likelihood on
the conformance data in one unit of time, and up to 28 on random data.

The references are closed forms, and constrained searches of likelihoods
written out here."""

import functools
import warnings

import numpy as np
import pytest
from autograd import hessian, jacobian
from scipy.optimize import OptimizeResult, minimize

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit, quietly
from surpyval.univariate.regression.additive_hazards import (
    _boundary,
    additive_hazards_fitter,
)
from surpyval.utils.no_maximum import PASSED_CHECKS

SHORT = "may also have stopped short"


def stop_at_the_support_boundary(monkeypatch):
    """Let an additive hazards fit stop where it first meets the boundary of
    its support, short of the maximum there, as every one did before #2190
    (and one still does where the climb along the boundary finds none).

    For the tests of what happens after such a fit: a search from it that
    meets a nan likelihood, a mean that more than half of its refits lack."""
    for name in ("along_the_limit", "held_at"):
        monkeypatch.setattr(additive_hazards_fitter, name, lambda *a: None)


# -- closed forms: two units alive long after the failures -----------------

# name: (failures' times, their rows, the two units' rows, their time).
# The best ExponentialAH has a hazard of 0 at both units.
EDGES = {
    "8 units": (
        [0.3, 0.2, 0.7, 1.9, 1.6, 0.9],
        [
            [1.1, -0.3],
            [0.8, 0.3],
            [-0.6, 1.0],
            [-0.3, -0.3],
            [-0.8, 0.5],
            [-0.1, 0.5],
        ],
        [[-0.5, -0.4], [-2.4, 1.8]],
        8.7,
    ),
    "7 units": (
        [0.5, 1.0, 0.8, 3.4, 1.0],
        [[1.0, 0.0], [0.2, -0.8], [1.2, 0.9], [-0.1, -0.6], [-0.4, -0.8]],
        [[0.7, -0.6], [-0.9, -2.0]],
        10.2,
    ),
    "5 units": (
        [0.1, 0.1, 0.1],
        [[0.0, -1.4], [-0.1, 0.5], [0.4, -0.6]],
        [[0.8, 1.2], [0.7, 1.4]],
        3.0,
    ),
}


def _edge_data(name):
    """The data, the parameters of the maximum and its log-likelihood. With
    a hazard of 0 at both units the hazard is ``b u'(1, z)``, ``u`` at right
    angles to their rows, and the best ``b`` is the failures over the sum
    of ``u'(1, z) x``."""
    x, Z, alive, late = EDGES[name]
    u = np.cross([1.0, *alive[0]], [1.0, *alive[1]])
    along = np.column_stack([np.ones(len(x)), Z]) @ u
    b = len(x) / float(along @ x)
    greatest = np.sum(np.log(b * along)) - len(x)
    c = np.r_[np.zeros(len(x), int), 1, 1]
    return np.r_[x, late, late], np.vstack([Z, alive]), c, b * u, greatest


@pytest.mark.parametrize("unit", [1.0, 1e4])
@pytest.mark.parametrize("name", EDGES)
def test_the_exponential_fit_is_the_maximum_in_closed_form(name, unit):
    x, Z, c, best, greatest = _edge_data(name)
    with pytest.warns(UserWarning, match="boundary of the model's") as said:
        m = sp.ExponentialAH.fit(x * unit, Z, c=c)
    np.testing.assert_allclose(m.params * unit, best, rtol=1e-6)
    short = greatest - np.sum(c == 0) * np.log(unit) + m.neg_ll()
    np.testing.assert_allclose(short, 0, atol=1e-6)
    # still not a stationary point, but proven to be the maximum
    assert m.maximum == "verified" and m.held_at == EDGES[name][3] * unit
    assert len(said) == 1 and SHORT not in str(said[0].message)


def test_a_weibull_fits_no_worse_than_the_exponential_inside_it():
    x, Z, c, _, greatest = _edge_data("8 units")
    assert -quietly(sp.WeibullAH.fit, x, Z, c=c).neg_ll() > greatest - 1e-6


@pytest.mark.parametrize("unit", [1.0, 1e-3])
def test_a_rate_of_0_is_not_a_coefficient_without_end(unit):
    # Units with neither covariate, and those with the second alone, never
    # failed: their hazards are best at 0, so the rate and the second
    # coefficient are 0 and the first is the failures over the time at risk
    # of its group. All finite; the climb's answer was called "no finite
    # maximum", its coefficients growing "without bound".
    x = np.array([1.2, 0.7, 2.9, 1.8, 0.4, 3.1, 2.2, 3.5, 2.0, 1.5])
    Z = np.array([[1, 0]] * 6 + [[0, 0]] * 2 + [[0, 1]] * 2, dtype=float)
    c = np.r_[np.zeros(6, int), 1, 1, 1, 1]
    rate = 6 / np.sum(x[:6])
    with pytest.warns(UserWarning) as said:
        m = sp.ExponentialAH.fit(x * unit, Z, c=c)
    np.testing.assert_allclose(m.params * unit, [0, rate, 0], atol=1e-6)
    greatest = 6 * np.log(rate / unit) - 6
    np.testing.assert_allclose(m.neg_ll(), -greatest, atol=1e-6)
    assert m.maximum == "verified" and m.held_at in (2.0 * unit, 1.5 * unit)
    assert [str(w.message)[:60] for w in said] == [
        "The additive hazards fit ended on the boundary of the model'"
    ]


# -- constrained searches, and the unit of time ----------------------------


def _data():
    data = fresh_conformance_fit("WeibullAH").data
    return (
        np.asarray(data.x, dtype=float),
        np.asarray(data.Z, dtype=float),
        np.asarray(data.c),
    )


@pytest.mark.parametrize("name", ["Gompertz", "Weibull", "LogNormal"])
def test_the_fit_does_not_depend_on_the_unit_of_time(name):
    x, Z, c = _data()
    row, found, median = Z[:1], [], []
    for unit in (1.0, 1 / 24, 365.0):
        with pytest.warns(UserWarning, match="boundary of the model's"):
            m = sp.AH(getattr(sp, name)).fit(x * unit, Z, c=c, center=True)
        assert m.maximum in ("not proven", "local maximum")
        assert m.held_at is not None
        found.append(m.neg_ll() - np.sum(c == 0) * np.log(unit))
        median.append(float(np.ravel(m.qf(0.5, row))[0]) / unit)
    np.testing.assert_allclose(found, found[0], atol=1e-7, rtol=0)
    np.testing.assert_allclose(median, median[0], rtol=1e-4)


def _gompertz(x, Z, c):
    """The likelihood of ``h = r exp(s t) + b'(Z - mean)`` over
    ``(log r, s, b)`` and what must not be negative, written here."""
    centred = Z - Z.mean(axis=0)

    def parts(v):
        add = centred @ v[2:]
        with np.errstate(over="ignore", invalid="ignore"):
            rate, shape = np.exp(v[0]), v[1]
            h = rate * np.exp(shape * x) + add
            H = rate * np.expm1(shape * x) / shape + x * add
        return h, H

    def neg_ll(v):
        h, H = parts(v)
        if not (np.all(np.isfinite(H)) and np.all(h[c == 0] > 0)):
            return 1e6
        return float(np.sum(H) - np.sum(np.log(h[c == 0])))

    return neg_ll, lambda v: np.concatenate(parts(v))


@pytest.mark.parametrize("seed", [None, 401])
def test_the_fit_is_the_maximum_on_the_boundary(seed):
    if seed is None:
        x, Z, c = _data()
    else:
        rng = np.random.default_rng(seed)
        Z = rng.uniform(0, 2, (60, 2))
        life = 10 * rng.weibull(2.0, 60) * np.exp(-Z @ [0.9, -0.6])
        x, c = np.round(life, 3) + 0.01, np.zeros(60, dtype=int)
    m = quietly(sp.AH(sp.Gompertz).fit, x, Z, c=c, center=True)
    neg_ll, inside = _gompertz(x, Z, c)
    # From several shapes, the covariates' effect at 0: inside the support
    best = np.inf
    for shape in (0.02, 0.1, 0.3, 0.6):
        rate = np.sum(c == 0) / np.sum(np.expm1(shape * x) / shape)
        res = minimize(
            neg_ll,
            np.array([np.log(rate), shape, *np.zeros(Z.shape[1])]),
            method="SLSQP",
            constraints={"type": "ineq", "fun": inside},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if np.min(inside(res.x)) > -1e-8:
            best = min(best, res.fun)
    assert m.neg_ll() < best + 1e-4
    # and every observation is inside the support
    assert np.min(m.Hf(x, Z)) >= 0 and np.min(m.hf(x, Z)) >= 0


def test_a_fit_inside_the_support_never_comes_here(monkeypatch):
    def never(*args):
        raise AssertionError("not on the boundary")

    monkeypatch.setattr(
        "surpyval.univariate.regression.additive_hazards."
        "additive_hazards_fitter.along_the_limit",
        never,
    )
    rng = np.random.default_rng(1)
    Z = rng.binomial(1, 0.5, (100, 1)).astype(float)
    x = 10 * rng.weibull(2, 100) * np.exp(-0.5 * Z[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sp.WeibullAH.fit(x, Z).maximum in PASSED_CHECKS


# -- what is taken for a maximum along the boundary ------------------------


def _held(model, params):
    fitter, data = model.model, model.data
    return _boundary.held_at(
        fitter,
        data,
        functools.partial(fitter._neg_ll_anywhere, data),
        np.asarray(params, dtype=float),
        list(range(len(params))),
        [(0, None)] + [(None, None)] * (len(params) - 1),
        np.full(len(params), 0.1),
        float(np.sum(data.n)),
    )


def test_only_the_maximum_along_the_boundary_is_taken_for_one():
    x, Z, c, best, _ = _edge_data("8 units")
    model = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    assert _held(model, best) == 8.7
    # further along the edge: the hazard still 0 at both units
    assert _held(model, 1.05 * best) is None
    # at one of them alone, the other free to rise
    u = np.cross([1.0, *Z[-1]], [0.0, 1.0, 0.0])
    step = best + 0.05 * u * np.sign(u @ [1.0, *Z[-2]])
    np.testing.assert_allclose(step @ [1.0, *Z[-1]], 0, atol=1e-12)
    assert _held(model, step) is None
    # and inside the support
    assert _held(model, [np.sum(c == 0) / np.sum(x), 0.0, 0.0]) is None


def test_a_climb_that_ends_at_no_maximum_is_not_taken(monkeypatch):
    # On a likelihood with no highest point the climb can run off. Here it
    # is cut short, at a point higher than its start that is no maximum: the
    # fit stays where its first steps stopped, and says it may be short.
    x, Z, c, best, _ = _edge_data("8 units")
    climb = additive_hazards_fitter.along_the_limit

    def half_way(fitter, data, neg_ll, free_ll, params_of, free, start, n):
        end = climb(fitter, data, neg_ll, free_ll, params_of, free, start, n)
        # (half way in the parameters, where the support is convex; the
        # search is in the log of a rate below 1)
        p = 0.5 * (np.array(params_of(start)) + np.array(params_of(end.x)))
        u = np.r_[np.log(p[0]), p[1:]]
        assert neg_ll(end.x) < neg_ll(u) < neg_ll(start)
        return OptimizeResult(x=u, fun=neg_ll(u), success=True)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(additive_hazards_fitter, "prove", lambda *a: None)
        stop_at_the_support_boundary(patch)
        stopped = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    monkeypatch.setattr(additive_hazards_fitter, "along_the_limit", half_way)
    # (nor is the maximum of a likelihood that is concave looked for)
    monkeypatch.setattr(additive_hazards_fitter, "prove", lambda *a: None)
    with pytest.warns(UserWarning, match=SHORT) as said:
        m = sp.ExponentialAH.fit(x, Z, c=c)
    assert "init=" in str(said[0].message)
    np.testing.assert_array_equal(m.params, stopped.params)
    assert m.maximum == "unverified"
    assert np.max(np.abs(m.params - best)) > 0.1


@pytest.mark.parametrize("name", ["Weibull", "Gompertz", "Gamma", "LogNormal"])
def test_the_derivatives_of_the_limits(name):
    core = {"Weibull": [9.0, 1.7], "Gompertz": [0.1, 0.05]}.get(name)
    core = np.array(core or [2.0, 0.4])
    x = np.array([0.5, 3.0, 9.0, 20.0])
    dist = getattr(sp, name)
    for f in (dist.Hf, dist.hf):
        got = _boundary._in_the_parameters(f, x, core)
        want = np.asarray(jacobian(lambda b, f=f: f(x, *b))(core))
        np.testing.assert_allclose(got, want, rtol=1e-9)


def test_the_second_derivatives_of_the_limits():
    x, Z, c = _data()
    model = quietly(sp.WeibullAH.fit, x, Z, c=c, center=True)
    limits = _boundary._Limits(model.model, model.data)
    params, by = np.asarray(model.params), np.zeros(limits.times.size)
    by[[3, 40]] = [0.7, 2.0]
    got = limits.bend(params, by)
    want = np.zeros((4, 4))
    at = 0
    for f, t, _ in limits.parts:
        for i in np.flatnonzero(by[at : at + t.size]):
            want[:2, :2] += by[at + i] * hessian(
                lambda b, f=f, t=t[i]: f(t, *b)
            )(params[:2])
        at += t.size
    np.testing.assert_allclose(got, want, rtol=1e-9)
