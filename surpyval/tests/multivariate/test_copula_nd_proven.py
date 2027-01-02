"""The Clayton, Gumbel, Frank and Joe copulas of three or more series: fits
proven to be the maximum, on their own or on request, and data proven to have
none refused (``copula._proof_nd``, ``copula._curvature_nd``)."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.multivariate import Clayton, Frank, Gumbel, Joe
from surpyval.multivariate.parametric.copula import (
    _curvature_nd,
    _proof,
    _proof_nd,
    archimedean_nd,
)
from surpyval.utils.intervals import Interval
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

W = surv.Weibull
MARGINS = [W.from_params([10 * (d + 1), 2]) for d in range(5)]
FAMILIES = [(Clayton, 2.0), (Gumbel, 1.8), (Frank, 4.0), (Joe, 1.8)]
IDS = [f.name for f, _ in FAMILIES]


class Uniform:
    """A margin that leaves the values as they are."""

    def ff(self, x):
        return np.asarray(x, dtype=float)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


def sample(family, theta, series, rows):
    model = family.from_params([theta], MARGINS[:series])
    return np.asarray(model.random(rows, random_state=3))


def dims_of(model):
    return model.copula._prepared(model.margins, model.data)


def nothing_is_higher(model, theta, gap):
    dims, n = dims_of(model), model.data.n
    low = model.copula.bounds[0][0]
    best = -model.copula.neg_ll([theta], dims, n)
    with np.errstate(all="ignore"):
        others = [
            -model.copula.neg_ll([low + t], dims, n)
            for t in np.r_[1e-6, np.geomspace(1e-3, 60, 150)]
        ]
    assert np.nanmax(others) <= best + gap + 1e-9


@pytest.mark.parametrize("series", [3, 5])
@pytest.mark.parametrize("family, theta", FAMILIES, ids=IDS)
def test_a_fit_to_observed_rows_is_proven(family, theta, series):
    model = family.fit(sample(family, theta, series, 60), margins=[W] * series)
    dims, n = dims_of(model), model.data.n
    found = _proof_nd.prove(model.copula, dims, n, model.params[0])
    assert 0 <= found.short_by <= PROVEN_WITHIN
    # (1e-6 of log-likelihood is 0.0014 standard errors)
    assert found.theta == pytest.approx(model.params[0], abs=1e-3)
    nothing_is_higher(model, found.theta, found.short_by)
    assert _proof_nd.exists(model.copula, dims, n, found.theta) is True
    if series == 3:
        # (cheap enough to be part of the fit)
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap < 4 * PROVEN_WITHIN


@pytest.mark.parametrize("family, theta", FAMILIES, ids=IDS)
def test_censored_and_truncated_rows_are_proven_on_request(family, theta):
    x = sample(family, theta, 3, 40)
    rng = np.random.default_rng(4)
    stop = rng.uniform(4, 45, x.shape)
    c = (x > stop).astype(int)
    x = np.minimum(x, stop)
    t = np.where(rng.random(x.shape) < 0.2, 0.3 * x, -np.inf)
    t = np.stack([t, np.full(x.shape, np.inf)], axis=2)
    model = family.fit(x, c=c, t=t, margins=MARGINS[:3])
    assert model.maximum == "not proven"
    found = _proof_nd.prove(
        model.copula,
        dims_of(model),
        model.data.n,
        model.params[0],
        times=_proof_nd.ON_REQUEST,
    )
    assert found.short_by is not None
    nothing_is_higher(model, found.theta, found.short_by)


@pytest.mark.parametrize("family, theta", FAMILIES, ids=IDS)
def test_a_row_of_two_series_is_the_two_series_family(family, theta):
    """The curvature of a pair among three is that of the pair's own."""
    lo, hi = np.array([[theta]]), np.array([[theta * 1.0001]])
    u, v = np.array([0.2, 0.7]), np.array([0.6, 0.4])
    p = [(Interval(s), Interval(1 - s)) for s in (u, v)]
    q = _proof._curvature.Points(*p[0], *p[1])
    old = _proof._CELLS_OF[family.name](lo, hi)
    new = _curvature_nd.CELLS[family.name](lo, hi)
    for a, b in (
        (new.term(p, []), old.density(q)),
        (new.term(p[:1], p[1:]), old.below_given(q)),
    ):
        # (ranges of the same numbers overlap, and are narrow here)
        for r, s in ((a.d, b.slope), (a.dd, b.bend)):
            assert np.all(r.lo <= s.hi) and np.all(s.lo <= r.hi)
            assert np.all(r.hi - r.lo < 0.02)


@pytest.mark.parametrize("family, theta", FAMILIES, ids=IDS)
def test_one_probability_for_all_series_is_refused(family, theta):
    x = np.array([[1, 10, 5], [2, 30, 6], [3, 31, 9], [5, 70.0, 11]])
    km = [surv.KaplanMeier] * 3
    with pytest.raises(NoFiniteMaximumError, match="grows without bound"):
        family.fit(x, margins=km)
    # one series out of order in one row: there is a maximum
    x[0, 2], x[1, 2] = x[1, 2], x[0, 2]
    model = family.fit(x, margins=km)
    assert np.isfinite(model.params[0])
    dims = dims_of(model)
    assert _proof_nd.exists(model.copula, dims, model.data.n, model.params[0])


@pytest.mark.parametrize("family, theta", FAMILIES, ids=IDS)
def test_rows_that_all_like_the_limit_are_refused(family, theta):
    x = np.array([[5, 12, 20], [9, 4, 11], [3, 6.0, 8]])
    c = np.ones((3, 3), dtype=int)
    # the first observed in one series, the others beyond a lower probability
    c[0, 0], x[0] = 0, [9, 5, 5]
    with pytest.raises(NoFiniteMaximumError, match="same order"):
        family.fit(x, c=c, margins=MARGINS[:3])
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = family.fit(x, c=c, margins=MARGINS[:3])
    dims = dims_of(model)
    assert not _proof_nd.exists(
        model.copula, dims, model.data.n, model.params[0]
    )
    # with another of them known to be below, the limit rules the row out
    c[0, 1] = -1
    family.fit(x, c=c, margins=MARGINS[:3])


def test_the_higher_of_two_peaks_is_found():
    """The two peaks of the pairs' example, with a third series that says
    next to nothing."""
    u = np.array([[0.912, 0.11, 0.9999], [0.64, 0.728, 0.9999]])
    c = np.array([[0, 0, -1], [0, 0, -1]])
    for init in (1.0001, 3.0):
        model = Gumbel.fit(
            u, c=c, n=[1, 5], margins=[Uniform()] * 3, init=[init]
        )
        assert model.maximum == "verified"
        assert model.params[0] == pytest.approx(1.466, abs=0.02)


def test_a_best_fit_at_independence_is_proven():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(40, 1))
    x = 10 + np.hstack([z, -z, rng.normal(size=(40, 1))])
    for family in (Clayton, Gumbel, Frank, Joe):
        with pytest.warns(UserWarning, match="independence copula"):
            model = family.fit(x, margins=[surv.Normal] * 3)
        assert model.maximum == "verified"
        low = float(family in (Gumbel, Joe))
        assert model.params[0] == pytest.approx(low, abs=1e-6)


@pytest.mark.parametrize("k", range(1, 11))
def test_the_polynomials_are_the_generators_derivatives(k):
    """Against the recurrences that the likelihood uses, and with no
    negative coefficient."""
    theta, t = 1.7, np.array([0.05, 0.6, 3.0])
    log_t = np.log(t)

    def at(name, theta):
        return np.exp(archimedean_nd._log_derivative(name, log_t, theta, k))

    r = _curvature_nd.gumbel_polynomial(k)
    N = _curvature_nd.joe_polynomial(k)
    E = _curvature_nd.eulerian_polynomial(k - 1)
    assert all(c > 0 for p in (r, N, E) for c in p.values())
    A = t ** (1 / theta)
    got = np.exp(-A) * A / (theta * t) ** k
    got = got * _curvature_nd._values(r, [A, theta - 1])
    np.testing.assert_allclose(got, at("Gumbel", theta), rtol=1e-11)
    s = -np.expm1(-t)
    got = (1 - s) * s ** (1 / theta - k) / theta**k
    got = got * _curvature_nd._values(N, [theta - 1, s, 1 - s])
    np.testing.assert_allclose(got, at("Joe", theta), rtol=1e-11)
    p = -np.expm1(-4.0) * np.exp(-t)
    got = p * _curvature_nd._values(E, [p]) / (1 - p) ** k / 4.0
    np.testing.assert_allclose(got, at("Frank", 4.0), rtol=1e-11)


def test_a_proof_stops_at_the_work_allowed():
    model = Clayton.fit(sample(Clayton, 2.0, 3, 60), margins=[W] * 3)
    dims, n = dims_of(model), model.data.n
    found = _proof_nd.prove(model.copula, dims, n, model.params[0], times=1e-3)
    assert found == _proof.Proof(model.params[0], None, found.values)


def test_a_row_that_is_not_known_proves_nothing(monkeypatch):
    model = Clayton.fit(sample(Clayton, 2.0, 3, 60), margins=[W] * 3)
    monkeypatch.setattr(
        _proof_nd, "log_mass", lambda f, g, t: np.full(g.n.size, -np.inf)
    )
    dims, n = dims_of(model), model.data.n
    found = _proof_nd.prove(model.copula, dims, n, model.params[0])
    assert found.short_by is None
