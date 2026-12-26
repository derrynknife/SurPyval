"""The integral over age of a hazard that has a corner on the way: where a
lag, a window or a spline's knot starts to count.

It is split there, and further as long as the next split changes it. The
shares of the split were of the whole life, so a stretch after a corner past
its middle was the same 15 points in the first two: they agreed, and the
likelihood was said to be right to 1e-16 where it was 0.1 off."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import logsumexp

import surpyval as sp
from surpyval.degradation.path_models import SplinePath
from surpyval.tests.univariate.joint._few_items import late_items
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint.joint_ph import likelihood_parts
from surpyval.utils.no_maximum import PASSED_CHECKS

#: What a hazard can follow with a corner at 2.5 after age 0.
KINDS = {
    "lag": {"lag": 2.5},
    "window": {"link": "cumulative", "weight": ("window", 2.5)},
    "knot": {"path_model": SplinePath(knots=[2.5])},
}


def _table():
    """The splits that predictions take, with the shapes they are for."""
    least = 0.3
    for most, finer in lk.SHAPES:
        most = 20000.0 if np.isinf(most) else most
        yield (least, most), finer
        least = most


def _pieces(cuts, finer):
    """The pieces of ``(0, 1]`` that have a width, as pairs."""
    rule = lk.age_rule(np.zeros(1), np.ones(1), cuts, finer)
    return {
        (float(a), float(b))
        for a, b in zip(rule.a[0], rule.b[0], strict=True)
        if b > a
    }


@pytest.mark.parametrize(
    "cuts", [(), (0.3,), (0.6,), (0.99,), (0.6, 0.8), (0.1, 0.55, 0.56, 0.9)]
)
@pytest.mark.parametrize("finer", lk.FINER)
def test_two_splits_that_are_compared_share_no_piece(cuts, finer):
    coarse = _pieces(cuts, finer)
    for closer in lk.closer_splits(finer):
        fine = _pieces(cuts, closer)
        assert not coarse & fine
        # each piece is one of several in the finer split
        edges = {a for a, _ in fine} | {1.0}
        assert {a for a, _ in coarse} <= edges
        for a, b in coarse:
            assert any(a < e < b for e in edges)
    assert sum(b - a for a, b in coarse) == pytest.approx(1.0, abs=1e-12)
    model = type("Path", (), {"cuts": cuts, "finer": finer})
    assert len(coarse) == lk.age_pieces(model)


@pytest.mark.parametrize("corner", [0.2, 0.6, 0.8, 0.97])
@pytest.mark.parametrize("shape, rise", [(1.0, 16.0), (0.3, 30.0), (6, 25.0)])
def test_a_split_that_agrees_with_the_next_is_right(corner, shape, rise):
    # The hazard s^(shape - 1) exp(q max(s - corner, 0)) over (0, 1]
    q = rise / (1 - corner)
    x, w = np.polynomial.legendre.leggauss(40)
    ends = np.linspace(corner, 1.0, 201)
    s = ends[:-1, None] + np.diff(ends)[:, None] * (x + 1) / 2
    after = np.diff(ends)[:, None] * w / 2 * s ** (shape - 1)
    exact = corner**shape / shape + np.sum(after * np.exp(q * (s - corner)))

    def log_H(finer):
        rule = lk.age_rule(np.zeros(1), np.ones(1), (corner,), finer)
        f = (shape - 1) * np.log(rule.ages)
        f = f + q * np.maximum(rule.ages - corner, 0.0)
        return float(logsumexp(rule.logw + rule.shift(shape) + f))

    for finer in lk.FINER:
        by = log_H(finer)
        said = max(abs(log_H(k) - by) for k in lk.closer_splits(finer))
        if said <= 1e-7:
            break
    assert by == pytest.approx(np.log(exact), abs=1e-7)


def _own_log_H(theta, path, params, ages, centre):
    """``log H`` at ``ages`` along the paths ``params``, by even panels of 40
    points between the corners, and exactly next to age 0."""
    x, w = np.polynomial.legendre.leggauss(40)
    ends = [0 * ages, *[np.minimum(c, ages) for c in path.cuts], ages]
    beta, parts = float(theta["beta"]), []
    scale = float(theta["log_alpha"])
    for lo, hi in zip(ends[:-1], ends[1:], strict=True):
        first = lo is ends[0]
        near = 2.0 ** -np.arange(40.0, 0.0, -1.0) if first else [0.0]
        edges = np.unique(np.r_[near, np.linspace(near[0], 1.0, 61)])
        size = np.diff(edges)[:, None]
        share = (edges[:-1, None] + size * (x + 1) / 2).ravel()
        s = lo[:, None] + (hi - lo)[:, None] * share
        with np.errstate(divide="ignore"):
            log_w = np.log((hi - lo)[:, None] * (size * w / 2).ravel())
        log_h = np.log(beta) - scale + (beta - 1) * (np.log(s) - scale)
        eta = np.asarray(lk.predictor(theta, path, params, s, centre))
        parts.append(logsumexp((log_w + log_h)[:, None] + eta, axis=2))
        if first:
            sliver = beta * (np.log((hi - lo) * near[0]) - scale)
            parts.append(sliver[:, None] + eta[:, :, 0])
    return logsumexp(np.stack(parts), axis=0)


@pytest.mark.parametrize("share", [0.6, 0.97])
@pytest.mark.parametrize("kind", KINDS)
def test_what_is_said_of_a_likelihood_with_a_corner_is_true(kind, share):
    # The corner at 0.6 of every life and just before its end, and a hazard
    # that rises by e^20 from there on
    data = late_items(0)
    fitter = sp.JointPH(sp.Weibull, **KINDS[kind])
    model = fitter.fit(**data)
    lik, arrays, u = likelihood_parts(model, **data)
    theta = lik.layout.unpack(u)
    corner = max(c for c in lik.path.cuts if c <= 2.5)
    life = corner / share
    arrays = replace(arrays, T=np.full(len(arrays.T), life))
    ends = np.array([[corner, life]])
    mean = np.asarray(theta["mu"], dtype=float)[None, None, :]
    one = dict(theta, zeta=np.ones(1))
    rise = np.ptp(np.asarray(lk.predictor(one, lik.path, mean, ends, 0.0)))
    theta = dict(theta, beta=1.5, zeta=np.array([20.0 / rise]))
    # (about one failure expected at the likely path)
    own = _own_log_H(theta, lik.path, mean, np.array([life]), lik.centre)
    theta["log_alpha"] = theta["log_alpha"] + own[0, 0] / 1.5
    at, _, placed = lk.settled_nodes(theta, lik, arrays, (None, None))
    b, _ = placed[0]
    params = np.asarray(lk._path_params(theta, lik.layout, arrays.Z, b))
    got = lk.log_cumhaz(theta, at.path, params, arrays, arrays.T, lik.centre)
    own = _own_log_H(theta, lik.path, params, arrays.T, lik.centre)
    # at the nodes that count: an item's chance of having lasted is not 0
    counts = own < 3
    assert counts.sum() > 100
    off = np.abs(np.exp(np.asarray(got)[counts]) - np.exp(own[counts]))
    assert np.max(off) < 1e-6
    assert placed.error <= lk.AGE_TOL


def _with_own_hazards(model, data):
    """The log-likelihood of a fit by its own nodes over the paths and by
    cumulative hazards worked out here."""
    lik, arrays, u = likelihood_parts(model, **data)
    theta = lik.layout.unpack(u)
    at, _, placed = lk.settled_nodes(theta, lik, arrays, (None, None))
    b, _ = placed[0]
    params = np.asarray(lk._path_params(theta, lik.layout, arrays.Z, b))
    got = lk.log_cumhaz(theta, at.path, params, arrays, arrays.T, lik.centre)
    own = _own_log_H(theta, lik.path, params, arrays.T, lik.centre)
    terms = lk.log_integrand(
        theta, at, arrays, placed[0], arrays.T, arrays.d, True, arrays.U
    )
    mended = terms + np.exp(got) - np.exp(own)
    return float(np.sum(logsumexp(mended, axis=1)))


@pytest.mark.parametrize("k, was", [(9, 4.99160), (86, 28.95086)])
def test_a_fit_with_a_lag_has_a_likelihood_that_is_true(k, was):
    # These passed their checks at log-likelihoods 0.06 and 0.1 too high
    data = late_items(k)
    model = sp.JointPH(sp.Weibull, lag=2.5).fit(**data)
    assert model.maximum in PASSED_CHECKS
    true = _with_own_hazards(model, data)
    assert model.log_likelihood == pytest.approx(true, abs=1e-6)
    assert was - 0.15 < true < was - 0.04


def test_a_fit_with_a_lag_does_not_run_off():
    # It ended at a log-likelihood of 62,746 and an effect of 17,000, and then
    # at 30.36 and an effect of 12,208
    data = late_items(137)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.JointPH(sp.Weibull, lag=2.5).fit(**data)
    assert model.log_likelihood == pytest.approx(41.497, abs=0.01)
    true = _with_own_hazards(model, data)
    assert model.log_likelihood == pytest.approx(true, abs=1e-6)


@pytest.mark.parametrize("shapes, finer", _table())
def test_a_prediction_with_a_corner_splits_finely_enough(shapes, finer):
    # A prediction takes its split from the shape by a table, unchecked. A
    # Weibull hazard's own integral over (0, 1] is 1, whatever is cut
    off = []
    for shape in np.geomspace(*shapes, 12):
        for corner in np.linspace(0.02, 0.98, 25):
            rule = lk.age_rule(np.zeros(1), np.ones(1), (corner,), finer)
            log_h = np.log(shape) + (shape - 1) * np.log(rule.ages)
            log_w = rule.logw + rule.shift(shape)
            off.append(abs(float(logsumexp(log_w + log_h))))
    assert max(off) < 1e-7
