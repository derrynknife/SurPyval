"""An additive hazards fit on the edge of the model's support is the
maximum there (#2043): the search stopped where it met the edge."""

import warnings

import numpy as np
import pytest

from surpyval import ExponentialAH, LogisticAH, WeibullAH
from surpyval.univariate.regression.additive_hazards import (
    _edge,
    additive_hazards_fitter,
)

# Two units alive long after the failures, at (z1, z2) of their own, at
# which the best model has a hazard of 0.
EDGES = {
    # name: (failures' times, failures' rows, the two units' rows, their time)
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
    """The data, and the parameters of the maximum with a hazard of 0 at
    both units: the hazard is then ``b u'(1, z)``, ``u`` at right angles to
    their rows, and the best ``b`` is the failures over the sum of
    ``u'(1, z) x``."""
    x, Z, alive, late = EDGES[name]
    u = np.cross([1.0, *alive[0]], [1.0, *alive[1]])
    rows = np.column_stack([np.ones(len(x)), Z])
    b = len(x) / float(np.sum(rows @ u * np.array(x)))
    c = np.r_[np.zeros(len(x), int), 1, 1]
    return np.r_[x, late, late], np.vstack([Z, alive]), c, b * u


def _quiet_fit(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


@pytest.mark.parametrize("scale", [1.0, 1e4])
@pytest.mark.parametrize("name", EDGES)
def test_issue_2043_the_fit_on_the_edge_is_the_maximum(name, scale):
    x, Z, c, best = _edge_data(name)
    with pytest.warns(UserWarning, match="boundary of the model's support"):
        model = ExponentialAH.fit(x * scale, Z, c=c)
    np.testing.assert_allclose(model.params * scale, best, rtol=1e-3)
    dead = c == 0
    h = best[0] + Z[dead] @ best[1:]
    greatest = np.sum(np.log(h / scale)) - np.sum(h * x[dead])
    np.testing.assert_allclose(-model.neg_ll(), greatest, atol=1e-4)
    assert model.maximum == "unverified"


def test_issue_2043_a_fit_on_the_edge_climbs_with_a_shape_too():
    # The Weibull holds the Exponential at a shape of 1, so its maximum is
    # no lower; it was, by 5.
    x, Z, c, best = _edge_data("8 units")
    h = best[0] + Z[c == 0] @ best[1:]
    least = np.sum(np.log(h)) - np.sum(h * x[c == 0])
    assert -_quiet_fit(WeibullAH, x, Z, c=c).neg_ll() > least - 1e-4


def test_issue_2043_only_a_fit_on_the_edge_is_searched_again(monkeypatch):
    asked = []
    climb = additive_hazards_fitter.climb_edge

    def counted(*args):
        asked.append(1)
        return climb(*args)

    monkeypatch.setattr(additive_hazards_fitter, "climb_edge", counted)
    rng = np.random.default_rng(1)
    Z = rng.integers(0, 2, (80, 1))
    x = 10 * rng.weibull(2, 80) * np.exp(-0.5 * Z[:, 0])
    assert _quiet_fit(WeibullAH, x, Z).maximum == "verified"
    assert not asked
    x, Z, c, _ = _edge_data("8 units")
    _quiet_fit(LogisticAH, x, Z, c=c)
    assert asked


def _toy(neg_ll, gradient, x):
    # (a share of 0 where the second parameter is 0)
    return _edge.climb_edge(
        neg_ll, gradient, lambda x: x[1:], np.array(x), np.ones(2)
    )


def test_issue_2043_a_climb_ends_at_a_maximum_or_not_at_all():
    # Highest at (1, 0) with x[1] >= 0
    def neg_ll(x):
        return (x[0] - 1) ** 2 + x[1] if x[1] >= 0 else np.nan

    def gradient(x):
        return np.array([2 * (x[0] - 1), 1.0])

    np.testing.assert_allclose(
        _toy(neg_ll, gradient, [3.0, 1e-8]), [1, 0], atol=1e-3
    )
    # one already there stays where it is, to the last bit
    assert _toy(neg_ll, gradient, [1.0, 1e-8]) is None
    # and a likelihood that rises for ever along the edge has no maximum
    assert (
        _toy(
            lambda x: x[1] - np.log(x[0]) if min(x) >= 0 else np.nan,
            lambda x: np.array([-1 / x[0], 1.0]),
            [3.0, 1e-8],
        )
        is None
    )
