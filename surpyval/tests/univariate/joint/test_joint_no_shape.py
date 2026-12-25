"""The accelerated joint model's likelihood as the Weibull's shape goes to 0.

With the marker's effect, the coefficients and ``log alpha`` in proportion to
``1 / shape`` it has a limit there: an item fails when its marker (times the
effect) reaches a level of its own, a Gumbel one, whatever its age. On a few
items that can be higher than at any shape. ``limit_by_hand`` is that model's
own likelihood, for a straight path, and knows nothing of the package's."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import logsumexp

from surpyval import WeibullJointAFT, WeibullJointPH
from surpyval.tests.univariate.joint._few_items import few_items
from surpyval.univariate.joint import joint_ph
from surpyval.univariate.joint._likelihood import Layout
from surpyval.univariate.joint._no_shape import Straight, limit_of
from surpyval.utils.no_maximum import PASSED_CHECKS


def limit_by_hand(data, model, points=61):
    """The highest log-likelihood of the limit over its effect, coefficients
    and level, the paths as ``model`` has them, from the model's effect,
    coefficients and log alpha times its shape. By an even grid over each
    item's level and slope about their mean given its readings."""
    given = dict(zip(model.parameter_names, model.params))
    p = data["Z"].shape[1]
    shift = np.array(
        [[given[f"{v}_coef_{j}"] for j in range(p)] for v in "ab"]
    )
    mean = np.array([given["a"], given["b"]])
    r, sds = given["corr_a_b"], np.array([given["sd_a"], given["sd_b"]])
    D = np.outer(sds, sds) * np.array([[1.0, r], [r, 1.0]])
    grid = np.linspace(-8.0, 8.0, points)
    w = np.stack([v.ravel() for v in np.meshgrid(grid, grid)])
    log_w = -0.5 * (w**2).sum(axis=0) + 2 * np.log(grid[1] - grid[0])
    log_w = log_w - np.log(2 * np.pi)
    items, fixed = [], 0.0
    for x, c, z, readings in zip(
        data["x"], data["c"], data["Z"], data["markers"], strict=True
    ):
        ages = np.array(list(readings))
        H = np.c_[np.ones(len(ages)), ages]
        own = mean + shift @ z
        left = np.array(list(readings.values())) - H @ own
        V = H @ D @ H.T + given["sd_noise"] ** 2 * np.eye(len(ages))
        fixed += -0.5 * (
            left @ np.linalg.solve(V, left)
            + np.linalg.slogdet(V)[1]
            + len(ages) * np.log(2 * np.pi)
        )
        gain = D @ H.T @ np.linalg.inv(V)
        root = np.linalg.cholesky(D - gain @ H @ D)
        level, slope = (own + gain @ left)[:, None] + root @ w
        items.append((x, c, z, level - model.marker_reference, slope))

    def log_likelihood(v):
        effect, a, coef = v[0], v[1], v[2:]
        total = fixed
        for x, c, z, level, slope in items:
            # the highest it has been, and how fast it rises if that is now
            rate = effect * slope
            log_H = effect * level + np.maximum(rate * x, 0) + coef @ z - a
            H_x = np.exp(log_H)
            if c == 1:
                term = -H_x
            elif c == -1:
                term = np.log(-np.expm1(-H_x))
            else:
                up = rate > 0
                log_rate = np.log(np.where(up, rate, 1.0))
                term = np.where(up, log_rate + log_H - H_x, -np.inf)
            total += logsumexp(term + log_w)
        return total

    shape = given["beta"]
    start = [given["marker_effect"], np.log(given["alpha"])]
    start = shape * np.array(start + [given[f"coef_{j}"] for j in range(p)])
    found = minimize(
        lambda v: -log_likelihood(v), start, method="BFGS", tol=1e-6
    )
    return -found.fun


def fitted(k, factory=WeibullJointAFT):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = factory.fit(**few_items(k))
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("k", [209, 369])
def test_a_limit_above_every_shape_is_no_finite_maximum(k):
    model, said = fitted(k)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum: ")
    # the limit it names is the highest of the limit's own model
    named = float(said[0].split("goes to 0, to ")[1].split()[0])
    beta = dict(zip(model.parameter_names, model.params))["beta"]
    assert beta < 0.05
    assert limit_by_hand(few_items(k), model) == pytest.approx(named, abs=1e-3)
    assert model.log_likelihood < named
    assert "maximum no finite" not in repr(model)
    with pytest.raises(ValueError, match="has no finite maximum"):
        model.standard_errors()
    with pytest.raises(ValueError, match="no likelihood-ratio bounds.*boot"):
        model.param_cb("beta", method="lr")


def test_a_maximum_at_a_small_shape_is_found():
    # The search ended at a shape of 1e-4, at a log-likelihood of 1e8
    model, said = fitted(371)
    assert model.maximum in PASSED_CHECKS and not said
    got = dict(zip(model.parameter_names, model.params))
    assert got["beta"] == pytest.approx(0.2577, abs=1e-3)
    assert model.log_likelihood == pytest.approx(3.73347, abs=1e-4)


def test_a_fit_that_passes_its_checks_is_not_searched_again(monkeypatch):
    def again(*args, **kwargs):
        raise AssertionError("searched again")

    monkeypatch.setattr(joint_ph, "_searched_straight", again)
    assert fitted(1)[0].maximum in PASSED_CHECKS
    # ... nor is one of proportional hazards, which has no such limit
    assert fitted(74, WeibullJointPH)[0].maximum == "unverified"


def test_the_straight_coordinates_go_there_and_back():
    layout = Layout(2, 2, (0, 1), links=("value", "slope"), survival="AFT")
    assert Straight.of(layout)
    assert not Straight.of(Layout(2, 2, (0, 1)))
    u = np.random.default_rng(3).normal(size=layout.pack(_theta()).size)
    line = Straight(layout)
    np.testing.assert_allclose(line.to_u(line.from_u(u)), u, rtol=1e-12)
    theta, there = layout.unpack(u), Straight(layout, 0.01)
    held = layout.unpack(there.to_u(there.from_u(u)))
    # along the line the same but for the shape, and what goes as 1 / shape
    grown = (1 + 1 / 0.01) / (1 + 1 / theta["beta"])
    assert held["beta"] == pytest.approx(0.01)
    np.testing.assert_allclose(held["zeta"], theta["zeta"] * grown)
    np.testing.assert_allclose(held["gamma"], theta["gamma"] * grown)
    assert np.log(held["alpha"]) == pytest.approx(
        np.log(theta["alpha"]) * grown
    )
    np.testing.assert_allclose(held["mu"], theta["mu"])
    np.testing.assert_allclose(held["L"], theta["L"])


def _theta():
    return {
        "mu": np.zeros(2),
        "Delta": np.zeros((2, 2)),
        "L": np.eye(2),
        "sigma": 1.0,
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": np.zeros(2),
        "zeta": np.zeros(2),
    }


def test_the_limit_is_on_the_line_through_the_last_two():
    assert limit_of([1.0, 2.0, 2.5]) == pytest.approx(3.0)
    assert limit_of([1.0, 2.0, 1.9]) is None
    assert limit_of([2.0, 1.0, 1.5]) is None
    assert limit_of([1.0, np.nan, 2.0]) is None


def test_no_small_shape_where_alpha_is_no_double_at_one():
    layout = Layout(2, 2, (0, 1), survival="AFT")
    line = Straight(layout)
    theta = {**_theta(), "zeta": np.zeros(1), "beta": 1.0}
    near = line.small_shapes(layout.pack({**theta, "alpha": np.e}))
    assert near == [0.02, 0.01, 0.005]
    farther = line.small_shapes(layout.pack({**theta, "alpha": np.exp(20.0)}))
    np.testing.assert_allclose(farther, [4 / 60, 2 / 60, 1 / 60])
    far = layout.pack({**theta, "alpha": np.exp(80.0)})
    assert line.small_shapes(far) == []
