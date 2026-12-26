"""The joint likelihood at the ends that a search can run off to.

**A shape of 0**, of the accelerated model. With the marker's effect, the
coefficients and ``log alpha`` in proportion to ``1 / shape`` it has a limit
there: an item fails when its marker (times the effect) reaches a level of its
own, a Gumbel one, whatever its age. On a few items that can be higher than at
any shape. ``limit_by_hand`` is that model's own likelihood, for a straight
path, and knows nothing of the package's.

**An endlessly steep hazard**, of either model: an item fails exactly when its
age, marker and covariates together reach one level (or when it has used up an
age of ``alpha``). ``steep_limit_by_hand`` is that model's own likelihood.

And a maximum whose ``alpha`` is no number that a computer holds."""

import re
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp

from surpyval import JointPH, Weibull, WeibullJointAFT, WeibullJointPH
from surpyval.tests.univariate.joint._few_items import few_items
from surpyval.tests.univariate.joint._fleet import simulate_path
from surpyval.tests.univariate.joint.test_joint_kinks import (
    CENTRE,
    Hinge,
    NamedHinge,
)
from surpyval.univariate.joint import joint_ph
from surpyval.univariate.joint._ends import Straight, limit_of
from surpyval.univariate.joint._likelihood import Layout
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


def steep_limit_by_hand(data, model):
    """The limit's log-likelihood at ``model``'s parameters, the terms of its
    ``log H`` over 1 + its shape. Given an item's slope, the highest so far of
    what fails it is linear in its level, which leaves one even grid over the
    slope, and a normal's distribution and density."""
    given = dict(zip(model.parameter_names, model.params))
    p, accelerated = data["Z"].shape[1], model.survival == "AFT"
    share = given["beta"] / (1 + given["beta"])
    grown = share if accelerated else 1 / (1 + given["beta"])
    zeta = given["marker_effect"] * grown
    gamma = np.array([given[f"coef_{j}"] for j in range(p)]) * grown
    shift = np.array(
        [[given[f"{v}_coef_{j}"] for j in range(p)] for v in "ab"]
    )
    mean, sds = np.array([given["a"], given["b"]]), [given["sd_a"]]
    sds, r = np.array([*sds, given["sd_b"]]), given["corr_a_b"]
    D = np.outer(sds, sds) * np.array([[1.0, r], [r, 1.0]])
    grid = np.linspace(-7.0, 7.0, 2801)
    log_w = -0.5 * grid**2 + np.log((grid[1] - grid[0]) / np.sqrt(2 * np.pi))
    total = 0.0
    for x, c, z, readings in zip(
        data["x"], data["c"], data["Z"], data["markers"], strict=True
    ):
        ages = np.array(list(readings))
        H = np.c_[np.ones(len(ages)), ages]
        own = mean + shift @ z
        left = np.array(list(readings.values())) - H @ own
        V = H @ D @ H.T + given["sd_noise"] ** 2 * np.eye(len(ages))
        total += -0.5 * (
            left @ np.linalg.solve(V, left)
            + np.linalg.slogdet(V)[1]
            + len(ages) * np.log(2 * np.pi)
        )
        gain = D @ H.T @ np.linalg.inv(V)
        own, S = own + gain @ left, D - gain @ H @ D
        slope = own[1] + np.sqrt(S[1, 1]) * grid
        level = own[0] + S[0, 1] / np.sqrt(S[1, 1]) * grid
        sd = abs(zeta) * np.sqrt(S[0, 0] - S[0, 1] ** 2 / S[1, 1])
        rate = zeta * slope
        risk = zeta * (level - model.marker_reference) + gamma @ z
        risk = risk - np.log(given["alpha"]) * share
        if accelerated:
            # the log of the age it has used up, and how fast that rises
            q = rate * x
            size = np.maximum(np.abs(q), 1e-9)
            used = np.maximum(q, 0) + np.log(-np.expm1(-size) / size)
            risk, rises = risk + np.log(x) + used, np.exp(q - used) / x
        else:
            # log age + marker + covariates, at its highest so far
            rises = 1 / x + rate
            top = np.where(rises >= 0, x, 1 / np.maximum(-rate, 1e-9))
            risk = risk + np.log(top) + rate * top
        if c == 0:
            with np.errstate(divide="ignore"):
                term = np.log(np.maximum(rises, 0.0))
            term = term - 0.5 * (risk / sd) ** 2 - np.log(sd)
            term = term - 0.5 * np.log(2 * np.pi)
        else:
            term = log_ndtr(-c * risk / sd)
        total += logsumexp(term + log_w)
    return total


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


@pytest.mark.parametrize(
    "k, factory, limit, before",
    [
        # (the limits as found by a search over the limit's own likelihood)
        (19, WeibullJointAFT, 24.67692, 24.340),
        (145, WeibullJointAFT, 15.38125, 14.632),
        (206, WeibullJointPH, 31.56173, 20.848),
    ],
)
def test_a_limit_of_steeper_hazards_is_no_finite_maximum(
    k, factory, limit, before
):
    # The search ended at the log-likelihood ``before``, unverified
    model, said = fitted(k, factory)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum: ")
    named = float(said[0].split(" in that limit")[0].split(", to ")[1])
    assert named == pytest.approx(limit, abs=1e-3)
    assert steep_limit_by_hand(few_items(k), model) == pytest.approx(
        named, abs=1e-3
    )
    assert named - 0.011 < model.log_likelihood < named > before + 0.3
    beta = dict(zip(model.parameter_names, model.params))["beta"]
    assert beta >= 128 and f"at beta = {beta:.3g}," in said[0]
    with pytest.raises(ValueError, match="has no finite maximum"):
        model.standard_errors()
    # (a survival curve all the same, of a model close to the limit)
    now = few_items(k)
    curve = model.predict(
        markers=now["markers"][0],
        given=float(now["x"][0]),
        Z=now["Z"][0],
    ).sf(now["x"][0] + np.array([0.0, 0.5, 1.0, 3.0]))
    assert curve[0] == 1.0 and np.all(np.diff(curve) <= 1e-9)
    assert np.all((curve >= 0) & (curve <= 1))


def test_a_maximum_at_a_steep_hazard_is_found():
    # The search ended at 19.181 and a shape of 4.5. The maximum is at a shape
    # of some 300, 27.39 by hand, and is higher than the limit, 27.29
    model, _ = fitted(314, WeibullJointPH)
    assert model.maximum != "no finite maximum"
    assert model.log_likelihood == pytest.approx(27.39, abs=0.05)


@pytest.mark.parametrize(
    "k, highest, shape, reported",
    [(74, 20.550, 8.2e-6, 20.122), (386, 20.513, 8.1e-7, 20.0)],
)
def test_a_maximum_whose_alpha_is_no_number(k, highest, shape, reported):
    # The search held alpha itself, and ended where that was 1e-287 or
    # infinite. The model had predictions of nan
    model, said = fitted(k, WeibullJointPH)
    assert model.maximum == "unverified"
    numbers = re.match(
        r"The joint likelihood's maximum, a log-likelihood of (\S+), is at a "
        r"shape beta of (\S+), where alpha is .* any number a computer holds",
        said[0],
    ).groups()
    assert float(numbers[0]) == pytest.approx(highest, abs=1e-3)
    assert float(numbers[1]) == pytest.approx(shape, rel=0.02)
    given = dict(zip(model.parameter_names, model.params))
    assert 0 < given["alpha"] < np.inf
    assert 680 < abs(np.log(given["alpha"])) < 700
    assert model.log_likelihood == pytest.approx(reported, abs=0.01)
    data = few_items(k)
    for z in np.unique(data["Z"], axis=0):
        curve = model.sf([0.5, 2.0, 4.0, 8.0], Z=z)
        assert np.all((curve > 0) & (curve < 1) & np.isfinite(curve))
        assert np.all(np.diff(curve) < 0)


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
    assert fitted(0, WeibullJointPH)[0].maximum in PASSED_CHECKS


@pytest.mark.parametrize("survival", ["AFT", "PH"])
def test_the_straight_coordinates_go_there_and_back(survival):
    layout = Layout(2, 2, (0, 1), links=("value", "slope"), survival=survival)
    assert Straight.of(layout)
    assert not Straight.of(Layout(2, 2, (0, 1), n_causes=2))
    u = np.random.default_rng(3).normal(size=layout.pack(_theta()).size)
    line = Straight(layout)
    np.testing.assert_allclose(line.to_u(line.from_u(u)), u, rtol=1e-12)
    theta = layout.unpack(u)
    assert line.shape_of(u) == pytest.approx(theta["beta"])
    for shape in (0.01, 1000.0):
        there = Straight(layout, shape)
        held = layout.unpack(there.to_u(there.from_u(u)))
        assert held["beta"] == pytest.approx(shape)
        # along the line the terms of log H, over 1 + the shape, are the same
        for at in (theta, held):
            at["terms"] = np.r_[at["log_alpha"], at["gamma"], at["zeta"]]
            grows = np.ones(5) if survival == "PH" else np.full(5, at["beta"])
            grows[0] = at["beta"]
            at["terms"] = at["terms"] * grows / (1 + at["beta"])
        np.testing.assert_allclose(held["terms"], theta["terms"])
        np.testing.assert_allclose(held["mu"], theta["mu"])
        np.testing.assert_allclose(held["L"], theta["L"])


def _theta():
    return {
        "mu": np.zeros(2),
        "Delta": np.zeros((2, 2)),
        "L": np.eye(2),
        "sigma": 1.0,
        "log_alpha": 0.0,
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
    near = line.small_shapes(layout.pack({**theta, "log_alpha": 1.0}))
    assert near == [0.02, 0.01, 0.005]
    farther = line.small_shapes(layout.pack({**theta, "log_alpha": 20.0}))
    np.testing.assert_allclose(farther, [4 / 60, 2 / 60, 1 / 60])
    far = layout.pack({**theta, "log_alpha": 80.0})
    assert line.small_shapes(far) == []


def test_a_bootstrap_does_not_look_for_the_limit(monkeypatch):
    # A resample that runs off is kept as it is: minutes each, for nothing.
    # (Of the first 20 resamples of these items 9 do not pass their checks)
    model, _ = fitted(1)
    looked = []

    def steep(model, arrays, best, least):
        looked.append(least)
        return None, []

    monkeypatch.setattr(joint_ph, "_towards_steep", steep)
    ends = model.param_cb(
        "beta", method="bootstrap", n_boot=20, random_state=0
    )
    assert np.all(np.isfinite(ends)) and ends[0] < ends[1]
    assert not looked
    fitted(19)
    assert len(looked) == 1


def test_the_ends_are_not_searched_for_what_other_searches_do_not_mend(
    monkeypatch,
):
    # The paths turn at an age that their class does not name, so the
    # likelihood is not known to 1e-6. The search is at its maximum all the
    # same: 150 items took more than 40 minutes on the way to the ends
    data = simulate_path(
        NamedHinge(),
        [3.0, 0.5 / 365, 2.0 / 365],
        [0.5, 0.3 / 365, 0.0],
        0.4,
        n=40,
        seed=4,
    )
    searches = []
    search = joint_ph._maximise

    def counted(*args, **kwargs):
        searches.append(1)
        return search(*args, **kwargs)

    monkeypatch.setattr(joint_ph, "_maximise", counted)
    monkeypatch.setattr(joint_ph, "_searched_straight", None)
    with pytest.warns(UserWarning, match="known no better than to"):
        model = JointPH(Weibull, Hinge(), varying=("a", "b")).fit(
            data, marker_reference=CENTRE
        )
    assert model.maximum == "unverified" and len(searches) == 1


def test_the_steep_end_is_not_searched_without_nodes_for_it(monkeypatch):
    # (more than 50 items, or three varying parameters)
    monkeypatch.setattr(joint_ph, "can_be_steep", lambda model, arrays: False)
    monkeypatch.setattr(joint_ph, "STEEPER", None)
    assert fitted(19)[0].maximum == "unverified"
