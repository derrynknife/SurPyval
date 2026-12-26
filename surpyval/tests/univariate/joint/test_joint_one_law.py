"""Joint fits of items whose failures are nearly on one Weibull law.

The likelihood then has a peak at a shape of thousands and more, narrow in
``alpha`` and the covariates' coefficients. A search from anywhere else passed
it by, and spent a minute or more to end ``"unverified"`` below what the
lifetimes give with no marker at all. The likelihoods are checked by one that
knows nothing of the package's (``test_joint_steep.by_hand``)."""

from types import SimpleNamespace

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.univariate.joint._few_items import few_items, one_law_items
from surpyval.tests.univariate.joint.test_joint_quadrature import (
    likelihood_by_hand,
)
from surpyval.univariate.joint import joint_ph
from surpyval.univariate.joint._likelihood import Layout
from surpyval.univariate.joint._markers import (
    _lifetimes_alone,
    survival_start,
)
from surpyval.univariate.joint.joint_ph import likelihood_parts
from surpyval.utils.no_maximum import PASSED_CHECKS


@pytest.mark.parametrize("k, e, was", [(0, 1e-4, 43.667), (0, 3e-5, 33.676)])
def test_a_fit_is_no_lower_than_the_lifetimes_alone(k, e, was):
    data = one_law_items(k, e)
    model = sp.WeibullJointPH.fit(**data)
    assert model.maximum in PASSED_CHECKS
    assert model.log_likelihood > was + 10
    true = likelihood_by_hand(model, data)
    assert model.log_likelihood == pytest.approx(true, abs=1e-4)
    # the regression of the lifetimes, by the same paths
    lik, arrays, u = likelihood_parts(model, **data)
    theta = lik.layout.unpack(u)
    alone = survival_start(lik, arrays, theta, plain=True)
    assert alone["beta"] > 1e4 and np.all(alone["zeta"] == 0)
    below = likelihood_by_hand(model, data, alone)
    assert was + 5 < below < true


class _Started(Exception):
    """Where a fit's first search is to start."""


@pytest.mark.parametrize("k", [3, 5, 9])
@pytest.mark.parametrize("survival", ["PH", "AFT"])
def test_the_lifetimes_alone_are_the_weibull_regression(
    k, survival, monkeypatch
):
    # with counts, late entry, items found failed and some that are there
    # because they failed
    data = few_items(k)
    n, late = len(data["x"]), np.arange(len(data["x"])) % 3 == 0
    given = dict(
        n=1 + np.arange(n) % 3,
        tl=np.where(late & (data["c"] != -1), 0.2 * data["x"], -np.inf),
        tr=np.where((data["c"] == 0) & ~late, 2.0 * data["x"], np.inf),
    )
    data["markers"] = [
        {age: y for age, y in item.items() if age >= start}
        for item, start in zip(data["markers"], given["tl"])
    ]

    def started(*at):
        raise _Started(*at)

    monkeypatch.setattr(joint_ph, "_from_the_lifetimes", started)
    with pytest.raises(_Started) as at:
        getattr(sp, f"WeibullJoint{survival}").fit(**data, **given)
    alone = survival_start(*at.value.args, plain=True)
    assert np.all(alone["zeta"] == 0)
    zbar = np.average(data["Z"], axis=0, weights=given["n"])
    own = getattr(sp, f"Weibull{survival}").fit(
        data["x"], data["Z"] - zbar, c=data["c"], **given
    )
    assert own.maximum in PASSED_CHECKS
    got = [np.exp(alone["log_alpha"]), alone["beta"], *alone["gamma"]]
    np.testing.assert_allclose(got, own.params, rtol=1e-4, atol=1e-4)


def test_items_that_enter_just_before_they_fail_do_not_run_off():
    # Each cumulative hazard and that at the item's entry were both held at
    # e^300, and cancelled: the start was a shape of 1 at a hazard of e^954
    T = np.array([1.000908, 0.999576, 0.999849, 0.999358])
    L = np.array([0.999509, 0.998665, 0.999466, 0.997864])
    none = np.full(4, np.inf)
    arrays = SimpleNamespace(
        T=T,
        L=L,
        U=none,
        Rt=none,
        d=np.ones(4),
        w=np.ones(4),
        Z=np.ones((4, 0)),
    )
    layout = Layout(2, 0, (0, 1))
    alone = _lifetimes_alone(layout, arrays, {})

    def log_likelihood(shape, log_scale):
        log_H = shape * (np.log(T) - log_scale)
        log_H_L = shape * (np.log(L) - log_scale)
        return np.sum(
            np.log(shape / T) + log_H - np.exp(log_H) + np.exp(log_H_L)
        )

    best = log_likelihood(alone["beta"], float(alone["log_alpha"]))
    shapes = np.geomspace(1.0, 1e5, 201)[:, None]
    scales = np.linspace(-0.01, 0.01, 401)
    with np.errstate(all="ignore"):
        grid = [[log_likelihood(k[0], m) for m in scales] for k in shapes]
    assert best >= np.nanmax(np.where(np.isfinite(grid), grid, -np.inf))
    assert 100 < alone["beta"] < 1e5


def test_only_lifetimes_on_one_law_start_without_their_paths(monkeypatch):
    first = []
    search = joint_ph._maximise

    def starts(model, arrays, theta, *args, **kwargs):
        first.append(float(np.ravel(theta["zeta"])[0]))
        return search(model, arrays, theta, *args, **kwargs)

    monkeypatch.setattr(joint_ph, "_maximise", starts)
    for data, on_one_law in (
        (few_items(0), False),
        (one_law_items(0, 1e-3), True),
    ):
        first.clear()
        assert sp.WeibullJointPH.fit(**data).maximum in PASSED_CHECKS
        assert (first[0] == 0) == on_one_law
