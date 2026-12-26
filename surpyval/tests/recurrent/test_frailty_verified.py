"""What the fits with a frailty say is proven of their maximum, against a
separate search of the model's own likelihood from many starts. Seeds were
fixed first."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval.recurrent import (
    HPP,
    CauseSpecificFrailty,
    CoxLewis,
    CrowAMSAA,
    Duane,
    ProportionalIntensityNHPP,
    RecurrentCoxFrailty,
    SharedFrailtyModel,
)
from surpyval.recurrent._frailty_proof import check_shared
from surpyval.recurrent.regression._cox_frailty_proof import (
    check_recurrent_cox_frailty,
)
from surpyval.recurrent.shared_frailty import fit_shared_frailty
from surpyval.utils.recurrent_utils import handle_xicn

FAMILIES = ["gamma", "lognormal", "inverse_gaussian"]


def fleet(rng, G, theta, late=False, types=1):
    """The rows of ``G`` systems under a power law, with a covariate."""
    out = {key: [] for key in "xicezt"}
    for g in range(G):
        u = rng.gamma(1 / theta, theta) if theta else 1.0
        end, start = rng.uniform(50, 100), (rng.uniform(5, 30) if late else 0)
        z, events = rng.normal(), []
        for k in range(types):
            b = 1.4 - 0.5 * k
            lo, hi = (start / 100) ** b, (end / 100) ** b
            n = rng.poisson(5 * u * np.exp(0.4 * z) * (hi - lo))
            ages = 100 * rng.uniform(lo, hi, n) ** (1 / b)
            events += [(age, "ab"[k]) for age in ages]
        events.sort()
        rows = len(events) + 1
        out["x"] += [age for age, _ in events] + [end]
        out["e"] += [kind for _, kind in events] + [None]
        out["c"] += [0] * (rows - 1) + [1]
        out["i"] += [g] * rows
        out["z"] += [[z]] * rows
        out["t"] += [start] * rows
    out["e"] = np.array(out["e"], dtype=object)
    return {
        key: value if key == "e" else np.array(value)
        for key, value in out.items()
    }


def fitted(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def highest(model, rng, theta):
    """The highest log-likelihood from eight starts about the fit, with the
    parameters above 0 on their logs."""
    at = np.asarray(model.params, dtype=float).copy()
    if at[theta] == 0:
        at[theta] = 0.05
    positive = np.array(
        [bound[0] == 0 for bound in model._parameter_bounds()], dtype=bool
    )

    def natural(t):
        with np.errstate(all="ignore"):
            return np.where(positive, np.exp(t), t)

    def fun(t):
        with np.errstate(all="ignore"):
            out = model._neg_ll(natural(t))
        return out if np.isfinite(out) else 1e300

    base = np.where(positive, np.log(np.where(positive, at, 1.0)), at)
    best = np.inf
    for _ in range(8):
        start = base + rng.normal(size=at.size) * 0.4
        start[theta] = np.log(np.exp(rng.uniform(-5, 2)))
        res = minimize(
            fun, start, method="Nelder-Mead", options={"maxiter": 900}
        )
        best = min(best, res.fun)
    return -best


@pytest.mark.parametrize("family", FAMILIES)
def test_a_verified_fit_is_the_highest(family):
    rng = np.random.default_rng(20261228)
    said = set()
    for k, theta in enumerate((0.0, 0.3, 1.5, 0.0, 0.6)):
        G, late = int(rng.integers(5, 14)), k % 2 == 1
        d = fleet(rng, G, theta, late)
        dist = (CrowAMSAA, CoxLewis, Duane)[k % 3]
        more = {"tl": d["t"]} if late else {}
        model = fitted(
            lambda: (
                ProportionalIntensityNHPP.fit(
                    d["x"],
                    d["z"],
                    d["i"],
                    d["c"],
                    baseline=dist,
                    frailty=family,
                    **more,
                )
                if k > 2
                else dist.fit(d["x"], d["i"], d["c"], frailty=family, **more)
            )
        )
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= 1e-6
        assert highest(model, rng, 2) <= model.log_likelihood + 2e-6
        said.add(model.theta > 0)
        again = SharedFrailtyModel.from_dict(model.to_dict())
        assert again.maximum == "verified"
        assert again.maximum_gap == model.maximum_gap
    assert said == {True, False}


def test_a_verified_fit_of_two_types_is_the_highest():
    rng = np.random.default_rng(20261229)
    for baseline, theta, late in (
        (CrowAMSAA, 0.8, False),
        (HPP, 0.0, False),
        (CrowAMSAA, 0.4, True),
        ({"a": CoxLewis, "b": HPP}, 1.5, False),
    ):
        d = fleet(rng, 10, theta, late, types=2)
        more = {"tl": d["t"]} if late else {}
        model = fitted(
            lambda: CauseSpecificFrailty.fit(
                d["x"], i=d["i"], c=d["c"], e=d["e"], baseline=baseline, **more
            )
        )
        assert model.maximum == "verified" and model.maximum_gap <= 1e-6
        best = highest(model, rng, len(model.params) - 1)
        assert best <= model.log_likelihood + 2e-6


@pytest.mark.parametrize("family", FAMILIES)
def test_systems_without_an_event_leave_a_maximum(family):
    """Many of them say that systems differ; the variance is finite."""
    x = [10.0, 25, 40, 60, 5, 60] + [60.0] * 12
    i = [1, 1, 1, 1, 2, 2, *range(3, 15)]
    c = [0, 0, 0, 1, 0, 1] + [1] * 12
    model = fitted(lambda: CrowAMSAA.fit(x, i, c, frailty=family))
    assert model.theta > 0 and model.maximum == "verified"


def test_a_shape_with_an_edge_that_is_best_is_not_verified():
    """Watched late, with every event soon after: the likelihood rises as the
    power law's shape goes to 0, which no law of the family reaches."""
    x = [10.5, 11, 12, 90, 10.2, 11, 95, 10.9, 80]
    i, c = [1, 1, 1, 1, 2, 2, 2, 3, 3], [0, 0, 0, 1, 0, 0, 1, 0, 1]
    data = handle_xicn(x, i, c, tl=np.full(9, 10.0))
    for family in FAMILIES:
        model = fitted(lambda: fit_shared_frailty(CrowAMSAA, data, family))
        assert model.maximum == "unverified" and model.maximum_gap is None
    line = fitted(lambda: fit_shared_frailty(CoxLewis, data, "gamma"))
    assert line.maximum == "verified"


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_a_cox_frailty_is_proven_on_request(family):
    """The likelihood with the jumps profiled out, over a grid of variances,
    is nowhere above a fit that is proven."""
    rng = np.random.default_rng(20261230)
    for k, theta in enumerate((0.0, 0.8, 0.3)):
        d = fleet(rng, 9, theta, types=1)
        x = np.ceil(d["x"]) + 0.5 * (d["c"] == 1) if k == 2 else d["x"]
        x = np.where(d["c"] == 1, x + 1.0, x)
        keep = np.r_[True, (x[1:] != x[:-1]) | (d["i"][1:] != d["i"][:-1])]
        rows = {key: d[key][keep] for key in "zic"}
        model = fitted(
            lambda: RecurrentCoxFrailty.fit(
                x[keep], rows["z"], i=rows["i"], c=rows["c"], family=family
            )
        )
        assert model.maximum == "not proven" and model.maximum_gap is None
        told = check_recurrent_cox_frailty(model)
        assert told.better is None and 0 <= told.gap <= 1e-6
        for other in np.geomspace(1e-3, 60.0, 12):
            at = fitted(
                lambda: RecurrentCoxFrailty.fit(
                    x[keep],
                    rows["z"],
                    i=rows["i"],
                    c=rows["c"],
                    family=family,
                    theta=other,
                )
            )
            assert at.maximum == "verified" and at.maximum_gap <= 1e-6
            assert -at._neg_ll <= -model._neg_ll + 2e-6
        again = type(at).from_dict(at.to_dict())
        assert again.maximum_gap == at.maximum_gap
        assert check_recurrent_cox_frailty(again).gap is None


def test_a_worse_cox_frailty_is_told_of_a_better():
    rng = np.random.default_rng(20261231)
    d = fleet(rng, 12, 0.8)
    model = fitted(
        lambda: RecurrentCoxFrailty.fit(d["x"], d["z"], i=d["i"], c=d["c"])
    )
    eta, beta = model._solution
    best = model.theta
    model.theta, model._solution = 1.4 * best, (eta, beta)
    told = check_recurrent_cox_frailty(model)
    assert told.gap is None
    # (the first it meets, at whatever variance: better than where it began)
    beta, theta = told.better
    at = fitted(
        lambda: RecurrentCoxFrailty.fit(
            d["x"], d["z"], i=d["i"], c=d["c"], theta=theta
        )
    )
    np.testing.assert_allclose(beta, at.beta, atol=1e-5)


def test_many_lognormal_clusters_are_left_for_a_request():
    rng = np.random.default_rng(20270101)
    d = fleet(rng, 310, 0.4)
    model = fitted(
        lambda: CrowAMSAA.fit(d["x"], d["i"], d["c"], frailty="lognormal")
    )
    assert model.maximum == "not proven" and model.maximum_gap is None
    assert check_shared(model).gap <= 1e-6
    small = fitted(
        lambda: CrowAMSAA.fit(d["x"], d["i"], d["c"], frailty="gamma")
    )
    assert small.maximum == "verified" and check_shared(small).gap <= 1e-6
