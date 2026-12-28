"""A repair fit that ran off to a flat place far out says so (it passed for a
peak, ``"not proven"``, without a warning)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import (
    ARA,
    ARI,
    HPP,
    GeneralizedRenewal,
    ProportionalIntensityARA,
    ProportionalIntensityRenewal,
)
from surpyval.recurrent.renewal import _far_out
from surpyval.recurrent.renewal.renewal_regression import ProportionalLife
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.recurrent_utils import handle_xicn

# Samples of a survey of random histories: items, ages, and failures (0)
FALLING = {
    "x": [4.62, 5.278, 10.295, 4.05, 6.364, 7.403, 8.664, 8.788, 10.078]
    + [10.503, 18.962, 9.32, 9.932, 10.99, 11.216, 13.514, 14.553, 15.416]
    + [16.176],
    "i": [1] * 3 + [2] * 8 + [3] * 8,
    "c": [0, 0, 1] + [0] * 7 + [1] + [0] * 7 + [1],
}
OBSERVED = {
    "x": [8.481, 9.405, 9.449, 11.594, 18.63, 32.088, 38.492],
    "i": [1, 1, 1, 1, 2, 2, 2],
    "c": [0] * 7,
}
STEADY = {
    "x": [1.129, 12.797, 37.905, 38.515, 0.025, 9.344, 12.262, 25.17]
    + [73.852, 113.769, 147.538, 153.34, 7.563, 8.847, 13.454, 18.314],
    "i": [1] * 4 + [2] * 8 + [3] * 4,
    "c": [0, 0, 0, 1] + [0] * 7 + [1] + [0, 0, 0, 1],
}
A_PEAK = {
    "x": [9.975, 10.138, 10.781, 12.361, 14.165, 7.248, 7.622, 8.389]
    + [8.598, 9.271],
    "i": [1] * 5 + [2] * 5,
    "c": [0] * 10,
}


def _fit(fit, *args, **how):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit(*args, **how)
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("data, kijima", [(FALLING, "ii"), (OBSERVED, "i")])
def test_a_repair_that_runs_off_is_said(data, kijima):
    model, said = _fit(
        GeneralizedRenewal.fit, **data, dist=sp.Gamma, kijima=kijima
    )
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum: ")
    assert f"q runs off: from the fitted {model.q:.4g} on" in said[0]
    # It nears a law of its own: a Gamma life to the first failure, and
    # gaps of a constant rate, the Gamma's own at the highest ages, after it
    shape, rate = model.model.params
    x, i, c = (np.asarray(data[k]) for k in "xic")
    first = np.r_[True, i[1:] != i[:-1]]
    gap = np.where(first, x, np.diff(x, prepend=0))
    new = sp.Gamma.log_df(x[first], shape, rate).sum()
    later = np.sum((c[~first] == 0) * np.log(rate) - rate * gap[~first])
    assert model.log_likelihood == pytest.approx(new + later, abs=1e-4)


@pytest.mark.parametrize(
    "fit, how, name",
    [
        (GeneralizedRenewal.fit, {"kijima": "i"}, "q"),
        (GeneralizedRenewal.fit, {"kijima": "ii"}, "q"),
        (ARA.fit, {"m": 1}, "rho"),
        (ARA.fit, {"m": np.inf}, "rho"),
    ],
)
def test_a_life_without_an_age_is_said(fit, how, name):
    model, said = _fit(fit, **STEADY, dist=sp.Logistic, **how)
    assert model.maximum == "no finite maximum" and len(said) == 1
    assert "the Logistic life runs off to a constant rate" in said[0]
    assert f"every {name} is as good as the fitted" in said[0]
    # The limit is the homogeneous Poisson process's likelihood
    failures, watched = 13, 38.515 + 153.34 + 18.314
    limit = failures * (np.log(failures / watched) - 1)
    assert model.log_likelihood == pytest.approx(limit, abs=1e-6)


@pytest.mark.parametrize("z", [None, [-1.26, 2.57, 0.48]])
@pytest.mark.parametrize("mu", [-150.0, -272.9, -4417.0, -1e7])
def test_where_the_search_stopped_does_not_matter(mu, z):
    # Which place on the flat way out it is turns on rounding, and so on the
    # processor: the same is said of all
    how = {"dist": sp.Logistic, "m": 1}
    if z is None:
        model, _ = _fit(ARA.fit, **STEADY, **how)
        dist, beta = sp.Logistic, []
    else:
        Z = np.array(z)[np.array(STEADY["i"]) - 1][:, None]
        x, i, c = STEADY["x"], STEADY["i"], STEADY["c"]
        model, _ = _fit(ProportionalIntensityARA.fit, x, Z, i, c, **how)
        dist = ProportionalLife(sp.Logistic, Z, ["coef_0"])
        beta = [model._mle[-1]]
    data = handle_xicn(STEADY["x"], STEADY["i"], STEADY["c"])
    at = np.r_[0.7, mu, model._mle[2], beta]
    limit = _far_out.constant_rate(data, dist, at)
    assert model.log_likelihood == pytest.approx(limit, abs=1e-6)
    out = _far_out.life_forgets(
        data, dist, model._neg_ll, at, [(0, 1)], ran_off=True
    )
    assert "the Logistic life runs off to a constant rate" in out.why
    # A life with an age left is not on that way
    at[1] = 5.0
    assert not _far_out.life_forgets(
        data, dist, model._neg_ll, at, [(0, 1)], ran_off=True
    )


@pytest.mark.parametrize("m", [1, np.inf])
def test_minimal_repair_of_a_constant_rate_is_no_run_off(m):
    # (ARI's best answer is a constant rate, which it reaches at rho = 0)
    x = [9.0, 17.0, 23.0, 28.0, 32.0, 35.0, 37.0, 11.0, 20.0, 29.0, 33.0]
    x += [36.0, 38.0, 39.0, 8.0, 15.0, 22.0, 26.0, 31.0, 33.0, 34.0]
    model, said = _fit(ARI.fit, x, np.repeat([1, 2, 3], 7), baseline=HPP, m=m)
    assert model.rho == pytest.approx(0, abs=1e-6)
    assert model.maximum in ("verified", "not proven") and not said


@pytest.mark.parametrize("kijima", ["i", "ii"])
@pytest.mark.parametrize("dist", [sp.LogNormal, sp.LogLogistic])
def test_no_item_failed_again_is_refused(dist, kijima):
    # The first of these was fitted with q = 6.6e7, "not proven", without a
    # warning. (Theorem 17 (b) of docs/proofs/repair.rst)
    data = {
        "x": [0.001, 0.012788975696696759, 0.012619395607181217],
        "i": [0, 0, 1],
        "c": [0, 1, 1],
    }
    with pytest.raises(NoFiniteMaximumError, match="rising as q runs off"):
        GeneralizedRenewal.fit(**data, dist=dist, kijima=kijima)
    # A larger q is better with any life that has one
    with fit_anyway():
        model, said = _fit(
            GeneralizedRenewal.fit, **data, dist=dist, kijima=kijima
        )
    assert model.maximum == "no finite maximum" and len(said) == 1
    for q in (1.0, 10.0, 1e3):
        at, on = (np.r_[k * q, model.model.params] for k in (1, 10))
        assert model._neg_ll(on) < model._neg_ll(at)
    assert model.maximum_exists is False
    # With a life whose hazard has another end nothing is proven, and it says
    # where it went
    model, said = _fit(GeneralizedRenewal.fit, **data, dist=sp.Gamma)
    assert model.maximum == "no finite maximum"
    assert "q runs off" in said[0]


def test_a_peak_far_out_is_kept():
    # q = 97.5 is 2e-5 better than any further one
    model, said = _fit(
        GeneralizedRenewal.fit, **A_PEAK, dist=sp.Gamma, kijima="i"
    )
    assert model.q == pytest.approx(97.5, rel=1e-2)
    assert model.maximum == "not proven" and not said


@pytest.mark.parametrize(
    "fit, data, z, dist, how, why",
    [
        (
            ProportionalIntensityRenewal.fit,
            FALLING,
            [0.82, 0.33, -1.3],
            sp.Gamma,
            {"kijima": "ii"},
            "q runs off",
        ),
        (
            ProportionalIntensityARA.fit,
            STEADY,
            [-1.26, 2.57, 0.48],
            sp.Logistic,
            {},
            "the Logistic life runs off to a constant rate",
        ),
    ],
)
def test_with_covariates_too(fit, data, z, dist, how, why):
    Z = np.array(z)[np.array(data["i"]) - 1][:, None]
    model, said = _fit(
        fit, data["x"], Z, data["i"], data["c"], dist=dist, **how
    )
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and why in said[0]


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_no_item_failed_again_is_kept_at_a_peak(unit):
    # The search went out to q = 1e8, and there is a peak at perfect repair
    x = np.array([4.0, 5.5, 6.0, 8.0, 9.0, 11.0, 5.0, 7.5])
    i, c = [0, 0, 1, 1, 2, 2, 3, 3], [0, 1] * 4
    model, said = _fit(
        GeneralizedRenewal.fit, x * unit, i, c, dist=sp.LogNormal
    )
    assert model.maximum == "local maximum" and model.q < 1e-3
    assert len(said) == 1 and "no highest point" in said[0]
    # (there the hazard rises over the gaps after a repair)
    neg_ll, life = model._neg_ll, model.model.params
    assert neg_ll(np.r_[0.1, life]) > neg_ll(np.r_[0.0, life])


def test_a_bootstrap_does_not_search_further_out(monkeypatch):
    searches = []
    search = _far_out._best_at

    def counted(*args):
        searches.append(args[1])
        return search(*args)

    monkeypatch.setattr(_far_out, "_best_at", counted)
    model, _ = _fit(
        GeneralizedRenewal.fit, **FALLING, dist=sp.Gamma, kijima="ii"
    )
    assert len(searches) == 2
    with fit_anyway():
        _fit(GeneralizedRenewal.fit, **FALLING, dist=sp.Gamma, kijima="ii")
    _fit(model.param_cb, "q", method="bootstrap", n_boot=5, random_state=1)
    assert len(searches) == 2


@pytest.mark.parametrize("q", [0.5, 2.0, 1e7])
@pytest.mark.parametrize("kijima", ["i", "ii"])
def test_an_exponential_life_is_no_run_off(kijima, q):
    # Every q is as good, and the fit is at the best rate: only that q cannot
    # be estimated is said. (Two fleets: a fit of 20 rows or fewer is proven
    # before this is asked.)
    items = np.array(STEADY["i"])
    model, said = _fit(
        GeneralizedRenewal.fit,
        STEADY["x"] * 2,
        np.r_[items, items + 3],
        STEADY["c"] * 2,
        dist=sp.Exponential,
        kijima=kijima,
        init=[q, 0.05],
    )
    assert model.maximum == "not proven"
    assert len(said) == 1 and "cannot be estimated" in said[0]
    assert model.model.params[0] == pytest.approx(13 / 210.169, rel=1e-5)


def test_a_peak_past_a_million_is_kept():
    # Two items whose first gaps are nearly the same: a life that is nearly
    # all there, and a very old item after it (near Theorem 17 (a))
    x = [0.167, 0.4717, 0.9791, 5.0661, 5.8744]
    x += [0.1682, 1.3038, 2.3251, 4.7901, 5.3997, 8.7754]
    i, c = [0] * 5 + [1] * 6, [0] * 4 + [1] + [0] * 5 + [1]
    model, said = _fit(GeneralizedRenewal.fit, x, i, c, dist=sp.LogNormal)
    assert model.q > 1e6 and model.maximum == "not proven" and not said
    # It is lower at a larger q, with the best life there
    for q in (3 * model.q, 10 * model.q):
        lowest, _ = model._restricted_maximum(q, [model.model.params])
        assert -lowest < model.log_likelihood - 0.1
