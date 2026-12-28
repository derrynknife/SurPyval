"""The likelihood-ratio bounds of a model with an offset off a drawing of the
region's edge (``_quick_offsets``)."""

import pickle
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2, gamma, logistic, norm

import surpyval as sp
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.quick import NotQuick
from surpyval.univariate.parametric import _quick_offsets as quick
from surpyval.univariate.parametric._likelihood_ratio_extended import (
    ExtendedProblem,
)

LAWS = {
    "Weibull": lambda r, n: 20 * r.weibull(2.5, n),
    "LogNormal": lambda r, n: np.exp(3 + 0.4 * r.normal(size=n)),
    "LogLogistic": lambda r, n: 20 * np.exp(r.logistic(size=n) / 4),
    "Gamma": lambda r, n: r.gamma(4, 5, n),
}


def quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def sample(law, seed, rows="failures", units=40):
    rng = np.random.default_rng([seed, 2521])
    x = np.round(10 + LAWS[law](rng, units), 3)
    c = np.zeros(units, dtype=int)
    if rows == "mixed":
        c = rng.choice([0, 1, -1, 2], units, p=[0.6, 0.15, 0.1, 0.15])
        c[np.argsort(x)[:2]] = 0
        x = [[a, a + 3.0] if k == 2 else a for a, k in zip(x, c)]
    return {"x": x, "c": c, "n": rng.integers(1, 3, units)}


def fitted(law, *how, **kwargs):
    fit = getattr(sp, law).fit
    return quiet(fit, **sample(law, *how, **kwargs), offset=True)


def ask(model, what, at, **how):
    """The bound, and whether anything was said."""
    calls = {
        "param": lambda: model.param_cb(at, method="lr", **how),
        "sf": lambda: model.cb([at], method="lr", **how),
        "hf": lambda: model.cb([at], on="hf", method="lr", **how),
        "qf": lambda: model.quantile_cb(at, method="lr", **how),
        "mean": lambda: model.mean_cb(method="lr", **how),
    }
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        return np.ravel(calls[what]()), [str(one.message) for one in said]


CASES = [
    ("Weibull", 1, "failures", "param", "gamma", {}),
    ("Weibull", 2, "mixed", "param", "beta", {"alpha_ci": 0.01}),
    ("Weibull", 3, "failures", "qf", 0.1, {"alpha_ci": 0.2}),
    ("LogNormal", 4, "mixed", "param", "mu", {}),
    ("LogNormal", 5, "failures", "sf", 30.0, {"bound": "lower"}),
    ("LogNormal", 6, "failures", "mean", None, {}),
    ("LogLogistic", 7, "mixed", "sf", 25.0, {}),
    ("LogLogistic", 8, "failures", "hf", 30.0, {"bound": "upper"}),
    ("Gamma", 9, "failures", "param", "alpha", {}),
    ("Gamma", 10, "failures", "sf", 25.0, {}),
]


@pytest.mark.parametrize("law, seed, rows, what, at, how", CASES)
def test_the_ends_are_those_of_the_shared_search(
    monkeypatch, law, seed, rows, what, at, how
):
    looks = []
    whole = ExtendedProblem.full_neg_ll
    monkeypatch.setattr(
        ExtendedProblem,
        "full_neg_ll",
        lambda self, theta: looks.append(1) or whole(self, theta),
    )
    ours, said = ask(fitted(law, seed, rows), what, at, **how)
    assert len(looks) < 1000
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_quick", False)
    theirs, also = ask(fitted(law, seed, rows), what, at, **how)
    assert len(looks) > 5000
    size = np.max(np.abs(theirs))
    assert ours == pytest.approx(theirs, abs=1e-6 * size)
    assert said == also


def _log_likelihood(law, x, n, theta):
    """Written out, for failures alone."""
    g, a, b = theta
    w = x - g
    if law == "Gamma":
        return n @ gamma.logpdf(w, a, scale=1 / b)
    if law == "LogNormal":
        return n @ (norm.logpdf(np.log(w), a, b) - np.log(w))
    z = b * np.log(w / a)
    if law == "LogLogistic":
        return n @ (logistic.logpdf(z) + np.log(b / w))
    return n @ (z - np.exp(z) + np.log(b / w))


@pytest.mark.parametrize("law", LAWS)
def test_an_end_is_on_its_own_profile(law):
    """The best of the likelihood written out with the parameter held at its
    end is half the critical value below the best of all."""
    data = sample(law, 13 if law in ("LogLogistic", "Gamma") else 12)
    model = quiet(getattr(sp, law).fit, **data, offset=True)
    first = data["x"].min()

    def least(held, at):
        def neg_ll(u):
            theta = np.insert(u, held, at) if held is not None else u
            bad = theta[0] >= first or theta[2] <= 0
            if bad or (law != "LogNormal" and theta[1] <= 0):
                return np.inf
            with np.errstate(all="ignore"):
                return -_log_likelihood(law, data["x"], data["n"], theta)

        start = np.array([model.gamma, *model.params], dtype=float)
        best = np.delete(start, held) if held is not None else start
        for _ in range(6):
            found = minimize(
                neg_ll,
                best,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000},
            )
            best = found.x
        return found.fun

    top = least(None, None)
    name = model.dist.parameter_names[1]
    for end in ask(model, "param", name)[0]:
        deviance = 2 * (least(2, end) - top)
        assert deviance == pytest.approx(chi2.ppf(0.95, 1), abs=2e-4)


def test_a_drawing_is_on_the_edge():
    searches = fitted("LogNormal", 4, "mixed")._lr_extended()
    region = quick.region_at(searches, 3.0)
    along, ray, theta = region.mesh()
    assert theta.shape == (len(ray), len(along), 3)
    best = searches._lr_reference_nll()
    for one in theta[::5, ::5].reshape(-1, 3):
        assert 2 * (searches._lr_neg_ll(one) - best) == pytest.approx(3.0)


def test_an_offset_without_a_lower_end(monkeypatch):
    # (left skewed: the limit of the family, a Gumbel, is in the region)
    x = 100 - 20 * np.random.default_rng(3).weibull(1.6, 25)
    model = quiet(sp.Weibull.fit, x, offset=True)
    ours, said = ask(model, "param", "gamma")
    assert quick.region_at(model._lr_extended(), chi2.ppf(0.95, 1)).open
    assert ours[0] == -np.inf
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_quick", False)
    again = quiet(sp.Weibull.fit, x, offset=True)
    theirs, also = ask(again, "param", "gamma")
    assert theirs[0] == -np.inf and said == also
    assert ours[1] == pytest.approx(theirs[1], rel=1e-7)


def test_a_region_that_reaches_the_first_failure():
    model = fitted("Weibull", 0, units=9)
    searches = model._lr_extended()
    assert quick.region_at(searches, chi2.ppf(0.99, 1)) == quick.CORNER
    assert searches._lr_corner(chi2.ppf(0.99, 1))
    ends, said = ask(model, "sf", 25.0, alpha_ci=0.01)
    assert np.isnan(ends).all() and said


def test_what_it_is_not_for():
    data = sample("Weibull", 1)
    crit = chi2.ppf(0.95, 1)
    for more in (
        {"tl": 5.0},
        {"lfp": True},
        {"fixed": {"beta": 2.0}},
        {"hr": 2.0},
    ):
        model = quiet(sp.Weibull.fit, **data, offset=True, **more)
        searches = model._lr_extended()
        assert isinstance(quick.region_at(searches, crit), str)
        with pytest.raises(NotQuick):
            quick.offset_end(searches, 0, [0, 1, 2], crit, 1.0)
    # (a Gamma's units still running)
    data["c"][-1] = 1
    model = quiet(sp.Gamma.fit, **data, offset=True)
    assert isinstance(quick.region_at(model._lr_extended(), crit), str)


def test_a_time_that_some_offsets_are_past():
    """The survival is 1 on a part of the edge."""
    model = fitted("Weibull", 1)
    x = float(model.gamma) + 0.5
    (low,), said = ask(model, "sf", x, bound="lower")
    assert 0 < low < float(model.sf(x)) and not said


def test_the_order_of_the_calls_and_a_pickle():
    first, second = fitted("Weibull", 1), fitted("Weibull", 1)
    alone = ask(first, "sf", 25.0)[0]
    for at in ("gamma", "beta"):
        ask(second, "param", at, alpha_ci=0.2)
    assert ask(second, "sf", 25.0)[0].tolist() == alone.tolist()
    again = pickle.loads(pickle.dumps(second))
    assert ask(again, "sf", 25.0)[0].tolist() == alone.tolist()
