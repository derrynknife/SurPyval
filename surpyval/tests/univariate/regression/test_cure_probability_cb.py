"""``cure_probability_cb``: bounds on the share that never fails, of the
mixture-cure and the promotion-time cure regressions.

* the likelihood-ratio bound against a profile written here on the cured
  share itself: held at the bound, the likelihood is the chi-squared's half
  below its highest;
* every kind against the parameter's own bound, taken through the function;
* the Wald bound of the promotion-time model against flexsurvcure's
  (``test_promotion_time_cure.test_against_flexsurvcure``).
"""

import inspect
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.utils.no_maximum import fit_anyway

ROWS = [[0.0], [1.0]]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(20261225)
    z = rng.binomial(1, 0.5, 300).astype(float)
    fails = rng.random(300) < np.where(z == 1, 0.5, 0.25)
    life = np.where(fails, 100 * rng.weibull(1.7, 300), np.inf)
    x = np.minimum(life, 400.0)
    return x, (life > 400).astype(int), z


@pytest.fixture(scope="module", params=["mixture", "promotion"])
def fitted(request, data):
    x, c, z = data
    fitter = {
        "mixture": sp.MixtureCure(sp.Weibull, covariates={"lfp_p": [0]}),
        "promotion": sp.WeibullPromotionTimeCure,
    }[request.param]
    return request.param, fitter.fit(x, z, c=c)


def _cured(kind, value):
    return 1 - value if kind == "mixture" else np.exp(-value)


def _held_deviance(kind, data, model, row, share):
    """Twice the fall of the log-likelihood where the units at ``row``
    have the cured share ``share``."""
    x, c, z = data
    died = c == 0

    def neg_ll(v):
        alpha, beta = np.exp(v[0]), np.exp(v[1])
        other = 1 / (1 + np.exp(-v[2]))
        cured = np.where(z == row, share, other)
        u = (x / alpha) ** beta
        log_f0 = np.log(beta / x) + np.log(u) - u
        if kind == "mixture":
            failed = np.log1p(-cured) + log_f0
            working = np.log(cured + (1 - cured) * np.exp(-u))
        else:
            theta = -np.log(cured)
            working = theta * np.expm1(-u)
            failed = np.log(theta) + log_f0 + working
        return -np.sum(np.where(died, failed, working))

    best = minimize(
        neg_ll,
        [np.log(100.0), 0.5, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 5000},
    )
    return 2 * (best.fun - model.neg_ll())


@pytest.mark.parametrize("row", [0.0, 1.0])
def test_lr_bound_against_a_profile_of_the_share(fitted, data, row):
    kind, model = fitted
    bounds = model.cure_probability_cb([[row]], method="lr")[0]
    for share in bounds:
        deviance = _held_deviance(kind, data, model, row, share)
        np.testing.assert_allclose(deviance, chi2.ppf(0.95, 1), atol=1e-4)


@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap", "bca"])
def test_is_the_parameters_bound_through_the_function(fitted, method):
    kind, model = fitted
    kw = {"method": method, "n_boot": 30, "random_state": 4}
    name = "lfp_p" if kind == "mixture" else "theta"
    two = model.cure_probability_cb(ROWS, **kw)
    assert two.shape == (2, 2)
    np.testing.assert_allclose(
        two, _cured(kind, model.param_cb(name, Z=ROWS, **kw))[:, ::-1]
    )
    share = model.cure_probability(ROWS)
    assert np.all((0 < two[:, 0]) & (two[:, 0] < two[:, 1]) & (two[:, 1] < 1))
    if method in ("wald", "lr"):
        assert np.all((two[:, 0] < share) & (share < two[:, 1]))
        # one-sided at half the level is the same end
        for side, end in (("lower", 0), ("upper", 1)):
            one = model.cure_probability_cb(
                ROWS, alpha_ci=0.025, bound=side, **kw
            )
            np.testing.assert_allclose(one, two[:, end], rtol=1e-6)


def test_takes_the_defaults_of_param_cb(fitted):
    ours = inspect.signature(fitted[1].cure_probability_cb).parameters
    theirs = inspect.signature(fitted[1].param_cb).parameters
    for name in ("alpha_ci", "bound", "method", "n_boot", "random_state"):
        assert ours[name].default == theirs[name].default, name


def test_lr_bound_does_not_depend_on_the_link(data):
    x, c, z = data
    logit, cloglog = (
        sp.MixtureCure(sp.Weibull, incidence=link)
        .fit(x, z, c=c)
        .cure_probability_cb(ROWS, method="lr")
        for link in ("logit", "cloglog")
    )
    np.testing.assert_allclose(logit, cloglog, rtol=1e-5)


@pytest.mark.parametrize("link", ["logit", "probit", "cloglog"])
def test_a_small_share_keeps_its_digits(fitted, link):
    # 1 - lfp_p has none left next to 1: 0 at a share of 1e-20
    from mpmath import mp, mpf

    from surpyval.univariate.regression.distributional import _links

    kind, model = fitted
    if kind == "promotion":
        pytest.skip("exp(-theta) loses none")
    fitter = sp.MixtureCure(sp.Weibull, incidence=link)
    like = type(model).__new__(type(model))
    like.__dict__.update(model.__dict__, links=fitter.links)
    eta = {"logit": 46.0, "probit": 9.3, "cloglog": 3.8}[link]
    with mp.workdps(40):
        true = {
            "logit": lambda e: 1 / (1 + mp.exp(e)),
            "probit": lambda e: mp.ncdf(-e),
            "cloglog": lambda e: mp.exp(-mp.exp(e)),
        }[link](mpf(eta))
    assert _links.inverse(link, eta) == 1.0
    np.testing.assert_allclose(
        like._cured_from_link(np.array([eta])), float(true), rtol=1e-12
    )


def test_refusals(fitted, data):
    kind, model = fitted
    with pytest.raises(ValueError, match="cure_probability_cb.*exact"):
        model.cure_probability_cb(ROWS, method="exact")
    with pytest.raises(ValueError, match="bound"):
        model.cure_probability_cb(ROWS, bound="both")
    restored = sp.from_dict(model.to_dict())
    np.testing.assert_allclose(
        restored.cure_probability_cb(ROWS), model.cure_probability_cb(ROWS)
    )
    with pytest.raises(ValueError):
        restored.cure_probability_cb(ROWS, method="lr")


@pytest.mark.parametrize(
    "fitter", [sp.WeibullMixtureCure, sp.WeibullPromotionTimeCure]
)
def test_no_wald_bound_where_nobody_is_cured(fitter):
    # Every unit failed, so the share runs to 0. The promotion-time model's
    # bound was [0, 0], with no warning
    rng = np.random.default_rng(3)
    x, z = 10 * rng.weibull(2.0, 60), rng.binomial(1, 0.5, 60)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, z)
        assert model.maximum == "no finite maximum"
        with pytest.raises(ValueError, match="No Wald bounds.*method='lr'"):
            model.cure_probability_cb([[0.0]])
        restored = sp.from_dict(model.to_dict())
        with pytest.raises(ValueError, match="Refit|restored"):
            restored.cure_probability_cb([[0.0]])
        lower, upper = model.cure_probability_cb([[0.0]], method="lr")[0]
    # (the likelihood-ratio bound says how large the share can be)
    assert lower < 1e-6 and 0 < upper < 0.2


@pytest.mark.parametrize(
    "fitter", [sp.WeibullMixtureCure, sp.WeibullPromotionTimeCure]
)
def test_warns_where_failures_are_still_arriving(fitter):
    rng = np.random.default_rng(20261225)
    z = np.repeat([0.0, 1.0], 150)
    life = np.where(rng.random(300) < 0.3, np.inf, 10 * rng.weibull(2.0, 300))
    for end, warned in ((9.0, True), (30.0, False)):
        x, c = np.minimum(life, end), (life > end).astype(int)
        with fit_anyway():
            model = fitter.fit(x, z, c=c)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.cure_probability_cb([[0.0]])
        said = [str(w.message) for w in caught]
        assert any("still arriving" in m for m in said) is warned, said
