"""The regressions with a share of units that never fail, or fail at 0
(mixture cure, promotion-time cure, zero-inflated): "verified" only where the
fit is proven to be the maximum, and refused only where the data are proven to
have none. The likelihoods here are written apart from the package's."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.regression.distributional import _one_shape
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

LAWS = {
    "Exponential": "failure_rate",
    "Weibull": "alpha",
    "Gamma": "beta",
    "LogNormal": "mu",
}
MODELS = {
    "mixture": (sp.MixtureCure, "lfp_p"),
    "promotion": (sp.PromotionTimeCure, "theta"),
    "zeros": (sp.ZeroInflated, "f0"),
}


def law_at(law, x, s, m):
    """The log density, the distribution function and the log survival of a
    law with the shape ``s`` and the log scale ``m``."""
    y = np.log(x) - m
    if law == "LogNormal":
        z = y / s
        f = -0.5 * z**2 - np.log(s * x) - 0.5 * np.log(2 * np.pi)
        return f, special.ndtr(z), special.log_ndtr(-z)
    u = np.exp(y)
    if law == "Gamma":
        f = s * y - u - special.gammaln(s) - np.log(x)
        return f, special.gammainc(s, u), np.log(special.gammaincc(s, u))
    b = s if law == "Weibull" else 1.0
    return np.log(b / x) + b * y - u**b, -np.expm1(-(u**b)), -(u**b)


def neg_ll(model, law, t, x, c, G):
    """With a share for each group, a life for each and one shape."""
    k = G.shape[1]
    a, failed = G @ t[:k], c == 0
    with np.errstate(all="ignore"):
        at = np.where(x > 0, x, 1.0)
        f, F, log_S = law_at(law, at, np.exp(t[2 * k]), G @ t[k : 2 * k])
        if model == "promotion":
            out = np.where(failed, a + f, 0) - np.exp(a) * F
        elif model == "mixture":
            run = np.log(1 - special.expit(a) * F)
            out = np.where(failed, special.log_expit(a) + f, run)
        else:
            worked = special.log_expit(-a) + np.where(failed, f, log_S)
            out = np.where(x == 0, special.log_expit(a), worked)
        return -np.sum(out)


def search(model, law, x, c, G, rng, starts=4):
    best = np.inf
    for _ in range(starts):
        start = np.r_[rng.normal(size=2 * G.shape[1]), 0.3 * rng.normal()]
        start[G.shape[1] : -1] += np.log(np.median(x[x > 0]))

        def f(t):
            v = neg_ll(model, law, t, x, c, G)
            return v if np.isfinite(v) else 1e9

        found = minimize(
            f, start, method="Nelder-Mead", options={"maxiter": 9}
        )
        found = minimize(f, found.x, method="BFGS")
        best = min(best, found.fun)
    return best


def groups_with_a_plateau(rng, model, n=60):
    z = rng.integers(0, 2, n)
    life = 10 * rng.weibull(1.5, n) * np.exp(-0.4 * z)
    never = rng.random(n) < np.where(z > 0, 0.3, 0.5)
    if model == "zeros":
        return np.where(never, 0, np.minimum(life, 15)), z, life > 15
    x = np.where(never, 40.0, np.minimum(life, 40.0))
    return x, z, never | (life > 40)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("law", LAWS)
def test_no_search_goes_above_a_proven_fit(model, law):
    if (model, law) == ("zeros", "Gamma"):
        pytest.skip("a Gamma latency is proven for exact failures alone")
    rng = np.random.default_rng([7, len(law), len(model)])
    maker, share = MODELS[model]
    for _ in range(2):
        x, z, running = groups_with_a_plateau(rng, model)
        c = np.where(running & (x > 0), 1, 0)
        G = np.column_stack([z == 0, z == 1]).astype(float)
        life = LAWS[law]
        m = maker(getattr(sp, law)).fit(
            x, z, c=c, covariates={share: [0], life: [0]}
        )
        assert m.maximum == "verified"
        assert 0 <= m.maximum_gap <= PROVEN_WITHIN
        assert search(model, law, x, c, G, rng) >= m.neg_ll() - 1e-6
        assert sp.from_dict(m.to_dict()).maximum_gap == m.maximum_gap


def test_a_covariate_that_is_a_number():
    rng = np.random.default_rng(3)
    n = 80
    Z = rng.normal(size=(n, 2)).round(2)
    theta = np.exp(0.2 + 0.5 * Z[:, 0])
    u = -np.log(rng.random(n)) / theta
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(u < 1, 10 * (-np.log1p(-np.minimum(u, 1))) ** 0.6, 50.0)
    x, c = np.minimum(x, 50.0), (x >= 50).astype(int)
    for law in LAWS:
        # on theta alone any covariates keep the likelihood concave ...
        m = sp.PromotionTimeCure(getattr(sp, law)).fit(x, Z, c=c)
        assert m.maximum == "verified"
        # ... and on a mixture's share only those that name groups
        m = sp.MixtureCure(getattr(sp, law)).fit(
            x, Z, c=c, covariates={"lfp_p": [0, 1]}
        )
        assert m.maximum == "not proven"
        assert m.maximum_gap is None


# -- a follow-up too short ----------------------------------------------------


def _exponential_sample(end):
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, end, end, end])
    return x, np.array([0, 0, 0, 0, 0, 1, 1, 1])


@pytest.mark.parametrize("end, maximum", [(6.0, False), (25.0, True)])
def test_the_rule_of_an_exponential_mixture(end, maximum):
    """There is a maximum exactly where, at the best fit without a cured
    share, the running units' F / S add up to more than the failures."""
    x, c = _exponential_sample(end)
    rate = 5 / x.sum()
    assert (np.sum(np.expm1(rate * x[c == 1])) > 5) == maximum
    fitter = sp.ExponentialMixtureCure
    none = np.zeros((8, 0))
    if maximum:
        assert fitter.fit(x, none, c=c).maximum == "verified"
        return
    with pytest.raises(NoFiniteMaximumError, match="no sign of units that"):
        fitter.fit(x, none, c=c)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        m = fitter.fit(x, none, c=c)
    plain = 5 * np.log(rate) - 5
    assert -m.neg_ll() <= plain + 1e-9


@pytest.mark.parametrize("end", [6.0, 25.0])
@pytest.mark.parametrize("law", ["Exponential", "Gamma"])
def test_the_rule_of_a_promotion_time_model(end, law):
    """The limit is a proportional hazards model with the hazard C x^(b-1),
    and is beaten exactly where sum H x b / (b + 1) is above the failures'
    ages."""
    x, c = _exponential_sample(end)
    failed = c == 0

    def b_equation(b):
        w = x**b
        return 5 / b + np.log(x[failed]).sum() - 5 * w @ np.log(x) / w.sum()

    b = 1.0
    if law == "Gamma":
        low, high = 0.05, 30.0
        for _ in range(100):
            b = 0.5 * (low + high)
            low, high = (b, high) if b_equation(b) > 0 else (low, b)
    H = 5 * x**b / np.sum(x**b)
    beaten = H @ x * b / (b + 1) > x[failed].sum()
    fitter = getattr(sp, law + "PromotionTimeCure")
    none = np.zeros((8, 0))
    if beaten:
        assert fitter.fit(x, none, c=c).maximum == "verified"
    else:
        with pytest.raises(NoFiniteMaximumError, match="PH"):
            fitter.fit(x, none, c=c)


@pytest.mark.parametrize("law", LAWS)
def test_the_group_without_a_plateau_is_named(law):
    # one group with as many again that never fail, and one whose failures
    # come thick just before the test ends, with most still running
    long, late = np.linspace(1, 20, 40), np.linspace(11, 12, 14)
    x = np.r_[long, np.full(40, 60.0), late, np.full(26, 12.0)]
    c = np.r_[np.zeros(40), np.ones(40), np.zeros(14), np.ones(26)].astype(int)
    z = np.r_[np.zeros(80), np.full(40, 3.0)]
    with pytest.raises(NoFiniteMaximumError, match=r"group with Z = \[3\]"):
        sp.MixtureCure(getattr(sp, law)).fit(x, z, c=c)


def test_a_tie_is_not_refused():
    """Where the rule's two sides are equal but for the rounding, nothing is
    said to be proven."""
    from scipy.optimize import brentq

    def rule(end):
        x, c = _exponential_sample(end)
        return np.sum(np.expm1(5 / x.sum() * x[c == 1])) - 5

    x, c = _exponential_sample(brentq(rule, 6, 25, xtol=1e-14))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.ExponentialMixtureCure.fit(x, np.zeros((8, 0)), c=c)
    assert m.maximum != "verified"


# -- no upper limit -----------------------------------------------------------


@pytest.mark.parametrize("law", ["Weibull", "LogNormal", "Gamma"])
def test_one_failure_age_in_each_group(law):
    x = np.array([5.0, 5.0, 30.0, 12.0, 9.0, 9.0, 30.0, 2.0])
    c = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    z = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    with pytest.raises(NoFiniteMaximumError, match="tightens around"):
        sp.MixtureCure(getattr(sp, law)).fit(x, z, c=c)
    # (a law that cannot tighten, and a life that is the same for both)
    assert sp.ExponentialMixtureCure.fit(x, z, c=c).maximum == "verified"
    m = sp.MixtureCure(getattr(sp, law)).fit(
        x, z, c=c, covariates={"lfp_p": [0]}
    )
    assert m.maximum == "verified"


def test_what_a_row_says_within_its_window():
    """A unit still running at 8 in a window that ends at 10 failed between
    them, and one found failed by 8 that entered at 6 did not fail before: a
    latency gathered at 5 makes both impossible."""
    none, inf = np.zeros((4, 0)), np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c, t in (
            ([0, 0, 1, 1], {"tr": [inf, inf, 10, inf]}),
            ([0, 0, -1, 1], {"tl": [0, 0, 6, 0]}),
        ):
            x = [5.0, 5.0, 8.0, 9.0]
            sp.WeibullMixtureCure.fit(x, none, c=c, **t)
            c[2] = 1
            with pytest.raises(NoFiniteMaximumError, match="same age"):
                sp.WeibullMixtureCure.fit(x, none, c=c)


def test_two_failures_in_one_group_leave_a_limit():
    """As many failures as the life has coefficients, but both in one group."""
    x, c = [3.0, 5.0, 9.0, 9.0, 4.0], [0, 0, 1, 1, 0]
    m = sp.WeibullMixtureCure.fit(x, [0, 0, 0, 1, 1], c=c)
    assert m.maximum == "verified"


def test_zeros_and_units_failed_by_an_age_do_not_stop_it():
    x = np.array([0.0, 5.0, 5.0, 3.0, 0.0, 9.0, 9.0, 4.0])
    c = np.array([0, 0, 0, -1, 0, 0, 0, -1])
    z = np.repeat([0, 1], 4)
    with pytest.raises(NoFiniteMaximumError, match="tightens around"):
        sp.WeibullZeroInflated.fit(x, z, c=c)
    # a unit still running past its group's age does
    c[3], x[3] = 1, 20.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.WeibullZeroInflated.fit(x, z, c=c)


def test_a_promotion_time_weibull_that_steepens():
    """One failure age in each group, and no unit of the first watched for
    longer; past the last failure of all it makes no odds."""
    x = np.array([3.0, 3.0, 2.0, 8.0, 8.0, 50.0])
    c = np.array([0, 0, 1, 0, 0, 1])
    z = np.array([0, 0, 0, 1, 1, 1])
    with pytest.raises(NoFiniteMaximumError, match="gathers without end"):
        sp.WeibullPromotionTimeCure.fit(x, z, c=c)
    x[2] = 5.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.WeibullPromotionTimeCure.fit(x, z, c=c)
    assert m.params[1] < 10


# -- late entry ---------------------------------------------------------------


def test_a_group_with_no_failure_among_late_entries():
    x = np.array([3.0, 5, 9, 9, 9, 9, 9])
    c = np.array([0, 0, 1, 1, 1, 1, 1])
    z = np.array([0, 0, 0, 0, 1, 1, 1])
    for fitter in (sp.LogNormalMixtureCure, sp.LogNormalPromotionTimeCure):
        with pytest.raises(NoFiniteMaximumError, match="separates"):
            fitter.fit(x, z, c=c, tl=[0, 1, 0, 2, 0, 1, 0])


# -- a Weibull, one shape at a time -------------------------------------------


@pytest.mark.parametrize("mixture", [True, False])
def test_the_ceiling_over_a_range_of_shapes(mixture):
    rng = np.random.default_rng(5)
    x, z, running = groups_with_a_plateau(rng, "mixture")
    X = np.column_stack([z == 0, z == 1]).astype(float)
    problem = _one_shape.Problem(
        np.log(x), np.ones(60), ~running, X, 0 * z, mixture
    )
    low = np.geomspace(0.2, 6.0, 12)
    high = low * (1 + rng.uniform(0.01, 0.3, 12))
    ceilings = problem.ceilings(low, high)
    for a, b, top in zip(low, high, ceilings):
        assert problem.at_shapes(np.linspace(a, b, 15)).value.max() <= top
    below, above = problem.far(float(ceilings.max()) - 5)
    far = np.r_[
        np.geomspace(below / 50, below, 9), above * 1.1 ** np.arange(9)
    ]
    assert np.all(problem.at_shapes(far).value < ceilings.max() - 5)


# -- several peaks: a mixture whose covariate is a number ---------------------


def test_the_higher_of_two_peaks_is_found():
    """An Exponential mixture with a covariate on the share alone has two
    peaks on these ten units, at -5.164237 and -5.543680: both have a slope
    of 0 and curve down in every direction in 50 digits."""
    x = [1.021, 0.662, 1.379, 1.379, 0.01, 0.138, 1.379, 0.212, 0.706, 0.071]
    c = [0, 1, 1, 1, 0, 0, 1, 0, 1, 0]
    z = [0.15, 0.4, 0.39, -3.76, 0.71, -0.19, -1.19, -0.54, 0.18, -1.46]
    fitter = sp.ExponentialMixtureCure
    for init in (None, [np.exp(0.0151), expit(4.12), 2.06]):
        m = fitter.fit(x, z, c=c, covariates={"lfp_p": [0]}, init=init)
        assert m.neg_ll() == pytest.approx(5.16423711969, abs=1e-8)
        assert m.maximum == "not proven"


def expit(v):
    return 1 / (1 + np.exp(-v))


# -- what each part of a zero-inflated fit is fitted to -----------------------


def test_late_entries_leave_a_group_without_a_share_of_zeros():
    """Every unit of the second group entered late, so nothing is said of
    its share of zeros: no fit of it is the one maximum."""
    rng = np.random.default_rng(1)
    x = np.r_[0, 0, 10 * rng.weibull(1.5, 10), 2 + 10 * rng.weibull(1.5, 8)]
    z = np.r_[np.zeros(12), np.ones(8)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.WeibullZeroInflated.fit(
            x, z, tl=np.r_[np.zeros(12), np.ones(8)]
        )
    assert m.maximum != "verified"


def test_a_flat_top_is_not_verified():
    """Without another row of its own, a group found failed by an age or
    running at that age tells only one mix of its share and its rate."""
    x = [0, 0, 3, 5, 8, 2, 2]
    c = [0, 0, 0, 0, 0, -1, 1]
    z = [0, 0, 0, 0, 0, 1, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sp.ExponentialZeroInflated.fit(x, z, c=c, n=[1, 1, 1, 1, 1, 3, 3])
    assert m.maximum != "verified"
