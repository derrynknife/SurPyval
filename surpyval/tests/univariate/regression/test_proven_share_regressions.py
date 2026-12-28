"""The regressions with a share of units that never fail, or fail at 0
(mixture cure, promotion-time cure, zero-inflated): "verified" only where the
fit is proven to be the maximum, and refused only where the data are proven to
have none. The likelihoods here are written apart from the package's."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import brentq, minimize

import surpyval as sp
from surpyval.univariate.parametric._fit_inputs import OutsideSupportError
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
    """The best share is below 1 exactly where, at the best fit without a
    cured share, the running units' F / S add up to more than the failures;
    else it is 1, and the fit is that one."""
    x, c = _exponential_sample(end)
    rate = 5 / x.sum()
    assert (np.sum(np.expm1(rate * x[c == 1])) > 5) == maximum
    fitter = sp.ExponentialMixtureCure
    none = np.zeros((8, 0))
    if maximum:
        m = fitter.fit(x, none, c=c)
        assert m.maximum == "verified" and m.params[1] < 1
        return
    with pytest.warns(UserWarning, match="too short to show them"):
        m = fitter.fit(x, none, c=c)
    assert m.maximum == "verified" and m.params[1] == 1.0
    plain = 5 * np.log(rate) - 5
    assert -m.neg_ll() == pytest.approx(plain, abs=1e-6)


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


def _cured_share_rule(end):
    """The running units' F / S at the best plain fit, less the failures."""
    x, c = _exponential_sample(end)
    return np.sum(np.expm1(5 / x.sum() * x[c == 1])) - 5


@pytest.mark.parametrize("off", [-1e-6, -1e-9, 0.0, 1e-9, 1e-6])
def test_next_to_the_edge_of_the_rule_nothing_is_refused(off):
    """Within rounding of a tie, on either side of it, the fit goes through,
    and if anything is said to be proven it is that no fit is higher by more
    than 1e-6: the best share is 1 or next to it."""
    end = brentq(_cured_share_rule, 6, 25, xtol=1e-14) + off
    x, c = _exponential_sample(end)
    none = np.zeros((8, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "The estimate of 'lfp_p' is 1")
        m = sp.ExponentialMixtureCure.fit(x, none, c=c)
    assert m.maximum in ("verified", "not proven")
    assert m.maximum == "not proven" or m.maximum_gap <= 1e-6
    assert m.params[1] > 1 - 1e-5
    plain = 5 * np.log(5 / x.sum()) - 5
    assert -m.neg_ll() == pytest.approx(plain, abs=1e-6)


def _plain_rule(law, x, c):
    """The running units' F / S at the best plain fit, less the failures."""
    plain = getattr(sp, law).fit(x, c)
    running = x[c == 1]
    odds = plain.ff(running) / plain.sf(running)
    return float(odds.sum()) - float(np.sum(c == 0))


@pytest.mark.parametrize("law", LAWS)
def test_each_side_of_a_tie_for_each_latency(law):
    x, c, none = _short()

    def at(end):
        return np.where(c == 1, end, x)

    end = brentq(lambda e: _plain_rule(law, at(e), c), 12, 30, xtol=1e-13)
    fitter = sp.MixtureCure(getattr(sp, law))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = fitter.fit(at(end * 1.001), none, c=c)
        assert m.maximum == "verified" and m.params[-1] < 0.9999
        warnings.filterwarnings("ignore", "The estimate of 'lfp_p' is 1")
        for off in (-1e-8, 0.0, 1e-8, 1e-6):
            m = fitter.fit(at(end * (1 + off)), none, c=c)
            assert m.maximum in ("verified", "not proven")
            assert m.maximum == "not proven" or m.maximum_gap <= 1e-6
            assert m.params[-1] > 1 - 1e-4
    with pytest.warns(UserWarning, match="too short"):
        m = fitter.fit(at(end * 0.999), none, c=c)
    assert m.maximum == "verified" and m.params[-1] == 1.0


def test_a_tie_of_a_promotion_time_cure_is_not_proven():
    """The limit is the plain Exponential: the rule is ``sum(H x) / 2``
    against the failures' ages."""
    x, c, none = _short()

    def at(end):
        return np.where(c == 1, end, x)

    def rule(end):
        x = at(end)
        return 14 / x.sum() * (x @ x) / 2 - x[c == 0].sum()

    end = brentq(rule, 12, 30, xtol=1e-14)
    fit = sp.ExponentialPromotionTimeCure.fit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for off in (-1e-8, 0.0, 1e-8):
            m = fit(at(end * (1 + off)), none, c=c)
            assert m.maximum == "not proven"
        assert fit(at(end * 1.001), none, c=c).maximum == "verified"
    with pytest.raises(NoFiniteMaximumError, match="too short"):
        fit(at(end * 0.999), none, c=c)


def test_clear_of_the_edge_each_side_is_proven():
    end = brentq(_cured_share_rule, 6, 25, xtol=1e-14)
    none = np.zeros((8, 0))
    x, c = _exponential_sample(end + 0.01)
    assert sp.ExponentialMixtureCure.fit(x, none, c=c).maximum == "verified"
    x, c = _exponential_sample(end - 0.01)
    with pytest.warns(UserWarning, match="too short"):
        m = sp.ExponentialMixtureCure.fit(x, none, c=c)
    assert m.maximum == "verified" and m.params[1] == 1.0


def _short():
    """Failures ever closer together, and a test stopped at 12."""
    failed = [2, 4, 6, 7, 8, 9, 9.5, 10, 10.4, 10.8, 11.1, 11.4, 11.7, 11.9]
    x = np.r_[failed, np.full(26, 12.0)]
    return x, np.r_[np.zeros(14), np.ones(26)].astype(int), np.zeros((40, 0))


@pytest.mark.parametrize("law", LAWS)
def test_the_refusal_says_what_to_do_and_can_be_overruled(law):
    """Of a share with covariates: one of 1 in a group is at infinity."""
    x, c, _ = _short()
    x, c = np.r_[x, x], np.r_[c, c]
    Z = np.repeat([0.0, 1.0], 40)[:, None]
    fitter = sp.MixtureCure(getattr(sp, law), covariates={"lfp_p": [0]})
    with pytest.raises(NoFiniteMaximumError) as refused:
        fitter.fit(x, Z, c=c)
    said = str(refused.value)
    assert f"({law})" in said and "longer follow-up" in said
    assert "prior on lfp_p" in said
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = fitter.fit(x, Z, c=c)
    assert m.maximum in ("no finite maximum", "unverified")


@pytest.mark.parametrize(
    "maker, share, prior",
    [
        (sp.MixtureCure, "lfp_p", (0.6, 0.95)),
        (sp.PromotionTimeCure, "theta", (0.5, 3)),
    ],
)
def test_a_prior_on_the_share_is_fitted_to_a_short_follow_up(
    maker, share, prior
):
    """As the refusal advises, with the prior it gives."""
    x, c, Z = _short()
    low, high = prior
    if share == "theta":
        with pytest.raises(NoFiniteMaximumError) as refused:
            maker(sp.Weibull).fit(x, Z, c=c)
        advice = f"priors={{'{share}': surpyval.prior.between({low}, {high})}}"
        assert advice in str(refused.value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = maker(sp.Weibull).fit_bayes(
            x, Z, c, priors={share: sp.prior.between(low, high)}
        )
    assert low < m.params[2] < high


def test_the_group_is_named_as_the_user_named_it():
    import pandas as pd

    x, c, _ = _short()
    long = np.r_[np.linspace(1, 20, 40), np.full(40, 60.0)]
    df = pd.DataFrame(
        {
            "days": np.r_[long, x],
            "c": np.r_[np.zeros(40), np.ones(40), c].astype(int),
            "lot": np.r_[np.zeros(80), np.full(40, 7)],
        }
    )
    with pytest.raises(NoFiniteMaximumError, match="group with lot = 7:") as e:
        sp.WeibullMixtureCure.fit_from_df(
            df, x_col="days", c_col="c", Z_cols="lot"
        )
    assert "one share can hold for all groups" in str(e.value)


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
            with pytest.raises(NoFiniteMaximumError, match="is at the age 5"):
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


def test_a_plateau_far_past_the_lives_is_proven():
    """No cured share there would need survivals below the doubles."""
    x, c, Z = _short()
    x = np.where(c == 1, 5000.0, x)
    m = sp.WeibullMixtureCure.fit(x, Z, c=c)
    assert m.maximum == "verified"
    assert m.params[2] == pytest.approx(14 / 40, abs=1e-6)


def test_the_far_shapes_of_two_lives():
    """Units pooled over lives that end at different ages gave a shape above
    which nothing was said to be as likely, 33.1, with 4.02 at 33.2 against
    1.25 asked."""
    y = [0.2201, -0.3039, 0.117, 0.2863, -0.1376, 0.2214, 0.1537, 0.1921]
    y = np.array([*y, 0.0811])
    n = np.array([0.7, 0.48, 2.14, 2.79, 2.44, 0.36, 0.41, 1.68, 1.85])
    failed = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1]) > 0
    life = np.array([1, 0, 1, 1, 0, 0, 1, 1, 1])
    problem = _one_shape.Problem(y, n, failed, np.eye(2)[life], life, False)
    target = float(problem.at_shapes([4.1595]).value[0])
    below, above = problem.far(target)
    far = np.r_[
        below / np.geomspace(1, 50, 9), above * np.geomspace(1, 20, 40)
    ]
    assert np.all(problem.at_shapes(far).value < target)


def test_a_share_that_meets_its_end_on_the_way():
    """Two lives a factor of e^9 apart: a step that took a share past 1 sent
    the search for the rest back and forth, and the proof gave up after 9
    seconds. The second life is best without a cured share."""
    y = [-9.4758, -9.2939, -0.5024, -9.4223, 0.2443, 0.5598, -9.2870]
    y = np.array([*y, -0.0561, -9.4072, -9.6418, 0.4763])
    n = [1.84, 0.88, 2.99, 1.31, 1.66, 27.6, 2.83, 1.18, 21.3, 1.82, 29.4]
    failed = np.array([1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0]) > 0
    life = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0])
    problem = _one_shape.Problem(
        y, np.array(n), failed, np.eye(2)[life], life, True
    )
    shapes = np.geomspace(0.35, 23, 60)
    assert np.all(np.isfinite(problem.at_shapes(shapes).value))
    assert _one_shape.no_maximum(problem).tolist() == [False, True]
    b = 5.4875941
    ll = float(problem.at_shapes([b]).value[0])
    assert _one_shape.prove(problem, b, ll).gap is None
    # nor is a number that no parameters reach proven to be the highest
    assert _one_shape.prove(problem, b, ll + 1e-3).gap is None


def test_a_best_fit_too_far_to_reach_is_not_said_to_be_none():
    """Eight failures and two units run a little past the last: at 8.18043 of
    age (by hand, where the limit's slope towards a cured share is 0) there
    begins to be a best fit, at a ``theta`` of e^500 or more. The search stops
    short of it, and said that there is none."""
    failures = np.arange(1.0, 9.0)
    c = np.repeat([0, 1], [8, 2])
    none = np.zeros((10, 0))

    def fit(age):
        x = np.append(failures, [age, age])
        return sp.LogNormalPromotionTimeCure.fit(x, none, c=c)

    with pytest.raises(NoFiniteMaximumError, match="follow-up is too short"):
        fit(8.18043 * 0.999)
    for past in (1.0003, 1.001):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert fit(8.18043 * past).maximum == "not proven"
    assert fit(8.18043 * 1.01).maximum == "verified"


# -- a unit still running at age 0, and a failure there -----------------------

LATENCIES = [
    sp.Exponential,
    sp.Weibull,
    sp.Gamma,
    sp.LogNormal,
    sp.LogLogistic,
]


@pytest.mark.parametrize("latency", LATENCIES, ids=lambda d: d.name)
@pytest.mark.parametrize("model", [sp.MixtureCure, sp.PromotionTimeCure])
def test_a_unit_running_at_age_0_changes_nothing(model, latency):
    """It says nothing of the lives or of the share, so the fit and what is
    known of it are those without it."""
    x = np.array([1.0, 2, 3, 4, 5, 6, 40, 40, 40, 40])
    c = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    Z = np.array([0.0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    without = model(latency).fit(x, Z=Z, c=c)
    model_0 = model(latency).fit(
        np.append(x, 0.0), Z=np.append(Z, 1.0), c=np.append(c, 1)
    )
    np.testing.assert_allclose(
        model_0.neg_ll(), without.neg_ll(), rtol=0, atol=1e-7
    )
    assert model_0.maximum == without.maximum


@pytest.mark.parametrize("columns", [0, 1])
@pytest.mark.parametrize("latency", LATENCIES, ids=lambda d: d.name)
@pytest.mark.parametrize("model", [sp.MixtureCure, sp.PromotionTimeCure])
def test_a_failure_at_0_is_outside_a_cure_models_ages(model, latency, columns):
    """Whatever else the data says: these have no unit known to work at
    any age."""
    x = np.arange(7.0)
    Z = (np.arange(7) % 3.0)[:, None][:, :columns]
    with pytest.raises(OutsideSupportError, match="outside the support"):
        model(latency).fit(x, Z=Z, c=[0, -1, -1, -1, -1, -1, -1])


@pytest.mark.parametrize("latency", LATENCIES, ids=lambda d: d.name)
@pytest.mark.parametrize("model", [sp.MixtureCure, sp.PromotionTimeCure])
def test_no_failure_and_no_covariate_is_refused_in_words(model, latency):
    with pytest.raises(NoFiniteMaximumError, match="no failure|no unit"):
        model(latency).fit(np.arange(1.0, 7.0), Z=np.empty((6, 0)), c=[1] * 6)
