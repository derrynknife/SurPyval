"""Regressions on data that say no more than which share of each group
failed in one stretch: laws of different spreads fit equally well, whatever
the family and the baseline. That was said to be a likelihood that "keeps
increasing", at a value it had reached.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import AFT, AH, PH, PO, AcceleratedLife, life_models
from surpyval.univariate.regression._no_maximum import shares_alone
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

#: Two groups, each watched over one stretch: from a late entry, and from
#: the start. (The groups' shares are 1/3 and 1/2.)
LATE = {
    "x": [5, 5, 5, 8, 8, 8, 8],
    "c": [-1, 1, 1, -1, -1, 1, 1],
    "tl": [2, 2, 2, 3, 3, 3, 3],
    "Z": [0, 0, 0, 1, 1, 1, 1],
}
ONCE = {key: value for key, value in LATE.items() if key != "tl"}
#: The highest likelihood there is: that of the shares.
SHARES = -(np.log(1 / 3) + 2 * np.log(2 / 3) + 4 * np.log(1 / 2))

FITS = {
    "NormalAFT": sp.NormalAFT,
    "NormalPH": PH(sp.Normal),
    "GumbelAFT": AFT(sp.Gumbel),
    "GumbelPH": PH(sp.Gumbel),
    "LogisticAFT": AFT(sp.Logistic),
    "WeibullAFT": sp.WeibullAFT,
    "WeibullPH": sp.WeibullPH,
    "WeibullPO": sp.WeibullPO,
    "LogNormalAFT": sp.LogNormalAFT,
    "LogNormalPH": PH(sp.LogNormal),
    "LogNormalPO": PO(sp.LogNormal),
    "LogLogisticAFT": AFT(sp.LogLogistic),
    "GammaPH": PH(sp.Gamma),
    "GammaAFT": AFT(sp.Gamma),
    "WeibullAH": sp.WeibullAH,
    "WeibullDistributional": sp.WeibullDistributional,
    "Logistic life": AcceleratedLife(sp.Logistic, life_models.Linear),
    "Gamma life": AcceleratedLife(sp.Gamma, life_models.Linear),
}


@pytest.mark.parametrize("data", [LATE, ONCE], ids=["late entry", "once"])
@pytest.mark.parametrize("name", FITS)
def test_every_regression_says_that_no_fit_is_the_single_best(name, data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NoFiniteMaximumError) as err:
            FITS[name].fit(**data)
    said = str(err.value)
    assert said.startswith("No single best fit: ")
    assert "laws of different spreads fit equally well" in said
    assert "more than one age" in said and "fixed={...}" in said


@pytest.mark.parametrize("data", [LATE, ONCE], ids=["late entry", "once"])
@pytest.mark.parametrize(
    "name, low, high",
    [
        ("NormalAFT", {"sigma": 2.0}, {"sigma": 4.0}),
        ("LogNormalPH", {"sigma": 0.5}, {"sigma": 1.0}),
        ("WeibullPO", {"beta": 1.0}, {"beta": 2.0}),
        ("GammaPH", {"alpha": 1.0}, {"alpha": 2.5}),
        ("LogisticAFT", {"sigma": 2.0}, {"sigma": 4.0}),
    ],
)
def test_the_fits_are_equal_and_one_is_found_with_the_shape_held(
    name, low, high, data
):
    """Each spread has a fit that gives the groups their shares, and none
    can give more."""
    one, other = (FITS[name].fit(**data, fixed=held) for held in (low, high))
    for model in (one, other):
        assert model.neg_ll() == pytest.approx(SHARES, abs=1e-7)
        assert model.maximum in ("verified", "not proven")
    assert abs(one.params[0] / other.params[0] - 1) > 1e-3
    # a law with one parameter is told by one share
    assert sp.ExponentialPH.fit(**data).neg_ll() == pytest.approx(
        SHARES, abs=1e-7
    )


def test_a_logistic_law_spread_out_too_far_gives_a_share_too_few():
    """Its hazard is below one over sigma, so between 3 and 8 no more than
    1 - exp(-5 / sigma) fail: a half needs a sigma below 7.2."""
    fit = AFT(sp.Logistic).fit
    assert fit(**LATE, fixed={"sigma": 7.0}).neg_ll() == pytest.approx(
        SHARES, abs=1e-6
    )
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert fit(**LATE, fixed={"sigma": 9.0}).neg_ll() > SHARES + 1e-3
    # a group of which all failed, or none did, has no such law at all
    for c in ([-1] * 3 + [-1, -1, 1, 1], [1] * 3 + [-1, -1, 1, 1]):
        with pytest.raises(NoFiniteMaximumError, match="No finite maximum"):
            FITS["Logistic life"].fit(**{**LATE, "c": c})


@pytest.mark.parametrize("name", ["NormalAFT", "LogNormalPO", "WeibullPH"])
def test_where_it_is_not_refused_nothing_is_said_to_run_off(name):
    with fit_anyway(), pytest.warns(UserWarning) as said:
        model = FITS[name].fit(**LATE)
    assert model.maximum == "unverified"
    assert model.neg_ll() == pytest.approx(SHARES, abs=1e-6)
    said = " ".join(str(w.message) for w in said)
    assert "laws of different spreads fit the data equally well" in said
    assert "keeps increasing" not in said


def test_what_says_more_than_the_shares():
    def shares(**data):
        held = sp.SurpyvalData(
            data["x"], data["c"], tl=data.get("tl"), Z=np.c_[data["Z"]]
        )
        return shares_alone(held, (0.0, np.inf))

    for data in (LATE, ONCE):
        found = shares(**data)
        assert found.neg_ll == pytest.approx(SHARES, abs=1e-12)
        assert found.looks == 2
        for change in (
            # a failure at a known age; a group that all failed; one looked
            # at at two ages
            {"c": [0, 1, 1, -1, -1, 1, 1]},
            {"c": [-1, 1, 1, -1, -1, -1, -1]},
            {"x": [5, 5, 6, 8, 8, 8, 8]},
        ):
            assert shares(**{**data, **change}) is None
    # one unit that entered at another age
    assert shares(**{**LATE, "tl": [2, 2, 1, 3, 3, 3, 3]}) is None


@pytest.mark.parametrize("data", [LATE, ONCE], ids=["late entry", "once"])
@pytest.mark.parametrize(
    "fitter",
    [
        sp.WeibullMixtureCure,
        sp.ExponentialMixtureCure,
        sp.LogNormalPromotionTimeCure,
        sp.ExponentialPromotionTimeCure,
        sp.WeibullZeroInflated,
        sp.ExponentialZeroInflated,
    ],
    ids=lambda fitter: fitter.name,
)
def test_a_share_that_never_fails_or_fails_at_0_is_no_different(fitter, data):
    """Whether one of many equal fits is asked before any proof: none of
    them is "verified", nor is the follow-up said to be too short."""
    if "tl" in data and "ZeroInflated" in fitter.name:
        # (each unit is known to have worked)
        with pytest.raises(ValueError, match="No unit failed at time 0"):
            fitter.fit(**data)
        return
    with pytest.raises(NoFiniteMaximumError, match="^No single best fit: "):
        fitter.fit(**data)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(**data)
    assert model.maximum == "unverified"
    assert model.maximum_gap is None
    assert model.neg_ll() == pytest.approx(SHARES, abs=1e-6)


#: Every unit looked at at one age, so the baseline alone, too, has no
#: single best fit. (The groups' shares are 1/4 and 1/2.)
ONE_AGE = {
    "x": [5] * 8,
    "c": [-1, 1, 1, 1, -1, -1, 1, 1],
    "Z": [0, 0, 0, 0, 1, 1, 1, 1],
}
ONE_AGE_SHARES = -(np.log(1 / 4) + 3 * np.log(3 / 4) + 4 * np.log(1 / 2))

HELD = {
    "Weibull": {"beta": 2.0},
    "Gamma": {"alpha": 2.0},
    "LogNormal": {"sigma": 0.7},
    "Normal": {"sigma": 2.0},
    "Logistic": {"sigma": 2.0},
    "Gumbel": {"sigma": 2.0},
    "LogLogistic": {"beta": 2.0},
}


@pytest.mark.parametrize("name", HELD)
@pytest.mark.parametrize("kind", [PH, AFT, PO, AH])
def test_one_age_and_the_shape_held(kind, name):
    """One best fit, which additive hazards refused in the baseline's words:
    it was started without what is held."""
    fit = kind(getattr(sp, name)).fit
    model = fit(**ONE_AGE, fixed=HELD[name])
    assert model.maximum in ("verified", "not proven")
    assert model.neg_ll() == pytest.approx(ONE_AGE_SHARES, abs=1e-8)
    # by hand: the shares that had failed by 5
    np.testing.assert_allclose(
        [model.ff(5, [z]).item() for z in (0, 1)], [1 / 4, 1 / 2], atol=1e-4
    )
    with pytest.raises(NoFiniteMaximumError, match="No single best fit"):
        fit(**ONE_AGE)


@pytest.mark.parametrize("data", [LATE, ONCE], ids=["late entry", "once"])
@pytest.mark.parametrize(
    "fitter, one, all_but_one",
    [
        (PH(sp.ExpoWeibull), {"beta": 1.5}, {"beta": 1.5, "mu": 1.2}),
        (
            AFT(sp.GeneralizedGamma),
            {"sigma": 0.8},
            {"sigma": 0.8, "Q": 0.5},
        ),
    ],
)
def test_a_law_of_three_parameters_needs_two_held(
    fitter, one, all_but_one, data
):
    """With one held it was refused again, by the advice to hold one."""
    for fixed in (None, one):
        with pytest.raises(NoFiniteMaximumError) as err:
            fitter.fit(**data, fixed=fixed)
        said = str(err.value)
        assert said.startswith("No single best fit")
        assert "fix every parameter of the law but its location or" in said
    model = fitter.fit(**data, fixed=all_but_one)
    assert model.maximum in ("verified", "not proven")
    assert model.neg_ll() == pytest.approx(SHARES, abs=1e-7)


def test_one_age_and_a_distributional_fit():
    """Its covariates can move the shape as well, so to fix the shape is not
    enough, and the refusal says so."""
    fit = sp.WeibullDistributional.fit
    for fixed in (None, {"beta": 2.0}):
        with pytest.raises(NoFiniteMaximumError) as err:
            fit(**ONE_AGE, fixed=fixed)
        said = str(err.value)
        assert said.startswith("No single best fit")
        assert "fixed={...}) and give them no covariates (covariates=)" in said
    model = fit(**ONE_AGE, fixed={"beta": 2.0}, covariates={"alpha": [0]})
    assert model.maximum in ("verified", "not proven")
    assert model.neg_ll() == pytest.approx(ONE_AGE_SHARES, abs=1e-8)


ONE_AGE_FITS = {
    f"{name}{kind.__name__}": kind(getattr(sp, name))
    for name in HELD
    for kind in (PH, AFT, PO, AH)
} | {
    "WeibullDistributional": sp.WeibullDistributional,
    "LogNormalDistributional": sp.LogNormalDistributional,
    "Weibull life": AcceleratedLife(sp.Weibull, life_models.Linear),
    "WeibullMixtureCure": sp.WeibullMixtureCure,
    "ExponentialMixtureCure": sp.ExponentialMixtureCure,
    "LogNormalPromotionTimeCure": sp.LogNormalPromotionTimeCure,
    "GammaZeroInflated": sp.GammaZeroInflated,
}


@pytest.mark.parametrize("name", ONE_AGE_FITS)
def test_one_age_fits_where_it_is_not_refused(name):
    """With ``fit_anyway()``, which a bootstrap uses, the baseline that the
    search starts from was refused all the same."""
    data = ONE_AGE
    if name.endswith("life"):
        data = {**ONE_AGE, "Z": np.add(ONE_AGE["Z"], 1)}
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ONE_AGE_FITS[name].fit(**data)
    assert model.maximum == "unverified"
    assert model.neg_ll() == pytest.approx(ONE_AGE_SHARES, abs=1e-6)


@pytest.mark.parametrize(
    "name", ["MixtureCure", "PromotionTimeCure", "ZeroInflated"]
)
def test_one_age_and_a_share_that_never_fails_or_fails_at_once(name):
    """The share and the law of the others can stand in for each other, so
    one parameter of the law held is not enough: the refusal says to hold
    all of them, and then there is one best fit."""
    regression = getattr(sp, name)(sp.Weibull)
    share = regression.dist.parameter_names[-1]
    # (10 in 100 of them have failed by 5, or 63 in 100)
    alpha = 5 / np.log(1 / 0.9) if name == "ZeroInflated" else 5.0

    def fit(fixed):
        return regression.fit(**ONE_AGE, fixed=fixed, covariates={share: [0]})

    with pytest.raises(NoFiniteMaximumError) as err:
        fit({"beta": 1.0})
    said = str(err.value)
    assert said.startswith("No single best fit")
    assert "fix every parameter of the law of the lives" in said
    model = fit({"alpha": alpha, "beta": 1.0})
    assert model.maximum in ("verified", "not proven")
    assert model.neg_ll() == pytest.approx(ONE_AGE_SHARES, abs=1e-8)


@pytest.mark.parametrize(
    "x, short", [(6.370398, 6.29e-9), (6.3705781, 6.31e-11)]
)
def test_a_fit_nearer_still_is_the_one_best(x, short):
    """The same groups with the middle one looked at a little later: how
    short the best fit is, and that its four curvatures are above 0, was
    worked out in 50 digits."""
    model = sp.WeibullDistributional.fit(
        np.repeat([6, x, 8], 2),
        [0, 0, 1, 1, 2, 2],
        c=[-1, 1] * 3,
        n=[5, 5, 3, 7, 2, 8],
        tl=np.repeat([0, 2.28, 0], 2),
    )
    assert model.maximum in ("verified", "not proven")
    share = np.array([5, 3, 2]) / 10
    shares = -10 * np.sum(
        share * np.log(share) + (1 - share) * np.log(1 - share)
    )
    # (to the 1e-8 that a search ends within: it stops some 1e-9 above)
    gap = model.neg_ll() - shares
    assert short - 1e-13 * (1 + shares) <= gap < short + 1e-8


def test_a_fit_just_short_of_the_shares_is_the_one_best():
    """Three groups on a line, two parameters that move along it: the
    shares need more than the model has, and it comes within 4.1e-7 of them.
    That was taken for a fit at the shares, and refused."""
    x = np.repeat([6, 6.369, 8], 10)
    tl = np.repeat([0, 2.28, 0], 10)
    c = np.concatenate([[-1] * k + [1] * (10 - k) for k in (5, 3, 2)])
    Z = np.repeat([0.0, 1.0, 2.0], 10)
    share = np.array([5, 3, 2]) / 10
    shares = -10 * np.sum(
        share * np.log(share) + (1 - share) * np.log(1 - share)
    )
    model = sp.WeibullDistributional.fit(x, Z, c=c, tl=tl)
    assert model.maximum in ("verified", "not proven")
    short = model.neg_ll() - shares
    assert 3e-7 < short < 5e-7

    # One best fit: the likelihood falls every way from it
    def neg_ll(p):
        a, b, g, h = p
        beta = b * np.exp(h * np.array([0, 1, 2]))
        # (log alpha ~ 1 - Z: a rise of the coefficient shortens lives)
        alpha = a * np.exp(-g * np.array([0, 1, 2]))
        at = np.array([6, 6.369, 8])
        cum = (at / alpha) ** beta - (np.array([0, 2.28, 0]) / alpha) ** beta
        return -10 * np.sum(share * np.log1p(-np.exp(-cum))) + 10 * np.sum(
            (1 - share) * cum
        )

    best = np.asarray(model.params, dtype=float)
    assert neg_ll(best) == pytest.approx(model.neg_ll(), abs=1e-9)
    for way in np.vstack([np.eye(4), -np.eye(4)]):
        assert neg_ll(best * (1 + 0.05 * way)) > neg_ll(best)
