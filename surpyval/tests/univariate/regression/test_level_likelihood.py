"""Regressions on data that say no more than which share of each group
failed in one stretch: laws of different spreads fit equally well, whatever
the family and the baseline. That was said to be a likelihood that "keeps
increasing", at a value it had reached.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import AFT, PH, PO, AcceleratedLife, life_models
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
        assert found.groups == 2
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
