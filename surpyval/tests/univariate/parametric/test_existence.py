"""``maximum_exists`` of a one-sample fit (``_existence``): the tests that
refuse data before a fit, asked of the fitted model. The proofs behind them
are tested in ``test_maximum_exists*.py`` and ``test_truncated_maximum*.py``;
here, that each kind of answer reaches the model as what it is."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._existence import one_sample_exists
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.surpyval_data import SurpyvalData

X = [4, 7, 9, 12, 15]


def _fit(dist, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(*args, **kwargs)


@pytest.mark.parametrize(
    "dist, data",
    [
        (sp.Weibull, dict(x=X)),
        (sp.Gamma, dict(x=X, c=[0, 0, 1, 0, 1])),
        (sp.Gamma, dict(x=X, c=[0, 0, 1, 0, 1], w=[1, 2, 1, 1, 3])),
        (sp.Gamma, dict(x=[*X, 0], zi=True)),
        (sp.Weibull, dict(x=X, c=[0, 0, 1, 0, 1], lfp=True)),
        (sp.Weibull, dict(x=X, fixed={"beta": 2.0})),
        (sp.Exponential, dict(x=X, offset=True)),
        # windows: two units seen from the start, one that entered late
        (sp.LogLogistic, dict(x=X, tl=[0, 0, 5, 5, 6])),
        # every unit entered late, and the fit beats the simpler laws
        (sp.LogNormal, dict(x=X, tl=[1, 1, 2, 1, 1])),
        # start-stop rows of one unit
        (sp.Gamma, dict(x=[*X, 5], c=[0] * 5 + [1], tl=[0, 5, 0, 0, 0, 0])),
    ],
)
def test_there_is_a_maximum(dist, data):
    model = _fit(dist, **data)
    answer = one_sample_exists(model)
    assert answer.exists is True, answer
    assert model.maximum_exists is True


@pytest.mark.parametrize(
    "dist, data",
    [
        # the ranges only touch at one age
        (sp.Weibull, dict(x=[[1, 3], [3, 5]], c=[2, 2])),
        # the flatter the better
        (sp.Weibull, dict(x=[10, 20, 30], c=[-1, 1, -1])),
        # an early failure among units that all entered late
        (sp.Weibull, dict(x=[2.1, 9, 9, 9], c=[0, 1, 1, 1], tl=[2] * 4)),
    ],
)
def test_there_is_none(dist, data):
    """What a fit is refused for, one made all the same says."""
    with pytest.raises(NoFiniteMaximumError):
        dist.fit(**data)
    with fit_anyway():
        model = _fit(dist, **data)
    answer = one_sample_exists(model)
    assert answer.exists is False and answer.why
    assert model.maximum_exists is not True


@pytest.mark.parametrize(
    "dist, data",
    [
        # a family with no such test
        (sp.GeneralizedF, dict(x=X)),
        # two options at once
        (sp.Weibull, dict(x=X, offset=True, fixed={"beta": 2.0})),
        # windows with an option that the rows do not settle
        (sp.Weibull, dict(x=X, tl=[3] * 5, fixed={"beta": 2.0})),
        # an option that no rule is proven for
        (sp.BirnbaumSaunders, dict(x=X, fixed={"beta": 8.0})),
    ],
)
def test_it_is_not_known(dist, data):
    assert one_sample_exists(_fit(dist, **data)).exists is None


def test_an_expo_weibull_on_failures_alone():
    """Was not known: these five have none, and three more ages one, each by
    a theorem."""
    page = "proofs/larger_families: Theorem"
    with fit_anyway():
        model = _fit(sp.ExpoWeibull, X)
    none = one_sample_exists(model)
    assert none.exists is False and none.theorem == f"{page} 12"
    some = one_sample_exists(_fit(sp.ExpoWeibull, [*X, 21, 40, 70]))
    assert some.exists is True and some.theorem == f"{page} 1"


def test_a_whole_curve_of_best_answers_is_not_called_none():
    """Units all looked at once at one age are refused, as no *single* answer
    is the best: many are."""
    model = _fit(sp.Weibull, X)
    model.surv_data = SurpyvalData(x=[5, 5, 5], c=[-1, 1, 1])
    answer = one_sample_exists(model)
    assert answer.exists is True
    assert "whole curve" in answer.why


@pytest.mark.parametrize(
    "dist, name", [(sp.Weibull, "alpha"), (sp.Normal, "mu")]
)
def test_at_the_fixed_position_every_spread_is_the_best(dist, name):
    data = dict(x=[5, 5, 5], c=[-1, 1, 1], fixed={name: 5.0})
    with pytest.raises(NoFiniteMaximumError, match="no single best answer"):
        dist.fit(**data)
    with fit_anyway():
        model = _fit(dist, **data)
    assert model.maximum_exists is True


def test_weights_are_those_of_the_fit():
    """Above the flat law with its weights, and also once it was saved with
    its data; without them it would be told that there is none."""
    x, c, w = [4.0, 7.0, 3.0, 8.0], [1, -1, -1, 1], [4.0, 3.5, 1.6, 1.4]
    for scale in (1, 1000):
        model = _fit(sp.Gompertz, x, c=c, w=np.multiply(w, scale))
        assert model.maximum_exists is True
        saved = model.to_dict(with_data=True)
        # (saved only of a fit that is not proven)
        saved.pop("maximum_exists", None)
        assert sp.from_dict(saved).maximum_exists is True
    unweighted = one_sample_exists(_fit(sp.Logistic, X, tl=1))
    weighted = _fit(sp.Logistic, X, tl=1, w=[1, 2, 1, 1, 3])
    assert unweighted.exists is weighted.maximum_exists is True


@pytest.mark.parametrize("seed", range(6))
def test_an_offset_with_no_ceiling_says_so_whatever_the_search_found(seed):
    x = np.round(np.random.default_rng(seed).weibull(1.5, 8) * 10 + 2, 1)
    # (a fit to data proven to leave no peak at all is refused)
    with fit_anyway():
        model = _fit(sp.Weibull, x, c=[0] * 6 + [1] * 2, offset=True)
    # (no unit is known to have failed by the first failure)
    assert model.maximum_exists is False


def _mixture(x, dist):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.MixtureModel.fit(x, dist=dist, m=2)


def test_a_mixture_that_can_shrink_says_so():
    x = [1, 2, 3, 4, 6, 9, 20, 30, 33, 40]
    model = _mixture(x, sp.Weibull)
    model.maximum, model._no_highest_point = "unverified", False
    assert model.maximum_exists is False
    # (one that cannot, and is proven the best of all mixtures)
    model = _mixture(x, sp.Exponential)
    assert model.maximum == "verified"
    assert model.maximum_exists is True


def test_an_answer_at_the_end_of_the_range():
    """The best Poisson of counts that are all 0 has a mean of 0, under which
    they are certain."""
    model = _fit(sp.Poisson, [0, 0, 0])
    assert model.params.tolist() == [0.0] and model.maximum_exists is True


def test_it_changes_nothing_on_the_model():
    model = _fit(sp.Gamma, X, c=[0, 0, 1, 0, 1])
    before = model.to_dict()
    names = set(vars(model))
    assert model.maximum_exists and model.maximum_check()
    assert model.to_dict() == before
    assert set(vars(model)) == names


def test_a_model_saved_with_its_data_can_still_be_asked():
    model = _fit(sp.Hypoexponential, X, c=[0, 0, 1, 0, 1], stages=3)
    assert model.maximum == "not proven"
    saved = model.to_dict(with_data=True)
    assert saved.pop("maximum_exists") is True
    saved.pop("maximum_exists_why")
    assert sp.from_dict(saved).maximum_exists is True


@pytest.mark.parametrize("seed", range(4))
def test_no_answer_is_at_odds_with_the_fit(seed):
    """On random small samples, proven to have a maximum: the fit finds one;
    refused: none is said to exist."""
    rng = np.random.default_rng(seed)
    asked = 0
    for dist in (sp.Weibull, sp.LogNormal, sp.Gamma, sp.Logistic):
        for _ in range(8):
            x = np.round(rng.weibull(1.5, 6) * 10 + 0.1, 1)
            c = rng.choice([0, 1, -1], 6)
            with fit_anyway():
                try:
                    model = _fit(dist, x, c=c)
                except ValueError:
                    continue
            exists = one_sample_exists(model).exists
            asked += exists is not None
            if exists:
                assert model.maximum != "no finite maximum", (x, c)
            if model.maximum == "verified":
                assert exists is True, (x, c)
    assert asked > 20


@pytest.mark.parametrize(
    "dist, data",
    [
        # towards a Geometric, which no BetaGeometric reaches
        (sp.BetaGeometric, dict(x=[14, 3, 7, 8, 10])),
        # no unit is known to have failed between two ages
        (sp.InverseGaussian, dict(x=[2, 1, 4], c=[-1, 1, 1])),
        (sp.Gamma, dict(x=X, c=[0, 0, 1, 0, 1])),
        (sp.LogLogistic, dict(x=X, tl=[0, 0, 5, 5, 6])),
    ],
)
def test_what_a_fit_says_does_not_hang_on_the_scale_of_the_weights(dist, data):
    """With a mean weight above 1 a search that ran to a limit was taken to
    be above it: "There is a best answer", which there is not."""
    size = len(data["x"])
    w, said = np.linspace(0.8, 1.2, size), []
    for scale in (0.5, 1.0, 3.0):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = dist.fit(**data, w=scale * w)
        texts = [str(v.message) for v in caught]
        assert not any("There is a best answer" in text for text in texts)
        ran_off = any("No finite maximum" in text for text in texts)
        assert ran_off is (model.maximum == "no finite maximum")
        said.append((model.maximum, model.maximum_exists))
    assert said[0] == said[1] == said[2]


_DRAWN = np.random.default_rng(3).lognormal(1, 1, 60)
_CYCLES = [1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 5, 6, 9, 14, 21, 40]
_ENTERED_LATE = dict(
    x=[8.3, 6.7, 23.5, 8.6, 18.8, 14.6, 3.2, 10.2, 8.3],
    c=[1, 1, 1, 0, 0, 0, 0, -1, -1],
    tl=[5.71, 1.13, 3.43, 5.04, 5.27, 7.8, 2.12, 3.34, 3.22],
)


@pytest.mark.parametrize("alike", [True, False])
@pytest.mark.parametrize(
    "dist, data",
    [
        # (each is compared with a limit of its family, a fit of its own)
        (sp.Weibull, dict(_ENTERED_LATE, offset=True)),
        (sp.LogNormal, dict(x=_DRAWN[:20], offset=True)),
        # (the first 20 are refused: no offset gives a Gamma of them a peak)
        (sp.Gamma, dict(x=_DRAWN[40:], offset=True)),
        (sp.LogLogistic, dict(x=_DRAWN[:20], offset=True)),
        (sp.BirnbaumSaunders, dict(x=_DRAWN[:20], offset=True)),
        (sp.GeneralizedGamma, dict(x=_DRAWN[:30], offset=True)),
        (sp.GeneralizedGamma, dict(x=_DRAWN[:30])),
        (sp.GeneralizedF, dict(x=_DRAWN)),
        (sp.ExpoWeibull, dict(x=_DRAWN[:20])),
        (sp.BetaGeometric, dict(x=_CYCLES)),
        (sp.NegativeBinomial, dict(x=_CYCLES)),
        (sp.Gompertz, dict(_ENTERED_LATE)),
    ],
)
def test_a_limit_is_compared_on_the_scale_of_the_search(dist, data, alike):
    """A limit of the family, a finished fit, states its log-likelihood with
    the weights as given, and the search has them at a mean of 1: with weights
    of 0.5 each "a higher limit" was found that is not higher, and with ones
    of 3 one that is higher was not."""
    size = len(data["x"])
    w = np.ones(size) if alike else np.linspace(0.6, 1.5, size)
    said, found = [], []
    # (the proof of a plain GeneralizedGamma is of data without weights only)
    proven = dist is sp.GeneralizedGamma and "offset" not in data
    without = [None] if alike and not proven else []
    for given in [*without, 0.5 * w, w, 3.0 * w]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = dist.fit(**data, w=given)
        texts = [str(v.message).split(" (")[0] for v in caught]
        texts = [text for text in texts if "maximum" in text]
        said.append((model.maximum, model.maximum_exists, texts))
        found.append([model.gamma, *model.params])
    assert all(one == said[0] for one in said)
    if model.maximum != "no finite maximum":
        np.testing.assert_allclose(found[1:], found[:-1], rtol=1e-4)


def test_the_limit_of_a_negative_binomial_has_the_weights():
    """Its Poisson was fitted to the rows without them. The best fit is 4.0
    above it (with ``n=w``), and the fits are proven to be that."""
    x = [7, 4, 5, 4, 2, 3, 8, 1, 5, 8, 6, 3, 11, 4, 6, 2, 6, 4, 3, 11]
    c = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    w = np.array([2, 3, 1, 2, 3, 2, 2, 2, 3, 1, 1, 1, 3, 1, 1, 3, 3, 3, 2, 3])
    said = [
        sp.NegativeBinomial.fit(x, c=c, **given).maximum
        for given in (dict(n=w), dict(w=w), dict(w=0.4 * w))
    ]
    assert said == ["verified"] * 3
