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
