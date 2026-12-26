"""A GeneralizedGamma or an ExpoWeibull on fewer different failures than its
three parameters. A count refused them all, and proves nothing: a refusal by it
goes only where there is proven to be a best answer, or the fit ends at an
ordinary peak."""

import warnings

import pytest

import surpyval as sp
from surpyval.univariate.parametric import _expo_weibull_maximum as E
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: Two failures among ten units, with a proven best ExpoWeibull
TWO = dict(
    x=[2.13, 4.36, 2.12, 2.27, 2.34, 0.23, 9.91, 3.3, 22.84, 15.4],
    c=[1, 1, 1, 0, 1, 1, 1, 1, 1, 0],
)
ONE = dict(x=[100, 40, 150], c=[0, 1, 1])


def test_a_proven_best_answer_is_given():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.ExpoWeibull.fit(**TWO)
    assert model.maximum_exists is True and model.maximum == "not proven"


@pytest.mark.parametrize(
    "dist, x, c",
    [
        (sp.GeneralizedGamma, [3, 5, 4, 4.5], [0, 0, 1, 1]),
        (sp.ExpoWeibull, [3, 5, 4, 4.5], [0, 0, 1, 1]),
    ],
)
def test_proven_to_have_none_is_refused_before_the_search(
    dist, x, c, monkeypatch
):
    """With the law, not with the count. (A search can take half a minute.)"""

    def never(*args, **kwargs):
        raise AssertionError("searched")

    monkeypatch.setattr(type(dist), "_fit_numerically", never)
    with pytest.raises(NoFiniteMaximumError, match="stops at the last fail"):
        dist.fit(x, c=c)


@pytest.mark.parametrize(
    "dist", [sp.ExpoWeibull, sp.Discretize(sp.ExpoWeibull)]
)
def test_where_nothing_is_proven_the_count_stays(dist):
    """The fit ends at no peak: refused in the count's words, and not with
    the error that says that there is no maximum."""
    answer = read_data(dist, sp.SurpyvalData(**ONE))
    assert answer.few and answer.refusal is None
    assert (
        "power laws that stop at an age and the Frechet" in answer.limit.what
    )
    with pytest.raises(ValueError, match="contains only 1 distinct") as error:
        dist.fit(**ONE)
    assert not isinstance(error.value, NoFiniteMaximumError)


@pytest.mark.parametrize("above", [True, False])
def test_an_ordinary_peak_is_given_all_the_same(above, monkeypatch):
    """The data of the first test with their proof taken away: the fit ends at
    a peak. Above every limit law there is a best answer; below one the fit is
    a local maximum."""
    monkeypatch.setattr(E, "exists_on", lambda *rows: None)
    if not above:
        monkeypatch.setattr(E, "best_limit", lambda data: 0.0)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = sp.ExpoWeibull.fit(**TWO)
    if above:
        assert said == [] and model.maximum == "not proven"
        assert model.maximum_exists is True
    else:
        assert model.maximum == "local maximum" and len(said) == 1
        assert "A local maximum" in str(said[0].message)
        assert model.maximum_exists is None
