"""What is proven of a one-sample fit that is not by maximum likelihood,
asked of the model (``_other_measures``)."""

import warnings

import pytest

import surpyval as sp
from surpyval.univariate.parametric._other_measures import check, exists

#: Skewed to the right, and to the left
RIGHT, LEFT = [10, 11, 13, 17, 27.5, 48], [10, 14, 16, 17, 17.5, 18]


def _fit(name, x, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = getattr(sp, name).fit(x, **options)
    return model, caught


@pytest.mark.parametrize("how", ["MPS", "MSE", "MPP", "MOM"])
@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Exponential"])
def test_a_plain_fit_is_proven(name, how):
    model, caught = _fit(name, RIGHT, how=how)
    found = check(model)
    assert not caught
    assert (found.status, found.maximum_exists) == ("proven", True)
    assert found.gap <= 1e-6
    assert exists(model)[0] is True
    # The likelihood's own word is about the likelihood
    assert model.maximum == "not applicable"
    assert model.maximum_gap is None


@pytest.mark.parametrize("how", ["MPS", "MPP", "MOM"])
def test_an_offset(how):
    # (the Gumbel that a Weibull tends to has a skewness of -1.14)
    x = LEFT if how != "MOM" else [1, 8, 9, 9.5, 9.8, 10, 10.1]
    good, _ = _fit("Weibull", RIGHT, how=how, offset=True)
    found = check(good)
    assert found.status == "proven"
    assert found.gap <= 1.1e-6
    off, caught = _fit("Weibull", x, how=how, offset=True)
    found = check(off)
    assert (found.status, found.maximum_exists) == ("none", False)
    assert found.why
    assert caught


def test_a_better_member_is_shown():
    model, _ = _fit("Weibull", RIGHT, how="MSE")
    model._squares_gap = None
    model.params = model.params * 1.2
    found = check(model)
    assert found.status == "beaten"
    assert found.by > 1e-4
    model.params = found.params
    assert check(model).status == "proven"


def test_what_is_not_known():
    model, _ = _fit("Weibull", RIGHT, how="MSE", offset=True)
    assert check(model).status == "not known"
    model, _ = _fit("Gamma", RIGHT, how="MPS")
    assert check(model).status == "exists"
    model, _ = _fit("Weibull", RIGHT, how="MOM", fixed={"beta": 1.5})
    assert check(model).status == "not known"
    with pytest.raises(ValueError, match="no measure of its own"):
        check(sp.Weibull.fit(RIGHT))


def test_an_offset_held_before_the_first_failure():
    model, _ = _fit("Exponential", [5, 5.1, 9, 30], how="MPP", offset=True)
    found = check(model)
    if model._plot_gap is None:
        assert found.maximum_exists is None
        assert "after the first failure" in found.why
    else:
        assert found.status == "proven"


def test_spacings_in_a_window():
    for name, status in (
        ("Exponential", "proven"),
        ("Rayleigh", "proven"),
        ("Weibull", "not known"),
    ):
        model, _ = _fit(name, RIGHT, how="MPS", tl=9.0, tr=60.0)
        assert check(model).status == status
