"""What is proven of a one-sample fit that is not by maximum likelihood, by
``maximum_exists`` and ``maximum_check()`` (``_other_measures``)."""

import warnings

import pytest

import surpyval as sp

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
    found = model.maximum_check()
    assert not caught
    assert (found.status, found.measure) == ("proven", how)
    assert found.gap <= 1e-6
    assert model.maximum_exists is True
    # The likelihood's own word is about the likelihood
    assert model.maximum == "not applicable"
    assert model.maximum_gap is None


@pytest.mark.parametrize("how", ["MPS", "MPP", "MOM"])
def test_an_offset(how):
    good, _ = _fit("Weibull", RIGHT, how=how, offset=True)
    assert good.maximum_exists is True
    found = good.maximum_check()
    assert found.status == "proven"
    assert found.gap <= 1.1e-6
    # (the Gumbel that a Weibull tends to has a skewness of -1.14)
    x = LEFT if how != "MOM" else [1, 8, 9, 9.5, 9.8, 10, 10.1]
    off, caught = _fit("Weibull", x, how=how, offset=True)
    found = off.maximum_check()
    assert (found.status, found.maximum_exists) == ("none", False)
    assert found.why
    assert caught


def test_a_better_member_is_shown():
    model, _ = _fit("Weibull", RIGHT, how="MSE")
    model._proof = None
    model.params = model.params * 1.2
    found = model.maximum_check()
    assert found.status == "beaten"
    assert found.by > 1e-4
    model.params = found.params
    assert model.maximum_check().status == "proven"


def test_what_is_not_known():
    model, _ = _fit("Weibull", RIGHT, how="MSE", offset=True)
    assert model.maximum_check().status == "not known"
    model, _ = _fit("Gamma", RIGHT, how="MPS")
    assert model.maximum_check().status == "exists"
    model, _ = _fit("Weibull", RIGHT, how="MOM", fixed={"beta": 1.5})
    assert model.maximum_exists is None


def test_spacings_in_a_window():
    for name, status in (
        ("Exponential", "proven"),
        ("Rayleigh", "proven"),
        ("Weibull", "not known"),
    ):
        model, _ = _fit(name, RIGHT, how="MPS", tl=9.0, tr=60.0)
        assert model.maximum_check().status == status


@pytest.mark.parametrize("how", ["MPS", "MSE", "MPP", "MOM"])
def test_the_answer_is_saved_with_the_model(how):
    model, _ = _fit("Weibull", RIGHT, how=how)
    back = sp.from_dict(model.to_dict())
    assert back.maximum_exists is True
