"""The theorems of ``docs/proofs/larger_families.rst`` are of a likelihood with
every parameter free, on data without windows. Where a fit is of another one,
nothing is claimed by them: not known. And a warning says that there is no
maximum only where that is proven."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._maximum_on_request import (
    better_start,
    has_one,
    one_sample_check,
    shown,
)

FAMILIES = ["GeneralizedGamma", "ExpoWeibull", "GeneralizedF", "Beta4"]
X = np.array([2.1, 3.4, 3.9, 4.6, 5.2, 5.5, 6.1, 7.3, 8.8, 9.4, 11.2, 14.0])
HELD = {
    "GeneralizedGamma": {"Q": 1.0},
    "ExpoWeibull": {"mu": 1.0},
    "GeneralizedF": {"Q": 1.0, "P": 0.5},
    "Beta4": {"a": 0.0, "b": 20.0},
}


def fitted(family, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, family).fit(options.pop("x", X), **options)


OPTIONS = {
    "held": None,
    "offset": {"offset": True},
    "a limited share": {"lfp": True, "c": [0] * 9 + [1] * 3},
    "zeros": {"zi": True, "x": np.r_[0, 0, X]},
    "a hazard ratio": {"hr": 2.0},
    "windows": {"tl": np.full(12, 1.0)},
}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("option", OPTIONS)
def test_nothing_is_claimed_of_another_likelihood(family, option):
    given = OPTIONS[option] or {"fixed": HELD[family]}
    if family == "Beta4" and option in ("offset", "zeros"):
        pytest.skip("not an option of a Beta4")
    if option == "a hazard ratio":
        dist = getattr(sp, family)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = dist._fit_from_surpyval_data(
                sp.SurpyvalData(X), how="MLE", hr=2.0
            )
    else:
        model = fitted(family, **given)
    check = model.maximum_check()
    assert "larger_families" not in str(vars(check))
    if option == "offset" and family != "Beta4":
        # (an argument of its own, for an offset on most families)
        assert "closes on an observation" in check.why
    elif model.maximum != "verified":
        assert check.status == "not known", check
    if family == "Beta4":
        assert model.maximum_exists is None
        assert not model._no_highest_point
    if option == "windows":
        data = model.surv_data
        dist = getattr(sp, family)
        assert shown(dist, data, model.params) is None
        assert has_one(dist, data) is None
        assert better_start(dist, data, -1e9) is None


@pytest.mark.parametrize("family", FAMILIES)
def test_no_more_is_claimed_of_another_method_than_is_known(family):
    model = fitted(family, how="MPS")
    check = model.maximum_check()
    if family in ("GeneralizedGamma", "ExpoWeibull"):
        # (a product of spacings is the likelihood of the ranges between the
        # ages: that there is a best answer holds of it, and no more)
        assert model.maximum_exists is True and check.status == "exists"
    else:
        assert model.maximum_exists is None and check.status == "not known"
    assert not model._no_highest_point


@pytest.mark.parametrize("family", ["GeneralizedGamma", "ExpoWeibull"])
def test_weights_are_in_the_theorems(family):
    """A weight is a number of units, whole or not."""
    w = np.linspace(0.4, 2.2, 12)
    model = fitted(family, w=w, c=[0] * 10 + [1] * 2)
    check = model.maximum_check()
    assert check.status in ("proven", "exists")
    assert model.maximum_exists is True


def test_no_maximum_is_claimed_only_on_a_proof():
    """The lives of ``test_expo_weibull_fit_goes_on`` whose best limit is
    the Frechet law: no member is found above it, which proves nothing."""
    x = [
        4.09,
        4.1,
        4.299,
        17.6,
        5.178,
        9.013,
        14.609,
        9.772,
        5.415,
        3.182,
        10.336,
        10.773,
        14.569,
        4.733,
        3.2,
        16.485,
        9.598,
        10.967,
        3.285,
        19.151,
        12.245,
        4.971,
    ]
    c = [0] * 22
    c[5] = c[15] = c[19] = 1
    with pytest.warns(UserWarning, match="No finite maximum") as said:
        model = sp.ExpoWeibull.fit(x, c=c)
    text = str(said[0].message)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is None
    assert text.startswith("No finite maximum found: ")
    assert "whether these data have a maximum is not known" in text
    assert model.maximum_check().status == "not known"


def test_a_model_without_its_data_is_not_known():
    model = fitted("ExpoWeibull", c=[0] * 10 + [1] * 2)
    again = sp.from_dict(model.to_dict(with_data=False))
    assert one_sample_check(again).status == "not known"
    # (what was known when it was saved stays)
    assert again.maximum_check().maximum_exists is True
    assert one_sample_check(sp.Bernoulli.fit([0, 1, 1])).status == "not known"
