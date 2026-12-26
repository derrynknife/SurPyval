"""Imperfect-repair fits where no item was watched after a failure: nothing
shows what a repair does, and every repair parameter fits equally well."""

import warnings

import numpy as np
import pytest

from surpyval import prior
from surpyval.recurrent import ARA, ARI, GeneralizedOneRenewal
from surpyval.recurrent import GeneralizedRenewal as Kijima
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

ALL = pytest.mark.parametrize(
    "fitter, label",
    [(Kijima, "q"), (GeneralizedOneRenewal, "q"), (ARA, "rho"), (ARI, "rho")],
    ids=["kijima", "g1", "ara", "ari"],
)


@ALL
@pytest.mark.parametrize(
    "x, i, c",
    [
        # each item's one failure ends its rows, or its observation
        ([5, 7, 9, 12], [1, 2, 3, 4], [0, 0, 0, 1]),
        ([5, 5, 7, 7, 9, 12], [1, 1, 2, 2, 3, 4], [0, 1, 0, 1, 0, 1]),
    ],
    ids=["no row after", "watched for no time"],
)
def test_nothing_watched_after_a_failure(fitter, label, x, i, c):
    with pytest.raises(NoFiniteMaximumError) as caught:
        fitter.fit(x, i=i, c=c)
    said = str(caught.value)
    assert "no item was watched after a failure" in said
    assert f"every {label} fits equally well" in said and "Weibull" in said
    # Nothing to fit "anyway": there is no answer to stop near
    with fit_anyway(), pytest.raises(NoFiniteMaximumError):
        fitter.fit(x, i=i, c=c)


@ALL
def test_one_item_watched_on_is_enough(fitter, label):
    """The likelihood then does depend on the repair, by its definition."""
    # (no item failed twice: G1's q runs off on such data, and Kijima's could)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(
            [5, 8, 7, 9, 12], i=[1, 1, 2, 3, 4], c=[0, 1, 0, 0, 1]
        )
    others = [
        float(model._neg_ll(np.r_[value, model.params[1:]]))
        for value in (0.1, 0.5, 0.9)
    ]
    assert np.ptp(others) > 1e-3


@pytest.mark.parametrize("fitter", [ARA, ARI], ids=["ara", "ari"])
def test_a_failure_at_the_same_instant_shows_a_repair(fitter):
    """Two failures of an item at one time: the second has the intensity
    the first one's repair leaves, which is highest for no repair."""
    model = fitter.fit([5, 5, 7, 9, 12], i=[1, 1, 2, 3, 4], c=[0, 0, 0, 0, 1])
    assert model.params[0] < 1e-6


@pytest.mark.parametrize("fitter", [ARA, ARI], ids=["ara", "ari"])
def test_a_prior_can_say_what_the_data_do_not(fitter):
    """``fit_bayes`` starts from the fit, and goes on where the priors make
    the answer one: the repair's posterior is then its prior, uniform."""
    model = fitter.fit_bayes(
        [5, 7, 9, 12],
        i=[1, 2, 3, 4],
        c=[0, 0, 0, 1],
        priors={"alpha": prior.between(4, 20), "beta": prior.between(1, 3)},
    )
    np.testing.assert_allclose(
        model.param_cri("rho"), [0.025, 0.975], atol=2e-3
    )


def test_a_bootstrap_counts_resamples_that_show_no_repair():
    """One item of six was watched on: a third of the resamples (5/6 to the
    sixth) leave it out."""
    model = ARA.fit(
        [5, 8, 11, 7, 9, 12, 6, 10],
        i=[1, 1, 1, 2, 3, 4, 5, 6],
        c=[0, 0, 1, 0, 0, 1, 0, 0],
    )
    with pytest.warns(UserWarning, match="bootstrap refits"):
        model.param_cb("rho", method="bootstrap", n_boot=40, random_state=1)
