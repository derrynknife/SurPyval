"""Joint fits refuse hazard covariates that separate the items that failed
from those still running, before the search (``regression/_no_maximum.py``).
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.joint.joint_ph import search_space
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)


def _fleet(n=40):
    """Items read every half year with little noise, a quarter of them of a
    second kind."""
    rng = np.random.default_rng(3)
    start, rate = rng.normal(1, 0.3, n), rng.normal(0.5, 0.1, n)
    kind = (np.arange(n) % 4 == 0).astype(float)
    x = 8 * rng.weibull(1.8, n) * np.exp(-0.3 * start) + 0.3
    c = (x > 6).astype(int)
    x = np.minimum(x, 6.0)
    markers = [
        {
            float(a): float(start[i] + rate[i] * a + rng.normal(0, 0.1))
            for a in np.arange(0, x[i], 0.5)
        }
        for i in range(n)
    ]
    return {"x": x, "c": c, "Z": kind[:, None], "markers": markers}


def _none_of_one_kind_failed():
    data = _fleet()
    data["c"] = np.where(data["Z"][:, 0] == 1, 1, data["c"])
    return data


@pytest.mark.parametrize("name", ["WeibullJointPH", "WeibullJointAFT"])
def test_a_kind_with_no_failure_is_refused(name):
    fitter = getattr(sp, name)
    data = _none_of_one_kind_failed()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NoFiniteMaximumError) as info:
            fitter.fit(**data)
        assert fitter.fit(**_fleet()).maximum == "not proven"
        # kept out of the hazard, as the message says, it may move the
        # path: nothing separates
        left = fitter.fit(**data, hazard_covariates=[])
    assert left.maximum == "not proven"
    message = str(info.value)
    assert "coefficient of 'coef_0' grows without bound" in message
    assert "leave the covariate out." in message
    assert "penalizer" not in message


@pytest.mark.parametrize("name", ["WeibullJointPH", "WeibullJointAFT"])
def test_the_likelihood_rises_all_the_way(name):
    # From where the search stops, the hazard of the other kind held
    data = _none_of_one_kind_failed()
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(**data)
    neg_ll, u, _ = search_space(model, **data)
    layout = model._layout
    at = layout.hazard_positions()[0][0]
    beta = layout.unpack(u)["beta"] if name == "WeibullJointPH" else 1.0
    # (the covariate is centred in the search: the scale makes up for it)
    share = float(model._zbar[0]) / beta
    u = u.copy()
    u[at - 2] += share * u[at]
    u[at] = 0.0
    values = []
    for move in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        v = u.copy()
        v[at] -= move
        v[at - 2] += share * move
        values.append(float(neg_ll(v)))
    assert np.all(np.diff(values) < 0)


def test_items_that_entered_late_are_left_to_the_fit():
    # Their likelihood is a ratio of two integrals over the paths, of which
    # nothing is known
    data = _none_of_one_kind_failed()
    data["markers"] = [
        {a: v for a, v in item.items() if a > 0} or {0.2: 1.0}
        for item in data["markers"]
    ]
    late = np.full(len(data["x"]), 0.05)
    with pytest.warns(UserWarning, match="maximum"):
        model = sp.WeibullJointPH.fit(**data, tl=late)
    assert model.maximum not in PASSED_CHECKS


def test_a_failure_mode_that_one_kind_never_had():
    data = _fleet()
    rng = np.random.default_rng(1)
    failed = data["c"] == 0
    modes = np.where(rng.random(len(failed)) < 0.6, "crack", "wear")
    e = np.where(failed, modes, None)
    model = sp.WeibullJointPH.fit(**data, e=e)
    assert model.maximum == "not proven"
    # every failure of the second kind of item was by wear
    e = np.where(failed & (data["Z"][:, 0] == 1), "wear", e)
    with pytest.raises(NoFiniteMaximumError, match="of 'crack: coef_0' gr"):
        sp.WeibullJointPH.fit(**data, e=e)
    # one that may have been a crack, and there is a maximum
    e[np.flatnonzero(failed & (data["Z"][:, 0] == 1))[0]] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.WeibullJointPH.fit(**data, e=e)


def test_a_bootstrap_keeps_a_resample_with_no_maximum():
    # Two failures of the second kind: a resample can miss both
    data = _fleet()
    of_kind = np.flatnonzero((data["Z"][:, 0] == 1) & (data["c"] == 0))
    data["c"][of_kind[2:]] = 1
    model = sp.WeibullJointPH.fit(**data)
    assert model.maximum == "not proven"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        low, high = model.param_cb(
            "beta", method="bootstrap", n_boot=20, random_state=2
        )
    assert 0 < low < high
    assert not any("could not be fitted" in str(w.message) for w in caught)


def _marker_explains_the_lifetimes():
    """Nine items whose failures the marker explains with no help from a
    baseline that ages: the shape of the start's search runs to 0."""
    start = [1.08, 0.04, 0.35, 0.67, 0.93, 0.93, 0.9, 1.18, 0.72]
    rate = [0.52, 0.74, 0.59, 0.51, 0.68, 0.73, 0.47, 0.26, 0.45]
    x = [5.7, 5.75, 5.11, 5.72, 4.58, 2.2, 2.23, 4.91, 5.08]
    rng = np.random.default_rng(0)
    markers = [
        {
            float(a): float(b0 + b1 * a + rng.normal(0, 0.1))
            for a in np.arange(0, end, 0.6)
        }
        for b0, b1, end in zip(start, rate, x)
    ]
    kind = np.array([1.0, 0, 0, 1, 0, 1, 0, 1, 1])
    c = [0, 1, 1, 0, 0, 1, -1, 1, 1]
    return {"x": x, "c": c, "Z": kind[:, None], "markers": markers}


@pytest.mark.parametrize("how", ["MLE", "two-stage"])
def test_a_start_that_runs_out_of_range(how):
    # The start's alpha was 0.0, and the fit a ZeroDivisionError with no
    # word of what had happened; the two-stage estimates were nan
    data = _marker_explains_the_lifetimes()
    with pytest.warns(UserWarning, match="maximum|finite point"):
        model = sp.WeibullJointPH.fit(**data, how=how)
    assert np.all(np.isfinite(model.params))
    assert model.maximum != "verified"
