"""Joint fits refuse hazard covariates that separate the items that failed
from those still running, before the search (``regression/_no_maximum.py``).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import linprog

import surpyval as sp
from surpyval import WeibullJointAFT, WeibullJointPH
from surpyval.tests.univariate.joint._few_items import few_items
from surpyval.univariate.joint import joint_ph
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
    assert model.maximum not in PASSED_CHECKS


# -- one law through every failure age ----------------------------------------


def _by_hand(data, beta):
    """The log-likelihood of a Weibull regression without the marker, whose
    law passes through every failure age, at a shape of ``beta``."""
    x, c = data["x"], data["c"]
    X = np.c_[np.ones(len(x)), -data["Z"]]
    # ... and as far as it can be past the ages of those still running, and
    # short of those by which others were found failed
    side = np.c_[-c[:, None] * X, np.ones(len(x))][c != 0]
    law = linprog(
        np.r_[np.zeros(X.shape[1]), -1.0],
        A_ub=side,
        b_ub=(-c * np.log(x))[c != 0],
        A_eq=np.c_[X, np.zeros(len(x))][c == 0],
        b_eq=np.log(x[c == 0]),
        bounds=[(None, None)] * X.shape[1] + [(0.0, 1.0)],
    )
    z = beta * (np.log(x) - X @ law.x[:-1])
    with np.errstate(over="ignore", divide="ignore"):
        ways = {
            0: np.log(beta / x) + z - np.exp(z),
            1: -np.exp(z),
            -1: np.log(-np.expm1(-np.exp(z))),
        }
    return float(sum(np.sum(way[c == key]) for key, way in ways.items()))


@pytest.mark.parametrize("fitter", [WeibullJointPH, WeibullJointAFT])
@pytest.mark.parametrize("k", [245, 373])
def test_failure_ages_that_one_law_reproduces_are_refused(fitter, k):
    # The search ended at a shape of 1e4, unverified, or of 4e15
    data = few_items(k)
    highest = [_by_hand(data, beta) for beta in (10.0, 1e2, 1e3, 1e4)]
    failed = np.sum(data["c"] == 0)
    np.testing.assert_allclose(np.diff(highest)[-1], failed * np.log(10))
    with pytest.raises(NoFiniteMaximumError, match="one Weibull law") as info:
        fitter.fit(**data)
    assert "hazard_covariates" in str(info.value)
    # one item still running past the law's age: there is a cost to it
    late = {**data, "x": data["x"].copy()}
    late["x"][np.flatnonzero(data["c"] == 1)] += 30.0
    assert _searched(fitter, late)


def _searched(fitter, data):
    """Whether the data get as far as the search."""

    class Reached(Exception):
        pass

    def stop(*args, **kwargs):
        raise Reached

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(joint_ph, "marker_start", stop)
        with pytest.raises((Reached, NoFiniteMaximumError)) as info:
            fitter.fit(**data)
    return info.type is Reached


def _in_modes(**changed):
    """Four failures by wear, at one age in each of two groups, and four by
    shock at any age."""
    rng = np.random.default_rng(5)
    x = [3.0, 3.0, 2.0, 2.0, 2.5, 1.1, 1.7, 0.8, 2.9, 1.9]
    data = {
        "x": np.array(x),
        "c": np.array([0] * 8 + [1, 1]),
        "e": ["wear"] * 4 + ["shock"] * 4 + [None, None],
        "Z": np.array([0, 0, 1, 1, 0, 1, 1, 0, 0, 1.0])[:, None],
    }
    data.update(changed)
    data["markers"] = [
        {a: 1 + 0.5 * a + rng.normal(0, 0.1) for a in np.arange(0, end, 0.3)}
        for end in data["x"]
    ]
    return data


def test_one_failure_mode_that_a_law_reproduces_is_enough():
    fitter = WeibullJointPH
    with pytest.raises(NoFiniteMaximumError, match="the beta of 'wear'"):
        fitter.fit(**_in_modes())
    # an item that failed by shock, later than wear would have it fail
    x = _in_modes()["x"].copy()
    x[4] = 3.5
    assert _searched(fitter, _in_modes(x=x))
    # the modes have the shape in common: that of shock keeps it finite
    assert _searched(fitter, {**_in_modes(), "shared": ["beta"]})


@pytest.mark.parametrize("fitter", [WeibullJointPH, WeibullJointAFT])
def test_the_ages_at_entry_do_not_matter_to_that(fitter):
    data = few_items(373)
    entered = np.where(data["c"] == 0, 1.0, 0.0)
    data["markers"] = [
        {age: read for age, read in readings.items() if age >= start}
        for start, readings in zip(entered, data["markers"], strict=True)
    ]
    with pytest.raises(NoFiniteMaximumError, match="one Weibull law"):
        fitter.fit(**data, tl=entered)


def test_one_age_for_every_failure_without_covariates():
    data = _in_modes(x=np.array([3.0] * 4 + [2.5, 1.1, 1.7, 0.8, 2.9, 1.9]))
    del data["e"], data["Z"]
    data["c"] = np.array([0] * 4 + [1] * 6)
    with pytest.raises(NoFiniteMaximumError, match="maximum: one Weibull law"):
        WeibullJointPH.fit(**data)


def test_failures_all_but_on_one_law_end_in_a_fit():
    # The search nears the law through every failure, where a covariate's
    # coefficient is asked for a third derivative along its profile. The
    # path's Jacobian had two: "'ArrayBox' object has no attribute 'copy'"
    x = [3, 3.000003, 3, 5, 5, 2, 4]
    rng, markers = np.random.default_rng(2), []
    for life in x:
        level, slope = rng.normal(0, 0.3), rng.normal(0.5, 0.2)
        readings = {}
        for a in np.linspace(0, life, 6, endpoint=False):
            rng.normal()
            value = 1 + level + slope * a + rng.normal(0, 0.1)
            readings[round(float(a), 3)] = float(value)
        markers.append(readings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = WeibullJointPH.fit(
            x=x,
            c=[0, 0, 0, 0, 0, 1, 1],
            Z=np.array([[0.0], [0], [0], [1], [1], [0], [1]]),
            markers=markers,
        )
    assert model.maximum == "unverified"
    assert np.isfinite(model.log_likelihood)
