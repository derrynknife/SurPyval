"""Frailty and joint frailty fits where a group of items has no event: the
likelihood keeps rising as the group's coefficient runs off."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import (
    CoxLewis,
    CrowAMSAA,
    JointFrailty,
    ProportionalIntensityNHPP,
)
from surpyval.recurrent.joint_frailty import _Likelihood
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def histories(seed, events_in_second, units=14):
    """Items watched to 10, two groups of them: ``(x, z, i, c)``."""
    rng = np.random.default_rng(seed)
    x, z, i, c = [], [], [], []
    for k in range(units):
        group = k % 2
        n = rng.poisson(4 * rng.gamma(2, 0.5)) + (k < 2)
        if group and not events_in_second:
            n = 0
        x += [*np.sort(rng.uniform(0.5, 9.5, n)), 10.0]
        z += [group] * (n + 1)
        i += [k] * (n + 1)
        c += [0] * n + [1]
    return x, z, i, c


FAMILIES = ["gamma", "lognormal", "inverse_gaussian", "positive_stable"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dist", [CrowAMSAA, CoxLewis], ids=lambda d: d.name)
def test_shared_frailty_refuses_a_group_without_events(dist, family):
    x, z, i, c = histories(61, False)
    with pytest.raises(NoFiniteMaximumError) as caught:
        ProportionalIntensityNHPP.fit(
            x, z, i, c, baseline=dist, frailty=family
        )
    said = str(caught.value)
    assert "coefficient of 'coef_0' runs off" in said
    assert "Merge the group with another, or leave the covariate out." in said
    # A group with a few events is fitted
    x, z, i, c = histories(61, True)
    model = ProportionalIntensityNHPP.fit(
        x, z, i, c, baseline=dist, frailty=family
    )
    assert model.maximum != "no finite maximum"


@pytest.mark.parametrize("family", FAMILIES)
def test_the_shared_likelihood_rises_for_ever(family):
    x, z, i, c = histories(62, False)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ProportionalIntensityNHPP.fit(x, z, i, c, frailty=family)
    assert model.maximum == "no finite maximum"
    rng = np.random.default_rng(63)
    for _ in range(5):
        at = [*rng.uniform(0.5, 2, 2), rng.uniform(0.1, 0.9)]
        values = [-float(model._neg_ll(np.r_[at, -g])) for g in range(5)]
        assert np.all(np.diff(values) > 0)


def joint(seed, recurrent, terminal, late=None):
    """:func:`histories` with a terminal event for some units; ``late``
    names the group (0 or 1) that entered at 0.25."""
    x, z, i, c = histories(seed, recurrent)
    ended = {
        k: int(k % 4 < 2 if terminal or k % 2 == 0 else 0)
        for k in dict.fromkeys(i)
    }
    data = dict(x=x, Z=z, i=i, c=c, terminal=ended)
    if late is not None:
        data["tl"] = [0.25 if g == late else 0.0 for g in z]
    return data


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
@pytest.mark.parametrize("scale", ["calendar", "gap"])
@pytest.mark.parametrize(
    "recurrent, terminal, said",
    [
        (False, True, "the recurrent coefficient of 'coef_0' runs off"),
        (True, False, "the terminal coefficient of 'coef_0' runs off"),
        (False, False, "and the terminal coefficient of 'coef_0' run off"),
    ],
)
def test_joint_frailty_refuses(family, scale, recurrent, terminal, said):
    data = joint(64, recurrent, terminal)
    with pytest.raises(NoFiniteMaximumError, match=said):
        JointFrailty.fit(**data, family=family, time_scale=scale)


def rises(model, part, at):
    """The log-likelihood at ``at`` with the ``part``'s coefficient at 0,
    -1, ..., -4."""
    lik = _Likelihood(model._lik.units, model._lik.Z, model.family)
    params = np.array([np.r_[at, 0.0, 0.0]] * 5)
    params[:, part] = -np.arange(5.0)
    return np.diff([-float(lik(p)) for p in params])


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
def test_the_joint_likelihood_rises_for_ever(family):
    """At any other parameters, ``alpha`` of either sign among them, and
    for the recurrent part with late entry too."""
    rng = np.random.default_rng(65)
    for late in (None, 0, 1):
        data = joint(66, False, False, late=late)
        with fit_anyway(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = JointFrailty.fit(**data, family=family)
        assert model.maximum == "no finite maximum"
        for alpha in (-0.8, 0.0, 1.3):
            at = np.r_[
                rng.uniform(2, 6), 1.1, rng.uniform(8, 20), 1.3, 0.5, alpha
            ]
            assert np.all(rises(model, 6, at) > 0)
            if late != 1:
                assert np.all(rises(model, 7, at) > 0)


def test_late_entry_leaves_the_terminal_part_unproven():
    """The group with no terminal event entered late: the chance of having
    reached its entry rises too, so nothing is proven, and the fit warns."""
    with pytest.raises(NoFiniteMaximumError, match="terminal coefficient"):
        JointFrailty.fit(**joint(67, True, False, late=0))
    data = joint(67, True, False, late=1)
    with pytest.warns(UserWarning, match="terminal coefficient of 'coef_0'"):
        model = JointFrailty.fit(**data)
    assert model.maximum == "unverified"


def test_events_in_every_group_are_fitted():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = JointFrailty.fit(**joint(68, True, True))
    assert model.maximum != "no finite maximum"
    assert np.all(np.abs(model.params[6:]) < 10)


def test_bootstrap_refits_that_lose_a_groups_events_go_on():
    """Two units of the second group have events: some resamples have
    neither, and those refits are kept at their limit or counted."""
    x, z, i, c = histories(69, False)
    x, z, i, c = [3.0, 7.0, *x], [1, 1, *z], [1, 3, *i], [0, 0, *c]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ProportionalIntensityNHPP.fit(x, z, i, c, frailty="gamma")
        low, high = model.param_cb(
            "coef_0", method="bootstrap", n_boot=30, random_state=1
        )
    assert low < model.params[-1] < high
