"""A GeneralizedGamma fitted to units seen through windows: the laws that the
family tends to there, and a fit that runs to one of them."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as surv
from surpyval.univariate.parametric.fitters import (
    windowed_generalized_gamma as W,
)
from surpyval.utils.surpyval_data import SurpyvalData

X = [4, 7, 9, 12, 15, 21, 8, 10.0]
C = [0, 0, 1, 0, 1, 0, 0, 1]


def _level_by_hand():
    """The log-likelihood of failures equally likely at every log age from 4
    to 30."""
    x, c = np.array(X), np.array(C)
    whole = np.log(30 / 4)
    failed = -np.log(x[c == 0]) - np.log(whole)
    return failed.sum() + np.log(np.log(30 / x[c == 1]) / whole).sum()


@pytest.mark.parametrize("entry", [None, 1.0])
def test_a_fit_that_runs_off_ends_beside_the_law_and_names_it(entry):
    # It stopped at -17.205 (without an entry) and at -16.711, "unverified",
    # after 1,000 steps of Newton's method along the ridge, twice
    with pytest.warns(UserWarning, match=r"x\*\*-1 inside the windows from"):
        model = surv.GeneralizedGamma.fit(X, C, tl=entry, tr=30.0)
    assert -model.neg_ll() == pytest.approx(_level_by_hand(), abs=1e-6)
    assert model.maximum == "no finite maximum"
    assert model.params[2] < -1e3


def test_a_peak_below_a_law_is_kept_and_told():
    x = [4.5, 5.2, 6.0, 6.8, 7.1, 7.9, 9.0, 10.5, 14.0, 30.0]
    with pytest.warns(UserWarning, match="A local maximum") as told:
        model = surv.GeneralizedGamma.fit(x, tl=4.0)
    assert model.maximum == "local maximum"
    law = W.best_law(surv.GeneralizedGamma, model.surv_data)
    assert law.log_likelihood > -model.neg_ll()
    assert "inside the windows" in str(told[-1].message)


def test_a_fit_above_every_law_is_told_nothing():
    x = surv.LogNormal.qf((np.arange(60) + 0.5) / 60, 2.0, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.GeneralizedGamma.fit(x, tl=0.5, tr=100.0)
    law = W.best_law(surv.GeneralizedGamma, model.surv_data)
    assert -model.neg_ll() > law.log_likelihood
    assert model.maximum in ("verified", "not proven")


SAMPLES = {
    "ends at 30": dict(x=X, c=C, tr=30.0),
    "entered at 2": dict(x=X, c=C, tl=2.0),
    "both": dict(x=X, c=C, tl=2.0, tr=30.0),
    "left and right": dict(x=X, c=[0, 0, -1, 0, 1, 0, 0, -1], tl=2.0, tr=30.0),
    "each its own": dict(
        x=X, c=C, tl=[1, 2, 3, 4, 5, 6, 1, 2], tr=[25, 26, 27, 28] * 2
    ),
}


def _density(law):
    """The density of the log age that ``law`` stands for, by hand."""

    def at(v):
        if law.kind == "soft":
            return np.exp(
                -np.exp(np.minimum(-law.side * law.steep * (v - law.at), 700))
            )
        inside = law.kind == "power" or law.side * (v - law.at) >= -1e-12
        return np.exp(law.power * v) if inside else 0.0

    return at


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("make", [W._cut_law, W._power_law, W._soft_law])
@pytest.mark.parametrize("side", [1, -1])
def test_each_law_is_worth_what_its_integrals_say(sample, make, side):
    data = SurpyvalData(**SAMPLES[sample])
    rows = W._log_ages(surv.GeneralizedGamma, data)
    turned = rows if side > 0 else W._mirrored(rows)
    law = make(turned, 1.5)
    if law is None or not np.isfinite(law.log_likelihood):
        # (its open end is not closed by every window)
        assert not np.isfinite([turned.tl, turned.tr]).all()
        return
    law = law._replace(side=side, at=side * law.at, power=side * law.power)
    f = _density(law)

    def mass(low, high):
        low, high = max(low, -60.0), min(high, 60.0)
        soft = law.steep or 1.0
        near = [law.at + by / soft for by in (-30, -8, -2, 0, 2, 8, 30)]
        breaks = [p for p in near if low < p < high]
        edges = [low, *breaks, high]
        return sum(
            quad(f, a, b, epsabs=0, epsrel=1e-10, limit=400)[0]
            for a, b in zip(edges, edges[1:])
        )

    value = 0.0
    for k in range(len(rows.n)):
        seen = (
            f(rows.start[k])
            if rows.exact[k]
            else mass(rows.start[k], rows.end[k])
        )
        value += rows.n[k] * np.log(seen / mass(rows.tl[k], rows.tr[k]))
    assert law.log_likelihood == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("make", [W._cut_law, W._power_law, W._soft_law])
@pytest.mark.parametrize("side", [1, -1])
def test_members_come_as_near_to_each_law_as_any(sample, make, side):
    data = SurpyvalData(**SAMPLES[sample])
    rows = W._log_ages(surv.GeneralizedGamma, data)
    law = make(rows if side > 0 else W._mirrored(rows), 1.5)
    if law is None or not np.isfinite(law.log_likelihood):
        return
    ages = float(np.sum((rows.n * rows.start)[rows.exact]))
    law = law._replace(
        log_likelihood=law.log_likelihood - ages,
        side=side,
        at=side * law.at,
        power=side * law.power,
    )
    beside = W.member_beside(surv.GeneralizedGamma, data, law)
    value = W._value(surv.GeneralizedGamma, data, beside)
    assert value == pytest.approx(law.log_likelihood, abs=1e-5)


def test_no_member_of_a_wide_look_is_above_the_best_law():
    data = SurpyvalData(X, C, tr=30.0)
    law = W.best_law(surv.GeneralizedGamma, data)
    assert law.log_likelihood == pytest.approx(_level_by_hand(), abs=1e-9)
    value, _ = W.highest_seen(surv.GeneralizedGamma, data)
    assert value < law.log_likelihood + 1e-6


def test_the_unit_of_time_changes_nothing():
    small, large = (
        W.best_law(
            surv.GeneralizedGamma,
            SurpyvalData(np.array(X) * unit, C, tr=30.0 * unit),
        )
        for unit in (1e-6, 1e6)
    )
    failures = C.count(0)
    assert small.log_likelihood - large.log_likelihood == pytest.approx(
        failures * np.log(1e12), abs=1e-6
    )
    assert small.kind == large.kind


@pytest.mark.parametrize(
    "why, x, c, tr",
    [
        ("no windows", X, C, None),
        ("no failure at a known age", X, [1, -1] * 4, 30.0),
        ("a failure at the end of its window", X, C, 21.0),
        ("one failure age", [5, 5, 7, 8.0], [0, 0, 1, 1], 30.0),
    ],
)
def test_data_whose_laws_are_not_known(why, x, c, tr):
    data = SurpyvalData(x, c, tr=tr)
    assert W.best_law(surv.GeneralizedGamma, data) is None


def test_another_family_has_none():
    data = SurpyvalData(X, C, tr=30.0)
    assert W.best_law(surv.Weibull, data) is None
