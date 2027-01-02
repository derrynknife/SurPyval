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
from surpyval.utils.no_maximum import NoFiniteMaximumError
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
    with pytest.warns(UserWarning, match="equally likely at every log age"):
        model = surv.GeneralizedGamma.fit(X, C, tl=entry, tr=30.0)
    assert -model.neg_ll() == pytest.approx(_level_by_hand(), abs=1e-6)
    assert model.maximum == "no finite maximum"
    assert model.params[2] < -1e3
    assert model.maximum_exists is None  # (no theorem covers it)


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
    "some without an end": dict(
        x=X, c=C, tl=2.0, tr=[30, 30, np.inf, 30, np.inf, 30, 30, np.inf]
    ),
    "running without a window": dict(
        x=[*X, 10, 12],
        c=[*C, 1, 1],
        tl=[2.0] * 8 + [0] * 2,
        tr=[30.0] * 8 + [np.inf] * 2,
    ),
    "both kinds without a window": dict(
        x=[*X, 10, 12, 9, 14],
        c=[*C, 1, -1, 1, 1],
        tl=[2.0] * 8 + [0] * 4,
        tr=[30.0] * 8 + [np.inf] * 4,
    ),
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
        # (a failure in a window that does not close its open end)
        assert not np.isfinite([turned.tl, turned.tr]).all()
        return
    law = law._replace(side=side, at=side * law.at, power=side * law.power)
    f = _density(law)

    def mass(low, high):
        low, high = max(low, -900.0), min(high, 900.0)
        soft = law.steep or 1.0
        near = [law.at + by / soft for by in (-30, -8, -2, 0, 2, 8, 30)]
        near += [-60.0, -5.0, 5.0, 60.0]
        breaks = [p for p in sorted(near) if low < p < high]
        edges = [low, *breaks, high]
        return sum(
            quad(f, a, b, epsabs=0, epsrel=1e-10, limit=400)[0]
            for a, b in zip(edges, edges[1:])
        )

    value = 0.0
    if law.kind == "power" and law.power == 0:
        # (of the units without a window, how many are on each side)
        unseen = np.isinf(rows.tl) & np.isinf(rows.tr)
        late = int(rows.n[unseen & np.isinf(rows.end)].sum())
        early = int(rows.n[unseen].sum()) - late
        if late and early:
            value += late * np.log(late / (late + early))
            value += early * np.log(early / (late + early))
        rows = rows.where(~unseen)
    for k in range(len(rows.n)):
        # (all the mass is out where neither the window nor the law ends)
        up = f(200.0) > 0 and f(200.0) >= f(150.0) and np.isinf(rows.tr[k])
        down = f(-200.0) > 0 and f(-200.0) >= f(-150.0)
        if up or (down and np.isinf(rows.tl[k])):
            assert not rows.exact[k]
            continue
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
        later=law.later if side > 0 else 1 - law.later,
    )
    beside = W.member_beside(surv.GeneralizedGamma, data, law)
    value = W._value(surv.GeneralizedGamma, data, beside)
    assert value == pytest.approx(law.log_likelihood, abs=1e-5)


def test_a_member_whose_digits_are_lost_is_not_taken():
    # At sigma = 4e14 a member's likelihood came out as +16.09, where it is
    # -29.87 by its integrals; the best law has -27.0562
    x = [6.671, 10.421, 6.061, 10.841, 7.171, 6.331, 9.381, 9.271]
    n = [3, 2, 3, 2, 1, 3, 3, 1]
    tl, tr = 5.602468991605928, 10.979889204458466
    data = SurpyvalData(x, n=n, tl=tl, tr=tr)
    law = W.best_law(surv.GeneralizedGamma, data)
    assert law.log_likelihood == pytest.approx(-27.0562, abs=1e-4)
    seen = W.look(surv.GeneralizedGamma, data)
    assert seen.log_likelihood < law.log_likelihood
    with pytest.warns(UserWarning, match="inside the windows"):
        model = surv.GeneralizedGamma.fit(x, n=n, tl=tl, tr=tr)
    assert -model.neg_ll() == pytest.approx(law.log_likelihood, abs=1e-6)


def test_no_member_of_a_wide_look_is_above_the_best_law():
    data = SurpyvalData(X, C, tr=30.0)
    law = W.best_law(surv.GeneralizedGamma, data)
    assert law.log_likelihood == pytest.approx(_level_by_hand(), abs=1e-9)
    seen = W.look(surv.GeneralizedGamma, data)
    assert seen.log_likelihood < law.log_likelihood + 1e-6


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


#: 20 units seen from 4 on
FROM_4 = [
    5.041, 4.935, 4.691, 7.607, 4.467, 4.553, 4.011, 5.953, 10.282, 4.852,
    10.036, 6.66, 9.111, 4.307, 4.297, 5.788, 17.615, 5.867, 14.691, 6.312,
]  # fmt: skip


def _spread_evenly(n, sigma):
    """``n`` lives at even shares of a member with ``Q`` = -6, seen from 4.5
    on."""
    law = np.log(5.0), sigma, -6.0
    before = float(surv.GeneralizedGamma.ff(4.5, *law))
    shares = before + (np.arange(n) + 0.5) / n * (1 - before)
    return np.round(surv.GeneralizedGamma.qf(shares, *law), 4)


@pytest.mark.parametrize(
    "x, c, tl, peak, params, beside",
    [
        # The likelihood at each peak, where its slopes are below 1e-11 and it
        # curves down in every direction, with 30 digits; and how far it is
        # above the best law
        (
            FROM_4,
            [int(v in (10.282, 14.691)) for v in FROM_4],
            4.0,
            -38.4445272211276,
            (1.3808451491, 0.17300863, -2.99217374),
            -0.10198,
        ),
        (
            _spread_evenly(200, 0.25 / 3),
            None,
            4.5,
            -479.387827271637,
            (1.60317487073, 0.07633403, -6.55710918),
            0.37192,
        ),
        (
            _spread_evenly(200, 0.5 / 3),
            None,
            4.5,
            -708.908753769829,
            (1.60528770621, 0.16026942, -6.2323535),
            -0.22345,
        ),
        (
            _spread_evenly(1000, 0.25),
            None,
            4.5,
            -4429.17221260484,
            (1.60960264, 0.2501347, -5.99452048),
            -0.04094,
        ),
    ],
    ids=["20 below", "200 above", "200 below", "1000 below"],
)
def test_a_peak_beside_a_law_is_found(x, c, tl, peak, params, beside):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.GeneralizedGamma.fit(x, c, tl=tl)
    law = W.best_law(surv.GeneralizedGamma, model.surv_data)
    start = W.member_beside(surv.GeneralizedGamma, model.surv_data, law)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # (a search that begins beside the law comes back from there)
        again = surv.GeneralizedGamma.fit(x, c, tl=tl, init=list(start))
    assert peak - law.log_likelihood == pytest.approx(beside, abs=1e-5)
    for fit in (model, again):
        assert -fit.neg_ll() == pytest.approx(peak, abs=1e-8)
        assert fit.params == pytest.approx(params, rel=1e-5)
        assert fit.maximum == ("not proven" if beside > 0 else "local maximum")


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_no_unit_makes_a_slope_pass_for_a_peak(unit):
    # In units of 1e-6 a search was verified at Q = -1e-10, where the slope in
    # Q is 0.2: it was held to be small beside the ages
    x = [12.886, 4.485, 9.603, 4.254, 3.846, 3.031, 3.551, 12.617, 9.576]
    tl = [0, 2, 2, 2, 2, 2, 0, 5, 2.0]
    tr = [15] * 7 + [np.inf] * 2
    x, tl, tr = (np.array(v) * unit for v in (x, tl, tr))
    with pytest.warns(UserWarning, match="equally likely at every log age"):
        model = surv.GeneralizedGamma.fit(x, [0] * 7 + [1] * 2, tl=tl, tr=tr)
    value = -model.neg_ll() + 7 * np.log(unit)
    assert value == pytest.approx(-14.776309659, abs=1e-6)
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("unit", [1.0, 1e-3, 1e-6, 1e6])
def test_the_unit_of_the_ages_does_not_choose_the_answer(unit):
    # The likelihood rises towards a Pareto law from the first failure on. In
    # units of 1e-6 the fit stopped at its start, the LogNormal (Q = 0), 1.67
    # below that, and called it a local maximum (#2543)
    x = np.array([3.4, 7.1, 4.7, 8.5, 3.6, 9.5, 8.3, 2.8, 18.0, 3.3, 6.6])
    c = [int(k == 6) for k in range(len(x))]
    with pytest.raises(
        NoFiniteMaximumError, match=r"\*\*1\.22 from x = (2\.8|0\.0028)"
    ):
        surv.GeneralizedGamma.fit(x * unit, c)


def test_units_without_a_window_share_one_chance():
    # Each found failed had a chance of 1, as if all of the failures were
    # early, and each still running too, as if they were late: the law came out
    # at -101.866, and the best fit, -115.765, as a local maximum below it
    r = np.random.default_rng([156, 0])
    for units in (10, 40):
        seen = np.exp(r.normal(2, 0.45, 200))
        seen = np.round(seen[(seen > 3) & (seen < 20)][:40], 2)
        life = np.round(np.exp(r.normal(2, 0.45, units)), 2)
        at = np.round(np.exp(r.normal(2, 0.3, units)), 2)
    c = np.r_[np.zeros(40), np.where(life > at, 1, -1)].astype(int)
    tl = np.r_[np.full(40, 3.0), np.zeros(40)]
    tr = np.r_[np.full(40, 20.0), np.full(40, np.inf)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = surv.GeneralizedGamma.fit(np.r_[seen, at], c, tl=tl, tr=tr)
    assert -model.neg_ll() == pytest.approx(-115.765, abs=1e-3)
    assert model.maximum == "not proven"
    law = W.best_law(surv.GeneralizedGamma, model.surv_data)
    assert law.log_likelihood < -model.neg_ll()
