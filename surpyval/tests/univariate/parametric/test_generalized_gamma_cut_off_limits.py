"""A GeneralizedGamma's fit against the laws cut off at one end that it tends
to as ``Q`` runs off: a Pareto law from an age on, and a power law up to one.
A search could verify a maximum below them and say nothing.

Whether a member is above them is proven before the fit
(``_generalized_gamma_maximum``, ``_generalized_gamma_censored``), and data
without a maximum are refused. A fit made all the same (``fit_anyway``, a
bootstrap's) is compared with them afterwards, as here."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric.distributions._cut_off_laws import (
    best_cut_off_law,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    estimates_only,
    fit_anyway,
    quiet_maximum_warnings,
)

LIVES = np.array(
    [88.036, 106.325, 104.638, 114.539, 94.252, 116.882, 95.667]
    + [115.125, 106.609, 93.127, 88.683, 98.603]
)
AGES = np.exp((LIVES - LIVES.mean()) / LIVES.std())
#: The same failures and one unit still running just after the first
WITH_ONE_RUNNING = (np.r_[AGES, 0.2473], np.r_[np.zeros(12, int), 1])


def fitted(dist, x, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = dist.fit(x, **options)
    return model, [str(w.message) for w in caught]


def pareto_by_hand(v, c):
    """The best log-likelihood from the first failure on, in log age: a
    unit censored before it costs nothing."""
    failed = v[c == 0]
    d, lived = len(failed), np.sum(np.maximum(v - failed.min(), 0))
    return d * np.log(d / lived) - d - failed.sum()


def nearest_member(data, law, far):
    """The best log-likelihood of the GeneralizedGammas with ``Q`` at
    ``far``, from the one next to ``law``."""
    Q = -float(far) * law.side

    def neg_ll(u):
        with np.errstate(all="ignore"):
            value = sp.GeneralizedGamma._neg_ll_func(
                data, u[0], np.exp(u[1]), Q, 0.0, 0.0, 1.0
            )
        return value if np.isfinite(value) else 1e9

    start = [
        law.cut - law.side / (law.rate * far),
        -np.log(law.rate * far),
    ]
    options = {"xatol": 1e-11, "fatol": 1e-11, "maxfev": 3000}
    return -minimize(neg_ll, start, method="Nelder-Mead", options=options).fun


def test_failures_alone_without_a_maximum_are_refused():
    """No member is above the Pareto law on the failures alone: proven
    before the fit, which is refused, and names the law and what to fit."""
    with pytest.raises(NoFiniteMaximumError) as refused:
        sp.GeneralizedGamma.fit(AGES)
    said = str(refused.value)
    assert "a Pareto law that starts at the first failure" in said
    assert "1 - F(x) = (0.244833 / x)**0.7106 from x = 0.244833" in said
    assert "nothing is wrong with the data" in said
    assert "the LogNormal fits these data best" in said
    # A caller that reads ``maximum`` (a bootstrap's refit) has the fit,
    # held to the law
    with quiet_maximum_warnings():
        model = sp.GeneralizedGamma.fit(AGES)
    assert model.maximum == "no finite maximum"
    law = best_cut_off_law(sp.SurpyvalData(AGES), logs=True)
    v = np.log(AGES)
    by_hand = pareto_by_hand(v, np.zeros(len(v), int))
    assert law.log_likelihood == pytest.approx(by_hand, rel=1e-13)
    assert law.log_likelihood == pytest.approx(-16.09906, abs=1e-5)
    assert (law.side, law.cut) == (1, v.min())
    assert -model.neg_ll() < law.log_likelihood
    # Members of the family come as near it as any
    for far, value in ((30, -16.16227), (300, -16.10031)):
        found = nearest_member(sp.SurpyvalData(AGES), law, far)
        assert found == pytest.approx(value, abs=2e-5)


def test_a_verified_fit_below_a_pareto_law_says_so():
    x, c = WITH_ONE_RUNNING
    with pytest.raises(NoFiniteMaximumError, match="with 13 units"):
        sp.GeneralizedGamma.fit(x, c=c)
    with fit_anyway():
        model, said = fitted(sp.GeneralizedGamma, x, c=c)
    assert model.maximum == "local maximum"
    # (the estimates are what they were)
    assert -model.neg_ll() == pytest.approx(-17.03019, abs=1e-5)
    assert model.params[2] == pytest.approx(-0.5124, abs=1e-4)
    assert len(said) == 1 and said[0].startswith("A local maximum")
    assert "Q falls to -inf, sigma * Q held, a Pareto law from" in said[0]
    assert "-16.10618 against -17.03019" in said[0]
    assert "compare an offset fit (offset=True)" in said[0]
    law = best_cut_off_law(model.surv_data, logs=True)
    v = np.log(x)
    by_hand = pareto_by_hand(v, c)
    assert law.log_likelihood == pytest.approx(by_hand, rel=1e-13)
    assert (law.side, law.cut) == (1, v.min())
    # Members of the family come as near it as any
    for far, value in ((30, -16.17351), (300, -16.10752)):
        found = nearest_member(model.surv_data, law, far)
        assert found == pytest.approx(value, abs=2e-5)


def test_the_mirror_image_is_a_power_law():
    with pytest.raises(NoFiniteMaximumError) as refused:
        sp.GeneralizedGamma.fit(1 / AGES)
    assert "a power law that stops at the last failure" in str(refused.value)
    x, c = WITH_ONE_RUNNING
    x = np.r_[1 / AGES, 1 / 4.6466]
    with fit_anyway():
        model, said = fitted(sp.GeneralizedGamma, x, c=c)
    assert model.maximum == "local maximum"
    assert "Q runs to inf, sigma * Q held, a power law up to" in said[0]
    assert "a family with an upper limit" in said[0]
    law = best_cut_off_law(sp.SurpyvalData(1 / AGES), logs=True)
    other = best_cut_off_law(sp.SurpyvalData(AGES), logs=True)
    assert law.side == -1
    assert law.cut == pytest.approx(-other.cut, rel=1e-14)
    assert law.rate == pytest.approx(other.rate, rel=1e-12)
    # (the two densities differ by the ages' own)
    assert law.log_likelihood == pytest.approx(
        other.log_likelihood + 2 * np.log(AGES).sum(), rel=1e-12
    )


def sample(k):
    rng = np.random.default_rng([61, k])
    n = int(rng.integers(5, 41))
    t = (
        rng.weibull(1.5, n) * 10,
        np.exp(rng.normal(1, 0.6, n)),
        rng.gamma(2, 3, n),
        5 + rng.weibull(1.5, n) * 10,
    )[k % 4]
    c = np.zeros(n, int)
    if rng.random() < 0.4:
        cut = np.quantile(t, 0.7)
        c, t = (t > cut).astype(int), np.minimum(t, cut)
    return t, c


def test_a_verified_fit_is_above_both():
    """On random samples: before the comparison a quarter were below, by up
    to 2.0. The two are by hand, on exact and right censored rows."""
    seen = {}
    for k in range(48):
        t, c = sample(k)
        if np.sum(c == 0) < 4:
            continue
        v = np.log(t)
        best = pareto_by_hand(v, c)
        if not c.any():
            best = max(best, pareto_by_hand(-v, c) - 2 * v.sum())
        try:
            model, said = fitted(sp.GeneralizedGamma, t, c=c)
        except NoFiniteMaximumError:
            # (proven before the fit: the fit made all the same is below the
            # better law)
            with quiet_maximum_warnings():
                model = sp.GeneralizedGamma.fit(t, c=c)
            assert model.maximum == "no finite maximum"
            assert -model.neg_ll() <= best
            seen["refused"] = seen.get("refused", 0) + 1
            continue
        above = -model.neg_ll() > best - 1e-9 * abs(best)
        assert (model.maximum in PASSED_CHECKS) <= above
        assert (model.maximum == "local maximum") <= (not above)
        assert len(said) == int(model.maximum not in PASSED_CHECKS)
        seen[model.maximum] = seen.get(model.maximum, 0) + 1
    # (failures alone are proven to be at the maximum: "verified")
    assert seen.get("not proven", 0) + seen.get("verified", 0) > 20
    assert seen.get("verified", 0) > 0
    assert seen.get("local maximum", 0) + seen["refused"] > 5


def mixed(k):
    """Rows of every kind: failures, running units, units found failed and
    intervals."""
    rng = np.random.default_rng([62, k])
    m = int(rng.integers(5, 20))
    t = np.round(rng.weibull(1.5, m) * 10 + 0.01, 3)
    kind = rng.integers(0, 4, m)
    low = np.where(kind == 3, np.floor(t), t)
    high = np.where(kind == 3, np.floor(t) + 1, t)
    c = np.array([0, 1, -1, 2])[kind]
    return sp.SurpyvalData(
        x=np.stack([low, high], 1), c=c, n=rng.integers(1, 4, m)
    )


def likelihood_by_hand(data, rate, cut, side):
    """The law's log-likelihood from its survival function."""
    x = np.asarray(data.x, dtype=float)
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    with np.errstate(all="ignore"):
        start = np.where(data.c == -1, -np.inf, np.log(low))
        end = np.where(data.c == 1, np.inf, np.log(high))
        if side < 0:
            start, end, cut = -end, -start, -cut
        before, after = (
            np.exp(-rate * np.maximum(v - cut, 0)) for v in (start, end)
        )
        density = np.where(start >= cut, rate * before, 0) / low
        terms = np.log(np.where(data.c == 0, density, before - after))
    return np.sum(data.n * terms)


@pytest.mark.parametrize("k", range(12))
def test_the_best_law_on_rows_of_every_kind(k):
    """No law on a grid of cuts and rates, followed uphill, is above it, and
    members of the family come within 0.001 of it."""
    data = mixed(k)
    law = best_cut_off_law(data, logs=True)
    at = (law.rate, law.cut * (1 - 1e-15 * law.side), law.side)
    found = likelihood_by_hand(data, law.rate, law.cut, law.side)
    if not np.isfinite(found):  # (the cut on a failure, by a last digit)
        found = likelihood_by_hand(data, *at)
    assert found == pytest.approx(law.log_likelihood, rel=1e-9)
    ages = np.log(data.x[data.x > 0])
    cuts = np.append(np.unique(ages), np.linspace(-6, 8, 113))
    rates = np.geomspace(0.02, 100, 50)
    for side in (1, -1):
        values = np.array(
            [
                [likelihood_by_hand(data, A, c - side * 1e-9, side)]
                for c in cuts
                for A in rates
            ]
        )
        j = int(np.nanargmax(values))
        if not np.isfinite(values[j]):
            continue
        c, A = cuts[j // len(rates)], rates[j % len(rates)]

        def neg_ll(u):
            value = likelihood_by_hand(
                data, A * np.exp(u[0]), c + u[1] - side * 1e-9, side
            )
            return -value if np.isfinite(value) else 1e9

        best = minimize(neg_ll, [0, 0], method="Nelder-Mead")
        assert -best.fun <= law.log_likelihood + 1e-6
    near = nearest_member(data, law, 1000)
    assert abs(near - law.log_likelihood) < 1e-3


def test_what_is_left_out():
    # Truncated rows, a limited share, and a bootstrap's refits
    data = sp.SurpyvalData(AGES, tl=0.01)
    assert best_cut_off_law(data, logs=True) is None
    assert best_cut_off_law(sp.SurpyvalData(AGES, tl=0), logs=True) is not None
    plain = {"_neg_ll": 1e9, "gamma": 0.0}
    whole = sp.SurpyvalData(AGES)
    check = sp.GeneralizedGamma._warn_if_below_a_limit
    for more in ({"lfp_p": 0.9}, {"f0": 0.1}, {"hr": 2.0}):
        assert not check(whole, {**plain, **more})
    with estimates_only(), fit_anyway():
        x, c = WITH_ONE_RUNNING
        model, said = fitted(sp.GeneralizedGamma, x, c=c)
    assert model.maximum in PASSED_CHECKS and said == []


def test_a_generalized_f_is_compared_with_them_too():
    found = {"gamma": 0.0, "f0": 0.0, "lfp_p": 1.0}
    check = sp.GeneralizedF._warn_if_below_a_limit
    data = sp.SurpyvalData(AGES)
    with pytest.warns(UserWarning, match="the GeneralizedF likelihood"):
        assert check(data, {**found, "_neg_ll": 16.2})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not check(data, {**found, "_neg_ll": 16.0})


@pytest.mark.parametrize("side", [1, -1])
def test_an_offset_fit_is_compared_with_them_on_the_time_itself(side):
    """There they are an exponential law and its mirror image, and are laws
    that the log-gamma one tends to in its turn."""
    rng = np.random.default_rng(7)
    x = np.round(100 + side * rng.exponential(10, 20), 3)
    data = sp.SurpyvalData(x)
    law = best_cut_off_law(data, logs=False)
    assert (law.side, law.cut) == (side, x.min() if side > 0 else x.max())
    lived = np.sum(np.abs(x - law.cut))
    by_hand = 20 * np.log(20 / lived) - 20
    assert law.log_likelihood == pytest.approx(by_hand, rel=1e-12)
    if side > 0:
        # (its offset stops a hair before the first failure)
        exponential = sp.Exponential.fit(x, offset=True)
        assert by_hand - 1e-4 < -exponential.neg_ll() <= by_hand
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert sp.GeneralizedGamma._warn_if_below_a_limit(
            data, {"_neg_ll": 0.01 - by_hand, "gamma": 90.0}
        )
    said = str(caught[0].message)
    assert "an exponential law " in said
    assert ("from c =" if side > 0 else "up to c =") in said
