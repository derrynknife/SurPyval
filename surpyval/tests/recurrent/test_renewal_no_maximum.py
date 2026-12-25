"""Imperfect-repair models with covariates on data without a best fit.

Small random histories, each model against a likelihood written here and a
search of it in a box, then in a larger one: where the model refuses the
data the larger box holds a better point, and where it fits them with its
checks passed no box holds a better point than the fit. Seeds, sizes and
tolerances were set before the results were seen.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval import Exponential, LogNormal, Rayleigh, Weibull, WeibullPH
from surpyval.recurrent import (
    CrowAMSAA,
    ProportionalIntensityARA,
    ProportionalIntensityARI,
    ProportionalIntensityG1Renewal,
    ProportionalIntensityRenewal,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)

ARA, ARI = ProportionalIntensityARA, ProportionalIntensityARI
KIJIMA, G1 = ProportionalIntensityRenewal, ProportionalIntensityG1Renewal


def small_history(rng):
    """Three to five items of two groups, with gaps of 1 to 4 and up to
    three failures each: ``(gaps, censored, position, z, item)``."""
    gap, censored, position, z, item = [], [], [], [], []
    for k in range(rng.integers(3, 6)):
        failures = int(rng.integers(0, 4))
        ends = failures == 0 or rng.random() < 0.6
        rows = failures + int(ends)
        gap += rng.integers(1, 5, size=rows).tolist()
        censored += [0] * failures + [1] * int(ends)
        position += range(rows)
        z += [k % 2] * rows
        item += [k] * rows
    return [np.array(v, dtype=float) for v in (gap, censored, position, z)] + [
        np.array(item)
    ]


def as_arguments(history):
    gap, censored, _, z, item = history
    x = np.concatenate([np.cumsum(gap[item == k]) for k in np.unique(item)])
    return x, z, item, censored.astype(int)


def log_likelihood(name, history, theta):
    """The log-likelihood of a Weibull life, or a power-law baseline, at
    ``[repair, log scale, log shape, coefficient]``."""
    gap, censored, position, z, item = history
    repair, scale, shape = theta[0], np.exp(theta[1]), np.exp(theta[2])
    failed, ratio = censored == 0, np.exp(theta[3] * z)
    ends = as_arguments(history)[0]
    before = ends - gap
    with np.errstate(all="ignore"):
        if name == "g1":
            stretch = (1 + repair) ** position
            y = gap / stretch
            rate = shape / scale * (y / scale) ** (shape - 1) / stretch
            grown = (y / scale) ** shape
        elif name == "ari":
            rate = shape / scale * (ends / scale) ** (shape - 1)
            R = np.where(position > 0, repair * np.r_[0.0, rate[:-1]], 0.0)
            rate = rate - R
            end = ends
            if shape < 1:
                # the time at which the power law has fallen to R
                zero = scale * (R * scale / shape) ** (1 / (shape - 1))
                end = np.where((R > 0) & ~failed, np.minimum(ends, zero), ends)
                end = np.maximum(end, before)
            grown = (end / scale) ** shape - (before / scale) ** shape
            grown = grown - R * (end - before)
        else:
            # Kijima I, of which ARA with a memory of 1 is the other name
            age = repair * before
            rate = shape / scale * ((age + gap) / scale) ** (shape - 1)
            grown = ((age + gap) / scale) ** shape - (age / scale) ** shape
        if not np.all(rate[failed] > 0):
            return -np.inf
        return float(
            np.sum(np.log(ratio[failed] * rate[failed])) - ratio @ grown
        )


def best_in_box(name, history, size):
    """The highest log-likelihood found in a box of that ``size``."""
    top = {"g1": np.exp(size) - 1, "kijima": np.exp(size)}.get(name, 1.0)
    low = [np.exp(-size) - 1 if name == "g1" else 0.0, -size - 1, -size, -size]
    high = [top, size + 1, size, size]

    def fun(theta):
        value = log_likelihood(name, history, np.clip(theta, low, high))
        return -value if np.isfinite(value) else 1e10

    found = []
    for repair in (0.05, 0.5, 0.95):
        for shape in (0.0, 1.0):
            start = np.array([repair, 1.0, shape, 0.0])
            for _ in range(3):
                res = minimize(
                    fun,
                    start,
                    method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000},
                )
                start = res.x
            found.append(-res.fun)
    return max(found)


@pytest.mark.parametrize(
    "name, fitter, seed",
    [("kijima", KIJIMA, 1), ("ara", ARA, 2), ("ari", ARI, 3), ("g1", G1, 4)],
    ids=["kijima", "ara", "ari", "g1"],
)
def test_refusals_against_a_direct_search(name, fitter, seed):
    rng = np.random.default_rng(seed)
    refused = fitted = 0
    for _ in range(25):
        history = small_history(rng)
        x, z, item, c = as_arguments(history)
        if np.all(c == 1) or np.all(z == z[0]):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fitter.fit(x, z, item, c)
        except NoFiniteMaximumError as error:
            if "what a repair does" in str(error):
                assert history[2].max() == 0
                continue
            refused += 1
            near = best_in_box(name, history, 2.5)
            far = best_in_box(name, history, 5.0)
            # (it can near its limit fast: within 1e-5 in the smaller box)
            assert far > near + 1e-7, (history, near, far)
            continue
        if model.maximum in PASSED_CHECKS:
            fitted += 1
            best = best_in_box(name, history, 5.0)
            assert model.log_likelihood > best - 1e-5, (history, model.params)
    assert refused and fitted


# -- each refusal -----------------------------------------------------------


def refusal(fitter, *args, **kwargs):
    with pytest.raises(NoFiniteMaximumError) as caught:
        fitter.fit(*args, **kwargs)
    return str(caught.value)


ALL = pytest.mark.parametrize(
    "fitter", [KIJIMA, ARA, ARI, G1], ids=["kijima", "ara", "ari", "g1"]
)


@ALL
def test_no_failure_and_no_repair(fitter):
    said = refusal(fitter, [10, 20], [1, 0], [1, 2], [1, 1])
    assert "no item failed" in said
    said = refusal(fitter, [3, 5, 9, 4], [0, 1, 0, 1], [1, 2, 3, 4])
    assert "nothing shows what a repair does" in said
    assert ("every rho" if fitter in (ARA, ARI) else "every q") in said


@pytest.mark.parametrize("fitter", [KIJIMA, ARA, G1])
@pytest.mark.parametrize("dist", [Weibull, LogNormal], ids=lambda d: d.name)
def test_gaps_that_are_all_the_same(fitter, dist):
    # 10 in one group and 7 in the other: a Weibull's shape can tell them
    # apart by the coefficient. A LogNormal's covariates cannot stretch
    # the time, so nothing is proven of it here ...
    x, item = [10, 20, 10, 20, 25, 7, 14], [1, 1, 2, 2, 2, 3, 3]
    c, z = [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 1]
    if dist is Weibull:
        said = refusal(fitter, x, z, item, c, dist=dist)
        assert "concentrates on one time" in said and "'coef_0'" in said
    # ... but of one gap in both groups
    x = [10, 20, 10, 20, 25, 10, 20]
    said = refusal(fitter, x, z, item, c, dist=dist)
    assert "no item ran longer" in said


def test_one_distinct_gap_that_has_a_best_fit():
    """An item that ran longer than the one gap there is: the plain rule
    (as many distinct gaps as parameters) refuses it, and there is a
    maximum."""
    x, item = [10, 20, 40, 10, 20], [1, 1, 1, 2, 2]
    c, z = [0, 0, 1, 0, 0], [0, 0, 0, 1, 1]
    model = G1.fit([10, 20, 40, 10, 35], z, item, [0, 0, 1, 0, 1])
    assert model.maximum == "verified"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fitter in (KIJIMA, ARA):
            assert fitter.fit(x, z, item, c).maximum in PASSED_CHECKS


@pytest.mark.parametrize(
    "dist", [Weibull, Exponential, Rayleigh, LogNormal], ids=lambda d: d.name
)
def test_a_trend_that_runs_off(dist):
    """Every item fails once and then runs on: the longer the second gap
    is stretched the better, for any life."""
    x = [3, 10, 5, 10, 9, 10, 4, 10]
    item, z = [1, 1, 2, 2, 3, 3, 4, 4], [0, 0, 1, 1, 0, 0, 1, 1]
    said = refusal(G1, x, z, item, [0, 1] * 4, dist=dist)
    assert "q runs off" in said and "ProportionalIntensityRenewal" in said


# -- G1's proof -------------------------------------------------------------


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_g1_is_a_regression_of_the_gaps(seed):
    """With a Weibull life of shape k, G1 is the proportional hazards
    regression of the gaps with the number of failures before each as one
    more covariate, of coefficient ``-k log(1 + q)``."""
    rng = np.random.default_rng(seed)
    n = 12
    z = np.repeat(rng.normal(size=n), 5)
    place = np.tile(np.arange(5.0), n)
    gap = 8.0 * 1.15**place * rng.weibull(1.7, 5 * n) * np.exp(-0.3 * z)
    c = np.tile([0, 0, 0, 0, 1], n)
    x = gap.reshape(n, 5).cumsum(axis=1).ravel()
    model = G1.fit(x, z, np.repeat(np.arange(n), 5), c)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    # The same maximum from a likelihood written here, searched here
    history = [gap, c.astype(float), place, z, np.repeat(np.arange(n), 5)]
    theta = np.r_[model.params[0], np.log(model.params[1:3]), model.coeffs]
    at = log_likelihood("g1", history, theta)
    np.testing.assert_allclose(model.log_likelihood, at, rtol=1e-12)
    assert at > best_in_box("g1", history, 5.0) - 1e-7
    ph = WeibullPH.fit(gap, np.column_stack([z, place]), c)
    np.testing.assert_allclose(
        [np.expm1(-ph.params[3] / ph.params[1]), *ph.params[:3]],
        model.params,
        rtol=1e-4,
    )
    again = type(model).from_dict(model.to_dict())
    assert again.maximum_gap == model.maximum_gap


def test_bootstrap_refits_without_a_maximum_are_counted():
    """One item of the second group has failures: a third of the resamples
    leave it out, and their coefficient runs off."""
    x = [5, 9, 20, 7, 12, 20, 6, 15, 20, 20, 20]
    item = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 5]
    c, z = [0, 0, 1] * 3 + [1, 1], [0] * 6 + [1] * 5
    model = KIJIMA.fit(x, z, item, c, dist=Exponential)
    with pytest.warns(UserWarning, match="bootstrap refits did not reach"):
        model.param_cb("coef_0", method="bootstrap", n_boot=40, random_state=1)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        KIJIMA.fit([5, 9, 20, 20], [0, 0, 0, 1], [1, 1, 1, 2], [0, 0, 1, 1])


# -- ARI under a falling baseline -------------------------------------------


def test_a_falling_baseline_is_recovered():
    """300 items from the definition, whose repairs take all that is left
    of a falling intensity after some failure."""
    rng = np.random.default_rng(31)
    rho, alpha, shape, beta, end = 0.3, 2.0, 0.6, 0.5, 60.0
    x, z, item, c = [], [], [], []
    for k in range(300):
        now, R, ratio = 0.0, 0.0, np.exp(beta * (k % 2))
        while True:
            # Thinned from the steps of a fine grid's highest rate
            t, fails = now, False
            while t < end:
                rate = shape / alpha * (max(t, 1e-9) / alpha) ** (shape - 1)
                if t == 0.0:
                    # (infinite at 0: the first failure by inversion)
                    t = alpha * (rng.exponential() / ratio) ** (1 / shape)
                    fails = t < end
                    break
                if rate <= R:
                    break
                t += rng.exponential() / (ratio * (rate - R))
                new = shape / alpha * (t / alpha) ** (shape - 1)
                if new > R and rng.random() < (new - R) / (rate - R):
                    fails = t < end
                    break
            if not fails:
                break
            now = t
            R = rho * shape / alpha * (now / alpha) ** (shape - 1)
            x.append(now)
            c.append(0)
            z.append(k % 2)
            item.append(k)
        x.append(end)
        c.append(1)
        z.append(k % 2)
        item.append(k)
    model = ARI.fit(x, z, item, c, m=1, baseline=CrowAMSAA)
    truth = np.array([rho, alpha, shape, beta])
    off = (model.params - truth) / model.standard_errors()
    assert np.all(np.abs(off) < 4), (model.params, off)
