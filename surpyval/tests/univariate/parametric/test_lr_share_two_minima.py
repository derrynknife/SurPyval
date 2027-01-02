"""The limited share's profile, of an offset fit that ran far below the data.

With the share held it has two minima: one with the offset where the fit left
it, and, for a share nearer 1, one with the offset by the first failure. The
searches started from the fit and stayed at the first: the 95% upper bound on
``lfp_p`` below was 0.9365, with no warning, where the region reaches 1.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as surv
from surpyval.tests._helpers import keeping_likelihoods, quietly

#: (Most of these tests' time is that of the likelihood)
likelihoods_kept = keeping_likelihoods()

ENTRY, END, RUNNING = 14.34, 24.893, 34
FAILURES = (
    "20.098 17.822 18.409 17.275 17.885 17.397 14.866 22.968 15.879 "
    "21.879 18.669 23.077 14.377 15.029 17.932 19.646 16.332 19.804 "
    "20.096 17.259 14.948 17.168 15.443 14.776 17.598 15.973 18.981 "
    "18.552 20.93 20.449 15.746 19.772 19.37 15.997 15.228 14.63 16.156 "
    "21.115 18.386 17.489 21.951 17.455 20.504 17.584 14.952 16.571 "
    "22.571 20.928 15.412 18.138 16.535 16.737 15.63 23.53 15.649 "
    "17.719 16.489 24.172 18.322 18.985 18.164 21.023 22.438 14.771 "
    "15.741 15.811 21.298 19.196 16.41 19.285 17.518 17.547 18.096 "
    "15.144 20.814 16.125 17.369 19.923 18.093 15.842 20.66 14.454 "
    "20.771"
)


def _fit():
    x = np.r_[np.array(FAILURES.split(), dtype=float), [END] * RUNNING]
    c = (x == END).astype(int)
    fit = surv.LogLogistic.fit
    return x, c, quietly(fit, x, c, tl=ENTRY, offset=True, lfp=True)


def _neg_ll(x, c, gamma, alpha, beta, share, entry=ENTRY):
    """The model's, written out."""

    def log_sf(t):
        return -np.logaddexp(0, beta * np.log((t - gamma) / alpha))

    e = x[c == 0]
    log_f = np.log(beta / alpha) + (beta - 1) * np.log((e - gamma) / alpha)
    log_f += 2 * log_sf(e)
    still = 1 - share + share * np.exp(log_sf(x[c == 1]))
    entered = 1 - share + share * np.exp(log_sf(entry))
    out = (np.log(share) + log_f).sum() + np.log(still).sum()
    return x.size * np.log(entered) - out


def test_the_minimum_near_the_data_is_found():
    x, c, model = _fit()
    searches = model._lr_extended()
    # (how far depends on the processor: there is no maximum)
    assert searches._lr_ran_far() is not None
    # Points of the model with the offset by the first failure
    near = {
        0.95: (13.9904, 5.0076, 1.5251),
        1.0: (14.1644, 5.3289, 1.392),
    }
    for share, point in near.items():
        own = _neg_ll(x, c, *point, share)
        nll, others = searches._lr_share_near_the_data(share)
        assert nll == pytest.approx(own, abs=1e-5)
        assert np.isfinite(others).all()


def test_a_fit_by_the_data_is_not_searched_from_there():
    x, c, _ = _fit()
    model = quietly(surv.LogLogistic.fit, x, c, tl=ENTRY, lfp=True)
    # (no offset at all)
    assert model._lr_extended()._lr_ran_far() is None
    nll, others = model._lr_extended()._lr_share_near_the_data(0.95)
    assert np.isnan(nll) and others is None


@pytest.mark.slow
def test_the_region_of_the_share_reaches_1():
    x, c, model = _fit()
    low, high = quietly(model.param_cb, "lfp_p", method="lr")
    assert high == 1.0
    assert low == pytest.approx(0.68849, abs=1e-4)
    # A share of 1, with the offset by the first failure, is allowed
    point = (14.1644, 5.3289, 1.392)
    assert 2 * (_neg_ll(x, c, *point, 1.0) - model.neg_ll()) < 3.8415


FEW = (
    "17.582 17.109 18.208 17.424 19.913 19.815 18.707 18.583 19.307 18.528 "
    "19.275 20.041 17.859 18.514 20.106 17.798 17.001 20.027 19.709 19.784 "
    "17.219 17.625 19.275 16.879 19.875 16.272 16.327 19.62"
)


@pytest.mark.slow
def test_the_lower_end_of_the_share_is_looked_for_by_the_data_too():
    """The walk down crossed at 0.7676 on one processor and at 0.6663 on
    another, and the first was given."""
    x = np.r_[np.array(FEW.split(), dtype=float), [20.684] * 11]
    c = (x == 20.684).astype(int)
    model = quietly(
        surv.LogLogistic.fit, x, c, tl=16.063, offset=True, lfp=True
    )
    # A share of 0.68 is allowed
    point = (-1955.487272, 1974.029665, 2153.09956)
    own = _neg_ll(x, c, *point, 0.68, entry=16.063)
    assert 2 * (own - model.neg_ll()) < 3.8
    low, high = quietly(model.param_cb, "lfp_p", method="lr")
    assert high == 1.0
    assert low == pytest.approx(0.6665, abs=1e-3)


@pytest.mark.slow
def test_a_lower_end_that_is_not_solved_is_given_as_0(monkeypatch):
    """The region goes on below the last share that was solved for."""
    x = np.r_[np.array(FEW.split(), dtype=float), [20.684] * 11]
    c = (x == 20.684).astype(int)
    model = quietly(
        surv.LogLogistic.fit, x, c, tl=16.063, offset=True, lfp=True
    )
    kind = type(model._lr_extended())
    real = kind._lr_share_near_the_data
    monkeypatch.setattr(
        kind,
        "_lr_share_near_the_data",
        lambda self, share: (
            real(self, share) if share > 0.7 else (np.nan, None)
        ),
    )
    searches = model._lr_extended()
    # (which the call that asks this makes)
    searches.__dict__.setdefault("_lr_sides", {})
    key = (searches._p_idx, 0.0, -1.0)
    found = quietly(
        searches._share_end_by_the_data, chi2.ppf(0.95, 1), key, 0.76, -1.0
    )
    assert found == 0.0


AT_1 = (
    "16.038 16.838 16.883 17.411 17.584 17.739 17.971 18.056 18.279 18.364 "
    "18.407 18.506 18.544 18.646 18.721 18.903 18.993 19.398 19.505 19.626"
)


@pytest.mark.slow
def test_the_lower_end_from_an_estimate_of_1_is_looked_for_as_well():
    """The walk down from a share of 1 crossed at 0.7812."""
    x = np.r_[np.array(AT_1.split(), dtype=float), [19.696] * 4]
    c = (x == 19.696).astype(int)
    model = quietly(surv.LogLogistic.fit, x, c, tl=16, offset=True, lfp=True)
    assert model.lfp_p == 1.0
    low, high = quietly(model.param_cb, "lfp_p", method="lr")
    assert high == 1.0
    assert low == pytest.approx(0.7467, abs=1e-3)


WEIBULL = (
    "17.903 17.619 17.288 18.63 19.256 17.186 15.749 17.623 18.607 18.761 "
    "18.65 16.32 16.243 17.647 18.507 16.989 18.107 19.099 16.599 16.471 "
    "17.837 16.838 18.517 18.03 16.6 17.119 17.427 18.544 18.342 17.072 15.5 "
    "17.649 18.896 18.726 16.861 17.285 17.967 18.446 17.49 15.94 18.527 "
    "18.382 15.807 18.703 17.701 14.5 15.169 18.949"
)


def _weibull_neg_ll(x, c, gamma, alpha, beta, share):
    if not (gamma < x.min() and alpha > 0 and beta > 0 and share <= 1):
        return np.inf

    def cumulative(t):
        return (np.maximum(t - gamma, 0) / alpha) ** beta

    e = x[c == 0]
    log_f = np.log(beta / alpha) + (beta - 1) * np.log((e - gamma) / alpha)
    log_f -= cumulative(e)
    still = 1 - share + share * np.exp(-cumulative(x[c == 1]))
    entered = 1 - share + share * np.exp(-cumulative(ENTRY))
    out = (np.log(share) + log_f).sum() + np.log(still).sum()
    return x.size * np.log(entered) - out


@pytest.mark.slow
def test_a_walk_goes_on_from_the_minimum_near_the_data():
    # The share of 1 is not allowed here, and the crossing was 0.7241
    x = np.r_[np.array(WEIBULL.split(), dtype=float), [19.307] * 40]
    c = (x == 19.307).astype(int)
    model = quietly(surv.Weibull.fit, x, c, tl=ENTRY, offset=True, lfp=True)
    bound = quietly(model.param_cb, "lfp_p", alpha_ci=0.2, method="lr")
    # The deviance of the end, by the likelihood written out, is the critical
    # value. (From the fit reached: how far it runs depends on the processor,
    # and the end with it, 0.9482 or 0.9490.)
    assert 0.94 < bound[1] < 0.96
    found = minimize(
        lambda v: _weibull_neg_ll(x, c, *v, bound[1]),
        (13.324, 6.2545, 3.0492),
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000},
    )
    deviance = 2 * (found.fun - model.neg_ll())
    assert deviance == pytest.approx(chi2.ppf(0.8, 1), abs=1e-4)


#: 92 lives entered at 13.42, 67 of them running at 17.19
SHORT = (
    "15.821 14.516 13.544 14.01 16.149 14.425 15.524 15.42 15.04 14.114 "
    "16.058 15.845 15.216 14.651 15.407 16.026 15.418 16.152 15.743 "
    "15.457 16.437 15.643 14.009 14.111 15.703"
)


def _short():
    x = np.r_[
        np.array(SHORT.split(), dtype=float),
        [17.19] * (92 - len(SHORT.split())),
    ]
    c = (x == 17.19).astype(int)
    fit = surv.Weibull.fit
    return quietly(fit, x, c, tl=13.42, offset=True, lfp=True)


def test_the_share_near_the_data_changes_smoothly():
    # (from the scale and the shape it did not settle at one share in three,
    # and the bound was nan on one processor)
    searches = _short()._lr_extended()
    shares = np.linspace(0.38, 0.39, 11)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nlls = [searches._lr_share_near_the_data(p)[0] for p in shares]
    steps = 2 * np.diff(nlls)
    assert np.isfinite(nlls).all()
    assert np.abs(np.diff(steps)).max() < 1e-3
    assert steps.min() > 0.06 and steps.max() < 0.08


@pytest.mark.slow
@pytest.mark.parametrize(
    "ask, least, most",
    [
        # (0.6189 with the region cut off where the share's walk ended)
        (("cb", [17.19], 0.05), 0.6160, 0.6175),
        # The function's own search is kept as it was: with the share's
        # walk left out it lost its starts, and ended at 16.015 on one
        # processor, with no warning, where the region ends at 15.978
        (("quantile_cb", [0.3], 0.2), 15.970, 15.985),
        (("param_cb", "lfp_p", 0.05), 0.3835, 0.3839),
    ],
)
def test_a_function_goes_as_far_as_the_share(ask, least, most):
    model = _short()
    name, at, alpha_ci = ask
    bound = quietly(getattr(model, name), at, alpha_ci=alpha_ci, method="lr")
    side = 1 if name == "param_cb" else 0
    assert least < np.ravel(bound)[side] < most
