"""ExpoWeibull likelihood-ratio bounds that end next to a limit of the
family (#2084), and its mean there (#2047).

As ``mu`` grows, or as ``beta`` grows with ``mu`` falling, the family tends
to a simpler model (a Frechet, a power law). Members next to the limit can
fit better than it and reach a little further: three bounds were 0.1% to
0.2% short, in silence. The bound on the limit goes on to them now. And the
mean was infinite there, where it is an overflow times an underflow.

The ends are worked out here from a likelihood of their own, over the two
ridges' coordinates.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit
from surpyval.univariate.parametric._likelihood_ratio import (
    ParametricSearches,
)

ISSUE = {
    # 31 failures among 45 units: the end is next to the Frechet
    "quantile": dict(
        x=[26.941, 7.006, 8.245, 9.691, 3.799, 5.37, 10.571, 8.055, 6.731]
        + [15.728, 3.713, 6.505, 14.024, 23.876, 5.187, 2.505, 4.881, 5.686]
        + [6.093, 6.511, 22.958, 4.842, 6.624, 3.127, 21.124, 7.485, 6.277]
        + [6.978, 5.828, 3.288, 17.684, 14.113, 10.359, 7.496, 17.378, 7.161]
        + [8.411, 6.418, 3.0, 20.668, 12.353, 16.114, 5.785, 20.778, 5.964],
        c=[1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0]
        + [0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0]
        + [0],
    ),
    # 15 failures: next to the Frechet
    "sf": dict(
        x=[1.72, 3.16, 8.68, 2.37, 5.02, 4.68, 2.37, 9.45, 1.65, 7.72, 16.73]
        + [3.08, 6.61, 8.24, 21.82],
        c=[0] * 15,
    ),
    # 16 failures among 20 units: next to the power law
    "late quantile": dict(
        x=[2.44, 2.45, 3.16, 3.37, 3.43, 3.82, 4.4, 4.42, 4.45, 5.54, 5.82]
        + [6.38, 7.16, 7.99, 8.1, 8.29, 9.34, 9.39, 9.56, 9.69],
        c=[0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    ),
}
#: What is asked, its level, the limit's place in ``_lr_limit_fits``, the
#: end that 0.35 gave, and the region's
ENDS = {
    "quantile": (0.6, 0.05, 1, 8.97492, 8.961968),
    "sf": (3.109, 0.2, 1, 0.588551, 0.5878726),
    "late quantile": (0.99, 0.05, 0, 9.65776, 9.635671),
}


def _log_parts(x, log_alpha, beta, log_mu):
    """``log F``, and the log density less ``log(1 / x)``."""
    t = np.exp(beta * (np.log(x) - log_alpha))
    log_g = np.where(t > 0.7, np.log1p(-np.exp(-t)), np.log(-np.expm1(-t)))
    # log(-log g), which is -t once e^-t is below double precision
    far = np.where(t > 40, -t, np.log(np.where(t > 40, 1.0, -log_g)))
    log_f = -np.exp(log_mu + far)
    ratio = np.log(-np.expm1(-t) / t)
    return log_f, np.log(beta) + log_mu + log_f - ratio - t


def _neg_ll(theta, x, c):
    log_f, density = _log_parts(x, *theta)
    each = np.where(c == 0, density - np.log(x), np.log(-np.expm1(log_f)))
    return -each.sum()


def _by_frechet(v):
    """``log(alpha), beta, log(mu)`` from the Frechet's location and log
    scale, and ``log(log(mu))``."""
    log_mu = np.exp(v[2])
    beta = 1 / (np.exp(v[1]) * log_mu)
    return v[0] - v[2] / beta, beta, log_mu


def _by_power_law(end):
    def theta(v):
        beta = np.exp(v[0] - v[2])
        return np.log(end) + v[1] / beta, beta, v[2]

    return theta


def _quantile(p, log_alpha, beta, log_mu):
    r = -np.log(p) * np.exp(-log_mu)
    return log_alpha + np.log(-np.log(-np.expm1(-r))) / beta


def _reference(name, neg_ll):
    """The lower end over the region about a best fit of ``neg_ll``."""
    x, c = (np.array(ISSUE[name][k], dtype=float) for k in "xc")
    at, alpha_ci, limit, _, _ = ENDS[name]
    if limit == 1:
        theta, start = _by_frechet, [np.log(x).mean() - 0.3, -0.4, 3.0]
    else:
        theta, start = _by_power_law(x.max()), [0.6, 0.5, -4.0]

    def value(v):
        if name == "sf":
            log_f, _ = _log_parts(at, *theta(v))
            return np.log(-np.expm1(log_f)) - log_f
        return _quantile(at, *theta(v))

    most = neg_ll + chi2.ppf(1 - alpha_ci, 1) / 2
    with np.errstate(all="ignore"):
        best = minimize(
            value,
            start,
            method="SLSQP",
            constraints=[
                {
                    "type": "ineq",
                    "fun": lambda v: most - _neg_ll(theta(v), x, c),
                }
            ],
            options={"ftol": 1e-13, "maxiter": 300},
        )
        assert _neg_ll(theta(best.x), x, c) <= most + 1e-9
    v = value(best.x)
    return 1 / (1 + np.exp(-v)) if name == "sf" else np.exp(v)


@pytest.fixture(scope="module", params=list(ISSUE))
def fitted(request):
    data = ISSUE[request.param]
    return request.param, sp.ExpoWeibull.fit(data["x"], c=data["c"])


def test_the_limits_bound_goes_on_to_the_members_next_to_it(fitted):
    name, model = fitted
    at, alpha_ci, place, was, reaches = ENDS[name]
    assert _reference(name, model.neg_ll()) == pytest.approx(reaches, rel=1e-6)
    searches = model._lr_searches()
    limit = searches._lr_limit_fits()[place].model._lr_searches()
    left = chi2.ppf(1 - alpha_ci, 1) - 2 * (
        limit._lr_reference_nll() - searches._lr_reference_nll()
    )
    if name == "sf":
        found = limit._cb_lr_at([at], "sf", left, "lower")
        assert limit._cb_lr_at([at], "ff", left, "upper") == pytest.approx(
            1 - found, rel=1e-12
        )
    else:
        fns = limit.model._lr_plain_fns("qf", [at])
        found = limit._summary_cb_lr_at(fns, left, "lower", "qf")
    assert found[0] == pytest.approx(reaches, rel=1e-6)
    assert found[0] < was * (1 - 1e-3)


@pytest.mark.slow
def test_the_bounds_of_the_issue_reach_the_regions_end(fitted):
    name, model = fitted
    at, alpha_ci, _, _, reaches = ENDS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if name == "sf":
            got = model.cb(at, on="sf", alpha_ci=alpha_ci, method="lr")
        else:
            got = model.quantile_cb(at, alpha_ci=alpha_ci, method="lr")
    assert np.ravel(got)[0] == pytest.approx(reaches, rel=1e-6)


def test_the_mean_next_to_the_frechet_is_finite():
    # E[T^(1 / beta)] is above 1.8e308 and alpha is 2.2e-308. The numbers
    # are 40-digit quadratures.
    at = 2.2250738585072626e-308, 0.007590749473495692, 2.0244535410287947e95
    assert sp.ExpoWeibull.mean(*at) == pytest.approx(
        13.5542175079718, rel=1e-12
    )
    assert sp.ExpoWeibull.moment(2, *at) == pytest.approx(
        99308.0216743733, rel=1e-12
    )
    # and elementwise beside ordinary ones, which are as they were
    both = sp.ExpoWeibull.moment(
        1, *(np.array([v, w]) for v, w in zip(at, (3, 4, 1.2)))
    )
    np.testing.assert_allclose(
        both, [13.5542175079718, 2.8422622081888917], 1e-12
    )


@pytest.mark.slow
def test_the_upper_bound_on_the_mean_is_finite_where_the_regions_is():
    # #2047: infinite. The region's largest mean is at the Frechet limit
    model = fresh_conformance_fit("ExpoWeibull")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        upper = model.mean_cb(alpha_ci=0.01, method="lr")[1]
    assert upper == pytest.approx(42.01498, rel=1e-6)


def test_a_bound_on_conditional_survival_asks_the_limits_too():
    # It raised AttributeError: the limits' searches answered for the
    # functions of a time, and not for those of a window
    model = fresh_conformance_fit("ExpoWeibull")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (from time 0 it is the survival function)
        window = model.cs_cb([5.0], 0.0, method="lr")
        sf = model.cb([5.0], on="sf", method="lr")
        later = np.ravel(model.cs_cb([3.0], 2.0, method="lr"))
    np.testing.assert_allclose(np.ravel(window), np.ravel(sf), rtol=1e-6)
    # what 0.34 gave
    np.testing.assert_allclose(later, [0.6734084, 0.94428303], rtol=1e-6)


def test_what_stands_in_for_a_limit_answers_all_that_the_limit_does():
    # The searches and the model that a bound asks of a limit are not the
    # limit's own: each must have all that those have, and each kind of
    # function comes with the member's
    model = fresh_conformance_fit("ExpoWeibull")
    asked = {
        "_lr_plain_fns": ("qf", [0.1, 0.5]),
        "_cs_plain_fns": (np.array([3.0, 6.0]), np.array([2.0, 2.0])),
    }
    kinds = {name for name in dir(type(model)) if name.endswith("_plain_fns")}
    assert kinds == set(asked), "say here how the new kind is asked for"
    member = np.asarray(model.params)
    fits = model._lr_searches()._lr_limit_fits()
    assert len(fits) == 2
    for fit in fits:
        stand_in = fit.model._lr_searches()
        for own, instead in (
            (ParametricSearches(fit.model), stand_in),
            (fit.model, stand_in.model),
        ):
            names = [n for n in dir(own) if not n.startswith("__")]
            has = [n for n in names if _answers(own, n)]
            assert len(has) > 50
            assert [n for n in has if not _answers(instead, n)] == []
        for name, args in asked.items():
            pairs = getattr(stand_in.model, name)(*args)
            assert len(pairs) == 2
            for (of_limit, of_member), own in zip(
                pairs, getattr(model, name)(*args)
            ):
                assert np.isfinite(of_limit(np.asarray(fit.model.params)))
                assert of_member(member) == own(member)


def _answers(of, name):
    try:
        getattr(of, name)
    except Exception:
        return False
    return True
