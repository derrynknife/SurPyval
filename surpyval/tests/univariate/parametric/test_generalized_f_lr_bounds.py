"""The GeneralizedF's likelihood-ratio bounds at the edges of its space.

At n = 200 from GeneralizedF(2, 0.5, 0.5, 1), about 30% censored, the
likelihood-ratio bounds on the parameters covered 0.90-0.93: every miss
was a side reported as not found (``nan``), where an independent profile
(Nelder-Mead from several starts) put the truth inside. Two causes:

- a fit at the generalised gamma edge (P near 0), where the likelihood is
  flat in log P: the profiles' searches, scaled by a Wald standard error
  of log P in the thousands and started from P near 0, stayed there;
- the limit as P runs to infinity (sigma to 0, Q to plus or minus
  infinity), the log time an asymmetric Laplace, which on some samples
  fits better than any member: the profiles running to it rose above the
  fit's likelihood, which the searches refuse, and stopped.

Each case below is one of those samples (the coverage study's data, as
``calibration/test_coverage_new_families.py`` draws them).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import norm

from surpyval import GeneralizedF
from surpyval.tests._helpers import quietly

TRUE = [2.0, 0.5, 0.5, 1.0]
CRIT = 3.841458820694124  # chi-squared(1) at 0.95


def _sample(seed, n=200, c_max=25.0):
    rng = np.random.default_rng(seed)
    true = GeneralizedF.from_params(TRUE)
    t = true.qf(rng.uniform(size=n))
    cens = rng.uniform(0, c_max, n)
    return np.minimum(t, cens), (cens < t).astype(int)


#: A fit "at the generalised gamma edge": P runs towards 0 along a
#: likelihood that falls by only about 1.5 * P there, so where the search
#: stops is the platform's (P = 4e-8 to 8e-8 on arm64 macOS, 5e-5 to 2e-4
#: on x86-64 Linux, a log-likelihood within 3e-4 of the edge's). Three
#: decades below the truth (P = 1) says the fit is at that edge.
_AT_THE_EDGE = 1e-3


def _fit(seed):
    x, c = _sample(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GeneralizedF.fit(x, c=c), x, c


def _ll(p, x, c):
    mu, sigma, Q, P = p
    if sigma <= 0 or P <= 0:
        return -np.inf
    with np.errstate(all="ignore"):
        v = np.sum(GeneralizedF.log_df(x[c == 0], mu, sigma, Q, P))
        v += np.sum(GeneralizedF.log_sf(x[c == 1], mu, sigma, Q, P))
    return v if np.isfinite(v) else -np.inf


def _profile_ll(x, c, idx, value, starts):
    """An independent profile: Nelder-Mead over the other parameters (log
    sigma and log P), from each start, the best kept."""
    free = [j for j in range(4) if j != idx]
    logs = {1, 3}

    def to_p(u):
        p = np.empty(4)
        p[idx] = value
        for k, j in enumerate(free):
            p[j] = np.exp(u[k]) if j in logs else u[k]
        return p

    best = -np.inf
    for s in starts:
        u0 = [np.log(s[j]) if j in logs else s[j] for j in free]
        res = minimize(
            lambda u: -_ll(to_p(u), x, c),
            u0,
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 8000},
        )
        best = max(best, -res.fun)
    return best


def _asymmetric_laplace_ll(mu, a, b, x, c, hr=1.0):
    """The log-likelihood of the limit as P runs to infinity, in closed
    form: ln x is asymmetric Laplace about mu, with the rate a below it
    and b above it; with a known hazard ratio ``hr`` the survival function
    is S**hr and the density hr f S**(hr - 1)."""
    y = np.log(x)
    below = y < mu
    log_f = (
        np.log(a * b / (a + b))
        + np.where(below, a * (y - mu), -b * (y - mu))
        - y
    )
    sf = np.where(
        below,
        1.0 - b / (a + b) * np.exp(a * (y - mu)),
        a / (a + b) * np.exp(-b * (y - mu)),
    )
    log_sf = np.log(sf)
    log_f = np.log(hr) + log_f + (hr - 1.0) * log_sf
    return np.sum(log_f[c == 0]) + np.sum(hr * log_sf[c == 1])


def test_the_ridge_tends_to_the_asymmetric_laplace():
    x, c = _sample(3185372835)
    mu, a, b = 2.0, 1.7, 2.5
    want = _asymmetric_laplace_ll(mu, a, b, x, c)
    for step in (1e-6, 1e-8, GeneralizedF._RIDGE_C):
        p = GeneralizedF._ridge_params(mu, a, b, step)
        assert p[1] < 1e-2 and p[3] > 1e4 and p[2] > 0  # b > a: Q > 0
        assert _ll(p, x, c) == pytest.approx(want, abs=1e-5)
    p = GeneralizedF._ridge_params(mu, a, b, GeneralizedF._RIDGE_C)
    assert _ll(p, x, c) == pytest.approx(want, abs=1e-8)


def test_a_limit_that_fits_better_than_the_fit_is_the_reference():
    # The fit stops at a local maximum (P = 1.8); the limit as P runs to
    # infinity is 0.285 higher in log-likelihood, found independently.
    model, x, c = _fit(3185372835)
    assert 1 < model.params[3] < 3
    limits = model._lr_searches()._lr_family_limits()
    nll_fit = -_ll(np.asarray(model.params), x, c)
    assert limits[(3, 1.0)] == pytest.approx(nll_fit - 0.2855, abs=2e-3)
    assert model._lr_searches()._lr_reference_nll() == limits[(3, 1.0)]
    # b > a there, so it is Q's upper side that runs to it
    assert limits[(2, 1.0)] == limits[(3, 1.0)] < limits[(2, -1.0)]


def test_sigma_runs_to_zero_on_the_way_to_a_better_limit():
    model, x, c = _fit(3185372835)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # was nan, with a warning
        lower, upper = model.param_cb("sigma", method="lr")
    assert lower == 0.0
    assert np.isfinite(upper) and upper > model.params[1]
    # the upper bound is where the independent profile reaches crit
    ref = -model._lr_searches()._lr_reference_nll()
    starts = [model.params, TRUE]
    dev = 2.0 * (ref - _profile_ll(x, c, 1, upper, starts))
    assert dev == pytest.approx(CRIT, abs=0.02)


def test_bound_found_from_the_generalised_gamma_edge():
    # The fit is at the generalised gamma edge (P = 4e-8); sigma's lower
    # bound was nan, its profile deviance overstated (4.67 for 2.99 at
    # sigma = 0.45) by searches that did not leave P near 0.
    model, x, c = _fit(388395554)
    assert model.params[3] < _AT_THE_EDGE
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        lower = model.param_cb("sigma", method="lr", bound="lower")[0]
    # one-sided at 95%: the chi-squared(1) value at 0.90
    crit = 2.705543454095404
    ref = -model._lr_searches()._lr_reference_nll()
    starts = [model.params, [*model.params[:3], 1.0], TRUE]
    dev = 2.0 * (ref - _profile_ll(x, c, 1, lower, starts))
    assert dev == pytest.approx(crit, abs=0.02)


def test_p_runs_to_infinity_where_the_limit_is_the_supremum():
    # A fit at the generalised gamma edge, where the limit at the other
    # end, P to infinity, is 0.36 higher in log-likelihood: P's interval
    # is the whole of its space (its upper bound was nan, and then a
    # crossing read in noise at 1.1e15).
    model, x, c = _fit(997154490)
    assert model.params[3] < _AT_THE_EDGE
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert list(model.param_cb("P", method="lr")) == [0.0, np.inf]


def _best_asymmetric_laplace_ll(x, c, starts, hr=1.0):
    """The best limit member, searched independently of the package: the
    closed-form log-likelihood above, Nelder-Mead over mu, log a, log b."""
    best = -np.inf
    with np.errstate(all="ignore"):
        for s in starts:
            res = minimize(
                lambda u: -_asymmetric_laplace_ll(
                    u[0], np.exp(u[1]), np.exp(u[2]), x, c, hr
                ),
                s,
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
            )
            if np.isfinite(res.fun):
                best = max(best, -res.fun)
    return best


def test_fit_warns_where_the_limit_as_p_runs_to_infinity_is_better():
    # The fit stops at a local maximum (P = 1.8), 0.29 below the limit in
    # log-likelihood (found here independently); it said nothing.
    x, c = _sample(3185372835)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GeneralizedF.fit(x, c=c)
    messages = [str(w.message) for w in caught]
    found = [m for m in messages if m.startswith("No finite maximum")]
    assert len(found) == 1, messages
    assert "asymmetric Laplace" in found[0]
    assert "method='lr'" in found[0]
    assert model.maximum == "no finite maximum"
    ll_fit = _ll(np.asarray(model.params), x, c)
    y = np.median(np.log(x))
    ll_limit = _best_asymmetric_laplace_ll(
        x, c, [[model.params[0], 0.0, 0.0], [y, 0.5, 1.0], [y, 1.0, 0.0]]
    )
    assert ll_limit - ll_fit == pytest.approx(0.2855, abs=2e-3)
    # the limit it names is that member
    assert "mu = 2.018" in found[0]
    assert "a = 1.696" in found[0] and "b = 2.482" in found[0]


def test_fit_does_not_warn_at_an_interior_maximum():
    # A sample whose fit (P = 2.0) is 1.16 above the limit's best member
    x, c = _sample(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GeneralizedF.fit(x, c=c)
    assert not [w for w in caught if "maximum" in str(w.message)]
    assert model.maximum == "not proven"
    y = np.median(np.log(x))
    ll_limit = _best_asymmetric_laplace_ll(
        x, c, [[model.params[0], 0.0, 0.0], [y, 0.5, 1.0], [y, 1.0, 0.0]]
    )
    assert _ll(np.asarray(model.params), x, c) - ll_limit > 1.0


def test_the_better_of_the_two_edges_is_the_one_named():
    # A fit at the generalised gamma edge (P = 8e-8) where the limit at
    # the other end, P to infinity, is 0.36 higher: that limit is the
    # supremum, so it is the one the warning names (it named the
    # generalised gamma, and advised fitting it).
    x, c = _sample(997154490)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GeneralizedF.fit(x, c=c)
    found = [
        str(w.message)
        for w in caught
        if str(w.message).startswith("No finite maximum")
    ]
    assert len(found) == 1 and "asymmetric Laplace" in found[0]
    assert model.params[3] < _AT_THE_EDGE
    y = np.median(np.log(x))
    ll_limit = _best_asymmetric_laplace_ll(
        x, c, [[model.params[0], 0.0, 0.0], [y, 0.5, 1.0], [y, 1.0, 0.0]]
    )
    ll_fit = _ll(np.asarray(model.params), x, c)
    assert ll_limit - ll_fit == pytest.approx(0.3605, abs=2e-3)


def test_the_limit_is_compared_under_a_known_hazard_ratio():
    # With hr = 3 the fit (-416.0151) is compared with the limit's best
    # member under the same hazard ratio, -415.3956 (found here
    # independently), not with the limit without it (-415.5519).
    x, c = _sample(3185372835)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = GeneralizedF.fit(x, c=c, hr=3)
    found = [
        str(w.message)
        for w in caught
        if str(w.message).startswith("No finite maximum")
    ]
    assert len(found) == 1 and "asymmetric Laplace" in found[0]
    y = np.median(np.log(x))
    ll_limit = _best_asymmetric_laplace_ll(
        x,
        c,
        [[model.params[0], 0.0, 0.0], [y, 0.5, 1.0], [y, 1.0, 0.0]],
        hr=3.0,
    )
    assert ll_limit == pytest.approx(-415.3956, abs=1e-3)
    named = float(found[0].split("log-likelihood ")[1].split(" ")[0])
    assert named == pytest.approx(ll_limit, abs=1e-6)
    assert -model.neg_ll() == pytest.approx(-416.0151, abs=1e-3)


def test_fit_best_sets_a_fit_below_the_limit_aside():
    # The GeneralizedF was chosen (AIC 839.67) though its fit is 0.29
    # below the limit; it is now set aside and the Gamma (840.09) chosen.
    from surpyval import fit_best

    x, c = _sample(3185372835)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, table = fit_best(x, c=c, return_table=True)
    assert model.dist.name == "Gamma"
    assert table.loc[0, "aic"] == pytest.approx(840.0911, abs=1e-3)
    row = table[table["model"] == "GeneralizedF"].iloc[0]
    assert row["status"] == "set aside"
    assert row["aic"] == pytest.approx(839.67, abs=1e-2)


def test_bootstrap_refits_skip_the_limit_check():
    # The check changes only the warning and ``maximum``, which a
    # bootstrap's refits do not use; they skip it (it costs more than the
    # fit), so the bounds are those of a refit without it.
    from surpyval.utils.no_maximum import estimates_only

    x, c = _sample(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with estimates_only():
            model = GeneralizedF.fit(x, c=c)
    assert model.maximum == "not proven"
    calls = []
    original = GeneralizedF._ridge_limits

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    try:
        GeneralizedF._ridge_limits = counting
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with estimates_only():
                GeneralizedF.fit(x, c=c)
        assert calls == []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            GeneralizedF.fit(x, c=c)
        assert calls == [1]
    finally:
        del GeneralizedF._ridge_limits


# -- a level that rejects the fit itself --------------------------------------


@pytest.fixture(scope="module")
def outside():
    """25 lives whose fit is 1.525 of deviance below the limit as P runs to
    infinity, so that a one-sided 80% bound (0.708) leaves it out."""
    rng = np.random.default_rng(5)
    x = np.round(np.exp(rng.laplace(1, 0.5, 25)), 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GeneralizedF.fit(x), x


def _least_sf_of_the_limit(x, at, crit):
    """The least ``sf(at)`` over the asymmetric Laplace laws of ``ln x``
    whose deviance from the best is at most ``crit``, written separately."""
    c, y = np.zeros(x.size), np.log(at)

    def nll(v):
        a, b = np.exp(v[1:])
        return -_asymmetric_laplace_ll(v[0], a, b, x, c)

    def sf(v):
        mu, (a, b) = v[0], np.exp(v[1:])
        if y < mu:
            return 1 - b / (a + b) * np.exp(a * (y - mu))
        return a / (a + b) * np.exp(-b * (y - mu))

    def best(f, mu, start, **constraints):
        with np.errstate(all="ignore"):
            return minimize(
                lambda v: f([mu, *v]), start, method="SLSQP", **constraints
            )

    # (the likelihood has a corner in mu at each life, where its best is)
    lives = [mu for mu in np.log(x) if 0.6 < mu < 1.3]
    tops = [best(nll, mu, [0.7, 0.7]) for mu in lives]
    floor = min(top.fun for top in tops) + crit / 2
    ends = [
        best(
            sf,
            mu,
            top.x,
            constraints={
                "type": "ineq",
                "fun": lambda v: floor - nll([mu, *v]),
            },
        ).fun
        for mu, top in zip(lives, tops)
        if top.fun < floor
    ]
    return min(ends)


def test_a_level_that_leaves_the_fit_out_is_searched_from_inside(outside):
    # The lower bound was 0.299756 and the upper 0.378041, the search having
    # started at the fit, outside the region. The upper is at an ordinary
    # member (a separate search of the region, over the ridge's coordinates)
    model, x = outside
    ask = dict(on="sf", alpha_ci=0.2, method="lr")
    with pytest.warns(RuntimeWarning, match="rejects the fit itself") as said:
        lower = float(model.cb(3.3912, bound="lower", **ask))
        upper = float(model.cb(3.3912, bound="upper", **ask))
    # (the search starts at the best of the limit's peaks: on other samples
    # the bound is reached from another)
    assert all("so it can be short" in str(w.message) for w in said[:1])
    crit = 0.7083263  # chi-squared(1) at 0.6
    limit = _least_sf_of_the_limit(x, 3.3912, crit)
    assert lower == pytest.approx(limit, rel=2e-5)
    # (and says that it is not confirmed: 0.04% short)
    assert upper == pytest.approx(0.422248, rel=1e-3)


def test_only_the_searches_from_inside_take_the_gradient(outside):
    # the bounds of a level that holds the fit are as they were to the bit
    searches = outside[0]._lr_searches()
    theta = np.array([0.9, 0.3, -0.6, 19.0])
    assert not searches._lr_gives_gradient()
    assert searches._lr_neg_ll_gradient(theta) is None
    inside = searches._lr_inside(0.7083263)
    assert inside._lr_gives_gradient()
    deviance = 2 * (
        inside._lr_neg_ll(np.asarray(inside.params))
        - searches._lr_reference_nll()
    )
    assert 0 <= deviance <= 0.7083263 / 2


@pytest.mark.parametrize(
    "theta",
    [
        (1.0, 0.5, 0.5, 1.0),
        (1.0, 0.5, 0.0, 1.0),
        (1.0, 0.5, -0.5, 1e-3),
        (0.9, 0.2, -0.6, 19.0),
        (0.9, 1e-3, -24.0, 4e5),
        (0.9, 1e-7, 30.0, 1e13),
    ],
)
def test_the_gradient_of_the_log_density(theta):
    # against differences of the log density at 50 digits
    mpmath = pytest.importorskip("mpmath")
    x = np.array([0.3, 2.0, 2.7, 9.0])
    got = GeneralizedF._log_df_gradient(x, *theta)
    with mpmath.workdps(50):
        for j in range(4):
            at = [mpmath.mpf(v) for v in theta]
            h = mpmath.mpf(10) ** -15 * (abs(at[j]) or 1)
            for i, value in enumerate(x):
                ends = []
                for sign in (1, -1):
                    moved = list(at)
                    moved[j] += sign * h
                    ends.append(
                        GeneralizedF._mp_log_df(mpmath.mpf(value), *moved)
                    )
                want = float((ends[0] - ends[1]) / (2 * h))
                size = max(abs(theta[j]), 1e-300) if j in (1, 3) else 1.0
                assert got[j, i] * size == pytest.approx(
                    want * size, rel=1e-9, abs=1e-9
                )


def test_no_gradient_where_a_life_is_censored():
    rng = np.random.default_rng(5)
    model = GeneralizedF.fit(rng.weibull(2, 15), c=[1] + [0] * 14)
    problem = model._lr_searches()._lr_problem()
    assert not problem.gives_gradient()
    assert problem.neg_ll_gradient(np.asarray(model.params)) is None


def test_a_side_past_its_budget_is_searched_from_the_fit(outside, monkeypatch):
    # counted in likelihoods and in steps of the quantile's solver, for each
    # side on its own: the next bound has all of its budget. (It was nan,
    # where the search from the fit finds a bound, if a short one.)
    model = outside[0]
    searches = model._lr_searches()._lr_of_functions()
    crit = 0.7083263008007940
    inside = searches._lr_inside(crit)
    ask = dict(alpha_ci=0.2, bound="lower", method="lr")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        monkeypatch.setattr(inside, "_budget", 300)
        sf = float(model.cb(3.0, on="sf", **ask))
        theirs = searches._cb_lr_at(3.0, "sf", crit, "lower")
        assert sf == float(np.ravel(theirs)[0])
        monkeypatch.undo()
        assert 0 < float(model.mean_cb(**ask)) < 5
    assert sum("rejects the fit itself" in str(w.message) for w in said) == 2


def test_a_region_past_its_budget_is_searched_from_the_fit(
    outside, monkeypatch
):
    monkeypatch.setattr(type(GeneralizedF), "_LR_INSIDE_BUDGET", 1000)
    crit = 0.5
    searches = outside[0]._lr_searches()
    assert searches._lr_inside(crit) is None
    assert searches._lr_asked(2 * norm.sf(crit**0.5), "two-sided") is searches


def test_a_limit_with_an_end_is_not_searched_from():
    # the limit's rate above mu runs off (a power law up to the longest
    # life): from inside, a bound on a quantile took 22 minutes. The search
    # from the fit finds nothing. The laws of the limit that the level
    # allows, searched on their own, reach 0.2728 (a deviance of 0.4548 by a
    # search written apart from it, for the critical value of 0.4549)
    rng = np.random.default_rng(0)
    x = np.round(np.exp(rng.laplace(1, 0.5, 15)), 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedF.fit(x)
    with pytest.warns(RuntimeWarning, match="rejects the fit itself"):
        bound = model.quantile_cb(
            0.1, alpha_ci=0.25, bound="lower", method="lr"
        )
    assert float(bound) == pytest.approx(0.2728, abs=1e-4)


@pytest.mark.slow
def test_a_bound_from_a_fit_on_its_way_to_the_generalised_gamma():
    """20 lives, 4 of them below a detection limit. The fit runs to P = 0. It
    was taken as far as P = 1e-12, 2e-5 more likely than at 2e-4, and the
    search from there ended at 0.0620, where the profile deviance is 3.55."""
    x = [2.85] * 4 + [3.13, 3.24, 3.31, 3.37, 3.63, 3.77, 4.23, 4.43, 4.54]
    x += [5.01, 5.23, 5.75, 5.91, 6.04, 6.66, 8.98]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedF.fit(x, c=[-1] * 4 + [0] * 16)
        lower, upper = model.cb([5.9295], on="sf", method="lr")[0]
    # (by a profile search of its own, both at 3.8415)
    assert lower == pytest.approx(0.05915, abs=2e-4)
    assert upper == pytest.approx(0.33149, abs=2e-4)


@pytest.mark.slow
def test_a_bound_from_a_fit_that_stopped_further_on_its_way():
    """The same lives, and the fit where it stops on processors without
    AVX-512: at P = 2.7e-8 and not at 2.3e-4. The lower end was 0.0620."""
    x = [2.85] * 4 + [3.13, 3.24, 3.31, 3.37, 3.63, 3.77, 4.23, 4.43, 4.54]
    x += [5.01, 5.23, 5.75, 5.91, 6.04, 6.66, 8.98]
    params = [1.44295096, 0.399747809, 0.306152604, 2.67422105e-8]
    model = _at_the_edge(x, [-1] * 4 + [0] * 16, params)
    found = quietly(model.cb, [5.9295], on="sf", method="lr")
    np.testing.assert_allclose(found[0], (0.05915, 0.33149), atol=2e-4)


#: Small samples whose fit runs to P = 0: the times, their codes, where the
#: fit ended, the time asked, and the ends of its survival by a profile search
#: of its own (each at a deviance of 3.8415)
AT_THE_EDGE = {
    "11 lives, 2 below a detection limit": (
        [14.42, 20.73, 13.04, 11.22, 7.68, 28.23]
        + [8.92, 20.75, 33.11, 22.27, 7.68],
        [0, 0, 0, 0, -1, 0, 0, 0, 0, 0, -1],
        [3.49983069, 1.39937325e-3, 680.316238, 8.945e-174],
        25.25,
        (0.05302, 0.40805),
    ),
    "13 lives, 1 still running": (
        [4.78, 3.15, 1.45, 3.12, 4.58, 4.74, 3.93]
        + [4.62, 7.03, 5.35, 3.85, 4.71, 6.07],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [1.64037214, 0.259184859, 1.25788303, 1.038e-16],
        5.494,
        (0.04872, 0.52279),
    ),
}


def _at_the_edge(x, c, params):
    """The fit, at the place where the search ended on one machine: it is
    level in P there, so how far P falls is up to the rounding."""
    model = quietly(GeneralizedF.fit, x, c=c)
    model.params = np.array(params)
    model._neg_ll = float(
        GeneralizedF._neg_ll_func(model.surv_data, *params, 0.0, 0.0, 1.0)
    )
    return model


@pytest.mark.parametrize("case", AT_THE_EDGE)
@pytest.mark.parametrize("inside", [{}, {3: 1e9}], ids=["none", "less likely"])
def test_a_functions_searches_start_where_p_is_told_from_0(
    monkeypatch, case, inside
):
    """P is searched as its distance from a point below 0. With that point
    46,350 or 1.6 away a P of 1e-11 or 1e-16 rounded to 0, where there is no
    likelihood, so that no search from the fit took a step. (Where the fit is
    less likely further in, or no such P is named.)"""
    monkeypatch.setattr(type(GeneralizedF), "_LR_INSIDE_THE_EDGE", inside)
    x, c, params, *_ = AT_THE_EDGE[case]
    searches = _at_the_edge(x, c, params)._lr_searches()
    coord = searches._lr_coords()[0][3]
    assert coord.from_u(coord.to_u(params[3])) == 0.0
    start = searches._lr_of_functions()
    assert start.params.tolist() == [*params[:3], 1e-8]
    at = start._lr_coords()[0][3]
    assert at.from_u(at.to_u(1e-8)) == pytest.approx(1e-8, rel=0.01)
    assert start._lr_neg_ll(start.params) == pytest.approx(
        searches._lr_neg_ll(searches.params), abs=1e-7
    )
    # A parameter's bound is still walked to from the fit
    assert searches.params.tolist() == params


@pytest.mark.slow
@pytest.mark.parametrize("case", AT_THE_EDGE)
def test_a_bound_from_a_fit_at_the_edge_of_p(case):
    """It was nan, with a warning that every search had failed."""
    x, c, params, at, ends = AT_THE_EDGE[case]
    model = _at_the_edge(x, c, params)
    found = quietly(model.cb, [at], on="sf", method="lr")
    np.testing.assert_allclose(found[0], ends, rtol=1e-3)


@pytest.mark.parametrize(
    "P, start",
    [(6.33164695e-10, 1e-3), (2e-6, 1e-3), (2e-3, 2e-3), (0.3, 0.3)],
)
def test_searches_start_further_in_than_a_p_beside_0(P, start):
    """The first is where the fit ended. How near 0 that is is up to the
    rounding, and searches from beside it can end short."""
    x = [6.93, 12.19, 1.9, 1.73, 2.41, 2.8, 4.83, 1.09, 10.72, 11.64]
    x += [5.33, 0.45, 5.67, 2.59, 2.55, 1.64, 2.86, 1.73]
    params = [1.23592639, 0.839383256, 0.214385693, P]
    searches = _at_the_edge(x, [0] * 18, params)._lr_searches()
    found = searches._lr_of_functions()
    assert (found is searches) == (start == P)
    assert found.params.tolist() == [*params[:3], start]
    # A parameter's bound is still walked to from the fit
    assert searches.params.tolist() == params


def test_the_functions_without_a_trace_are_those_with_one():
    """Where no gradient is asked for, numpy itself is called, each tail is
    worked out only at its own rows, and the shapes are kept from one
    function to the next: to the last bit as under autograd."""
    from autograd import make_vjp

    rng = np.random.default_rng(3)
    x = np.array([0.0, 1e-3, 0.4, 1.0, 2.5, 7.0, 40.0, 1e6, np.inf])
    for _ in range(60):
        theta = np.array(
            [
                rng.normal(1, 1),
                10 ** rng.uniform(-3, 1),
                rng.normal() * 10 ** rng.uniform(-3, 3),
                10 ** rng.uniform(-13, 5),
            ]
        )
        for name in ("log_sf", "log_ff", "log_df"):
            f = getattr(GeneralizedF, name)
            with np.errstate(all="ignore"):
                traced = make_vjp(lambda v: f(x, *v))(theta)[1]
                np.testing.assert_array_equal(f(x, *theta), traced)


def test_the_shapes_kept_are_those_of_the_values_asked_for():
    """The shapes are kept by value: another ``P`` at the same ``Q``, another
    ``Q`` at the same ``P``, and an array changed in place each get their
    own, which are those of the same call with the shapes given as arrays
    of one row (never kept)."""
    x = np.array([0.5, 1.0, 3.0])

    def fresh(Q, P):
        return GeneralizedF.log_sf(x, 0.0, 1.0, np.array([Q]), np.array([P]))

    for Q, P in [(1.0, 0.5), (1.0, 2.0), (2.0, 2.0), (2.0, 0.5), (1.0, 0.5)]:
        for kind in (float, np.float64):
            found = GeneralizedF.log_sf(x, 0.0, 1.0, kind(Q), kind(P))
            np.testing.assert_array_equal(found, fresh(Q, P))
    Q, P = np.array(1.0), np.array(0.5)
    for changed, value in ((Q, 2.0), (P, 3.0), (Q, 1.0)):
        GeneralizedF.log_sf(x, 0.0, 1.0, Q, P)
        changed[...] = value
        found = GeneralizedF.log_sf(x, 0.0, 1.0, Q, P)
        np.testing.assert_array_equal(found, fresh(float(Q), float(P)))
