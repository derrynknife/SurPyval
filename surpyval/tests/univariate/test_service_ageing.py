"""A life that ages faster the longer since its last service
(``ServiceAgeing``): its likelihood against one worked out by brute force
(the rate integrated numerically, scipy's distributions), its fits against
a separate search, ``Weibull`` and ``WeibullAFT`` where it comes down to
them, its predictions against numerical integrals, and a known truth
recovered from simulated items (seeds chosen before any result was
seen)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, optimize, stats

import surpyval as sp
from surpyval.univariate._service_data import ServiceData, log_lik

FITTERS = {
    "Weibull": sp.WeibullServiceAgeing,
    "LogNormal": sp.LogNormalServiceAgeing,
    "LogLogistic": sp.LogLogisticServiceAgeing,
    "Gamma": sp.GammaServiceAgeing,
    "Exponential": sp.ExponentialServiceAgeing,
}
#: Each distribution's parameters, for lives of about 20, and scipy's own.
THETA = {
    "Weibull": [20.0, 3.0],
    "LogNormal": [2.9, 0.4],
    "LogLogistic": [18.0, 4.0],
    "Gamma": [5.0, 0.25],
    "Exponential": [0.05],
}
SCIPY = {
    "Weibull": lambda a, b: stats.weibull_min(b, scale=a),
    "LogNormal": lambda m, s: stats.lognorm(s, scale=np.exp(m)),
    "LogLogistic": lambda a, b: stats.fisk(b, scale=a),
    "Gamma": lambda a, b: stats.gamma(a, scale=1 / b),
    "Exponential": lambda r: stats.expon(scale=1 / r),
}
RATES = {
    "exponential": ([0.2], lambda s, b: np.exp(b * s)),
    "power": ([4.0, 1.7], lambda s, th, p: 1 + (s / th) ** p),
}


def brute_age(t, services, rate, par):
    """The effective age at ``t``: the rate integrated numerically from
    service to service."""
    edges = [0.0, *[s for s in services if s < t], t]
    return sum(
        integrate.quad(rate, 0, b - a, args=tuple(par), epsabs=0, limit=200)[0]
        for a, b in zip(edges, edges[1:])
    )


def brute_log_lik(name, theta, shape, par, rows):
    """The log-likelihood of ``rows`` (x, services, c, n, tl), each term
    from its definition."""
    life, rate = SCIPY[name](*theta), RATES[shape][1]
    total = 0.0
    for x, services, c, n, tl in rows:
        lo, hi = x if np.ndim(x) else (x, x)
        v = brute_age(hi, services, rate, par)
        if c == 0:
            last = max([0.0, *[s for s in services if s < hi]])
            term = life.logpdf(v) + np.log(rate(hi - last, *par))
        elif c == 1:
            term = life.logsf(v)
        elif c == -1:
            term = life.logcdf(v)
        else:
            low = brute_age(lo, services, rate, par) if lo else 0.0
            term = np.log(life.sf(low) - life.sf(v))
        if tl:
            term -= life.logsf(brute_age(tl, services, rate, par))
        total += n * term
    return total


#: One of each kind of row.
ROWS = [
    (12.0, [3.0, 9.0], 0, 1, 0.0),
    (7.5, [], 0, 2, 0.0),
    (15.0, [5.0, 10.0], 0, 1, 6.0),
    (20.0, [4.0, 8.0, 12.0, 16.0], 1, 3, 0.0),
    (9.0, [2.0], 1, 1, 4.0),
    (6.0, [5.0], -1, 1, 0.0),
    ((8.0, 14.0), [6.0, 11.0], 2, 2, 0.0),
    ((0.0, 5.0), [2.0], 2, 1, 0.0),
    ((9.0, 13.0), [], 2, 1, 7.0),
]


def as_arguments(rows):
    x = np.array([r[0] if np.ndim(r[0]) else (r[0], r[0]) for r in rows])
    return dict(
        x=x,
        services=[r[1] for r in rows],
        c=[r[2] for r in rows],
        n=[r[3] for r in rows],
        tl=[r[4] for r in rows],
    )


def vases(n_each=10, every=(1, 2, 3, 5), seed=1, params=(20, 4, 0.3)):
    """Vases of flowers whose water is changed at different intervals."""
    true = sp.WeibullServiceAgeing.from_params(list(params))
    every = np.repeat(every, n_each).astype(float)
    days = true.random(every.size, every, random_state=seed)
    return days, [np.arange(e, d, e) for e, d in zip(every, days)]


# -- the likelihood --
@pytest.mark.parametrize("shape", list(RATES))
@pytest.mark.parametrize("name", list(FITTERS))
def test_the_likelihood_is_the_brute_force_one(name, shape):
    theta, par = THETA[name], RATES[shape][0]
    model = FITTERS[name].from_params([*theta, *par], rate=shape)
    d = ServiceData(**as_arguments(ROWS))
    ref = d.ref
    core = (
        (par[0],)
        if shape == "exponential"
        else ((ref / par[0]) ** par[1], par[1])
    )
    ours = float(log_lik(model.dist, d, theta, shape, core))
    assert ours == pytest.approx(
        brute_log_lik(name, theta, shape, par, ROWS), abs=1e-8
    )


def test_a_failure_carries_the_rate_at_that_moment():
    # The density in time is the slope of the failure probability, just
    # before a service (r high) and just after it (r = 1).
    model = sp.WeibullServiceAgeing.from_params([20, 3, 0.2])
    life = model.with_services([5.0, 9.0])
    for t in (4.999, 5.001, 7.0, 8.999, 12.0):
        h = 1e-5
        slope = (life.ff(t + h) - life.ff(t - h)) / (2 * h)
        assert life.df(t) == pytest.approx(slope, rel=1e-6)
    v = life.effective_age(9.0)
    # at the service itself, the rate just before it
    assert life.df(9.0) == pytest.approx(model.df(v) * np.exp(0.2 * 4.0))
    assert life.hf(9.0) == pytest.approx(life.df(9.0) / life.sf(9.0))


@pytest.mark.parametrize(
    "shape, fixed",
    [
        ("exponential", None),
        ("power", {"p": 1.0}),
        ("power", None),
    ],
)
@pytest.mark.parametrize("name", ["Weibull", "LogNormal", "Gamma"])
def test_the_fit_is_the_best_of_a_separate_search(name, shape, fixed):
    days, changes = vases()
    still = days > 14
    x = np.minimum(days, 14.0)
    rows = [
        (t, [s for s in w if s < t], int(c), 1, 0.0)
        for t, w, c in zip(x, changes, still)
    ]
    model = FITTERS[name].fit(
        x, [r[1] for r in rows], still.astype(int), rate=shape, fixed=fixed
    )
    free = [
        j
        for j, q in enumerate(model.parameter_names)
        if q not in (fixed or {})
    ]
    k = len(THETA[name])
    log_scale = np.array([q not in ("b", "mu") for q in model.parameter_names])

    def cost(u):
        phi = model.params.copy()
        phi[free] = u
        phi = np.where(log_scale, np.exp(phi), phi)
        if fixed:
            phi[-1] = fixed["p"]
        with np.errstate(all="ignore"):
            out = -quick_log_lik(name, phi[:k], shape, phi[k:], rows)
        return out if np.isfinite(out) else 1e10

    start = np.where(log_scale, np.log(np.abs(model.params)), model.params)
    start = start[free] + 0.1
    res = optimize.minimize(
        cost,
        start,
        method="Nelder-Mead",
        options=dict(xatol=1e-9, fatol=1e-11, maxiter=20000, maxfev=20000),
    )
    assert model.log_likelihood == pytest.approx(-res.fun, abs=1e-6)
    assert model.maximum in ("verified", "not proven", "local maximum")
    found = np.where(log_scale[free], np.exp(res.x), res.x)
    np.testing.assert_allclose(model.params[free], found, rtol=2e-3)


def quick_log_lik(name, theta, shape, par, rows):
    """``brute_log_lik`` with the rate integrated by a formula of its
    own (rows that failed or are still running, seen from new)."""

    def aged(g):
        if shape == "exponential":
            b = par[0]
            return g if b == 0 else (np.exp(b * g) - 1) / b
        return g + (g / par[0]) ** par[1] * g / (par[1] + 1)

    life = SCIPY[name](*theta)
    gaps = [np.diff([0.0, *services, x]) for x, services, *_ in rows]
    v = np.array([np.sum(aged(g)) for g in gaps])
    last = np.array([g[-1] for g in gaps])
    if shape == "exponential":
        log_rate = par[0] * last
    else:
        log_rate = np.log(1 + (last / par[0]) ** par[1])
    failed = np.array([row[2] for row in rows]) == 0
    return np.sum(np.where(failed, life.logpdf(v) + log_rate, life.logsf(v)))


# -- where it comes down to other models --
@pytest.mark.parametrize("name", list(FITTERS))
def test_with_no_effect_it_is_the_distributions_own_fit(name):
    days, changes = vases()
    model = FITTERS[name].fit(days, changes, fixed={"b": 0})
    own = getattr(sp, name).fit(days)
    np.testing.assert_allclose(model.dist_params, own.params, rtol=1e-6)
    assert model.log_likelihood == pytest.approx(own.log_likelihood, abs=1e-8)
    assert model.aic() == pytest.approx(own.aic(), abs=1e-8)
    t = np.array([3.0, 10.0, 25.0])
    np.testing.assert_allclose(model.sf_at_interval(t, 2), own.sf(t), 1e-6)


def test_an_accelerated_life_cut_into_steps_comes_to_it():
    """``WeibullAFT`` with the time since a change of water as a covariate
    that is constant over each of ``m`` steps between changes: its rate at a
    failure is its last step's, not the one at that moment, so it is off by
    order ``1 / m``, and twice the finer less the coarser comes to the exact
    fit."""
    days, changes = vases()
    model = sp.WeibullServiceAgeing.fit(days, changes)

    def stepped(m):
        i, x, z = [], [], []
        for j, (t, w) in enumerate(zip(days, changes)):
            edges = np.concatenate([[0.0], w, [t]])
            for a, b in zip(edges, edges[1:]):
                cut = np.linspace(a, b, m + 1)
                i += [j] * m
                x += list(cut[:-1])
                z += list((cut[1:] + cut[:-1]) / 2 - a)
            i.append(j)
            x.append(t)
            z.append(0.0)
        fit = sp.WeibullAFT.fit_tvc_timeline(
            i, x, np.array(z)[:, None], np.zeros(len(i), int)
        )
        return np.append(fit.params, fit.log_likelihood)

    exact = np.append(model.params, model.log_likelihood)
    coarse, fine = stepped(16), stepped(32)
    off = np.abs(fine - exact)
    # halving the steps halves what it is off by, in b and the likelihood
    np.testing.assert_allclose(
        (np.abs(coarse - exact) / off)[[2, 3]], 2.0, rtol=0.05
    )
    np.testing.assert_allclose(2 * fine - coarse, exact, rtol=2e-3)


def test_one_interval_all_through_is_an_accelerated_life_but_for_a_factor():
    """Items that end just as a service is due have aged at their average
    rate all along: the survival is ``WeibullAFT``'s with that average as
    the acceleration, and only the density differs, by the rate at the
    failure over the average."""
    every, k = np.array([1.0, 2.0, 4.0, 1.0, 2.0]), np.array([9, 6, 3, 15, 4])
    average = np.expm1(0.25 * every) / (0.25 * every)
    x, Z = k * every, np.log(average)[:, None]
    aft = sp.WeibullAFT.fit(x, Z, fixed={"coef_0": 1.0})
    model = sp.WeibullServiceAgeing.from_params([*aft.params[:2], 0.25])
    np.testing.assert_allclose(
        model.sf_at_interval(x, every), aft.sf(x, Z), rtol=1e-12
    )
    ours = [model.at_interval(e).df(t) for e, t in zip(every, x)]
    np.testing.assert_allclose(
        ours, aft.df(x, Z) * np.exp(0.25 * every) / average, rtol=1e-12
    )


# -- predictions --
@pytest.mark.parametrize(
    "rate, par",
    [
        ("exponential", [0.15]),
        ("exponential", [-0.1]),
        ("power", [6.0, 1.5]),
        ("power", [6.0, 0.4]),
    ],
)
@pytest.mark.parametrize("name", list(FITTERS))
def test_a_mean_is_the_area_under_the_survival(name, rate, par):
    model = FITTERS[name].from_params([*THETA[name], *par], rate=rate)
    for interval in (0.05, 3.0, 40.0):
        life = model.at_interval(interval)
        top = float(life.qf(1 - 1e-9))
        n = 400_001
        # the trapezium rule on a grid that has every service on it
        steps = max(int(np.ceil(top / interval)), 1)
        per = max(n // steps, 2)
        t = np.linspace(0, steps * interval, steps * per + 1)
        area = integrate.trapezoid(life.sf(t), t)
        assert life.mean() == pytest.approx(area, rel=2e-5)
        assert life.mean(tau=11.3) == pytest.approx(
            integrate.quad(
                life.sf,
                0,
                11.3,
                limit=2000,
                epsrel=1e-7,
                points=np.arange(interval, 11.3, interval)[:900],
            )[0],
            rel=1e-6,
        )


def test_the_mean_of_items_never_serviced():
    for par, rate in (([0.15], "exponential"), ([6.0, 1.5], "power")):
        model = sp.WeibullServiceAgeing.from_params([20, 3, *par], rate=rate)
        life = model.at_interval(np.inf)
        area = integrate.quad(life.sf, 0, life.qf(1 - 1e-14), epsrel=1e-10)[0]
        assert life.mean() == pytest.approx(area, rel=1e-8)
        # services at given ages, none after the last
        some = model.with_services([2.0, 5.0, 6.0])
        area = integrate.quad(
            some.sf,
            0,
            some.qf(1 - 1e-14),
            points=[2, 5, 6],
            epsrel=1e-10,
            limit=500,
        )[0]
        assert some.mean() == pytest.approx(area, rel=1e-8)
    # An item that ages ever slower stops short of some lives.
    slow = sp.WeibullServiceAgeing.from_params([20, 3, -0.1])
    life = slow.at_interval(np.inf)
    assert life.sf(np.inf) == pytest.approx(slow.sf(10.0))
    assert life.mean() == np.inf and life.qf(0.9) == np.inf
    assert np.isfinite(life.qf(0.05))
    # A LogLogistic with a heavy tail has a mean where servicing thins it.
    heavy = sp.LogLogisticServiceAgeing.from_params([20, 0.8, 5, 1], "power")
    assert heavy.at_interval(3).mean() == np.inf
    assert np.isfinite(heavy.at_interval(np.inf).mean())


@pytest.mark.parametrize(
    "rate, par",
    [
        ("exponential", [0.3]),
        ("exponential", [-0.2]),
        ("exponential", [0.0]),
        ("power", [3.0, 2.0]),
        ("power", [np.inf, 1.0]),
    ],
)
def test_the_functions_of_a_serviced_life_agree(rate, par):
    model = sp.WeibullServiceAgeing.from_params([20, 3, *par], rate=rate)
    p = np.array([0.001, 0.1, 0.37, 0.5, 0.9, 0.999])
    for life in (model.at_interval(2.5), model.with_services([1, 7, 7.5])):
        t = life.qf(p)
        keep = np.isfinite(t)
        assert keep[:2].all()
        np.testing.assert_allclose(life.ff(t[keep]), p[keep], rtol=1e-9)
        np.testing.assert_allclose(life.sf(t) + life.ff(t), 1.0, rtol=1e-12)
        np.testing.assert_allclose(life.Hf(t), -np.log(life.sf(t)), rtol=1e-9)
        np.testing.assert_allclose(
            life.hf(t[keep]), life.df(t[keep]) / life.sf(t[keep])
        )
    np.testing.assert_allclose(
        model.at_interval(2.5).sf([-1, 0, np.nan, np.inf]), [1, 1, np.nan, 0]
    )
    regular = model.with_services(np.arange(1, 200) * 2.5)
    t = np.array([0.4, 2.5, 5.0, 12.3])
    np.testing.assert_allclose(regular.sf(t), model.sf_at_interval(t, 2.5))


def test_a_shorter_interval_and_what_it_is_worth():
    model = sp.WeibullServiceAgeing.from_params([20, 4, 0.3])
    lives = model.mean_at_interval([0.5, 1, 3, 6, np.inf])
    assert (np.diff(lives) < 0).all()
    assert lives[0] < model.mean()  # serviced without a pause
    assert model.interval_effect(1, than=5) == pytest.approx(
        model.at_interval(1).mean() / model.at_interval(5).mean()
    )
    np.testing.assert_allclose(
        model.interval_effect([1, 5], than=5, p=0.1),
        model.qf_at_interval(0.1, [1, 5]) / model.qf_at_interval(0.1, 5),
    )


def test_draws_follow_the_life():
    model = sp.WeibullServiceAgeing.from_params([20, 4, 0.3])
    life = model.at_interval(3)
    x = life.random(4000, random_state=20260101)
    assert stats.kstest(x, life.ff).pvalue > 0.01
    one_each = model.random(3, [1, 3, np.inf], random_state=5)
    u = np.array(
        [model.at_interval(e).ff(t) for e, t in zip([1, 3, np.inf], one_each)]
    )
    np.testing.assert_allclose(
        model.at_interval(3).random(3, 5), model.at_interval(3).qf(u)
    )


# -- a known truth --
def greased_machines(model, n, rng):
    """``n`` machines greased at intervals of their own, each grease up to
    20% early or late, watched for 2500 hours."""
    x, services = [], []
    for u in rng.random(n):
        gaps = rng.choice([60, 100, 150, 250]) * rng.uniform(0.8, 1.2, 200)
        times = np.cumsum(gaps)
        x.append(float(model.with_services(times).qf(u)))
        services.append(times)
    c = (np.array(x) > 2500).astype(int)
    x = np.minimum(x, 2500.0)
    return x, [s[s < t] for s, t in zip(services, x)], c


def test_a_known_truth_is_recovered():
    """Twenty samples of 200 machines: Weibull(3000, 2.5), ageing twice as
    fast 130 hours after a grease, rising as the square. Over the samples
    the estimates are off by no more than chance on average (3.5 standard
    errors of the average), and the 95% intervals of what an interval does
    to the life hold the truth in at least 15 of them (a right one misses
    that 3 times in 10,000). The seeds and the limits were set before any
    was run."""
    truth = np.array([3000.0, 2.5, 130.0, 2.0])
    model = sp.WeibullServiceAgeing.from_params(truth, rate="power")
    off, held = [], []
    for k in range(20):
        rng = np.random.default_rng([20261225, k])
        x, services, c = greased_machines(model, 200, rng)
        fit = sp.WeibullServiceAgeing.fit(x, services, c, rate="power")
        assert fit.rate_share > 0.8
        se = fit.standard_errors() / fit.params
        off.append(np.log(fit.params / truth) / se)
        cb = fit.interval_effect_cb([60, 250], than=100)
        true = model.interval_effect([60, 250], than=100)
        held.append((cb[:, 0] < true) & (true < cb[:, 1]))
    assert np.abs(np.mean(off, axis=0) * np.sqrt(20)).max() < 3.5
    assert (np.sum(held, axis=0) >= 15).all()


# -- the ways in --
def test_the_ways_in_agree():
    days, changes = vases()
    still = (days > 14).astype(int)
    x = np.minimum(days, 14.0)
    changes = [w[w < t] for w, t in zip(changes, x)]
    model = sp.WeibullServiceAgeing.fit(x, changes, still)
    df = pd.DataFrame({"x": x, "w": changes, "c": still})
    by_row = sp.WeibullServiceAgeing.fit_from_df(df, "x", "w", "c")
    np.testing.assert_array_equal(by_row.params, model.params)
    log = pd.concat(
        [
            pd.DataFrame(
                {
                    "vase": f"v{j}",
                    "day": [*w, t],
                    "c": [1] * len(w) + [c],
                }
            )
            for j, (t, w, c) in enumerate(zip(x, changes, still))
        ]
    ).sample(frac=1, random_state=3)
    timeline = sp.WeibullServiceAgeing.fit_timeline_from_df(
        log, "vase", "day", "c"
    )
    np.testing.assert_allclose(timeline.params, model.params, rtol=1e-7)
    # a service's status can be missing; the end's is needed
    log.loc[log["day"] < log.groupby("vase")["day"].transform("max"), "c"] = (
        np.nan
    )
    blank = sp.WeibullServiceAgeing.fit_timeline(
        log["vase"], log["day"], log["c"]
    )
    np.testing.assert_allclose(blank.params, timeline.params, rtol=1e-12)
    # interval rows by two columns
    wide = pd.DataFrame({"lo": x - 0.5, "hi": x + 0.5, "w": changes})
    a = sp.WeibullServiceAgeing.fit_from_df(
        wide, services_col="w", xl_col="lo", xr_col="hi"
    )
    b = sp.WeibullServiceAgeing.fit(
        np.column_stack([x - 0.5, x + 0.5]), changes
    )
    np.testing.assert_array_equal(a.params, b.params)


def test_a_service_at_the_end_came_after_it():
    x, services = [6.0, 9.0, 12.0, 8.0], [[2.0, 6.0], [3.0], [4.0, 8.0], []]
    a = ServiceData(x, services)
    b = ServiceData(x, [[2.0], [3.0], [4.0, 8.0], []])
    assert a.services[0].tolist() == [2.0]
    np.testing.assert_array_equal(a.gap, b.gap)


@pytest.mark.parametrize(
    "change, message",
    [
        (
            dict(services=None),
            "services, each item's service times, is needed",
        ),
        (dict(services=[1, 2, 3]), "one list of times per item"),
        (dict(services=[[1], [2]]), r"holds 2 lists of times and x 3"),
        (dict(services=[[1], [np.nan], []]), "Service times are ages"),
        (dict(services=[[1], [-2], []]), "Service times are ages"),
        (dict(services=[[1], [20], []]), "after their end"),
        (dict(x=[5, np.nan, 7]), "1 missing or infinite"),
        (dict(x=[5, -1, 7]), "negative values"),
        (dict(x=[5, 0, 7], services=[[1], [], []]), "failed at age 0"),
        (dict(c=[1, 1, 1]), "There are no failures"),
        (dict(c=[0, 3, 1]), "c must be 0"),
        (dict(c=[0, 2, 1]), "no width"),
        (dict(n=[1, 1.5, 1]), "whole numbers"),
        (dict(tl=[0, 8, 0]), "later than they were seen"),
        (dict(rate="linear"), "rate"),
        (dict(fixed={"alpha": 3}), "always estimates"),
        (dict(fixed={"p": 1}), r"'p' is of rate='power'"),
        (dict(fixed={"b": np.inf}), "finite number"),
        (dict(init=[1, 2]), "init holds 3 values"),
    ],
)
def test_what_is_wrong_is_said(change, message):
    given = dict(x=[5.0, 6.0, 7.0], services=[[1.0], [2.0, 4.0], []])
    given.update(change)
    with pytest.raises(ValueError, match=message):
        sp.WeibullServiceAgeing.fit(**given)


def test_what_is_wrong_with_a_log_is_said():
    fit = sp.WeibullServiceAgeing.fit_timeline
    with pytest.raises(ValueError, match="failed and was replaced is two"):
        fit([1, 1, 1, 2, 2], [2, 4, 9, 3, 8], [1, 0, 0, 1, 0])
    with pytest.raises(ValueError, match="two rows at its last age"):
        fit([1, 1, 2, 2], [9, 9, 3, 8], [1, 0, 1, 0])
    with pytest.raises(ValueError, match="every row of the log needs"):
        fit([1, 1], [np.nan, 2])
    with pytest.raises(ValueError, match="services_col"):
        sp.WeibullServiceAgeing.fit_from_df(pd.DataFrame({"x": [1]}), "x")
    with pytest.raises(ValueError, match="'z' is not in the DataFrame"):
        sp.WeibullServiceAgeing.fit_from_df(pd.DataFrame({"x": [1]}), "x", "z")


def test_predictions_refuse_what_makes_no_sense():
    model = sp.WeibullServiceAgeing.from_params([20, 4, 0.3])
    for bad in (0, -1, np.nan):
        with pytest.raises(ValueError, match="time between services"):
            model.sf_at_interval(3, bad)
    with pytest.raises(ValueError, match="one interval"):
        model.at_interval([1, 2])
    with pytest.raises(ValueError, match="between 0 and 1"):
        model.interval_effect(1, than=2, p=1.5)
    with pytest.raises(ValueError, match="0 or more"):
        model.ageing_rate(-1)
    with pytest.raises(ValueError, match="built from given parameters"):
        model.covariance()
    with pytest.raises(ValueError, match="theta must be above 0"):
        sp.WeibullServiceAgeing.from_params([20, 4, 0, 1], rate="power")


def test_a_prediction_past_the_longest_gap_warns():
    days, changes = vases()
    model = sp.WeibullServiceAgeing.fit(days, changes)
    longest = max(np.diff([0, *w, d]).max() for d, w in zip(days, changes))
    assert model.longest_gap == pytest.approx(longest)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.sf_at_interval(30, longest)
        model.mean_at_interval(4)
        # an interval longer than any seen, but not yet reached
        model.sf_at_interval(4, 50)
    for call in (
        lambda: model.sf_at_interval(9, 50),
        lambda: model.at_interval(np.inf).mean(),
        lambda: model.at_interval(8).cb(20),
        lambda: model.qf_at_interval(0.9, 8),
        lambda: model.interval_effect(8, than=2),
    ):
        with pytest.warns(UserWarning, match="extrapolation") as caught:
            call()
        assert len(caught) == 1


# -- saving --
def test_a_saved_model_predicts_the_same():
    days, changes = vases()
    for kw in ({}, {"rate": "power"}, {"rate": "power", "fixed": {"p": 1}}):
        model = sp.WeibullServiceAgeing.fit(days, changes, unit="days", **kw)
        back = sp.from_json(model.to_json())
        np.testing.assert_array_equal(back.params, model.params)
        np.testing.assert_allclose(
            back.cb_at_interval([5, 10], 3), model.cb_at_interval([5, 10], 3)
        )
        assert (back.rate_share, back.longest_gap, back.fixed) == (
            model.rate_share,
            model.longest_gap,
            model.fixed,
        )
        assert back.maximum == model.maximum and repr(back) == repr(model)
        with pytest.raises(ValueError, match="need the data"):
            back.param_cb("beta", method="lr")
