"""``method='parametric_bootstrap'`` of the parametric recurrence models
(#1730): data simulated from the fit, window by window, and refitted
(Efron and Tibshirani 1993, section 6.5; Davison and Hinkley 1997,
section 2.2), through the engine's one loop (``surpyval._bootstrap``).

The HPP has the exact law of its parametric bootstrap. Time-truncated at
``T``, the simulated count is Poisson with mean ``rate_hat * T`` and the
refit's rate is the count over ``T``; failure-truncated at the ``n``-th
failure, the refit's rate is ``n`` over the simulated ``n``-th arrival,
so ``n * rate_hat / rate*`` is Gamma(``n``, 1). Each is checked two
ways: the draws against the same stream simulated by hand, exactly, and
their distribution against the exact law, by the Dvoretzky-Kiefer-
Wolfowitz bound (Massart 1990) at level 1e-6, the seed and the number of
draws fixed before the first run.
"""

import warnings

import numpy as np
import pytest
from scipy import stats

from surpyval._bootstrap import bootstrap_draws, percentile_interval
from surpyval.recurrent import HPP, CrowAMSAA
from surpyval.recurrent.parametric import _bounds

SEED = 20261212
N_LAW = 4000
N_REFIT = 200
DKW_LEVEL = 1e-6

# One system, ten failures, observed to T = 2000 (time-truncated).
X = [40, 110, 210, 340, 500, 690, 920, 1180, 1480, 1800, 2000]
C = [0] * 10 + [1]
T = 2000.0


def _dkw(n):
    """The Dvoretzky-Kiefer-Wolfowitz half-width: the empirical CDF of
    ``n`` draws is within it of the true CDF everywhere, except with
    probability ``DKW_LEVEL`` (Massart's constant)."""
    return np.sqrt(np.log(2.0 / DKW_LEVEL) / (2.0 * n))


def test_time_truncated_hpp_rate_is_a_poisson_count_over_t():
    model = HPP.fit(X, c=C)
    (rate,) = np.asarray(model.params, dtype=float)
    assert rate == pytest.approx(10 / T, rel=1e-12)
    fits = bootstrap_draws(
        _bounds.simulation(model),
        lambda m: np.asarray(m.params, dtype=float),
        N_LAW,
        SEED,
    )
    draws = fits.values[:, 0]
    # The same stream by hand: one window, its count Poisson(rate T), then
    # its uniforms; a count of 0 has no fit and is left out.
    rng = np.random.default_rng(SEED)
    counts = []
    for _ in range(N_LAW):
        count = rng.poisson(rate * T)
        rng.uniform(size=count)
        counts.append(count)
    counts = np.array(counts)
    kept = counts[counts > 0]
    assert fits.no_estimate + fits.failed == int(np.sum(counts == 0))
    np.testing.assert_allclose(draws, kept / T, rtol=1e-12)
    # Their law: Poisson(rate T) given at least one failure
    k = np.arange(0, 60)
    exact = stats.poisson.cdf(k, rate * T)
    exact = (exact - exact[0]) / (1.0 - exact[0])
    ecdf = np.searchsorted(np.sort(kept), k, side="right") / kept.size
    assert np.max(np.abs(ecdf - exact)) <= _dkw(kept.size)


def test_failure_truncated_hpp_rate_is_n_over_a_gamma_arrival():
    x = X[:-1]
    model = HPP.fit(x)
    (rate,) = np.asarray(model.params, dtype=float)
    n = len(x)
    assert rate == pytest.approx(n / x[-1], rel=1e-9)
    fits = bootstrap_draws(
        _bounds.simulation(model),
        lambda m: np.asarray(m.params, dtype=float),
        N_LAW,
        SEED,
    )
    assert fits.failed + fits.no_estimate == 0
    draws = fits.values[:, 0]
    # The same stream by hand: the n arrivals of a unit-rate process, the
    # n-th the last failure, at its time under the fitted rate
    rng = np.random.default_rng(SEED)
    last = np.array(
        [np.sum(rng.exponential(size=n)) / rate for _ in range(N_LAW)]
    )
    np.testing.assert_allclose(draws, n / last, rtol=1e-9)
    # Their law: n rate / rate* is Gamma(n, 1)
    g = np.sort(n * rate / draws)
    grid = np.linspace(g[0], g[-1], 400)
    ecdf = np.searchsorted(g, grid, side="right") / g.size
    assert np.max(np.abs(ecdf - stats.gamma.cdf(grid, n))) <= _dkw(g.size)


def test_param_cb_is_the_percentile_interval_of_the_draws():
    model = HPP.fit(X, c=C)
    name = model.parameter_names[0]
    # (the package's mean, as it computes it: on the edge of numpy's two
    # Poisson samplers, so not rounded to 10)
    rate_t = float(model.dist.cif(T, *model.params)) - float(
        model.dist.cif(0.0, *model.params)
    )
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(200):
        count = rng.poisson(rate_t)
        rng.uniform(size=count)
        counts.append(count)
    counts = np.array(counts)
    want = percentile_interval((counts[counts > 0] / T)[:, None], 0.1)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.param_cb(
            name,
            alpha_ci=0.1,
            method="parametric_bootstrap",
            n_boot=200,
            random_state=1,
        )
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_one_system_names_the_parametric_bootstrap_and_has_it():
    model = CrowAMSAA.fit(X, c=C)
    for method in ("bootstrap", "bca"):
        with pytest.raises(ValueError) as info:
            model.param_cb("beta", method=method)
        message = str(info.value)
        assert "one system" in message
        assert "Use method='parametric_bootstrap'" in message
    kw = dict(method="parametric_bootstrap", n_boot=100, random_state=3)
    lo, hi = model.param_cb("beta", **kw)
    assert lo < model.params[1] < hi
    for bound in (model.cif_cb, model.iif_cb, model.mtbf_cb):
        cb = bound([500.0, 1500.0], **kw)
        assert cb.shape == (2, 2) and np.all(cb[:, 0] < cb[:, 1])
    # the seed fixes the draws
    np.testing.assert_array_equal(
        model.param_cb("beta", **kw), model.param_cb("beta", **kw)
    )


def test_several_systems_have_it_beside_the_case_bootstrap():
    x = X + [60, 300, 800, 1500, 2000]
    i = [1] * len(X) + [2] * 5
    c = C + [0, 0, 0, 0, 1]
    model = CrowAMSAA.fit(x, i=i, c=c)
    kw = dict(n_boot=60, random_state=2)
    case = model.param_cb("beta", method="bootstrap", **kw)
    simulated = model.param_cb("beta", method="parametric_bootstrap", **kw)
    assert np.all(np.isfinite(case)) and np.all(np.isfinite(simulated))
    assert not np.array_equal(case, simulated)


def test_data_it_cannot_simulate_refuse_it_saying_why():
    # Interval-censored counts: no event times to simulate again
    xl = [0, 500, 1000, 1500]
    xr = [500, 1000, 1500, 2000]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CrowAMSAA.fit(
            np.column_stack([xl, xr]), c=[2, 2, 2, 2], n=[3, 2, 3, 2]
        )
    with pytest.raises(ValueError) as info:
        model.param_cb("beta", method="parametric_bootstrap")
    message = str(info.value)
    assert "has no parametric bootstrap bound" in message
    assert "exact event times" in message
    assert "Use method='wald' or method='lr'" in message


def test_entries_windows_and_systems_are_simulated_as_recorded():
    # Two systems, one entering at 10, the other seen in three windows:
    # each window time-truncated, so the HPP's simulated total count is
    # Poisson with the fitted rate times the total exposure (here 70),
    # given at least one failure, and the refit's rate is that count over
    # the exposure.
    x = [12, 25, 33, 5, 31, 55]
    i = [1, 1, 1, 2, 2, 2]
    windows = {1: [(10, 40)], 2: [(0, 10), (20, 40), (50, 60)]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = HPP.fit(x, i=i, windows=windows)
    (rate,) = np.asarray(model.params, dtype=float)
    exposure = 30.0 + 40.0
    assert rate == pytest.approx(6 / exposure, rel=1e-9)
    fits = bootstrap_draws(
        _bounds.simulation(model),
        lambda m: np.asarray(m.params, dtype=float),
        N_LAW,
        SEED,
    )
    counts = fits.values[:, 0] * exposure
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-6)
    k = np.arange(0, 40)
    exact = stats.poisson.cdf(k, rate * exposure)
    exact = (exact - exact[0]) / (1.0 - exact[0])
    ecdf = np.searchsorted(np.sort(np.round(counts)), k, side="right")
    ecdf = ecdf / counts.size
    assert np.max(np.abs(ecdf - exact)) <= _dkw(counts.size)


def test_a_finite_fault_failure_truncated_window_has_its_conditional_law():
    # A finite number of faults: the expected failures after the start
    # are m in all, so the n-th may never come; the window was observed
    # only because it did. Given that, the n-th failure's cumulative
    # intensity Y has P(Y <= y) = P(N(y) >= n) / P(N(m) >= n), N Poisson
    # (Cox & Lewis 1966, section 2.3). n = 9 of m = 10 reaches with
    # probability 0.667, so a draw that ran out would be a third.
    start, m, n = 2.0, 10.0, 9
    rng = np.random.default_rng(SEED)
    last = np.array(
        [
            _bounds._failure_truncated(rng, start, start + m, n)[-1]
            for _ in range(N_LAW)
        ]
    )
    arrivals = _bounds._failure_truncated(np.random.default_rng(1), 0, m, n)
    assert arrivals.size == n and np.all(np.diff(arrivals) > 0)
    assert np.all((last > start) & (last < start + m))
    y = np.sort(last) - start
    exact = stats.poisson.sf(n - 1, y) / stats.poisson.sf(n - 1, m)
    ecdf = np.arange(1, y.size + 1) / y.size
    gap = np.maximum(np.abs(ecdf - exact), np.abs(ecdf - 1 / y.size - exact))
    assert np.max(gap) <= _dkw(y.size)


def test_a_window_that_cannot_reach_its_failures_is_said():
    rng = np.random.default_rng(SEED)
    with pytest.raises(ValueError, match="cannot reach its 3 failures"):
        _bounds._failure_truncated(rng, 5.0, 5.0, 3)


def test_finite_fault_bootstrap_leaves_no_draw_out_for_running_out():
    # The Goel-Okumoto fit, failure-truncated at its last failure: every
    # simulated window reaches its failures (drawn given that they come),
    # so no draw is left out for the faults running out first.
    from surpyval.recurrent import GoelOkumoto

    truth = GoelOkumoto.from_params([20.0, 0.05])
    d = truth.time_terminated_simulation_data(80.0, random_state=3)
    times = np.asarray(d.x, dtype=float)[np.asarray(d.c) == 0]
    model = GoelOkumoto.fit(times)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo, hi = model.param_cb(
            "a", method="parametric_bootstrap", n_boot=60, random_state=1
        )
    said = " ".join(str(w.message) for w in caught)
    assert "cannot reach" not in said
    assert lo <= model.params[0] <= hi


def test_without_data_no_notice_comes_before_the_refusal():
    # A model built from parameters has no data: release_time_cb's
    # 'bootstrap' is refused for that, with no word of a change of meaning.
    from surpyval.recurrent import GoelOkumoto

    model = GoelOkumoto.from_params([100.0, 0.05])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(ValueError):
            model.release_time_cb(50, 10, 500, method="bootstrap")


# -- several causes (CauseSpecificNHPP) -----------------------------------


def _two_causes():
    from surpyval.recurrent import CauseSpecificNHPP

    rng = np.random.default_rng(5)
    a = np.sort(rng.uniform(0, 100, 14))
    b = np.sort(rng.uniform(0, 100, 9))
    x = np.r_[np.sort(np.r_[a, b]), 100.0]
    label = {v: "a" for v in a} | {v: "b" for v in b}
    e = [label[v] for v in x[:-1]] + [None]
    return CauseSpecificNHPP.fit(x, c=[0] * 23 + [1], e=e, dist=HPP)


def test_several_hpp_causes_total_is_a_poisson_count_over_t():
    # Each cause simulated from its own rate over the window, refitted on
    # its own; the total cif at T of the refits is the count of every
    # cause's events, Poisson((rate_a + rate_b) T), with a cause that has
    # none contributing 0 (its intensity's estimate), so none is left out.
    model = _two_causes()
    rates = sum(float(model.models[k].params[0]) for k in "ab")
    sim = model._simulation()
    rng = np.random.default_rng(SEED)
    counts, by_hand = [], []
    for k in range(N_LAW):
        drawn = sim.draw(rng)
        events = [int(np.sum(np.asarray(drawn[e].c) == 0)) for e in "ab"]
        counts.append(sum(events))
        # A cause's refit is its count over the window: held for all N_LAW
        # draws of one cause, by the same function, in
        # test_time_truncated_hpp_rate_is_a_poisson_count_over_t. So N_REFIT
        # draws are refitted here, and any with a cause of no event
        if k < N_REFIT or 0 in events:
            fit = sim.refit(drawn)
            total = float(model._summed(fit, "cif", np.array(100.0))[()])
            by_hand.append((total, sum(events)))
    assert len(by_hand) >= N_REFIT
    total, counted = np.array(by_hand).T
    np.testing.assert_allclose(total, counted, atol=1e-6)
    counts = np.array(counts)
    k = np.arange(0, 60)
    exact = stats.poisson.cdf(k, rates * 100.0)
    ecdf = np.searchsorted(np.sort(counts), k, side="right") / counts.size
    assert np.max(np.abs(ecdf - exact)) <= _dkw(counts.size)


def test_several_causes_one_system_has_the_parametric_bootstrap():
    model = _two_causes()
    kw = {"method": "parametric_bootstrap", "n_boot": 100, "random_state": 1}
    lo, hi = model.total_cif_cb(50.0, **kw)
    assert lo <= float(model._total("cif", np.array(50.0))) <= hi
    lo, hi = model.cif_cb(50.0, "a", **kw)
    assert lo <= float(model.models["a"].cif(50.0)) <= hi
    with pytest.raises(ValueError, match="one system") as e:
        model.total_cif_cb(50.0, method="bootstrap")
    assert "method='parametric_bootstrap'" in str(e.value)


def test_several_causes_observed_to_a_last_failure_refuse_it():
    # An item observed to its last failure stopped at a failure of any
    # cause; each cause simulated on its own does not repeat that, so the
    # parametric bootstrap is refused, saying why and what to use.
    from surpyval.recurrent import CauseSpecificNHPP

    model = _two_causes()
    x = np.asarray(model.data.x, dtype=float)[:-1]
    e = list(np.asarray(model.data.e, dtype=object)[:-1])
    ended = CauseSpecificNHPP.fit(x, c=[0] * len(x), e=e, dist=HPP)
    with pytest.raises(ValueError, match="last failure") as err:
        ended.total_cif_cb(50.0, method="parametric_bootstrap")
    assert "method='wald'" in str(err.value)
    with pytest.raises(ValueError, match="last failure"):
        ended.cif_cb(50.0, "a", method="parametric_bootstrap")
    # A c=1 row at the time of the last failure is an end of observation:
    # offered.
    tied = CauseSpecificNHPP.fit(
        np.r_[x, x[-1]], c=[0] * len(x) + [1], e=e + [None], dist=HPP
    )
    lo, hi = tied.total_cif_cb(
        50.0, method="parametric_bootstrap", n_boot=20, random_state=1
    )
    assert lo <= hi
