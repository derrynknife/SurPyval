"""Bootstrap bounds of the parametric regression models (#617, #1630).

``cb``, ``param_cb``, ``quantile_cb`` and ``cb_tvc`` take
``method="bootstrap"`` and ``method="bca"``: the case bootstrap, the
units drawn with replacement, each with its covariates, time, censoring
and truncation window, and the model refitted to each resample; the
percentile interval of the refits, or the BCa interval with the
jackknife's acceleration on the same units. The tests check what is
resampled, the two intervals, the refits shared between calls and dropped
on pickling, and how failed refits are counted. The coverage on #583's
accelerated life test is in ``calibration/test_coverage_regression.py``.
"""

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import surpyval as sp
from surpyval import CovariatePath, WeibullAFT, WeibullPH
from surpyval._bootstrap import (
    bca_interval,
    jackknife_acceleration,
    jackknife_draws,
    percentile_interval,
)
from surpyval.tests._helpers import quietly
from surpyval.univariate.regression import _bootstrap
from surpyval.univariate.regression._no_maximum import fit_anyway

BOOT = {"method": "bootstrap", "n_boot": 40, "random_state": 3}


def _ph_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.binomial(1, 0.5, n), rng.uniform(-1, 1, n)])
    t = 10 * rng.weibull(1.8, n) * np.exp(-(Z @ [0.6, 0.4]) / 1.8)
    cens = rng.uniform(5, 25, n)
    return np.minimum(t, cens), (t > cens).astype(int), Z


@pytest.fixture(scope="module")
def ph():
    x, c, Z = _ph_data()
    return quietly(WeibullPH.fit, x, Z, c=c)


def _recording(monkeypatch, model):
    """Record every refit's data (and pass it on)."""
    calls = []
    fit = model.model.fit

    def recorded(x, Z, **kwargs):
        calls.append((np.array(x), np.array(Z), kwargs))
        return fit(x, Z, **kwargs)

    monkeypatch.setattr(model.model, "fit", recorded)
    return calls


def test_617_bootstrap_is_an_option_and_wald_stays_the_default(ph):
    wald = ph.cb([5.0, 10.0], [1, 0.0])
    np.testing.assert_array_equal(
        wald, ph.cb([5.0, 10.0], [1, 0.0], method="wald")
    )
    boot = ph.cb([5.0, 10.0], [1, 0.0], **BOOT)
    assert boot.shape == wald.shape and not np.allclose(boot, wald)
    with pytest.raises(ValueError, match="'bootstrap'"):
        ph.cb(5.0, [1, 0.0], method="boot")
    with pytest.raises(ValueError, match="'n_boot' must be a positive"):
        ph.cb(5.0, [1, 0.0], method="bootstrap", n_boot=0)


def _bca(draws, est, a, alpha_ci=0.05):
    """Efron's BCa interval, written out: the quantiles of the draws at
    Phi(z0 + (z0 + z) / (1 - a (z0 + z))), each the (n + 1) p-th smallest
    draw (``method="weibull"``)."""
    draws = np.asarray(draws, dtype=float)
    share = (np.sum(draws < est) + 0.5 * np.sum(draws == est)) / len(draws)
    z0 = norm.ppf(share)
    levels = [
        norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        for z in norm.ppf([alpha_ci / 2, 1 - alpha_ci / 2])
    ]
    return np.quantile(draws, levels, method="weibull")


def test_1630_cb_is_the_percentile_interval_of_the_refits(ph):
    x = np.array([2.0, 5.0, 10.0, 20.0])
    z = np.array([1, 0.3])
    sf = ph.cb(x, z, **BOOT)
    fits = ph._bootstrap_refits[(40, 3)]
    assert fits.params.shape == (40, len(ph.params))
    H = np.array(
        [ph.model.Hf(x, z, *p) for p in fits.params]
    )  # (no centring: these covariates are the model's own)
    H_hat = ph.Hf(x, z)
    expected = percentile_interval(H, 0.05, "two-sided", H_hat)
    np.testing.assert_allclose(sf, np.exp(-expected[:, ::-1]), rtol=1e-6)
    # sf, ff and Hf are one interval
    ff = ph.cb(x, z, on="ff", **BOOT)
    Hf = ph.cb(x, z, on="Hf", **BOOT)
    np.testing.assert_allclose(ff, 1 - sf[:, ::-1], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(Hf, -np.log(sf[:, ::-1]), rtol=1e-12)
    # a one-sided bound is the two-sided end at twice the tail
    lower = ph.cb(x, z, alpha_ci=0.05, bound="lower", **BOOT)
    np.testing.assert_allclose(
        lower, ph.cb(x, z, alpha_ci=0.1, **BOOT)[:, 0], rtol=1e-12
    )
    hf = ph.cb(x, z, on="hf", **BOOT)
    h = np.array([ph.model.hf(x, z, *p) for p in fits.params])
    assert np.all((hf[:, 0] >= h.min(0)) & (hf[:, 1] <= h.max(0)))


def test_1630_bca_is_efrons_with_the_jackknife_on_the_units(ph):
    kw = {**BOOT, "method": "bca"}
    fits = _bootstrap.refits(ph, 40, 3)
    rs = _bootstrap.resampling(ph)
    jack, weights = jackknife_draws(rs, lambda f: f.params)
    # one leave-one-out refit per distinct row, weighted by its count
    assert jack.shape == (len(np.asarray(ph.data.n)), len(ph.params))
    a = jackknife_acceleration(jack, weights)
    for i, name in enumerate(ph.parameter_names):
        np.testing.assert_allclose(
            ph.param_cb(name, **kw),
            bca_interval(fits.params[:, i], ph.params[i], a[i], 0.05),
            rtol=1e-9,
        )
        lo, hi = _bca(fits.params[:, i], ph.params[i], a[i])
        np.testing.assert_allclose(ph.param_cb(name, **kw), [lo, hi])


def test_617_param_cb_and_quantile_cb_bootstrap(ph):
    fits = _bootstrap.refits(ph, 40, 3)
    for i, name in enumerate(ph.parameter_names):
        np.testing.assert_allclose(
            ph.param_cb(name, **BOOT),
            np.quantile(fits.params[:, i], [0.025, 0.975], method="weibull"),
            rtol=1e-9,
        )
    upper = ph.param_cb("coef_0", bound="upper", **BOOT)
    assert upper.shape == (1,)
    q = ph.quantile_cb([0.1, 0.5], [1, 0.0], **BOOT)
    # about the refits' own quantiles
    refit = copy.copy(ph)
    t = []
    for p in fits.params:
        refit.params = p
        t.append(refit.qf([0.1, 0.5], [1, 0.0]))
    t = np.array(t)
    t_hat = ph.qf([0.1, 0.5], [1, 0.0])
    assert np.all((q[:, 0] >= t.min(0)) & (q[:, 1] <= t.max(0)))
    assert np.all((q[:, 0] < t_hat) & (t_hat < q[:, 1]))


def test_617_with_no_skew_or_bias_bca_is_the_percentile_interval():
    draws = np.concatenate([np.arange(1.0, 51.0), -np.arange(1.0, 51.0)])
    np.testing.assert_allclose(
        bca_interval(draws[:, None], np.array([0.0]), 0.0, 0.1)[0],
        np.quantile(draws, [0.05, 0.95], method="weibull"),
        rtol=1e-12,
    )


def test_bca_bounds_read_each_level_where_the_draws_put_it():
    # 199 draws at k / 200: the k-th smallest sits at the k / (n + 1)
    # quantile, so the 5% and 95% bounds are the 10th and 190th draws,
    # 0.05 and 0.95 exactly. The (n - 1) p rule read 0.0545 and 0.9455.
    draws = np.arange(1.0, 200.0) / 200.0
    np.testing.assert_allclose(
        bca_interval(draws[:, None], np.array([0.5]), 0.0, 0.1)[0],
        [0.05, 0.95],
        rtol=1e-12,
    )
    # Beyond the first and last draws, the end draws.
    np.testing.assert_allclose(
        bca_interval(draws[:, None], np.array([0.5]), 0.0, 0.002)[0],
        [draws[0], draws[-1]],
    )


def test_bca_bounds_are_not_pulled_inward_at_200_draws():
    # Over many sets of 200 uniform draws, each about its own median (no
    # bias correction) with no acceleration, the 2.5% and
    # 97.5% bounds average 0.025 and 0.975, so an interval holds its
    # level however few the refits. The (n - 1) p rule averaged about
    # 0.0297 and 0.9703: about 2% narrower on a normal scale, a point of
    # coverage lost at every sample size.
    rng = np.random.default_rng(20261112)
    draws = rng.uniform(size=(200, 4000))
    cb = bca_interval(draws, np.median(draws, axis=0), np.zeros(4000), 0.05)
    # Monte Carlo standard error of each mean: about 0.0002
    np.testing.assert_allclose(cb.mean(axis=0), [0.025, 0.975], atol=0.001)


def test_1630_the_jackknife_acceleration_of_an_exponential_scale():
    # With the shape held at 1 and a group indicator, alpha is the mean of
    # the n0 = 20 units of group 0 alone. Leaving unit i out moves it by
    # (x_i - xbar) / (n0 - 1), and leaving a group-1 unit out not at all,
    # so the jackknife's acceleration is the closed form
    # sum (x - xbar)^3 / (6 (sum (x - xbar)^2)^(3/2)) over group 0
    # (Efron & Tibshirani 1993, eq. 14.15).
    rng = np.random.default_rng(5)
    Z = np.repeat([0.0, 1.0], 20)
    x = 10 * rng.exponential(size=40) * np.exp(-0.5 * Z)
    model = quietly(WeibullPH.fit, x, Z, fixed={"beta": 1.0})
    jack, weights = jackknife_draws(
        _bootstrap.resampling(model), lambda f: [f.params[0]]
    )
    d = x[:20] - x[:20].mean()
    closed = np.sum(d**3) / (6 * np.sum(d**2) ** 1.5)
    a = jackknife_acceleration(jack, weights)[0]
    np.testing.assert_allclose(a, closed, rtol=1e-3)


def test_617_the_calls_share_the_refits_per_seed(ph, monkeypatch):
    model = quietly(WeibullPH.fit, *_ph_data()[:1], _ph_data()[2])
    calls = _recording(monkeypatch, model)
    model.cb(5.0, [1, 0.0], **BOOT)
    assert len(calls) == 40
    model.param_cb("beta", **BOOT)
    model.quantile_cb(0.1, [0, 0.0], **BOOT)
    model.cb_tvc([5.0], CovariatePath.from_points([0], [[1, 0.0]]), **BOOT)
    assert len(calls) == 40
    # another seed or size draws again; no seed draws every time
    model.cb(5.0, [1, 0.0], method="bootstrap", n_boot=40, random_state=4)
    assert len(calls) == 80
    model.cb(5.0, [1, 0.0], method="bootstrap", n_boot=5)
    model.cb(5.0, [1, 0.0], method="bootstrap", n_boot=5)
    assert len(calls) == 90
    # and new parameters make the kept refits stale
    model.params = model.params * 1.01
    model.cb(5.0, [1, 0.0], **BOOT)
    assert len(calls) == 130


def test_617_the_seed_rule():
    model = quietly(WeibullPH.fit, *_ph_data(30)[:1], _ph_data(30)[2])
    kw = {"method": "bootstrap", "n_boot": 10}
    np.random.seed(0)
    a = model.cb(5.0, [1, 0.0], **kw)
    np.random.seed(0)
    b = model.cb(5.0, [1, 0.0], **kw)
    np.random.seed(1)
    c = model.cb(5.0, [1, 0.0], **kw)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.random.seed(1)
    d = model.cb(5.0, [1, 0.0], random_state=7, **kw)
    after = np.random.uniform(size=3)
    np.random.seed(1)
    np.testing.assert_array_equal(after, np.random.uniform(size=3))
    e = model.cb(5.0, [1, 0.0], random_state=np.random.default_rng(7), **kw)
    np.testing.assert_array_equal(d, e)


def test_1630_resamples_are_the_rows_as_they_are(ph, monkeypatch):
    # The units drawn with replacement: each refit gets rows of the data
    # (time, censoring and covariates together), with counts that sum to
    # the units; a row of n = 2 is two units.
    x, c, Z = _ph_data()
    x1, c1 = np.minimum(x, 12.0), (x > 12.0).astype(int)
    model = quietly(WeibullPH.fit, x1, Z, c=c1, n=np.full(len(x), 2))
    calls = _recording(monkeypatch, model)
    model.cb(5.0, [1, 0.0], method="bootstrap", n_boot=20, random_state=0)
    data = np.column_stack(
        [np.asarray(model.data.x), np.asarray(model.data.c), model.data.Z]
    )
    for xs, Zs, kwargs in calls:
        rows = np.column_stack([xs, kwargs["c"], Zs])
        assert all(any(np.all(r == d) for d in data) for r in rows)
        assert np.sum(kwargs["n"]) == 2 * len(x)
        np.testing.assert_allclose(kwargs["init"], model.params)
        assert kwargs["t"] is None


def test_617_conditional_censoring_of_the_failed_units():
    # Davison & Hinkley's conditional bootstrap: a censored unit keeps its
    # censoring time; a failed unit's is drawn from the product-limit
    # censoring distribution given that it is past the failure.
    x = np.array([1.0, 2, 3, 4, 5, 6, 7, 8])
    c = np.array([0, 1, 0, 1, 0, 0, 1, 0])
    Z = np.array([0.0, 1, 0, 1, 0, 1, 0, 1])
    model = quietly(WeibullPH.fit, x, Z, c=c)
    design = _bootstrap.ResampleDesign(model)
    rng = np.random.default_rng(0)
    draws = np.array([design.censoring(rng) for _ in range(20000)])
    np.testing.assert_array_equal(
        draws[:, c == 1], np.tile(x[c == 1], (20000, 1))
    )
    # The censoring distribution: censorings at 2, 4 and 7 (at risk 7, 5
    # and 2; failures are its censored), mass 1/7, 6/35, 12/35, rest 12/35
    # past 7.
    mass = {2.0: 1 / 7, 4.0: 6 / 35, 7.0: 12 / 35, np.inf: 12 / 35}
    for i in np.flatnonzero(c == 0):
        later = {k: v for k, v in mass.items() if k >= x[i]}
        total = sum(later.values())
        for k, v in later.items():
            share = np.mean(draws[:, i] == k)
            assert abs(share - v / total) < 0.015, (x[i], k, share)
        assert np.all(np.isin(draws[:, i], list(later)))


def _censoring_by_loop(x, failed, tl):
    """The product-limit censoring estimate counted afresh at every
    censoring time (the direct, O(units x times) form)."""
    times = np.unique(x[~failed])
    mass = np.zeros(times.size)
    surv = 1.0
    for j, s in enumerate(times):
        at_risk = np.sum((x >= s) & (tl < s))
        d = np.sum((x == s) & ~failed)
        mass[j] = surv * d / at_risk
        surv *= 1.0 - d / at_risk
    tail = max(surv, 0.0)
    after = np.append(np.cumsum(mass[::-1])[::-1] + tail, tail)
    return times, after, np.searchsorted(times, x[failed])


@pytest.mark.parametrize("seed", range(6))
def test_the_censoring_estimate_by_running_counts_is_the_direct_count(seed):
    # Ties (times rounded), late entry (some with tl past nothing), units
    # whose window never opens before they leave, and missing entries:
    # the sorted running counts give the direct count to the last bit.
    rng = np.random.default_rng(seed)
    n = 400
    x = np.round(rng.weibull(1.5, n) * 10, 1) + 0.1
    failed = rng.uniform(size=n) < 0.6
    tl = np.where(
        rng.uniform(size=n) < 0.4, x * rng.uniform(0, 1.2, n), -np.inf
    )
    tl[:5] = np.nan
    design = _bootstrap.ResampleDesign.__new__(_bootstrap.ResampleDesign)
    design.x, design.failed, design.tl = x, failed, tl
    design._censoring_distribution()
    times, after, first = _censoring_by_loop(x, failed, tl)
    np.testing.assert_array_equal(design.censor_times, times)
    np.testing.assert_array_equal(design.censor_after, after)
    np.testing.assert_array_equal(design.first_later, first)


def test_the_censoring_estimate_with_no_censoring_or_no_failures():
    design = _bootstrap.ResampleDesign.__new__(_bootstrap.ResampleDesign)
    design.x = np.array([1.0, 2.0, 3.0])
    design.tl = np.full(3, -np.inf)
    design.failed = np.ones(3, bool)
    design._censoring_distribution()
    assert design.censor_times.size == 0
    np.testing.assert_array_equal(design.censor_after, [1.0])
    design.failed = np.zeros(3, bool)
    design._censoring_distribution()
    # every unit censored: masses 1/3, 1/3, 1/3 and nothing past the last
    np.testing.assert_allclose(design.censor_after, [1.0, 2 / 3, 1 / 3, 0.0])


def test_617_truncated_resamples_stay_in_their_windows(monkeypatch):
    rng = np.random.default_rng(1)
    Z = rng.uniform(0, 1, 80)
    t = 10 * rng.weibull(2, 80) * np.exp(-0.5 * Z)
    tl = rng.uniform(0, 4, 80)
    keep = t > tl
    x, Z, tl = t[keep], Z[keep], tl[keep]
    tt = np.column_stack([tl, np.full(x.size, np.inf)])
    model = quietly(WeibullAFT.fit, x, Z, t=tt)
    calls = _recording(monkeypatch, model)
    model.cb(5.0, [0.5], method="bootstrap", n_boot=10, random_state=0)
    # (the model keeps its rows in the order the fit ran them, #728)
    windows = np.asarray(model.data.t)
    np.testing.assert_array_equal(np.sort(windows[:, 0]), np.sort(tl))
    for xs, _, kwargs in calls:
        # each drawn unit keeps its own window
        assert all(any(np.all(w == r) for r in windows) for w in kwargs["t"])
        assert np.all(xs > kwargs["t"][:, 0])


def test_617_refuses_what_it_cannot_resample(ph):
    x, c, Z = _ph_data()
    c2 = c.copy()
    c2[:3] = -1
    # left-censored rows are resampled as they are (#1630)
    left = quietly(WeibullPH.fit, x, Z, c=c2)
    assert np.isfinite(
        quietly(left.cb, 5.0, [1, 0.0], method="bootstrap", n_boot=5)
    ).all()
    restored = type(ph).from_dict(ph.to_dict())
    with pytest.raises(ValueError, match="does not keep"):
        restored.cb(5.0, [1, 0.0], method="bootstrap", n_boot=5)
    tvc = quietly(
        WeibullPH.fit_tvc,
        i=[1, 1, 2, 3, 3, 4, 5],
        xl=[0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0],
        xr=[3.0, 5.0, 9.0, 4.0, 8.0, 6.0, 7.0],
        c=[1, 0, 0, 1, 1, 0, 0],
        Z=[[0.0], [1.0], [1.0], [0.0], [1.0], [0.0], [1.0]],
    )
    with pytest.raises(ValueError, match="time-varying covariates"):
        tvc.cb(5.0, [1.0], method="bootstrap", n_boot=5)


def test_617_refits_without_a_maximum_are_kept_counted_and_warned():
    # Few failures in the Z = 1 group: many resamples have none there, so
    # the coefficient runs off (no finite maximum). Those refits are kept,
    # the coefficient at its sign's infinity (#1684), at their end of the
    # bounds, and counted in one warning.
    rng = np.random.default_rng(2)
    Z = np.repeat([0.0, 1.0], 20)
    t = 10 * rng.weibull(1.5, 40) * np.exp(-1.5 * Z)
    x, c = np.minimum(t, 10.0), (t > 10.0).astype(int)
    c[Z == 1] = 1
    c[np.flatnonzero(Z == 1)[:2]] = 0
    model = quietly(WeibullPH.fit, x, Z, c=c)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo, hi = model.param_cb(
            "coef_0", method="bootstrap", n_boot=40, random_state=0
        )
    fits = model._bootstrap_refits[(40, 0)]
    no_maximum = fits.draws.no_maximum
    assert no_maximum > 0.02 * 40 and fits.params.shape[0] == 40
    msgs = [str(w.message) for w in caught]
    assert len(msgs) == 1, msgs
    assert f"{no_maximum} with no finite maximum" in msgs[0]
    assert caught[0].filename == __file__
    assert lo < model.params[2] < hi


def test_617_refits_that_raise_are_left_out_and_counted(ph, monkeypatch):
    model = quietly(WeibullPH.fit, *_ph_data()[:1], _ph_data()[2])
    fit = model.model.fit
    count = {"n": 0}

    def flaky(x, Z, **kwargs):
        count["n"] += 1
        if count["n"] % 4 == 0:
            raise ValueError("no")
        return fit(x, Z, **kwargs)

    monkeypatch.setattr(model.model, "fit", flaky)
    with pytest.warns(
        UserWarning, match="5 failed for another reason and left out"
    ):
        model.cb(5.0, [1, 0.0], method="bootstrap", n_boot=20, random_state=0)
    assert model._bootstrap_refits[(20, 0)].params.shape[0] == 15


def test_617_refits_are_not_pickled(ph):
    ph.cb(5.0, [1, 0.0], **BOOT)
    assert ph._bootstrap_refits
    restored = pickle.loads(pickle.dumps(ph))
    assert restored._bootstrap_refits is None
    np.testing.assert_array_equal(
        restored.cb(5.0, [1, 0.0], **BOOT), ph.cb(5.0, [1, 0.0], **BOOT)
    )


def test_617_cb_tvc_bootstrap_along_a_constant_path_is_cb(ph):
    flat = CovariatePath.from_points([0], [[1, 0.3]])
    x = np.array([4.0, 9.0])
    np.testing.assert_allclose(
        ph.cb_tvc(x, flat, **BOOT),
        ph.cb(x, [1, 0.3], **BOOT),
        rtol=1e-9,
    )
    lower = ph.cb_tvc(x, flat, on="Hf", bound="lower", **BOOT)
    assert lower.shape == (2,)


def test_617_bootstrap_of_held_and_centred_parameters():
    x, c, Z = _ph_data()
    held = quietly(WeibullPH.fit, x, Z, c=c, fixed={"beta": 1.8})
    np.testing.assert_array_equal(held.param_cb("beta", **BOOT), [1.8, 1.8])
    assert np.all(np.isfinite(held.param_cb("coef_1", **BOOT)))
    centred = quietly(WeibullAFT.fit, x, Z, c=c, center=True)
    plain = quietly(WeibullAFT.fit, x, Z, c=c)
    # the same predictions, whatever point the baseline is at
    np.testing.assert_allclose(
        centred.cb(5.0, [1, 0.0], **BOOT),
        plain.cb(5.0, [1, 0.0], **BOOT),
        rtol=1e-5,
    )


def test_617_an_accelerated_life_model():
    model = sp.tests._helpers.fitted_accelerated_life_model()
    lo, hi = model.cb(
        5.0, [1.5], method="bootstrap", n_boot=20, random_state=0
    )
    assert lo < model.sf(5.0, [1.5]) < hi
    name = model.parameter_names[-1]
    assert np.all(
        np.isfinite(
            model.param_cb(name, method="bootstrap", n_boot=20, random_state=0)
        )
    )


def test_617_a_model_with_no_finite_maximum_says_its_bounds_mean_nothing():
    # No failures in the Z = 1 group: the coefficient runs off, and data
    # simulated from the fit run off the same way.
    rng = np.random.default_rng(3)
    Z = np.repeat([0.0, 1.0], 15)
    x = 10 * rng.weibull(1.5, 30)
    c = (Z == 1).astype(int)
    with fit_anyway():
        model = quietly(WeibullPH.fit, x, Z, c=c)
    assert model.maximum == "no finite maximum"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(5.0, [1.0], method="bootstrap", n_boot=10, random_state=0)
    # (and that so few refits are few)
    msgs = [str(w.message) for w in caught]
    msgs = [m for m in msgs if "refits are few" not in m]
    assert len(msgs) == 1 and "not a confidence bound" in msgs[0], msgs


def test_one_bootstrap_refit_is_refused():
    # One refit has no spread: its BCa bounds came back NaN in silence.
    model = sp.Weibull.fit([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    with pytest.raises(ValueError, match="at least 2"):
        model.cb([5.0], method="bootstrap", n_boot=1, random_state=0)


# -- one time for several rows (#1970) ---------------------------------------

_ISSUE_X = [
    2.669, 3.021, 7.214, 6.186, 1.931, 2.893, 7.15, 6.086, 16.977, 2.701,
    7.052, 6.03, 14.778, 2.41, 6.9, 5.988, 14.092, 1.948, 6.664, 5.943,
    13.779, 1.059, 6.311, 5.878, 13.614, 12.799, 5.781, 5.777, 13.511, 11.882,
]  # fmt: skip
_ISSUE_Z = np.column_stack(
    [np.arange(30) % 2, np.round(np.linspace(2, 0, 30), 3)]
)
_ISSUE_ROWS = np.array([[0.0, 1.8], [1.0, 1.5], [0.0, 1.0]])


@pytest.fixture(scope="module", params=["WeibullPH", "WeibullAH"])
def issue_model(request):
    return quietly(getattr(sp, request.param).fit, x=_ISSUE_X, Z=_ISSUE_Z)


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
@pytest.mark.parametrize("on", ["sf", "Hf", "hf", "df"])
def test_cb_one_time_several_rows(issue_model, method, on):
    # The Wald cb gives one bound per row for one time and several rows;
    # the bootstrap and BCa cb raised numpy's broadcast error from inside
    # the refits (#1970). Now they pair them as the Wald cb does: the
    # bound of each row at that time, exactly as with the time repeated.
    boot = {"method": method, "n_boot": 4, "random_state": 1, "on": on}
    wald = issue_model.cb(5.0, _ISSUE_ROWS, on=on)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = issue_model.cb(5.0, _ISSUE_ROWS, **boot)
        repeated = issue_model.cb([5.0, 5.0, 5.0], _ISSUE_ROWS, **boot)
    assert got.shape == wald.shape == (3, 2)
    np.testing.assert_array_equal(got, repeated)


def test_cb_one_time_dataframe_rows():
    # Rows given as a DataFrame pair with one time as array rows do: the
    # bound of each row, exactly as with the time repeated.
    import pandas as pd

    df = pd.DataFrame(
        {"x": _ISSUE_X, "a": _ISSUE_Z[:, 0], "b": _ISSUE_Z[:, 1]}
    )
    model = quietly(WeibullPH.fit_from_df, df, x_col="x", Z_cols=["a", "b"])
    rows = pd.DataFrame(_ISSUE_ROWS, columns=["a", "b"])
    boot = {"method": "bootstrap", "n_boot": 4, "random_state": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.cb(5.0, rows, **boot)
        repeated = model.cb([5.0, 5.0, 5.0], rows, **boot)
    assert got.shape == model.cb(5.0, rows).shape == (3, 2)
    np.testing.assert_array_equal(got, repeated)


@pytest.mark.parametrize("method", ["wald", "bootstrap", "bca"])
def test_cb_rows_that_do_not_pair_refused(issue_model, method):
    # Two times for three rows do not pair: every method refuses with the
    # same message, before any refit.
    with pytest.raises(ValueError, match="Z has 3 covariate rows for 2 times"):
        issue_model.cb(
            [2.0, 5.0], _ISSUE_ROWS, method=method, n_boot=4, random_state=1
        )


@pytest.mark.parametrize("how", ["formula", "Z_cols", "DataFrame"])
def test_2043_a_coefficient_fixed_by_its_column_is_refitted(how):
    """Every refit failed ("Unknown parameter(s) ['load']"), and the bound
    raised numpy's reshape error. The refits are those of the same fit
    from arrays, whose coefficient is ``coef_0``."""
    rng = np.random.default_rng(2043)
    frame = pd.DataFrame(rng.normal(size=(40, 2)), columns=["load", "heat"])
    frame["t"] = 10 * rng.weibull(2, 40)
    fixed = {"load": 0.1}
    columns = frame[["load", "heat"]]
    if how == "DataFrame":
        named = sp.WeibullPH.fit(frame["t"].values, columns, fixed=fixed)
    else:
        covariates = (
            {"formula": "load + heat"}
            if how == "formula"
            else {"Z_cols": ["load", "heat"]}
        )
        named = sp.WeibullPH.fit_from_df(
            frame, x_col="t", fixed=fixed, **covariates
        )
    plain = sp.WeibullPH.fit(
        frame["t"].values, columns.values, fixed={"coef_0": 0.1}
    )
    asked = dict(method="bootstrap", n_boot=20, random_state=1)
    np.testing.assert_allclose(
        named.param_cb("beta", **asked),
        plain.param_cb("beta", **asked),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        named.quantile_cb(0.1, [0.5, 0.0], **asked),
        plain.quantile_cb(0.1, [0.5, 0.0], **asked),
        rtol=1e-6,
    )
