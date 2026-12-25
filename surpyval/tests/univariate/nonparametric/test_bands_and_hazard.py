import json
import warnings

import numpy as np
import pytest
from scipy import linalg
from scipy.stats import kstwobign, norm

import surpyval
import surpyval as sp
from surpyval import KaplanMeier
from surpyval.tests._helpers import (
    TURNBULL_MIXED_CENSORING,
    fit_turnbull_quietly,
    small_kaplan_meier,
)
from surpyval.univariate.nonparametric.nonparametric import NonParametric


def _censored_model():
    x = np.array([4.0, 7, 9, 13, 16, 21, 28, 33, 41, 50])
    c = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 0])
    return surpyval.KaplanMeier.fit(x, c=c)


def test_hall_wellner_critical_value_approaches_kolmogorov():
    # Over the whole [0, 1] interval the supremum of |Brownian bridge|
    # has the Kolmogorov distribution; its 0.95 quantile is ~1.358.
    cv = NonParametric._band_critical_value(
        1e-4, 1 - 1e-4, 0.05, standardized=False
    )
    assert np.isclose(cv, 1.358, atol=0.001)


def test_band_contains_pointwise_bounds():
    model = _censored_model()
    pw = model.cb(model.x)
    for method in ["hall-wellner", "nair"]:
        # On the pointwise bounds' (log(-log)) scale: the default arcsine
        # band (#390) is on another, so it need not contain them.
        band = model.band(method=method, bound_type="log-log")
        finite = np.isfinite(band[:, 0]) & np.isfinite(pw[:, 0])
        assert np.all(band[finite, 0] <= pw[finite, 0] + 1e-9)
        assert np.all(band[finite, 1] >= pw[finite, 1] - 1e-9)


def test_band_reproducible_with_fixed_seed():
    model = _censored_model()
    assert np.allclose(model.band(), model.band(), equal_nan=True)


def test_band_normal_bound_type_shape():
    model = _censored_model()
    band = model.band(bound_type="plain")
    assert band.shape == (model.x.size, 2)


def test_band_invalid_args():
    model = _censored_model()
    with pytest.raises(ValueError):
        model.band(method="nope")
    with pytest.raises(ValueError):
        model.band(bound_type="regular")


def test_band_fit_from_ecdf_raises():
    model = NonParametric.fit_from_ecdf(
        np.array([1.0, 2, 3]), np.array([0.9, 0.5, 0.1])
    )
    with pytest.raises(ValueError, match="variance"):
        model.band()


def test_band_simultaneous_coverage():
    # The whole-curve coverage of the band should be close to nominal,
    # and markedly better than the pointwise bounds which are not
    # designed for simultaneous coverage.
    rng = np.random.default_rng(3)
    n, reps = 50, 150
    pw_cover = 0
    band_cover = 0
    for _ in range(reps):
        x = rng.exponential(1.0, n)
        cens = rng.exponential(2.0, n)
        obs = np.minimum(x, cens)
        c = (x > cens).astype(int)
        model = surpyval.KaplanMeier.fit(obs, c=c)
        grid = model.x
        S_true = np.exp(-grid)
        pw = model.cb(grid)
        band = model.band()
        f = np.isfinite(band[:, 0])
        pw_cover += np.all((pw[f, 0] <= S_true[f]) & (S_true[f] <= pw[f, 1]))
        band_cover += np.all(
            (band[f, 0] <= S_true[f]) & (S_true[f] <= band[f, 1])
        )
    assert band_cover / reps > 0.88
    assert band_cover / reps > pw_cover / reps


def test_smoothed_hazard_recovers_constant():
    rng = np.random.default_rng(4)
    x = rng.exponential(1.0, 2000)
    model = surpyval.NelsonAalen.fit(x)
    h = model.smoothed_hf([0.3, 0.6, 1.0, 1.5], bandwidth=0.5)
    assert np.allclose(h, 1.0, atol=0.15)


def test_smoothed_hazard_recovers_linear_weibull():
    # Weibull with shape 2 has hazard h(t) = 2t.
    x = surpyval.Weibull.random(4000, 1.0, 2.0)
    model = surpyval.NelsonAalen.fit(x)
    t = np.array([0.5, 1.0, 1.5])
    h = model.smoothed_hf(t, bandwidth=0.3)
    assert np.allclose(h, 2 * t, rtol=0.15)


def test_smoothed_hazard_nan_outside_range():
    model = surpyval.NelsonAalen.fit(np.array([1.0, 2, 3, 4, 5]))
    h = model.smoothed_hf([-1.0, 1e6])
    assert np.isnan(h).all()


def test_smoothed_hazard_bad_bandwidth():
    model = surpyval.NelsonAalen.fit(np.array([1.0, 2, 3]))
    with pytest.raises(ValueError):
        model.smoothed_hf([2.0], bandwidth=-1)


# ---------------------------------------------------------------------------
# #420: the band's critical value at a large ``alpha_ci``;
# #390: the equal precision band starts at the first event and
# the arcsine band is Klein and Moeschberger's.
# ---------------------------------------------------------------------------


def test_critical_value_at_alpha_ci_near_one_is_bounded():
    # 1 - 1e-6 used to ask for a 158 TiB grid; the critical value of the
    # equal precision band over a narrow range is small but not zero.
    c = NonParametric._band_critical_value(0.3, 0.31, 1 - 1e-6, True)
    assert 0 < c < 0.1


def test_critical_value_decreases_with_alpha_ci():
    c = [
        NonParametric._band_critical_value(0.3, 0.31, alpha, False)
        for alpha in (0.05, 0.5, 0.99)
    ]
    assert c[0] > c[1] > c[2] > 0


@pytest.mark.parametrize("alpha_ci", [0.0, 1.0, -0.1, 1.5, np.nan])
def test_band_refuses_alpha_ci_outside_the_open_unit_interval(alpha_ci):
    model = sp.KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8])
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        model.band(alpha_ci=alpha_ci)


def _censored_weibull(seed, n):
    true = sp.Weibull.from_params([10.0, 1.5])
    rng = np.random.default_rng(seed)
    t = true.qf(rng.uniform(size=n))
    cens = rng.uniform(0, 25, n)
    x, c = np.minimum(t, cens), (cens < t).astype(int)
    return true, sp.KaplanMeier.fit(x, c=c)


def test_equal_precision_band_covers_a_from_a_tenth_to_nine_tenths():
    # #390: the equal precision band's standardized boundary is unbounded
    # as a = N sigma^2 / (1 + N sigma^2) nears 0 or 1, and there the
    # estimate rests on a few failures or a few at risk; over the first to
    # the last event it covered 0.87-0.89 for 0.95 (log(-log) scale) and
    # 0.93 (arcsine). By default it now covers 0.1 <= a <= 0.9, NaN
    # outside; the Hall-Wellner band still covers every event.
    _, model = _censored_weibull(3, 60)
    N = 60.0
    a = N * model.greenwood / (1 + N * model.greenwood)
    with np.errstate(all="ignore"):
        valid = np.isfinite(a) & (a > 0) & (model.R > 0) & (model.R < 1)
    inside = valid & (a >= 0.1) & (a <= 0.9)
    assert inside.any() and (valid & ~inside).any()
    for bound_type in ("arcsine", "log-log", "plain"):
        nair = model.band(method="nair", bound_type=bound_type)
        assert np.isfinite(nair[inside]).all()
        assert np.isnan(nair[~inside]).all()
        hw = model.band(bound_type=bound_type)
        assert np.isfinite(hw[valid]).all()
    # Its critical value is that of the range it covers.
    crit = NonParametric._band_critical_value(
        a[inside].min(), a[inside].max(), 0.05, True
    )
    half = crit * np.sqrt(model.greenwood[inside])
    R = model.R[inside]
    np.testing.assert_allclose(
        model.band(method="nair", bound_type="plain")[inside],
        np.c_[R - half * R, R + half * R],
        rtol=1e-12,
    )


def test_band_x_range_sets_the_times_it_covers():
    # x_range = (t_L, t_U): the band over those times, its critical value
    # from a at both ends, NaN outside; for the equal precision band it
    # can reach the first event, as Klein and Moeschberger's t_L can.
    _, model = _censored_weibull(3, 60)
    first, last = model.x[0], model.x[-1]
    t_l, t_u = np.quantile(model.x, [0.3, 0.6])
    q = np.array([first, t_l, (t_l + t_u) / 2, t_u, last])
    for method in ("hall-wellner", "nair"):
        band = model.band(q, method=method, x_range=(t_l, t_u))
        assert np.isnan(band[[0, 4]]).all()
        assert np.isfinite(band[1:4]).all()
        # A narrower range needs a smaller critical value.
        wide = model.band(q, method=method, x_range=(first, last))
        assert np.all(band[1:4, 0] > wide[1:4, 0])
        assert np.isfinite(wide[0]).all()
    for bad in [(5.0, 1.0), (1.0,), "ab", 3.0]:
        with pytest.raises(ValueError, match="'x_range' must be"):
            model.band(x_range=bad)
    with pytest.raises(ValueError, match="no observations in x_range"):
        model.band(x_range=(-5.0, -1.0))


def test_equal_precision_band_with_no_a_in_range_says_so():
    # One failure among 30: a = 1/30 at most, below the default range.
    x = np.arange(1.0, 31.0)
    c = np.ones(30, int)
    c[0] = 0
    model = sp.KaplanMeier.fit(x, c=c)
    with pytest.raises(ValueError, match="x_range, or use the Hall-Wellner"):
        model.band(method="nair")
    assert np.isfinite(model.band(method="nair", x_range=(1, 30))[0]).all()


def test_equal_precision_band_old_default_missed_the_first_event():
    # #390: on the log(-log) scale over the first to the last event (the
    # default until v0.22) the band pulled the cumulative hazard at the
    # first event down by a factor e^-c (c ~ 3.2, to 4% of 1/n), and a
    # first failure early enough for its step to be far from normal
    # escaped it: here the true sf at the first event, 0.99974, is above
    # the band's upper end, 0.99920. On the arcsine scale the band
    # reaches 1 there; by default it does not claim the first events at
    # all (a < 0.1).
    true, model = _censored_weibull(21, 50)
    first = model.x[0]
    full = (first, model.x[-1])
    old = model.band(first, method="nair", bound_type="log-log", x_range=full)
    assert true.sf(first) > old[1]
    lower, upper = model.band(first, method="nair", x_range=full)
    assert lower <= true.sf(first) <= upper
    assert np.isnan(model.band(first, method="nair")).all()


@pytest.mark.parametrize("method", ["hall-wellner", "nair"])
def test_arcsine_band_is_klein_and_moeschberger(method):
    # Klein and Moeschberger (2003), Section 4.4: sin^2 of arcsin(sqrt(S))
    # -+ half the band's half width (c sigma for equal precision,
    # c (1 + N sigma^2) / sqrt(N) for Hall-Wellner, sigma^2 the Greenwood
    # sum) times sqrt(S / (1 - S)), cut at 0 and pi / 2.
    x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    c = [0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
    model = sp.KaplanMeier.fit(x, c=c)
    R, s2, N = model.R, model.greenwood, 10.0
    valid = np.isfinite(s2) & (s2 > 0) & (R > 0) & (R < 1)
    a = N * s2 / (1 + N * s2)
    crit = NonParametric._band_critical_value(
        a[valid].min(), a[valid].max(), 0.05, method == "nair"
    )
    if method == "nair":
        half = crit * np.sqrt(s2)
    else:
        half = crit * (1 + N * s2) / np.sqrt(N)
    with np.errstate(all="ignore"):
        d = 0.5 * half * np.sqrt(R / (1 - R))
        angle = np.arcsin(np.sqrt(R))
    want = np.c_[
        np.sin(np.maximum(angle - d, 0)) ** 2,
        np.sin(np.minimum(angle + d, np.pi / 2)) ** 2,
    ]
    want[~valid] = np.nan
    band = model.band(method=method)
    np.testing.assert_allclose(band, want, rtol=1e-12, equal_nan=True)
    assert np.all(band[valid] >= 0) and np.all(band[valid] <= 1)


def test_band_over_a_single_time_is_the_pointwise_arcsine_interval():
    # One failure, then censoring: the supremum is one normal variable, so
    # both bands reduce to the pointwise interval on their scale.
    model = sp.KaplanMeier.fit([1.0, 2, 3, 4], c=[0, 1, 1, 1])
    S, s2 = 0.75, 1 / 12
    z = 1.959963984540054
    d = 0.5 * z * np.sqrt(s2) * np.sqrt(S / (1 - S))
    angle = np.arcsin(np.sqrt(S))
    want = [np.sin(angle - d) ** 2, min(np.sin(angle + d) ** 2, 1.0)]
    for method in ("hall-wellner", "nair"):
        np.testing.assert_allclose(
            model.band([1, 2.5], method=method), [want, want], atol=1e-6
        )


@pytest.mark.parametrize("bound_type", ["arcsine", "log-log"])
def test_band_over_a_single_time_is_the_pointwise_bound_on_its_scale(
    bound_type,
):
    # The bands and the pointwise bounds form their arcsine and log(-log)
    # intervals with the same transforms; over a single time a band's
    # critical value is the normal deviate, so it is the pointwise bound.
    model = sp.KaplanMeier.fit([1.0, 2, 3, 4], c=[0, 1, 1, 1])
    cb = model.cb([1.0, 2.5], bound_type=bound_type)
    for method in ("hall-wellner", "nair"):
        band = model.band([1.0, 2.5], method=method, bound_type=bound_type)
        np.testing.assert_allclose(band, cb, atol=1e-6)


def test_band_refuses_an_unknown_bound_type_naming_the_choices():
    model = sp.KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8])
    with pytest.raises(ValueError, match="'arcsine', 'log-log' or 'plain'"):
        model.band(bound_type="log")


# ---------------------------------------------------------------------------
# ``smoothed_hf`` works on Turnbull models (they carry ``H``).
# ---------------------------------------------------------------------------


class TestSmoothedHazard:
    @pytest.mark.parametrize(
        "estimator", ["Kaplan-Meier", "Nelson-Aalen", "Fleming-Harrington"]
    )
    def test_smoothed_hf_on_turnbull(self, estimator):
        model = fit_turnbull_quietly(
            **TURNBULL_MIXED_CENSORING, turnbull_estimator=estimator
        )
        with np.errstate(divide="ignore"):
            np.testing.assert_allclose(model.H, -np.log(model.R))
        h = model.smoothed_hf([4.0, 7.0, 10.0], bandwidth=3)
        assert np.isfinite(h).all() and (h >= 0).all()

    def test_matches_kaplan_meier_on_right_censored_data(self):
        x = [1, 2, 3, 4, 5, 6, 7, 8]
        c = [0, 1, 0, 0, 1, 0, 0, 1]
        tb = fit_turnbull_quietly(x=x, c=c, turnbull_estimator="Kaplan-Meier")
        km = KaplanMeier.fit(x=x, c=c)
        t = [2.0, 4.0, 6.0]
        np.testing.assert_allclose(
            tb.smoothed_hf(t, bandwidth=2),
            km.smoothed_hf(t, bandwidth=2),
            atol=1e-9,
        )

    def test_restored_legacy_turnbull_dict(self):
        # Turnbull models serialised before they carried H stored it as
        # None; the restored model still supports smoothed_hf.
        model = fit_turnbull_quietly(
            **TURNBULL_MIXED_CENSORING, turnbull_estimator="Kaplan-Meier"
        )
        payload = model.to_dict()
        payload["H"] = None
        restored = NonParametric.from_dict(payload)
        np.testing.assert_allclose(
            restored.smoothed_hf([4.0, 7.0], bandwidth=3),
            model.smoothed_hf([4.0, 7.0], bandwidth=3),
        )


# ---------------------------------------------------------------------------
# The band critical values; ``smoothed_hf``'s default bandwidth
# on one value.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2])
def test_hall_wellner_critical_value_is_kolmogorov_over_whole_range(alpha):
    cv = NonParametric._band_critical_value(0.0, 1.0, alpha, False)
    assert cv == pytest.approx(kstwobign.ppf(1 - alpha), abs=1e-6)


def test_band_critical_values_at_a_single_point():
    z = norm.ppf(0.975)
    hw = NonParametric._band_critical_value(0.3, 0.3, 0.05, False)
    assert hw == pytest.approx(z * np.sqrt(0.3 * 0.7), rel=1e-4)
    ep = NonParametric._band_critical_value(0.3, 0.3, 0.05, True)
    assert ep == pytest.approx(z, rel=1e-4)


def test_band_critical_values_are_symmetric_in_a():
    # B(a) and B(1 - a) have the same law.
    for standardized in (False, True):
        lo = NonParametric._band_critical_value(0.05, 0.4, 0.05, standardized)
        hi = NonParametric._band_critical_value(0.6, 0.95, 0.05, standardized)
        assert lo == pytest.approx(hi, rel=1e-8)


def test_equal_precision_critical_value():
    # Klein & Moeschberger table C.4 range; Miller-Siegmund's
    # approximation gives a tail of about 0.05 here too.
    cv = NonParametric._band_critical_value(0.1, 0.9, 0.05, True)
    assert cv == pytest.approx(3.052, abs=2e-3)


def test_band_on_a_narrow_range_does_not_crash():
    one_event = sp.KaplanMeier.fit([1, 2, 3], c=[0, 1, 1]).band()
    assert np.isfinite(one_event).all()
    x = np.r_[[1, 2, 3], np.full(10000, 10)]
    c = np.r_[[0, 0, 0], np.ones(10000, int)]
    band = sp.KaplanMeier.fit(x, c=c).band()
    assert np.isfinite(band[:3]).all()


def test_band_sim_arguments_are_removed():
    with pytest.raises(TypeError, match="n_sims"):
        small_kaplan_meier().band(n_sims=100)


def test_smoothed_hf_default_bandwidth_on_one_value():
    model = sp.KaplanMeier.fit([2, 2, 2])
    with pytest.raises(ValueError, match="single distinct value"):
        model.smoothed_hf([2])


# ---------------------------------------------------------------------------
# #590: the band's critical value is found once per range and level, and its
# search evaluates the non-crossing probability once per candidate value.
# ---------------------------------------------------------------------------


def test_590_band_critical_value_is_found_once_per_model(monkeypatch):
    from surpyval.univariate.nonparametric import _bands

    searches = []
    real_brentq = _bands.brentq

    def counted(*args, **kwargs):
        searches.append(args[1:3])
        return real_brentq(*args, **kwargs)

    monkeypatch.setattr(_bands, "brentq", counted)
    model = surpyval.KaplanMeier.fit(
        [1.3, 2.2, 2.9, 3.4, 4.1, 5.0, 5.8, 6.6, 7.7, 8.1, 9.9],
        c=[0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    )
    first = model.band()
    assert len(searches) == 1
    # Other scales and times share the critical value: no new search
    again = model.band()
    model.band(bound_type="log-log")
    model.band([2.0, 6.0], bound_type="plain")
    assert len(searches) == 1
    np.testing.assert_array_equal(first, again)
    # The equal precision band's own value is one more search
    model.band(method="nair", x_range=(2.0, 8.0))
    model.band(method="nair", x_range=(2.0, 8.0), bound_type="log-log")
    assert len(searches) == 2


@pytest.mark.parametrize("standardized", [False, True])
def test_590_band_search_evaluates_each_value_once(monkeypatch, standardized):
    # The root search started from the two ends of the bracket, both
    # already evaluated by the climb to it: each cost a full pass over the
    # time grid again.
    # (The band imports scipy.stats where it uses it, #470)
    import scipy.stats

    calls = []

    class CountedNorm:
        def __getattr__(self, name):
            return getattr(norm, name)

        def pdf(self, x, scale):
            calls.append((float(np.ravel(x)[-1]), float(scale)))
            return norm.pdf(x, scale=scale)

    if not standardized:
        monkeypatch.setattr(scipy.stats, "norm", CountedNorm())
    else:
        # The equal precision value's grid is its own function (#1640):
        # count its calls, by c.
        from surpyval.univariate.nonparametric import _bands

        grid = _bands._equal_precision_stays_below

        def counted(c, *args, **kwargs):
            calls.append((float(c),))
            return grid(c, *args, **kwargs)

        monkeypatch.setattr(_bands, "_equal_precision_stays_below", counted)
    # A range no other test asks for, so nothing is cached yet
    crit = NonParametric._band_critical_value(
        0.1234, 0.8765, 0.05, standardized
    )
    assert np.isfinite(crit)
    assert len(calls) > 3
    assert len(set(calls)) == len(calls)


# ---------------------------------------------------------------------------
# #1640: the one-sided bands, the bands on ff and Hf, and 'equal-precision'.
# ---------------------------------------------------------------------------

# Klein and Moeschberger (2003), Appendix C, as printed: Table C.3, the
# equal precision band's c_alpha(a_L, a_U), and Table C.4, the
# Hall-Wellner band's k_alpha(a_L, a_U); alpha 0.10, 0.05, 0.01.
KM_TABLE_C3 = {
    (0.1, 0.6): (2.5965, 2.8826, 3.4418),
    (0.1, 0.9): (2.7844, 3.0542, 3.5881),
    (0.2, 0.8): (2.6186, 2.9029, 3.4593),
    (0.02, 0.98): (2.9919, 3.2428, 3.7481),
}
KM_TABLE_C4 = {
    (0.1, 0.6): (1.1812, 1.3211, 1.5996),
    (0.1, 0.9): (1.2238, 1.3581, 1.6276),
    (0.2, 0.8): (1.2192, 1.3554, 1.6268),
    (0.0, 1.0): (1.2239, 1.3581, 1.6276),
}
KM_ALPHAS = (0.10, 0.05, 0.01)


@pytest.mark.parametrize("a_range", list(KM_TABLE_C4))
def test_hall_wellner_critical_values_are_klein_and_moeschberger_c4(a_range):
    for alpha, k in zip(KM_ALPHAS, KM_TABLE_C4[a_range]):
        cv = NonParametric._band_critical_value(*a_range, alpha, False)
        assert cv == pytest.approx(k, abs=1e-4)


@pytest.mark.parametrize("a_range", list(KM_TABLE_C3))
def test_equal_precision_critical_values_against_klein_and_moeschberger_c3(
    a_range,
):
    # The computed values are within 0.4% of Table C.3, not to its four
    # decimals: (0.02, 0.98) at 0.10 is 2.98004 against the table's 2.9919,
    # and at 0.05 3.23543 against 3.2428. The table is taken as the one in
    # error: the grid of 64 and 128 steps, spacings 0.005 and 0.0025, each
    # extrapolated, agrees with ours to 3e-9 in P(inside), which it puts
    # at 0.95105 at the table's 3.2428; the exact Monte Carlo of the
    # calibration study's design (10^6 paths, se 0.0002) gives 0.9503 at
    # 3.2355 and 0.9509 at 3.2428; and Klein and Moeschberger's own
    # Miller-Siegmund approximation (their Theoretical Note 2) gives a tail
    # of 0.0500 at 3.2428, so the table looks to be that approximation.
    for alpha, c in zip(KM_ALPHAS, KM_TABLE_C3[a_range]):
        cv = NonParametric._band_critical_value(*a_range, alpha, True)
        assert cv == pytest.approx(c, rel=4e-3)


def test_two_sided_equal_precision_value_over_a_short_range():
    # #1640: the old grid in u = W / (c sqrt(t)) gave 1.8126581 here (3e-5
    # high, its chord's and its grid's errors). An independent computation
    # (a finer grid, 64 and 128 steps, spacings 0.005 and 0.0025, each
    # extrapolated) puts P(inside) at 1.8126030 at 0.8999999941.
    cv = NonParametric._band_critical_value(0.3, 0.31, 0.1, True)
    assert cv == pytest.approx(1.8126030, abs=2e-7)


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2, 0.7])
def test_one_sided_hall_wellner_over_the_whole_range_is_closed_form(alpha):
    # P(sup B <= c) = 1 - exp(-2 c^2) over [0, 1].
    cv = NonParametric._band_critical_value(0.0, 1.0, alpha, False, False)
    assert cv == pytest.approx(np.sqrt(np.log(1 / alpha) / 2), rel=1e-10)


@pytest.mark.parametrize("a_range", [(0.1, 0.9), (0.3, 0.31), (0.02, 0.98)])
def test_one_sided_equal_precision_at_level_zero_is_slepian(a_range):
    # The standardized bridge is a stationary Ornstein-Uhlenbeck process
    # in log t, t = a / (1 - a), whose chance of staying below 0 is
    # arcsin(sqrt(t_L / t_U)) / pi (Slepian, 1962): at that level the
    # critical value is 0.
    t_l, t_u = (a / (1 - a) for a in a_range)
    p = np.arcsin(np.sqrt(t_l / t_u)) / np.pi
    from surpyval.univariate.nonparametric._bands import (
        _equal_precision_stays_below,
    )

    assert _equal_precision_stays_below(0.0, t_l, t_u) == pytest.approx(
        p, abs=1e-8
    )
    cv = NonParametric._band_critical_value(*a_range, 1 - p, True, False)
    assert cv == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("width", [1e-10, 1e-6, 1e-4, 1e-3, 1e-2])
@pytest.mark.parametrize("standardized", [False, True])
def test_one_sided_critical_value_over_a_short_range(width, standardized):
    # The review of #1640: a range too short for the grid (steps narrower
    # than its spacing) sent the equal precision search climbing for ever,
    # and a Hall-Wellner range of 1e-10 failed the root bracket. The value
    # rises from the single point's as the range widens.
    one = NonParametric._band_critical_value(
        0.3, 0.3 + width, 0.05, standardized, False
    )
    point = norm.ppf(0.95) * (1.0 if standardized else np.sqrt(0.21))
    assert point - 1e-9 <= one
    wider = NonParametric._band_critical_value(
        0.3, 0.3 + 2 * width, 0.05, standardized, False
    )
    assert one <= wider + 1e-9


def test_one_sided_critical_values_at_a_single_point():
    z = norm.ppf(0.95)
    hw = NonParametric._band_critical_value(0.3, 0.3, 0.05, False, False)
    assert hw == pytest.approx(z * np.sqrt(0.3 * 0.7), rel=1e-12)
    ep = NonParametric._band_critical_value(0.3, 0.3, 0.05, True, False)
    assert ep == pytest.approx(z, rel=1e-12)


@pytest.mark.parametrize("standardized", [False, True])
@pytest.mark.parametrize("a_range", [(0.1, 0.6), (0.1, 0.9), (0.2, 0.8)])
def test_one_sided_critical_value_is_between_two_sided_ones(
    a_range, standardized
):
    # P(sup |B| > c) is at most 2 P(sup B > c) and at least P(sup B > c),
    # so c_1(alpha) lies between c_2(2 alpha) and c_2(alpha); the gap to
    # c_2(2 alpha) is the chance of crossing both sides, which is tiny at
    # these levels. Checked against Table C.4 too (k_.10, four decimals).
    one = NonParametric._band_critical_value(
        *a_range, 0.05, standardized, False
    )
    two_10 = NonParametric._band_critical_value(*a_range, 0.1, standardized)
    two_05 = NonParametric._band_critical_value(*a_range, 0.05, standardized)
    assert two_10 - 1e-7 <= one < two_05
    assert one == pytest.approx(two_10, rel=5e-4)
    if not standardized:
        assert one == pytest.approx(KM_TABLE_C4[a_range][0], abs=1e-4)


def _klein_moeschberger_all_group():
    # Klein and Moeschberger's Example 4.2: the disease-free survival of
    # the 38 ALL patients (their Table 4.3). The censored times are those
    # of the bmt data; at the times below only their places between the
    # events matter, which Table 4.3's risk sets fix.
    events = [1, 55, 74, 86, 104, 107, 109, 110, 122, 122, 129, 172, 192]
    events += [194, 230, 276, 332, 383, 418, 466, 487, 526, 609, 662]
    censored = [226, 530, 996, 1111, 1167, 1182, 1199, 1330, 1377, 1433]
    censored += [1462, 1496, 1602, 2081]
    x = np.r_[events, censored]
    c = np.r_[np.zeros(len(events)), np.ones(len(censored))]
    return sp.KaplanMeier.fit(x, c=c)


KM_TIMES = [100, 104, 107, 109, 110, 122, 129, 172, 192, 194, 230, 276]
KM_TIMES += [332, 383, 418, 466, 487, 526, 600]
# Their Table 4.5 (equal precision, c_.05(0.1, 0.6) = 2.8826) and Table 4.6
# (Hall-Wellner, k_.05(0.1, 0.6) = 1.3211): the linear, log-transformed and
# arcsine-transformed 95% bands over 100 <= t <= 600, as printed (the
# linear upper end cut at 1).
KM_TABLE_4_5 = {
    "plain": [
        (0.7511, 1.0000),
        (0.7104, 1.0000),
        (0.6715, 1.0000),
        (0.6345, 0.9971),
        (0.5990, 0.9800),
        (0.5310, 0.9426),
        (0.4983, 0.9227),
        (0.4669, 0.9015),
        (0.4359, 0.8799),
        (0.4059, 0.8573),
        (0.3749, 0.8333),
        (0.3447, 0.8087),
        (0.3151, 0.7833),
        (0.2862, 0.7572),
        (0.2582, 0.7304),
        (0.2310, 0.7026),
        (0.2045, 0.6743),
        (0.1787, 0.6451),
        (0.1787, 0.6451),
    ],
    "log-log": [
        (0.6246, 0.9740),
        (0.5992, 0.9619),
        (0.5719, 0.9485),
        (0.5452, 0.9339),
        (0.5188, 0.9184),
        (0.4666, 0.8848),
        (0.4410, 0.8670),
        (0.4162, 0.8485),
        (0.3917, 0.8294),
        (0.3678, 0.8097),
        (0.3431, 0.7886),
        (0.3187, 0.7672),
        (0.2951, 0.7451),
        (0.2719, 0.7224),
        (0.2496, 0.6993),
        (0.2280, 0.6753),
        (0.2069, 0.6510),
        (0.1865, 0.6259),
        (0.1865, 0.6259),
    ],
    "arcsine": [
        (0.7139, 0.9907),
        (0.6766, 0.9812),
        (0.6408, 0.9698),
        (0.6071, 0.9567),
        (0.5748, 0.9421),
        (0.5130, 0.9098),
        (0.4834, 0.8924),
        (0.4549, 0.8739),
        (0.4270, 0.8549),
        (0.3999, 0.8350),
        (0.3720, 0.8137),
        (0.3448, 0.7920),
        (0.3183, 0.7694),
        (0.2925, 0.7462),
        (0.2675, 0.7223),
        (0.2433, 0.6976),
        (0.2198, 0.6723),
        (0.1970, 0.6462),
        (0.1970, 0.6462),
    ],
}
KM_TABLE_4_6 = {
    "plain": [
        (0.6804, 1.0000),
        (0.6541, 1.0000),
        (0.6277, 1.0000),
        (0.6015, 1.0000),
        (0.5752, 1.0000),
        (0.5225, 0.9511),
        (0.4961, 0.9249),
        (0.4699, 0.8985),
        (0.4435, 0.8723),
        (0.4172, 0.8460),
        (0.3894, 0.8188),
        (0.3616, 0.7918),
        (0.3337, 0.7647),
        (0.3057, 0.7377),
        (0.2779, 0.7107),
        (0.2500, 0.6836),
        (0.2221, 0.6567),
        (0.1942, 0.6296),
        (0.1942, 0.6296),
    ],
    "log-log": [
        (0.3837, 0.9872),
        (0.4445, 0.9757),
        (0.4696, 0.9617),
        (0.4771, 0.9455),
        (0.4747, 0.9278),
        (0.4532, 0.8888),
        (0.4377, 0.8682),
        (0.4205, 0.8468),
        (0.4018, 0.8251),
        (0.3822, 0.8029),
        (0.3606, 0.7796),
        (0.3383, 0.7561),
        (0.3156, 0.7324),
        (0.2925, 0.7087),
        (0.2694, 0.6849),
        (0.2462, 0.6609),
        (0.2230, 0.6372),
        (0.2000, 0.6133),
        (0.2000, 0.6133),
    ],
    "arcsine": [
        (0.6050, 1.0000),
        (0.5966, 0.9971),
        (0.5824, 0.9869),
        (0.5652, 0.9723),
        (0.5459, 0.9550),
        (0.5034, 0.9152),
        (0.4810, 0.8939),
        (0.4582, 0.8718),
        (0.4349, 0.8492),
        (0.4114, 0.8262),
        (0.3864, 0.8021),
        (0.3612, 0.7779),
        (0.3359, 0.7535),
        (0.3104, 0.7290),
        (0.2851, 0.7046),
        (0.2599, 0.6799),
        (0.2347, 0.6555),
        (0.2097, 0.6310),
        (0.2097, 0.6310),
    ],
}


@pytest.mark.parametrize("bound_type", ["plain", "log-log", "arcsine"])
@pytest.mark.parametrize(
    "method, crit, table",
    [("nair", 2.8826, KM_TABLE_4_5), ("hall-wellner", 1.3211, KM_TABLE_4_6)],
)
def test_band_reproduces_klein_and_moeschberger_example_4_2(
    monkeypatch, method, crit, table, bound_type
):
    # Their bands use the critical value of (a_L, a_U) rounded to the
    # table's (0.1, 0.6); ours is of the range's own (0.105, 0.594). With
    # theirs, the bands are theirs to the rounding of the printed sigma^2
    # (about 3e-4).
    model = _klein_moeschberger_all_group()
    asked = []

    def theirs(a_l, a_u, alpha_ci, standardized, two_sided=True):
        asked.append((a_l, a_u, alpha_ci, standardized, two_sided))
        return crit

    monkeypatch.setattr(
        NonParametric, "_band_critical_value", staticmethod(theirs)
    )
    band = model.band(
        KM_TIMES, method=method, bound_type=bound_type, x_range=(100, 600)
    )
    a_l, a_u, alpha_ci, standardized, two_sided = asked[0]
    assert (round(a_l, 1), round(a_u, 1)) == (0.1, 0.6)
    assert (alpha_ci, standardized, two_sided) == (0.05, method == "nair", 1)
    np.testing.assert_allclose(
        np.minimum(band, 1.0), table[bound_type], atol=4e-4
    )


def test_band_of_klein_and_moeschberger_example_4_2_by_its_own_range():
    # Unpatched, the band takes the critical value of its own range,
    # (0.105, 0.594), inside the table's (0.1, 0.6): a smaller value, so a
    # band inside theirs.
    model = _klein_moeschberger_all_group()
    for method, table in (
        ("hall-wellner", KM_TABLE_4_6),
        ("nair", KM_TABLE_4_5),
    ):
        band = model.band(KM_TIMES, method=method, x_range=(100, 600))
        want = np.asarray(table["arcsine"])
        assert np.all(band[:, 0] >= want[:, 0] - 4e-4)
        assert np.all(band[:, 1] <= want[:, 1] + 4e-4)


@pytest.mark.parametrize("method", ["hall-wellner", "nair"])
@pytest.mark.parametrize("bound_type", ["arcsine", "log-log", "plain"])
def test_one_sided_band_is_the_two_sided_band_with_the_one_sided_value(
    method, bound_type
):
    model = _klein_moeschberger_all_group()
    kw = dict(method=method, bound_type=bound_type, x_range=(100, 600))
    lower = model.band(KM_TIMES, bound="lower", **kw)
    upper = model.band(KM_TIMES, bound="upper", **kw)
    two = model.band(KM_TIMES, **kw)
    two_10 = model.band(KM_TIMES, alpha_ci=0.1, **kw)
    assert lower.shape == upper.shape == (len(KM_TIMES),)
    # Inside the two-sided band at 0.05, and outside it at 0.10 (or on
    # it: the two values differ by the chance of crossing both sides).
    assert np.all(lower >= two[:, 0]) and np.all(upper <= two[:, 1])
    assert np.all(lower <= two_10[:, 0] + 1e-6)
    assert np.all(upper >= two_10[:, 1] - 1e-6)


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize("bound_type", ["arcsine", "log-log"])
def test_band_on_ff_and_Hf_is_the_sf_band_mapped(bound, bound_type):
    model = _klein_moeschberger_all_group()
    sf = model.band(KM_TIMES, bound_type=bound_type)
    other = {"lower": "upper", "upper": "lower"}.get(bound, bound)
    sf_side = model.band(KM_TIMES, bound_type=bound_type, bound=other)
    for on, g in (("ff", lambda s: 1 - s), ("Hf", lambda s: -np.log(s))):
        got = model.band(KM_TIMES, bound_type=bound_type, on=on, bound=bound)
        want = g(sf[:, ::-1]) if bound == "two-sided" else g(sf_side)
        np.testing.assert_allclose(got, want, rtol=1e-14)
    np.testing.assert_array_equal(
        model.band(KM_TIMES, on="F", bound=bound),
        model.band(KM_TIMES, on="ff", bound=bound),
    )


def test_log_log_band_on_Hf_is_bie_borgan_and_liestol_log_band():
    # On a Nelson-Aalen model the band of H on the log scale, H exp(+-
    # c sigma_H / H) (Klein and Moeschberger (4.3.5) with c for z), is the
    # log(-log) band of S mapped by -log.
    model = sp.NelsonAalen.fit(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], c=[0, 1, 0, 0, 1, 0, 0, 1, 0, 0]
    )
    band = model.band(method="nair", bound_type="log-log", on="Hf")
    valid = np.isfinite(band[:, 0])
    H = -np.log(model.R[valid])
    a = model.greenwood * 10 / (1 + model.greenwood * 10)
    crit = NonParametric._band_critical_value(
        a[valid].min(), a[valid].max(), 0.05, True
    )
    phi = np.exp(crit * np.sqrt(model.greenwood[valid]) / H)
    np.testing.assert_allclose(band[valid], np.c_[H / phi, H * phi])


def test_band_on_Hf_refuses_the_plain_scale_naming_the_others():
    model = _klein_moeschberger_all_group()
    with pytest.raises(ValueError, match="bound_type='arcsine'.*'log-log'"):
        model.band(on="Hf", bound_type="plain")
    with pytest.raises(ValueError, match="'on'"):
        model.band(on="hf")
    with pytest.raises(ValueError, match="'bound'"):
        model.band(bound="both")


def test_equal_precision_is_nair():
    model = _klein_moeschberger_all_group()
    for bound in ("two-sided", "lower"):
        np.testing.assert_array_equal(
            model.band(KM_TIMES, method="equal-precision", bound=bound),
            model.band(KM_TIMES, method="nair", bound=bound),
        )


def _equal_precision_on_a_grid(c, t_l, t_u, two_sided):
    """P(the standardized bridge stays below c, or within +-c) stepped
    through log time: its density on a grid, each step weighted by the
    chance of not touching the chord of the boundary between two grid
    points, extrapolated in the grid's spacing and in the step. The method
    of 0.33 and 0.34 (their settings: a grid four times finer moved P by
    under 3.3e-9), which shares nothing with the eigenfunction sum."""
    r = t_u / t_l
    q_max = 1.0 + min(0.02, 0.1 * c**2) if two_sided else 1.02
    n = max(8, int(np.ceil(np.log(r) / np.log(q_max))))

    def on_grid(h, steps):
        q = r ** (1.0 / steps)
        lo = -c if two_sided else min(c, 0.0) - 8.5
        y = np.linspace(lo, c, int(np.ceil((c - lo) / h)) + 1)
        w = np.full(y.size, y[1] - y[0])
        w[[0, -1]] *= 0.5
        s = np.sqrt((q - 1.0) / q)
        K = norm.pdf((y[None, :] - y[:, None] / np.sqrt(q)) / s) / s
        A = 2.0 * np.sqrt(q) / (q - 1.0)
        K *= -np.expm1(-A * np.outer(c - y, c - y))
        if two_sided:
            K *= -np.expm1(-A * np.outer(c + y, c + y))
        K *= w[:, None]
        g = norm.pdf(y)
        for _ in range(steps):
            g = g @ K
        return float(g @ w)

    q2 = r ** (0.5 / n)
    h = min(0.01, 0.25 * np.sqrt((q2 - 1.0) / q2))
    if two_sided:
        h = min(h, c / 25.0)

    def in_h(steps):
        return (4.0 * on_grid(h / 2, steps) - on_grid(h, steps)) / 3.0

    return (4.0 * in_h(2 * n) - in_h(n)) / 3.0


@pytest.mark.parametrize(
    "a_range, c, two_sided",
    [
        ((0.3, 0.31), 1.8126030, True),
        ((0.3, 0.31), 1.8126030, False),
        ((0.1, 0.6), 2.8872898, True),
        ((0.1, 0.6), 2.6, False),
        ((0.1, 0.6), 0.7, True),
        ((0.02, 0.95), -1.0, False),
    ],
)
def test_equal_precision_probability_against_a_grid_in_time(
    a_range, c, two_sided
):
    # #1677: the eigenfunction sum against the grid it replaced, within
    # the check that grid was held to (3.4e-9 at most here).
    from surpyval.univariate.nonparametric import _bands

    t_l, t_u = (a / (1 - a) for a in a_range)
    p = _bands._equal_precision_stays_below(c, t_l, t_u, two_sided)
    grid = _equal_precision_on_a_grid(c, t_l, t_u, two_sided)
    assert abs(p - grid) < 1e-8


@pytest.mark.parametrize("two_sided", [False, True])
@pytest.mark.parametrize("log_ratio", [1e-9, 1e-4, 0.02, 0.5, 4.0, 50.0])
def test_equal_precision_probability_has_enough_basis_functions(
    monkeypatch, log_ratio, two_sided
):
    # #1677: more basis functions, and a strip further from the boundary,
    # leave P where it was, over any range.
    from surpyval.univariate.nonparametric import _bands

    levels = (0.3, 1.5, 3.0, 6.5) if two_sided else (-3.0, 0.0, 2.0, 6.5)

    def p():
        return [
            _bands._equal_precision_stays_below(
                c, 1.0, np.exp(log_ratio), two_sided
            )
            for c in levels
        ]

    now = p()
    monkeypatch.setattr(_bands, "_EP_BASIS", 260)
    monkeypatch.setattr(_bands, "_EP_REACH", 16.0)
    np.testing.assert_allclose(now, p(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("c", [0.5, 1.0, 2.0])
def test_equal_precision_probability_over_a_very_short_range(c):
    # #1677: over a range of length S in log t the process is a Brownian
    # motion, whose maximum has mean sqrt(2 S / pi), so P(stays below c) is
    # Phi(c) - phi(c) sqrt(2 S / pi) and terms in S. (The chord used here
    # before was 6.1e-6 too high at S = 1e-9 and c = 1: its quadrature
    # missed the boundary's layer.)
    from surpyval.univariate.nonparametric._bands import (
        _equal_precision_stays_below,
    )

    S = 1e-9
    p = _equal_precision_stays_below(c, 1.0, np.exp(S))
    lost = norm.pdf(c) * np.sqrt(2 * S / np.pi)
    assert p == pytest.approx(norm.cdf(c) - lost, abs=S)


@pytest.mark.parametrize(
    "log_ratio, c, two_sided, exact",
    [
        (0.5, 0.5, True, 0.0302883547261224156),
        (0.5, 3.0, True, 0.988363615784933374),
        (4.4, 1.5, True, 0.18135815110297419),
        (20.0, 3.0, True, 0.781856175891887747),
        (56.0, 3.0, True, 0.508079226837039141),
        (56.0, 5.0, True, 0.999600901806225889),
        (0.5, -2.0, False, 0.00410462252663449133),
        (0.5, 1.5, False, 0.836140738778641482),
        (4.4, 3.0, False, 0.971193423759038028),
        (20.0, 1.5, False, 0.105584855075692728),
        (56.0, 1.5, False, 0.00246796851039211831),
        (56.0, 5.0, False, 0.999800435905993488),
    ],
)
def test_equal_precision_probability_against_the_exact_series(
    log_ratio, c, two_sided, exact
):
    # #2281: mpmath, 30 digits, from the eigenfunctions themselves. For one
    # side they are parabolic cylinder functions, and P is the sum over the
    # roots nu of D_nu(-c) = 0 of
    #     phi(c) D_{nu - 1}(-c) / (-nu dD_nu(-c) / dnu) e^{-nu S / 2};
    # for two sides, with u_nu(y) = 1F1(-nu / 2, 1 / 2, y^2 / 2), over those
    # of u_nu(c) = 0 of
    #     2 phi(c) u_nu'(c) / (nu^2 du_nu(c) / dnu) e^{-nu S / 2}.
    from surpyval.univariate.nonparametric._bands import (
        _equal_precision_stays_below,
    )

    p = _equal_precision_stays_below(c, 1.0, np.exp(log_ratio), two_sided)
    assert abs(p - exact) < 1e-13


def test_equal_precision_probability_at_0_is_slepians():
    # #2281: arcsin(sqrt(t_l / t_u)) / pi (Slepian 1962), over every range.
    from surpyval.univariate.nonparametric._bands import (
        _equal_precision_stays_below,
    )

    ratios = np.exp(np.concatenate([np.logspace(-9, 0, 10), [5, 20, 56]]))
    p = [_equal_precision_stays_below(0.0, 1.0, r) for r in ratios]
    exact = np.arcsin(1 / np.sqrt(ratios)) / np.pi
    np.testing.assert_allclose(p, exact, rtol=0, atol=1e-12)


@pytest.mark.parametrize("two_sided", [False, True])
def test_equal_precision_eigenproblem_is_one_that_blas_does_not_thread(
    monkeypatch, two_sided
):
    # #2281: OpenBLAS shares scipy's generalised eigh between threads at any
    # size, and an ordinary one past 64 or by divide and conquer from about
    # 50. On a busy machine one value then took a second, not a millisecond.
    from surpyval.univariate.nonparametric import _bands

    calls = []
    known = linalg.eigh

    def watched(a, b=None, **options):
        calls.append((len(a), b is None, options.get("driver")))
        return known(a, b, **options)

    monkeypatch.setattr(linalg, "eigh", watched)
    _bands._equal_precision_stays_below(2.0, 0.1, 9.0, two_sided)
    assert calls == [(64, True, "ev")]


def test_equal_precision_basis_is_shared_by_a_root_search():
    # #1677: the basis is made once, whatever the range and the value.
    from surpyval.univariate.nonparametric import _bands

    _bands._ep_basis.cache_clear()
    NonParametric._band_critical_value(0.1357, 0.8421, 0.05, True)
    NonParametric._band_critical_value(0.2357, 0.7421, 0.05, True, False)
    assert _bands._ep_basis.cache_info().misses == 1


# The bootstrap band (#1640 part 3; Akritas 1986): the Hall-Wellner band
# with the critical value the 1 - alpha quantile of the resamples'
# sup_t |S*(t) - S(t)| / (S(t) w(t)), w = (1 + N sigma^2) / sqrt(N).


def _km(x, c, k, at):
    # A Kaplan-Meier written out, of the rows x, c drawn k times each.
    out = []
    for t in at:
        s = 1.0
        for e in np.unique(x[(c == 0) & (k > 0)]):
            if e > t:
                break
            s *= 1 - k[(x == e) & (c == 0)].sum() / k[x >= e].sum()
        out.append(s)
    return np.array(out)


def _exact_bootstrap_law(x, c, side):
    """Every resample of the n rows (n^n draws, each of probability
    n^-n): the bootstrap law of the band's statistic, exactly, as
    {value: probability}, with the band's steps, weight and estimate."""
    from fractions import Fraction
    from itertools import product

    n = len(x)
    at = np.unique(x)
    S = _km(x, c, np.ones(n, int), at)
    greenwood = np.array(
        [
            sum(
                1 / (r * (r - 1))
                for e in x[(c == 0) & (x <= t)]
                for r in [np.sum(x >= e)]
            )
            for t in at
        ]
    )
    valid = (greenwood > 0) & (S > 0) & (S < 1)
    w = (1 + n * greenwood) / np.sqrt(n)
    law = {}
    for draw in product(range(n), repeat=n):
        k = np.bincount(draw, minlength=n)
        d = (_km(x, c, k, at[valid]) - S[valid]) / (w[valid] * S[valid])
        v = {"two-sided": np.abs(d), "lower": d, "upper": -d}[side].max()
        v = round(float(v), 12)
        law[v] = law.get(v, 0) + Fraction(1, n**n)
    return law, valid, w, S


@pytest.mark.parametrize(
    "side, alpha", [("two-sided", 0.05), ("lower", 0.05), ("upper", 0.05)]
)
def test_bootstrap_band_critical_value_is_the_exact_bootstrap_quantile(
    side, alpha
):
    # Five distinct times, no ties: the 3125 resamples give the bootstrap
    # law of the statistic exactly (Fraction), and its 1 - alpha quantile.
    # With n_boot = 4000 the band's value is that quantile wherever
    # 1 - alpha lies at least 5 standard errors of a proportion (0.0034
    # each) from both ends of the quantile's jump in the law, which is
    # asserted here, not assumed.
    x = np.array([1.0, 2, 3, 4, 5])
    c = np.array([0, 1, 0, 1, 0])
    law, valid, w, S = _exact_bootstrap_law(x, c, side)
    below = 0
    for value in sorted(law):
        if below + law[value] >= 1 - alpha:
            break
        below += law[value]
    se = np.sqrt(alpha * (1 - alpha) / 4000)
    assert 1 - alpha - float(below) > 5 * se
    assert float(below + law[value]) - (1 - alpha) > 5 * se
    model = KaplanMeier.fit(x, c=c)
    band = model.band(
        model.x,
        method="bootstrap",
        bound_type="plain",
        bound=side,
        alpha_ci=alpha,
        n_boot=4000,
        random_state=7,
    )
    with np.errstate(invalid="ignore"):  # NaN outside the band's range
        if side == "upper":
            crit = (band - S) / (w * S)
        else:
            crit = (S - (band if side == "lower" else band[:, 0])) / (w * S)
    np.testing.assert_allclose(crit[valid], value, rtol=1e-10)


def test_bootstrap_band_shares_its_critical_value_across_scales():
    # As the Brownian bridge's is, the bootstrap value is found on the
    # survival scale and used on every bound_type: the same seed gives the
    # same resamples, so each band is the scale's band with one value.
    from surpyval.univariate.nonparametric._scales import survival_bound

    model = _censored_model()
    kw = dict(method="bootstrap", n_boot=200, random_state=3)
    plain = model.band(model.x, bound_type="plain", **kw)
    N = model._band_sample_size()
    w = (1 + N * model.greenwood) / np.sqrt(N)
    crit = (model.R - plain[:, 0]) / (w * model.R)
    c = np.nanmax(crit)
    np.testing.assert_allclose(crit[np.isfinite(crit)], c, rtol=1e-12)
    for bound_type in ("log-log", "arcsine"):
        got = model.band(model.x, bound_type=bound_type, **kw)
        ok = np.isfinite(got[:, 0])
        want = np.c_[
            survival_bound(bound_type, model.R, -c * w),
            survival_bound(bound_type, model.R, c * w),
        ]
        np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12)


def test_one_sided_bootstrap_band_lies_inside_the_two_sided_band():
    # sup D <= sup |D| on every resample, so with the same resamples (the
    # same seed) the one-sided value at alpha is at most the two-sided
    # one: the one-sided band lies inside. (It need not lie outside the
    # two-sided band at 2 alpha: that rests on the Brownian bridge's
    # symmetry, which a bootstrap law need not have.)
    model = _censored_model()
    kw = dict(method="bootstrap", n_boot=300, random_state=5)
    two = model.band(model.x, **kw)
    lower = model.band(model.x, bound="lower", **kw)
    upper = model.band(model.x, bound="upper", **kw)
    ok = np.isfinite(two[:, 0])
    assert np.all(lower[ok] >= two[ok, 0])
    assert np.all(upper[ok] <= two[ok, 1])


def test_bootstrap_band_is_reproducible_with_a_seed():
    model = _censored_model()
    kw = dict(method="bootstrap", n_boot=100)
    a = model.band(model.x, random_state=11, **kw)
    np.testing.assert_array_equal(
        a, model.band(model.x, random_state=11, **kw)
    )
    assert not np.array_equal(
        a, model.band(model.x, random_state=12, **kw), equal_nan=True
    )


def test_bootstrap_band_of_nelson_aalen_on_Hf():
    x = np.array([4.0, 7, 9, 13, 16, 21, 28, 33, 41, 50])
    c = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 0])
    model = sp.NelsonAalen.fit(x, c=c)
    kw = dict(method="bootstrap", bound_type="log-log", random_state=2)
    sf = model.band(model.x, n_boot=200, **kw)
    hf = model.band(model.x, on="Hf", n_boot=200, **kw)
    np.testing.assert_allclose(hf, -np.log(sf[:, ::-1]), rtol=1e-14)


def test_bootstrap_band_refusals_say_what_to_do():
    model = _censored_model()
    with pytest.raises(ValueError, match="n_boot"):
        model.band(method="bootstrap", n_boot=1)
    turnbull = fit_turnbull_quietly(**TURNBULL_MIXED_CENSORING)
    with pytest.raises(ValueError, match=r"n\^\(1/3\).*Use cb\(x\)"):
        turnbull.band(method="bootstrap")
    restored = surpyval.KaplanMeier.from_xrd(model.x, model.r, model.d)
    with pytest.raises(ValueError, match="with_data=True"):
        restored.band(method="bootstrap")
    weighted = surpyval.KaplanMeier.fit(
        [1.0, 2, 3, 4], c=[0, 1, 0, 0], w=[1.0, 2, 1, 1]
    )
    with pytest.raises(ValueError, match=r"cb\(\)"):
        weighted.band(method="bootstrap")


def test_bootstrap_cb_is_unchanged_by_the_shared_resampling():
    # bootstrap_cb's resampling moved into _case_resampling, shared with
    # the bootstrap band, as a pure refactor: these are bootstrap_cb's
    # values from the code before it (origin/dev at 8c44d20, on arm64),
    # bit for bit there. Held to rtol=1e-12 (a thousand ulps): the
    # Nelson-Aalen bounds pass through exp, whose last bit differs
    # between C libraries; a change in the resampling moves a bound by
    # more than 1e-3 relative.
    x = [4.0, 7, 9, 13, 16, 21, 28, 33, 41, 50]
    c = [0, 0, 1, 0, 0, 1, 0, 1, 0, 0]
    before = {
        "KaplanMeier": [
            [0.6275, 1.0],
            [0.371, 0.9],
            [0.12796875, 0.7805208333333334],
            [0.0, 0.5181250000000001],
        ],
        "NelsonAalen": [
            [0.689707044063311, 1.0],
            [0.45140564614856593, 0.9048374180359595],
            [0.25039494647819704, 0.7990096085669058],
            [0.1206189178544595, 0.5632460165845037],
        ],
    }
    for name, want in before.items():
        model = getattr(sp, name).fit(x, c=c)
        got = model.cb(
            [5, 15, 30, 45], method="bootstrap", n_boot=50, random_state=3
        )
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)
    turnbull = fit_turnbull_quietly(**TURNBULL_MIXED_CENSORING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the refits' convergence warnings
        got = turnbull.cb(
            [2, 6, 9], method="bootstrap", n_boot=20, random_state=4
        )
    # Equal bit for bit here; to 1e-12 as an EM's last digits may differ
    # between builds.
    np.testing.assert_allclose(
        got,
        [
            [1.0, 1.0],
            [0.6960153870230569, 1.0],
            [0.014694763771294675, 0.18873157985132835],
        ],
        rtol=1e-12,
    )


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize("bound_type", ["plain", "log-log"])
def test_one_sided_bootstrap_band_on_ff_and_Hf_is_the_other_sf_side(
    bound, bound_type
):
    # The lower band of F = 1 - S is 1 - the upper band of S (and of H =
    # -log S, -log of it), so it takes the upper side's bootstrap value:
    # the bootstrap law need not be symmetric, as the bridge's is.
    rng = np.random.default_rng(0)
    t, cens = 10 * rng.weibull(1.5, 40), rng.uniform(0, 20, 40)
    model = KaplanMeier.fit(np.minimum(t, cens), c=(cens < t).astype(int))
    kw = dict(method="bootstrap", bound_type=bound_type, random_state=1)
    other = {"lower": "upper", "upper": "lower"}[bound]
    sf = model.band(model.x, bound=other, **kw)
    got = model.band(model.x, bound=bound, on="ff", **kw)
    np.testing.assert_allclose(got, 1 - sf, rtol=1e-14)
    if bound_type == "log-log":
        got = model.band(model.x, bound=bound, on="Hf", **kw)
        np.testing.assert_allclose(got, -np.log(sf), rtol=1e-14)


# A Turnbull estimate's bands (#1682): refused where the data have
# interval- or left-censored rows (the NPMLE converges at n^(1/3) to a
# non-Gaussian limit, Groeneboom and Wellner 1992, so no Brownian-bridge
# band applies), kept where it is the Kaplan-Meier estimate.


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize("method", ["hall-wellner", "nair", "equal-precision"])
def test_turnbull_band_refuses_interval_and_left_censored_rows(method, bound):
    interval = fit_turnbull_quietly(**TURNBULL_MIXED_CENSORING)
    left = fit_turnbull_quietly(x=[1.0, 2, 3, 4, 5, 6], c=[0, -1, 0, 1, 0, 0])
    # Units, each row's n: the fixture's 4 interval-censored rows hold 5
    # units and its left-censored row 1.
    for model, bad in ((interval, "(6 units)"), (left, "(1 unit)")):
        with pytest.raises(ValueError) as error:
            model.band(method=method, bound=bound)
        message = str(error.value)
        for part in (bad, "n^(1/3)", "Groeneboom and Wellner", "Use cb(x)"):
            assert part in message


@pytest.mark.parametrize(
    "method",
    [
        "hall-wellner",
        "nair",
        "equal-precision",
        "bootstrap",
        "lr",
        "wald",
        "bca",
        "no-such-band",
    ],
)
def test_turnbull_band_on_interval_data_refuses_every_method_alike(method):
    # The data are checked before the method's name (#1938): every method
    # gets the refusal that names cb(x). 'lr' and 'wald' named
    # method='hall-wellner', which refuses on the same fit.
    model = fit_turnbull_quietly(**TURNBULL_MIXED_CENSORING)
    with pytest.raises(ValueError) as error:
        model.band(method=method)
    message = str(error.value)
    assert message.startswith("band() is not offered for a Turnbull")
    for part in ("(6 units)", "n^(1/3)", "Use cb(x)"):
        assert part in message
    assert "method='hall-wellner'" not in message


@pytest.mark.parametrize(
    "method, words",
    [
        ("lr", "Use method='hall-wellner' (the default)"),
        ("wald", "method='hall-wellner' (the default), or cb(x)"),
        ("no-such-band", "'method' must be one of"),
        ("bootstrap", "method='bootstrap' is not offered for a Turnbull"),
    ],
)
def test_turnbull_band_method_refusals_kept_where_bands_are_offered(
    method, words
):
    # On exact and right-censored data the bands are offered, and a
    # method that is not one of them keeps its own message.
    model = fit_turnbull_quietly(x=[1.0, 2, 3, 4, 5, 6], c=[0, 1, 0, 0, 1, 0])
    with pytest.raises(ValueError) as error:
        model.band(method=method)
    assert words in str(error.value)


def test_turnbull_band_refuses_right_truncated_data():
    # With right truncation the Turnbull estimate is not the Kaplan-Meier
    # (which refuses tr), so no Brownian-bridge band is established.
    model = fit_turnbull_quietly(
        x=[1.0, 2, 3, 4, 5, 6], c=[0, 1, 0, 0, 1, 0], tr=[10, 10, 10, 8, 10, 7]
    )
    for method in ("hall-wellner", "nair"):
        with pytest.raises(
            ValueError, match=r"\(6 units with a finite.*cb\(x\)"
        ):
            model.band(method=method)


def test_turnbull_band_after_a_round_trip_without_its_data():
    # to_dict stores the counts of interval- or left-censored and of
    # right-truncated units, so a model restored without its data refuses
    # as the original does, and keeps the band where both are 0
    # (principle 20). A dictionary written before the counts were stored
    # cannot tell, and refuses naming the fix.
    right = fit_turnbull_quietly(x=[1.0, 2, 3, 4], c=[0, 1, 0, 0])
    interval = fit_turnbull_quietly(**TURNBULL_MIXED_CENSORING)
    d = right.to_dict()
    assert (d["interval_or_left_units"], d["right_truncated_units"]) == (0, 0)
    restored = NonParametric.from_dict(json.loads(json.dumps(d)))
    np.testing.assert_array_equal(restored.band(), right.band())
    d = interval.to_dict()
    assert d["interval_or_left_units"] == 6
    with pytest.raises(ValueError, match=r"\(6 units\).*cb\(x\)"):
        NonParametric.from_dict(d).band()
    d = right.to_dict()
    del d["interval_or_left_units"]
    with pytest.raises(ValueError, match=r"cannot tell.*save it again"):
        NonParametric.from_dict(d).band()
    d["interval_or_left_units"] = -1
    with pytest.raises(ValueError, match="interval_or_left_units"):
        NonParametric.from_dict(d)


def test_left_truncated_turnbull_band_is_the_kaplan_meier_band():
    # Left truncation alone keeps Turnbull the Kaplan-Meier, and the band.
    x = np.array([4.0, 7, 9, 13, 16, 21, 28, 33, 41, 50])
    c = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 0])
    tl = np.array([0.0, 2, 0, 5, 0, 10, 0, 0, 20, 0])
    km = KaplanMeier.fit(x, c=c, tl=tl)
    turnbull = sp.Turnbull.fit(
        x, c=c, tl=tl, turnbull_estimator="Kaplan-Meier", tol=1e-13
    )
    for method in ("hall-wellner", "nair"):
        want = km.band(km.x, method=method)
        got = turnbull.band(km.x, method=method)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize("bound_type", ["arcsine", "log-log", "plain"])
@pytest.mark.parametrize("method", ["hall-wellner", "nair"])
def test_turnbull_band_on_right_censored_data_is_the_kaplan_meier_band(
    method, bound_type, bound
):
    # Exact and right-censored rows: the Turnbull NPMLE is the
    # Kaplan-Meier estimate (and its Nelson-Aalen product the
    # Nelson-Aalen), so its bands are theirs. The EM is run to 1e-13, past
    # the comparison; at its default 1e-10 they agree to about 1e-11.
    x = np.array([4.0, 7, 9, 13, 16, 21, 28, 33, 41, 50])
    c = np.array([0, 0, 1, 0, 0, 1, 0, 1, 0, 0])
    kw = dict(method=method, bound_type=bound_type, bound=bound)
    for name, fitter in (
        ("Kaplan-Meier", KaplanMeier),
        ("Nelson-Aalen", sp.NelsonAalen),
    ):
        ref = fitter.fit(x, c=c)
        turnbull = sp.Turnbull.fit(x, c=c, turnbull_estimator=name, tol=1e-13)
        want = ref.band(ref.x, **kw)
        got = turnbull.band(ref.x, **kw)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
