"""Stochastic-process degradation models: Wiener and Gamma.

These model the degradation increments directly as a stochastic process and
derive the failure-time distribution from the process's first passage to the
threshold. The tests check maximum-likelihood parameter recovery from
simulated processes, the internal consistency of the induced failure-time
distribution (``sf``/``ff``/``df``/``qf``/``random``/``mean``), the
cross-check of the Wiener life against a direct first-passage simulation, the
monotone-only guard on the Gamma process, and the input validation shared by
both.
"""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import brentq, minimize
from scipy.special import gammainc

from surpyval.degradation import (
    GammaProcess,
    GammaProcessModel,
    WienerProcess,
    WienerProcessModel,
)
from surpyval.degradation.process_models import ProcessRUL


def _simulate_wiener(mu, sigma, units, npts, dt, seed):
    rng = np.random.default_rng(seed)
    xs, ys, ids = [], [], []
    for u in range(units):
        t = np.arange(npts) * dt
        incr = rng.normal(mu * dt, sigma * np.sqrt(dt), size=npts - 1)
        w = np.concatenate([[0.0], np.cumsum(incr)])
        xs.append(t)
        ys.append(w)
        ids.append(np.full(npts, u))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


def _simulate_gamma(alpha, beta, units, npts, dt, seed):
    rng = np.random.default_rng(seed)
    xs, ys, ids = [], [], []
    for u in range(units):
        t = np.arange(npts) * dt
        incr = rng.gamma(alpha * dt, 1.0 / beta, size=npts - 1)
        w = np.concatenate([[0.0], np.cumsum(incr)])
        xs.append(t)
        ys.append(w)
        ids.append(np.full(npts, u))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)


# --- Wiener -----------------------------------------------------------------


def test_wiener_recovers_parameters():
    x, y, i = _simulate_wiener(0.5, 0.3, units=60, npts=40, dt=0.5, seed=0)
    m = WienerProcess.fit(x, y, i, threshold=10.0)
    assert abs(m.mu - 0.5) < 0.05
    assert abs(m.sigma - 0.3) < 0.03
    # mean time to failure is threshold / mu
    assert np.isclose(m.mean(), 10.0 / m.mu)


def test_wiener_distribution_is_internally_consistent():
    x, y, i = _simulate_wiener(0.5, 0.3, units=60, npts=40, dt=0.5, seed=1)
    m = WienerProcess.fit(x, y, i, threshold=10.0)
    # sf + ff = 1
    t = np.array([5.0, 15.0, 30.0])
    assert np.allclose(m.sf(t) + m.ff(t), 1.0)
    # qf inverts ff
    p = np.array([0.1, 0.5, 0.9])
    assert np.allclose(m.ff(m.qf(p)), p, atol=1e-4)
    # density integrates to one
    grid = np.linspace(1e-3, 100, 8000)
    assert abs(np.trapezoid(m.df(grid), grid) - 1.0) < 1e-2
    # scalar in -> scalar out
    assert np.isscalar(m.ff(10.0)) and np.isscalar(m.df(10.0))
    # random draws match the analytic mean
    assert abs(m.random(20000, random_state=3).mean() - m.mean()) < 0.5


def test_wiener_matches_direct_first_passage_simulation():
    # The Inverse-Gaussian first-passage law should agree with a fine-grid
    # Euler simulation of the process crossing the threshold.
    mu, sigma, D = 0.5, 0.3, 10.0
    m = WienerProcess.fit(
        *_simulate_wiener(mu, sigma, 80, 40, 0.5, seed=2), threshold=D
    )
    rng = np.random.default_rng(5)
    fdt = 0.005
    fp = []
    for _ in range(3000):
        w, s = 0.0, 0
        while w < D and s < 50000:
            w += rng.normal(mu * fdt, sigma * np.sqrt(fdt))
            s += 1
        fp.append(s * fdt)
    fp = np.array(fp)
    assert abs(fp.mean() - m.mean()) < 1.0
    assert abs((fp <= 15).mean() - m.ff(15.0)) < 0.03


def test_wiener_rejects_non_positive_drift():
    # a flat / decreasing signal gives mu <= 0 and a defective life
    x = np.array([0, 1, 2, 0, 1, 2], dtype=float)
    y = np.array([0.0, -0.1, -0.2, 0.0, 0.0, -0.1])
    i = np.array([1, 1, 1, 2, 2, 2])
    with pytest.raises(ValueError, match="drift"):
        WienerProcess.fit(x, y, i, threshold=10.0)


def test_wiener_predict_rul():
    x, y, i = _simulate_wiener(0.5, 0.3, 60, 40, 0.5, seed=4)
    m = WienerProcess.fit(x, y, i, threshold=10.0)
    rul = m.predict_rul(6.0)
    assert isinstance(rul, ProcessRUL)
    lo, hi = rul.rul_interval
    assert lo < rul.rul < hi
    # remaining life over distance 4 is shorter than full life over 10
    assert rul.rul < m.mean()
    # already-failed state
    done = m.predict_rul(12.0)
    assert done.prob_already_failed == 1.0 and done.rul == 0.0


# --- Gamma ------------------------------------------------------------------


def test_gamma_recovers_parameters():
    x, y, i = _simulate_gamma(2.0, 1.0, units=80, npts=30, dt=0.5, seed=0)
    g = GammaProcess.fit(x, y, i, threshold=20.0)
    assert abs(g.alpha - 2.0) < 0.2
    assert abs(g.beta - 1.0) < 0.15


def test_gamma_distribution_is_internally_consistent():
    x, y, i = _simulate_gamma(2.0, 1.0, units=80, npts=30, dt=0.5, seed=1)
    g = GammaProcess.fit(x, y, i, threshold=20.0)
    t = np.array([4.0, 10.0, 18.0])
    assert np.allclose(g.sf(t) + g.ff(t), 1.0)
    p = np.array([0.1, 0.5, 0.9])
    assert np.allclose(g.ff(g.qf(p)), p, atol=1e-4)
    assert np.isscalar(g.ff(10.0)) and np.isscalar(g.df(10.0))
    # ff is monotone increasing
    assert np.all(np.diff(g.ff(np.linspace(1, 30, 50))) >= -1e-9)
    assert abs(g.random(8000, random_state=3).mean() - g.mean()) < 0.5


def test_gamma_rejects_non_monotone_degradation():
    x = np.array([0, 1, 2], dtype=float)
    y = np.array([0.0, 5.0, 3.0])  # decreases
    i = np.array([1, 1, 1])
    with pytest.raises(ValueError, match="monotone"):
        GammaProcess.fit(x, y, i, threshold=10.0)


def test_gamma_predict_rul():
    x, y, i = _simulate_gamma(2.0, 1.0, 80, 30, 0.5, seed=4)
    g = GammaProcess.fit(x, y, i, threshold=20.0)
    rul = g.predict_rul(12.0)
    assert isinstance(rul, ProcessRUL)
    lo, hi = rul.rul_interval
    assert lo < rul.rul < hi


@pytest.mark.parametrize(
    "model",
    [
        WienerProcessModel(mu=0.5, sigma=0.8, threshold=100),
        GammaProcessModel(alpha=2.0, beta=4.0, threshold=100),
    ],
    ids=["wiener", "gamma"],
)
def test_585_process_quantiles_are_found_all_at_once(model, monkeypatch):
    # qf (and the gamma process's random) ran one brentq per probability,
    # a dozen scalar CDF evaluations each: qf of 5000 probabilities took
    # 3 s on the Wiener process. They are now solved together.
    p = np.linspace(0.001, 0.999, 2000)
    ff = model._ff_distance
    calls = []

    def counted(t, distance):
        calls.append(1)
        return ff(t, distance)

    monkeypatch.setattr(model, "_ff_distance", counted)
    q = model.qf(p)
    assert len(calls) < 200
    monkeypatch.undo()
    # the roots brentq finds, to its tolerance
    expected = [
        brentq(lambda t: ff(np.array([t]), 100.0)[0] - pk, 1e-12, 1e4)
        for pk in p[::50]
    ]
    np.testing.assert_allclose(q[::50], expected, rtol=0, atol=1e-11)
    np.testing.assert_allclose(model.ff(q), p, rtol=1e-12)
    # missing, the ends, and a quantile below the bracket's 1e-12 start
    # (brentq refused that bracket: qf(1e-300) raised on the gamma process)
    edge = model.qf([np.nan, 0.0, 1e-300, 1.0])
    assert np.isnan(edge[0]) and edge[1] == 0.0 and edge[3] == np.inf
    assert 0.0 <= edge[2] < q[0]


# --- shared input validation ------------------------------------------------


@pytest.mark.parametrize("fitter", [WienerProcess, GammaProcess])
def test_requires_at_least_one_increment(fitter):
    # every unit has a single measurement -> no increments
    with pytest.raises(ValueError, match="increment"):
        fitter.fit([1.0, 2.0], [0.5, 0.6], [1, 2], threshold=5.0)


@pytest.mark.parametrize("fitter", [WienerProcess, GammaProcess])
def test_requires_increasing_times(fitter):
    with pytest.raises(ValueError, match="increasing"):
        fitter.fit([0.0, 1.0, 1.0], [0.0, 1.0, 2.0], [1, 1, 1], threshold=5.0)


@pytest.mark.parametrize("fitter", [WienerProcess, GammaProcess])
def test_rejects_mismatched_lengths(fitter):
    with pytest.raises(ValueError, match="same length"):
        fitter.fit([0.0, 1.0], [0.0], [1, 1], threshold=5.0)


# ---------------------------------------------------------------------------
# Wiener ``sf``/``ff``/``hf`` stay finite when
# ``2 D mu / sigma**2`` is large and ``sigma = 0`` is refused;
# ``GammaProcessModel.mean`` is right when ``beta * threshold``
# is large; zero gamma increments are censored at the
# measurement resolution.
# ---------------------------------------------------------------------------


def test_wiener_life_finite_for_large_drift_to_noise() -> None:
    model = WienerProcessModel(1.0, 0.3, 35.0)
    nu, lam = 35.0, 35.0**2 / 0.09
    ref = stats.invgauss(mu=nu / lam, scale=lam)
    t = np.array([30.0, 35.0, 40.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sf = model.sf(t)
        ff = model.ff(t)
        hf = np.asarray(model.hf(np.array([35.0, 1e3, 1e6])))
        Hf = np.asarray(model.Hf(np.array([40.0, 100.0])))
    assert np.allclose(sf, ref.sf(t), rtol=1e-9)
    assert np.allclose(ff, ref.cdf(t), rtol=1e-9)
    # the hazard tends to mu**2 / (2 sigma**2) far in the tail
    assert np.isfinite(hf).all()
    assert hf[-1] == pytest.approx(1.0 / (2 * 0.09), rel=1e-3)
    assert np.isfinite(Hf).all() and Hf[1] > Hf[0] > 0


def test_wiener_realistic_fit_quantiles_and_rul() -> None:
    rng = np.random.default_rng(0)
    t = np.tile(np.arange(0, 61.0), 5)
    i = np.repeat(np.arange(5), 61)
    y = np.hstack(
        [np.r_[0, np.cumsum(rng.normal(1, 0.3, 60))] for _ in range(5)]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = WienerProcess.fit(t, y, i, threshold=40)
        sf = model.sf([35.0, 40.0, 45.0])
        q = model.qf([0.1, 0.5])
        rul = model.predict_rul(20.0)
    assert np.isfinite(sf).all() and np.all(np.diff(sf) < 0)
    assert np.allclose(model.ff(q), [0.1, 0.5])
    assert 15 < rul.rul < 25


def test_wiener_noise_free_is_refused() -> None:
    with pytest.raises(ValueError, match="noise-free"):
        WienerProcess.fit([0, 1, 2, 3], [0, 1, 2, 3], [1, 1, 1, 1], 10.0)
    with pytest.raises(ValueError, match="sigma must be positive"):
        WienerProcessModel(1.0, 0.0, 10.0)


def test_process_predict_rul_alpha_ci_validated() -> None:
    model = WienerProcessModel(0.5, 0.4, 10.0)
    with pytest.raises(ValueError, match="alpha_ci"):
        model.predict_rul(2.0, alpha_ci=1.5)


def test_gamma_mean_with_large_beta_threshold() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean = GammaProcessModel(3.0, 1500.0, 30.0).mean()
    # E[T] ~ (beta D + 1/2) / alpha for a gamma process
    assert mean == pytest.approx((1500.0 * 30.0 + 0.5) / 3.0, rel=1e-6)
    assert GammaProcessModel(3.0, 1.5, 30.0).mean() == pytest.approx(
        (45.0 + 0.5) / 3.0, rel=1e-4
    )


def _gamma_data(
    step: "float | None",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    xs, ys, ids = [], [], []
    for u in range(10):
        t = np.arange(0, 21.0)
        dy = rng.gamma(2.0, 1 / 4.0, 20)
        xs.append(t)
        ys.append(np.r_[0, np.cumsum(dy)])
        ids.append(np.full(21, u))
    x, y, i = np.concatenate(xs), np.concatenate(ys), np.concatenate(ids)
    if step is not None:
        y = np.round(y / step) * step
    return x, y, i


def test_gamma_zero_increments_censored_at_resolution() -> None:
    x, y, i = _gamma_data(0.2)
    dt = np.concatenate([np.diff(x[i == u]) for u in range(10)])
    dy = np.concatenate([np.diff(y[i == u]) for u in range(10)])
    zero = dy == 0
    assert zero.sum() > 0
    model = GammaProcess.fit(x, y, i, threshold=10.0)

    # the censored likelihood, maximised directly
    def nll(v: np.ndarray) -> float:
        a, b = np.exp(v)
        pos = stats.gamma.logpdf(dy[~zero], a * dt[~zero], scale=1 / b).sum()
        cens = np.log(gammainc(a * dt[zero], b * 0.2)).sum()
        return -(pos + cens)

    ref = minimize(
        nll, [0.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-9}
    )
    assert np.allclose([model.alpha, model.beta], np.exp(ref.x), rtol=1e-4)
    # the old 1e-12 nudge cut alpha about six-fold; now it stays near the
    # fit to the unrounded data
    exact = GammaProcess.fit(*_gamma_data(None), threshold=10.0)
    assert model.alpha == pytest.approx(exact.alpha, rel=0.25)
    # an explicit resolution is used as given
    coarse = GammaProcess.fit(x, y, i, threshold=10.0, resolution=0.4)
    assert coarse.alpha != pytest.approx(model.alpha)


def test_gamma_no_zero_increments_unchanged_and_resolution_checked() -> None:
    x, y, i = _gamma_data(None)
    a = GammaProcess.fit(x, y, i, threshold=10.0)
    b = GammaProcess.fit(x, y, i, threshold=10.0, resolution=0.5)
    assert (a.alpha, a.beta) == (b.alpha, b.beta)
    with pytest.raises(ValueError, match="resolution"):
        GammaProcess.fit(*_gamma_data(0.2), threshold=10.0, resolution=-1.0)
    with pytest.raises(ValueError, match="every increment is zero"):
        GammaProcess.fit([0, 1, 2], [1.0, 1.0, 1.0], [1, 1, 1], 10.0)


def test_gamma_zero_increments_with_stress() -> None:
    rng = np.random.default_rng(3)
    xs, ys, ids, Zs = [], [], [], []
    for u, z in enumerate(np.repeat([0.0, 1.0], 8)):
        t = np.arange(0, 21.0)
        dy = rng.gamma(2.0 * np.exp(0.7 * z), 1 / 4.0, 20)
        xs.append(t)
        ys.append(np.round(np.r_[0, np.cumsum(dy)], 1))
        ids.append(np.full(21, u))
        Zs.append(np.full(21, z))
    x, y, i, Z = (np.concatenate(v) for v in (xs, ys, ids, Zs))
    model = GammaProcess.fit(x, y, i, threshold=10.0, Z=Z, stress_ref=[0.0])
    assert model.gamma is not None
    assert model.gamma[0] == pytest.approx(0.7, abs=0.2)


# --- #574: the life is the first passage from the starting level ----------


def _vibration(seed=574, units=20):
    """The issue's wind-farm example: bearing vibration read monthly for
    1-3 years from a healthy 1.0 mm/s, gamma increments of mean 2.0 mm/s
    per year (alpha 4, beta 2), an alarm (failure) at 7.0 mm/s."""
    rng = np.random.default_rng(seed)
    xs, ys, ids = [], [], []
    for u in range(units):
        t = np.arange(0, 12 * rng.integers(1, 4) + 1) / 12.0
        y = 1.0 + np.r_[0.0, np.cumsum(rng.gamma(4.0 * np.diff(t), 0.5))]
        xs.append(t)
        ys.append(y)
        ids.append(np.full(t.size, u))
    return tuple(np.concatenate(v) for v in (xs, ys, ids))


@pytest.mark.parametrize("fitter", [GammaProcess, WienerProcess])
def test_574_life_is_measured_from_the_starting_level(fitter):
    x, y, i = _vibration()
    raw = fitter.fit(x, y, i, threshold=7.0)
    # the baseline removed by hand: the same distance to go
    removed = fitter.fit(x, y - 1.0, i, threshold=6.0)
    np.testing.assert_allclose(raw.params, removed.params, rtol=1e-12)
    assert raw.y0 == pytest.approx(1.0, abs=1e-12)
    assert removed.y0 == pytest.approx(0.0, abs=1e-12)
    # it was 16% (gamma) and 17% (Wiener) longer, measured from 0
    assert raw.mean() == pytest.approx(removed.mean(), rel=1e-9)
    t = np.array([0.5, 1.5, 2.5, 4.0])
    for name in ("sf", "ff", "df", "hf", "Hf"):
        np.testing.assert_allclose(
            getattr(raw, name)(t), getattr(removed, name)(t), rtol=1e-9
        )
    p = np.array([0.1, 0.5, 0.9])
    np.testing.assert_allclose(raw.qf(p), removed.qf(p), rtol=1e-9)
    np.testing.assert_array_equal(
        raw.random(50, random_state=1), removed.random(50, random_state=1)
    )
    # the pre-0.23 life, from 0, is still there on request
    assert raw.mean(y0=0.0) > 1.15 * raw.mean()
    assert fitter.fit(x, y, i, threshold=7.0, y0=0.0).mean() == pytest.approx(
        raw.mean(y0=0.0), rel=1e-12
    )


@pytest.mark.parametrize("fitter", [GammaProcess, WienerProcess])
def test_574_a_unit_starting_elsewhere_and_its_remaining_life(fitter):
    x, y, i = _vibration()
    model = fitter.fit(x, y, i, threshold=7.0)
    level = 3.0
    other = type(model)(*model.params, 7.0, y0=level)
    t = np.array([0.5, 1.5, 2.5])
    np.testing.assert_allclose(model.sf(t, y0=level), other.sf(t))
    assert model.mean(y0=level) == pytest.approx(other.mean())
    # predict_rul from a level is the life of a unit starting there
    rul = model.predict_rul(level, alpha_ci=0.1)
    np.testing.assert_allclose(
        [rul.rul, *rul.rul_interval],
        model.qf([0.5, 0.05, 0.95], y0=level),
        rtol=1e-12,
    )
    draws = model.random(4000, random_state=2, y0=level)
    assert np.median(draws) == pytest.approx(rul.rul, rel=0.05)
    # a level at or past the threshold has no life to describe
    with pytest.raises(ValueError, match="y0 = 7.*past the threshold"):
        model.sf(t, y0=7.0)
    with pytest.raises(ValueError, match="y0 must be finite"):
        model.qf(0.5, y0=np.nan)
    with pytest.raises(ValueError, match="past the threshold"):
        fitter.fit(x, y + 10.0, i, threshold=7.0)


def test_574_units_first_read_after_time_zero():
    # Each unit's level at time zero is its first reading less what the
    # fitted rate accrues before it, averaged over the units.
    x, y, i = _simulate_gamma(2.0, 4.0, units=6, npts=12, dt=1.0, seed=5)
    late = x >= 2.0
    x, y, i = x[late], y[late] + 3.0, i[late]
    model = GammaProcess.fit(x, y, i, threshold=20.0)
    first = np.array([y[i == u][0] for u in range(6)])
    rate = model.alpha / model.beta
    assert model.y0 == pytest.approx(np.mean(first - 2.0 * rate), rel=1e-12)
    assert model.y0 == pytest.approx(3.0, abs=0.5)
    # on the stress clock, at the stress of the first reading
    Z = np.where(i % 2 == 0, 0.0, 1.0)
    stressed = WienerProcess.fit(x, y, i, threshold=20.0, Z=Z, stress_ref=[0])
    af = np.exp(stressed.gamma[0] * np.where(np.arange(6) % 2 == 0, 0, 1))
    expected = np.mean(first - stressed.mu * af * 2.0)
    assert stressed.y0 == pytest.approx(expected, rel=1e-12)


def test_574_y0_is_saved_and_old_dictionaries_start_at_zero():
    model = GammaProcessModel(2.0, 4.0, 10.0, y0=1.5)
    restored = GammaProcessModel.from_dict(model.to_dict())
    assert restored.y0 == 1.5
    assert restored.mean() == pytest.approx(model.mean(), rel=1e-12)
    old = model.to_dict()
    del old["y0"]
    assert GammaProcessModel.from_dict(old).y0 == 0.0
    assert "Start level (y0)    : 1.5" in repr(model)
    with pytest.raises(ValueError, match="past the threshold"):
        WienerProcessModel(0.5, 1.0, 10.0, y0=12.0)


def test_574_gauge_fit_starts_where_the_readings_start():
    x, y, i = _simulate_gamma(2.0, 4.0, units=6, npts=12, dt=1.0, seed=6)
    y_gauge = np.round((y + 2.0) / 0.5) * 0.5
    model = GammaProcess.fit(x, y_gauge, i, threshold=10.0, gauge=0.5)
    assert model.y0 == pytest.approx(2.0)


# --- #564: the fits say what they reached ----------------------------------


def _stressed_gamma(seed=3):
    rng = np.random.default_rng(seed)
    xs, ys, ids, Zs = [], [], [], []
    for u, z in enumerate(np.repeat([0.0, 1.0], 8)):
        t = np.arange(0, 21.0)
        dy = rng.gamma(2.0 * np.exp(0.7 * z), 1 / 4.0, 20)
        xs.append(t)
        ys.append(np.r_[0, np.cumsum(dy)])
        ids.append(np.full(21, u))
        Zs.append(np.full(21, z))
    return tuple(np.concatenate(v) for v in (xs, ys, ids, Zs))


def test_564_every_process_fit_records_a_verified_maximum():
    x, y, i, Z = _stressed_gamma()
    y_gauge = np.round(y / 0.5) * 0.5
    fits = {
        "wiener": lambda: WienerProcess.fit(x, y, i, 10.0),
        "wiener Z": lambda: WienerProcess.fit(x, y, i, 10.0, Z=Z),
        "gamma": lambda: GammaProcess.fit(x, y, i, 10.0),
        "gamma zeros": lambda: GammaProcess.fit(x, np.round(y, 1), i, 10.0),
        "gamma Z": lambda: GammaProcess.fit(x, y, i, 10.0, Z=Z),
        "gamma Z zeros": lambda: GammaProcess.fit(
            x, np.round(y, 1), i, 10.0, Z=Z
        ),
        "gamma gauge": lambda: GammaProcess.fit(
            x, y_gauge, i, 10.0, gauge=0.5
        ),
        "gamma gauge Z": lambda: GammaProcess.fit(
            x, y_gauge, i, 10.0, gauge=0.5, Z=Z
        ),
    }
    for name, fit in fits.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = fit()
        # (the two gamma likelihoods with a stress, or with increments of 0,
        # are proven on request alone, or not at all)
        proven = ("wiener", "wiener Z", "gamma")
        state = "verified" if name in proven else "not proven"
        assert model.maximum == state, name
        restored = type(model).from_dict(model.to_dict())
        assert restored.maximum == state, name
        assert restored.maximum_gap == model.maximum_gap
        assert (model.maximum_gap is not None) == (state == "verified")
    built = GammaProcessModel(2.0, 4.0, 10.0)
    assert built.maximum == "not applicable"
    assert GammaProcessModel.from_dict(built.to_dict()).maximum == (
        "not applicable"
    )
    old = built.to_dict()
    del old["maximum"]
    assert GammaProcessModel.from_dict(old).maximum == "unknown"


def test_564_noise_free_gamma_has_no_finite_maximum():
    x = np.tile(np.arange(0, 11.0), 3)
    i = np.repeat(np.arange(3), 11)
    # 0.3 * 3 is 0.8999999999999999: noise-free but for the last digit, which
    # is no proof. (Readings that are so exactly are refused:
    # test_process_maximum.py.)
    y = 0.3 * x
    with pytest.warns(UserWarning, match="No finite maximum") as caught:
        model = GammaProcess.fit(x, y, i, threshold=10.0)
    assert model.maximum == "no finite maximum" and len(caught) == 1
    Z = np.where(i == 0, 0.0, 1.0)
    with pytest.warns(UserWarning, match="No finite maximum") as caught:
        stressed = GammaProcess.fit(x, y, i, threshold=10.0, Z=Z)
    assert stressed.maximum == "no finite maximum" and len(caught) == 1


@pytest.mark.parametrize("fitter", [WienerProcess, GammaProcess])
def test_564_an_unverified_process_fit_says_so(fitter, monkeypatch):
    import surpyval.degradation._maximum as maximum_module

    from surpyval.degradation import process_models as process_module

    x, y, i, Z = _stressed_gamma()
    # (no peak next to the answer, and none by the checks)
    monkeypatch.setattr(process_module, "settle", lambda *args: None)
    monkeypatch.setattr(
        maximum_module, "verify_or_polish", lambda f, r, n, **k: (r, False)
    )
    with pytest.warns(UserWarning, match="did not reach a verified") as w:
        model = fitter.fit(x, y, i, 10.0, Z=Z)
    assert model.maximum == "unverified" and len(w) == 1
    assert w[0].filename == __file__


def test_a_falling_signal_says_to_negate_y_and_the_threshold():
    # #663: a battery capacity falling from 100 to a threshold of 80 does
    # reach it; the drift message said it did not.
    rng = np.random.default_rng(0)
    t = np.tile(np.arange(0.0, 11.0), 4)
    i = np.repeat(np.arange(4), 11)
    y = 100.0 - 2.0 * t + rng.normal(0.0, 0.5, t.size)
    with pytest.raises(ValueError, match="negate y and the threshold"):
        WienerProcess.fit(t, y, i, threshold=80.0)
    with pytest.raises(ValueError, match="negate y and the threshold"):
        GammaProcess.fit(t, y, i, threshold=80.0)
    # ... and doing so fits: the life to fall 20 below the start
    model = WienerProcess.fit(t, -y, i, threshold=-80.0)
    assert model.mu > 0 and 9.0 < model.mean() < 11.0


def test_a_wiener_model_pickled_before_y0_existed_loads():
    # #664: a 0.22 pickle has no y0, and every method failed on it; it
    # starts at 0, as its model did and as from_dict reads an old dict.
    import pickle

    x, y, i = _simulate_wiener(0.5, 0.3, 30, 20, 0.5, seed=4)
    model = WienerProcess.fit(x, y, i, threshold=10.0, y0=0.0)
    old = type(model).__new__(type(model))
    old.__setstate__({k: v for k, v in model.__dict__.items() if k != "y0"})
    assert old.y0 == 0.0
    assert old.sf(15.0) == pytest.approx(model.sf(15.0))
    assert pickle.loads(pickle.dumps(model)).y0 == model.y0


def _wiener_data(seed: int = 1, n_units: int = 5) -> tuple:
    rng = np.random.default_rng(seed)
    t = np.tile(np.arange(0, 110, 10.0), n_units)
    i = np.repeat(np.arange(n_units), 11)
    steps = rng.normal(0.5 * 10, 1.0 * np.sqrt(10), size=(n_units, 10))
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    return t, y, i


def test_666_wiener_standard_errors_match_the_closed_form():
    from surpyval.degradation import WienerProcess

    t, y, i = _wiener_data()
    model = WienerProcess.fit(t, y, i, threshold=100)
    assert model.covariance_names == ["mu", "sigma"]
    # dy ~ N(mu dt, sigma^2 dt): var(mu) = sigma^2 / sum(dt), var(sigma) =
    # sigma^2 / (2 n) for n increments
    se = model.standard_errors()
    np.testing.assert_allclose(
        se,
        [model.sigma / np.sqrt(500.0), model.sigma / np.sqrt(100.0)],
        rtol=1e-4,
    )
    lo, hi = model.param_cb("mu")
    assert 0 < lo < model.mu < hi
    assert model.param_cb("sigma", bound="lower").shape == (1,)
    with pytest.raises(ValueError, match="name"):
        model.param_cb("drift")


def test_666_process_cb_brackets_sf_and_survives_a_round_trip():
    from surpyval.degradation import WienerProcess, WienerProcessModel

    t, y, i = _wiener_data()
    model = WienerProcess.fit(t, y, i, threshold=100)
    x = np.array([150.0, 200.0, 250.0])
    cb = model.cb(x)
    sf = model.sf(x)
    assert cb.shape == (3, 2)
    assert np.all((cb[:, 0] < sf) & (sf < cb[:, 1]))
    ff = model.cb(x, on="ff")
    np.testing.assert_allclose(ff, 1 - cb[:, ::-1], atol=1e-12)
    assert model.cb(200.0, bound="lower").shape == ()
    restored = WienerProcessModel.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.covariance(), model.covariance())
    with pytest.raises(ValueError, match="built from its parameters"):
        WienerProcessModel(0.5, 1.0, threshold=100).standard_errors()


def test_666_gamma_and_stress_models_have_standard_errors():
    from surpyval.degradation import GammaProcess, WienerProcess

    rng = np.random.default_rng(1)
    t = np.tile(np.arange(0, 110, 10.0), 6)
    i = np.repeat(np.arange(6), 11)
    Z = np.where(i < 3, 1.0, 2.0)
    steps = rng.gamma(shape=2.0 * 10, scale=0.25, size=(6, 10))
    steps[3:] *= 2.0
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    plain = GammaProcess.fit(t[i < 3], y[i < 3], i[i < 3], threshold=100)
    assert plain.covariance_names == ["alpha", "beta"]
    assert np.all(np.isfinite(plain.standard_errors()))
    lo, hi = plain.param_cb("alpha")
    assert 0 < lo < plain.alpha < hi
    stressed = GammaProcess.fit(t, y, i, threshold=100, Z=Z)
    assert stressed.covariance_names == ["alpha", "beta", "gamma_0"]
    assert np.all(np.isfinite(stressed.standard_errors()))
    gauged = GammaProcess.fit(t, np.round(y / 2) * 2, i, 100, gauge=2.0)
    assert np.all(np.isfinite(gauged.standard_errors()))
    wiener = WienerProcess.fit(t, y, i, threshold=100, Z=Z)
    assert wiener.covariance_names == ["mu", "sigma", "gamma_0"]
    assert wiener.cb([150.0], Z=[1.0]).shape == (1, 2)


def test_666_process_rul_to_dict_is_json_ready():
    import json

    from surpyval.degradation import WienerProcessModel

    model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100)
    d = model.predict_rul(60.0).to_dict()
    assert json.loads(json.dumps(d))["rul"] == pytest.approx(d["rul"])
    assert isinstance(d["rul_interval"], list)


def test_665_wiener_functions_at_infinity():
    # 0, 1 and inf without a warning, as every univariate distribution
    # gives; they were NaN with "invalid value encountered in multiply".
    model = WienerProcessModel(0.5, 1.0, 10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert model.sf(np.inf) == 0.0
        assert model.ff(np.inf) == 1.0
        assert model.Hf(np.inf) == np.inf
        assert model.df(np.inf) == 0.0
        np.testing.assert_allclose(
            model.sf([5.0, np.inf]), [model.sf(5.0), 0.0], rtol=1e-15
        )


@pytest.mark.parametrize("process", ["wiener", "gamma"])
def test_746_Hf_at_time_zero_is_plus_zero(process):
    # The first passage cannot have happened at t = 0 (sf 1), and -log sf
    # there was -0.0 (#746).
    if process == "wiener":
        x, y, i = _simulate_wiener(0.5, 0.3, units=10, npts=10, dt=0.5, seed=0)
        m = WienerProcess.fit(x, y, i, threshold=10.0)
    else:
        x, y, i = _simulate_gamma(2.0, 1.0, units=10, npts=10, dt=0.5, seed=0)
        m = GammaProcess.fit(x, y, i, threshold=10.0)
    H = m.Hf(np.array([0.0]))
    assert np.all(H == 0) and not np.any(np.signbit(H))


# --------------------------------------------------------------------------
# A Wiener process with a drift at or below zero: its mean life is infinite
# --------------------------------------------------------------------------
# At zero drift the first passage over D is the Levy law (scale D**2 /
# sigma**2): every unit crosses, but the mean is infinite. Below zero a
# unit crosses only with probability exp(2 mu D / sigma**2), and given that
# it crosses its time is the Inverse-Gaussian of drift |mu|. ``mean`` used
# to return D / mu (negative, or a ZeroDivisionError at zero, where every
# method failed).


@pytest.mark.parametrize("mu", [0.0, -0.2, -1e-9])
def test_wiener_mean_is_infinite_without_positive_drift(mu):
    model = WienerProcessModel(mu=mu, sigma=1.0, threshold=10.0)
    assert model.mean() == np.inf
    assert model.mean(y0=4.0) == np.inf
    assert "inf" in repr(model)


def test_wiener_mean_is_infinite_without_positive_drift_under_stress():
    model = WienerProcessModel(
        mu=-0.2, sigma=1.0, threshold=10.0, gamma=[0.5], stress_ref=[1.0]
    )
    assert model.mean([2.0]) == np.inf


def test_wiener_zero_drift_is_the_levy_law():
    D, sigma = 10.0, 2.0
    model = WienerProcessModel(mu=0.0, sigma=sigma, threshold=D)
    levy = stats.levy(scale=D**2 / sigma**2)
    t = np.array([1.0, 10.0, 100.0, 1e4])
    np.testing.assert_allclose(model.ff(t), levy.cdf(t), rtol=1e-12)
    np.testing.assert_allclose(
        model.ff(t), 2 * stats.norm.cdf(-D / (sigma * np.sqrt(t))), rtol=1e-12
    )
    np.testing.assert_allclose(model.df(t), levy.pdf(t), rtol=1e-10)
    assert model.ff(np.inf) == 1.0
    p = np.array([0.1, 0.5, 0.9])
    np.testing.assert_allclose(model.qf(p), levy.ppf(p), rtol=1e-8)
    # the remaining life from a level of 6: the Levy law over 4
    rul = model.predict_rul(6.0, alpha_ci=0.1)
    rest = stats.levy(scale=4.0**2 / sigma**2)
    np.testing.assert_allclose(rul.rul, rest.ppf(0.5), rtol=1e-8)
    np.testing.assert_allclose(
        rul.rul_interval, rest.ppf([0.05, 0.95]), rtol=1e-8
    )
    draws = model.random(4000, random_state=3)
    assert stats.kstest(draws, levy.cdf).pvalue > 0.01


def test_wiener_negative_drift_is_a_defective_inverse_gaussian():
    mu, sigma, D = -0.05, 1.0, 10.0
    model = WienerProcessModel(mu=mu, sigma=sigma, threshold=D)
    up = WienerProcessModel(mu=-mu, sigma=sigma, threshold=D)
    ever = np.exp(2 * mu * D / sigma**2)  # 0.3679
    assert model.ff(np.inf) == pytest.approx(ever, rel=1e-14)
    t = np.array([5.0, 50.0, 500.0])
    np.testing.assert_allclose(model.ff(t), ever * up.ff(t), rtol=1e-10)
    np.testing.assert_allclose(model.df(t), ever * up.df(t), rtol=1e-10)
    # a B-life below the passage probability is the |mu| quantile at
    # p / ever; past it the life is never reached: inf
    np.testing.assert_allclose(
        model.qf([0.1, 0.3]), up.qf(np.array([0.1, 0.3]) / ever), rtol=1e-8
    )
    assert np.all(model.qf([0.5, 0.9]) == np.inf)
    rul = model.predict_rul(0.0)
    assert rul.rul == np.inf and rul.rul_interval[1] == np.inf
    np.testing.assert_allclose(
        rul.rul_interval[0], up.qf(0.025 / ever), rtol=1e-8
    )
    draws = model.random(20000, random_state=5)
    finite = np.isfinite(draws)
    assert finite.mean() == pytest.approx(ever, abs=0.015)
    assert stats.kstest(draws[finite], up.ff).pvalue > 0.01


def test_wiener_positive_drift_mean_unchanged():
    model = WienerProcessModel(mu=0.5, sigma=1.0, threshold=100.0)
    assert model.mean() == 200.0
    assert model.mean(y0=10.0) == 180.0


def _gamma_band_by_hand(alpha, beta, w, cov, t, z):
    """The Wald band on the logit of a gamma process's first-passage
    ``ff``, worked in 50-digit arithmetic: ``ff = Q(alpha t, beta w)``
    (the regularised upper incomplete gamma), its gradient in ``(alpha,
    beta)`` by mpmath's differentiation, ``se = sqrt(g' cov g)``, and
    ``expit(logit(ff) +- z se / (ff (1 - ff)))``; and ``1`` less the
    upper one, the lower bound on ``sf``."""
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 50

    def F(a, b):
        return mpmath.gammainc(a * t, b * w, mpmath.inf, regularized=True)

    a, b = mpmath.mpf(alpha), mpmath.mpf(beta)
    f = F(a, b)
    g = [mpmath.diff(lambda v: F(v, b), a), mpmath.diff(lambda v: F(a, v), b)]
    var = sum(g[i] * g[j] * cov[i][j] for i in range(2) for j in range(2))
    se_u = mpmath.sqrt(var) / (f * (1 - f))
    u = mpmath.log(f / (1 - f))

    def expit(v):
        return 1 / (1 + mpmath.exp(-v))

    up = expit(u + z * se_u)
    return float(f), float(expit(u - z * se_u)), float(up), float(1 - up)


def test_a_wear_process_band_holds_its_digits_where_ff_is_tiny_or_near_1():
    # A gamma process (alpha 2, beta 4, limit 100: mean passage 200) given
    # a covariance. Its ff runs from 1e-16 at t = 125 to 1 - 1e-8 at 260;
    # the band, differenced on sf near 1, read 1 at isolated times where
    # ff was below about 1e-9. It now matches the band worked by hand in
    # 50 digits, at both ends.
    from scipy.stats import norm

    from surpyval.degradation import GammaProcessModel

    cov = [[0.01, 0.002], [0.002, 0.04]]
    model = GammaProcessModel(alpha=2.0, beta=4.0, threshold=100)
    model._covariance = np.array(cov)
    t = np.array([125.0, 130.0, 135.0, 140.0, 160.0, 200.0, 250.0, 260.0])
    z = norm.ppf(0.90)  # one-sided 90%: 10% in the tail
    hand = np.array(
        [_gamma_band_by_hand(2.0, 4.0, 100.0, cov, x, z) for x in t]
    )
    np.testing.assert_allclose(model.ff(t), hand[:, 0], rtol=1e-9)
    upper = model.cb(t, on="ff", alpha_ci=0.10, bound="upper")
    lower = model.cb(t, on="ff", alpha_ci=0.10, bound="lower")
    np.testing.assert_allclose(upper, hand[:, 2], rtol=1e-6)
    np.testing.assert_allclose(lower, hand[:, 1], rtol=1e-6)
    two = model.cb(t, on="sf", alpha_ci=0.20)
    np.testing.assert_allclose(two[:, 0], hand[:, 3], rtol=1e-6)


def test_a_fitted_wear_process_band_never_jumps_to_1_at_small_ff():
    # Fitted gamma and Wiener processes on a fine grid from 0 to their
    # 99.5% passage time: the upper bound on ff rises with time and stays
    # below 1e-3 wherever ff itself is below 1e-9.
    from surpyval.degradation import GammaProcess, WienerProcess

    rng = np.random.default_rng(1)
    t = np.tile(np.arange(0, 101, 10.0), 12)
    i = np.repeat(np.arange(12), 11)
    steps = rng.gamma(5.0, 0.5, size=(12, 10))
    y = np.hstack([np.r_[0.0, np.cumsum(s)] for s in steps])
    for process in (GammaProcess, WienerProcess):
        model = process.fit(t, y, i, threshold=60.0, y0=0.0)
        fine = np.linspace(0.0, float(model.qf(0.995)), 2000)
        ff = np.ravel(model.ff(fine))
        upper = np.ravel(model.cb(fine, on="ff", alpha_ci=0.1, bound="upper"))
        assert np.all(np.diff(upper) >= -1e-12), process.__name__
        assert np.all(upper[ff < 1e-9] < 1e-3), process.__name__


def test_gamma_life_density_and_hazard_once_nearly_every_unit_has_failed():
    # The density was a difference of ff alone, which is 0 where ff is 1 to
    # double precision: the hazard fell to 0 from sf = 1e-12 on (#2276).
    # References: the incomplete gamma function in 60 digits
    model = GammaProcessModel(0.02, 2.0, 10.0)
    t = np.array([2000.0, 2500.0, 2700.0, 3000.0, 4000.0])
    df = [7.73269108183e-07, 2.33805467632e-10, 5.08994638617e-12]
    df += [9.43756494518e-15, 1.28960408096e-25]
    hf = [0.0145345803388, 0.0187661011982, 0.0202494173037]
    hf += [0.0222937166427, 0.0279304390717]
    np.testing.assert_allclose(model.df(t), df, rtol=1e-7)
    np.testing.assert_allclose(model.hf(t), hf, rtol=1e-7)
    # before the median it is the difference of ff, as it was
    t = np.array([300.0, 600.0, 900.0])
    assert np.all(model.ff(t) < 0.5)
    step = t * 1e-6
    change = model.ff(t + step) - model.ff(t - step)
    np.testing.assert_array_equal(
        model.df(t), change / ((t + step) - (t - step))
    )
