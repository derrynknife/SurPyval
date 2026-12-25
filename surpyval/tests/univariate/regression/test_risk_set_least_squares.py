"""Where Aalen's least-squares fit at each event time stops, and what it is,
do not depend on the units, the origin or the coding of a covariate.

It stops at the first event time at which the units at risk cannot tell the
covariates apart. That was read from the rank of ``X'YX`` as given. With a
covariate of 10,000 and more, a date in days or a length in nanometres, its
entries differ so much in size that every matrix looked singular:
``AalenAdditive`` stopped at time 0 and predicted nan, and ``CoxAalen``
refused the data. With one arm of a trial gone and the arms coded by a
z-score, rounding made a singular matrix look regular, and the fit went on.
"""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval import AalenAdditive, CoxAalen
from surpyval.diagnostics.odds_additive import aalen_cumulative_coefficients
from surpyval.tests.univariate.regression.test_aalen_exact import exact_fit
from surpyval.univariate.regression.proportional_hazards.diagnostics import (
    _risk_set_means,
)
from surpyval.utils.ipcw import censoring_factors

#: A covariate ``z`` of about 1 in other units, or from another origin.
CHANGES = {
    "as it is": lambda z: z,
    "10,000 more": lambda z: z + 1e4,
    "a date in days": lambda z: np.round(100 * z) + 738_000,
    "a year to a tenth": lambda z: np.round(2000 + 0.1 * z, 1),
    "1e8 times": lambda z: 1e8 * z,
    "1e-8 times": lambda z: 1e-8 * z,
    "a millionth apart": lambda z: 1.7 + 1e-6 * np.round(z, 1),
}


def _sample(seed, size=None):
    r = np.random.default_rng([2026, 12, seed])
    n = int(r.integers(6, 30)) if size is None else size
    z = r.normal(size=n)
    arm = (r.random(n) < 0.4).astype(float)
    tl = np.where(r.random(n) < 0.4, np.round(r.uniform(0, 1, n), 1), 0.0)
    x = np.round(tl + r.exponential(1 / (0.3 + 0.3 * arm)) + 0.1, 1)
    c = (r.random(n) < 0.3).astype(int)
    c[np.argmin(x)] = 0
    return x, c, tl, z, arm, r


def _hazards(times, B, tl, x, Z):
    """The cumulative hazard at each time of the units at risk there."""
    for t, row in zip(times, B):
        for i in np.flatnonzero((tl < t) & (x >= t)):
            z = [Fraction(float(v)) for v in Z[i]]
            yield t, i, float(row[0] + sum(b * v for b, v in zip(row[1:], z)))


@pytest.mark.filterwarnings(
    "ignore:.*stopped at", "ignore:.*effective sample size"
)
@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("change", CHANGES)
def test_the_fit_is_the_one_in_fractions_in_any_units(change, beside):
    """Alone, and ``beside`` an arm coded 0 and 1, with weights in every
    third sample."""
    stops = 0
    for seed in range(40):
        x, c, tl, z, arm, r = _sample(seed)
        Z = CHANGES[change](z)[:, None]
        if beside:
            Z = np.c_[Z, arm]
            if np.ptp(arm) == 0:
                continue
        w = np.round(r.uniform(0.5, 2, len(x)), 2) if seed % 3 == 0 else None
        ones = np.ones(len(x))
        times, B = exact_fit(x, c, tl, Z, ones if w is None else w)
        model = AalenAdditive.fit(x, Z, c=c, tl=tl, w=w)
        assert not model.aliased.size
        assert_allclose(model.x, times)
        k = {t: j for j, t in enumerate(times)}
        for t, i, H in _hazards(times, B, tl, x, Z):
            got = model.B[k[t]] @ np.r_[1.0, Z[i]]
            assert_allclose(got, H, rtol=1e-7, atol=1e-7)
        stops += len(times) < len(np.unique(x[c == 0]))
    assert stops >= 10


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("late", [False, True])
def test_an_arm_that_is_gone_is_seen_however_it_is_coded(late):
    """Two arms of 1,500 units in all. The fit goes on to the last event
    that has units of both at risk: with z-scores it went on past it in 1 to
    3 samples of 10, by up to hundreds of events."""
    for seed in range(10):
        x, c, tl, _, arm, _ = _sample(seed, 1500)
        x = x + np.linspace(0, 0.04, x.size)  # (few ties)
        tl = tl if late else None
        last = min(x[arm == 0].max(), x[arm == 1].max())
        used = x[(c == 0) & (x <= last)]
        for code in (
            arm,
            (arm - arm.mean()) / arm.std(),
            0.1 + 0.6 * arm,
            1e4 + arm / 3,
        ):
            assert AalenAdditive.fit(x, code, c=c, tl=tl).x[-1] == used.max()


@pytest.mark.filterwarnings("ignore:.*stopped at")
def test_an_arm_of_three_that_is_gone_is_seen():
    """As two columns that are both nought point something for the first."""
    for seed in range(10):
        x, c, _, z, _, _ = _sample(seed, 900)
        x = x + np.linspace(0, 0.04, x.size)
        arm = np.digitize(z, [-0.5, 0.5])
        Z = np.c_[arm == 1, arm == 2].astype(float)
        last = min(x[arm == k].max() for k in range(3))
        used = x[(c == 0) & (x <= last)]
        for code in (Z, (Z - Z.mean(0)) / Z.std(0), Z @ [[1, 0.3], [0.7, 1]]):
            assert AalenAdditive.fit(x, code, c=c).x[-1] == used.max()


FAR = ["10,000 more", "a date in days", "1e8 times", "1e-8 times"]


def _far(z, change):
    """``z``, and a multiple of it in other units."""
    return (np.round(z, 2), CHANGES[change](np.round(z, 2)))


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("change", FAR)
@pytest.mark.parametrize("how", ["plain", "weighted", "penalised"])
def test_bounds_and_tests_do_not_depend_on_the_units(change, how):
    x, c, tl, z, arm, r = _sample(3, 150)
    options = {
        "plain": {},
        "weighted": {"w": np.round(r.uniform(0.5, 2, 150), 2)},
        "penalised": {"penalizer": 0.5},
    }[how]
    fits, rows = [], []
    for v in _far(z, change):
        Z = np.c_[v, arm]
        fits.append(AalenAdditive.fit(x, Z, c=c, tl=tl, **options))
        rows.append(Z[:4])
    at = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    assert_allclose(fits[1].x, fits[0].x)
    Hf = [m.Hf(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(Hf[1], Hf[0], rtol=1e-8)
    bands = [m.cb(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(bands[1], bands[0], atol=1e-5)
    # the arm's own effect, and its test
    assert_allclose(fits[1].B[:, 2], fits[0].B[:, 2], atol=1e-9)
    assert_allclose(fits[1].B_var[:, 2], fits[0].B_var[:, 2], rtol=1e-6)
    if how == "plain":
        tests = [
            m.constant_effects_test(n_sim=50, random_state=1) for m in fits
        ]
        assert_allclose(tests[1].iloc[2], tests[0].iloc[2], rtol=1e-6)
        ps = ["KS p", "CvM p"]
        assert_allclose(tests[1][ps].iloc[1:], tests[0][ps].iloc[1:])


@pytest.mark.filterwarnings("ignore:.*stopped at")
@pytest.mark.parametrize("change", FAR)
def test_cox_aalen_takes_an_additive_covariate_in_any_units(change):
    x, c, tl, z, arm, _ = _sample(4, 200)
    fits, rows = [], []
    for v in _far(z, change):
        Z = np.c_[v, arm]
        fits.append(CoxAalen.fit(x, Z, c=c, tl=tl, additive=[0]))
        rows.append(Z[:4])
    at = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    assert_allclose(fits[1].x, fits[0].x)
    assert_allclose(fits[1].beta, fits[0].beta, rtol=1e-8)
    assert_allclose(fits[1].covariance(), fits[0].covariance(), rtol=1e-8)
    Hf = [m.Hf(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(Hf[1], Hf[0], rtol=1e-8)
    bands = [m.cb(at, Z) for m, Z in zip(fits, rows)]
    assert_allclose(bands[1], bands[0], atol=1e-5)


def test_cox_aalen_refuses_a_multiplicative_covariate_too_far_from_0():
    """Its curves are those at 0, where no float holds them: they were 0,
    and every prediction nan, with nothing said."""
    x, c, _, z, arm, _ = _sample(4, 200)
    x, day = np.round(x * np.exp(0.5 * z), 3), np.round(100 * z) + 738_000
    with pytest.raises(ValueError, match="Subtract a constant.*median") as e:
        CoxAalen.fit(x, np.c_[arm, day], c=c, additive=[0])
    assert "column(s) 1 of Z" in str(e.value)
    middle = float(str(e.value).split("median (")[1].split(")")[0])
    model = CoxAalen.fit(x, np.c_[arm, day - middle], c=c, additive=[0])
    near = CoxAalen.fit(
        x, np.c_[arm, (day - 738_000) / 100], c=c, additive=[0]
    )
    assert_allclose(100 * model.beta, near.beta, rtol=1e-8)
    at = np.median(x)
    assert_allclose(
        model.cb(at, [[1.0, 738_100 - middle]]), near.cb(at, [[1.0, 1.0]])
    )


def test_the_curves_beside_a_parametric_fit_take_any_units():
    """Those a diagnostic draws beside a parametric additive hazards fit."""
    x, c, tl, z, arm, _ = _sample(5, 120)
    out = [
        aalen_cumulative_coefficients(x, np.c_[v, arm], c=c, tl=tl)
        for v in _far(z, "a date in days")
    ]
    assert len(out[0]["time"]) > 20
    assert_allclose(out[1]["time"], out[0]["time"])
    assert_allclose(out[1]["cum"][:, 2], out[0]["cum"][:, 2], atol=1e-9)
    assert_allclose(out[1]["var"][:, 2], out[0]["var"][:, 2], rtol=1e-6)


def test_the_means_behind_the_schoenfeld_residuals_with_late_entries():
    """Units that enter late with hazard ratios of e^20 and more: the mean
    covariate among those at risk before they do was 5e-8 off at e^16, and
    noise beyond, as they were added and taken away again."""
    r = np.random.default_rng([2026, 12, 100])
    n, beta = 40, np.array([1.0, 0.3])
    Z = np.round(r.normal(size=(n, 2)), 2)
    x, tl = np.sort(np.round(r.uniform(1, 10, n), 3)), np.zeros(n)
    tl[30:], Z[30:, 0] = 5.0, Z[30:, 0] + 40.0
    data = dict(x=x, c=np.zeros(n, int), n=np.ones(n), Z=Z, tl=tl)
    times, means, S0, *_ = _risk_set_means(data, beta)
    w = np.exp(Z @ beta)
    for t, mean, total in zip(times, means, S0):
        there = np.flatnonzero((tl < t) & (x >= t))
        assert_allclose(total, math.fsum(w[there]), rtol=1e-13)
        for j in range(2):
            top = math.fsum(w[there] * Z[there, j])
            assert_allclose(
                mean[j] * total, top, rtol=1e-12, atol=1e-13 * total
            )


def test_whole_numbers_as_weights_of_very_different_sizes():
    """Censored units that weigh 1e12 and 1e15 times the one that stays:
    the factor was one less a share, which leaves 4 digits, and 1."""
    x, n = np.array([1.0, 2.0, 3.0]), np.array([1e12, 1e15, 1.0])
    _, factor = censoring_factors(x, np.array([True, True, False]), n)
    exact = [
        Fraction(10**15 + 1, 10**15 + 10**12 + 1),
        Fraction(1, 10**15 + 1),
        1,
    ]
    assert_allclose(factor, [float(v) for v in exact], rtol=1e-15)


def test_nothing_is_said_of_good_data_far_from_0():
    """200 units with a covariate of 10,000 and more stopped "at t = 0:
    the 200 units at risk cannot separate the additive covariates"."""
    x, _, _, z, _, _ = _sample(6, 200)
    x = x + np.linspace(0, 0.04, 200)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = AalenAdditive.fit(x, 1e4 + z)
    assert model.x.size >= 197
    assert np.isfinite(model.sf(np.median(x), [[1e4]])).all()
    assert all("units at risk" in str(w.message) for w in caught)
    assert "the 200 units" not in "".join(str(w.message) for w in caught)
