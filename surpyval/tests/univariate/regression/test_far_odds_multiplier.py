"""Proportional odds with covariates measured far from 0 (#2532): the odds
multiplier ``e^(beta'Z)`` passes the largest double, or falls below the
smallest, where the baseline makes up for it. The likelihood was ``nan``
there, and a search for a bound stopped short with no word."""

import warnings

import autograd
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton
from surpyval.univariate.regression._likelihood import regression_neg_ll

X = [23.82777204150177, 31.38799777707429, 25.89165423069104,
     22.91845875265214, 22.078573702241574, 27.205631045162775,
     40.04893007876649, 26.10650432812986]  # fmt: skip
C = [0, 0, 0, 1, 0, 1, -1, 0]
Z = np.array([29.874002273686553, 30.094039536663022, 30.033839380013923,
              29.91502232157165, 29.97457425203685, 30.058637364421692,
              30.181250567766167, 30.071625047182508])  # fmt: skip


@pytest.mark.parametrize("middle", [0.0, 30.0, 60.0])
def test_a_bound_does_not_depend_on_where_the_covariate_is_measured(middle):
    """The upper bound was 23.517 for the covariate as given, and infinite
    in 0.36 with 60 taken from it, where the multiplier underflows."""
    model = sp.LogisticPO.fit(X, Z=(Z - middle)[:, None], c=C)
    np.testing.assert_allclose(
        model.param_cb("coef_0", method="lr"),
        [-0.55414507, 43.14679663],
        rtol=1e-6,
    )


# Every kind of row: failures, running, found failed, ranges, late entries,
# exits and windows
ROWS = dict(
    x=[25.0, 27.0, 29.0, 31.0, 26.0, 28.0, 30.0, [24.0, 26.5], [27.0, 27.5],
       26.0, 28.5, 27.0, 29.5],
    c=[0, 0, 0, 1, 1, -1, -1, 2, 2, 0, 0, 1, 0],
    tl=[-np.inf] * 9 + [22.0, 25.0, 24.0, -np.inf],
    tr=[np.inf] * 11 + [32.0, 31.0],
)  # fmt: skip
NEAR = np.linspace(-0.4, 0.5, 13)[[3, 7, 1, 9, 5, 11, 0, 2, 12, 8, 4, 10, 6]]


@pytest.mark.parametrize("coef", [0.8, 3.0, 24.0, -24.0, -3.0])
@pytest.mark.parametrize("middle", [30.0, 300.0, -300.0])
def test_likelihood_and_slopes_at_a_multiplier_of_any_size(coef, middle):
    """A Logistic baseline with its place moved by ``sigma beta m`` is the
    same model with ``m`` taken from the covariate: so are the log-likelihood
    and, by the chain rule, its slopes. ``beta m`` is up to 7200."""
    near = sp.LogisticPO.fit(Z=NEAR[:, None], **ROWS)
    far = sp.LogisticPO.fit(Z=(NEAR + 1e-9 * middle)[:, None], **ROWS)
    data = far.data
    for name in ("Z", "Z_o", "Z_r", "Z_l", "Z_i", "Z_t"):
        there = np.asarray(getattr(near.data, name))
        setattr(data, name, there + middle)

    def neg_ll(of):
        return lambda p: regression_neg_ll(sp.LogisticPO, of, *p)

    mu, sigma = 27.5, 1.3
    at = np.array([mu, sigma, coef])
    moved = np.array([mu - sigma * coef * middle, sigma, coef])
    value = neg_ll(near.data)(at)
    assert np.isfinite(value)
    np.testing.assert_allclose(neg_ll(data)(moved), value, rtol=1e-9)
    d_mu, d_sigma, d_coef = autograd.grad(neg_ll(data))(moved)
    found = [
        d_mu,
        d_sigma - coef * middle * d_mu,
        d_coef - sigma * middle * d_mu,
    ]
    wanted = autograd.grad(neg_ll(near.data))(at)
    np.testing.assert_allclose(
        found, wanted, rtol=1e-7, atol=1e-9 * abs(coef * middle)
    )


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_a_multiplier_as_small_as_the_baseline(sign):
    """``F_0`` (or ``S_0``) is lost where its log is near -709.8, and a
    multiplier as small (or 1 over it, as large) is still a double: their sum
    lost half of itself, and the log density up to 1.39. The odds of a
    Logistic baseline, ``beta z - w``, say what each value is."""
    x = np.array([10.0])
    ends = np.arange(-716.0, -699.0, 0.25)
    wrong = []
    for w in sign * ends:
        for off in (-1.5, 0.0, 0.7, 40.0):
            # at x: log F_0 is near w (w < 0), or log S_0 near -w
            line = w - off
            mu, sigma = x[0] - 2.0 * w, 2.0
            args = (x, np.array([[1.0]]), mu, sigma, line)
            log_s, log_f = -np.logaddexp(0, off), -np.logaddexp(0, -off)
            wanted = {
                "log_sf": log_s,
                "log_ff": log_f,
                "log_df": log_s + log_f - np.log(sigma),
                "sf": np.exp(log_s),
                "ff": np.exp(log_f),
                "df": np.exp(log_s + log_f) / sigma,
                "hf": np.exp(log_f) / sigma,
                "Hf": -log_s,
            }
            for name, value in wanted.items():
                got = float(getattr(sp.LogisticPO, name)(*args)[0])
                if not np.isclose(got, value, rtol=1e-9, atol=1e-11):
                    wrong.append((name, w, off, got, value))
    assert not wrong, wrong[:3]


def _made_up(s):
    """8 lives with three covariates near 30, and 40 with
    two."""
    r = np.random.default_rng([s, 2524])
    n, k = int(r.choice([8, 15, 40, 120])), int(r.integers(1, 4))
    z = r.normal(size=(n, k)) * r.choice([0.05, 0.1, 1])
    z = z + r.choice([0, 30, 30, 60, 300])
    if r.random() < 0.3:
        z[:, 0] = r.integers(0, 2, n)
    e = r.logistic(size=n)
    by = (z[:, 0] - z[:, 0].mean()) / (z[:, 0].std() + 1e-9)
    low = 10 * (3 + 0.4 * e + 0.2 * by)
    high, c, m = low.copy(), np.zeros(n, int), r.random(n)
    if r.random() < 0.7:
        c[m < 0.25] = 1
        c[(m > 0.25) & (m < 0.35)] = -1
        within = (m > 0.35) & (m < 0.5)
        c[within] = 2
        high[within] = low[within] + r.exponential(2, within.sum()) + 0.05
    w = r.integers(1, 4, n) if r.random() < 0.4 else np.ones(n, int)
    x = np.column_stack([low, high]) if (c == 2).any() else low
    return x, z, c, w


@pytest.mark.parametrize(
    "s, name, alpha, side, end",
    [
        (85, "coef_0", 0.05, 0, -17.42348),
        (529, "sigma", 0.01, 0, 2.94664),
        (529, "coef_0", 0.01, 1, 29.95540),
    ],
)
def test_bounds_beside_a_multiplier_as_small_as_the_baseline(
    s, name, alpha, side, end
):
    """They were -18.179 and, once an infinite multiplier was mended,
    2.8301, in silence; and right with the means taken off."""
    x, z, c, n = _made_up(s)
    for middle in (0.0, z.mean(axis=0)):
        model = sp.LogisticPO.fit(x, Z=z - middle, c=c, n=n)
        bound = model.param_cb(name, method="lr", alpha_ci=alpha)
        np.testing.assert_allclose(bound[side], end, rtol=2e-6)


@pytest.mark.parametrize("name", ["Poisson", "Geometric"])
def test_counts_at_a_multiplier_of_any_size(name):
    """On a discrete baseline the chances of all counts add up to 1, and the
    log of each is that of ``df``."""
    fitter = sp.PO(getattr(sp, name))
    params = [40.0] if name == "Poisson" else [0.05]
    k = np.arange(1.0, 400.0)
    for coef in (0.5, 24.0, -24.0):
        # (a multiplier of e^(+-745) and further is 0 or infinite)
        z = np.full((k.size, 1), 31.5)
        log_p = fitter.log_df(k, z, *params, coef)
        log_s = fitter.log_sf(k, z, *params, coef)
        log_f = fitter.log_ff(k, z, *params, coef)
        assert not np.isnan(np.r_[log_p, log_s, log_f]).any()
        first = np.logaddexp(log_s[0], log_f[0])
        np.testing.assert_allclose(first, 0.0, atol=1e-12)
        total = np.logaddexp.reduce(np.r_[log_p[1:], log_s[-1], log_f[0]])
        np.testing.assert_allclose(total, 0.0, atol=1e-9)


BESIDE_30 = [
    [24.58, 60.1, 11.73, 38.99, 37.85, 5.149, 46.48, 4.705, 32.1, 18.65,
     12.06, 10.39],
    [29.8409, 29.927, 30.1084, 29.9604, 29.9603, 30.1748, 29.8735, 30.1551,
     29.9055, 30.0893, 30.0694, 30.0718],
    [0, -1, 0, 0, -1, 0, 1, 0, 1, 1, 1, -1],
]  # fmt: skip


def _far_sample(s):
    r = np.random.default_rng([s, 2536])
    n = int(r.choice([12, 20, 40]))
    z = r.normal(size=n) * float(r.choice([0.1, 0.3, 1]))
    z = z + float(r.choice([30, 30, 300, -30]))
    y = 3 + 0.5 * r.logistic(size=n) - 0.3 * (z - z.mean()) / z.std()
    m = r.random(n)
    return np.exp(y), z, np.where(m < 0.25, 1, np.where(m < 0.35, -1, 0))


@pytest.mark.parametrize("moved", [0.0, -30.0, 30.0, 70.0])
def test_a_scale_far_out_is_no_run_off(moved):
    """The baseline of a covariate near 30 has an alpha of 6e90, at a peak:
    twice the fall one unit of its log to either side is 4e-4. It was "no
    finite maximum", beside a ``maximum_exists`` of True (#2532)."""
    x, z, c = BESIDE_30
    Z = np.array(z)[:, None] + moved
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = sp.PO(sp.Weibull).fit(x, Z=Z, c=c)
    assert not any("No finite maximum" in str(w.message) for w in said)
    # (from an alpha of 1e154 on no double holds its second slope)
    states = ("verified", "not proven") if moved <= 0 else ("unverified",)
    assert model.maximum in states
    assert model.maximum_exists
    # (a LogLogistic from here on out)
    best = 21.0703377 if moved == -30.0 else 21.116347
    np.testing.assert_allclose(model.neg_ll(), best, atol=2e-6)
    if moved == 0.0:
        # (in 60 digits; [-36.5, -6.4] with the second slope that was wrong)
        np.testing.assert_allclose(
            model.param_cb("coef_0"), [-40.2193219, -2.65711365], rtol=1e-4
        )


@pytest.mark.parametrize(
    "s, best", [(28, 50.126912), (106, 118.290202), (108, 136.770591)]
)
def test_a_peak_is_never_said_to_rise(s, best):
    x, z, c = _far_sample(s)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.PO(sp.Weibull).fit(x, Z=z[:, None], c=c)
    assert model.maximum in ("verified", "not proven")
    np.testing.assert_allclose(model.neg_ll(), best, atol=2e-6)


def test_no_finite_maximum_is_not_said_where_there_is_one(monkeypatch):
    """Whatever the search made of it."""
    x, z, c = BESIDE_30

    def ran_off(fun, verdict, *_, **__):
        return verdict._replace(
            maximum="no finite maximum", runaway=[], baseline=("alpha",)
        )

    monkeypatch.setattr(_fit_skeleton, "_only_needed", ran_off)
    with pytest.warns(UserWarning, match="have a best answer") as said:
        model = sp.PO(sp.Weibull).fit(x, Z=np.array(z)[:, None], c=c)
    assert not any("No finite maximum" in str(w.message) for w in said)
    assert model.maximum == "unverified" and model.maximum_exists


def _standard_errors_in_full(model, x, Z, c):
    """Those of a ``WeibullPO``, from second differences of its log-likelihood
    in 60 digits, each unknown counted in its own size."""
    mp = pytest.importorskip("mpmath")
    with mp.workdps(60):
        at = [mp.mpf(float(p)) for p in model.params]
        rows = [(mp.mpf(a), mp.mpf(z), code) for a, z, code in zip(x, Z, c)]

        def neg_ll(moves):
            alpha, beta, coef = (p * (1 + m) for p, m in zip(at, moves))
            total = mp.mpf(0)
            for a, z, code in rows:
                H = mp.exp(beta * mp.log(a / alpha))
                # the log odds of having failed by then
                odds = mp.log(mp.expm1(H)) - coef * z
                alive = -mp.log1p(mp.exp(odds))
                if code == 0:
                    rate = mp.log(beta / a) + mp.log(H) + H
                    total -= rate - mp.log(mp.expm1(H)) + odds + 2 * alive
                else:
                    total -= alive if code == 1 else odds + alive
            return total

        d = mp.mpf(10) ** -18
        H = mp.matrix(3, 3)
        for i, j in np.ndindex(3, 3):
            for a, b in np.ndindex(2, 2):
                moves = [mp.mpf(0)] * 3
                moves[i] += (1 - 2 * a) * d
                moves[j] += (1 - 2 * b) * d
                H[i, j] += (-1) ** (a + b) * neg_ll(moves) / (4 * d * d)
        assert float(neg_ll([0, 0, 0])) == pytest.approx(model.neg_ll())
        C = H**-1
        return [float(abs(at[i]) * mp.sqrt(C[i, i])) for i in range(3)]


@pytest.mark.parametrize(
    "x, z, c",
    [
        # alpha at 1e91, where its fourth power is no double
        (
            [24.58, 60.1, 11.73, 38.99, 37.85, 5.149, 46.48, 4.705, 32.1,
             18.65, 12.06, 10.39],
            [29.8409, 29.927, 30.1084, 29.9604, 29.9603, 30.1748, 29.8735,
             30.1551, 29.9055, 30.0893, 30.0694, 30.0718],
            [0, -1, 0, 0, -1, 0, 1, 0, 1, 1, 1, -1],
        ),
        # and at 1e-115, with a multiplier of 1e90
        (
            [52.95, 6.9, 7.173, 19.01, 35.0, 15.69, 8.881, 18.33, 2.787,
             40.45, 19.72, 38.51],
            [30.3206, 29.2266, 29.3023, 29.946, 30.1703, 29.7636, 30.0118,
             29.9539, 29.0367, 30.2207, 30.2085, 30.5095],
            [0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0],
        ),
    ],
)  # fmt: skip
def test_standard_errors_with_the_baseline_far_off(x, z, c):
    """They were 20% and 40% too small, with no word."""
    with warnings.catch_warnings():
        # (nor is either a baseline that runs off: the slopes are 0 there)
        warnings.simplefilter("error")
        model = sp.PO(sp.Weibull).fit(x, Z=np.array(z)[:, None], c=c)
        low, high = model.param_cb("coef_0")
    assert model.maximum == "not proven"
    found = model.standard_errors()
    found = list(found.values()) if isinstance(found, dict) else found
    np.testing.assert_allclose(
        found, _standard_errors_in_full(model, x, z, c), rtol=1e-4
    )
    half = 1.959963985 * found[2]
    np.testing.assert_allclose(
        [low, high], model.params[2] + np.array([-half, half])
    )


def test_a_coefficient_that_does_run_off_is_said_to():
    """Its profile only rises from -20 to -1600, in 400 digits, so slowly that
    a search over the others that has not arrived reads it as falling."""
    x = [6, 7.8, 14.7, 3.4, 2.4, 2.1, 6.3, 11.8]
    z = [1.08, 0.51, -0.04, -1.05, -0.02, -0.41, -3.08, -0.46]
    tl = [5.4, 6.13, 8.82, 2.06, 0.62, -np.inf, -np.inf, 2.47]
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.LogisticPO.fit(
            x,
            Z=np.array(z)[:, None],
            c=[0, 0, 1, 1, 1, 1, 1, 1],
            n=[2, 1, 3, 2, 2, 2, 3, 2],
            tl=tl,
        )
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is not True
