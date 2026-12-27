"""A zero-inflated model with a negative offset: some units fail before 0,
and the mass ``f0`` arrives at 0 (#2043).

``F(x) = (p - f0) F_b(x - gamma) + f0 [x >= 0]``, ``F_b`` the
distribution's own. Every function, the likelihood of every kind of row, the
bounds and the draws follow it. The references are that formula written out
here, numerical integration of ``sf`` and draws by hand; with ``gamma >= 0``
nothing fails before 0, and the values are those of the formulas as they
were before.
"""

import json
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.bayes._lean import LeanLikelihood
from surpyval.bayes.likelihood import LogLikelihood
from surpyval.tests._helpers import quietly
from surpyval.utils.surpyval_data import SurpyvalData

BASES = {
    "Weibull": [10.0, 2.0],
    "Gamma": [2.0, 0.3],
    "LogNormal": [2.0, 0.5],
    "Exponential": [0.1],
}
F0, GAMMA = 0.2, -5.0
X = np.array([-6.0, -4.0, -0.5, -1e-9, 0.0, 1e-9, 0.5, 4.0, 12.0])


def _model(name, p=None, hr=None, gamma=GAMMA):
    return getattr(sp, name).from_params(
        BASES[name], gamma=gamma, f0=F0, lfp_p=p, hr=hr
    )


def _survival(name, x, p, hr, gamma=GAMMA):
    base = getattr(sp, name).from_params(BASES[name])
    F = np.where(x < gamma, 0.0, base.ff(np.maximum(x - gamma, 0.0)))
    top = 1.0 if p is None else p
    return (1 - (top - F0) * F - F0 * (x >= 0)) ** (hr or 1.0)


CASES = [
    (name, p, hr) for name in BASES for p in (None, 0.7) for hr in (None, 1.7)
]


@pytest.mark.parametrize("name, p, hr", CASES)
def test_the_functions_are_the_formula(name, p, hr):
    m = _model(name, p, hr)
    R = _survival(name, X, p, hr)
    np.testing.assert_allclose(m.sf(X), R, rtol=1e-12)
    np.testing.assert_allclose(m.ff(X), 1 - R, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(m.Hf(X), -np.log(R), rtol=1e-9, atol=1e-15)
    # The mass at 0, and its hazard given survival to it
    before = float(m.sf(np.nextafter(0.0, -1.0)))
    mass = before - float(m.sf(0.0))
    assert m.df(0.0) == pytest.approx(mass, rel=1e-12)
    assert m.hf(0.0) == pytest.approx(mass / before, rel=1e-12)
    # Elsewhere the density is the slope of ff
    t, h = np.array([-4.0, -0.5, 0.5, 4.0]), 1e-5
    slope = (m.ff(t + h) - m.ff(t - h)) / (2 * h)
    np.testing.assert_allclose(m.df(t), slope, rtol=1e-6)
    np.testing.assert_allclose(m.hf(t), m.df(t) / m.sf(t), rtol=1e-9)
    np.testing.assert_allclose(
        m.cs(3.0, [-4.0, -1.0, 2.0]),
        m.sf([-1.0, 2.0, 5.0]) / m.sf([-4.0, -1.0, 2.0]),
        rtol=1e-12,
    )


@pytest.mark.parametrize("name, p, hr", CASES)
def test_the_quantile_is_0_across_the_mass(name, p, hr):
    m = _model(name, p, hr)
    lo = float(m.ff(np.nextafter(0.0, -1.0)))
    hi = float(m.ff(0.0))
    assert np.all(m.qf([lo + 1e-12, (lo + hi) / 2, hi - 1e-12]) == 0)
    top = float(m.ff(np.inf)) if p is not None else 1.0
    u = np.array([0.01, 0.5 * lo, 0.99 * lo, hi + 0.01, (hi + top) / 2])
    q = m.qf(u)
    assert np.all(q[:3] < 0) and np.all(q[3:] > 0)
    np.testing.assert_allclose(m.ff(q), u, rtol=1e-9)
    np.testing.assert_allclose(m.isf(1 - u), q, rtol=1e-8)
    assert m.qf(0.0) == GAMMA or name == "LogNormal"


@pytest.mark.parametrize("name, p, hr", CASES)
def test_the_draws_are_the_models(name, p, hr):
    m = _model(name, p, hr)
    n = 40_000
    draws = m.random(n, random_state=1)
    for t in (-4.0, -1.0, 0.0, 5.0, 15.0):
        F = float(m.ff(t))
        got = float(np.mean(draws <= t))
        assert abs(got - F) < 4.5 * np.sqrt(F * (1 - F) / n)
    window = m.random(n, a=-2.0, b=3.0, random_state=2)
    want = (m.ff(0.0) - m.ff(-2.0)) / (m.ff(3.0) - m.ff(-2.0))
    assert np.all((window > -2) & (window <= 3))
    assert abs(np.mean(window <= 0) - want) < 4.5 * np.sqrt(0.25 / n)


def _area(m, a):
    cuts = [a] + [t for t in (0.0, 20.0, 60.0, 200.0, 4000.0) if t > a]
    return sum(
        quad(lambda t: float(m.sf(t)), i, j, epsabs=0, epsrel=1e-11)[0]
        for i, j in zip(cuts, cuts[1:])
    )


@pytest.mark.parametrize("hr", [None, 1.7])
@pytest.mark.parametrize("name", BASES)
def test_the_means_are_the_area_under_sf(name, hr):
    m = _model(name, None, hr)
    mean = GAMMA + _area(m, GAMMA)
    assert m.mean() == pytest.approx(mean, rel=1e-7)
    second = GAMMA**2 + sum(
        quad(lambda t: 2 * t * float(m.sf(t)), i, j, epsabs=0, epsrel=1e-11)[0]
        for i, j in ((GAMMA, 0), (0, 20), (20, 60), (60, 200), (200, 4000))
    )
    assert m.moment(2) == pytest.approx(second, rel=1e-7)
    assert m.var() == pytest.approx(second - mean**2, rel=1e-6)
    for t in (-8.0, -4.0, -1.0, 2.0):
        start = max(t, GAMMA)
        want = (start - t) + _area(m, start) / float(m.sf(t))
        assert m.mrl(t) == pytest.approx(want, rel=1e-7)
    tau = quad(lambda t: float(m.sf(t)), 0, 12, epsrel=1e-11)[0]
    assert m.mean(tau=12.0) == pytest.approx(tau, rel=1e-9)


def _every_row():
    """Every kind of row on each side of 0, with truncation on some."""
    rows = [
        # x_l, x_r, c, n, tl, tr
        (-3, -3, 0, 1, -np.inf, -0.5),
        (-1, -1, 0, 2, -2.5, np.inf),
        (0, 0, 0, 3, -np.inf, np.inf),
        (0, 0, 0, 1, -1, 12),
        (2, 2, 0, 2, 0, np.inf),
        (9, 9, 0, 1, 1, 20),
        (-2, -2, 1, 1, -np.inf, np.inf),
        (0, 0, 1, 2, -np.inf, np.inf),
        (5, 5, 1, 1, 0, np.inf),
        (-1.5, -1.5, -1, 1, -np.inf, np.inf),
        (0, 0, -1, 1, -np.inf, np.inf),
        (3, 3, -1, 2, -np.inf, np.inf),
        (-2.5, -1, 2, 1, -np.inf, np.inf),
        (-1, 2, 2, 1, -np.inf, np.inf),
        (0, 3, 2, 2, -np.inf, np.inf),
        (1, 6, 2, 1, 0.5, np.inf),
    ]
    a = np.array(rows, dtype=float)
    data = SurpyvalData(
        x=a[:, :2], c=a[:, 2].astype(int), n=a[:, 3].astype(int), t=a[:, 4:]
    )
    return rows, data


@pytest.mark.parametrize("hr", [1.0, 1.6])
@pytest.mark.parametrize("p", [1.0, 0.8])
@pytest.mark.parametrize("name", ["Weibull", "Gamma", "LogNormal"])
def test_the_likelihood_is_the_sum_over_the_rows(name, p, hr):
    dist, (rows, data) = getattr(sp, name), _every_row()
    m = _model(name, None if p == 1 else p, None if hr == 1 else hr)
    before = np.nextafter(0.0, -1.0)

    def up_to(t):
        return 1.0 if t == np.inf else float(m.ff(t))

    def opens(t):
        # (a window that opens at 0 holds the mass there)
        return 0.0 if t == -np.inf else float(m.ff(before if t == 0 else t))

    want = 0.0
    for xl, xr, c, n, tl, tr in rows:
        chance = {
            0: lambda: float(m.df(xl)),
            1: lambda: float(m.sf(xl)),
            -1: lambda: up_to(xl),
            2: lambda: up_to(xr) - opens(xl),
        }[c]()
        want += n * (np.log(chance) - np.log(up_to(tr) - opens(tl)))
    core = BASES[name]
    got = -float(dist._neg_ll_func(data, *core, GAMMA, F0, p, hr=hr))
    assert got == pytest.approx(want, abs=1e-10)
    if hr == 1:
        theta = np.array([GAMMA, *core, *([p] if p < 1 else []), F0])
        bayes = LogLikelihood(dist, data, True, p < 1, True)(theta[None, :])
        lean = LeanLikelihood(dist, data, True, p < 1, True)(theta)
        assert float(np.ravel(bayes)[0]) == pytest.approx(want, abs=1e-10)
        assert float(lean) == pytest.approx(want, abs=1e-10)


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(3)
    x = _model("Weibull").random(150, random_state=3)
    c = np.zeros(150, dtype=int)
    k = rng.permutation(150)[:30]
    c[k[:15]], c[k[15:]] = 1, -1
    x[k[:15]] -= 0.5
    x[k[15:]] += 0.5
    return x, c, quietly(sp.Weibull.fit, x, c=c, offset=True, zi=True)


def _free_neg_ll(m):
    """The likelihood over ``(alpha, beta, gamma, f0)``, written here."""
    x, c = m.surv_data.x, m.surv_data.c

    def F(t, v):
        own = -np.expm1(-((np.maximum(t - v[2], 0) / v[0]) ** v[1]))
        return (1 - v[3]) * own + v[3] * (t >= 0)

    def neg_ll(v):
        if not (v[0] > 0 and v[1] > 0 and 0 < v[3] < 1):
            return 1e9
        with np.errstate(all="ignore"):
            z = (x - v[2]) / v[0]
            dens = np.log(v[1] / v[0] * (1 - v[3])) + (v[1] - 1) * np.log(z)
            dens = np.where(x == 0, np.log(v[3]), dens - z ** v[1])
            ll = np.where(c == 0, dens, 0.0)
            ll = np.where(c == 1, np.log1p(-F(x, v)), ll)
            ll = np.where(c == -1, np.log(F(x, v)), ll)
        total = -float(np.sum(m.surv_data.n * ll))
        return total if np.isfinite(total) else 1e9

    return neg_ll, F


def test_a_refit_finds_the_model(fitted):
    x, c, m = fitted
    assert m.maximum == "local maximum" and m.gamma < 0
    neg_ll, _ = _free_neg_ll(m)
    at = np.array([*m.params, m.gamma, m.f0])
    assert neg_ll(at) == pytest.approx(m.neg_ll(), abs=1e-8)
    best = minimize(
        neg_ll,
        at * [1.1, 0.95, 1.05, 1.1],
        method="Nelder-Mead",
        options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000),
    )
    assert best.fun == pytest.approx(m.neg_ll(), abs=1e-6)
    # Its functions are kept by to_dict, and move with the unit of time
    again = sp.from_dict(json.loads(json.dumps(m.to_dict())))
    np.testing.assert_array_equal(again.ff(X), m.ff(X))
    np.testing.assert_allclose(
        m.rescale_time(24.0).ff(X / 24.0), m.ff(X), rtol=1e-9
    )


def test_a_likelihood_ratio_bound_before_0(fitted):
    _, _, m = fitted
    neg_ll, F = _free_neg_ll(m)
    at = np.array([*m.params, m.gamma, m.f0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        end = m.cb(-1.0, on="ff", method="lr", bound="upper")
    held = minimize(
        neg_ll,
        at,
        method="SLSQP",
        constraints={"type": "eq", "fun": lambda v: 10 * (F(-1.0, v) - end)},
        options=dict(ftol=1e-12, maxiter=400),
    )
    drop = 2 * (held.fun - m.neg_ll())
    assert end > m.ff(-1.0)
    assert drop == pytest.approx(chi2.ppf(0.9, 1), abs=1e-4)


def test_the_wald_bounds_are_the_delta_methods(fitted):
    _, _, m = fitted
    t = np.array([-4.0, -0.5, 6.0])
    phi = np.array([*m.params, m.f0])
    cov = m.covariance()

    def at(v):
        return sp.Weibull.from_params(v[:2], gamma=m.gamma, f0=v[2])

    for on in ("hf", "df"):
        jac = []
        for i in range(3):
            step = np.zeros(3)
            step[i] = 1e-6 * phi[i]
            up, down = (getattr(at(phi + s * step), on)(t) for s in (1, -1))
            jac.append((up - down) / (2 * step[i]))
        sd = np.sqrt(np.einsum("ik,ij,jk->k", jac, cov, jac))
        value = getattr(m, on)(t)
        got = quietly(m.cb, t, on=on)
        np.testing.assert_allclose(
            got[:, 1], value * np.exp(1.959963985 * sd / value), rtol=1e-6
        )


def test_every_bound_runs_before_0(fitted):
    _, _, m = fitted
    lo, hi = m.ff([-1e-12, 0.0])
    p = [0.3 * lo, (lo + hi) / 2, 0.6]
    for how in ("wald", "bootstrap"):
        kw = {"method": how}
        if how == "bootstrap":
            kw.update(n_boot=25, random_state=1)
        q = quietly(m.quantile_cb, p, **kw)
        assert q[0, 0] <= m.qf(p[0]) <= q[0, 1]
        if how == "wald":
            np.testing.assert_array_equal(q[1], [0, 0])
        for on in ("sf", "ff", "Hf"):
            b = quietly(m.cb, [-2.0, 0.0, 3.0], on=on, **kw)
            value = getattr(m, on)([-2.0, 0.0, 3.0])
            assert np.all((b[:, 0] < value) & (value < b[:, 1]))
        b = quietly(m.mrl_cb, [-2.0, 3.0], **kw)
        assert np.all((b[:, 0] < b[:, 1]) & np.isfinite(b).all())
    # A probability near an edge of the mass is warned of
    with pytest.warns(UserWarning, match="not to be trusted"):
        m.quantile_cb(0.97 * lo)


def test_the_check_of_a_bound_can_go_below_0():
    # (it held every time of a zero-inflated fit at 0 or more)
    x = _model("Weibull").random(40, random_state=3)
    m = quietly(sp.Weibull.fit, x, offset=True, zi=True)
    check = quietly(m.bound_check, on="quantile", x=0.05, bound="lower")
    assert m.qf(0.05) < 0 and "agrees" in str(check)


def test_a_left_censored_row_before_0_bounds_the_offset():
    # The mass at 0 does not explain a failure known to be before -3
    x = np.array([-3.0, 0, 0, 2, 4, 5, 6, 7, 8, 9, 11, 12])
    c = np.array([-1] + [0] * 11)
    m = quietly(sp.Weibull.fit, x, c=c, offset=True, zi=True)
    assert m.gamma < -3
    assert np.isfinite(m.neg_ll()) and m.ff(-3.0) > 0


def test_a_cause_of_failure_that_can_come_before_0():
    a = _model("Weibull")
    b = sp.Weibull.from_params([12.0, 1.8], gamma=-2.0)
    model = sp.ParametricCompetingRisks.from_fitted({"a": a, "b": b})
    x = np.array([-3.0, -1.0, 0.0, 2.0, 15.0, 1e3])
    both = model.cif(x, "a") + model.cif(x, "b")
    np.testing.assert_allclose(both, model.ff(x), rtol=1e-11)
    before = quad(
        lambda t: float(a.df(t) * b.sf(t)), -5, -1, points=[-2], epsrel=1e-11
    )[0]
    assert model.cif(-1.0, "a") == pytest.approx(before, rel=1e-9)


def test_the_bayesian_model_agrees_with_its_draws():
    x = _model("Weibull").random(80, random_state=3)
    m = quietly(sp.Weibull.fit_bayes, x, offset=True, zi=True)
    n = 40_000
    draws = m.random(n, random_state=1)
    for t in (-3.0, -0.5, 0.0, 4.0):
        F = float(m.ff(t))
        assert abs(np.mean(draws <= t) - F) < 4.5 * np.sqrt(F * (1 - F) / n)
        assert float(m.sf(t)) == pytest.approx(1 - F, abs=1e-12)
    lo, hi = m.ff([-1e-12, 0.0])
    assert m.qf((lo + hi) / 2) == 0
    for u in (0.4 * lo, hi + 0.1):
        assert float(m.ff(m.qf(u))) == pytest.approx(u, rel=1e-9)


@pytest.mark.parametrize("gamma", [None, 0.0, 3.0])
@pytest.mark.parametrize("name", BASES)
def test_with_no_negative_offset_every_bit_is_the_same(name, gamma):
    # The formulas before: nothing fails before 0
    m = _model(name, 0.7, None, gamma)
    base = getattr(sp, name)
    g, core = gamma or 0.0, BASES[name]
    F = np.where(X - g < 0, 0.0, base.ff(X - g, *core))
    S = np.where(X - g < 0, 1.0, base.sf(X - g, *core))
    q = 0.7 - F0
    ff = np.where(X < 0, 0.0, F0 + q * F)
    sf = np.where(X < 0, 1.0, 1 - 0.7 + q * S)
    np.testing.assert_array_equal(m.ff(X), ff)
    np.testing.assert_array_equal(m.sf(X), sf)
    assert m.hf(0.0) == m.df(0.0) == F0
    u = np.linspace(0, 0.69, 24)
    with np.errstate(all="ignore"):
        want = g + base.qf(np.clip((u - F0) / q, 0, 1), *core)
    np.testing.assert_array_equal(m.qf(u), np.where(u <= F0, 0.0, want))


# 93 units, some before 0: the quantile's search stayed at 0, the quantile
# all over the mass, where the region goes past it
_PAST = dict(
    x=[
        -4.194,
        3.88,
        5.614,
        3.323,
        1.294,
        0,
        0.515,
        2.816,
        1.135,
        6.783,
        -4.343,
        1.743,
        0,
        12.362,
        9.064,
        3.81,
        8.237,
        0,
        0,
        1.422,
        13.033,
        -3.77,
        0,
        -4.165,
        2.541,
        -0.056,
        -1.246,
        6.433,
        3.305,
        3.413,
        0,
        -2.505,
        0.629,
        11.484,
        4.69,
        8.406,
        0.599,
        -3.285,
        1.203,
        2.479,
        -4.065,
        8.549,
        7.322,
        -2.7,
        -1.28,
        1.186,
        -3.008,
        0,
        3.2,
        2.979,
        0.042,
        0,
        -3.409,
        0,
        -0.119,
        -0.174,
        0.839,
        -0.402,
        8.438,
        3.101,
        0,
        0.729,
        0,
        -2.908,
        1.738,
        -0.319,
        -2.634,
        0,
        1.348,
        -0.223,
        2.447,
        0,
        1.409,
        -0.845,
        -0.136,
        3.714,
        10.28,
        0,
        4.785,
        0,
        2.041,
        0,
        2.022,
        -0.528,
        4.105,
        -3.906,
        9.932,
        -3.318,
        1.728,
        4.244,
        0,
        -4.612,
        -3.62,
    ],
    c=[
        1,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        0,
        1,
        -1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        1,
        -1,
        0,
        -1,
        -1,
        1,
        0,
        -1,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        -1,
        -1,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        1,
        0,
        1,
        0,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        -1,
        0,
        0,
        0,
    ],
)


def _past_deviance(model, t, p):
    """The deviance of the best fit whose quantile at ``p`` is ``t``, by a
    likelihood written here."""
    x, c = np.array(_PAST["x"], dtype=float), np.array(_PAST["c"])

    def neg_ll(v, f0=None):
        a, b, g = np.exp(v[0]), np.exp(v[1]), v[2]
        F = lambda s: -np.expm1(-((np.maximum(s - g, 0) / a) ** b))  # noqa
        if f0 is None:
            z = F(t)
            f0 = (p - z) / (1 - z) if t >= 0 else 1 - p / z
        if not (0 < f0 < 1 and g < 0):
            return 1e10
        u = np.maximum(x - g, 0) / a
        dens = (1 - f0) * b / a * u ** (b - 1) * np.exp(-(u**b))
        dens = np.where(x == 0, f0, dens)
        ff = (1 - f0) * F(x) + f0 * (x >= 0)
        out = -np.sum(
            np.log(np.where(c == 0, dens, np.where(c == 1, 1 - ff, ff)))
        )
        return out if np.isfinite(out) else 1e10

    start = np.array([*np.log(model.params), model.gamma])
    options = {"xatol": 1e-9, "fatol": 1e-10, "maxiter": 5000}
    with np.errstate(all="ignore"):
        best = neg_ll(start, model.f0)
        # (an offset further out brings the starts to where f0 > 0)
        held = min(
            minimize(
                neg_ll,
                start - [0, 0, further],
                method="Nelder-Mead",
                options=options,
            ).fun
            for further in (0.0, 0.5, 2.0)
        )
    return 2 * (held - best)


def test_a_quantile_bound_goes_past_the_mass():
    model = sp.Weibull.fit(**_PAST, zi=True, offset=True)
    assert np.all(model.qf([0.25, 0.3, 0.35]) == 0.0)
    alpha = 0.05
    # p, and which end is past 0 (the band on ff says so too)
    for p, past in ((0.35, 1), (0.25, 0), (0.3, None)):
        ends = np.ravel(model.quantile_cb(p, alpha_ci=alpha, method="lr"))
        least = np.ravel(model.cb(0.0, on="ff", alpha_ci=alpha, method="lr"))
        most = np.ravel(model.cb(-1e-9, on="ff", alpha_ci=alpha, method="lr"))
        assert (ends[1] > 0) == (least[0] < p) == (past == 1)
        assert (ends[0] < 0) == (most[1] > p) == (past == 0)
        if past is not None:
            assert _past_deviance(model, ends[past], p) == pytest.approx(
                chi2.ppf(1 - alpha, 1), rel=1e-3
            )


def test_the_way_out_from_the_mass():
    from surpyval.univariate.parametric.parametric import _crossing_out

    t, met = _crossing_out(lambda t: t - 40.0, 0.0, True)
    assert t == pytest.approx(40.0, rel=1e-7) and met
    t, met = _crossing_out(lambda t: -t - 1e-4, 3.0, False)
    assert t == pytest.approx(-1e-4, rel=1e-7) and met
    # not past 0, never reached, and a jump: the side still in the region
    assert _crossing_out(lambda t: 0.1, 0.0, True) == (0.0, True)
    assert _crossing_out(lambda t: -0.1, 0.0, True) == (np.inf, True)
    t, met = _crossing_out(lambda t: -0.1 if t < 5 else 0.1, 0.0, True)
    assert 4.999 < t < 5 and not met


# 30 units whose offset is fitted above 0 (0.42), with some below it in the
# region: a quantile there can be below 0
_ABOVE = [0, 0, 0, 9.58, 6.2, 11.7, 10.06, 4.71, 1.76, 9.47, 9.67, 2.64,
          10.18, 6.52, 11.03, 8.76, 8.15, 9.26, 3.81, 3.31, 3.57, 6.04, 8.39,
          3.53, 4.63, 12.54, 6.02, 2.25, 13.73, 9.38]  # fmt: skip


def test_a_quantile_bound_goes_below_an_offset_fitted_above_0():
    model = sp.Weibull.fit(_ABOVE, zi=True, offset=True)
    assert model.gamma > 0
    # The end worked out by a likelihood apart, the quantile held and the
    # rest refitted
    lower = np.ravel(model.quantile_cb(0.0265, alpha_ci=0.2, method="lr"))[0]
    assert lower == pytest.approx(-0.18763, abs=1e-5)
    most = np.ravel(model.cb(-1e-9, on="ff", alpha_ci=0.2, method="lr"))
    assert most[1] > 0.0265
    check = quietly(
        model.bound_check, 0.0265, on="quantile", alpha_ci=0.2, method="lr"
    )
    # (the upper bound is 0, on the mass: to hold it there is no constraint)
    assert check.status == ["agrees", "not held"]
    # One held at 0 or above has nothing before the mass
    held = sp.Weibull.fit(_ABOVE, zi=True, offset=True, fixed={"gamma": 0.4})
    assert np.ravel(held.quantile_cb(0.0265, 0.2, method="lr"))[0] == 0.0
