"""A proportional odds model's logs far out in either tail, where the
baseline's own density, survival and distribution function are below the
normal range of doubles (#2043).

The right values are the formulas at 60 digits: with the odds of failure
``o = e^-bz F_0 / S_0``, ``f = o' / (1 + o)^2``, ``F = o / (1 + o)`` and
``S = 1 / (1 + o)``.
"""

import autograd
import numpy as np
import pytest
from scipy.optimize import approx_fprime

import surpyval as sp

mpmath = pytest.importorskip("mpmath")

mp = mpmath.mp.clone()
mp.dps = 60

_NORMAL = (lambda w: mp.ncdf(w), lambda w: mp.ncdf(-w), lambda w: mp.npdf(w))
_EXTREME = (
    lambda w: -mp.expm1(-mp.exp(w)),
    lambda w: mp.exp(-mp.exp(w)),
    lambda w: mp.exp(w - mp.exp(w)),
)
_LOGISTIC = (
    lambda w: 1 / (1 + mp.exp(-w)),
    lambda w: 1 / (1 + mp.exp(w)),
    lambda w: mp.exp(-w) / (1 + mp.exp(-w)) ** 2,
)

#: The standard law of each baseline, whether it is of the log of time, and
#: the parameters that make it that law
_BASELINES = {
    "Normal": (_NORMAL, False, (0.0, 1.0)),
    "LogNormal": (_NORMAL, True, (0.0, 1.0)),
    "Logistic": (_LOGISTIC, False, (0.0, 1.0)),
    "LogLogistic": (_LOGISTIC, True, (1.0, 1.0)),
    "Gumbel": (_EXTREME, False, (0.0, 1.0)),
    "Weibull": (_EXTREME, True, (1.0, 1.0)),
}


def _right(name, w, b):
    """``(log f, log F, log S)`` with the baseline's standard variable at
    ``w`` and the coefficient ``b``, at ``z = 1``, and the time that is."""
    (F, S, f), logged, _ = _BASELINES[name]
    t = float(np.exp(w)) if logged else w
    w = mp.log(mp.mpf(t)) if logged else mp.mpf(w)
    phi = mp.exp(mp.mpf(b))
    odds = F(w) / S(w) / phi
    slope = f(w) / S(w) ** 2 / phi / (mp.mpf(t) if logged else 1)
    logs = (
        mp.log(slope) - 2 * mp.log1p(odds),
        mp.log(odds) - mp.log1p(odds),
        -mp.log1p(odds),
    )
    return t, [float(v) for v in logs]


@pytest.mark.parametrize("name", list(_BASELINES))
@pytest.mark.parametrize("b", [0.0, 2.0, -30.0])
def test_the_logs_keep_their_digits_far_out(name, b):
    # A normal's density and distribution function are below the doubles past
    # 38.6 standard deviations, an extreme value law's density where e^w is
    # above 745, and every F_0 below e^-745: the logs were -inf there, and
    # wrong a little before
    fitter = sp.PO(getattr(sp, name))
    params = (*_BASELINES[name][2], b)
    upper = [3.0, 6.0, 6.61, 6.7]
    if name in ("Normal", "LogNormal"):
        upper += [30.0, 38.2, 38.4, 39.0, 200.0]
    # (a time of e^-1000 is 0)
    lower = [] if _BASELINES[name][1] else [-1000.0]
    for w in [*lower, -600.0, -100.0, -39.0, -38.4, -30.0, -1.0, *upper]:
        t, right = _right(name, w, b)
        found = [
            float(np.ravel(fn(t, [[1.0]], *params))[0])
            for fn in (fitter.log_df, fitter.log_ff, fitter.log_sf)
        ]
        assert found == pytest.approx(right, rel=1e-9, abs=1e-12), w


@pytest.mark.parametrize("name", ["Normal", "Weibull"])
@pytest.mark.parametrize("function", ["log_df", "log_ff"])
def test_the_slopes_far_out_are_those_of_the_logs(name, function):
    # Far times beside ordinary ones: the search needs a slope from all
    fitter = sp.PO(getattr(sp, name))
    x = {
        "Normal": np.array([-60.0, -39.0, 0.4, 20.0, 39.0]),
        "Weibull": np.exp([-300.0, -1.0, 1.0, 5.0, 6.7]),
    }[name]
    Z = np.array([[0.3], [1.0], [-1.0], [0.5], [0.1]])

    def total(p):
        return autograd.numpy.sum(getattr(fitter, function)(x, Z, *p))

    at = np.array([*_BASELINES[name][2], 0.7])
    slope = autograd.grad(total)(at)
    assert slope == pytest.approx(approx_fprime(at, total, 1e-7), rel=1e-4)
    assert np.all(np.isfinite(autograd.hessian(total)(at)))


@pytest.mark.parametrize("name", list(_BASELINES))
@pytest.mark.parametrize("b", [-800.0, 800.0])
def test_the_values_where_the_multiplier_is_no_float(name, b):
    # e^-800 is 0 and e^800 inf: the values were 0 / 0, or inf times 0,
    # though the baseline makes up for it at the outer times
    fitter = sp.PO(getattr(sp, name))
    params = (*_BASELINES[name][2], b)
    # (the last: the baseline's own survival has no log in a float, and with
    # a hazard beyond them its product with it was nan)
    for w in (-600.0, -39.0, -1.0, 2.0, 6.6, 34.0, 720.0):
        if w == -600.0 and name in ("Normal", "LogNormal"):
            continue
        if w == 720.0 and _BASELINES[name][1]:
            continue
        t, (log_f, log_F, log_S) = _right(name, w, b)
        x, Z = [t, 1.3 if _BASELINES[name][1] else 0.3], [[1.0], [0.0]]
        # (a Gumbel's hazard at the last is e^720)
        log_h = log_f - log_S if np.isfinite(log_S) else np.inf
        right = [*np.exp([log_S, log_F, log_f, log_h]), -log_S]
        functions = (fitter.sf, fitter.ff, fitter.df, fitter.hf, fitter.Hf)
        found = [fn(x, Z, *params) for fn in functions]
        assert np.array(found)[:, 0] == pytest.approx(
            right, rel=1e-9, abs=1e-300
        ), w
        # (and a row at ordinary covariates keeps its own)
        alone = [fn(x[1:], Z[1:], *params)[0] for fn in functions]
        assert np.array(found)[:, 1] == pytest.approx(alone, rel=1e-12)


_EVERY = {
    "Weibull": (10.0, 1.7),
    "Exponential": (0.1,),
    "Rayleigh": (8.0,),
    "Gumbel": (5.0, 2.0),
    "GumbelLEV": (5.0, 2.0),
    "Gompertz": (1.0, 0.1),
    "Logistic": (5.0, 2.0),
    "LogLogistic": (5.0, 2.0),
    "Normal": (5.0, 2.0),
    "LogNormal": (1.5, 0.6),
    "Gamma": (2.0, 0.3),
    "ExpoWeibull": (8.0, 1.5, 0.8),
    "Uniform": (1.0, 12.0),
    "DiscreteWeibull": (0.9, 1.2),
}


@pytest.mark.parametrize("line", [-900.0, 900.0])
@pytest.mark.parametrize("name", list(_EVERY))
def test_a_row_far_out_leaves_the_others_as_they_are(name, line):
    # Late and early times, the end of a support and past it, and times that
    # are none: to the last bit what the same rows give without the far one
    fitter = sp.PO(getattr(sp, name))
    b = 0.5
    params = (*_EVERY[name], b)
    x = np.array([1e-6, 1.0, 3.0, 9.0, 12.0, 13.0, 45.0, 60.0, 80.0, 1e5])
    x = np.append(x, [np.inf, np.nan])
    if name == "DiscreteWeibull":
        x = np.append(np.ceil(x[:-3]), np.arange(3.0))
    Z = np.resize([0.7, -1.1, 3.0], x.size)[:, None]
    far = np.array([[line / b]])
    for function in ("sf", "ff", "hf", "df", "Hf"):
        fn = getattr(fitter, function)
        with np.errstate(all="ignore"):
            alone = fn(x, Z, *params)
            np.testing.assert_array_equal(
                getattr(fitter, f"_plain_{function}")(x, Z, *params), alone
            )
        for at in (0, 5, x.size):
            with np.errstate(all="ignore"):
                mixed = fn(
                    np.insert(x, at, 3.0),
                    np.insert(Z, at, far, axis=0),
                    *params,
                )
            rest = np.delete(mixed, at)
            np.testing.assert_array_equal(rest, alone, err_msg=function)
            if name != "DiscreteWeibull" or function != "df":
                assert np.isfinite(mixed[at]), function
    # and one row of covariates for every time
    sf, ff = (f(x[:9], far, *params) for f in (fitter.sf, fitter.ff))
    np.testing.assert_allclose(sf + ff, 1.0, rtol=1e-12)
    if name != "DiscreteWeibull":
        with np.errstate(all="ignore"):
            density = fitter.df(x[:10], far, *params)
        assert not np.any(np.isnan(density))


@pytest.mark.parametrize("name", ["Logistic", "Gumbel"])
def test_draws_where_the_multiplier_is_no_float(name):
    # A covariate near 2000 and a location that makes up for it: a logistic
    # model is then the one with its covariate near 0
    fitter = sp.PO(getattr(sp, name))
    mu, sigma, b = (7.8, 3.2, -0.9) if name == "Logistic" else (3e3, 2.0, -0.9)
    near, far = [[0.5], [1.5]], [[2000.5], [2001.5]]
    moved = mu - sigma * b * 2000.0
    draws, _ = fitter.random(40, far, moved, sigma, b, random_state=4)
    if name == "Logistic":
        want, _ = fitter.random(40, near, mu, sigma, b, random_state=4)
        np.testing.assert_allclose(draws, want, rtol=1e-9)
    # and each is where the survival is the uniform number it came from
    u = np.random.default_rng(4).uniform(0, 1, 80)
    Z = np.repeat(far, 40, axis=0)
    np.testing.assert_allclose(
        fitter.sf(draws, Z, moved, sigma, b), u, rtol=1e-8
    )


def test_a_time_with_no_density_has_none():
    # (the start of the support: 0, not a number that was lost)
    logs = sp.WeibullPO.log_ff([0.0, 1.0], [[0.0]], 2.0, 1.5, 0.3)
    assert logs[0] == -np.inf and np.isfinite(logs[1])


def test_a_location_that_runs_off_keeps_its_likelihood():
    # Left truncated lives with a hazard that falls: the search ran to where
    # all of them are 38 standard deviations out and more, and stopped at a
    # likelihood 1.12 higher than the parameters have, "unverified"
    r = np.random.default_rng([2043, 79, 38])
    r.integers(6)
    n, k = int(r.integers(18, 61)), int(r.integers(1, 3))
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)][:, :k], 3)
    x = 10 * r.weibull(1.8, n) * np.exp(-Z @ np.array([0.3, -0.4])[:k])
    x = np.round(x + 0.05, 4)
    tl = np.round(x * r.uniform(0.3, 0.97, n), 3)

    def right(params):
        mu, sigma, *b = (mp.mpf(float(v)) for v in params)
        total = mp.mpf(0)
        for t, entry, z in zip(x, tl, Z):
            phi = mp.exp(sum(c * mp.mpf(float(v)) for c, v in zip(b, z)))
            w, low = ((mp.mpf(float(v)) - mu) / sigma for v in (t, entry))
            odds, at_entry = (mp.ncdf(v) / mp.ncdf(-v) / phi for v in (w, low))
            slope = mp.npdf(w) / mp.ncdf(-w) ** 2 / phi / sigma
            total -= mp.log(slope) - 2 * mp.log1p(odds) + mp.log1p(at_entry)
        return float(total)

    model = sp.NormalPO.fit(x, Z, tl=tl)
    # where the search ran off to
    off = [-3.96476606e04, 3.94116999e02, -1.66501509, 1.82027889e-02]
    there = float(model.model.neg_ll(model.data, *off))
    assert there == pytest.approx(right(off), abs=1e-6)
    # It is not the best (#2400): there is an ordinary peak, 1.93 higher
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(right(model.params), abs=1e-6)
    assert there - model.neg_ll() == pytest.approx(1.92877, abs=1e-4)


#: The windows of the ages below: none, from an age, to an age, and both
_WINDOWS = [(-np.inf, np.inf), (3.0, np.inf), (-np.inf, 9.0), (3.0, 9.0)]


def _exact_neg_ll(name, kind, window, params, z):
    """Minus the log-likelihood of one unit at the age 5, or between 5 and 6,
    at 60 digits, by the odds of failure alone."""
    (F, S, f), logged, _ = _BASELINES[name]

    def standard(t):
        if logged:  # (a Weibull's log t, times its shape)
            return (mp.log(t) - mp.log(params[0])) * params[1]
        return (mp.mpf(t) - params[0]) / params[1]

    def odds(t):
        w = standard(t)
        return F(w) / S(w) * mp.exp(-params[2] * mp.mpf(z))

    def failed_by(t):
        if np.isinf(t):
            return mp.mpf(t > 0)
        return odds(t) / (1 + odds(t))

    low, high = window
    if kind == 0:
        slope = params[1] / 5 if logged else 1 / params[1]
        w = standard(5)
        chance = f(w) / S(w) ** 2 * slope * mp.exp(-params[2] * mp.mpf(z))
        chance /= (1 + odds(5)) ** 2
    else:
        first = {1: 5.0, -1: low, 2: 5.0}[kind]
        last = {1: high, -1: 5.0, 2: 6.0}[kind]
        chance = failed_by(last) - failed_by(first)
    return -mp.log(chance / (failed_by(high) - failed_by(low)))


@pytest.mark.parametrize("window", _WINDOWS)
@pytest.mark.parametrize("kind", [0, 1, -1, 2])
@pytest.mark.parametrize(
    "name, params",
    [
        # the baseline's survival makes up for e^735, or more than does, or
        # falls short of it by far
        ("Logistic", (-4000.0, 5.5, -735.0)),
        ("Logistic", (-4300.0, 5.5, -735.0)),
        ("Logistic", (-3000.0, 5.5, -735.0)),
        ("Weibull", (0.05, 1.4, -735.0)),
        ("Weibull", (0.02, 1.2, -735.0)),
        ("Normal", (-70.0, 2.0, -735.0)),
    ],
)
def test_each_kind_of_row_where_the_multiplier_is_no_float(
    name, params, kind, window
):
    fitter = sp.PO(getattr(sp, name))
    x = [[5.0, 6.0]] if kind == 2 else [5.0]
    low, high = window
    data = sp.SurpyvalData(x, c=[kind], tl=[low], tr=[high])
    data.add_covariates([[-1.0]])

    def exact(*p):
        return _exact_neg_ll(name, kind, window, p, -1.0)

    at = [mp.mpf(p) for p in params]
    right = float(exact(*at))
    slope = [
        float(mp.diff(exact, tuple(at), tuple(int(i == j) for i in range(3))))
        for j in range(3)
    ]
    found = float(fitter.neg_ll(data, *params))
    assert found == pytest.approx(right, rel=1e-10, abs=1e-10)
    of = autograd.grad(lambda p: fitter.neg_ll(data, *p))(np.array(params))
    # (what a small share of the parameter adds, to the rounding of a sum
    # whose terms are up to a thousand)
    scaled = of * params, np.array(slope) * params
    np.testing.assert_allclose(*scaled, rtol=1e-8, atol=1e-10)
