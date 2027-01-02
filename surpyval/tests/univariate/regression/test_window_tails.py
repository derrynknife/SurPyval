"""The probability of a window with two ends (an interval-censored row, a
truncation window) in the regressions' likelihood, far out in both tails.

It was ``log(max(F(high) - F(low), 2.2e-308))``. Next to 1 the difference
loses its digits and then is 0, and a unit there counted for a constant
708 whatever the parameters were: the fit no longer saw it. The references
are the distributions' own formulas at 60 digits (mpmath) or closed forms.
"""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad, hessian
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood,
)
from surpyval.univariate.regression._likelihood import (
    model_log_window,
    model_log_window_error,
    regression_neg_ll,
    regression_row_ll,
)
from surpyval.univariate.regression._robust import row_log_likelihood
from surpyval.utils.no_maximum import PASSED_CHECKS, fit_anyway

mp = pytest.importorskip("mpmath")

DIGITS = 60


def _from_hazard(H):
    return -mp.expm1(-H), mp.exp(-H)


def _from_z(z):
    root = mp.sqrt(2)
    return mp.erfc(-z / root) / 2, mp.erfc(z / root) / 2


#: Each baseline's ``(F, S)`` at 60 digits, and the parameters used.
BASELINES = {
    "Exponential": (lambda x, r: _from_hazard(r * x), (0.1,)),
    "Weibull": (lambda x, a, b: _from_hazard((x / a) ** b), (10.0, 1.7)),
    "Gumbel": (lambda x, m, s: _from_hazard(mp.exp((x - m) / s)), (10.0, 3.0)),
    "Normal": (lambda x, m, s: _from_z((x - m) / s), (10.0, 3.0)),
    "LogNormal": (lambda x, m, s: _from_z((mp.log(x) - m) / s), (2.0, 0.6)),
    "Logistic": (
        lambda x, m, s: (
            1 / (1 + mp.exp((m - x) / s)),
            1 / (1 + mp.exp((x - m) / s)),
        ),
        (10.0, 2.0),
    ),
    "Gamma": (
        lambda x, a, b: (
            mp.gammainc(a, 0, b * x, regularized=True),
            mp.gammainc(a, b * x, mp.inf, regularized=True),
        ),
        (2.5, 0.3),
    ),
}
WHOLE_LINE = ("Gumbel", "Normal", "Logistic")
BETA = 0.7
WIDTHS = (1e-9, 1e-6, 1e-3, 1.0, 30.0)


def _ends(name):
    if name in WHOLE_LINE:
        return np.array([-20.0, 0.0, 5.0, 9.0, 12.0, 25.0, 40.0, 80.0])
    return np.array([1e-8, 1e-3, 0.1, 1.0, 5.0, 12.0, 40.0, 200.0, 900.0])


def _log_mass(kind, name, low, high, eta, given=None):
    """The log probability of the window, by the digits set."""
    F0S0, usual = BASELINES[name]
    given = usual if given is None else given
    given = [mp.mpf(v) for v in given]
    phi = mp.exp(mp.mpf(eta))

    def FS(x):
        x = mp.mpf(float(x))
        if kind == "AFT":
            return F0S0(phi * x, *given)
        F, S = F0S0(x, *given)
        if kind == "PO":
            return F / (F + phi * S), phi * S / (F + phi * S)
        H = -mp.log(S) if S < 0.9 else -mp.log1p(-F)
        return _from_hazard(phi * H)

    (F_l, S_l), (F_r, S_r) = FS(low), FS(high)
    return mp.log(S_l - S_r if F_l > 0.5 else F_r - F_l)


@pytest.mark.parametrize("name", BASELINES)
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_a_window_has_its_digits_in_both_tails(kind, name):
    fitter = getattr(sp, kind)(getattr(sp, name))
    params = (*BASELINES[name][1], BETA)
    low = _ends(name)
    with mp.workdps(DIGITS):
        for width in WIDTHS:
            for z in (-1.5, 0.0, 2.0):
                Z = np.full((low.size, 1), z)
                got = model_log_window(fitter, low, low + width, Z, *params)
                for a, b, value in zip(low, low + width, got):
                    true = float(_log_mass(kind, name, a, b, BETA * z))
                    if np.isfinite(true):
                        assert abs(value - true) <= 1e-7 * max(1, abs(true))


#: Laws so flat that a window of any width in time holds next to none of the
#: units: ``F`` shares most or all of its digits at the two ends.
FLAT = [
    ("Weibull", (10.0, 1e-6)),
    ("Weibull", (1e-150, 1e-17)),
    ("Logistic", (10.0, 1e10)),
    ("LogNormal", (2.0, 1e7)),
    ("LogNormal", (5.6e12, 1.3e13)),
    ("Normal", (10.0, 1e13)),
    ("Gumbel", (10.0, 1e11)),
]


@pytest.mark.parametrize("name, given", FLAT)
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_a_window_wide_in_time_that_holds_next_to_none(kind, name, given):
    # It was the hazard at the middle time times the width (a sixth too
    # little from t to 5 t), or, where the ends had no digit left between
    # them, the smallest number there is
    fitter = getattr(sp, kind)(getattr(sp, name))
    low = np.array([0.3, 2.0, 2.0, 7.0])
    high = np.array([0.3 + 1e-9, 2.1, 10.0, 700.0])
    with mp.workdps(200):
        for eta in (-300.0, -3.0, 0.0, 3.0, 300.0):
            if kind == "AFT" and name in WHOLE_LINE and abs(eta) > 3:
                continue  # (wide in this law's own time too)
            Z = np.full((low.size, 1), eta)
            got = model_log_window(fitter, low, high, Z, *given, 1.0)
            for a, b, value in zip(low, high, got):
                true = float(_log_mass(kind, name, a, b, eta, given))
                assert value == pytest.approx(true, rel=1e-6, abs=1e-6)


def test_a_flat_law_far_out_has_the_likelihood_of_its_limit():
    # As the law flattens every life is as likely at any log t of its
    # window, whatever its covariates: a density of 1 / (t log(tr / tl)).
    # At this point, to which a refit had gone for its better likelihood,
    # the negative log-likelihood was -2,133 for 13.5.
    x = np.array([4.0, 9.0, 6.0, 12.0, 3.0, 8.0])
    Z = np.array([0.6, -0.4, 0.1, -1.1, 0.2, 0.9])[:, None]
    tl, tr = 0.5 * x, np.array([3.0, 1.5, 2.0, 5.0, 4.0, 1.2]) * x
    limit = np.log(x * np.log(tr / tl)).sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullPO.fit(x, Z, tl=tl, tr=tr)
    got = model.model.neg_ll(model.data, 1.25e-159, 2.2e-17, 300.0)
    assert got == pytest.approx(limit, abs=1e-6)


@pytest.mark.parametrize("name", BASELINES)
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_how_far_off_a_window_can_be(kind, name):
    fitter = getattr(sp, kind)(getattr(sp, name))
    laws = [BASELINES[name][1]] + [g for n, g in FLAT if n == name]
    low = _ends(name)
    for given in laws:
        for width in WIDTHS:
            for z in (-1.5, 0.0, 2.0):
                args = (low, low + width, np.full((low.size, 1), z))
                got = model_log_window(fitter, *args, *given, BETA)
                error = model_log_window_error(fitter, *args, *given, BETA)
                assert np.all(error >= 0) and np.all(error < 1e-4)
                with mp.workdps(200):
                    for a, b, value, off in zip(low, low + width, got, error):
                        true = _log_mass(kind, name, a, b, BETA * z, given)
                        if mp.isfinite(true):
                            # (and the rounding of the log itself)
                            off = 10 * off + 1e-13 * max(1, abs(true))
                            assert abs(value - true) <= off


def _log_mass_by_the_log_age(name, given, low, high, log_phi):
    """The log probability of a window under an AFT, from the logs of the
    factors of its scaled age."""

    def FS(x):
        y = mp.log(mp.mpf(x)) + mp.mpf(log_phi)
        if name == "LogNormal":
            return _from_z((y - mp.mpf(given[0])) / mp.mpf(given[1]))
        if name == "Exponential":
            return _from_hazard(mp.exp(y + mp.log(mp.mpf(given[0]))))
        if name == "Gamma":
            at = mp.exp(y) * mp.mpf(given[1])
            F = mp.gammainc(mp.mpf(given[0]), 0, at, regularized=True)
            return F, 1 - F
        z = (y - mp.log(mp.mpf(given[0]))) * mp.mpf(given[1])
        if name == "ExpoWeibull":
            F = (-mp.expm1(-mp.exp(z))) ** mp.mpf(given[2])
            return F, 1 - F
        if name == "Weibull":
            return _from_hazard(mp.exp(z))
        return 1 / (1 + mp.exp(-z)), 1 / (1 + mp.exp(z))

    (F_l, S_l), (F_r, S_r) = FS(low), FS(high)
    return float(mp.log(S_l - S_r if F_l > 0.5 else F_r - F_l))


@pytest.mark.parametrize(
    "name, given, log_phis",
    [
        # x e^(beta'Z) / alpha at 1e-314, 1e-321, 1e-323 and below: the last
        # but one was -0.999 for -16.517, and was called known
        ("Weibull", (1e250, 1e-6), (-148.0, -164.0, -169.0, -187.0)),
        ("Weibull", (3.8e260, 1e-6), (-120.0, -145.0, -160.0, -900.0)),
        ("Weibull", (1e-250, 1e-6), (100.0, 140.0, 170.0, 800.0)),
        ("Weibull", (4e306, 1e-6), (0.0, 700.0, 720.0)),
        ("LogLogistic", (1e250, 1e-6), (-148.0, -169.0, -187.0)),
        ("LogNormal", (-700.0, 300.0), (-600.0, -710.0, -745.0, -900.0)),
        ("LogNormal", (700.0, 300.0), (600.0, 710.0, 900.0)),
        ("Exponential", (1e-200,), (-240.0, 460.0, 465.0)),
        ("Gamma", (1e-6, 1e-250), (-100.0, -148.0, -169.0, -187.0)),
        ("ExpoWeibull", (1e250, 1e-6, 2.0), (-100.0, -148.0, -187.0)),
    ],
)
def test_a_scaled_age_out_of_a_doubles_range(name, given, log_phis):
    # Right, or said not to be known
    fitter = sp.AFT(getattr(sp, name))
    low, high = np.array([10.0]), np.array([12.0])
    Z = np.array([[1.0]])
    # (past 1e300 a scale is as good as past the largest double)
    by_logs = name not in ("Gamma", "ExpoWeibull") and given[0] < 1e300
    for log_phi in log_phis:
        args = (low, high, Z, *given, log_phi)
        got = model_log_window(fitter, *args)[0]
        error = model_log_window_error(fitter, *args)[0]
        with mp.workdps(900):
            true = _log_mass_by_the_log_age(name, given, 10.0, 12.0, log_phi)
        assert np.isfinite(error) or not by_logs
        if np.isfinite(error):
            off = 10 * error + 1e-12 * abs(true)
            assert error < 1e-7 and abs(got - true) <= off


def test_the_gradient_where_the_scaled_age_is_out_of_range():
    fitter = sp.AFT(sp.Weibull)
    at = np.array([1e250, 1e-6, -169.0])
    low, high, Z = np.array([10.0]), np.array([12.0]), np.array([[1.0]])
    got = grad(lambda p: anp.sum(model_log_window(fitter, low, high, Z, *p)))(
        at
    )

    def value(log_alpha, shape, log_phi):
        def H(x):
            return mp.exp((mp.log(x) + log_phi - log_alpha) * shape)

        return -H(10) + mp.log(-mp.expm1(H(10) - H(12)))

    with mp.workdps(200):
        point = (mp.log(mp.mpf(at[0])), mp.mpf(at[1]), mp.mpf(at[2]))
        true = [
            float(mp.diff(value, point, tuple(int(i == j) for i in range(3))))
            for j in range(3)
        ]
    got[0] *= at[0]
    np.testing.assert_allclose(got, true, rtol=1e-6)


@pytest.mark.parametrize("family", ["PH", "PO", "Distributional", "Life"])
def test_a_scale_at_the_end_of_a_doubles_range(family):
    # The other families divide the age by the scale, and the shape by it
    x = sp.Weibull.random(60, 10.0, 1.5, random_state=1)
    Z = np.repeat([1.0, 2.0, 3.0], 20)[:, None]
    shape = 1e-6
    if family == "Distributional":
        fitter = sp.WeibullDistributional.fit(x, Z).model
    elif family == "Life":
        life = sp.life_models.InversePower
        fitter = sp.AcceleratedLife(sp.Weibull, life)
    else:
        fitter = getattr(sp, family)(sp.Weibull)
    said = []
    for scale in (1e200, 3e302, 1.2e308, 1e-200, 4e-304, 3e-308):
        params = {
            "Distributional": (scale, shape, 0.0, 0.0),
            "Life": (1.0, shape, 1 / scale, 0.0),  # (a life of 1 / a)
        }.get(family, (scale, shape, 0.0))
        args = (np.array([2.0]), np.array([10.0]), np.ones((1, 1)), *params)
        got = model_log_window(fitter, *args)[0]
        error = model_log_window_error(fitter, *args)[0]
        said.append(bool(np.isfinite(error)))
        if said[-1]:
            with mp.workdps(400):
                true = _log_mass_by_the_log_age(
                    "Weibull", (scale, shape), 2.0, 10.0, 0.0
                )
            assert error < 1e-7 and abs(got - true) <= 10 * error + 1e-10
    # (the shape over the scale has lost digits at 3e302, and 10 over the
    # scale is past the largest double at 3e-308)
    assert said == [True, False, False, True, True, False]


def _halving(Z, *params):
    """A multiplier whose log is only that of its value."""
    return 0.5 ** -anp.dot(Z, anp.array(params))


def test_a_window_no_form_has_is_not_known():
    # 0.5 ** 1200 is 0, and so is a hazard under it: a floor, not a likelihood
    fitter = sp.PH(sp.Weibull)
    fitter.phi = _halving
    args = np.array([2.0]), np.array([4.0]), np.array([[-1200.0]])
    got = model_log_window(fitter, *args, 10.0, 1.5, 1.0)
    assert got == np.log(np.finfo(float).tiny)
    assert model_log_window_error(fitter, *args, 10.0, 1.5, 1.0) == np.inf


@pytest.mark.parametrize("kind, line", [("PH", -1.0), ("PO", 1.0)])
@pytest.mark.parametrize("size", [600.0, 705.0, 712.0, 744.0, 800.0, 3000.0])
@pytest.mark.parametrize("ends", [(0.02, 0.04), (2.0, 4.0), (20.0, 40.0)])
def test_a_window_far_below_the_floats_by_its_covariates(
    kind, line, size, ends
):
    # The baseline's own chances are not small: F is phi H_0 there, and
    # F_0 / (phi S_0) with the odds, not phi F_0 and F_0 / phi
    fitter = getattr(sp, kind)(sp.Weibull)
    args = tuple(np.array([v]) for v in ends) + (np.array([[line * size]]),)
    got = model_log_window(fitter, *args, 10.0, 1.5, 1.0)
    H = [(mp.mpf(v) / 10) ** 1.5 for v in ends]
    if kind == "PH":
        parts = H
    else:
        parts = [mp.expm1(h) for h in H]
    true = float(mp.log(parts[1] - parts[0])) - size
    assert got == pytest.approx(true, abs=1e-9)
    if kind == "PH" or size < 709:
        # (the odds with a multiplier past the floats are not vouched for)
        assert model_log_window_error(fitter, *args, 10.0, 1.5, 1.0) < 1e-9


@pytest.mark.parametrize("name", ["Weibull", "LogNormal"])
@pytest.mark.parametrize(
    "family, log_mass",
    [
        ("Distributional", lambda F_l, d, q: mp.log(d)),
        ("MixtureCure", lambda F_l, d, q: mp.log(q * d)),
        ("ZeroInflated", lambda F_l, d, q: mp.log((1 - q) * d)),
        (
            "PromotionTimeCure",
            lambda F_l, d, q: mp.log(-mp.expm1(-q * d)) - q * F_l,
        ),
    ],
)
def test_a_window_of_units_that_may_never_fail(family, log_mass, name):
    # The share that never fails, or fails at 0, takes the digits of a
    # window that the latency's own functions still have
    x = sp.Weibull.random(60, 10.0, 1.5, random_state=1)
    Z = np.random.default_rng(2).normal(size=(60, 1))
    c = np.zeros(60, dtype=int)
    if family == "ZeroInflated":
        x[:6] = 0.0
    elif family != "Distributional":
        x[:15], c[:15] = 60.0, 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name + family).fit(x, Z, c=c)
    F0S0, given = BASELINES[name]
    share = 0.3
    params = np.zeros(len(model.params))
    params[: len(given)] = given
    if family != "Distributional":
        params[len(given)] = share
    low = _ends(name)
    with mp.workdps(DIGITS):
        for width in WIDTHS:
            got = model_log_window(
                model.model,
                low,
                low + width,
                np.zeros((low.size, 1)),
                *params,
            )
            for a, value in zip(low, got):
                F_l, S_l = F0S0(mp.mpf(a), *map(mp.mpf, given))
                F_r, S_r = F0S0(mp.mpf(a + width), *map(mp.mpf, given))
                mass = S_l - S_r if F_l > 0.5 else F_r - F_l
                true = float(log_mass(F_l, mass, mp.mpf(share)))
                assert abs(value - true) <= 1e-7 * max(1, abs(true))


@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_the_gradient_of_a_window_far_out(kind):
    # It was 0 for every parameter once the difference was floored
    fitter = getattr(sp, kind)(sp.Weibull)
    at = np.array([10.0, 1.7, BETA])
    low, high = np.array([400.0]), np.array([401.0])
    Z = np.array([[0.5]])
    got = grad(lambda p: anp.sum(model_log_window(fitter, low, high, Z, *p)))(
        at
    )

    def value(a, b, beta):
        def FS(x):
            H = (x / a) ** b
            phi = mp.exp(beta / 2)
            if kind == "AFT":
                return mp.exp(-(((phi * x) / a) ** b))
            if kind == "PH":
                return mp.exp(-phi * H)
            return phi * mp.exp(-H) / (1 - mp.exp(-H) + phi * mp.exp(-H))

        return mp.log(FS(mp.mpf(400)) - FS(mp.mpf(401)))

    with mp.workdps(500):
        point = tuple(mp.mpf(v) for v in at)
        true = [
            float(mp.diff(value, point, tuple(int(i == j) for i in range(3))))
            for j in range(3)
        ]
    np.testing.assert_allclose(got, true, rtol=1e-9)


def test_a_likelihood_ratio_bound_does_not_run_to_a_flat_law():
    # Its windows were too unlikely by as much as 708 a row, which rewarded
    # a walk of the profile for going there: these bounds were
    # (1.8e-147, 3.7e148) for alpha and (-inf, 2.57) for the coefficient
    rng = np.random.default_rng(6045)
    n = int(rng.integers(25, 80))
    Z = rng.normal(size=(n, 1))
    x = 10 * rng.weibull(1.8, 6 * n)
    x = x * np.exp(0.3 * rng.normal(size=6 * n))
    tl = rng.uniform(0, 6, x.size)
    tr = tl + rng.uniform(6, 30, x.size)
    k = np.flatnonzero((x > tl) & (x < tr))[:n]
    x, Z, tl, tr = x[k], Z[: k.size], tl[k], tr[k]
    model = sp.WeibullPO.fit(x, Z, tl=tl, tr=tr)

    def neg_ll(at):
        # (by the log odds of failure, log(exp(H) - 1) - beta z)
        log_alpha, log_shape, beta = at
        if abs(log_shape) > 5:
            return 1e9

        def log_odds(t):
            H = np.exp(np.exp(log_shape) * (np.log(t) - log_alpha))
            return H + np.log(-np.expm1(-H)) - beta * Z[:, 0], H

        (a, _), (b, _), (u, H) = map(log_odds, (tl, tr, x))
        # F(b) - F(a) = expit(b) expit(-a) (1 - exp(a - b))
        window = np.log(-np.expm1(a - b))
        window -= np.logaddexp(0, -b) + np.logaddexp(0, a)
        slope = log_shape + np.log(H) - np.log(-np.expm1(-H)) - np.log(x)
        density = slope - np.logaddexp(0, u) - np.logaddexp(0, -u)
        value = -np.sum(density - window)
        return value if np.isfinite(value) else 1e9

    start = np.array([np.log(model.params[0]), *np.log(model.params[1:2])])
    start = np.append(start, model.params[2])
    assert neg_ll(start) == pytest.approx(model.neg_ll(), abs=1e-8)
    for j, name in ((0, "alpha"), (2, "coef_0")):
        ends = model.param_cb(name, method="lr", alpha_ci=0.01)
        for end in np.log(ends) if j == 0 else ends:
            free = [i for i in range(3) if i != j]

            def held(v):
                return neg_ll(np.insert(v, j, end))

            found = minimize(
                held,
                start[free],
                method="Nelder-Mead",
                options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000},
            )
            drop = 2 * (found.fun - model.neg_ll())
            assert drop == pytest.approx(6.634897, abs=1e-3)


def test_no_unit_left_at_a_window_is_no_likelihood():
    # Nothing is still running where the window opens (S(low) = 0, as the
    # hazard is past the largest double): -inf, not nan
    fitter = sp.AFT(sp.Gumbel)
    low = np.array([9000.0, 5.0])
    got = model_log_window(
        fitter, low, low + 1.0, np.zeros((2, 1)), 10.0, 3.0, 0.1
    )
    assert got[0] == -np.inf and np.isfinite(got[1])


# -- the fits -----------------------------------------------------------------


def _one_far_unit():
    """200 lives read at whole hours, one of them 44 times the others'
    mean."""
    rng = np.random.default_rng(3)
    life = np.floor(rng.exponential(10.0, 200))
    life[0] = 500
    return np.c_[life, life + 1], rng.normal(size=(200, 1))


def _exponential_neg_ll(rate, beta, x, Z):
    """An exponential life's inspected to one hour, in closed form: the
    chance of ``(l, l + 1]`` is ``exp(-r l) (1 - exp(-r))``."""
    r = rate * np.exp(beta * Z[:, 0])
    return float(np.sum(r * x[:, 0] - np.log(-np.expm1(-r))))


@pytest.mark.parametrize("name", ["ExponentialPH", "ExponentialAFT"])
def test_a_unit_far_past_the_others_counts(name):
    # The rate came out as 0.0877, "verified", with a neg_ll of 1391.8,
    # higher than the 726.0 of the model without the covariate
    x, Z = _one_far_unit()
    c = np.full(200, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, name).fit(x, Z, c=c)
        plain = sp.Exponential.fit(x, c=c)
    assert model.maximum in PASSED_CHECKS
    best = minimize(
        lambda v: _exponential_neg_ll(np.exp(v[0]), v[1], x, Z),
        [np.log(0.07), 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-12},
    )
    assert model.neg_ll() == pytest.approx(best.fun, rel=1e-10)
    assert model.neg_ll() < plain.neg_ll()
    np.testing.assert_allclose(
        model.params, [np.exp(best.x[0]), best.x[1]], atol=1e-6
    )


def test_a_unit_far_past_the_others_has_a_score():
    # The robust standard errors took the floor from a copy of their own,
    # where the unit had a score of 0
    x, Z = _one_far_unit()
    model = sp.ExponentialPH.fit(x, Z, c=np.full(200, 2))
    rows = regression_row_ll(model.model, model.data, *model.params)
    assert -np.sum(rows) == pytest.approx(model.neg_ll(), rel=1e-12)
    np.testing.assert_array_equal(
        rows, row_log_likelihood(model.model, model.data, *model.params)
    )
    rate, beta = model.params
    r = rate * np.exp(beta * Z[:, 0])
    slope = r * (1.0 / np.expm1(r) - x[:, 0])
    scores = np.c_[slope / rate, slope * Z[:, 0]]
    cov = np.asarray(model.covariance())
    np.testing.assert_allclose(
        model.robust_covariance(), cov @ scores.T @ scores @ cov, rtol=1e-5
    )


def test_a_truncation_window_far_out_is_not_floored():
    # Six lives seen between 5 and 12, at a point where those windows are far
    # out: a neg_ll of 27,034.2, where the floor made it 32,469.8
    x = np.array([5.5, 6.0, 7.5, 8.0, 9.0, 11.0])
    Z = np.array([2.0, 1.5, 2.5, 3.0, 2.2, 1.8])[:, None]
    model = sp.WeibullPH.fit(x, Z, tl=5.0, tr=12.0)
    a, b, beta = 2.0, 2.8, 2.0
    with mp.workdps(DIGITS):
        true = mp.mpf(0)
        for t, z in zip(x, Z[:, 0]):
            phi = mp.exp(mp.mpf(beta) * z)

            def H(v, phi=phi):
                return phi * (mp.mpf(v) / a) ** mp.mpf(b)

            true += mp.log(b / mp.mpf(t) * H(t)) - H(t)
            true -= mp.log(mp.exp(-H(5)) - mp.exp(-H(12)))
        true = -float(true)
    # (every window is past where the survival is a double)
    assert np.all(model.sf(5.0, Z) >= 0)
    got = regression_neg_ll(model.model, model.data, a, b, beta)
    assert got == pytest.approx(true, rel=1e-11)


@pytest.mark.parametrize("window", ["inspected", "tl", "tl and tr"])
@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT", "WeibullPO"])
def test_a_window_that_opens_at_0(name, window):
    # F(0) is 0, but its slope in a Weibull's shape was a nan: the search
    # had no gradient ("unverified"), and the covariance was that of a
    # numerical Hessian, up to 9% out
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(60, 1))
    x = 10 * rng.weibull(0.9, 60) + 0.01
    given = {"tl": {"tl": 0.0}, "tl and tr": {"tl": 0.0, "tr": 60.0}}
    if window == "inspected":
        low = np.floor(x)
        assert np.sum(low == 0) > 3
        kwargs = {"x": np.c_[low, low + 1], "c": np.full(60, 2)}
    else:
        kwargs = {"x": x, **given[window]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, name).fit(Z=Z, **kwargs)
    assert model.maximum in PASSED_CHECKS

    def log_sf(t, a, b, beta):
        # (t = 0 replaced before it is differentiated)
        phi = anp.exp(beta * Z[:, 0])
        s = np.where(t > 0, t, 1.0)
        if name == "WeibullAFT":
            out = -((phi * s / a) ** b)
        elif name == "WeibullPH":
            out = -phi * (s / a) ** b
        else:
            odds = anp.expm1((s / a) ** b) / phi
            out = -anp.log1p(odds)
        return anp.where(t > 0, out, 0.0)

    def neg_ll(p):
        a, b, beta = p
        if window == "inspected":
            ends = [anp.exp(log_sf(t, *p)) for t in (low, low + 1)]
            return -anp.sum(anp.log(ends[0] - ends[1]))
        phi = anp.exp(beta * Z[:, 0])
        H = (x / a) ** b
        log_h = anp.log(b / x * H)
        if name == "WeibullPH":
            each = log_h + beta * Z[:, 0] - phi * H
        elif name == "WeibullAFT":
            H = (phi * x / a) ** b
            each = anp.log(b / x * H) - H
        else:
            S = anp.exp(-H)
            each = log_h - H + beta * Z[:, 0]
            each = each - 2 * anp.log(1 - S + phi * S)
        if window == "tl and tr":
            seen = 1 - anp.exp(log_sf(np.full(60, 60.0), *p))
            each = each - anp.log(seen)
        return -anp.sum(each)

    at = np.asarray(model.params, dtype=float)
    assert neg_ll(at) == pytest.approx(model.neg_ll(), rel=1e-11)
    np.testing.assert_allclose(
        model.covariance(), np.linalg.inv(hessian(neg_ll)(at)), rtol=1e-5
    )


@pytest.mark.parametrize("fitter", [sp.ExponentialPH, sp.ExponentialAFT])
def test_a_rate_of_exactly_0_does_not_stop_a_refit(fitter):
    # The coefficient has no best value here. The check that says so follows
    # it far out, where the rate is exactly 0, and one over that raised a
    # ZeroDivisionError: a bootstrap counted the refit as failed and left
    # it out
    x = [[1, 1], [3, 3], [4, 6], [1, 1], [3, 3], [6, 6]]
    Z = [[0], [1], [0], [1], [0.5], [0.2]]
    c = [1, 1, 2, 1, 1, 1]
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, Z, c=c)
    assert model.maximum == "no finite maximum"
    assert np.isfinite(model.neg_ll())


# -- competing risks ----------------------------------------------------------


@pytest.mark.parametrize("low", [1.0, 50.0, 400.0, 500.0, 1000.0])
@pytest.mark.parametrize("width", [1.0, 30.0, 300.0, 5000.0])
def test_a_window_of_a_cause_far_out(low, width):
    # Two causes with constant hazards: r1 / R (exp(-R a) - exp(-R b)).
    # Where F(a) and F(b) of the cause were both 1 the window was taken
    # with 8 points over all of its width: -57.05 for -50.36
    r1, r2 = 0.07, 0.03
    data = _interval_likelihood.prepare(
        ["a", "b"],
        [sp.Exponential, sp.Exponential],
        np.array([[low, low + width], [3.0, 3.0], [4.0, 4.0]]),
        np.array([2, 0, 0]),
        np.ones(3),
        np.array(["a", "a", "b"], dtype=object),
        np.array([[-np.inf, np.inf]] * 3),
    )
    data.adapt(np.array([r1, r2]))
    got = _interval_likelihood.window_probability(
        0, data.rows[0], data, [[r1], [r2]]
    )
    true = np.log(0.7) - 0.1 * low + np.log(-np.expm1(-0.1 * width))
    assert np.log(got[0]) == pytest.approx(true, abs=1e-9)
