"""Regressions with other baselines whose likelihood is concave: proven to be
at its maximum, against a likelihood and a search of the test's own."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = np.inf


def quiet_fit(fitter, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(*args, **kwargs)


def _log_h_gompertz(x, a, b):
    return np.log(b) + a * x


def _H_gompertz(x, a, b):
    return b * (x if a == 0 else np.expm1(a * x) / a)


def _from_hazard(log_h, H):
    """``(log f, log S, log F)`` of a law by its hazard."""
    return (
        lambda x, *p: log_h(x, *p) - H(x, *p),
        lambda x, *p: -H(x, *p),
        lambda x, *p: np.log(-np.expm1(-H(x, *p))),
    )


def _by_name(name):
    """``(fitter, log f, log S, log F, log P(low, high))`` of the model at
    ``(x, eta, *baseline)``, and how many parameters the baseline has."""
    if name == "PH(Gompertz)":
        # a predictor adds to the log of the rate
        f = _from_hazard(
            lambda x, e, a, b: _log_h_gompertz(x, a, b) + e,
            lambda x, e, a, b: _H_gompertz(x, a, b) * np.exp(e),
        )
        return surv.PH(surv.Gompertz), f, [(-INF, INF), (0, INF)]
    if name in ("PH(Rayleigh)", "AFT(Rayleigh)"):
        k = 1.0 if name.startswith("PH") else 2.0
        f = _from_hazard(
            lambda x, e, s: np.log(x / s**2) + k * e,
            lambda x, e, s: 0.5 * (x / s) ** 2 * np.exp(k * e),
        )
        maker = surv.PH if k == 1.0 else surv.AFT
        return maker(surv.Rayleigh), f, [(0, INF)]
    if name == "PO(LogLogistic)":
        g = stats.logistic

        def odds(x, e, a, b):
            return b * np.log(x / a) - e

        f = (
            lambda x, e, a, b: g.logpdf(odds(x, e, a, b)) + np.log(b / x),
            lambda x, e, a, b: g.logsf(odds(x, e, a, b)),
            lambda x, e, a, b: g.logcdf(odds(x, e, a, b)),
        )
        return surv.PO(surv.LogLogistic), f, [(0, INF), (0, INF)]
    g, base = {
        "NormalAFT": (stats.norm, surv.Normal),
        "LogisticAFT": (stats.logistic, surv.Logistic),
        "GumbelAFT": (stats.gumbel_l, surv.Gumbel),
        "AFT(GumbelLEV)": (stats.gumbel_r, surv.GumbelLEV),
    }[name]

    def z(x, e, m, s):
        return (np.exp(e) * x - m) / s

    f = (
        lambda x, e, m, s: g.logpdf(z(x, e, m, s)) + e - np.log(s),
        lambda x, e, m, s: g.logsf(z(x, e, m, s)),
        lambda x, e, m, s: g.logcdf(z(x, e, m, s)),
    )
    return surv.AFT(base), f, [(-INF, INF), (0, INF)]


def _negative(f, bounds, low, high, Z, c):
    log_f, log_S, log_F = f
    k = len(bounds)

    def fun(p):
        if any(not a < v < b for v, (a, b) in zip(p, bounds)):
            return INF
        eta, own = Z @ np.asarray(p[k:]), p[:k]
        out = np.sum(log_f(low[c == 0], eta[c == 0], *own))
        out += np.sum(log_S(low[c == 1], eta[c == 1], *own))
        out += np.sum(log_F(high[c == -1], eta[c == -1], *own))
        i = c == 2
        if i.any():
            a = log_S(low[i], eta[i], *own)
            b = log_S(high[i], eta[i], *own)
            out += np.sum(a + np.log(-np.expm1(b - a)))
        return -out if np.isfinite(out) else INF

    return fun


ON_LIVES = ["PH(Gompertz)", "PH(Rayleigh)", "AFT(Rayleigh)", "PO(LogLogistic)"]
ON_THE_LINE = ["NormalAFT", "LogisticAFT", "GumbelAFT", "AFT(GumbelLEV)"]


def _sample(rng, name, k):
    n = 24
    codes = [(0, 1), (0, 1, -1), (0, 1, -1, 2)][k % 3]
    if name == "PH(Gompertz)":
        codes = (0, 1)
    if name in ON_LIVES:
        Z = np.c_[rng.normal(size=n).round(2), rng.integers(0, 2, n)]
        x = np.ceil(20 * rng.weibull(1.8, n) * np.exp(-0.3 * Z[:, 0]) + 1)
    else:
        # covariates that name two or three groups, and ages below 0
        group = np.arange(n) % (2 + k % 2)
        Z = np.eye(3)[group][:, 1 : 2 + k % 2]
        x = np.round(rng.normal([6.0, 0.0][k // 3 % 2], 4.0, n), 1)
        x = x * np.exp(0.4 * group)
    c = rng.choice(codes, size=n)
    high = np.where(c == 2, x + rng.integers(1, 6, n), x)
    return x, high, Z.astype(float), c


@pytest.mark.parametrize("name", ON_LIVES + ON_THE_LINE)
def test_no_search_goes_above_the_ceiling(name):
    seed = [20261226, (ON_LIVES + ON_THE_LINE).index(name)]
    rng = np.random.default_rng(seed)
    fitter, f, bounds = _by_name(name)
    proven = 0
    for k in range(6):
        low, high, Z, c = _sample(rng, name, k)
        x = np.c_[low, high] if np.any(c == 2) else low
        m = quiet_fit(fitter, x, Z, c=c)
        assert m.maximum == "verified", (k, m.maximum)
        assert 0 <= m.maximum_gap <= PROVEN_WITHIN
        proven += 1
        fun = _negative(f, bounds, low, high, Z, c)
        assert fun(m.params) == pytest.approx(m.neg_ll(), abs=1e-7)
        with np.errstate(all="ignore"):
            for start in range(3):
                at = m.params * rng.uniform(0.6, 1.4, len(m.params))
                found = minimize(
                    fun,
                    at,
                    method="Nelder-Mead",
                    options={"maxiter": 2500, "fatol": 1e-11, "xatol": 1e-9},
                )
                assert m.neg_ll() - found.fun <= m.maximum_gap + 1e-9
    assert proven == 6


@pytest.mark.parametrize("name", ON_THE_LINE)
def test_a_measurement_or_a_held_position_is_not_proven_so(name):
    """The scales of the units are then tied to each other."""
    rng = np.random.default_rng([20261226, 77])
    fitter = _by_name(name)[0]
    x = rng.normal(5, 2, 30).round(1)
    group = (np.arange(30) % 2).astype(float)
    m = quiet_fit(fitter, x, rng.normal(size=30).round(2))
    assert m.maximum == "not proven" and m.maximum_gap is None
    m = quiet_fit(fitter, x, group, fixed={"sigma": 2.0})
    assert m.maximum == "not proven"
    m = quiet_fit(fitter, x, group, fixed={"coef_0": 0.3})
    assert m.maximum == "verified"


def test_a_repeated_column_leaves_the_groups():
    rng = np.random.default_rng([20261226, 78])
    x = rng.normal(5, 2, 30).round(1)
    g = (np.arange(30) % 2).astype(float)
    one = quiet_fit(surv.NormalAFT, x, g)
    two = quiet_fit(surv.NormalAFT, x, np.c_[g, g])
    assert one.maximum == two.maximum == "verified"
    assert two.neg_ll() == pytest.approx(one.neg_ll(), abs=1e-6)


def test_a_gompertz_that_can_gather_in_each_group_is_refused():
    """One failure age in each group: the hazard steepens without end, and
    the likelihood with it."""
    x, Z, c = [3.0, 3.0, 5.0, 5.0, 2.0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]
    with pytest.raises(NoFiniteMaximumError, match="tightens"):
        surv.PH(surv.Gompertz).fit(x, Z, c=c)
    _, f, bounds = _by_name("PH(Gompertz)")
    x, Z, c = map(np.array, (x, Z, c))
    fun = _negative(f, bounds, x, x, Z[:, None].astype(float), c)
    # the shape a, and the hazard at each group's failures a
    values = [fun([a, a * np.exp(-3 * a), -2 * a]) for a in (1, 5, 20, 60)]
    assert np.all(np.diff(values) < -1)


def test_every_small_gompertz_sample_is_refused_or_has_a_maximum():
    """Where the data are not refused, the fit is proven."""
    rng = np.random.default_rng([20261226, 79])
    fitter = surv.PH(surv.Gompertz)
    refused = 0
    for _ in range(60):
        n = int(rng.integers(3, 7))
        x = rng.integers(1, 6, n).astype(float)
        Z, c = rng.integers(0, 2, n), rng.integers(0, 2, n)
        if len(set(Z)) == 1:
            continue
        try:
            m = quiet_fit(fitter, x, Z, c=c)
        except NoFiniteMaximumError:
            refused += 1
            continue
        assert m.maximum == "verified", (x, Z, c, m.maximum)
    assert refused > 5
