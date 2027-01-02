"""Regressions whose covariates act on the life alone are "verified" on the
data on which their likelihood is concave: ``AFT(LogLogistic)``, ``GammaAFT``
and ``Distributional`` (``fitters.concave``, ``distributional._concave``)."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as sp
from surpyval.utils.maximum_proof import PROVEN_WITHIN

#: Each law at the linear predictor ``m`` of its life and the shape or
#: spread ``s``, and the parameter that the covariates act on.
LAWS = {
    "Weibull": (lambda m, s: stats.weibull_min(s, scale=np.exp(m)), "alpha"),
    "Exponential": (
        lambda m, s: stats.expon(scale=np.exp(-m)),
        "failure_rate",
    ),
    "LogNormal": (lambda m, s: stats.lognorm(s, scale=np.exp(m)), "mu"),
    "LogLogistic": (lambda m, s: stats.fisk(s, scale=np.exp(m)), "alpha"),
    "Gamma": (lambda m, s: stats.gamma(s, scale=np.exp(-m)), "beta"),
    "Normal": (stats.norm, "mu"),
    "Logistic": (stats.logistic, "mu"),
    "Gumbel": (stats.gumbel_l, "mu"),
    "GumbelLEV": (stats.gumbel_r, "mu"),
}
ANY_AGE = ("Normal", "Logistic", "Gumbel", "GumbelLEV")
#: The laws whose hazard's log is linear in the coordinates.
LATE = ("Weibull", "Exponential", "Gumbel")


def _sample(law, codes, n=30):
    """``(x, Z, c)``, a number and a 0/1 column in ``Z``."""
    rng = np.random.default_rng([20261225, list(LAWS).index(law)])
    Z = np.c_[rng.normal(size=n), rng.integers(0, 2, n)].round(2)
    t = 10 * rng.weibull(1.7, n) * np.exp(-0.4 * Z.sum(axis=1)) + 0.1
    t = (5 * np.log(t) if law in ANY_AGE else t).round(2)
    c = np.resize(codes, n)
    x = np.c_[t, np.where(c == 2, t + 2.0, t)]
    return (x if 2 in codes else t), Z, c


def _fitters(law):
    yield sp.Distributional(
        getattr(sp, law), covariates={LAWS[law][1]: [0, 1]}
    )
    if law not in ANY_AGE:
        yield sp.AFT(getattr(sp, law))


def _highest(law, x, Z, c):
    """The highest log-likelihood that a search from several starts finds."""
    X, low = np.c_[np.ones(len(Z)), Z], x if x.ndim == 1 else x[:, 0]
    high = x if x.ndim == 1 else x[:, 1]

    def fun(v):
        with np.errstate(all="ignore"):
            d = LAWS[law][0](X @ v[:-1], np.exp(v[-1]))
            rows = [d.logpdf(low), d.logsf(low), d.logcdf(low)]
            between = np.log(d.cdf(high) - d.cdf(low))
            out = -np.sum(np.select([c == 0, c == 1, c == -1], rows, between))
        return out if np.isfinite(out) else 1e10

    centre = low.mean() if law in ANY_AGE else np.log(low).mean()
    centre *= -1 if law in ("Exponential", "Gamma") else 1
    best = np.inf
    for spread in (-0.5, 0.5, 1.5):
        start = np.r_[centre, 0.0, 0.0, spread]
        for _ in range(3):
            found = minimize(
                fun,
                start,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
            )
            start = found.x
        best = min(best, found.fun)
    return -best


@pytest.mark.parametrize("law", LAWS)
def test_verified_is_the_highest_a_search_finds(law):
    codes = (0,) if law == "Gamma" else (0, 0, 1, 2, 0, -1)
    x, Z, c = _sample(law, codes)
    best = _highest(law, x, Z, c)
    for fitter in _fitters(law):
        m = fitter.fit(x, Z, c=c)
        assert m.maximum == "verified"
        assert 0 <= m.maximum_gap <= PROVEN_WITHIN
        assert -m.neg_ll() == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize("law", LAWS)
def test_late_entry_is_proven_where_the_log_hazard_is_linear(law):
    x, Z, c = _sample(law, (0, 1, 0))
    tl = x - 4.0 if law in ANY_AGE else 0.4 * x
    for fitter in _fitters(law):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = fitter.fit(x, Z, c=c, tl=tl)
        assert (m.maximum == "verified") == (law in LATE)


def test_no_proof_is_claimed_where_the_hazard_falls():
    """Seen for 1 before each age, these units fail the less the older they
    are (a slope of the log hazard of -0.029 fits best): a Gumbel's spread
    runs off."""
    x, Z, c = _sample("Gumbel", (0, 1, 0))
    fitter = next(_fitters("Gumbel"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = fitter.fit(x, Z, c=c, tl=x - 1.0)
    assert m.maximum == "no finite maximum"
    assert m.maximum_gap is None


def test_a_gamma_with_units_first_seen_late_is_not_proven():
    x, Z, c = _sample("Gamma", (0, 0, 1))
    for fitter in _fitters("Gamma"):
        m = fitter.fit(x, Z, c=c)
        assert m.maximum == "verified"
        m = fitter.fit(x, Z, c=c, tl=0.1 * np.min(x))
        assert m.maximum == "not proven"
        assert m.maximum_gap is None


@pytest.mark.parametrize(
    "law, fixed, proven",
    [
        ("LogLogistic", {"alpha": 8.0}, True),
        ("LogLogistic", {"beta": 2.0, "coef_0": 0.2}, True),
        ("Gamma", {"alpha": 2.0}, True),
        ("Gamma", {"coef_1": 0.3}, True),
        # no linear equation in the coordinates
        ("Gamma", {"beta": 0.2}, False),
    ],
)
def test_a_parameter_held_at_a_value(law, fixed, proven):
    x, Z, c = _sample(law, (0,))
    m = sp.AFT(getattr(sp, law)).fit(x, Z, c=c, fixed=fixed)
    assert m.maximum == ("verified" if proven else "not proven")
    for name, value in fixed.items():
        at = list(m.parameter_names).index(name)
        assert m.params[at] == pytest.approx(value, rel=1e-12)


def test_covariates_on_the_shape_are_not_proven():
    x, Z, c = _sample("Weibull", (0, 1))
    m = sp.Distributional(sp.Weibull).fit(x, Z, c=c)
    assert m.maximum == "not proven"


@pytest.mark.parametrize("start", [30, 100, 200, 1000])
def test_a_row_below_floating_point_proves_nothing(start):
    """From a shape this steep the first unit's chance is 0 in floating
    point, and the search can stop where the likelihood is not known."""
    x = [[1.0, 2.0], 990.0, 1000.0, 1010.0, 1020.0, 995.0, 1005.0]
    Z = np.array([0, 1, 0, 1, 0, 1, 0], dtype=float)[:, None]
    c = [2, 0, 0, 0, 0, 0, 0]
    fitters = (
        sp.AFT(sp.LogLogistic),
        sp.Distributional(sp.LogLogistic, covariates={"alpha": [0]}),
    )
    for fitter in fitters:
        best = fitter.fit(x, Z, c=c)
        assert best.maximum == "verified"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = fitter.fit(x, Z, c=c, init=[1000.0, start, 0.0])
        assert m.maximum != "verified" or m.neg_ll() == pytest.approx(
            best.neg_ll(), abs=1e-6
        )


def test_a_life_held_with_late_entry_is_not_proven():
    """The log hazard is then no linear equation in the coordinates, and the
    likelihood of these units in the shape has two peaks: -6.43 at 0.005 and
    1.28 at 39."""
    x = np.r_[1.03, np.full(50, 0.88)]
    tl = np.r_[0.35, np.full(50, 0.01)]
    c = np.r_[0, np.ones(50)].astype(int)
    Z = np.resize([0.0, 1.0], 51)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for start in (0.005, 39.0):
            m = sp.WeibullAFT.fit(
                x,
                Z,
                c=c,
                tl=tl,
                fixed={"alpha": 1.0, "coef_0": 0.0},
                init=[1.0, start, 0.0],
            )
            assert m.maximum != "verified"
