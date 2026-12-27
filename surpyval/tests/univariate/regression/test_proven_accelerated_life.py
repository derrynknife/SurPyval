"""The accelerated life models whose likelihood is concave are "verified"
where they are proven to be at its maximum, to within 1e-6, over every
parameter value there is (``fitters.concave.life_coordinates``).

The likelihood here is written apart from the package's, in 40 digits."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval import AcceleratedLife, life_models
from surpyval.tests.univariate.regression._exact_rise import rise_near
from surpyval.univariate.regression.accelerated_life import _linear_life
from surpyval.utils.maximum_proof import PROVEN_WITHIN

mp = pytest.importorskip("mpmath")

#: The life of each model, of the parameters as the fit gives them and a
#: stress row.
LIVES = {
    "Power": lambda p, s, exp=mp.exp: p[0] * s[0] ** p[1],
    "InversePower": lambda p, s, exp=mp.exp: 1 / (p[0] * s[0] ** p[1]),
    "Exponential": lambda p, s, exp=mp.exp: p[1] * exp(p[0] / s[0]),
    "InverseExponential": lambda p, s, exp=mp.exp: 1
    / (p[1] * exp(p[0] / s[0])),
    "Eyring": lambda p, s, exp=mp.exp: exp(p[0] / s[0] - p[1]) / s[0],
    "InverseEyring": lambda p, s, exp=mp.exp: s[0] * exp(p[1] - p[0] / s[0]),
    "Linear": lambda p, s, exp=mp.exp: p[0] + p[1] * s[0],
    "GeneralLinear": lambda p, s, exp=mp.exp: p[0] + p[1] * s[0] + p[2] * s[1],
    "GeneralLogLinear": lambda p, s, exp=mp.exp: p[0]
    * exp(p[1] * s[0] + p[2] * s[1]),
    "DualPower": lambda p, s, exp=mp.exp: p[0] * s[0] ** p[1] * s[1] ** p[2],
    "DualExponential": lambda p, s, exp=mp.exp: p[2]
    * exp(p[0] / s[0] + p[1] / s[1]),
    "PowerExponential": lambda p, s, exp=mp.exp: p[0]
    * exp(p[1] / s[0])
    * s[1] ** p[2],
}
#: The parameters of each that are above 0.
FACTORS = {
    "Power": 0,
    "InversePower": 0,
    "Exponential": 1,
    "InverseExponential": 1,
    "GeneralLogLinear": 0,
    "DualPower": 0,
    "DualExponential": 2,
    "PowerExponential": 0,
}
TWO_STRESSES = {
    "GeneralLinear",
    "GeneralLogLinear",
    "DualPower",
    "DualExponential",
    "PowerExponential",
}
#: The laws whose location is the log of the life, and the life itself.
OF_LOG = ("Weibull", "Exponential", "LogNormal", "Gamma")
OF_LIFE = ("Normal", "Logistic", "Gumbel")
#: The position of the shape or scale.
SHAPE = {"Gamma": 0}


def _log_density(name, x, life, shape):
    if name in ("Weibull", "Exponential"):
        z = shape * mp.log(x / life)
        return mp.log(shape / x) + z - mp.exp(z)
    if name == "Gamma":
        y = x / life
        return (shape - 1) * mp.log(y) - y - mp.loggamma(shape) - mp.log(life)
    if name == "LogNormal":
        z = mp.log(x / life) / shape
        return -z * z / 2 - mp.log(x * shape) - mp.log(2 * mp.pi) / 2
    z = (x - life) / shape
    if name == "Normal":
        return -z * z / 2 - mp.log(shape) - mp.log(2 * mp.pi) / 2
    if name == "Gumbel":
        return z - mp.exp(z) - mp.log(shape)
    return -z - 2 * mp.log1p(mp.exp(-z)) - mp.log(shape)


def _share(name, low, high, life, shape):
    """The probability of an age between ``low`` and ``high``."""

    def sf(x):
        if name in OF_LOG and not x > 0:
            return mp.mpf(1)
        if name in ("Weibull", "Exponential"):
            return mp.exp(-((x / life) ** shape))
        if name == "Gamma":
            return mp.gammainc(shape, x / life, mp.inf, regularized=True)
        if name == "LogNormal":
            return mp.ncdf(-mp.log(x / life) / shape)
        z = (x - life) / shape
        if name == "Normal":
            return mp.ncdf(-z)
        if name == "Gumbel":
            return mp.exp(-mp.exp(z))
        return 1 / (1 + mp.exp(z))

    above = 1 if low == -mp.inf else sf(low)
    return above - (0 if high == mp.inf else sf(high))


def log_likelihood(name, model, rows, shape, p):
    out = mp.mpf(0)
    lives = {}
    for low, high, c, stress, opens, closes in rows:
        if stress not in lives:
            lives[stress] = LIVES[model](p, stress)
        life = lives[stress]
        if name in OF_LOG and not life > 0:
            return -mp.inf
        if c == 0:
            out += _log_density(name, low, life, shape)
        else:
            low = -mp.inf if c == -1 else low
            high = mp.inf if c == 1 else high
            if c == 1:
                high = closes
            if c == -1:
                low = opens
            out += mp.log(_share(name, low, high, life, shape))
        if opens > -mp.inf or closes < mp.inf:
            out -= mp.log(_share(name, opens, closes, life, shape))
    return out


def sample(rng, name, model, kind, levels, n):
    """``(fit arguments, rows)``."""
    first = np.array([330.0, 350.0, 380.0, 410.0])[:levels]
    s = first[np.r_[np.arange(levels), rng.integers(0, levels, n - levels)]]
    Z = s[:, None]
    if model in TWO_STRESSES:
        Z = np.c_[s, rng.choice([1.0, 2.0, 3.0], n)]
    x = np.ceil(100 * np.exp(1500 * (1 / s - 1 / 350)) * rng.weibull(2, n))
    x = x + 1.0
    if name in OF_LIFE:
        x = x - 40.0
    codes = {"right": [0, 1], "late": [0, 1], "any": [0, 1, -1, 2]}
    c = rng.choice(codes.get(kind, [0]), n)
    c[: levels + 1] = 0
    high = np.where(c == 2, x + rng.integers(5, 40, n), x)
    kwargs = {}
    opens, closes = np.full(n, -np.inf), np.full(n, np.inf)
    if kind in ("late", "windows"):
        opens = x - rng.integers(5, 60, n)
        if name in OF_LOG:
            opens = np.maximum(opens, 0.0)
        kwargs["tl"] = opens
    if kind == "windows":
        closes = x + rng.integers(20, 90, n)
        kwargs["tr"] = closes
    rows = [
        (
            *(mp.mpf(float(v)) for v in (x[i], high[i])),
            int(c[i]),
            tuple(mp.mpf(float(v)) for v in Z[i]),
            mp.mpf(float(opens[i])),
            mp.mpf(float(closes[i])),
        )
        for i in range(n)
    ]
    ages = np.c_[x, high] if np.any(c == 2) else x
    return (ages, Z, c, kwargs), rows


def fit(name, model, args, **more):
    x, Z, c, kwargs = args
    fitter = AcceleratedLife(getattr(surv, name), getattr(life_models, model))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(x, Z, c=c, **kwargs, **more)


def _split(name, model):
    """The fit's shape (1 for an Exponential) and life-model parameters."""
    k = model.k_dist
    at = SHAPE.get(name, 1)
    shape = 1.0 if name == "Exponential" else model.params[at]
    # (an aliased parameter is reported as nan, and predicts as 0)
    life = np.nan_to_num(model.params[k:])
    return mp.mpf(float(shape)), [mp.mpf(float(v)) for v in life]


def short_by(name, model, rows, fitted):
    """How far the fit's log-likelihood is below the maximum near it, by
    Newton's method in 40 digits, in units of the fit's own standard
    errors (the shape, and a factor of the life, by their logs)."""
    with mp.workdps(40):
        shape, p = _split(name, fitted)
        logged = [0] + ([1 + FACTORS[model]] if model in FACTORS else [])
        start = [shape, *p]
        free = list(range(len(start)))[(name == "Exponential") :]
        root = _root_of(fitted, name, logged, start, free)

        def fun(u):
            q = list(start)
            for a, i in enumerate(free):
                move = mp.fsum(root[a][b] * u[b] for b in range(len(free)))
                q[i] = q[i] * mp.exp(move) if i in logged else q[i] + move
            return log_likelihood(name, model, rows, q[0], q[1:])

        return rise_near(fun, len(free))


def _root_of(fitted, name, logged, start, free):
    k, at = fitted.k_dist, SHAPE.get(name, 1)
    where = [at, *range(k, len(fitted.params))]
    V = np.asarray(fitted.covariance(), dtype=float)
    keep = [where[i] for i in free]
    unit = np.array([float(start[i]) if i in logged else 1.0 for i in free])
    V = V[np.ix_(keep, keep)] / np.outer(unit, unit)
    size = np.sqrt(np.diag(V))
    L = size[:, None] * np.linalg.cholesky(
        V / np.outer(size, size) + 1e-12 * np.eye(len(size))
    )
    return [[mp.mpf(float(v)) for v in row] for row in L]


ONE_STRESS = [m for m in LIVES if m not in TWO_STRESSES and m != "Linear"]
LOG_LIVES = [m for m in LIVES if m not in ("Linear", "GeneralLinear")]


def _proven():
    """Every pairing of a law, a life model and a kind of data that is
    proven, with the number of stresses."""
    out = []
    for k, life in enumerate(LOG_LIVES):
        out += [("Weibull", life, ("any", "late")[k % 2], 3 + k % 2)]
        out += [("Exponential", life, ("late", "any")[k % 2], 3)]
        out += [("LogNormal", life, ("any", "windows")[k % 2], 3)]
        out += [("Gamma", life, "exact", 3)]
    for life in ("Linear", "GeneralLinear"):
        out += [("Normal", life, kind, 4) for kind in ("any", "windows")]
        out += [("Gumbel", life, kind, 3) for kind in ("any", "late")]
        out += [("Logistic", life, "any", 3)]
    # As many stresses as parameters
    out += [(law, "Linear", "any", 2) for law in OF_LOG[:3]]
    out += [("Weibull", "Linear", "late", 2), ("Gamma", "Linear", "exact", 2)]
    out += [(law, life, "any", 2) for law in OF_LIFE for life in ONE_STRESS]
    return out


CASES = _proven()


@pytest.mark.parametrize(
    "case", range(len(CASES)), ids=["-".join(map(str, c)) for c in CASES]
)
def test_the_maximum_is_no_higher_than_the_fit_says(case):
    name, life, kind, levels = CASES[case]
    rng = np.random.default_rng([20261225, case])
    args, rows = sample(rng, name, life, kind, levels, 14)
    try:
        m = fit(name, life, args)
    except ValueError as error:
        # (two lives a stress can be a poor start)
        assert "cannot start" in str(error)
        pytest.skip("the fit has no start on this sample")
    if m.maximum == "no finite maximum":
        pytest.skip("this sample has no maximum")
    assert m.maximum == "verified"
    assert 0 <= m.maximum_gap <= PROVEN_WITHIN
    short = short_by(name, life, rows, m)
    assert 0 <= short <= m.maximum_gap


# -- a search from many starts ----------------------------------------------


def _law(name, life, shape):
    return {
        "Weibull": lambda: stats.weibull_min(shape, scale=life),
        "Exponential": lambda: stats.expon(scale=life),
        "LogNormal": lambda: stats.lognorm(shape, scale=life),
        "Gamma": lambda: stats.gamma(shape, scale=life),
        "Normal": lambda: stats.norm(life, shape),
        "Logistic": lambda: stats.logistic(life, shape),
        "Gumbel": lambda: stats.gumbel_l(life, shape),
    }[name]()


def negative(name, model, rows):
    """The negative log-likelihood of ``(shape, *life parameters)``, the
    shape and a factor of the life as their logs, in floating point."""
    low, high, c, stress, opens, closes = (
        np.array(column, dtype=float) for column in zip(*rows)
    )
    s = stress.T
    logged = [0] + ([1 + FACTORS[model]] if model in FACTORS else [])

    def between(law, start, end):
        by_sf = law.sf(start) - law.sf(end)
        by_ff = law.cdf(end) - law.cdf(start)
        # (the side on which neither is next to 1)
        return np.log(np.where(law.sf(start) < 0.5, by_sf, by_ff))

    def fun(q):
        q = np.array(q, dtype=float)
        with np.errstate(all="ignore"):
            q[logged] = np.exp(q[logged])
            life = LIVES[model](q[1:], s, np.exp) + 0.0 * low
            if name in OF_LOG and not np.all(life > 0):
                return np.inf
            law = _law(name, life, q[0])
            start = np.where(c == -1, opens, low)
            end = np.where(c == 1, closes, high)
            each = np.where(
                c == 0, law.logpdf(low), between(law, start, end)
            ) - between(law, opens, closes)
            out = -float(np.sum(each))
        return out if np.isfinite(out) else np.inf

    return fun, logged


def best_of_many(name, model, rows, fitted, rng, starts):
    """The lowest negative log-likelihood of ``starts`` searches, spread
    around the fit by up to ten of its standard errors and by e-folds of
    its shape."""
    fun, logged = negative(name, model, rows)
    shape, p = _split(name, fitted)
    at = np.array([float(shape), *map(float, p)])
    free = list(range(at.size))[(name == "Exponential") :]
    root = np.array(
        _root_of(fitted, name, logged, [mp.mpf(v) for v in at], free),
        dtype=float,
    )
    at[logged] = np.log(at[logged])

    def moved(u):
        q = at.copy()
        q[free] += root @ u
        return fun(q)

    here = moved(np.zeros(len(free)))
    found = here
    for _ in range(starts):
        u = rng.normal(size=len(free)) * rng.choice([1.0, 3.0, 10.0])
        if not np.isfinite(moved(u)):
            continue
        res = minimize(
            moved, u, method="Nelder-Mead", options={"maxiter": 600}
        )
        found = min(found, float(res.fun))
    return here, found


@pytest.mark.parametrize(
    "case", range(0, len(CASES), 5), ids=lambda k: "-".join(map(str, CASES[k]))
)
def test_no_search_goes_above_a_proven_fit(case):
    name, life, kind, levels = CASES[case]
    rng = np.random.default_rng([20261226, case])
    args, rows = sample(rng, name, life, kind, levels, 25)
    m = fit(name, life, args)
    assert m.maximum == "verified"
    here, found = best_of_many(name, life, rows, m, rng, 6)
    assert here == pytest.approx(m.neg_ll(), abs=1e-8)
    assert here - found <= m.maximum_gap + 1e-9


# -- fixed parameters, and what is not claimed --------------------------------


def _power_sample(kind="right"):
    rng = np.random.default_rng(20261227)
    return sample(rng, "Weibull", "Power", kind, 3, 30)


@pytest.mark.parametrize(
    "name, life, fixed",
    [
        ("Weibull", "Power", {"n": -5.0}),
        ("Weibull", "Power", {"a": 1e10}),
        ("Weibull", "InversePower", {"beta": 2.0, "a": 1e-10}),
        ("LogNormal", "Eyring", {"b": 6.0}),
        ("Exponential", "Exponential", {"a": 1500.0}),
        ("Normal", "Linear", {"sigma": 60.0, "b": -1.0}),
        ("Gamma", "Power", {"alpha": 2.0}),
    ],
)
def test_a_fit_with_a_fixed_parameter_is_proven_in_the_others(
    name, life, fixed
):
    args, rows = _power_sample()
    m = fit(name, life, args, fixed=fixed)
    assert m.maximum == "verified"
    assert m.maximum_gap <= PROVEN_WITHIN
    for key, value in fixed.items():
        at = m.distribution_param_map.get(key)
        if at is None:
            at = m.k_dist + m.reg_model.phi_param_map[key]
        assert m.params[at] == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize(
    "name, life, kind, fixed",
    [
        # A window's chance, which divides, is not concave in the Gamma's
        # coordinates
        ("Gamma", "Power", "late", {}),
        # A life that is the wrong kind of sum, at three stresses (a Weibull's
        # that is a line is proven another way, but not with late entry)
        ("Weibull", "Linear", "late", {}),
        ("Normal", "Power", "right", {}),
        # Late entry is not concave but for a Weibull and an Exponential
        ("LogNormal", "Power", "late", {}),
        # The constant alone held is not linear beside log(beta)
        ("Weibull", "Power", "late", {"a": 1e10}),
    ],
)
def test_nothing_is_claimed_where_nothing_is_proven(name, life, kind, fixed):
    args, _ = _power_sample(kind)
    m = fit(name, life, args, fixed=fixed)
    assert m.maximum == "not proven"
    assert m.maximum_gap is None


def test_a_linear_life_can_have_two_peaks(monkeypatch):
    """So no coordinates make its likelihood concave: exponential lives at
    four stresses, the counts beside their means. (The proof that finds the
    higher of them, ``_linear_life``, is left out.)"""
    monkeypatch.setattr(_linear_life, "line_of", lambda *args: None)
    x, Z, n = [0.048, 33.34, 0.8, 0.252], [1.0, 3.0, 4.0, 8.0], [2, 9, 3, 9]
    fitter = AcceleratedLife(surv.Exponential, life_models.Linear)
    falling = fitter.fit(x, Z, n=n)
    rising = fitter.fit(x, Z, n=n, init=[1, -7.085, 7.135])
    assert falling.params[2] < 0 < rising.params[2]
    assert rising.neg_ll() > falling.neg_ll() + 30
    assert falling.maximum == rising.maximum == "not proven"


@pytest.mark.parametrize("life", ["Power", "Linear"])
def test_a_life_model_of_the_users_own_is_not_proven(life):
    class Mine(type(getattr(life_models, life))):
        pass

    x, Z, c, _ = _power_sample()[0]
    m = AcceleratedLife(surv.Weibull, Mine()).fit(x, Z, c=c)
    assert m.maximum == "not proven"


# -- an interval far down the lower tail --------------------------------------

#: Tight failures at two stresses, and one unit found to have failed in an
#: interval far before them.
_TIGHT = (
    "9.9949 11.4747 10.0028 11.4948 9.9918 11.4949 9.9962 11.489 9.989 "
    "11.4891 10.004 11.4915 9.998 11.479 9.9989 11.4816 9.9953 11.4846 "
    "9.9977 11.4872"
)


def _tight():
    x = [[float(v)] * 2 for v in _TIGHT.split()] + [[4.84, 5.34]]
    return np.array(x), np.array([1.0, 2.0] * 10 + [2.0]), [0] * 20 + [2]


def test_a_row_far_down_the_tail_is_not_taken_at_the_floor():
    """Its log-likelihood stood at log(2.2e-308) however unlikely the
    parameters made it, and a peak 610 too low was "verified"."""
    x, Z, c = _tight()
    m = AcceleratedLife(surv.Weibull, life_models.Power).fit(x, Z, c=c)
    assert m.maximum == "verified"
    aft = surv.WeibullAFT.fit(x, np.log(Z), c=c)
    assert m.neg_ll() == pytest.approx(aft.neg_ll(), abs=1e-6)
    # where it stopped, the row alone is worth -1791.25
    far = -m.model.neg_ll(m.data, 1.0, 2337.7331723, 9.9988965, 0.2005128)
    assert far == pytest.approx(-1714.7434, abs=1e-2)


@pytest.mark.parametrize(
    "fitter, params",
    [
        ("WeibullPH", (10.0, 2338.0, -325.0)),
        ("WeibullAFT", (10.0, 2338.0, -0.139)),
        ("LogNormalAFT", (2.3026, 0.0005, -0.139)),
        ("LogisticPO", (10.0, 0.004, 372.0)),
        ("GumbelPH", (10.0, 0.004, -372.0)),
    ],
)
def test_the_window_of_a_row_far_down_the_tail_is_known(fitter, params):
    """In 40 digits, for each family that has a proof."""
    from surpyval.univariate.regression._likelihood import model_log_window

    f = getattr(surv, fitter)
    low, high = 4.84, 5.34
    a, b, g = (mp.mpf(v) for v in params)
    with mp.workdps(60):

        def share(t):
            t = mp.mpf(t)
            if fitter == "WeibullPH":
                return -mp.expm1(-mp.exp(g) * (t / a) ** b)
            if fitter == "WeibullAFT":
                return -mp.expm1(-((mp.exp(g) * t / a) ** b))
            if fitter == "LogNormalAFT":
                return mp.ncdf((mp.log(t) + g - a) / b)
            if fitter == "LogisticPO":
                return 1 / (1 + mp.exp(g - (t - a) / b))
            return -mp.expm1(-mp.exp(g + (t - a) / b))

        with mp.workprec(20000):
            true = float(mp.log(share(high) - share(low)))
    assert true < -745
    got = model_log_window(
        f, np.array([low]), np.array([high]), np.ones((1, 1)), *params
    )
    assert got[0] == pytest.approx(true, rel=1e-9)
