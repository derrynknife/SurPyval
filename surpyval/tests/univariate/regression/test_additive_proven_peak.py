"""Whether an additive hazards fit is a peak, and the highest with a baseline
no more concentrated than is said, against a likelihood written here."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.regression.additive_hazards import _peak

# (the baseline's law of the time, or of its log)
LAWS = {
    "Weibull": (stats.gumbel_l, True),
    "LogNormal": (stats.norm, True),
    "Normal": (stats.norm, False),
    "Gumbel": (stats.gumbel_l, False),
    "Logistic": (stats.logistic, False),
}


def _log_lik(name, x, Z, failed, a, s, beta):
    law, log = LAWS[name]
    z = a + s * (np.log(x) if log else x)
    with np.errstate(all="ignore"):
        H = -law.logsf(z)
        h = np.exp(law.logpdf(z) + H) * s / (x if log else 1.0) + Z @ beta
        out = np.sum(np.log(h[failed])) - np.sum(H + x * (Z @ beta))
    return float(out) if np.isfinite(out) else -np.inf


def _sample(rng, n, running):
    """Lives that wear out, and a hazard that a covariate adds."""
    Z = rng.integers(0, 2, n).astype(float)
    x = 10 * rng.weibull(2.5, n)
    x = np.minimum(x, rng.exponential(1 / (0.01 + 0.08 * Z)))
    c = (rng.random(n) < running).astype(int)
    return x.round(2) + 0.05, Z[:, None], c


@pytest.mark.parametrize("name", LAWS)
def test_the_ceiling_is_above_every_fit_in_the_box(name):
    rng = np.random.default_rng([41, len(name)])
    x, Z, c = _sample(rng, 20, 0.2)
    Z = np.column_stack([Z, rng.random(20).round(2)])
    failed = c == 0
    data = _peak.Data(_peak._LAWS[f"{name}_"], x, failed, np.ones(20), Z)
    near = 0
    for half in (0.001, 0.05, 0.4):
        for _ in range(5):
            place = np.array([rng.normal() - 1, rng.uniform(1, 6)])
            wide = half * np.array([1.0, place[1]])
            top, found, _ = data.over(place[None, :], wide[None, :])
            for _ in range(8):
                a, s = place + wide * rng.uniform(-1, 1, 2)
                beta = found.beta[0] * (1 + half * rng.normal(size=2))
                s = s / data.unit
                level = _log_lik(
                    name,
                    x,
                    Z,
                    failed,
                    a - s * data.middle,
                    s,
                    beta / data.size,
                )
                assert level <= top[0] + 1e-9
                near += level > top[0] - 100 * half
    assert near >= 60


@pytest.mark.parametrize("name", LAWS)
def test_the_ceilings_far_off(name):
    rng = np.random.default_rng([42, len(name)])
    x, Z, c = _sample(rng, 20, 0.2)
    failed = c == 0
    data = _peak.Data(_peak._LAWS[f"{name}_"], x, failed, np.ones(20), Z)

    def level(a, s, beta):
        s = s / data.unit
        return _log_lik(name, x, Z, failed, a - s * data.middle, s, beta)

    above = 0
    for low, high in ((0.5, 1.0), (3.0, 3.5)):
        box = np.array([[4.0 + high, 0.5 * (low + high)]])
        wide = np.array([[0.0, 0.5 * (high - low)]])
        up = float(data.over(box, wide, onwards=True)[0][0])
        down = data.below(-3.0, low, high)
        assert np.isfinite(up) and np.isfinite(down)
        for _ in range(200):
            s, beta = rng.uniform(low, high), rng.exponential(0.1, 1)
            far = rng.exponential(2.0)
            assert level(-3.0 - far, s, beta) <= down + 1e-9
            up_there = level(4.0 + high + far, s, beta)
            assert up_there <= up + 1e-9
            above += np.isfinite(up_there)
    assert above > 100


def _fit(name, x, Z, c):
    return getattr(sp, f"{name}AH").fit(x, Z, c=c)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", LAWS)
def test_nothing_within_the_range_is_higher(name):
    proven = 0
    for seed in range(8):
        rng = np.random.default_rng([43, seed])
        x, Z, c = _sample(rng, 25, 0.3 * (seed % 2))
        model = _fit(name, x, Z, c)
        found = _peak.check_model(model)
        if found.gap is None:
            continue
        assert found.gap <= 1e-6
        proven += 1
        shape = name == "Weibull"
        s0 = model.params[1] if shape else 1 / model.params[1]
        most = found.up_to if shape else 1 / found.up_to
        assert most >= s0
        y = np.log(x) if LAWS[name][1] else x
        middle = y.mean()

        def nll(v):
            s = min(np.exp(v[1]), most)
            level = _log_lik(name, x, Z, c == 0, v[0] - s * middle, s, v[2:])
            return -level if np.isfinite(level) else 1e10

        for _ in range(6):
            s = np.exp(rng.uniform(np.log(s0 / 5), np.log(min(most, 20 * s0))))
            start = [rng.normal() - 1, np.log(s), 0.1 * rng.random()]
            there = minimize(nll, start, method="Nelder-Mead")
            assert -there.fun <= -model._neg_ll + 2e-6, seed
    assert proven >= 5


def test_the_range_ends_where_the_likelihood_without_a_limit_takes_over():
    # Every unit failed, and the covariate gives each a hazard of its own: the
    # Weibull can concentrate at the last failure
    rng = np.random.default_rng(44)
    Z = rng.uniform(0.3, 1.5, (40, 1)).round(2)
    x = np.minimum(
        10 * rng.weibull(3.0, 40), rng.exponential(1 / (0.1 * Z[:, 0]))
    )
    x = np.sort(x).round(2) + 0.05
    model = sp.WeibullAH.fit(x, Z)
    assert model.maximum == "local maximum"
    found = _peak.check_model(model)
    assert found.exists is True and found.gap <= 1e-6
    assert found.up_to > model.params[1]
    # Past it, some shape is higher
    failed, last = np.ones(40, dtype=bool), np.log(x[-1])
    b = 1 / x.mean()
    far = max(
        _log_lik("Weibull", x, Z, failed, -s * last, s, np.array([b]))
        for s in np.exp(np.linspace(np.log(found.up_to), 200, 400))
    )
    assert far > -model._neg_ll


def test_what_is_not_covered_says_so():
    rng = np.random.default_rng(45)
    x, Z, _ = _sample(rng, 30, 0.0)
    late = sp.WeibullAH.fit(x, Z, tl=0.5 * x)
    assert "entered late" in _peak.check_model(late).reason
    gamma = sp.GammaAH.fit(x, Z)
    assert _peak.check_model(gamma).gap is None


@pytest.mark.parametrize("size", [0.01, 1000.0])
def test_the_size_of_the_weights_decides_nothing(size):
    rng = np.random.default_rng(46)
    x, Z, c = _sample(rng, 40, 0.2)
    w = rng.uniform(0.5, 2.0, 40)
    model = sp.WeibullAH.fit(x, Z, c=c, w=size * w)
    found = _peak.check_model(model)
    np.testing.assert_allclose(found.gap, 1e-6 * size * w.mean())
    # Another set of parameters, lower by a hundredth, is not proven
    model._neg_ll += 0.01 * size
    model.params = model.params * [1.02, 1.0, 1.0]
    assert _peak.check_model(model).gap is None


def test_rows_all_but_certain_leave_nothing_to_prove():
    # Looked at once, failed at 4, 6 and 8 and running at 6: with the
    # baseline and the coefficient without end every row is certain, where
    # the likelihood has no curvature. (The proof divided by 0.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AH(sp.Rayleigh).fit(
            [8, 4, 6, 6], [[1.0], [1.0], [2.0], [0.0]], c=[-1, -1, -1, 1]
        )
    assert model.maximum == "no finite maximum"


#: Two peaks, at the shapes 0.592 and 2.310 (``docs/proofs/
#: additive_weibull.rst``, theorem 7)
_TWO_PEAKS = [0.1, 1, 9, 10, 10], [[1], [0], [0], [0], [1]], [4, 1, 2, 2, 1]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("w", [None, 0.5, 3.0])
def test_a_weibull_over_every_shape(w):
    x, Z, n = _TWO_PEAKS
    w = None if w is None else np.full(5, w)

    def fit(init):
        return sp.WeibullAH.fit(x, Z, n=n, w=w, init=init)

    high, low = fit([4.3, 0.6, 0.1]), fit([9.0, 2.35, 0.4])
    found = high.maximum_check()
    assert found.status == "proven" and found.maximum_exists is True
    assert found.gap <= 1e-6 * (1.0 if w is None else w[0])
    assert found.theorem == "proofs/additive_weibull: Theorems 5 and 6"
    # At the other peak the check gives the better parameters
    assert low.params[1] > 2
    found = low.maximum_check()
    assert found.status == "beaten"
    better = fit(list(found.params))
    assert low._neg_ll - better._neg_ll >= found.by > 0


@pytest.mark.filterwarnings("ignore")
def test_a_held_weibull_is_not_asked_over_every_shape():
    x, Z, n = _TWO_PEAKS
    model = sp.WeibullAH.fit(x, Z, n=n, fixed={"beta": 2.35})
    assert model.maximum_check().status == "not known"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("growth", [0.3, -0.3])
def test_a_gompertz_over_every_shape(growth):
    rng = np.random.default_rng([44, int(growth > 0)])
    Z = np.tile([0.0, 1.0], 20)[:, None]
    rise = 1 + growth * rng.exponential(size=40) / 0.1
    # (some never fail by a hazard that falls)
    x = np.where(rise > 0, np.log(np.abs(rise)) / growth, np.inf)
    x = np.minimum(x, rng.exponential(size=40) / (1e-9 + 0.05 * Z[:, 0]))
    x = np.minimum(x, 6.0)
    c = (x == 6.0).astype(int)
    model = sp.AH(sp.Gompertz).fit(x, Z, c=c)
    theorem = "proofs/additive_weibull: Theorem 10"
    found = model.maximum_check()
    assert found.status == "proven" and found.maximum_exists is True
    assert found.gap <= 1e-6 and found.theorem == theorem
    # The parameters of a shape, where that is the higher one
    rows = _peak.rows_from_0(model)
    worse = SimpleNamespace(
        data=model.data, _neg_ll=model._neg_ll + 0.5, params=model.params
    )
    for s in (model.params[0], model.params[0] + 0.01):
        better = _peak._better(worse, rows, s)
        a, b, beta = better.params
        h = b * np.exp(a * x) + beta * Z[:, 0]
        H = b * np.expm1(a * x) / a + x * beta * Z[:, 0]
        assert a == s and np.all(h > 0) and np.all(H > 0)
        there = np.sum(np.log(h[c == 0])) - np.sum(H)
        assert there + worse._neg_ll == pytest.approx(better.by, abs=1e-6)


def _late(kind, seed, some):
    rng = np.random.default_rng([48, seed])
    Z = np.tile([0.0, 1.0], 25)[:, None]
    x = 4 * rng.weibull(1.5, 50) if kind == "W" else rng.exponential(size=50)
    x = np.minimum(x, rng.exponential(size=50) / (1e-9 + 0.1 * Z[:, 0])) + 0.1
    cut = np.quantile(x, 0.8)
    c = (x > cut).astype(int)
    x = np.minimum(x, cut)
    entry = x * rng.uniform(0.05, 0.6, 50)
    if some:
        entry[::3] = 0
    return x, Z, c, entry


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("some", [True, False])
@pytest.mark.parametrize("kind", ["W", "G"])
def test_late_entry_over_every_shape(kind, some):
    x, Z, c, entry = _late(kind, 1, some)
    fitter = sp.AH(sp.Weibull if kind == "W" else sp.Gompertz)
    model = fitter.fit(x, Z, c=c, tl=entry)
    found = model.maximum_check()
    assert found.status == "proven" and found.gap <= 1e-6
    # (a Weibull for which nobody was watched from 0 can have no best)
    known = some or kind == "G"
    assert found.maximum_exists is (True if known else None)
    named = "Theorems 15 and 17" if known else "Theorem 17"
    assert found.theorem == f"proofs/additive_weibull: {named}"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("shape", [-0.7, -0.1, 0.0, 0.4])
def test_the_better_gompertz_of_a_shape_with_late_entry(shape):
    x, Z, c, entry = _late("G", 2, False)
    model = sp.AH(sp.Gompertz).fit(x, Z, c=c, tl=entry)
    rows = _peak.rows_from_0(model)
    worse = SimpleNamespace(
        data=model.data, _neg_ll=model._neg_ll + 1e3, params=model.params
    )
    better = _peak._better(worse, rows, shape)
    # the package's own likelihood at those parameters
    there = -float(model.model.neg_ll(model.data, *better.params))
    assert there + worse._neg_ll == pytest.approx(better.by, abs=1e-5)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("shape", [0.0, 1e-9, 0.5, 2.0])
def test_the_better_weibull_of_a_shape_with_late_entry(shape):
    x, Z, c, entry = _late("W", 2, False)
    model = sp.WeibullAH.fit(x, Z, c=c, tl=entry)
    rows = _peak.rows_from_0(model)
    worse = SimpleNamespace(
        data=model.data, _neg_ll=model._neg_ll + 1e3, params=model.params
    )
    better = _peak._better(worse, rows, shape)
    if shape < 1e-3:
        # no scale is a number
        assert better is None
        return
    there = -float(model.model.neg_ll(model.data, *better.params))
    assert there + worse._neg_ll == pytest.approx(better.by, abs=1e-5)
