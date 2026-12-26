"""The likelihood-ratio bounds of truncated regressions whose region is
looked at in coordinates in which it is straight
(``regression/_linear_region.py``, #2043).

The right ends here were worked out by a search of the region on
likelihoods written separately (``_deviance`` below for the first), with
the quantile held and the rest fitted from many starts, and by closed forms.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.univariate.regression import _likelihood_ratio as lr
from surpyval.univariate.regression import _linear_region
from surpyval.univariate.regression._linear_region import (
    End,
    LinearLikelihood,
    LinearRegion,
    _crossings,
    _Slope,
)
from surpyval.utils.surpyval_data import SurpyvalData

mpmath = pytest.importorskip("mpmath")


def _narrow_windows(seed, low=0.3):
    """The samples of the issue: each life in a window of its own."""
    r = np.random.default_rng(seed)
    n = int(r.integers(18, 36))
    Z = np.round(r.normal(size=(n, 1)), 3)
    x = np.round(10 * r.weibull(1.8, n) * np.exp(-0.3 * Z[:, 0]) + 0.05, 4)
    tl = np.round(x * r.uniform(low, 0.95, n), 3)
    tr = np.round(x * r.uniform(1.03, 2, n), 3)
    return {"x": x, "Z": Z, "tl": tl, "tr": tr}


def _two_covariates():
    r = np.random.default_rng(9030)
    n = int(r.integers(40, 61))
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)], 3)
    x = np.round(10 * r.weibull(1.8, n) * np.exp(-Z @ [0.3, -0.4]) + 0.05, 4)
    tl = np.round(x * r.uniform(0.4, 0.97, n), 3)
    tr = np.round(x * r.uniform(1.02, 1.7, n), 3)
    return {"x": x, "Z": Z, "tl": tl, "tr": tr}


def _drawn(seed):
    """A random truncated sample, covariates and a probability to ask at."""
    r = np.random.default_rng(seed)
    window = r.integers(6)
    n, k = int(r.integers(18, 61)), int(r.integers(1, 3))
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)][:, :k], 3)
    x = 10 * r.weibull(1.8, n) * np.exp(-Z @ np.array([0.3, -0.4])[:k])
    x = np.round(x + 0.05, 4)
    data = {"x": x, "Z": Z}
    if window == 4:
        data["tr"] = np.round(x * r.uniform(1.03, 2.5, n), 3)
    else:
        assert window in (0, 1, 5)
        data["tl"] = np.round(x * r.uniform(0.3, 0.95, n), 3)
        data["tr"] = np.round(x * r.uniform(1.03, 2, n), 3)
    if window == 5:
        data["c"] = (r.uniform(size=n) < 0.25).astype(int)
        data["tr"] = np.where(data["c"] == 1, np.inf, data["tr"])
    z = Z[0] if r.uniform() < 0.6 else np.round(Z.mean(0), 3)
    return data, z, float(r.choice([0.1, 0.5]))


def _many_covariates(seed):
    """A random sample with three to five covariates and each life in a
    window of its own, covariates and a time to ask at."""
    r = np.random.default_rng(seed)
    r.integers(20)
    k, n = int(r.integers(3, 6)), int(r.integers(20, 61))
    Z, b = np.round(r.normal(size=(n, k)), 3), r.normal(0, 0.35, k)
    x = np.round(10 * r.weibull(1.8, n) * np.exp(-Z @ b) + 0.05, 4)
    window = r.integers(3)
    tl = np.round(x * r.uniform(0.3, 0.95, n), 3)
    tr = np.round(x * r.uniform(1.03, 2.2, n), 3)
    data = {"x": x, "Z": Z, "tl": tl, "tr": tr}
    if window == 1:
        data["c"] = (r.uniform(size=n) < 0.25).astype(int)
        data["tr"] = np.where(data["c"] == 1, np.inf, tr)
    elif window == 2:
        data["tr"] = np.full(n, np.inf)
    z = Z[int(r.integers(n))] if r.uniform() < 0.5 else np.round(Z.mean(0), 3)
    t = np.quantile(x, r.choice([0.2, 0.5, 0.8])) * r.choice([1, 1, 2.5])
    return data, z, float(np.round(t, 3))


_LOGNORMAL = {
    "x": [5.413, 26.348, 6.311, 7.156, 8.864, 1.67, 7.091, 5.369, 5.19]
    + [12.248, 21.364, 5.901, 4.299, 5.397, 25.767, 5.828, 12.677, 6.791]
    + [5.771, 6.568, 2.71],
    "Z": np.c_[
        [-0.609, -1.38, 0.765, -0.538, -0.393, -1.247, -1.087, 0.682, -1.383]
        + [0.485, 1.23, -1.617, 0.683, 0.011, -1.349, -2.592, 1.471, 0.275]
        + [0.705, 0.682, 0.936]
    ],
    "tl": [3.423, 2.848, 1.267, 3.362, 2.255, 1.1, 2.45, 3.478, 4.947]
    + [2.176, 3.543, 0.615, 0.019, 4.004, 2.966, 3.533, 3.366, 4.46]
    + [1.194, 1.135, 2.006],
    "tr": [16.557, 37.239, 36.112, 50.415, 50.715, 20.293, 30.894, 43.706]
    + [40.981, 13.452, 43.815, 28.437, 32.955, 26.129, 34.546, 38.569]
    + [32.416, 16.505, 16.748, 24.592, 49.032],
}


def _least(region, held, value):
    """The least deviance with ``held`` at ``value``."""
    with np.errstate(all="ignore"):
        return region.look(held, value)[0].d


def _quantile(fitter, data, p, z, alpha, bound):
    """The bound, where any warning is an error."""
    model = fitter.fit(**data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = model.quantile_cb(
            p, np.atleast_2d(z), alpha_ci=alpha, bound=bound, method="lr"
        )
    return model, np.ravel(out)


@pytest.mark.parametrize(
    "fitter, seed, alpha, bound, right",
    [
        # Each but the last two was a nearer number with no warning: 4.677,
        # 5.133 (later 5.30 or 9.907 with one, by the processor), 101.4, and
        # 0.00664 at the lower end
        (sp.WeibullPH, 11000, 0.05, "upper", [np.inf]),
        (sp.WeibullPH, 11006, 0.05, "upper", [9.90708]),
        (sp.WeibullPH, 11010, 0.2, "two-sided", [1.11376, 338.658]),
        (sp.WeibullPO, 11002, 0.01, "lower", [0.00487388]),
        # No upper end, and one that was 1.3e287 with a warning
        (sp.WeibullPO, 11002, 0.05, "two-sided", [1.06292, np.inf]),
        # An ordinary one
        (sp.WeibullPO, 11000, 0.05, "upper", [4.59805]),
    ],
)
def test_a_quantile_reaches_the_other_valley(
    fitter, seed, alpha, bound, right
):
    data = _narrow_windows(seed)
    _, found = _quantile(fitter, data, 0.1, data["Z"][0], alpha, bound)
    assert found == pytest.approx(right, rel=1e-3)


@pytest.mark.parametrize(
    "fitter, data, z, lower",
    [
        # 11.05 with no warning, or 1e36 with one, by the processor
        (sp.WeibullPH, _two_covariates(), None, 0.281349),
        # 4.146 with no warning, or 4e15 with one
        (sp.LogNormalAFT, _LOGNORMAL, [-0.2], 0.0),
    ],
)
def test_a_quantile_with_no_end_is_infinite(fitter, data, z, lower):
    z = data["Z"][0] if z is None else z
    _, found = _quantile(fitter, data, 0.1, z, 0.01, "two-sided")
    assert found == pytest.approx([lower, np.inf], rel=1e-4)


def _deviance(data, model, p, q, beta, coef):
    """Of a ``WeibullPH`` with one covariate, from the formulas, with the
    ``p`` quantile at the first row's covariate at ``q``."""
    x, z, tl, tr = (np.ravel(data[k]) for k in ("x", "Z", "tl", "tr"))

    def log_H(t):
        level = np.log(-np.log1p(-p)) + beta * np.log(t / q)
        return level + coef * (z - z[0])

    H, low, high = (np.exp(log_H(t)) for t in (x, tl, tr))
    seen = -np.expm1(low - high)
    ll = np.log(beta / x) + log_H(x) - (H - low) - np.log(seen)
    return -2.0 * (float(model.neg_ll()) + np.sum(ll))


def test_a_point_of_the_region_past_the_old_bound():
    # The bound that was 5.133: 9.9 is within the region, by a coefficient
    # of 65 where the estimate's is 0.7
    data = _narrow_windows(11006)
    model, found = _quantile(
        sp.WeibullPH, data, 0.1, data["Z"][0], 0.05, "upper"
    )
    crit = norm.ppf(0.95) ** 2
    assert _deviance(data, model, 0.1, 9.9, np.exp(-0.2560), 65.09) < crit
    assert found[0] > 9.9
    # and past the bound the deviance is above it wherever it is looked for
    near = [
        _deviance(data, model, 0.1, 9.93, np.exp(b), g)
        for b in np.linspace(-0.6, 0.1, 141)
        for g in np.linspace(50.0, 80.0, 301)
    ]
    assert crit < min(near) < crit + 0.01


def test_an_end_where_the_deviance_levels_off_above_the_critical_value():
    # On one of the samples of the survey the deviance is 2.7055 at 87.0
    # and never above 2.7285: the bound was 4.7e82, with a warning
    r = np.random.default_rng([2043, 77, 6])
    r.integers(6)
    n, k = int(r.integers(18, 61)), int(r.integers(1, 3))
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)][:, :k], 3)
    x = 10 * r.weibull(1.8, n) * np.exp(-Z @ np.array([0.3, -0.4])[:k])
    x = np.round(x + 0.05, 4)
    data = {"x": x, "Z": Z, "tr": np.round(x * r.uniform(1.03, 2.5, n), 3)}
    z = Z[0] if r.uniform() < 0.6 else np.round(Z.mean(0), 3)
    p = float(r.choice([0.1, 0.5]))
    _, found = _quantile(sp.WeibullAFT, data, p, z, 0.05, "upper")
    assert found == pytest.approx([86.9945], rel=1e-4)


def test_a_bound_that_was_right_is_the_same_to_the_last_bit(monkeypatch):
    data = _narrow_windows(11002)
    z, asks = data["Z"][:1], [(0.2, "two-sided"), (0.05, "lower")]

    def bounds():
        model = sp.WeibullPH.fit(**data)
        return [
            np.ravel(model.quantile_cb(0.1, z, alpha_ci=a, bound=b, **by))
            for a, b in asks
        ]

    by = {"method": "lr"}
    now = bounds()
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio,
        "_straight_region",
        lambda self, crit: None,
    )
    for a, b in zip(now, bounds()):
        assert a.tolist() == b.tolist()


# ------------------------------------------------------------- the shape


#: 13 left-truncated lives, 5 of them right-censored
_THIRTEEN = {
    "x": [395.4264905751961, 461.5567513902198, 544.8540292618248]
    + [124.91029229681692, 296.3649488639218, 575.392164500247]
    + [575.392164500247, 349.6843713982499, 339.5997865287054]
    + [385.25823524863563, 575.392164500247, 575.392164500247]
    + [575.392164500247],
    "c": [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1],
    "Z": np.c_[[0.0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1]],
    "tl": [153.86683911163007, 263.8828424578342, 185.62300587607683]
    + [123.5964393422546, 201.16942905814076, 269.87702579022243]
    + [116.03756663409986, 304.53086766658794, 168.28123064654176]
    + [145.56301238390685, 313.0352397934189, 288.6221651839176]
    + [74.42581325783667],
}


def _shape_profile(b):
    """The greatest log-likelihood of a ``WeibullPH`` with the shape ``b``
    on ``_THIRTEEN``: each of the two groups has a rate of its own, in
    closed form, down to ``b = 0`` (a Pareto)."""
    x, tl = np.array(_THIRTEEN["x"]), np.array(_THIRTEEN["tl"])
    failed, z = np.array(_THIRTEEN["c"]) == 0, _THIRTEEN["Z"][:, 0]
    out = 0.0
    for group in (0.0, 1.0):
        i = z == group
        d = np.sum(failed[i])
        if b > 0:
            time = np.sum(np.expm1(b * np.log(x[i] / 200)))
            time = (time - np.sum(np.expm1(b * np.log(tl[i] / 200)))) / b
        else:
            time = np.sum(np.log(x[i] / tl[i]))
        seen = np.log(x[i & failed])
        out += d * np.log(d / time) - d + np.sum((b - 1) * seen)
        out -= d * b * np.log(200)
    return out


@pytest.mark.parametrize("alpha", [0.2, 0.1, 0.05, 0.01])
@pytest.mark.parametrize("bound", ["two-sided", "lower"])
def test_a_shape_whose_region_runs_to_0(alpha, bound):
    # The lower end at 90% was 0.00626, and the one-sided one at 99% 0.00583
    two = bound == "two-sided"
    crit = chi2.ppf(1 - alpha, 1) if two else norm.ppf(1 - alpha) ** 2
    best = minimize_scalar(
        lambda b: -_shape_profile(b), bounds=(0.3, 4), method="bounded"
    )

    def past(b):
        return 2.0 * (-best.fun - _shape_profile(b)) - crit

    lower = 0.0 if past(0.0) <= 0 else brentq(past, 0.0, best.x)
    right = [lower, brentq(past, best.x, 9.0)] if two else [lower]
    assert (lower == 0.0) == (past(0.0) < 0)
    model = sp.WeibullPH.fit(**_THIRTEEN)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = model.param_cb(
            "beta", alpha_ci=alpha, bound=bound, method="lr"
        )
    assert np.ravel(found) == pytest.approx(right, rel=1e-5)


def test_a_sigma_with_no_end():
    # (its side is the other one of the slope 1 / sigma)
    model = sp.LogNormalAFT.fit(**_LOGNORMAL)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = model.param_cb("sigma", alpha_ci=0.01, method="lr")
    assert found[1] == np.inf
    region = LinearRegion.of(lr.lr_search(model, reported=True))
    held = region.slope()
    crit = chi2.ppf(0.99, 1)
    # (at the lower end the least deviance is the critical value)
    at = _least(region, held, -np.log(found[0]))
    assert at == pytest.approx(crit, rel=1e-5)


# -------------------------------------------------------- the likelihood


def test_a_sigma_whose_valley_runs_with_its_square():
    # Far down a normal's tail the levels, and so the coefficients, go as the
    # square of sigma: held on a leash that went as sigma, the least deviance
    # rose from 2.95 past the 3.84 allowed, for an end at 8006
    data, _, _ = _drawn([2043, 77, 17])
    model = sp.LogNormalPH.fit(**data)
    line = LinearRegion.of(lr.lr_search(model, reported=False)).slope()
    # (a valley beside it, 3.11612 at 80 digits)
    assert _least(line.region, line, -7.0) < 3.1162
    end = line.end(-1.0, chi2.ppf(0.95, 1))
    assert end.seen and end.value == -np.inf


def _every_kind_of_row():
    r = np.random.default_rng([2043, 1])
    n = 60
    Z = np.round(np.c_[r.normal(size=n), r.uniform(0, 1, n)], 3)
    low = 10 * r.weibull(1.8, n) * np.exp(-Z @ [0.3, -0.4]) + 0.5
    c = r.choice([0, 0, 0, 1, -1, 2], n)
    high = np.where(c == 2, 1.3 * low, low)
    tl = np.where(r.uniform(size=n) < 0.7, low * r.uniform(0.3, 0.95, n), 0)
    tr = high * r.uniform(1.05, 2, n)
    tr = np.where(r.uniform(size=n) < 0.7, tr, np.inf)
    return {
        "x": np.c_[low, high],
        "Z": Z,
        "c": c,
        "n": r.integers(1, 4, n),
        "tl": np.where((c == -1) | (tl == 0), -np.inf, tl),
        "tr": np.where(c == 1, np.inf, tr),
    }


_SERVED = [
    "ExponentialAFT ExponentialPH ExponentialPO GumbelPH GumbelPO",
    "LogNormalAFT LogNormalPH LogNormalPO LogisticPH LogisticPO NormalPH",
    "NormalPO WeibullAFT WeibullPH WeibullPO",
]


@pytest.mark.parametrize("name", " ".join(_SERVED).split())
def test_the_likelihood_is_the_models(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(**_every_kind_of_row(), center=True)
    search = lr.lr_search(model, reported=False)
    its_own = LinearLikelihood.of(search)
    assert its_own is not None
    moved = np.random.default_rng(3).normal(0, 0.15, (10, len(search.params)))
    for by in moved:
        theta = np.array(search.params) * np.exp(by)
        assert its_own.at_params(theta) == pytest.approx(
            search._lr_raw_neg_ll(theta), rel=1e-11
        )


@pytest.mark.parametrize("name", ["GammaPH", "NormalAFT", "WeibullAH"])
def test_a_model_it_is_not_of(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = _narrow_windows(11002)
        model = getattr(sp, name).fit(**data)
    assert LinearRegion.of(lr.lr_search(model, reported=False)) is None


@pytest.mark.parametrize("held", ["alpha", "beta", "coef_0"])
def test_with_a_parameter_held(held):
    # A shape or a coefficient held is not searched; with the location held
    # the model has another region, which is left to the other searches
    data = _narrow_windows(11002)
    free = sp.WeibullPH.fit(**data)
    name = dict(zip(free.parameter_names, free.params))
    model = sp.WeibullPH.fit(**data, fixed={held: 1.02 * name[held]})
    search = lr.lr_search(model, reported=False)
    region = LinearRegion.of(search)
    if held == "alpha":
        assert region is None
        return
    assert region is not None
    model, found = model, model.quantile_cb(
        0.1, data["Z"][:1], alpha_ci=0.2, method="lr"
    )
    crit = chi2.ppf(0.8, 1)
    hat = float(np.log(np.ravel(model.qf(0.1, data["Z"][0]))[0]))
    row = np.asarray(model._centred(data["Z"][:1], search.center))[0]
    for q in np.ravel(found):
        line = region.quantile(0.1, row, hat)
        assert _least(region, line, np.log(q)) == pytest.approx(crit, rel=1e-4)


def _exact(name, data, W0, slope, g):
    """The negative log-likelihood at 700 digits, from the formulas, with the
    baseline's standard variable at ``W0`` at the time 6 (its log, 2)."""
    mp = mpmath.mp.clone()
    mp.dps = 700
    laws = {
        "Weibull": (
            lambda w: mp.exp(-mp.exp(w)),
            lambda w: mp.exp(w - mp.exp(w)),
        ),
        "LogNormal": (lambda w: mp.ncdf(-w), mp.npdf),
        "Logistic": (
            lambda w: 1 / (1 + mp.exp(w)),
            lambda w: mp.exp(w) / (1 + mp.exp(w)) ** 2,
        ),
    }
    baseline = name.rstrip("AFTPHO")
    kind, (sf, density) = name[len(baseline) :], laws[baseline]
    logged = baseline != "Logistic"
    inverse, total = mp.exp(mp.mpf(slope)), mp.mpf(0)
    rows = zip(*(np.ravel(data[k]) for k in ("x", "Z", "c", "tl", "tr")))
    for x, z, c, tl, tr in rows:
        by = mp.exp(mp.mpf(float(z)) * mp.mpf(g))

        def standard(t):
            t = mp.mpf(float(t))
            on = (mp.log(t) - 2 if logged else t - 6) * inverse
            return mp.mpf(W0) + on + (mp.log(by) if kind == "AFT" else 0)

        def both(t):
            """``-log(sf)``, or the odds, and its slope in time."""
            w = standard(t)
            jacobian = inverse / (mp.mpf(float(t)) if logged else 1)
            if kind == "PO":
                odds = (1 / sf(w) - 1) * by
                return odds, density(w) / sf(w) ** 2 * by * jacobian
            by_z = 1 if kind == "AFT" else by
            hazard = density(w) / sf(w) * by_z * jacobian
            return -mp.log(sf(w)) * by_z, hazard

        (at, rate), (low, _) = both(x), both(tl)
        high = both(tr)[0] if np.isfinite(tr) else mp.inf
        if kind == "PO":
            seen = rate / (1 + at) ** 2 if c == 0 else 1 / (1 + at)
            window = 1 / (1 + low) - 1 / (1 + high)
            total -= mp.log(seen / window)
        else:
            total += at - low - (mp.log(rate) if c == 0 else 0)
            total += mp.log(-mp.expm1(low - high))
    w = mp.mpf(W0)
    level = {
        "AFT": lambda: w,
        "PO": lambda: mp.log(1 / sf(w) - 1),
        "PH": lambda: mp.log(-mp.log(sf(w))),
    }[kind]()
    return float(total), float(level)


@pytest.mark.parametrize(
    "name",
    ["WeibullPH", "LogNormalPH", "LogisticPH", "WeibullPO", "LogNormalPO"]
    + ["LogNormalAFT"],
)
@pytest.mark.parametrize(
    "slope, W0, g", [(-0.5, -1, 1), (-9, 9, -3), (-20, 9, -12), (-1, -25, 40)]
)
def test_the_likelihood_keeps_its_digits_far_out(name, slope, W0, g):
    # At points where a window's probability, as a difference of two values
    # of ff, is 0 or has no digits
    r = np.random.default_rng(4)
    n = 9
    Z = np.round(r.normal(size=(n, 1)), 2)
    x = np.round(5 + 3 * r.weibull(2, n), 3)
    data = {
        "x": x,
        "Z": Z,
        "c": (np.arange(n) % 4 == 0).astype(int),
        "tl": np.round(x * r.uniform(0.5, 0.95, n), 3),
        "tr": np.round(x * r.uniform(1.05, 1.6, n), 3),
    }
    data["tr"][::4] = np.inf
    model = getattr(sp, name).fit(**_narrow_windows(11002))
    search = lr.lr_search(model, reported=False)
    its_own = LinearLikelihood.of(search)
    t = np.c_[data["tl"], data["tr"]]
    search.surv_data = SurpyvalData(x, c=data["c"], t=t)
    search.surv_data.add_covariates(Z)
    its_own = LinearLikelihood(search, its_own.kind, its_own.base)
    right, level = _exact(name, data, W0, slope, g)
    found = its_own.neg_ll(
        np.array([2.0 if its_own.base.logged else 6.0]),
        np.array([level]),
        np.array([slope], dtype=float),
        g * its_own.unit[None, :],
        np.zeros(1),
    )[0]
    assert found == pytest.approx(right, rel=1e-6)


@pytest.mark.parametrize("name", ["LogNormalPH", "LogisticPH"])
@pytest.mark.parametrize("slope", [3.0, 12.0, 60.0])
def test_a_slope_without_end_is_a_threshold(name, slope):
    # As sigma goes to 0 the hazard of a logistic baseline is constant from
    # its location on, and a normal one's grows evenly: with the coefficient
    # running off too, so that each row keeps an ordinary rate there. Some
    # rows are entered before the threshold, and one is censored before it
    r = np.random.default_rng(5)
    n = 9
    Z = np.round(1.0 + 0.1 * r.normal(size=(n, 1)) / slope, 5)
    x = np.round(5 + 3 * r.weibull(2, n), 3)
    c = (np.arange(n) % 4 == 0).astype(int)
    tl, tr = np.round(x * r.uniform(0.5, 0.95, n), 3), np.round(1.4 * x, 3)
    x[0], tl[0], tr[c == 1] = 3.0, 2.0, np.inf
    mu = np.log(4.5) if name == "LogNormalPH" else 4.5
    assert np.any(tl[1:] < 4.5) and np.any(tl > 4.5)
    # (a hazard that goes as the square of the way from the threshold)
    g = -slope * (2.0 if name == "LogNormalPH" else 1.0)
    W0 = float(((2.0 if name == "LogNormalPH" else 6.0) - mu) * np.exp(slope))
    data = {"x": x, "Z": Z, "c": c, "tl": tl, "tr": tr}
    model = getattr(sp, name).fit(**_narrow_windows(11002))
    search = lr.lr_search(model, reported=False)
    its_own = LinearLikelihood.of(search)
    search.surv_data = SurpyvalData(x, c=c, t=np.c_[tl, tr])
    search.surv_data.add_covariates(Z)
    its_own = LinearLikelihood(search, its_own.kind, its_own.base)
    right, level = _exact(name, data, W0, slope, g)
    found = its_own.neg_ll(
        np.array([2.0 if its_own.base.logged else 6.0]),
        np.array([level]),
        np.array([slope]),
        g * its_own.unit[None, :],
        np.zeros(1),
    )[0]
    assert found == pytest.approx(right, rel=1e-9)
    assert abs(right) < 100


def test_a_quantile_whose_region_has_a_threshold():
    # At the lower end sigma is near e^-7, and the hazard starts at a threshold
    # just before the first failure. (3.97402 on a plain grid of a likelihood
    # written separately: 5.41198 of 5.41189 at 3.974.)
    data, z, p = _drawn([2043, 77, 79])
    _, found = _quantile(sp.LogisticPH, data, p, z, 0.01, "lower")
    assert found == pytest.approx([3.97402], rel=1e-3)
    # No upper end: it was 11.405, with no warning. In the limit, an
    # exponential from the first failure on, the least deviance levels off at
    # 0.538
    _, found = _quantile(sp.LogisticPH, data, p, z, 0.05, "upper")
    assert found[0] == np.inf


def _from_the_first_failure(data, z, p, q, g):
    """The negative log-likelihood of the limit of a ``LogisticPH``: a rate
    ``exp(a + g.z)`` from the first failure on, with the quantile at ``q``.
    The lives are right truncated."""
    x, start = data["x"], np.min(data["x"])
    a = np.log(-np.log1p(-p) / (q - start))
    level = a + (data["Z"] - z) @ g
    rate = np.exp(level)
    windows = np.log(-np.expm1(-rate * (data["tr"] - start)))
    return -float(np.sum(level - rate * (x - start) - windows))


def test_the_limit_of_a_threshold_is_in_the_region():
    # The limit's least deviance is 0.53583 at 13,149, and 0.53798 at 1e10
    data, z, p = _drawn([2043, 77, 79])
    model = sp.LogisticPH.fit(**data)
    search = lr.lr_search(model, reported=False)
    region = LinearRegion.of(search)
    row = np.asarray(model._centred(z[None], search.center))[0]
    hat = float(np.ravel(model.qf(p, z))[0])
    line = region.quantile(p, row, hat)
    g = np.array([2.81024023, -611.81903013])
    limit = _from_the_first_failure(data, z, p, 13149.0, g)
    deviance = 2.0 * (limit - model.neg_ll())
    assert deviance == pytest.approx(0.53583, abs=1e-4)
    assert _least(region, line, 13149.0) == pytest.approx(deviance, abs=1e-3)


def test_a_likelihood_without_a_limit_says_so():
    # The hazard of the first failure alone can grow without end as the
    # threshold comes to it, and the likelihood with it, at quantiles all
    # around: 11.361 came with no warning
    data, z, p = _drawn([2043, 78, 14])
    model = sp.LogNormalPH.fit(**data)
    with pytest.warns(RuntimeWarning, match="found a point further out"):
        found = model.quantile_cb(
            p, z[None], alpha_ci=0.05, bound="lower", method="lr"
        )
    assert np.ravel(found)[0] < 11.4


@pytest.mark.parametrize(
    "reached, stop, way, further",
    [
        (3.0, 2.0, 1.0, True),
        (-3.0, 2.0, 1.0, False),
        (-3.0, -2.0, -1.0, True),
        (2.0, 2.0 - 1e-5, 1.0, False),
        # No end was seen, but it was not shown either
        (np.inf, 1e90, 1.0, True),
        (np.inf, np.inf, 1.0, False),
        (3.0, np.inf, 1.0, False),
    ],
)
def test_whether_a_look_went_further(reached, stop, way, further):
    assert lr._further(reached, stop, 0.0, way) is further


def test_a_shape_that_a_look_went_past_says_so(monkeypatch):
    # The look came to no end, but was at a slope that is allowed past the
    # walk's end
    model = sp.WeibullPH.fit(**_narrow_windows(11000))
    right = model.param_cb("beta", alpha_ci=0.2, method="lr")
    monkeypatch.setattr(
        _Slope, "end", lambda self, way, crit: End(self.hat + 9 * way, False)
    )
    model = sp.WeibullPH.fit(**_narrow_windows(11000))
    with pytest.warns(RuntimeWarning, match="'beta'.*a point further out"):
        found = model.param_cb("beta", alpha_ci=0.2, method="lr")
    assert found == pytest.approx(right, rel=1e-6)


def test_a_far_valley_whose_rate_goes_to_0_with_the_slope():
    # The likelihood's limit is a power law, reached slowly: with the levels
    # held below e^23, where a hazard and its window's used to lose their
    # digits apart, the least deviance far down was 2.14, and the lower end
    # 38.3. It is 0.29853 (at 300 digits) from a fit at 45.80770860, for
    # 0.7083 allowed: the end is 0. (The fit has no maximum, and may stop
    # elsewhere on its way: the likelihood itself is what is compared.)
    data, z, p = _drawn([2043, 77, 48])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAFT.fit(**data)
    region = LinearRegion.of(lr.lr_search(model, reported=False))
    hat = float(np.log(np.ravel(model.qf(p, z))[0]))
    line = region.quantile(p, z, hat)
    least = model.neg_ll() + _least(region, line, -200.0) / 2
    assert least == pytest.approx(45.80770860 + 0.29853 / 2, abs=5e-5)
    found = model.quantile_cb(
        p, z[None], alpha_ci=0.2, bound="lower", method="lr"
    )
    assert np.ravel(found)[0] == 0.0


def test_a_side_that_is_shown_is_kept_where_the_other_is_not(monkeypatch):
    # The upper side is given by the other searches, with their warning
    data, z = _two_covariates(), _two_covariates()["Z"][:1]
    model = sp.WeibullPH.fit(**data)
    straight_side = lr.RegressionLikelihoodRatio._straight_side

    def lower_only(self, query, hold, crit, way, *more):
        found = straight_side(self, query, hold, crit, way, *more)
        return found if way < 0 else None

    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio, "_straight_side", lower_only
    )
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio,
        "_lr_band_rows",
        lambda self, which, *args: (
            np.full(len(which), 0.3),
            np.full(len(which), 1e90),
            [],
            [0],
        ),
    )
    with pytest.warns(RuntimeWarning, match="on qf at p"):
        found = model.quantile_cb(0.1, z, alpha_ci=0.01, method="lr")
    assert np.ravel(found) == pytest.approx([0.281349, 1e90], rel=1e-4)


def _survival(fitter, data, z, t, alpha, bound, on="sf"):
    """The bound on the survival at ``t``, where any warning is an error but
    that the likelihood is higher elsewhere (of several covariates)."""
    model = fitter.fit(**data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        if np.shape(z)[0] > 2:
            warnings.filterwarnings("ignore", "A local maximum: ")
        out = model.cb(
            t, z[None], on=on, alpha_ci=alpha, bound=bound, method="lr"
        )
    return np.squeeze(out)


@pytest.mark.parametrize(
    "fitter, seed, t, alpha, bound, right",
    [
        # Each was short at an end, with no warning: at 0.464, 0.330, 0.823,
        # 0.869, 0.104, 0.452 and 0.259
        (sp.LogNormalPH, 45, 6.86, 0.05, "two-sided", [0.0, 1.0]),
        (sp.LogNormalAFT, 30, 5.39, 0.05, "two-sided", [0.0, 1.0]),
        (sp.LogisticPH, 9, 7.92, 0.2, "two-sided", [0.0, 1.0]),
        (sp.GumbelPH, 21, 4.34, 0.05, "two-sided", [0.0, 1.0]),
        (sp.LogNormalPH, 73, 13.28, 0.01, "two-sided", [0.0, 1.0]),
        (sp.WeibullPO, 82, 10.82, 0.2, "two-sided", [0.3980005, 1.0]),
        (sp.LogNormalPO, 32, 14.94, 0.05, "lower", 0.2515166),
    ],
)
def test_a_survival_reaches_the_other_valley(
    fitter, seed, t, alpha, bound, right
):
    data, z, _ = _drawn([2043, 79, seed])
    found = _survival(fitter, data, z, t, alpha, bound)
    assert found == pytest.approx(right, rel=1e-4)


def test_the_survival_and_the_quantile_bound_the_same_region():
    # At the end of the interval on a quantile the survival there is at an end
    # of its own
    data = _narrow_windows(11006)
    z = data["Z"][0]
    _, end = _quantile(sp.WeibullPH, data, 0.1, z, 0.05, "upper")
    found = _survival(sp.WeibullPH, data, z, end[0], 0.05, "upper")
    assert found == pytest.approx(0.9, rel=1e-6)


def test_the_survival_and_its_log_have_one_band():
    data, z, _ = _drawn([2043, 79, 82])
    asked = (sp.WeibullPO, data, z, 10.82, 0.2, "two-sided")
    low, high = _survival(*asked)
    assert _survival(*asked, on="ff") == pytest.approx([1 - high, 1 - low])
    H = _survival(*asked, on="Hf")
    assert np.exp(-H) == pytest.approx([high, low])
    assert H[1] == pytest.approx(-np.log(low), rel=1e-12)


def test_a_time_has_one_bound_whatever_else_is_asked():
    data = _narrow_windows(11002)
    z, times = data["Z"][0], np.quantile(data["x"], [0.1, 0.3, 0.5, 0.7, 0.9])
    model = sp.WeibullPO.fit(**data)
    band = model.cb(times, z[None], alpha_ci=0.05, method="lr")
    for t, both in zip(times, band):
        alone = _survival(sp.WeibullPO, data, z, t, 0.05, "two-sided")
        assert alone.tolist() == both.tolist()


def test_a_bound_is_not_past_a_gap_that_another_question_showed():
    # The levels up to about -1.3 are rejected (the least deviance is 1.833
    # there, the critical value 1.642), and those past about 0 are not, to no
    # end. The walk that started from what the first question had seen came
    # out in the second range: 0.0 for 0.965338, with no warning
    data = dict(
        x=[5.57, 6.074, 20.392, 5.394, 1.899, 2.27, 8.548, 3.517, 10.125],
        Z=np.c_[[0.03, -0.67, 1.61, 0.06, 0.89, -0.56, -1.01, -0.52, -0.33]],
        tl=[2.621, 2.427, 17.609, 4.267, 1.508, 0.839, 3.409, 2.384, 8.855],
        tr=[9.452, 7.562, 38.919, 7.325, 3.438, 3.718, 8.735, 3.925, 11.419],
    )
    data = {name: np.array(value) for name, value in data.items()}
    model = sp.GumbelPO.fit(**data)
    kinds = dict(alpha_ci=0.1, method="lr")
    first = model.cb(2.737, [[-0.77]], on="sf", bound="upper", **kinds)
    assert first == pytest.approx(1.0)
    after = model.cb(5.853, [[0.89]], on="sf", bound="lower", **kinds)
    alone = _survival(sp.GumbelPO, data, np.array([0.89]), 5.853, 0.1, "lower")
    assert after.tolist() == alone.tolist()
    assert after == pytest.approx(0.965338, rel=1e-6)


def test_a_survival_that_was_right_is_the_same_to_the_last_bit(monkeypatch):
    data = _narrow_windows(11000)
    z, t = data["Z"][0], float(np.median(data["x"]))
    asked = (sp.WeibullPO, data, z, t, 0.2, "two-sided")
    found = _survival(*asked)
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio, "_straight_region", lambda *_: None
    )
    assert found.tolist() == _survival(*asked).tolist()


def test_a_cumulative_hazard_has_no_end_where_the_survival_is_0():
    data, z, _ = _drawn([2043, 80, 84])
    asked = (sp.WeibullPH, data, z, 10.27, 0.05, "two-sided")
    low, high = _survival(*asked)
    H = _survival(*asked, on="Hf")
    assert low == 0 and H[1] == np.inf
    assert H[0] == pytest.approx(-np.log(high), rel=1e-12)


def _held_rate(model, on, t, z):
    """The rate of ``model`` at ``t`` and ``z`` as its region holds it."""
    search = lr.lr_search(model, reported=False)
    region = LinearRegion.of(search)
    time = float(region.f.time(np.array([t]))[0])
    return region.rate(on, time, z - (search.center or 0.0))


@pytest.mark.parametrize("on", ["hf", "df"])
@pytest.mark.parametrize("name", " ".join(_SERVED).split())
def test_a_rate_is_the_models(name, on):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(**_every_kind_of_row())
        z, t = np.array([0.4, 0.3]), 6.5
        its_own = np.log(np.ravel(getattr(model, on)(t, z[None])))
        search = lr.lr_search(model, reported=False)
    region = LinearRegion.of(search)
    if search.center is not None:
        z = z - search.center
    rate = region.rate(on, float(region.f.time(np.array([t]))[0]), z)
    assert rate.hat == pytest.approx(its_own, rel=1e-9, abs=1e-9)
    assert rate.deviance(rate.hat, rate.x_hat[None]) == pytest.approx(
        0, abs=1e-9
    )


_HELD_RATES = [
    (sp.WeibullPH, {}),
    (sp.WeibullAFT, {}),
    # (which moves the levels of an accelerated life with the shape)
    (sp.WeibullAFT, {"coef_0": 0.3}),
    (sp.LogisticPH, {}),
    (sp.LogNormalPO, {}),
    (sp.ExponentialPH, {}),
    (sp.ExponentialPO, {}),
    (sp.LogisticPO, {"sigma": 2.0}),
    (sp.LogNormalPH, {"sigma": 0.8}),
    (sp.LogNormalPO, {"sigma": 0.8}),
]


@pytest.mark.parametrize("fitter, fixed", _HELD_RATES)
@pytest.mark.parametrize("on", ["hf", "df"])
def test_a_rate_is_held_at_a_value(fitter, fixed, on):
    # In each of its coordinates, those of a threshold included
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(**_narrow_windows(11002), fixed=fixed)
        region = LinearRegion.of(lr.lr_search(model, reported=False))
    time = float(region.f.time(np.array([4.0]))[0])
    rate = region.rate(on, time, np.array([0.7]))
    rng = np.random.default_rng(5)
    found = 0
    for held in rate.charts:
        for v in rate.hat + np.array([-6.0, -0.5, -0.01]):
            x = rate.x_hat + rng.normal(size=(20, len(rate.x_hat)))
            s0, L0, lam, g = held.place(v, x)
            # (the level at the time asked for, from where it is placed)
            z = np.array([0.7])
            scale = region.f.scale
            W = scale.back(L0 - g @ z) + np.exp(lam) * (time - s0)
            L = scale.of(W) + g @ z
            some = np.isfinite(L)
            value = rate.value(L[some], lam[some], (g @ z)[some])
            assert value == pytest.approx(v, rel=1e-8)
            found += np.sum(some)
            if not region.sloped:
                assert lam[some] == pytest.approx(region.lam, rel=1e-12)
            if "coef_0" in fixed:
                its_own = g[some, 0] * np.exp(-lam[some])
                assert its_own == pytest.approx(region.beta[0], rel=1e-9)
    assert found >= 40


def test_every_place_at_which_a_function_crosses_0():
    # (x e^-x is highest at 1, where the two places meet)
    v = np.array([1e-9, 0.01, 0.3, 0.3678, np.exp(-1) - 1e-9, 0.4])
    grid = np.tile(np.sinh(np.linspace(-6, 6, 40)), (len(v), 1))
    found = _crossings(lambda x, i: x * np.exp(-x) - v[i], grid, 2)
    for low, both in zip(v[:5], found):
        ends = [
            brentq(lambda x: x * np.exp(-x) - low, *side, xtol=1e-15)
            for side in ((1, 60), (0, 1))
        ]
        assert both == pytest.approx(ends, rel=1e-9)
    assert np.all(np.isnan(found[5]))


@pytest.mark.parametrize(
    "fitter, seed, on, t, alpha, bound, right",
    [
        # Each was short at an end, at 0.0606, 0.0136, 0.1800 and 8e-188, or
        # infinite with no warning
        (
            sp.LogisticPO,
            61,
            "hf",
            12.36,
            0.05,
            "two-sided",
            [0.0508309, 0.443746],
        ),
        (sp.WeibullPO, 99, "df", 12.86, 0.05, "lower", 0.0),
        (sp.WeibullPO, 82, "hf", 10.82, 0.01, "two-sided", [0.0, 0.2150727]),
        (sp.LogNormalPH, 45, "hf", 6.86, 0.2, "two-sided", [0.0, 0.0948378]),
        (sp.ExponentialPH, 8, "df", 3.6, 0.05, "upper", 0.0381496),
    ],
)
def test_a_rate_reaches_the_other_valley(
    fitter, seed, on, t, alpha, bound, right
):
    data, z, _ = _drawn([2043, 79, seed])
    found = _survival(fitter, data, z, t, alpha, bound, on)
    assert found == pytest.approx(right, rel=1e-5)


def test_an_end_is_looked_past_from_every_row():
    # Far out there is a valley for each row that is held at a level. The
    # lowest is of a row that a look does not start from, and it goes on past
    # the end of the one near the estimate: the bound was 0.1224, with no
    # warning. A grid over both coordinates puts the end at 0.130798.
    data, z, _ = _drawn([2043, 81, 5])
    found = _survival(sp.LogisticPO, data, z, 7.32, 0.05, "upper", "hf")
    assert found == pytest.approx(0.130798, rel=1e-5)


def test_a_long_level_valley_is_followed_to_its_end():
    # As the slope goes to 0 the coefficient grows as the square of what it
    # falls by, and the deviance goes on falling by a little: the bound was
    # 0.685069, with no warning. At 0.685867 the deviance is 0.70832630 (of
    # 0.70832630) in 400 digits.
    x = [2.4612, 7.8071, 0.5274, 1.0714, 8.2435, 3.4211, 1.365]
    data = {
        "x": [*x, 0.594, 29.7688, 1.8176, 6.9694, 8.3957, 1.2798],
        "Z": np.c_[[0.0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0]],
        "tl": [1.145, 4.445, 0.376, 0.75, 6.309, 2.137, 0.539]
        + [0.48, 27.192, 1.707, 6.264, 4.106, 1.07],
        "tr": [3.028, 10.639, 1.046, 1.25, 8.92, 6.098, 2.202]
        + [1.08, 57.255, 2.138, 13.678, 11.032, 1.427],
    }
    z = np.zeros(1)
    found = _survival(sp.NormalPO, data, z, 1.331, 0.2, "upper", "hf")
    assert found == pytest.approx(0.685868, rel=2e-6)


def test_a_plateau_does_not_crowd_out_an_ordinary_valley():
    # Its starts, at 5.27, were lower than those of the valley at 2.0887
    x = [6.1748, 10.7345, 10.1955, 4.9402, 5.5226, 10.0043, 12.9351, 13.4521]
    z = [0.241, 0.314, 1.198, 1.076, 0.252, -1.378, -1.721, 0.362, 0.022]
    tl = [4.113, 6.379, 5.493, 2.554, 3.159, 6.488, 4.828, 12.918, 11.007]
    tr = [10.398, 35.395, 40.199, 11.168, 14.884, 22.851, 22.996, 35.699]
    model = sp.LogNormalAFT.fit(
        x=[*x, 12.3165, 3.4819, 32.8037, 16.3325, 11.7785, 4.8495, 6.4636]
        + [7.9476, 12.6544, 12.4726, 11.1681, 7.3621, 5.7875, 16.7417],
        Z=np.c_[
            [*z, 2.808, -2.535, -0.297, -0.418, -0.35, 0.062, 0.253]
            + [0.264, 0.096, -0.639, -0.623, 0.367, -1.667]
        ],
        tl=[*tl, 1.504, 12.334, 7.103, 6.746, 2.849, 4.967, 6.854]
        + [7.516, 3.961, 5.185, 3.633, 3.187, 13.892],
        tr=[*tr, np.inf, 5.231, np.inf, 39.461, 23.863, 5.429, 18.382]
        + [20.051, 37.34, np.inf, 44.175, np.inf, np.inf, 37.541],
        c=[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0],
    )
    search = lr.lr_search(model, reported=False)
    region = LinearRegion.of(search)
    held = region.rate("hf", np.log(3.286), np.array([0.314]) - search.center)
    with np.errstate(all="ignore"):
        found = region.look(held, held.hat - 2.4032, (), True)
    assert found[0].d == pytest.approx(2.08874, abs=1e-5)


# With several covariates a valley is held by as many rows, and there are
# dozens of them: the bounds stopped at 0.584946, 0.980113 and 0.430605, with
# no warning. Within 1e-6 of the ends here the deviance is 1.6423740,
# 1.6423736 (of 1.6423744) and 6.6348920 (of 6.6348966) in 400 digits.
@pytest.mark.parametrize(
    "fitter, i, on, alpha, bound, right",
    [
        (sp.LogisticPO, 8, "sf", 0.2, "two-sided", [0.268314, 0.990141]),
        (sp.LogNormalPO, 33, "hf", 0.01, "two-sided", [0, 0.824276]),
    ],
)
def test_a_valley_that_several_rows_hold(fitter, i, on, alpha, bound, right):
    data, z, t = _many_covariates([2043, 86, i, 5])
    found = _survival(fitter, data, z, t, alpha, bound, on)
    assert np.ravel(found) == pytest.approx(right, rel=5e-6)


_TWO_PEAKS = {
    "x": [
        3.2761,
        0.8647,
        9.0901,
        2.3682,
        27.3298,
        5.2309,
        5.9402,
        6.949,
        12.1022,
        3.5566,
        13.755,
        23.1095,
        20.688,
        12.797,
        23.2529,
        13.9603,
        6.2423,
        3.7382,
        12.8655,
        17.7398,
        13.8042,
        25.2628,
        22.4564,
        13.066,
        33.8807,
    ],
    "Z": np.array(
        [
            [-0.677, -1.117, -0.875, -0.115, -0.022],
            [3.616, -1.298, -0.713, -0.691, -0.628],
            [1.02, 1.238, 1.049, -1.396, -1.175],
            [0.905, -1.2, -1.499, 0.185, 0.719],
            [-1.119, 1.462, 0.267, -0.222, -0.635],
            [-0.915, -1.075, -0.007, 0.329, 1.572],
            [-0.494, -0.965, 0.155, -1.031, 0.012],
            [0.89, 0.183, 0.447, -0.928, -0.025],
            [0.285, 0.333, 0.071, 0.423, -1.787],
            [1.361, -2.114, 0.537, 0.098, 1.115],
            [-0.943, -0.012, 0.7, -0.62, 1.569],
            [0.266, 1.619, -0.626, -0.784, 0.074],
            [-2.974, 0.316, 0.127, -2.117, -0.305],
            [0.736, 0.756, -0.746, -0.851, 1.465],
            [0.507, 1.719, -0.235, -0.17, 0.611],
            [-0.432, 0.193, -0.12, -0.297, 0.211],
            [0.077, -1.19, 1.569, 0.689, 0.183],
            [1.599, -0.592, -1.762, -2.398, -0.129],
            [0.549, 0.857, -0.421, 0.505, -0.928],
            [-0.893, 0.356, 1.458, -1.495, -2.339],
            [-0.266, 0.513, -0.081, 0.412, -1.157],
            [-0.884, 0.911, 0.429, -0.409, -0.299],
            [-0.934, 0.992, -0.41, 0.146, -0.456],
            [-3.197, 0.787, -0.965, -0.191, 2.607],
            [-1.682, 1.533, 0.731, -0.745, -1.013],
        ]
    ),
    "tl": [
        2.634,
        0.82,
        6.055,
        1.516,
        20.821,
        3.984,
        3.946,
        6.286,
        8.091,
        2.989,
        9.144,
        20.165,
        12.497,
        10.246,
        18.651,
        8.623,
        5.274,
        2.58,
        9.699,
        12.836,
        10.796,
        23.873,
        21.034,
        9.726,
        24.048,
    ],
    "tr": np.array(
        [
            3.697,
            np.inf,
            11.657,
            np.inf,
            33.699,
            5.404,
            6.136,
            8.143,
            14.61,
            4.423,
            17.54,
            np.inf,
            22.187,
            np.inf,
            28.317,
            15.337,
            7.294,
            4.656,
            14.242,
            19.068,
            17.261,
            np.inf,
            27.319,
            np.inf,
            35.222,
        ]
    ),
}


def test_a_higher_peak_is_told_of():
    # The fit is of a lower peak of a rough likelihood: the valley followed is
    # lost at every other step, and the bound was 1.066e-05 with no warning. In
    # the region at 1.0 the deviance is 1.5918686 (of 1.6423744), in 60 digits.
    late = np.isinf(_TWO_PEAKS["tr"])
    model = sp.GumbelPO.fit(**_TWO_PEAKS, c=late.astype(int))
    z = _TWO_PEAKS["Z"][11:12]
    with pytest.warns(RuntimeWarning) as told:
        found = model.cb(
            6.036, z, on="ff", alpha_ci=0.1, bound="upper", method="lr"
        )
    told = [str(w.message) for w in told]
    assert any(t.startswith("A local maximum: ") for t in told)
    # (where it is not followed to its end, that is said as well)
    whole = np.ravel(found)[0] > 1 - 1e-6
    assert whole or any("not confirmed" in t for t in told)


def test_the_start_that_is_told_of_fits_better():
    # (of a model that is searched about the covariates' means)
    data, z, t = _many_covariates([2043, 86, 8, 5])
    model = sp.LogisticPO.fit(**data)
    with pytest.warns(RuntimeWarning, match="A local maximum: ") as told:
        model.cb(t, z[None], alpha_ci=0.2, bound="upper", method="lr")
    init = str(told[0].message).split("init=[")[1].split("]")[0]
    again = sp.LogisticPO.fit(**data, init=[float(v) for v in init.split(",")])
    assert again.neg_ll() < model.neg_ll() - 0.05


def test_a_bound_is_the_same_in_any_units():
    # The first covariate in 1/10,000 of its unit, the third in thousands: a
    # look that did not allow for that ended at 0.742450, with no warning
    data, z, t = _many_covariates([2043, 86, 33, 5])
    units = np.array([1e4, 1, 1e-3, 1])
    data["Z"] = data["Z"] * units
    found = _survival(
        sp.LogNormalPO, data, z * units, t, 0.01, "two-sided", "hf"
    )
    assert found == pytest.approx([0, 0.824276], rel=5e-6)


def test_the_starts_are_not_all_on_one_plateau():
    # (a deviance for each point: most of them on a plateau at 0)
    d = np.r_[np.zeros(900), 5.0 + np.arange(100), np.inf, np.nan]
    d = np.random.default_rng(1).permutation(d)
    held = SimpleNamespace(deviance=lambda v, x: d[x.astype(int)[:, 0]].copy())
    points = np.arange(len(d), dtype=float)[:, None]
    some = d[LinearRegion._some(None, held, 0.0, points, 40).astype(int)[:, 0]]
    assert len(some) == len(np.unique(some)) == 40
    assert np.all(np.isfinite(some)) and np.sum(some == 0) == 1
    assert np.max(some) > 80
    every = LinearRegion._some(None, held, 0.0, points, 500)
    assert len(every) == 101


@pytest.mark.parametrize("deviance", [1e234, np.inf])
def test_a_curvature_past_all_bounds_is_not_known(deviance, monkeypatch):
    # The eigenvalues of a matrix with such entries can be ones that are not
    # found: a bound of a fit with five covariates raised a ``LinAlgError``
    eigh = np.linalg.eigh

    def guarded(C):
        assert np.all(np.abs(C) < 1e100)
        return eigh(C)

    def f(x):
        wall = np.where(np.abs(x[:, 2]) > 0.002, deviance, 0.0)
        return np.sum((x - 0.001) ** 2, axis=1) + wall

    monkeypatch.setattr(np.linalg, "eigh", guarded)
    x = np.array([[1.0, 1.0, 0.0, 0.0, 0.0]])
    _, d = _linear_region._descend(f, x, np.eye(5)[None], 60)
    assert d[0] < 1e-5


@pytest.mark.parametrize("name", " ".join(_SERVED).split())
@pytest.mark.parametrize("shape", ["free", "held"])
def test_a_look_at_the_estimates_own_value_sees_it(name, shape):
    # From far below the data to far above them. (Where the place of the time
    # was one at which the rate is only rounding, the look saw nothing, and
    # nothing was said.)
    data, fitter = _every_kind_of_row(), getattr(sp, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(**data)
        if shape == "held" and name[:4] not in ("Expo", "Rayl"):
            key = "beta" if name.startswith(("Weib", "LogL")) else "sigma"
            model = fitter.fit(**data, fixed={key: model.params[1]})
        region = LinearRegion.of(lr.lr_search(model, reported=False))
    z = np.array([0.4, 0.3])
    for t in (0.05, 1.0, 5.0, 20.0, 60.0):
        time = float(region.f.time(np.array([t]))[0])
        for held in (
            region.level(time, z, "ff"),
            region.rate("hf", time, z),
            region.rate("df", time, z),
        ):
            with np.errstate(all="ignore"):
                d = held.deviance(held.hat, held.x_hat[None])
            assert d == pytest.approx(0.0, abs=1e-6)


def _late_entries():
    r = np.random.default_rng(20261225)
    Z = np.round(r.normal(size=(20, 1)), 2)
    x = np.round(10 * r.weibull(5, 20), 3)
    tl = np.round(x * r.uniform(0.3, 0.9, 20), 2)
    return {"x": x, "Z": Z, "tl": tl}, Z.mean(0)


@pytest.mark.parametrize(
    "fitter, fixed, t, right",
    [
        (sp.WeibullPO, {"beta": 5}, 33, 109.87801),
        (sp.GumbelPO, {"sigma": 1.5}, 19.5, 522.51904),
        (sp.NormalPO, {"sigma": 1.5}, 65, 25.218594),
    ],
)
@pytest.mark.parametrize("far", [True, False])
def test_a_rate_at_a_level_far_up(fitter, fixed, t, right, far, monkeypatch):
    # The log of the odds is past 709 there. With no level looked for so far
    # up, the least deviance rises smoothly to the end of those that are, and
    # the bound was 89.2, 392.6 and 25.04, with no warning. The searches' own
    # end is a point of the region that such a look does not see.
    if not far:
        near = _linear_region._PLACES
        near = near[np.abs(near) < 709.0]
        monkeypatch.setattr(_linear_region, "_PLACES", near)
        monkeypatch.setattr(_linear_region, "_FAR_LEVELS", np.zeros(0))
    data, z = _late_entries()
    data["fixed"] = fixed
    found = _survival(fitter, data, z, t, 0.05, "upper", "hf")
    assert found == pytest.approx(right, rel=1e-6)


def test_the_rates_of_a_constant_hazard_are_those_of_its_survival():
    # h = H / t, and f = H e^-H / t, which is highest at H = 1
    data = _narrow_windows(11002)
    z = data["Z"][0]
    for t in (1.0, 5.0, 40.0):
        asked = (sp.ExponentialPH, data, z, t, 0.05, "two-sided")
        H = _survival(*asked, on="Hf")
        assert _survival(*asked, on="hf") * t == pytest.approx(H, rel=1e-6)
        f = H * np.exp(-H) / t
        top = np.exp(-1) / t if H[0] < 1 < H[1] else max(f)
        right = [min(f), top]
        assert _survival(*asked, on="df") == pytest.approx(right, rel=1e-6)


def test_a_look_at_a_rate_that_is_left_warns(monkeypatch):
    # The bound is then the searches' own
    data, z, _ = _drawn([2043, 79, 82])
    monkeypatch.setattr(_linear_region, "_MOST_SPENT", 10**5)
    model = sp.WeibullPO.fit(**data)
    with pytest.warns(RuntimeWarning, match="not confirmed as the region's"):
        found = model.cb(10.82, z[None], on="hf", alpha_ci=0.01, method="lr")
    assert np.ravel(found) == pytest.approx([0.0, 0.180018], rel=1e-5)


def test_a_separate_range_of_a_rate_is_not_past_its_end():
    # The lower end is 0.063281: values from 0 up are in the region too, but
    # not the ones between (the least deviance there is 2.7067, of 2.7055)
    data, z, _ = _drawn([2043, 79, 99])
    asked = (sp.WeibullPO, data, z, 12.86, 0.05, "lower", "hf")
    assert _survival(*asked) == pytest.approx(0.0632811, rel=1e-5)


@pytest.mark.parametrize("on", ["hf", "df"])
def test_nothing_is_said_of_a_rate_that_is_right(on, monkeypatch):
    data = _narrow_windows(11000)
    z, t = data["Z"][0], float(np.median(data["x"]))
    asked = (sp.WeibullPO, data, z, t, 0.2, "two-sided", on)
    found = _survival(*asked)
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio, "_straight_region", lambda *_: None
    )
    assert found.tolist() == _survival(*asked).tolist()


def test_nothing_is_said_of_a_survivals_side_that_is_shown(monkeypatch):
    # The searches are in doubt of both sides, and the look shows the upper
    data = _narrow_windows(11000)
    z, t = data["Z"][:1], float(np.median(data["x"]))
    model = sp.WeibullPO.fit(**data)
    right = np.ravel(model.cb(t, z, alpha_ci=0.2, method="lr"))
    straight_side = lr.RegressionLikelihoodRatio._straight_side

    def upper_only(self, query, hold, crit, way, *more):
        found = straight_side(self, query, hold, crit, way, *more)
        return found if way < 0 else None

    band = lr.RegressionLikelihoodRatio._lr_band_rows
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio, "_straight_side", upper_only
    )
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio,
        "_lr_band_rows",
        lambda self, *args: (*band(self, *args)[:3], [0]),
    )
    model = sp.WeibullPO.fit(**data)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = model.cb(t, z, alpha_ci=0.1, bound="upper", method="lr")
    assert np.ravel(found)[0] == right[1]
    with pytest.warns(RuntimeWarning, match="not confirmed"):
        model.cb(t, z, alpha_ci=0.1, bound="lower", method="lr")


def test_a_search_that_wanders_is_left(monkeypatch):
    # The end is then the region's own, and the same to within 1e-5
    data = _narrow_windows(11002)
    _, found = _quantile(
        sp.WeibullPH, data, 0.1, data["Z"][0], 0.2, "two-sided"
    )
    monkeypatch.setattr(lr, "_PATIENCE", 10)
    _, left = _quantile(
        sp.WeibullPH, data, 0.1, data["Z"][0], 0.2, "two-sided"
    )
    assert left == pytest.approx(found, rel=1e-5)
    assert left.tolist() != found.tolist()


def test_a_separate_range_is_told_of(monkeypatch):
    # The quantile's least deviance rises to 0.56 near 8.3, falls to 0.326 and
    # stays there. At a level that allows 0.5 a search that stepped over the
    # rise is brought back to before it, and the bound says so
    data = _narrow_windows(11014)
    model = sp.WeibullPO.fit(**data)
    search = lr.lr_search(model, reported=False)
    region = LinearRegion.of(search)
    row = np.asarray(model._centred(data["Z"][:1], search.center))[0]
    hat = float(np.log(np.ravel(model.qf(0.1, data["Z"][0]))[0]))
    line = region.quantile(0.1, row, hat)
    monkeypatch.setattr(
        lr.RegressionLikelihoodRatio,
        "_lr_band_rows",
        lambda self, *args: (np.array([np.nan]), np.array([1e4]), [], []),
    )
    alpha = norm.sf(np.sqrt(0.5))
    with pytest.warns(RuntimeWarning, match="on qf at p = .* separate range"):
        found = model.quantile_cb(
            0.1, data["Z"][:1], alpha_ci=alpha, bound="upper", method="lr"
        )
    found = np.ravel(found)[0]
    at, past, beyond = (
        _least(region, line, np.log(q)) for q in (found, 1.001 * found, 1e4)
    )
    assert at == pytest.approx(0.5, rel=1e-5)
    assert past > 0.5 > 0.4 > beyond
    assert np.exp(hat) < found < 8.3
