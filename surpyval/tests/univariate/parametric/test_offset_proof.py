"""An offset whose likelihood has an upper limit, a known offset and a known
hazard ratio: the fits proven to be the maximum (``fitters.offset_proof``,
``fitters.hazard_ratio_proof``)."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric.fitters.hazard_ratio_proof import (
    coordinates_with_ratio,
)
from surpyval.univariate.parametric.fitters.offset_proof import (
    prove_offset,
    seen_from,
)


def _rows(rng, kind):
    """A small random sample as ranges, and its entry times."""
    n = int(rng.integers(3, 14))
    x = rng.weibull(rng.choice([0.8, 1.5, 3.0]), n) * 10 + rng.choice([0, 4])
    if rng.random() < 0.4:
        x = np.round(x) + 1.0
    kinds = rng.random(n)
    low, high = x.copy(), x.copy()
    if kind == "any":
        high[(kinds > 0.5) & (kinds < 0.65)] = np.inf
        low[(kinds >= 0.65) & (kinds < 0.8)] = -np.inf
        high[kinds >= 0.8] += 2.0
    else:
        high[kinds > 0.7] = np.inf
    entry = np.full(n, -np.inf)
    if kind == "late":
        entry = np.where(rng.random(n) < 0.5, x - rng.exponential(5, n), entry)
        entry = np.where(entry < x, entry, -np.inf)
    return low, high, entry


def _log_likelihood(law, low, high, entry, gamma, ratio=1.0):
    """The log-likelihood, from scipy's ``law``."""
    exact = low == high
    with np.errstate(all="ignore"):
        at_low = ratio * law.logsf(low - gamma)
        at_high = ratio * law.logsf(high - gamma)
        failed = np.log(ratio) + law.logpdf(low - gamma)
        failed = failed + (ratio - 1.0) * law.logsf(low - gamma)
        between = at_low + np.log(-np.expm1(np.minimum(at_high - at_low, 0)))
        rows = np.where(exact, failed, between)
        rows = np.where(np.isinf(high), at_low, rows)
        total = float(np.sum(rows - ratio * law.logsf(entry - gamma)))
    return total if np.isfinite(total) else -np.inf


def _fit(dist, low, high, entry, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        late = entry if np.any(np.isfinite(entry)) else None
        return dist.fit(xl=low, xr=high, tl=late, **options)


@pytest.mark.parametrize("kind", ["running", "any", "late"])
@pytest.mark.parametrize("name", ["Exponential", "Rayleigh"])
def test_no_search_is_above_a_proven_offset_fit(name, kind):
    rng = np.random.default_rng(20261226)
    of = {
        "Exponential": lambda s: stats.expon(scale=s),
        "Rayleigh": lambda s: stats.rayleigh(scale=s),
    }[name]
    proven = 0
    for _ in range(25):
        rows = _rows(rng, kind)
        try:
            model = _fit(getattr(surv, name), *rows, offset=True)
        except ValueError:
            continue
        if model.maximum != "verified":
            continue
        proven += 1
        param = float(model.params[0])
        scale = 1.0 / param if name == "Exponential" else param
        fitted = _log_likelihood(of(scale), *rows, model.gamma)
        assert fitted == pytest.approx(-model._neg_ll, abs=1e-7)
        # (the latest that an offset can be)
        low, high, _ = rows
        last = min(high)

        def neg_ll(u):
            gamma = last - np.exp(np.clip(u[0], -40, 40))
            law = of(np.exp(np.clip(u[1], -30, 30)))
            return -_log_likelihood(law, *rows, gamma)

        for start in ([-3.0, 0.0], [1.0, 1.0]):
            found = minimize(
                neg_ll,
                np.array(start) + [0.0, np.log(scale)],
                method="Nelder-Mead",
                options={"xatol": 1e-7, "fatol": 1e-10},
            )
            assert -found.fun <= fitted + model.maximum_gap + 1e-9
    # (late entry is open for the Rayleigh)
    assert proven >= (0 if (name, kind) == ("Rayleigh", "late") else 20)


@pytest.mark.parametrize("name", ["Exponential", "Gompertz"])
def test_the_best_offset_is_the_first_failure(name):
    x = np.array([0.0, 1.5, 2.0, 7.0, 9.0])
    for first in (0.0, 3.0, -4.0):
        model = getattr(surv, name).fit(
            x + first, c=[0, 0, 1, 0, 1], offset=True
        )
        assert model.maximum == "verified"
        assert model.maximum_gap <= 1e-6
        assert model.gamma == first


def test_an_offset_at_a_kink():
    """Between two failures the likelihood bends sharply where an interval
    opens, and can be highest there."""
    rows = [[3, 9], [2, 4], [5, 9], [3, 8]]
    data = surv.SurpyvalData(rows, c=[2] * 4)
    gamma, params, gap = prove_offset(surv.Exponential, data, 2.9, [0.3])
    assert gamma == 3.0 and gap <= 1e-6
    model = surv.Exponential.fit(rows, c=[2] * 4, offset=True)
    assert model.maximum == "verified" and model.gamma == 3.0
    np.testing.assert_allclose(model.params, params, rtol=1e-3)


def test_no_proof_away_from_the_maximum():
    data = surv.SurpyvalData([3, 4, 8, [2, 5]], c=[0, 0, 0, 2])
    # (from anywhere it is taken to the same place, or nothing is said)
    found = [
        prove_offset(surv.Exponential, data, gamma, [rate])
        for gamma in (-5.0, 1.9, 2.5, 3.0)
        for rate in (0.05, 0.5)
    ]
    places = {round(one[0], 6) for one in found if one is not None}
    assert len(places) == 1


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "LogLogistic", "Gamma"]
)
@pytest.mark.parametrize("share", [False, True])
def test_a_known_offset_is_a_shift(name, share):
    rng = np.random.default_rng(7)
    x = np.round(rng.weibull(2.0, 40) * 10 + 3, 2)
    c = np.zeros(40, dtype=int)
    if share or name != "Gamma":
        c = (rng.random(40) < 0.4).astype(int)
    dist = getattr(surv, name)
    held = dist.fit(x, c=c, offset=True, lfp=share, fixed={"gamma": 1.5})
    plain = dist.fit(x - 1.5, c=c, lfp=share)
    assert plain.maximum == held.maximum == "verified"
    assert held.maximum_gap <= 1e-6
    np.testing.assert_allclose(held.params, plain.params, rtol=1e-4)


def test_seen_from_an_offset():
    data = surv.SurpyvalData(
        [2, 5, 8, 9], c=[1, 0, 1, 0], w=[1, 2, 3, 4], tl=[0, 1, 4, 0]
    )
    seen = seen_from(data, 3.0)
    assert seen.x.tolist() == [2, 5, 6] and seen.x_r.tolist() == [5]
    # The weights are scaled as those of all the data
    for sigma in (3.0, 8.0):
        whole = surv.Rayleigh._neg_ll_func(data, sigma, 3.0, 0.0, 1.0)
        assert surv.Rayleigh._neg_ll_func(
            seen, sigma, 0.0, 0.0, 1.0
        ) == pytest.approx(whole, rel=1e-12)
    assert seen_from(data, 5.5) is None
    assert data.x.tolist() == [2, 5, 8, 9]


_LAWS = {
    "Weibull": lambda a, b: stats.weibull_min(b, scale=a),
    "LogNormal": lambda a, b: stats.lognorm(b, scale=np.exp(a)),
    "LogLogistic": lambda a, b: stats.fisk(b, scale=a),
    "Normal": stats.norm,
    "Logistic": stats.logistic,
    "Gumbel": stats.gumbel_l,
    "GumbelLEV": stats.gumbel_r,
    "BirnbaumSaunders": lambda a, b: stats.fatiguelife(a, scale=b),
}


@pytest.mark.parametrize("ratio", [0.2, 0.7, 4.0])
@pytest.mark.parametrize("name", sorted(_LAWS))
def test_a_known_hazard_ratio_is_proven(name, ratio):
    rng = np.random.default_rng(11)
    positive = name in ("Weibull", "LogLogistic", "BirnbaumSaunders")
    for _ in range(3):
        low, high, entry = _rows(rng, "any")
        try:
            model = _fit(getattr(surv, name), low, high, entry, hr=ratio)
        except ValueError:
            continue
        assert model.maximum == "verified", (low, high)
        rows = (low, high, entry)
        law = _LAWS[name](*model.params)
        fitted = _log_likelihood(law, *rows, 0.0, ratio)
        assert fitted == pytest.approx(-model._neg_ll, abs=1e-6)
        at = np.array(model.params, dtype=float)
        size = float(at[1]) if not positive else 1.0

        def neg_ll(u):
            first = at[0] * np.exp(u[0]) if positive else at[0] + u[0] * size
            law = _LAWS[name](first, at[1] * np.exp(u[1]))
            return -_log_likelihood(law, *rows, 0.0, ratio)

        for start in rng.normal(size=(2, 2)):
            found = minimize(neg_ll, start, method="Nelder-Mead")
            assert -found.fun <= fitted + model.maximum_gap + 1e-8


@pytest.mark.parametrize("ratio", [0.2, 0.7, 4.0])
@pytest.mark.parametrize("name", sorted(_LAWS))
def test_a_ratio_leaves_the_likelihood_concave(name, ratio):
    """Along random lines of the coordinates, no middle is below the mean of
    the ends."""
    rng = np.random.default_rng(5)
    low = [1, 2, 4, 3, -np.inf, 2]
    high = [1, 2, 4, np.inf, 5, 6]
    data = surv.SurpyvalData(xl=low, xr=high)
    dist = getattr(surv, name)
    known = coordinates_with_ratio(dist, data, {}, ratio)

    def value(t):
        params = known.back(t)
        return -float(
            dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0, hr=ratio)
        )

    for _ in range(200):
        ends = rng.normal(size=(2, 2)) * 2.0
        ends[:, 1] = np.exp(ends[:, 1])
        if name == "BirnbaumSaunders":
            ends[:, 0] = np.exp(ends[:, 0])
        both = 0.5 * (value(ends[0]) + value(ends[1]))
        middle = value(ends.mean(axis=0))
        if np.isfinite(both):
            assert middle >= both - 1e-9 * max(1.0, abs(both))


def test_a_ratio_that_is_not_known_to_leave_it_so():
    complete = surv.SurpyvalData([3, 4, 6.0])
    late = surv.SurpyvalData([3, 4, 6.0], tl=[1, 2, 2])
    for dist in (surv.Gamma, surv.Beta, surv.Poisson):
        data = surv.SurpyvalData([0.3, 0.6]) if dist is surv.Beta else complete
        assert coordinates_with_ratio(dist, data, {}, 2.0) is None
    assert coordinates_with_ratio(surv.Normal, late, {}, 1.0) is not None
    assert coordinates_with_ratio(surv.Normal, late, {}, 2.0) is None
    wald = surv.InverseGaussian
    assert coordinates_with_ratio(wald, complete, {}, 2.0) is not None
    assert coordinates_with_ratio(wald, complete, {}, 0.5) is None
