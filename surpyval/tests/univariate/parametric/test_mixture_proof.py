"""Mixtures of one-parameter families proven to be the most likely of all
(``_mixture_proof``)."""

import json
import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric import _mixture_proof as proof
from surpyval.univariate.parametric._mixture_proof import (
    mixing_gains,
    prove_mixture,
)

_LAWS = {
    "Exponential": lambda r: stats.expon(scale=1.0 / r),
    "Rayleigh": lambda s: stats.rayleigh(scale=s),
    "Geometric": stats.geom,
    "Poisson": stats.poisson,
}
_TWO = {
    "Exponential": (1.0, 0.05),
    "Rayleigh": (1.0, 9.0),
    "Geometric": (0.5, 0.04),
    "Poisson": (2.0, 15.0),
}


def _sample(name, rng, censored):
    n = int(rng.integers(12, 60))
    first = rng.random(n) < rng.uniform(0.3, 0.7)
    draws = [
        _LAWS[name](p).rvs(n, random_state=rng).astype(float)
        for p in _TWO[name]
    ]
    x, c = np.where(first, *draws), np.zeros(n, dtype=int)
    if censored:
        u = rng.random(n)
        c[u < 0.15], c[u > 0.9] = 1, -1
    return surv.SurpyvalData(x, c=c)


def _rows(name, data, params):
    """The likelihood of each kind of row under each member."""
    law = _LAWS[name](np.atleast_1d(params)[:, None])
    of = law.pmf if name in ("Geometric", "Poisson") else law.pdf
    return np.hstack(
        [of(data.x_o), law.sf(data.x_r), law.cdf(data.x_l)]
    ), np.concatenate([data.n_o, data.n_r, data.n_l])


def _log_likelihood(name, data, w, params):
    rows, n = _rows(name, data, params)
    return float(np.log(w @ rows) @ n)


CASES = [
    (name, censored)
    for name in _LAWS
    for censored in (False, True)
    if not (name == "Poisson" and censored)
]


@pytest.mark.parametrize("name, censored", CASES)
def test_no_mixture_of_three_is_above_a_proven_one(name, censored):
    rng = np.random.default_rng(12)
    dist, proven = getattr(surv, name), 0
    into = {
        "Exponential": np.exp,
        "Rayleigh": np.exp,
        "Poisson": np.exp,
        "Geometric": lambda u: 1.0 / (1.0 + np.exp(-u)),
    }[name]
    for _ in range(150):
        data = _sample(name, rng, censored)
        found = prove_mixture(dist, data, [0.5, 0.5], _TWO[name])
        if found is None:
            continue
        proven += 1
        best = _log_likelihood(name, data, found.w, found.params)
        if proven > 6:
            continue

        def neg_ll(v):
            w = np.exp(v[:3] - np.logaddexp.reduce(v[:3]))
            value = -_log_likelihood(name, data, w, into(v[3:]))
            # (far out, where the test's own laws overflow)
            return value if np.isfinite(value) else 1e10

        for start in rng.normal(size=(2, 6)):
            start[3:] = 1.5 * start[3:] - (1.0 if name == "Geometric" else 0)
            with np.errstate(all="ignore"):
                other = minimize(neg_ll, start, method="BFGS")
            assert -other.fun <= best + found.short_by + 1e-9
    assert proven >= 6


@pytest.mark.parametrize("name, censored", CASES)
def test_d_is_bounded_on_cells(name, censored):
    rng = np.random.default_rng(3)
    data = _sample(name, rng, censored)
    rows = proof._rows_of(getattr(surv, name), data)
    params = np.array(_TWO[name], dtype=float)
    terms = proof._terms_of(rows, np.array([0.4, 0.6]), params)
    # (from the family's own likelihood)
    at = np.linspace(-4.0, 2.0, 25)
    likes, n = _rows(name, data, rows.to(at))
    fitted = np.array([0.4, 0.6]) @ _rows(name, data, _TWO[name])[0]
    np.testing.assert_allclose(
        terms.at(at)[0].mid,
        (likes / fitted) @ n - n.sum(),
        rtol=1e-8,
        atol=1e-8,
    )
    step = 1e-4
    ahead, here, behind = (
        [v.mid for v in terms.at(at + s)] for s in (step, 0.0, -step)
    )
    np.testing.assert_allclose(
        here[1], (ahead[0] - behind[0]) / (2 * step), rtol=1e-4, atol=1e-4
    )
    bent = (ahead[1] - behind[1]) / (2 * step)
    for half in (1e-3, 0.1, 0.5):
        most = terms.bend(at - half, at + half)
        assert np.all(bent <= most + 1e-4 * (1.0 + np.abs(bent)))


def test_a_fit_says_that_it_is_proven():
    x = [1, 1.2, 1.9, 2.5, 3, 40, 55, 90, 160]
    model = surv.MixtureModel(surv.Exponential, 2).fit(x)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    data = surv.SurpyvalData(x)
    assert model.log_likelihood == pytest.approx(
        _log_likelihood("Exponential", data, model.w, model.params[:, 0])
    )
    again = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap
    # A Weibull's can shrink onto a failure
    model = surv.MixtureModel(surv.Weibull, 2).fit(x)
    assert model.maximum == "local maximum" and model.maximum_gap is None


def test_data_that_no_mixture_fits_better():
    even = surv.SurpyvalData(np.linspace(8.0, 12.0, 20))
    one = surv.Exponential.fit(even)
    assert mixing_gains(surv.Exponential, even, one.params[0]) is False
    assert prove_mixture(surv.Exponential, even, [0.5, 0.5], [0.1, 0.2]) is (
        None
    )
    spread = surv.SurpyvalData([0.1, 0.2, 0.2, 10, 40])
    one = surv.Exponential.fit(spread)
    assert mixing_gains(surv.Exponential, spread, one.params[0]) is True


def test_what_is_not_covered():
    late = surv.SurpyvalData([2.0, 3, 4, 9], tl=[1, 0, 0, 1])
    data = surv.SurpyvalData([2.0, 3, 4, 9])
    args = ([0.5, 0.5], [1.0, 0.1])
    assert prove_mixture(surv.Exponential, late, *args) is None
    assert prove_mixture(surv.Weibull, data, *args) is None
    assert mixing_gains(surv.Weibull, data, 1.0) is None
    assert prove_mixture(surv.Exponential, data, [1.0, 0.0], args[1]) is None


# -- a part at an end of the parameter's range --------------------------------


#: Ages, codes, the family, and a part near the end that the best law has
ENDS = [
    (
        [1, 2, 3, 4, 5, 6] + [100] * 10,
        [0] * 6 + [1] * 10,
        "Exponential",
        1e-13,
    ),
    ([1, 2, 3, 4, 5, 6] + [100] * 10, [0] * 6 + [1] * 10, "Rayleigh", 1e9),
    ([1, 2, 3, 4, 5, 6] + [100] * 10, [0] * 6 + [1] * 10, "Geometric", 1e-13),
    ([1] * 4 + [20, 30, 40, 50], [-1] * 4 + [0] * 4, "Exponential", 1e2),
    ([1] * 10 + [11, 20, 25, 30, 40], [0] * 15, "Geometric", 1 - 1e-13),
    ([0] * 10 + [4, 5, 6, 7, 8, 9], [0] * 16, "Poisson", 1e-13),
]


@pytest.mark.parametrize("x, c, name, end", ENDS)
def test_nothing_is_proven_next_to_an_end(x, c, name, end):
    """The best law has a share that never fails, or fails at once: no
    mixture reaches it, however near the fit."""
    dist = getattr(surv, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.MixtureModel.fit(x, c=c, dist=dist, m=2)
    assert model.maximum != "verified" and model.maximum_gap is None
    # Nor for the point next to it that has the other part's best
    data = surv.SurpyvalData(x, c, group_and_sort=False)

    def neg_ll(t):
        params = np.array([[start * np.exp(t[0])], [end]])
        w = 1 / (1 + np.exp(t[1]))
        return float(model.neg_ll_of(np.array([w, 1 - w]), params))

    at = np.asarray(model.params, dtype=float).ravel()
    start = float(at[np.argmax(np.abs(np.log(at / end)))])
    with np.errstate(all="ignore"):
        best = minimize(neg_ll, [0.0, 0.0], method="Nelder-Mead").x
    w = 1 / (1 + np.exp(best[1]))
    params = [start * np.exp(best[0]), end]
    assert prove_mixture(dist, data, [w, 1 - w], params) is None


def test_a_share_that_never_fails_is_named():
    x, c = ENDS[0][:2]
    with pytest.warns(UserWarning, match="lfp=True"):
        model = surv.MixtureModel.fit(x, c=c, dist=surv.Exponential, m=2)
    assert model.maximum == "no finite maximum"


def test_units_still_running_leave_a_proof():
    """Where the failures go on for as long as the units still running."""
    proven = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        t = np.where(rng.random(80) < 0.5, 1.0, 40.0)
        t = t * rng.exponential(size=80)
        x, c = np.minimum(t, 90.0), (t > 90).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = surv.MixtureModel.fit(x, c=c, dist=surv.Exponential, m=2)
        if model.maximum != "verified" or not c.any():
            continue
        proven += 1
        # The likelihood falls well before a rate of 0
        most = float(np.max(model.params))
        for rate in (1e-4, 1e-6, 1e-9):
            params = np.array([[most], [rate]])
            best = min(
                float(model.neg_ll_of(np.array([v, 1 - v]), params))
                for v in np.linspace(0.02, 0.98, 49)
            )
            assert best > model.neg_ll()
    assert proven


def _exact_gain(x, w, rates, u):
    """``D`` at the log rate ``u`` for Poisson counts, in 60 digits."""
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(60):
        rates = [mpmath.mpf(float(r)) for r in rates]
        w = [mpmath.mpf(float(v)) for v in w]
        r = mpmath.exp(mpmath.mpf(float(u)))
        total = mpmath.mpf(-len(x))
        for k in x:
            log = [k * mpmath.log(v) - v for v in rates]
            top = max(log)
            fit = sum(a * mpmath.exp(b - top) for a, b in zip(w, log))
            total += (
                mpmath.exp(k * mpmath.log(r) - r - top) * mpmath.fsum(w) / fit
            )
        return total


@pytest.mark.parametrize("size", [10, 1e4, 1e6, 1e9])
def test_the_ranges_hold_the_exact_numbers(size):
    """However large the counts: at 1e6 some 9 digits of a likelihood are
    left."""
    z = np.array([-1.2, 0.3, 1.1, -0.8, 0.1, 0.9])
    mean = np.repeat([size, size + 3 * np.sqrt(size)], 3)
    x = (mean + z * np.sqrt(mean)).round()
    data = surv.SurpyvalData(x, group_and_sort=False)
    rows = proof._rows_of(surv.Poisson, data)
    w, rates = np.array([0.4, 0.6]), mean[[0, 3]]
    terms = proof._terms_of(rows, w, rates)
    u = np.log(np.r_[rates, rates * (1 + 0.3 / np.sqrt(size))])
    value, slope = terms.at(u)
    for i, v in enumerate(u):
        exact = _exact_gain(x, w, rates, v)
        assert value.lo[i] <= exact <= value.hi[i]
        ahead = v + 1e-7 / np.sqrt(size)
        rise = _exact_gain(x, w, rates, ahead) - exact
        by_step = float(rise / (ahead - v))
        near = 1e-3 * (1.0 + abs(by_step))
        assert slope.lo[i] - near <= by_step <= slope.hi[i] + near
    # (and are no wider than the counts make them)
    width = np.max(value.hi - value.lo)
    assert width < 1e-12 * size * (1 + np.log(size))
