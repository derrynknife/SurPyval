"""The warning of a mixture whose likelihood has a highest point but is
nearly level along some direction through it
(``MixtureModel._warn_if_barely_determined``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp


def _narrow_among_inspections():
    """300 units of two Gumbels, left-truncated and inspected every 2: one
    of scale 0.05 at 21, far narrower than the inspections, one of scale 6
    at 35. Seed 1311, whose fit has a highest point (1309 and 1310, tried
    with it, end at a wider component and at a level one)."""
    seed, n = 1311, 300
    rng = np.random.default_rng(seed)
    first = rng.uniform(size=3 * n) < 0.4
    x = np.where(
        first,
        sp.Gumbel.random(3 * n, 21.0, 0.05, random_state=seed + 1),
        sp.Gumbel.random(3 * n, 35.0, 6.0, random_state=seed + 2),
    )
    tl = rng.uniform(5, 18, 3 * n)
    seen = x > tl
    x, tl = x[seen][:n], tl[seen][:n]
    low = 2 * np.floor(x / 2)
    return np.maximum(low, tl), low + 2, tl


def _gumbel_mixture_log_likelihood(low, high, tl, w, params):
    """Written out here: ``S(t) = exp(-exp((t - mu) / sigma))``."""

    def sf(t):
        with np.errstate(over="ignore"):
            each = [np.exp(-np.exp((t - mu) / sd)) for mu, sd in params]
        return w[0] * each[0] + w[1] * each[1]

    return float(np.sum(np.log((sf(low) - sf(high)) / sf(tl))))


def test_a_component_the_data_barely_determine_is_said():
    low, high, tl = _narrow_among_inspections()
    x, c = np.c_[low, high], np.full(low.size, 2)
    with pytest.warns(UserWarning, match="barely determine") as said:
        model = sp.MixtureModel.fit(x=x, c=c, tl=tl, dist=sp.Gumbel, m=2)
    (text,) = [str(w.message) for w in said]
    i = int(np.argmin(np.asarray(model.params)[:, 1]))
    assert "mu (" in text and "sigma (" in text and f"component {i}" in text
    # What it says is so, by the likelihood written out here: with a scale
    # an eighth of the fitted one and the location moved, the data are
    # almost as likely, against a standard error 500 times the scale.
    params = np.array(model.params, dtype=float)
    best = _gumbel_mixture_log_likelihood(low, high, tl, model.w, params)
    np.testing.assert_allclose(best, model.log_likelihood, rtol=1e-9)
    others = []
    for mu in np.linspace(20.01, 21.99, 400):
        params[i] = mu, 0.01
        others.append(
            _gumbel_mixture_log_likelihood(low, high, tl, model.w, params)
        )
    assert 0 < best - max(others) < 0.05
    sd = model.standard_errors()[2 * i + 1]
    assert sd > 100 * np.asarray(model.params)[i, 1]


def _two_normals(unit=1.0):
    rng = np.random.default_rng(8)
    x = np.r_[rng.normal(20, 3, 80), rng.normal(40, 6, 120)]
    return sp.MixtureModel.fit(x=unit * x, dist=sp.Normal, m=2)


def test_an_ordinary_mixture_says_nothing_whatever_its_unit():
    """The curvatures' ratio does not move with the unit of time (a
    location's own would, by its square). (Not in millionths of the unit,
    where the EM's own check of its answer fails, warning or not.)"""
    ratios = []
    for unit in (1.0, 1e-3, 1e6):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            values, _ = _two_normals(unit)._curvatures()
        ratios.append(values[0] / values[-1])
    assert ratios[0] > 1e-3
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-3)
