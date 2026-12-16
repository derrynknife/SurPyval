"""The case bootstrap of fits with sampling weights ``w``
(``method="bootstrap"``); the conformance suite checks every weighted
fitter's bounds for finiteness and the weight scale, and the calibration
study their coverage."""

import functools

import numpy as np
import pytest
from numpy.testing import assert_allclose

import surpyval as sp
from surpyval.tests._helpers import quietly, weighted_reference_data
from surpyval.utils.weights import WeightedRefusal

BOOT = {"method": "bootstrap", "n_boot": 30, "random_state": 4}


@pytest.fixture(scope="module")
def data():
    return weighted_reference_data()


def test_resamples_the_units_with_their_weights(data):
    """The bound is the refits' percentiles over resamples of the units,
    each with its weight: drawn here by hand with the same generator, the
    refits' alphas span the bound."""
    x, c, w = data["x"], data["c"], data["w"]
    model = sp.Weibull.fit(x, c, w=w)
    lo, hi = model.param_cb("alpha", **BOOT)
    rng = np.random.default_rng(4)
    alphas = []
    for _ in range(30):
        k = rng.integers(0, x.size, size=x.size)
        alphas.append(quietly(sp.Weibull.fit, x[k], c[k], w=w[k]).params[0])
    alphas = np.sort(alphas)
    assert alphas[0] <= lo < hi <= alphas[-1]
    # Not the unweighted bootstrap's
    plain = sp.Weibull.fit(x, c).param_cb("alpha", **BOOT)
    assert not np.allclose(plain, [lo, hi])


def test_same_seed_same_bounds_and_kept(data):
    model = sp.Weibull.fit(data["x"], data["c"], w=data["w"])
    first = model.cb([2.0, 5.0], **BOOT)
    assert_allclose(model.cb([2.0, 5.0], **BOOT), first, rtol=0, atol=0)
    assert np.all(first[:, 0] <= model.sf([2.0, 5.0]))
    assert np.all(model.sf([2.0, 5.0]) <= first[:, 1])


def test_interval_censored_weighted_data_are_resampled(data):
    """Nothing is simulated, so interval censoring is resampled as it is,
    with weights or without (#1630)."""
    x, c, w = data["x"], data["c"], data["w"]
    xi = np.column_stack([np.where(c == 0, 0.8 * x, x), x])
    ci = np.where(c == 0, 2, 1)
    model = sp.Weibull.fit(xi, ci, w=w)
    b = quietly(model.param_cb, "beta", **BOOT)
    assert np.isfinite(b).all() and b[0] < model.params[1] < b[1]
    plain = sp.Weibull.fit(xi, ci)
    b = quietly(plain.param_cb, "beta", **BOOT)
    assert np.isfinite(b).all() and b[0] < plain.params[1] < b[1]


def test_regression_case_bootstrap(data):
    x, c, w, Z = data["x"], data["c"], data["w"], data["Z"]
    model = quietly(sp.WeibullAFT.fit, x, Z, c=c, w=w)
    lo, hi = quietly(model.param_cb, model.parameter_names[-1], **BOOT)
    assert lo < model.params[-1] < hi
    with pytest.raises(WeightedRefusal, match="likelihood-ratio"):
        model.param_cb(model.parameter_names[-1], method="lr")


def test_likelihood_ratio_still_refused(data):
    model = sp.Weibull.fit(data["x"], data["c"], w=data["w"])
    with pytest.raises(WeightedRefusal, match="Wald"):
        model.cb([2.0], method="lr")


def test_limited_failure_with_weights_takes_both_bootstraps(data):
    # The case bootstrap and its jackknife draw the weighted units as
    # they draw any (#1630); the BCa refusal of a weighted lfp fit goes.
    x, c, w = data["x"], data["c"], data["w"]
    model = quietly(sp.Weibull.fit, x, c, w=w, lfp=True)
    for method in ("bootstrap", "bca"):
        kw = {**BOOT, "method": method}
        lo, hi = quietly(model.param_cb, "lfp_p", **kw)
        assert lo <= model.lfp_p <= hi
        assert np.isfinite(quietly(model.cb, [2.0], **kw)).all()


def _grouped(data):
    """``data`` recorded to whole time units and grouped: rows with
    counts ``n``, each row one weight."""
    x, c, w = np.ceil(data["x"]), data["c"], data["w"]
    w = np.round(w, 1)
    rows, counts = np.unique(
        np.column_stack([x, c, w]), axis=0, return_counts=True
    )
    return rows[:, 0], rows[:, 1].astype(int), counts, rows[:, 2]


def test_grouped_rows_are_resampled_unit_by_unit(data, monkeypatch):
    """Drawing the units with replacement draws each row a multinomial
    number of times; the refits get the rows with those counts, each with
    its weight, summing to the units."""
    from surpyval.univariate.parametric import _bootstrap as boot

    x, c, n, w = _grouped(data)
    model = sp.Weibull.fit(x, c, n, w=w)
    rs = boot.resampling(model)
    assert_allclose(rs.counts, model.data["n"])
    rng = np.random.default_rng(0)
    counts = np.array([rs.draw(rng).counts for _ in range(4000)])
    assert np.all(counts.sum(axis=1) == n.sum())
    # each row is drawn n_i / N of the time: its mean count is its n
    assert_allclose(counts.mean(axis=0), model.data["n"], rtol=0.1, atol=0.5)
    # and each refit gets the drawn rows, each with its own weight (scaled
    # to sum to the units, as the fit uses them)
    seen = []
    fit = model.dist.fit

    @functools.wraps(fit)
    def recorded(*args, **kwargs):
        seen.append(kwargs)
        return fit(*args, **kwargs)

    monkeypatch.setattr(model.dist, "fit", recorded)
    quietly(model.param_cb, "beta", **BOOT)
    n_data, w_data = np.asarray(model.data["n"]), np.asarray(model.data["w"])
    scaled = w_data * n_data.sum() / np.sum(n_data * w_data)
    assert seen
    for kwargs in seen:
        assert kwargs["w"].size == kwargs["n"].size
        assert np.all(np.isclose(kwargs["w"][:, None], scaled).any(axis=1))


def test_grouped_and_expanded_bounds_agree_in_distribution(data):
    """The grouped data's bootstrap is the expanded data's in
    distribution, not draw for draw: over seeds the bounds' spread
    matches (the regressions keep expanded rows as given, so the
    expanded fit draws unit by unit)."""
    x, c, n, w = _grouped(data)
    Z = (x > np.median(x)).astype(float)[:, None]
    grouped = quietly(sp.WeibullAFT.fit, x, Z, c=c, n=n, w=w)
    expanded = quietly(
        sp.WeibullAFT.fit,
        np.repeat(x, n),
        np.repeat(Z, n, axis=0),
        c=np.repeat(c, n),
        w=np.repeat(w, n),
    )
    assert_allclose(grouped.params, expanded.params, rtol=1e-6)
    name = grouped.parameter_names[-1]
    kw = {"method": "bootstrap", "n_boot": 40}
    g = np.array(
        [
            quietly(grouped.param_cb, name, random_state=s, **kw)
            for s in range(8)
        ]
    )
    e = np.array(
        [
            quietly(expanded.param_cb, name, random_state=s, **kw)
            for s in range(8)
        ]
    )
    assert not np.allclose(g, e)
    # the means over 8 seeds agree within three standard errors
    se = np.sqrt((g.var(axis=0, ddof=1) + e.var(axis=0, ddof=1)) / 8)
    assert np.all(np.abs(g.mean(axis=0) - e.mean(axis=0)) < 3 * se)
