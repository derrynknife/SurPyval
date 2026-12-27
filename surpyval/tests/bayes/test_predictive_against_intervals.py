"""What a credible interval of ``sf`` holds, for the Bayesian
zero-inflated, Royston-Parmar and frailty fits on their conformance
fixtures.

A Bayesian fit's ``sf`` is the posterior predictive, the *mean* of the
draws' survival; a credible interval's ends are *quantiles* of it. Where
the draws' survival is very skewed (far in the tail, or before the data
for a spline), the mean is outside a one-sided 80% bound, so the
conformance property that every bound holds the estimate
(``test_bounds_contain_the_estimate``) does not hold for these three
cases:

- ``WeibullZeroInflated[bayes]``, at the last query time: the
  predictive ``sf`` is 5.50e-5 against a one-sided upper 80% bound of
  2.65e-5;
- ``RoystonParmar[bayes]``, at t = 0.5, before the first failure
  (2.41): the predictive ``sf`` of the fit's draws is 0.99615
  against a one-sided lower 80% bound of 0.99652. The exact posterior,
  integrated on a grid here with a likelihood of its own
  (``_exact_spline``), has 0.99620 and 0.99656, and a standard deviation
  of the log cumulative hazard of 3.05: the fit's are within the
  simulation error of its draws;
- ``WeibullFrailty[bayes]``, at the last query time: the predictive
  ``sf`` is 0.00578 against a one-sided upper 80% bound of 0.00501.

What that property stands for is checked here instead, at every query
time of each fixture: each one-sided 80% and 90% bound and each
two-sided interval holds the posterior *median* of ``sf``, and the
two-sided 80% interval holds the predictive mean (it does at every
query time of the three fixtures).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval.tests.conformance.registry import CASES

NAMES = (
    "WeibullZeroInflated[bayes]",
    "RoystonParmar[bayes]",
    "WeibullFrailty[bayes]",
)


@pytest.fixture(scope="module", params=NAMES)
def fitted(request):
    case = {c.name: c for c in CASES}[request.param]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
    x = np.asarray(case.x, dtype=float)
    Z = getattr(case, "Z", None)
    args = (x,) if Z is None else (x, np.asarray(Z, dtype=float))
    return request.param, model, args


def test_every_bound_holds_the_posterior_median(fitted):
    name, model, args = fitted
    median = np.asarray(model.cri(*args, alpha_ci=0.5, bound="lower"))
    for alpha in (0.2, 0.1):
        lower = np.asarray(model.cri(*args, alpha_ci=alpha, bound="lower"))
        upper = np.asarray(model.cri(*args, alpha_ci=alpha, bound="upper"))
        two = np.asarray(model.cri(*args, alpha_ci=alpha))
        assert np.all(lower <= median), (name, alpha)
        assert np.all(median <= upper), (name, alpha)
        assert np.all(two[..., 0] <= median), (name, alpha)
        assert np.all(median <= two[..., 1]), (name, alpha)
        assert np.all((two >= 0) & (two <= 1)), (name, alpha)


def test_the_two_sided_interval_holds_the_predictive(fitted):
    name, model, args = fitted
    sf = np.asarray(model.sf(*args))
    two = np.asarray(model.cri(*args, alpha_ci=0.2))
    assert np.all(two[..., 0] <= sf), name
    assert np.all(sf <= two[..., 1]), name


def test_where_a_one_sided_bound_does_not_hold_the_predictive(fitted):
    """The numbers of the module's description, as they are: what the
    fits' own draws give, recorded from them."""
    name, model, args = fitted
    sf = np.asarray(model.sf(*args))
    if name.startswith("RoystonParmar"):
        lower = np.asarray(model.cri(*args, alpha_ci=0.2, bound="lower"))
        assert args[0][0] == 0.5
        assert sf[0] == pytest.approx(0.99615, abs=2e-5)
        assert lower[0] == pytest.approx(0.99652, abs=2e-5)
        assert np.all(lower[1:] <= sf[1:])
    else:
        upper = np.asarray(model.cri(*args, alpha_ci=0.2, bound="upper"))
        want = (
            (5.50e-5, 2.65e-5)
            if name.startswith("WeibullZeroInflated")
            else (5.78e-3, 5.01e-3)
        )
        assert sf[-1] == pytest.approx(want[0], rel=0.02)
        assert upper[-1] == pytest.approx(want[1], rel=0.02)
        assert np.all(sf[:-1] <= upper[:-1])


def _exact_spline(data, at):
    """The exact posterior, under the flat prior, of a hazard-scale
    Royston-Parmar model with one interior knot: the mean and the 20% point
    of ``sf(at)``, and the standard deviation of ``log H(at)``. The
    likelihood is written here from the model's definition, and summed over
    a grid of 161 points a side, 8 standard deviations each way along the
    axes of its curvature (241 points and 12 deviations change neither
    number by more than 5e-6)."""
    x, c, n = (np.asarray(data[k], dtype=float) for k in ("x", "c", "n"))
    seen = c == 0
    # the quantiles of every event, those at one time each counted
    k = np.quantile(
        np.repeat(np.log(x[seen]), n[seen].astype(int)), [0, 0.5, 1]
    )
    share = (k[2] - k[1]) / (k[2] - k[0])

    def bend(u, power):
        a, b, d = (np.maximum(u - knot, 0.0) ** power for knot in k)
        return b - share * a - (1 - share) * d

    def basis(u):
        return np.stack([np.ones_like(u), u, bend(u, 3)], axis=-1)

    def slope(u):
        return np.stack([0 * u, 0 * u + 1, 3 * bend(u, 2)], axis=-1)

    u = np.log(x)
    rows, slopes = basis(u), slope(u[seen])
    between = slope(np.linspace(k[0], k[2], 60))

    def log_posterior(g):
        eta, steep = g @ rows.T, g @ slopes.T
        with np.errstate(all="ignore"):
            out = (n[seen] * (eta[..., seen] + np.log(steep))).sum(-1)
            out -= (n * np.exp(eta)).sum(-1)
        rises = (g @ between.T > 0).all(-1) & (steep > 0).all(-1)
        return np.where(rises, out, -np.inf)

    peak = minimize(
        lambda g: -log_posterior(g),
        [-6.0, 2.5, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 9999},
    ).x
    mean = n[:, None] * np.exp(rows @ peak)[:, None]
    steep = np.sqrt(n[seen])[:, None] * slopes / (slopes @ peak)[:, None]
    root = np.linalg.cholesky(
        np.linalg.inv(rows.T @ (mean * rows) + steep.T @ steep)
    )
    z = np.linspace(-8.0, 8.0, 161)
    here = basis(np.log([at]))[0]
    weight, eta = [], []
    for first in z:
        corner = np.meshgrid([first], z, z, indexing="ij")
        g = peak + np.stack(corner, axis=-1).reshape(-1, 3) @ root.T
        weight.append(np.exp(log_posterior(g) - log_posterior(peak)))
        eta.append(g @ here)
    w, eta = np.concatenate(weight), np.concatenate(eta)
    w = w / w.sum()
    sf = np.exp(-np.exp(eta))
    order = np.argsort(sf)
    middle = np.cumsum(w[order]) - w[order] / 2
    spread = np.sqrt(w @ (eta - w @ eta) ** 2)
    return w @ sf, np.interp(0.2, middle, sf[order]), spread


def test_the_spline_fit_is_the_exact_posterior_to_its_draws_error():
    case = {c.name: c for c in CASES}["RoystonParmar[bayes]"]
    mean, low, spread = _exact_spline(case.data(), 0.5)
    np.testing.assert_allclose([mean, low], [0.99620, 0.99656], atol=1e-5)
    np.testing.assert_allclose(spread, 3.05, atol=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
    draws, w = model.function_draws(lambda drawn: drawn.sf([0.5]))
    draws, w = np.ravel(draws), np.ravel(w) / np.sum(w)
    size = 1 / np.sum(w**2)
    error = np.sqrt(w @ (draws - w @ draws) ** 2 / size)
    assert abs(float(model.sf([0.5])[0]) - mean) < 4 * error
    # the bound: a fifth of the draws are below the exact one, to 4
    # standard errors of a share of so many
    share = w[draws < low].sum()
    assert abs(share - 0.2) < 4 * np.sqrt(0.2 * 0.8 / size)
