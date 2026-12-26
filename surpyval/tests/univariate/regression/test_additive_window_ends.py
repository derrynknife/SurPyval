"""One statement about a life gives one additive hazards fit, however it is
written.

"Failed before x" is a left-censored life, the same with ``tl=0``, and the
interval ``(0, x]``, all with the likelihood ``1 - exp(-H(x))``. The fit asked
for a hazard of at least 0 at both ends of an interval, and at 0 a baseline
whose hazard starts from 0 has none to spare: a covariate could not be
protective on the last two, its coefficient was held at exactly 0. The end of
a window is not a time at which anything was seen (``_window_ends``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.regression._fit_skeleton import search_derivatives
from surpyval.univariate.regression.additive_hazards._window_ends import (
    interval_ends,
)

RayleighAH = sp.AH(sp.Rayleigh)
FITTERS = {
    "WeibullAH": sp.WeibullAH,
    "GammaAH": sp.GammaAH,
    "LogNormalAH": sp.LogNormalAH,
    "RayleighAH": RayleighAH,
    "GompertzAH": sp.AH(sp.Gompertz),
    "ExponentialAH": sp.ExponentialAH,
}


def _lives(seed=5, n=40, low=8):
    """Lives of hazard ``t / 50 - z / 50``, of which the first ``low`` are
    known to have ended before a time only."""
    rng = np.random.default_rng(seed)
    z = np.round(rng.uniform(0, 2, n), 2)
    b = -0.02 * z
    spent = rng.exponential(size=n)
    x = np.round((-b + np.sqrt(b**2 + 0.04 * spent)) / 0.02, 2) + 0.01
    x[:low] = np.round(1.3 * x[:low], 2)
    return x, z[:, None], np.arange(n) < low


@pytest.mark.parametrize("name", sorted(FITTERS))
def test_failed_before_x_is_one_statement(name):
    x, Z, low = _lives()
    fit = FITTERS[name].fit
    pair = np.column_stack([np.where(low, 0.0, x), x])
    models = [
        quietly(fit, x, Z, c=np.where(low, -1, 0)),
        quietly(fit, x, Z, c=np.where(low, -1, 0), tl=0.0),
        quietly(fit, pair, Z, c=np.where(low, 2, 0)),
        quietly(fit, pair, Z, c=np.where(low, 2, 0), tl=0.0),
    ]
    first = models[0]
    if name != "LogNormalAH":
        # (it was held at 0 on the last three, but for a constant hazard)
        assert first.params[-1] < 0
    for model in models[1:]:
        assert model.maximum == first.maximum
        np.testing.assert_allclose(model.neg_ll(), first.neg_ll(), rtol=1e-9)
        np.testing.assert_allclose(model.params, first.params, rtol=1e-4)


def test_it_is_one_on_the_boundary_of_the_support_too():
    # The fit is held where H = 0 at the failure at 4.05. The second
    # derivative of a Weibull's cumulative hazard is nan at 0 for a shape
    # below 2, so on the last two that was not shown to be a maximum, and
    # the fit stayed where the search before it had stopped, 0.0012 lower
    x = [4.29, 5.92, 6.01, 8.03, 8.84, 10.15, 18.91, 4.05, 4.35, 7.45]
    x += [8.72, 9.03, 9.73, 11.2, 13.19, 17.29, 19.68, 19.89, 20.87, 1.67]
    x += [2.35, 9.08, 9.59, 10.68, 13.91, 19.45, 22.73, 11.68, 12.31, 28.26]
    x, low = np.array(x), np.arange(30) >= 19
    Z = np.repeat([0.0, 1.0, 0.0, 1.0], [7, 12, 8, 3])[:, None]
    pair = np.column_stack([np.where(low, 0.0, x), x])
    models, said = [], []
    for args in (
        {"x": x, "c": np.where(low, -1, 0)},
        {"x": x, "c": np.where(low, -1, 0), "tl": 0.0},
        {"x": pair, "c": np.where(low, 2, 0)},
    ):
        with pytest.warns(UserWarning, match="ended on the boundary") as rec:
            models.append(sp.WeibullAH.fit(Z=Z, **args))
        said.append(str(rec[0].message))
    assert said[0] == said[1] == said[2]
    assert "stopped short" not in said[0]
    assert 1 < models[0].params[1] < 2
    for model in models[1:]:
        assert model.neg_ll() == pytest.approx(models[0].neg_ll(), abs=1e-8)
        np.testing.assert_allclose(model.params, models[0].params, rtol=1e-5)
        np.testing.assert_allclose(
            model.covariance(), models[0].covariance(), rtol=1e-4
        )


@pytest.mark.parametrize("name", sorted(FITTERS))
def test_the_derivatives_at_0_are_those_of_a_hazard_of_0(name):
    # H(0) = 0 whatever the parameters
    fitter = FITTERS[name]
    base = {"WeibullAH": [7.0, 1.5], "GammaAH": [1.4, 0.2]}.get(
        name, [0.5] * fitter.k_dist
    )
    params = np.array([*base, 0.1])
    x, Z = np.array([0.0, 2.0]), np.array([[1.0], [1.0]])
    parts = {}
    for rows in (slice(0, 1), slice(1, 2), slice(0, 2)):
        parts[rows.start, rows.stop] = search_derivatives(
            lambda p, at=rows: fitter.Hf(x[at], Z[at], *p).sum(), params
        )
    for at_0, there, both in zip(parts[0, 1], parts[1, 2], parts[0, 2]):
        np.testing.assert_array_equal(at_0, 0.0)
        assert np.all(np.isfinite(there))
        np.testing.assert_allclose(both, there, rtol=1e-12)


def _search(H, h, start, x, Z, c):
    """The least negative log-likelihood of inspected lives (``c`` 2, in the
    interval ``x``) and right-censored ones, with ``H`` and ``h`` not below 0
    where a life was seen."""
    left, right = x.T
    z = Z[:, 0]
    seen = np.where(c == 2, right, left)
    after = left > 0  # (an inspection that found it alive)

    def neg_ll(p):
        low = H(p, left, z)
        with np.errstate(all="ignore"):
            each = np.log(-np.expm1(low - H(p, right, z)))[c == 2]
        return np.sum(low) - np.sum(each)

    def support(p):
        return np.concatenate(
            [
                H(p, seen, z),
                H(p, left, z),
                10 * h(p, seen, z),
                10 * h(p, left, z)[after],
            ]
        )

    found = []
    for scale in (1.0, 0.8, 1.3):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            res = minimize(
                neg_ll,
                scale * np.array(start),
                method="SLSQP",
                constraints={"type": "ineq", "fun": support},
                options={"ftol": 1e-14, "maxiter": 500},
            )
        if np.isfinite(res.fun) and np.min(support(res.x)) > -1e-8:
            found.append(res)
    return min(found, key=lambda res: res.fun)


@pytest.mark.parametrize("seed", [3, 8, 11])
@pytest.mark.parametrize("name", ["RayleighAH", "WeibullAH"])
def test_inspected_lives_against_a_search(name, seed):
    # Inspected every 4: many found failed at the first
    x, Z, _ = _lives(seed, low=0)
    left = 4 * np.floor(x / 4)
    x, c = np.column_stack([left, left + 4]), np.full(len(x), 2)
    x[-5:] = left[-5:, None] + 4
    c[-5:] = 1

    if name == "RayleighAH":

        def H(p, t, z):
            return np.exp(p[0]) * t**2 / 2 + p[1] * z * t

        def h(p, t, z):
            return np.exp(p[0]) * t + p[1] * z

        best = _search(H, h, [np.log(0.02), -0.01], x, Z, c)
        want = [np.exp(-best.x[0] / 2), best.x[1]]
    else:

        def H(p, t, z):
            return np.exp(p[1] * (np.log(t + 1e-300) - p[0])) + p[2] * z * t

        def h(p, t, z):
            t = t + 1e-300
            return p[1] / t * np.exp(p[1] * (np.log(t) - p[0])) + p[2] * z

        best = _search(H, h, [2.3, 2.0, -0.01], x, Z, c)
        want = [np.exp(best.x[0]), best.x[1], best.x[2]]
    model = quietly(FITTERS[name].fit, x, Z, c=c)
    np.testing.assert_allclose(model.neg_ll(), best.fun, rtol=1e-7)
    np.testing.assert_allclose(model.params, want, rtol=1e-3)
    assert model.params[-1] < 0


def test_a_late_entry_asks_only_for_its_cumulative_hazard():
    # A left-censored life is an interval from its entry, 2, where the others
    # that entered then are asked for no more than H(2) >= 0
    x, Z, low = _lives()
    keep = x > 2.5
    x, Z, low = x[keep], Z[keep], low[keep]
    left = np.where(low, 2.0, x)
    models = [
        quietly(RayleighAH.fit, x, Z, c=np.where(low, -1, 0), tl=2.0),
        quietly(
            RayleighAH.fit,
            np.column_stack([left, x]),
            Z,
            c=np.where(low, 2, 0),
            tl=2.0,
        ),
    ]
    np.testing.assert_allclose(models[0].params, models[1].params, rtol=1e-6)
    sigma, coef = models[0].params
    z = Z[low, 0]
    assert np.all(2 / sigma**2 / 2 + coef * z >= -1e-9)
    # The hazard asked for before would have held the coefficient higher
    points = models[0].model._observed_points(models[0].data)
    assert not [p for p in points if p[2] and np.any(p[0] == 2.0)]


def test_which_ends_are_a_windows():
    x = [[0, 2], [0, 5], [1, 3], [3, 6], [4, 6]]
    t = [[-np.inf, np.inf], [0, np.inf], [1, np.inf], [1, 6], [1, 8]]
    data = quietly(
        sp.WeibullAH.fit, x, np.arange(5.0)[:, None], c=[2] * 5, t=t
    ).data
    asked = {
        True: sorted(
            (float(a), float(b[0]))
            for a_s, b_s, seen in interval_ends(data, 0.0)
            if seen
            for a, b in zip(a_s, b_s)
        ),
        False: sorted(
            (float(a), float(b[0]))
            for a_s, b_s, seen in interval_ends(data, 0.0)
            if not seen
            for a, b in zip(a_s, b_s)
        ),
    }
    # An inspection is seen, whether it finds a life alive or failed
    assert asked[True] == [(2, 0), (3, 2), (3, 3), (4, 4), (5, 1), (6, 4)]
    # Entries, the start at 0, and the exit of the fourth's window at 6
    assert asked[False] == [(0, 0), (0, 1), (1, 2), (6, 3)]
    # On a baseline over the whole line 0 is a time like any other
    seen = np.concatenate([a for a, _, s in interval_ends(data, -np.inf) if s])
    assert np.sum(seen == 0) == 1


def test_a_whole_line_baseline_is_asked_at_0():
    x = np.array([[0.0, 2.0], [2, 4], [4, 6], [0, 2], [2, 4], [4, 6], [6, 8]])
    Z = np.array([0.0, 0, 0, 1, 1, 1, 1])[:, None]
    model = quietly(sp.NormalAH.fit, x, Z, c=[2] * 7)
    points = model.model._observed_points(model.data)
    assert any(seen and np.any(a == 0) for a, _, seen in points)
