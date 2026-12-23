"""``DiscreteTimeRegression.cb(on='sf'/'ff'/'Hf', method='lr')`` on weak
data (#1962), against a search that shares no code with the package's:
the likelihood and the cumulative hazard written out on the person-period
rows, and ``log H`` taken to its extreme over the region by SLSQP with
exact gradients from 12 scattered points.

On 1,266 ends of 106 such fits (4 to 30 units, one or two covariates, the
three links and baselines) none was short; these are the first of them.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from surpyval import DiscreteTimeRegression
from surpyval.univariate import discrete_time_regression as module


def _hazard(link, eta):
    """``-log(1 - h)`` and its slope."""
    if link == "cloglog":
        return np.exp(eta), np.exp(eta)
    if link == "logit":
        return np.logaddexp(0, eta), 1 / (1 + np.exp(-eta))
    H = -norm.logsf(eta)
    return H, np.exp(norm.logpdf(eta) - norm.logsf(eta))


def _data(seed, link):
    g = np.random.default_rng([1962, seed])
    n, p = int(g.integers(8, 30)), int(g.integers(1, 3))
    if g.random() < 0.5:
        Z = np.round(g.normal(size=(n, p)), 2)
    else:
        Z = g.integers(0, 2, (n, p)).astype(float)
    eta = -1.5 + Z @ g.normal(0, 0.8, p)
    h = -np.expm1(-_hazard(link, eta)[0])
    life = g.geometric(np.clip(h, 0.02, 0.98))
    seen = g.integers(2, 8, n)
    c = (life > seen).astype(int)
    return np.minimum(life, seen), c, Z


class _Reference:
    def __init__(self, x, c, Z, baseline, link):
        self.baseline, self.link = baseline, link
        self.failed = sorted(set(x[c == 0]))
        rows, y = [], []
        for xi, ci, zi in zip(x, c, Z):
            for k in range(1, xi + 1):
                if baseline == "free" and k not in self.failed:
                    continue
                rows.append(self.row(k, zi))
                y.append(k == xi and ci == 0)
        self.X, self.y = np.array(rows, dtype=float), np.array(y)
        out = minimize(
            lambda b: tuple(-v for v in self.ll(b)),
            np.zeros(self.X.shape[1]),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-9},
        )
        self.b, self.best = out.x, -out.fun

    def row(self, k, z):
        if self.baseline == "free":
            return np.r_[[float(k == j) for j in self.failed], z]
        if self.baseline == "constant":
            return np.r_[1.0, z]
        return np.r_[1.0, np.log(k), z]

    def ll(self, b):
        H, slope = _hazard(self.link, self.X @ b)
        h = -np.expm1(-H)
        value = np.where(self.y, np.log(h), -H)
        weight = np.where(self.y, slope * np.exp(-H) / h, -slope)
        return value.sum(), self.X.T @ weight

    def bound(self, k, z, alpha_ci, sign, seed):
        Q = np.array(
            [
                self.row(j, z)
                for j in range(1, k + 1)
                if self.baseline != "free" or j in self.failed
            ]
        )
        crit = chi2.isf(alpha_ci, 1)

        def f(b):
            H, slope = _hazard(self.link, Q @ b)
            return -sign * np.log(H.sum()), -sign * Q.T @ slope / H.sum()

        steps = 1e-5 * np.eye(self.b.size)
        info = -np.array(
            [
                (self.ll(self.b + e)[1] - self.ll(self.b - e)[1]) / 2e-5
                for e in steps
            ]
        )
        L = np.linalg.cholesky(np.linalg.inv((info + info.T) / 2))
        g, found = np.random.default_rng(seed), []
        for _ in range(12):
            u = g.normal(size=self.b.size)
            out = minimize(
                f,
                self.b + L @ u * 0.8 * np.sqrt(crit) / np.linalg.norm(u),
                jac=True,
                method="SLSQP",
                constraints={
                    "type": "ineq",
                    "fun": lambda b: crit - 2 * (self.best - self.ll(b)[0]),
                    "jac": lambda b: 2 * self.ll(b)[1],
                },
                options={"ftol": 1e-13, "maxiter": 300},
            )
            if 2 * (self.best - self.ll(out.x)[0]) <= crit + 1e-7:
                found.append(-sign * out.fun)
        return np.exp(sign * max(sign * v for v in found))


@pytest.mark.parametrize("link", ["cloglog", "logit", "probit"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_lr_bounds_on_Hf_are_the_regions_extremes(baseline, link):
    for seed in range(40):
        x, c, Z = _data(seed, link)
        try:
            model = DiscreteTimeRegression.fit(
                x, Z, c, link=link, baseline=baseline
            )
            break
        except ValueError:
            continue  # (no finite maximum: the covariates separate)
    ref = _Reference(x, c, Z, baseline, link)
    assert ref.best == pytest.approx(model.log_likelihood, rel=1e-9)
    z, k = Z.mean(axis=0) + Z.std(axis=0), int(x.max())
    for alpha_ci in (0.2, 0.01):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ends = np.ravel(
                model.cb(k, [z], on="Hf", alpha_ci=alpha_ci, method="lr")
            )
            curve = np.ravel(model.cb(k, [z], alpha_ci=alpha_ci, method="lr"))
        np.testing.assert_allclose(curve, np.exp(-ends[::-1]), rtol=1e-12)
        with np.errstate(all="ignore"):
            for end, sign in zip(ends, (-1, 1)):
                assert end == pytest.approx(
                    ref.bound(k, z, alpha_ci, sign, seed), rel=1e-6
                )


#: Weak probit data whose bounds raised up to 0.34, "f(a) and f(b) must
#: have different signs" and "Eigenvalues did not converge": x, c, Z, the
#: covariate asked at.
WEAK = [
    ([5, 5, 6, 6], [1, 0, 1, 1], [-1.48, 0.2, 0.47, 0.17], -2.47301751),
    (
        [3, 4, 5, 5, 6, 4, 3, 4, 6, 6],
        [0, 1, 1, 1, 1, 1, 0, 1, 1, 1],
        [0.29, 0.45, -0.37, -1.41, -0.31, -1.67, 1.09, -1.31, 1.0, 0.11],
        -3.02071954,
    ),
]


@pytest.mark.parametrize("x, c, z, at", WEAK)
def test_a_probit_hazard_that_underflows_has_its_bounds(x, c, z, at):
    x, c, Z = np.array(x), np.array(c), np.array(z)[:, None]
    model = DiscreteTimeRegression.fit(x, Z, c, link="probit")
    ref = _Reference(x, c, Z, "free", "probit")
    for alpha_ci in (0.2, 0.05, 0.01):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            low, high = model.cb(
                6, [at], on="Hf", alpha_ci=alpha_ci, method="lr"
            )
        assert 0 < low < model.Hf(6, [at]) < high
        # (the lower end is as small as 1e-209: the reference stops short
        # of it at the two higher levels)
        with np.errstate(all="ignore"):
            assert high == pytest.approx(
                ref.bound(6, np.array([at]), alpha_ci, 1, 0), rel=1e-6
            )
            if alpha_ci == 0.2:
                assert np.log(low) == pytest.approx(
                    np.log(ref.bound(6, np.array([at]), alpha_ci, -1, 0)),
                    rel=1e-6,
                )


def _model():
    x, c, Z = _data(3, "cloglog")
    return DiscreteTimeRegression.fit(x, Z, c, baseline="log"), Z[:1]


def test_the_upper_side_goes_on_from_another_corner(monkeypatch):
    # The held maximum, made to miss the far part of the upper side until
    # the other corners are tried: the bound is the same.
    model, z = _model()
    want = model.cb(5, z, on="Hf", method="lr")
    short = 0.5 * (np.log(model.Hf(5, z)) + np.log(want[1]))
    seen = []
    held, corners = module._held, module.DiscreteTimeRegressionModel
    others = corners._other_corners

    def missing(y, m, X, link, g, t, start):
        b, ll = held(y, m, X, link, g, t, start)
        gone = not seen and t > short
        return b, ll - 1e3 * (t - short) if gone else ll

    def tried(self, *args):
        seen.append(1)
        return others(self, *args)

    monkeypatch.setattr(module, "_held", missing)
    monkeypatch.setattr(corners, "_other_corners", tried)
    np.testing.assert_allclose(
        model.cb(5, z, on="Hf", method="lr"), want, rtol=1e-9
    )
    assert seen


def test_a_side_not_solved_warns_where_it_is_asked_for(monkeypatch):
    # Past a point the likelihood cannot be worked out: the walk ends
    # there, short of the critical value, and the side says so; the other
    # side does not.
    model, z = _model()
    short = np.log(model.Hf(5, z)) + 0.1
    held = module._held

    def failing(y, m, X, link, g, t, start):
        if t > short:
            return start, -np.inf
        return held(y, m, X, link, g, t, start)

    monkeypatch.setattr(module, "_held", failing)
    ask = {"method": "lr", "alpha_ci": 0.1}
    for on, bound in (("Hf", "upper"), ("ff", "upper"), ("sf", "lower")):
        with pytest.warns(RuntimeWarning, match="not confirmed") as caught:
            model.cb(5, z, on=on, bound=bound, **ask)
        text = str(caught[0].message)
        assert f"alpha_ci=0.1 (the {bound} bound)" in text
        assert "method='bootstrap'" in text
        assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for on, bound in (("Hf", "lower"), ("ff", "lower"), ("sf", "upper")):
            model.cb(5, z, on=on, bound=bound, **ask)


@pytest.mark.parametrize("link", ["cloglog", "logit", "probit"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_one_side_at_a_level_of_one_half_is_the_estimate(baseline, link):
    # The critical value is 0; "f(a) and f(b) must have different signs"
    # was raised where rounding put the deviance above it.
    x, c, Z = _data(3, link)
    model = DiscreteTimeRegression.fit(x, Z, c, link=link, baseline=baseline)
    ask = {"alpha_ci": 0.5, "method": "lr"}
    for bound in ("lower", "upper"):
        for name, value in zip(model.parameter_names, model.params):
            assert model.param_cb(name, bound=bound, **ask) == pytest.approx(
                value, rel=1e-9
            )
        for on in ("sf", "ff", "Hf", "hf"):
            for k in range(1, int(x.max()) + 1):
                np.testing.assert_allclose(
                    model.cb(k, Z[:1], on=on, bound=bound, **ask),
                    getattr(model, on)(k, Z[:1]),
                    rtol=1e-9,
                )
