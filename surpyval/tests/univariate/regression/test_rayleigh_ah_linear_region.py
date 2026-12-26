"""The likelihood-ratio bounds of ``AH(Rayleigh)`` (#1884).

With ``w = 1 / sigma^2`` the hazard at a covariate row, ``w t + beta'z``, is
linear in the parameters, so the likelihood region is convex and every bound
is found in it directly (``_linear_region``). The search it had could stop at
the estimate, on a fit on the edge of its support.

The references are closed forms, and constrained searches of a likelihood
written out here in ``(log sigma, beta)``, in which nothing is linear."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import erfcx
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.univariate.regression import CovariatePath

RayleighAH = sp.AH(sp.Rayleigh)


def _lr(call, *args, alpha_ci=0.05, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (of the law the region is read against, not of the search for it)
        warnings.filterwarnings("ignore", "These likelihood-ratio bounds can")
        out = call(*args, method="lr", alpha_ci=alpha_ci, **kwargs)
    return np.ravel(out)


# -- closed forms ----------------------------------------------------------


@pytest.fixture(scope="module")
def groups():
    """Six failures and a survivor in the first group, and none of the
    second failed: its hazard ``w t + b`` is best at 0, with ``b = -w t``
    there held off by the first time it was seen, so ``w`` is shared."""
    x = np.array([1.2, 0.7, 2.9, 1.8, 0.4, 3.1, 1.0])
    c = np.array([0, 0, 0, 0, 0, 0, 1])
    return x, c


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_one_group_in_closed_form(groups, alpha_ci):
    # A covariate held at 0 effect leaves the Rayleigh alone: d failures and
    # sum x^2 / 2 = T, w = 1 / sigma^2 a rate: 2 d (r - 1 - log r) = crit
    x, c = groups
    Z = np.linspace(-1, 1, x.size)[:, None]
    model = quietly(RayleighAH.fit, x, Z, c=c, fixed={"coef_0": 0.0})
    d, T = 6, np.sum(x**2) / 2
    crit = chi2.ppf(1 - alpha_ci, 1)

    def off(r):
        return 2 * d * (r - 1 - np.log(r)) - crit

    w = np.array([brentq(off, 1e-9, 1), brentq(off, 1, 50)]) * d / T
    z, t = [0.3], 1.5
    H = w * t**2 / 2
    peak = min(max(1.0, H[0]), H[1])  # (w t exp(-w t^2 / 2) peaks at H = 1)
    density = 2 / t * H * np.exp(-H)
    want = {
        "hf": w * t,
        "Hf": H,
        "sf": np.exp(-H[::-1]),
        "ff": -np.expm1(-H),
        "df": [np.min(density), 2 / t * peak * np.exp(-peak)],
    }
    for on, ends in want.items():
        got = _lr(model.cb, t, z, on=on, alpha_ci=alpha_ci)
        np.testing.assert_allclose(got, ends, rtol=1e-7)
    got = _lr(model.param_cb, "sigma", alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, w[::-1] ** -0.5, rtol=1e-7)
    got = _lr(model.quantile_cb, 0.3, z, alpha_ci=alpha_ci)
    want = np.sqrt(-2 * np.log(0.7) / w[::-1])
    np.testing.assert_allclose(got, want, rtol=1e-7)
    got = _lr(model.mean_cb, z, alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, np.sqrt(np.pi / 2 / w[::-1]), rtol=1e-7)


def test_a_group_that_never_failed_may_never_fail():
    # Neither group's hazard needs the baseline, and the second's can be 0
    x = np.array([1.2, 0.7, 2.9, 1.8, 0.4, 3.1, 2.5, 3.5, 2.0])
    Z = np.r_[np.ones(6), np.zeros(3)][:, None]
    c = np.r_[np.zeros(6, int), np.ones(3, int)]
    model = quietly(RayleighAH.fit, x, Z, c=c)
    lo, hi = _lr(model.mean_cb, [0.0])
    assert 0 < lo < np.inf and hi == np.inf
    assert _lr(model.quantile_cb, 0.5, [0.0])[1] == np.inf
    assert _lr(model.param_cb, "sigma")[1] == np.inf
    np.testing.assert_array_equal(_lr(model.cb, 1.0, [0.0], on="hf")[0], 0)
    np.testing.assert_array_equal(_lr(model.rmst_cb, 4.0, [0.0])[1], 4)


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_a_group_with_no_failures_in_closed_form(alpha_ci):
    # d failures and T = sum x^2 / 2 in the first group; n units of the
    # second, all alive at the age t. The hazard there is w x + b, and its
    # integral to t, H = w t^2 / 2 + b t, is 0 at the estimate, on the edge.
    # The likelihood is a line in it, d log w - w T - n H, with no curvature
    # in b: the search took its scale from that alone, and found nothing
    x = [10.95, 3.14, 10.95, 10.95, 1.42, 3.81, 7.42, 10.11, 2.64]
    c = [1, 0, 1, 0, 0, 0, 0, 0, 0]
    t, n, d, T = 10.95, 2, 7, np.sum(np.square(x)) / 2
    model = quietly(
        RayleighAH.fit,
        np.r_[x, t, t],
        np.r_[np.zeros(9), np.ones(2)][:, None],
        c=np.r_[c, 1, 1],
    )
    crit = chi2.ppf(1 - alpha_ci, 1)

    def off(r):
        return 2 * d * (r - 1 - np.log(r)) - crit

    ends = np.array([brentq(off, 1e-9, 1), brentq(off, 1, 50)])
    # b = H / t - w t / 2: least with H at 0 and the greatest w, and most
    # where what is left of the drop is spent best on the two
    r = max(1 / (1 + n * t**2 / (2 * T)), ends[0])
    most = -off(r) / (2 * n * t) - r * d / T * t / 2
    want = [-ends[1] * d / T * t / 2, most]
    got = _lr(model.param_cb, "coef_0", alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, want, rtol=1e-7)
    got = _lr(model.cb, t, [1.0], on="Hf", alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, [0, crit / (2 * n)], rtol=1e-7)
    got = _lr(model.param_cb, "sigma", alpha_ci=alpha_ci)
    want = (ends[::-1] * d / T) ** -0.5
    np.testing.assert_allclose(got, want, rtol=1e-7)


# -- against a constrained search written here -----------------------------


class _Search:
    """The extremes over the likelihood region of a function of ``w`` and
    ``b = beta'(z - center)``, by SLSQP from several starts, in ``(log(sigma /
    sigma_hat), beta T)``."""

    def __init__(self, model, x, Z, c, crit):
        self.mid = model.center if model.center is not None else 0.0
        self.x, self.Z, self.dead = x, Z - self.mid, c == 0
        self.sigma, self.T, self.crit = model.params[0], np.mean(x), crit
        self.at = np.r_[0.0, model.params[1:] * self.T]
        self.top = self._log_lik(self.at)

    def own(self, q):
        return (self.sigma * np.exp(q[0])) ** -2.0, q[1:] / self.T

    def _parts(self, q):
        w, b = self.own(q)
        add = self.Z @ b
        return w * self.x + add, w * self.x**2 / 2 + self.x * add

    def _log_lik(self, q):
        # (carried on in a straight line below any hazard of the region)
        h, H = self._parts(q)
        h, least = h[self.dead] * self.T, 1e-6
        low = np.maximum(h, least)
        log = np.log(low) + np.minimum(h - low, 0) / least
        return float(np.sum(log) - np.sum(H))

    def drop(self, sigma):
        """Twice the drop in the log-likelihood with ``sigma`` held."""
        far = min(np.log(sigma / self.sigma), 60.0)  # (as good as infinite)

        def support(b):
            h, H = self._parts(np.r_[far, b])
            return np.r_[h * self.T, H]

        found = []
        for start in (1.05 * self.at[1:] + 1e-3, 0 * self.at[1:], self.at[1:]):
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                res = minimize(
                    lambda b: -self._log_lik(np.r_[far, b]),
                    start,
                    method="SLSQP",
                    constraints={"type": "ineq", "fun": support},
                    options={"ftol": 1e-13, "maxiter": 400},
                )
            if np.min(support(res.x)) > -1e-9:
                found.append(res.fun)
        return 2 * (self.top + min(found))

    def ends(self, f, *kept):
        size = abs(f(self.at)) or 1.0
        limits = [
            lambda q: self._parts(q)[0] * self.T,
            lambda q: self._parts(q)[1],
            lambda q: self._log_lik(q) - self.top + self.crit / 2,
            *kept,
        ]
        turn = np.r_[1.0, np.zeros(self.at.size - 1)]
        out = []
        for way in (-1, 1):
            ends = []
            for step, share in (
                (-0.02, 0.99), (-0.1, 1), (-0.3, 0.7), (-0.6, 0.3), (0.2, 1.1)
            ):  # fmt: skip
                start = step * turn + share * self.at * (1 - turn)
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    res = minimize(
                        lambda q: -way * f(q) / size,
                        start,
                        method="SLSQP",
                        constraints=[
                            {"type": "ineq", "fun": g} for g in limits
                        ],
                        options={"ftol": 1e-13, "maxiter": 400},
                    )
                    if all(np.min(g(res.x)) > -1e-6 for g in limits):
                        ends.append(way * f(res.x))
            out.append(way * max(ends, default=np.nan))
        return np.array(out)


def _random(seed, n=25):
    rng = np.random.default_rng(seed)
    Z = np.round(rng.uniform(0, 2, (n, 2)), 2)
    x = 10 * rng.weibull(2.0, n) * np.exp(-0.5 * Z @ rng.normal(0, 1, 2))
    x = np.maximum(np.round(x, 2), 0.05)
    end = np.round(rng.uniform(np.median(x), 1.5 * x.max(), n), 2)
    return np.minimum(x, end), Z, (x > end).astype(int)


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("seed, alpha_ci", [(11, 0.05), (12, 0.01), (13, 0.2)])
def test_every_bound_against_a_search(seed, alpha_ci, center):
    x, Z, c = _random(seed)
    model = quietly(RayleighAH.fit, x, Z, c=c, center=center)
    s = _Search(model, x, Z, c, chi2.ppf(1 - alpha_ci, 1))
    # The corner of the covariates' range [0, 2] with the greatest effect,
    # which is not below 0 (centred or not), so that it has a mean
    z, z2 = np.where(model.params[1:] > 0, 2.0, 0.0), Z[0]
    t, tau, given = (float(np.quantile(x, p)) for p in (0.4, 0.7, 0.2))

    def at(f, row=z):
        def of(q):
            w, b = s.own(q)
            return f(w, float(b @ (row - s.mid)))

        return of

    def mean(w, b):
        return np.sqrt(np.pi / 2 / w) * erfcx(b / np.sqrt(2 * w))

    nodes, weights = np.polynomial.legendre.leggauss(40)
    u = tau * (1 + nodes) / 2

    def rmst(w, b):
        return tau / 2 * weights @ np.exp(-w * u**2 / 2 - b * u)

    h, H = at(lambda w, b: w * t + b), at(lambda w, b: w * t**2 / 2 + b * t)
    none = at(lambda w, b: b * s.T)
    over = at(lambda w, b: w * ((given + t) ** 2 - given**2) / 2 + b * t)

    def path(q):
        w, b = s.own(q)
        rest = given * (z - s.mid) + t * (z2 - s.mid)
        return w * (given + t) ** 2 / 2 + b @ rest

    def wave(q):
        w, b = s.own(q)
        rest = z * t + np.array([1.0, 0.0]) * (1 - np.cos(t)) - s.mid * t
        return w * t**2 / 2 + b @ rest

    log2 = np.log(2)
    half = at(lambda w, b: 2 * log2 / (b + np.sqrt(b**2 + 2 * w * log2)))
    waving = CovariatePath.from_callable(
        lambda u: z + np.column_stack([np.sin(u), 0 * u]), p=2
    )
    asked = {"alpha_ci": alpha_ci}
    pairs = {
        "hf": (_lr(model.cb, t, z, on="hf", **asked), s.ends(h)),
        "Hf": (_lr(model.cb, t, z, on="Hf", **asked), s.ends(H)),
        "df": (
            _lr(model.cb, t, z, on="df", **asked),
            s.ends(lambda q: h(q) * np.exp(-H(q)), h, H),
        ),
        "sigma": (
            _lr(model.param_cb, "sigma", **asked),
            s.ends(lambda q: s.sigma * np.exp(q[0])),
        ),
        "coef_1": (
            _lr(model.param_cb, "coef_1", **asked),
            s.ends(lambda q: q[2] / s.T),
        ),
        "cs_cb": (
            _lr(model.cs_cb, t, given, z, **asked),
            s.ends(lambda q: np.exp(-max(over(q), 0))),
        ),
        "cb_tvc, steps": (
            _lr(
                model.cb_tvc, given + t, [z, z2], xl=[0, given], on="Hf",
                **asked,
            ),
            s.ends(path),
        ),
        "median": (_lr(model.quantile_cb, 0.5, z, **asked), s.ends(half)),
        "mean": (_lr(model.mean_cb, z, **asked), s.ends(at(mean), none)),
        "rmst": (
            _lr(model.rmst_cb, tau, z, **asked),
            s.ends(at(rmst), none),
        ),
    }  # fmt: skip
    if np.all(np.isfinite(quietly(model.Hf_tvc, t, waving))):
        got = _lr(model.cb_tvc, t, waving, on="Hf", **asked)
        pairs["cb_tvc, a path"] = got, s.ends(wave)
    if pairs["sigma"][0][1] == np.inf:
        # (which a search over log(sigma) does not come to)
        assert s.drop(np.inf) < s.crit
        pairs["sigma"][1][1] = np.inf
    for name, (got, want) in pairs.items():
        if name in ("hf", "Hf") or name.startswith("cb_tvc"):
            want = np.maximum(want, 0.0)
        size = want[1] - want[0] if np.isfinite(want[1]) else want[0]
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-5 * size, err_msg=name
        )


def _lives(tvc):
    """Lives of hazard ``t / 50 + z / 50`` as rows of (entry, left, right,
    covariate, censoring): exact, right-, left- and interval-censored with
    late entry, or, with ``tvc``, observed over two covariate values."""
    rng = np.random.default_rng(20261225)
    z = np.round(rng.uniform(0, 2, 40), 2)
    x = np.sqrt(z**2 + 100 * rng.exponential(size=40)) - z
    x = np.maximum(np.round(x, 2), 0.05)
    rows = []
    for i, (t, row) in enumerate(zip(x, z)):
        if tvc:
            cut, c = round(float(rng.uniform(1, 6)), 2), i % 4 == 0
            if t > cut:
                rows.append((0.0, cut, cut, row, 1))
                rows.append((cut, t, t, 2 - row, int(c)))
            else:
                rows.append((0.0, t, t, row, int(c)))
            rows = [(i,) + r if len(r) == 5 else r for r in rows]
        elif i % 4 == 2:
            rows.append((0.0, t + 1, t + 1, row, -1))
        elif i % 4 == 3:
            left = 1 + np.floor(t)
            rows.append((left / 2, left, left + 1, row, 2))
        else:
            rows.append((round(t / 3, 2), t, t, row, i % 4))
    return np.array(rows).T


@pytest.mark.parametrize("tvc", [False, True])
@pytest.mark.parametrize("alpha_ci", [0.2, 0.01])
def test_lives_of_every_kind_against_the_edge_of_the_region(tvc, alpha_ci):
    # With one covariate the region is a convex set of the plane: its edge
    # is found by bisection in every direction from the estimate
    *unit, entry, left, right, z, c = _lives(tvc)
    if tvc:
        model = quietly(
            RayleighAH.fit_tvc, unit[0], entry, right, c, z[:, None]
        )
    else:
        late = np.where(entry > 0, entry, -np.inf)
        x = np.column_stack([left, right])
        model = quietly(RayleighAH.fit, x, z[:, None], c=c, tl=late)
    at = np.array([model.params[0] ** -2.0, model.params[1]])
    step = np.array([at[0], 1 / np.mean(right)])  # (the size of each)

    def log_lik(w, b):
        def H(t):
            return w * t**2 / 2 + b * z * t

        rate, seen = w * right + b * z, H(left) - H(entry)
        if min(w, *rate, *(w * left + b * z), *H(left), *H(entry)) < 0:
            return -np.inf
        with np.errstate(all="ignore"):
            each = np.select(
                [c == 0, c == 1, c == -1],
                [np.log(rate) - seen, -seen, np.log(-np.expm1(-H(left)))],
                np.log(-np.expm1(H(left) - H(right))) - seen,
            )
        return float(np.sum(each))

    top, crit = log_lik(*at), chi2.ppf(1 - alpha_ci, 1)
    np.testing.assert_allclose(top, -model.neg_ll(), rtol=1e-10)

    def edge(angle):
        way = step * [np.cos(angle), np.sin(angle)]
        lo, hi = 0.0, 1.0
        while 2 * (top - log_lik(*(at + hi * way))) <= crit:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            if 2 * (top - log_lik(*(at + mid * way))) <= crit:
                lo = mid
            else:
                hi = mid
        return at + lo * way

    angles = np.linspace(0, 2 * np.pi, 121)
    points = [edge(angle) for angle in angles]

    def ends(f):
        out = []
        for way in (-1, 1):
            near = angles[np.argmax([way * f(*q) for q in points])]
            res = minimize_scalar(
                lambda angle: -way * f(*edge(angle)),
                bounds=(near - 0.06, near + 0.06),
                method="bounded",
                options={"xatol": 1e-9},
            )
            out.append(-way * res.fun)
        return out

    t, log2 = 6.0, np.log(2)
    asked = {"alpha_ci": alpha_ci}
    pairs = {
        "hf": (
            _lr(model.cb, t, [0.5], on="hf", **asked),
            ends(lambda w, b: w * t + b / 2),
        ),
        "Hf": (
            _lr(model.cb, t, [0.5], on="Hf", **asked),
            ends(lambda w, b: w * t**2 / 2 + b * t / 2),
        ),
        "sigma": (
            _lr(model.param_cb, "sigma", **asked),
            ends(lambda w, b: w**-0.5),
        ),
        "coef_0": (
            _lr(model.param_cb, "coef_0", **asked),
            ends(lambda w, b: b),
        ),
        "median": (
            _lr(model.quantile_cb, 0.5, [0.5], **asked),
            ends(
                lambda w, b: 2
                * log2
                / (b / 2 + np.sqrt(b**2 / 4 + 2 * w * log2))
            ),
        ),
    }
    for name, (got, want) in pairs.items():
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-6 * (want[1] - want[0]), err_msg=name
        )


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("seed, alpha_ci", [(31, 0.05), (32, 0.01), (33, 0.2)])
def test_a_group_with_no_failures_against_a_search(seed, alpha_ci, center):
    # The last five units are a group of their own, alive at their ages
    x, Z, c = _random(seed)
    Z[:, 1] = np.arange(25) >= 20
    c[20:] = 1
    model = quietly(RayleighAH.fit, x, Z, c=c, center=center)
    s = _Search(model, x, Z, c, chi2.ppf(1 - alpha_ci, 1))
    z, t = np.array([2.0, 1.0]), 8.0

    def H(q):
        w, b = s.own(q)
        return w * t**2 / 2 + t * float(b @ (z - s.mid))

    asked = {"alpha_ci": alpha_ci}
    pairs = {
        "coef_0": (
            _lr(model.param_cb, "coef_0", **asked),
            s.ends(lambda q: q[1] / s.T),
        ),
        "coef_1": (
            _lr(model.param_cb, "coef_1", **asked),
            s.ends(lambda q: q[2] / s.T),
        ),
        "Hf": (
            quietly(model.cb, t, z, on="Hf", method="lr", **asked).ravel(),
            np.maximum(s.ends(H), 0),
        ),
    }
    for name, (got, want) in pairs.items():
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-5 * (want[1] - want[0]), err_msg=name
        )
    # (sigma can end where next to nothing is left of the baseline)
    for end in _lr(model.param_cb, "sigma", **asked):
        if end == np.inf:
            assert s.drop(end) < s.crit
        else:
            np.testing.assert_allclose(s.drop(end), s.crit, rtol=1e-5)


# -- where they are not offered, and what is said --------------------------


def test_data_truncated_on_the_right_is_refused():
    # Its likelihood is not concave
    x, Z, c = _random(11)
    on = c == 0
    model = quietly(RayleighAH.fit, x[on], Z[on], tr=2 * x.max())
    for call in (
        lambda: model.cb(3.0, Z[0], method="lr"),
        lambda: model.param_cb("sigma", method="lr"),
        lambda: model.mean_cb(Z[0], method="lr"),
    ):
        with pytest.raises(ValueError, match="if they ended before") as said:
            call()
        assert "method='bootstrap'" in str(said.value)
    lo, hi = np.ravel(quietly(model.cb, 3.0, Z[0]))
    assert 0 < lo < hi < 1


def test_a_row_with_no_mean_at_the_estimate():
    x, Z, c = _random(12)
    model = quietly(RayleighAH.fit, x, Z, c=c, center=True)
    effect = (Z - model.center) @ model.params[1:]
    asked = Z[[np.argmin(effect), np.argmax(effect)]]
    with pytest.warns(RuntimeWarning, match="not defined at the est") as said:
        got = model.mean_cb(asked, method="lr")
    law, row = sorted(str(w.message) for w in said)
    assert "boundary of its support" in law and "at 1 of the 2" in row
    assert np.all(np.isnan(got[0])) and np.all(np.isfinite(got[1]))


def test_a_bound_not_found_is_nan_and_said(monkeypatch):
    # The searches, which can stop short with no warning, are not asked
    from surpyval.univariate.regression.additive_hazards import _linear_region

    x, Z, c = _random(11)
    model = quietly(RayleighAH.fit, x, Z, c=c)
    monkeypatch.setattr(
        _linear_region.LinearRegion, "_climb", lambda *args: None
    )
    for call in (
        lambda: model.cb(3.0, Z[0], method="lr"),
        lambda: model.cb(3.0, Z[0], on="df", method="lr"),
        lambda: model.param_cb("sigma", method="lr"),
        lambda: model.quantile_cb(0.5, Z[0], method="lr"),
        lambda: model.cs_cb(1.0, 2.0, Z[0], method="lr"),
        lambda: model.rmst_cb(3.0, Z[0], method="lr"),
        lambda: model.cb_tvc(3.0, [Z[0]], xl=[0.0], method="lr"),
    ):
        with pytest.warns(RuntimeWarning, match="could not be found"):
            assert np.all(np.isnan(call()))


def test_a_check_of_the_bounds_agrees():
    x, Z, c = _random(13)
    model = quietly(RayleighAH.fit, x, Z, c=c)
    z = Z[np.argmax(Z @ model.params[1:])]
    # (the refit with sigma held is on the edge of its support)
    check = model.bound_check("sigma", method="lr")
    np.testing.assert_allclose(check.drop[0], check.expected, rtol=1e-5)
    checks = [
        *(
            model.bound_check(3.0, on=on, Z=z, method="lr")
            for on in ("hf", "sf")
        ),
        model.bound_check(0.5, on="quantile", Z=z, method="lr"),
    ]
    for check in checks:
        assert set(check.status) <= {"agrees", "open"}, check
        assert "agrees" in check.status, check


def test_a_constant_column_is_not_the_baselines_rate():
    # A Rayleigh's hazard is no constant: h = w t + b is a model of its own,
    # and there is nothing to warn of, as there is on the Exponential
    rng = np.random.default_rng(20261225)
    x = np.sqrt(0.09 + 2 / 9 * rng.exponential(size=40)) * 9 - 2.7
    model = quietly(RayleighAH.fit, x, np.ones((40, 1)))
    lo, hi = _lr(model.cb, 2.0, [1.0], on="hf")
    assert 0 < lo < hi
    for name in ("sigma", "coef_0"):
        lo, hi = _lr(model.param_cb, name)
        assert 0 < lo < model.params[int(name == "coef_0")] < hi
        check = no_warnings(model.bound_check, name, method="lr")
        # ("open" is an infinite end)
        assert set(check.status) <= {"agrees", "open"}, check
        assert "agrees" in check.status, check
