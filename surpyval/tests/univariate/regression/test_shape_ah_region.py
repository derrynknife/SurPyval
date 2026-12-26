"""The likelihood-ratio bounds of WeibullAH and AH(Gompertz) (#1884, #2043).

At a held shape the hazard is linear in the other parameters, so each slice
of the likelihood region is convex and has one extreme; the bounds are the
extremes of the slices over the unbroken range of shapes about the estimate's
(``_shape_region``). The search they had could stop short, by 7.8% on a
WeibullAH and 21% on a Gompertz, with no warning.

The references are the independent searches on record in the issues, the same
bounds of the univariate models, and a constrained search of a likelihood
written out here."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import (
    fresh_conformance_fit,
    no_warnings,
    quietly,
)
from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval.univariate.regression.additive_hazards._shape_region import (
    _Range,
)
from surpyval.utils.no_maximum import PASSED_CHECKS

GompertzAH = sp.AH(sp.Gompertz)
FITTERS = {"Weibull": sp.WeibullAH, "Gompertz": GompertzAH}
AROUND = "the region around the reported estimate"


def _lr(call, *args, alpha_ci=0.05, **kwargs):
    return np.ravel(
        quietly(call, *args, method="lr", alpha_ci=alpha_ci, **kwargs)
    )


# -- the answers on record -------------------------------------------------


@pytest.fixture(scope="module")
def weibull():
    return fresh_conformance_fit("WeibullAH")


@pytest.fixture(scope="module")
def gompertz(weibull):
    data = weibull.data
    return quietly(GompertzAH.fit, data.x, data.Z, c=data.c, n=data.n)


Z = [0.0, 1.8]


@pytest.mark.parametrize(
    "x, on, alpha_ci, lower, upper",
    [
        (2.0, "hf", 0.05, 0.0041835, 0.156251),
        (2.0, "Hf", 0.05, None, 0.312502),
        (2.0, "Hf", 0.01, None, 0.408568),
        (2.0, "df", 0.05, None, 0.114316),
        (2.0, "sf", 0.05, 0.731614, None),
    ],
)
def test_the_weibull_answers_on_record(weibull, x, on, alpha_ci, lower, upper):
    got = _lr(weibull.cb, x, Z, on=on, alpha_ci=alpha_ci)
    for end, want in zip(got, (lower, upper)):
        if want is not None:
            np.testing.assert_allclose(end, want, rtol=1e-5)


@pytest.mark.parametrize(
    "alpha_ci, lower", [(0.2, 0.13737), (0.05, 0.090419), (0.01, 0.064278)]
)
def test_the_gompertz_answers_on_record(gompertz, alpha_ci, lower):
    got = _lr(gompertz.cb, 11.0, Z, on="hf", alpha_ci=alpha_ci)
    np.testing.assert_allclose(got[0], lower, rtol=2e-5)


# -- with one part held it is a model with its own bounds --------------------


@pytest.mark.parametrize("name", sorted(FITTERS))
@pytest.mark.parametrize("alpha_ci", [0.2, 0.01])
def test_with_no_effect_of_the_covariate_it_is_the_baseline(name, alpha_ci):
    rng = np.random.default_rng(20261225)
    x = np.round(9 * rng.weibull(1.8, 25), 2) + 0.01
    c = (x > 12).astype(int)
    x = np.minimum(x, 12.0)
    covariate = np.round(rng.uniform(0, 2, 25), 2)[:, None]
    dist = getattr(sp, name)
    alone = dist.fit(x, c=c)
    model = quietly(FITTERS[name].fit, x, covariate, c=c, fixed={"coef_0": 0})
    asked = {"alpha_ci": alpha_ci}
    for parameter in dist.parameter_names:
        np.testing.assert_allclose(
            _lr(model.param_cb, parameter, **asked),
            _lr(alone.param_cb, parameter, **asked),
            rtol=1e-5,
        )
    for on in ("sf", "hf", "df"):
        np.testing.assert_allclose(
            _lr(model.cb, 5.0, [1.0], on=on, **asked),
            _lr(alone.cb, 5.0, on=on, **asked),
            rtol=1e-5,
        )
    np.testing.assert_allclose(
        _lr(model.quantile_cb, 0.3, [1.0], **asked),
        _lr(alone.quantile_cb, 0.3, **asked),
        rtol=1e-5,
    )
    # (a Gompertz whose hazard falls leaves some that never fail)
    np.testing.assert_allclose(
        _lr(model.mean_cb, [1.0], **asked),
        _lr(alone.mean_cb, **asked),
        rtol=1e-5,
    )


def test_a_weibull_with_its_shape_held_at_2_is_a_rayleigh(weibull):
    data = weibull.data
    args = data.x, data.Z
    held = quietly(
        sp.WeibullAH.fit, *args, c=data.c, n=data.n, fixed={"beta": 2.0}
    )
    model = quietly(sp.AH(sp.Rayleigh).fit, *args, c=data.c, n=data.n)
    np.testing.assert_allclose(
        _lr(held.param_cb, "alpha"),
        np.sqrt(2) * _lr(model.param_cb, "sigma"),
        rtol=1e-5,
    )
    for call in (
        lambda m: _lr(m.cb, 4.0, Z, on="hf"),
        lambda m: _lr(m.cb, 4.0, Z, on="df"),
        lambda m: _lr(m.quantile_cb, 0.5, Z),
        lambda m: _lr(m.mean_cb, Z),
        lambda m: _lr(m.rmst_cb, 8.0, Z),
    ):
        np.testing.assert_allclose(call(held), call(model), rtol=1e-5)


def test_a_weibull_with_its_shape_held_at_1_is_an_exponential():
    # The covariates can take all of its hazard at a row and leave a unit that
    # never fails, whose mean life is infinite
    rng = np.random.default_rng(20261225)
    z = np.round(rng.uniform(0, 2, 20), 2)
    x = np.round(rng.exponential(1 / (0.02 + 0.1 * z)), 2) + 0.01
    args = x, z[:, None]
    held = quietly(sp.WeibullAH.fit, *args, fixed={"beta": 1.0})
    model = quietly(sp.ExponentialAH.fit, *args)
    np.testing.assert_allclose(
        _lr(held.param_cb, "alpha"),
        1 / _lr(model.param_cb, "failure_rate")[::-1],
        rtol=1e-6,
    )
    means = []
    for row in ([0.05], [1.0]):
        for call in (
            lambda m: _lr(m.cb, 4.0, row, on="hf"),
            lambda m: _lr(m.quantile_cb, 0.5, row),
            lambda m: _lr(m.mean_cb, row),
            lambda m: _lr(m.rmst_cb, 8.0, row),
        ):
            np.testing.assert_allclose(call(held), call(model), rtol=1e-6)
        means.append(_lr(held.mean_cb, row)[1])
    assert means[1] < np.inf


# -- against a constrained search written here -----------------------------


class _Search:
    """The extremes over the likelihood region, at shapes within its unbroken
    range about the estimate, of a function of the parameters: by SLSQP from
    the best parameters at several shapes. The range is walked with a profile
    of its own."""

    def __init__(self, name, model, x, z, c, crit):
        self.weibull = name == "Weibull"
        self.x, self.z, self.dead = x, z, c == 0
        self.T, self.crit = np.mean(x), crit
        first, second, b = model.params
        if self.weibull:
            at = [np.log(second), np.log(first / self.T)]
        else:
            at = [first * self.T, np.log(second * self.T)]
        self.at = np.r_[at, b * self.T]
        self.top = self.log_lik(self.at)
        np.testing.assert_allclose(self.top, -model.neg_ll(), rtol=1e-9)
        self.points = [self.at]
        self.range = [self._walk(-1.0), self._walk(1.0)]
        self.points.sort(key=lambda q: q[0])

    def own(self, q):
        """The model's own parameters"""
        if self.weibull:
            return self.T * np.exp(q[1]), np.exp(q[0]), q[2] / self.T
        return q[0] / self.T, np.exp(q[1]) / self.T, q[2] / self.T

    def h(self, q, t, z):
        a, b, coef = self.own(q)
        if self.weibull:
            return b / a * (t / a) ** (b - 1) + coef * z
        return b * np.exp(a * t) + coef * z

    def H(self, q, t, z):
        a, b, coef = self.own(q)
        if self.weibull:
            return (t / a) ** b + coef * z * t
        return b * np.expm1(a * t) / a + coef * z * t

    def log_lik(self, q):
        # (carried on in a straight line below any hazard of the region)
        h = self.h(q, self.x, self.z)[self.dead] * self.T
        low = np.maximum(h, 1e-7)
        log = np.log(low) + np.minimum(h - low, 0) / 1e-7
        H = self.H(q, self.x, self.z)
        return float(np.sum(log - np.log(self.T)) - np.sum(H))

    def support(self, q):
        return np.r_[
            self.h(q, self.x, self.z) * self.T, self.H(q, self.x, self.z)
        ]

    def _best(self, shape, about):
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            res = minimize(
                lambda v: -self.log_lik(np.r_[shape, v]),
                about[1:],
                method="SLSQP",
                constraints={
                    "type": "ineq",
                    "fun": lambda v: self.support(np.r_[shape, v]),
                },
                options={"ftol": 1e-13, "maxiter": 300},
            )
        q = np.r_[shape, res.x]
        assert np.min(self.support(q)) > -1e-7
        return q

    def drop_with_no_effect(self, shape, row):
        """Twice the drop in the log-likelihood at a shape with no effect of
        the covariate at ``row``, at the best of what else there is."""
        if row == 0:
            best = self.log_lik(self._best(shape, self.at))
        else:
            best = -minimize_scalar(
                lambda v: -self.log_lik(np.array([shape, v, 0.0])),
                bounds=(self.at[1] - 3, self.at[1] + 3),
                method="bounded",
            ).fun
        return 2 * (self.top - best)

    def _walk(self, way):
        q, step = self.at, 0.1 if self.weibull else 0.4
        while True:
            then = self._best(q[0] + way * step, q)
            if self.log_lik(then) < self.top - self.crit / 2:
                if step < 1e-5:
                    return then[0]
                step /= 4
                continue
            q = then
            self.points.append(q)

    def ends(self, f, *kept):
        size = abs(f(self.at))
        within = [
            self.support,
            lambda q: self.log_lik(q) - self.top + self.crit / 2,
            lambda q: np.array([q[0] - self.range[0], self.range[1] - q[0]]),
            *kept,
        ]
        some = np.linspace(0, len(self.points) - 1, 6).astype(int)
        out = []
        for way in (-1, 1):
            ends = []
            for k in some:
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    res = minimize(
                        lambda q: -way * f(q) / size,
                        self.points[k],
                        method="SLSQP",
                        constraints=[
                            {"type": "ineq", "fun": g} for g in within
                        ],
                        options={"ftol": 1e-13, "maxiter": 300},
                    )
                    if all(np.min(g(res.x)) > -1e-6 for g in within):
                        ends.append(way * f(res.x))
            out.append(way * max(ends))
        return np.array(out)


def _random(name, seed, group, n=30):
    rng = np.random.default_rng(seed)
    z = np.round(rng.uniform(0, 2, n), 2)
    each = np.linspace(0, 60, 60001)
    H0 = (each / 10) ** 2.0
    if name == "Gompertz":
        H0 = 0.05 * np.expm1(0.15 * each) / 0.15
    spent = rng.exponential(size=n)
    x = [each[np.argmax(H0 + 0.03 * k * each >= e)] for k, e in zip(z, spent)]
    x = np.maximum(np.round(x, 2), 0.05)
    end = np.round(rng.uniform(np.median(x), 1.5 * x.max(), n), 2)
    x, c = np.minimum(x, end), (x > end).astype(int)
    if group:
        # The last six are a group of their own, alive at their ages: there is
        # no curvature in its coefficient, and the fit is on the edge
        z = (np.arange(n) >= n - 6).astype(float)
        c[n - 6 :] = 1
    return x, z, c


@pytest.mark.parametrize(
    "name, seed, alpha_ci, group",
    [
        ("Weibull", 21, 0.05, False),
        ("Weibull", 22, 0.2, False),
        ("Weibull", 23, 0.05, True),
        ("Gompertz", 21, 0.05, False),
        ("Gompertz", 22, 0.2, False),
        ("Gompertz", 23, 0.01, True),
    ],
)
def test_every_bound_against_a_search(name, seed, alpha_ci, group):
    x, z, c = _random(name, seed, group)
    model = quietly(FITTERS[name].fit, x, z[:, None], c=c)
    s = _Search(name, model, x, z, c, chi2.ppf(1 - alpha_ci, 1))
    # The end of the covariate's range [0, 2] with the greater hazard: it has
    # a mean
    row = 2.0 if model.params[2] > 0 else 0.0
    t, given = float(np.median(x)), float(np.quantile(x, 0.2))
    tau = float(np.quantile(x, 0.7))
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def mean(q, until):
        edges = until * np.r_[0, 2.0 ** np.arange(-10, 1)]
        size = np.diff(edges)[:, None]
        u = edges[:-1, None] + size * (1 + nodes) / 2
        return float(np.sum(size / 2 * weights * np.exp(-s.H(q, u, row))))

    def least(q):
        # The least hazard there: at 0, or, of one that falls, at the end
        a, b, coef = s.own(q)
        falls = b < 1 if s.weibull else a < 0
        return (coef * row + (0 if s.weibull or falls else b)) * s.T

    def path(q):
        turn = s.H(q, given, 2 - row) - s.H(q, given, row)
        return s.H(q, given + t, row) + turn

    asked = {"alpha_ci": alpha_ci}
    first, second = getattr(sp, name).parameter_names
    pairs = {
        "hf": (
            _lr(model.cb, t, [row], on="hf", **asked),
            s.ends(lambda q: s.h(q, t, row)),
        ),
        "Hf": (
            _lr(model.cb, t, [row], on="Hf", **asked),
            s.ends(lambda q: s.H(q, t, row)),
        ),
        "df": (
            _lr(model.cb, t, [row], on="df", **asked),
            s.ends(lambda q: s.h(q, t, row) * np.exp(-s.H(q, t, row))),
        ),
        first: (
            _lr(model.param_cb, first, **asked),
            s.ends(lambda q: s.own(q)[0]),
        ),
        second: (
            _lr(model.param_cb, second, **asked),
            s.ends(lambda q: s.own(q)[1]),
        ),
        "coef_0": (
            _lr(model.param_cb, "coef_0", **asked),
            s.ends(lambda q: s.own(q)[2]),
        ),
        "cs_cb": (
            _lr(model.cs_cb, t, given, [row], **asked),
            s.ends(
                lambda q: np.exp(s.H(q, given, row) - s.H(q, given + t, row))
            ),
        ),
        "mean": (
            _lr(model.mean_cb, [row], **asked),
            s.ends(lambda q: mean(q, 100 * s.T), least),
        ),
        "rmst": (
            _lr(model.rmst_cb, tau, [row], **asked),
            s.ends(lambda q: mean(q, tau), least),
        ),
    }  # fmt: skip
    turn = [[2 - row], [row]], [0, given]
    if np.isfinite(quietly(model.Hf_tvc, given + t, *turn)).all():
        # (a path through a hazard below 0 at the estimate has no answer)
        got = _lr(model.cb_tvc, given + t, *turn, on="Hf", **asked)
        pairs["cb_tvc"] = got, s.ends(path)
    if pairs["mean"][0][1] == np.inf:
        # A hazard that falls to 0 can leave some that never fail: where the
        # covariate adds none to it
        assert not s.weibull
        assert s.drop_with_no_effect(-0.01, row) < s.crit
        pairs["mean"][1][1] = np.inf
    for what, (got, want) in pairs.items():
        size = want[1] - want[0] if np.isfinite(want[1]) else want[0]
        np.testing.assert_allclose(
            got, want, rtol=0, atol=2e-5 * size, err_msg=what
        )
    # At each end of the quantile, the reach of the cumulative hazard is
    # log 2: some parameters have come to it by then, and none before
    low, high = _lr(model.quantile_cb, 0.5, [row], **asked)
    for end, side in ((low, 1), (high, 0)):
        reach = s.ends(lambda q, t=end: s.H(q, t, row))[side]
        np.testing.assert_allclose(reach, np.log(2), rtol=1e-5)


def test_a_jump_at_a_constant_hazard_hides_no_top_beside_it():
    # The shape of a constant hazard is one of the range's: next to another,
    # and a little higher for the jump there, it left the stretch about it
    # short of the top at -0.08
    places = [-0.26, -0.13, -0.002, 0.0, 0.08]
    over = _Range(places, [None] * 5, [], (-0.3, 0.1), 0.0)
    found = over.about_tops([-2.584, -2.5701, -2.56955, -2.56953, -2.83])
    assert [places[k] for k in found[0]] == [-0.002, 0.0, 0.08]
    assert [places[k] for k in found[1]] == [-0.13, -0.002, 0.08]
    # and one far from it is looked about once
    assert over.about_tops([-2, -1, -2, -3, -4]) == [[0, 1, 2]]


# -- where the range of shapes has no end ----------------------------------


@pytest.mark.parametrize("alpha_ci", [1e-6, 1e-10])
def test_a_range_with_no_end_gives_the_limits(weibull, alpha_ci):
    # With no baseline at all the deviance is 16.19, and as the shape grows
    # it never passes 11.8, short of 23.93: the range has no end either way.
    # Each limit is shown by a point of the region on the way to it.
    data = weibull.data
    x, z = np.ravel(data.x), np.asarray(data.Z)
    n, dead = np.ravel(data.n), np.ravel(data.c) == 0
    crit = chi2.ppf(1 - alpha_ci, 1)
    top = -weibull.neg_ll()

    def deviance(alpha, beta, *coef):
        a, H = z @ coef, (x / alpha) ** beta
        h = beta * H / x + a
        assert np.min(h) >= 0
        return 2 * (top - n[dead] @ np.log(h[dead]) + n @ (H + a * x))

    asked = {"alpha_ci": alpha_ci}
    # A small shape: next to no baseline, and as great a scale as is wished
    flat = 0.0883, 0.0895
    assert deviance(1e300, 1e-2, *flat) < crit
    assert _lr(weibull.param_cb, "beta", **asked).tolist() == [0, np.inf]
    # and with 5% of it spent at once, the 5% quantile is as early as is
    # wished: here before 1e-20
    p, beta = -np.log(0.95), 1e-2
    alpha = 1e-20 * p ** (-1 / beta)
    assert deviance(alpha, beta, *flat) < crit
    assert _lr(weibull.quantile_cb, 0.05, Z, **asked)[0] == 0
    assert _lr(weibull.param_cb, "alpha", **asked)[1] == np.inf
    # A great shape: the baseline is all at the last failure, whose hazard
    # makes up for any effects of the covariates
    last = float(np.max(x))
    effects = 0.5, 0.5
    before = dead & (x < last)
    a = z @ effects
    log_lik = n[before] @ np.log(a[before]) - n @ (a * x) - n[x == last].sum()
    log_lik += np.log(1e300 / last)
    assert 2 * (top - log_lik) < crit
    assert _lr(weibull.cb, 2.0, Z, on="Hf", **asked).tolist() == [0, np.inf]
    # and none is alive past it
    high = _lr(weibull.quantile_cb, 0.5, Z, **asked)[1]
    np.testing.assert_allclose(high, last, rtol=1e-6)


@pytest.mark.parametrize("depth", [1.5, 1.01])
@pytest.mark.parametrize("at", np.linspace(1.5, 7, 12))
def test_a_dip_between_two_steps_ends_the_range(
    weibull, monkeypatch, at, depth
):
    # The range ends where the likelihood is first below the level, however
    # far the steps of the walk have grown where it is level
    region = lr_search(weibull, False)._linear()
    width = 0.3

    def drop(place, crit):
        far = (place - region.here - at) / width
        return 1 - depth * np.exp(-(far**2) / 2)

    monkeypatch.setattr(region, "_drop", drop)
    end = region._end(1.0, region.here + 9, 2.0, [])
    want = at - width * np.sqrt(2 * np.log(depth))
    np.testing.assert_allclose(end - region.here, want, rtol=1e-8)


def _one_group_outlives(ages):
    """Nine failures by 18 and two early censored lives, with a covariate; and
    a group that never failed, alive at ``ages`` after it."""
    x = np.r_[7.1, 9.4, 11.2, 12.5, 13.3, 14.8, 15.9, 17.0, 18.0, 6.0, 9.0]
    c = np.r_[np.zeros(9, int), np.ones(2 + len(ages), int)]
    u = np.r_[1.8, 1.4, 1.6, 0.9, 1.2, 0.7, 0.8, 0.4, 0.5, 1.0, 1.1]
    z = np.r_[np.zeros(11), np.ones(len(ages))]
    u = np.r_[u, np.ones(len(ages))]
    return np.r_[x, ages], np.column_stack([u, z]), c


def test_a_limit_the_slices_do_not_lead_to_is_not_used():
    # The group's coefficient cancels all the hazard that the baseline has by
    # its one age, 21.4, so nothing holds the shape: it can gather the baseline
    # at the last failure, and the likelihood has no highest point. The
    # coefficient runs off with it, which the limits here do not have: what
    # depends on it is not known, and is not given as a number
    x, z, c = _one_group_outlives([21.4, 21.4])
    model = quietly(sp.WeibullAH.fit, x, z, c=c)

    def deviance(alpha, beta, *coef):
        a, H = z @ coef, (x / alpha) ** beta
        h, whole = beta * H / x + a, H + a * x
        assert np.min(h) >= 0 and np.min(whole) >= 0
        log_lik = np.sum(np.log(h[c == 0])) - np.sum(whole)
        return 2 * (-model.neg_ll() - log_lik)

    np.testing.assert_allclose(deviance(*model.params), 0, atol=1e-7)
    region = lr_search(model, True)._linear()
    alpha_ci = 1e-6
    beta, alpha, coef = 60.0, 18.0, 0.07
    group = -((21.4 / alpha) ** beta) * (1 - 1e-12) / 21.4 - coef
    assert group < -1e3
    assert deviance(alpha, beta, coef, group) < chi2.ppf(1 - alpha_ci, 1)
    for name in ("coef_0", "coef_1", "beta"):
        with pytest.warns(RuntimeWarning, match="could not be found"):
            got = np.ravel(
                model.param_cb(name, method="lr", alpha_ci=alpha_ci)
            )
        assert np.isnan(got[1])
    # The other end of the shape is where it was
    assert 0 <= got[0] < model.params[1]
    # A limit is taken for one only where the last slice is next to it
    limit, crit = region._limit(-1.0), chi2.ppf(1 - alpha_ci, 1)
    assert region._known(limit, region.caps[0], crit) is limit
    assert region._known(limit, region.here, crit) is None


def test_no_parameters_with_no_baseline_left_bound_nothing():
    # Centred, a negative effect is a hazard for the group that failed, which
    # the baseline makes up for in the other at its one age, so the shape can
    # grow with no end: but for nothing with no baseline, and a bound past the
    # last age took that for an answer that was not found
    x, z, c = _one_group_outlives([21.4, 21.4])
    x[9] = 21.4
    model = quietly(sp.WeibullAH.fit, x, z[:, 1:], c=c, center=True)
    for alpha_ci in (0.01, 1e-6):
        for call in (model.quantile_cb, model.cb):
            asked = (
                (0.5, [0.0]) if call == model.quantile_cb else (25.0, [0.0])
            )
            got = _lr(call, *asked, alpha_ci=alpha_ci)
            assert not np.any(np.isnan(got)) and got[0] < got[1]


# -- what is said ----------------------------------------------------------


def test_a_local_maximum_says_which_region_it_is(weibull):
    assert weibull.maximum == "local maximum"
    for call in (
        lambda: weibull.cb(2.0, Z, method="lr"),
        lambda: weibull.param_cb("beta", method="lr"),
        lambda: weibull.quantile_cb(0.5, Z, method="lr"),
        lambda: weibull.cs_cb(1.0, 2.0, Z, method="lr"),
        lambda: weibull.cb_tvc(3.0, [Z], xl=[0.0], method="lr"),
    ):
        with pytest.warns(RuntimeWarning, match=AROUND) as said:
            call()
        assert len(said) == 1
        assert "fixed={'beta': value}" in str(said[0].message)


def test_a_fit_with_a_highest_point_says_nothing(weibull):
    data = weibull.data
    held = quietly(
        sp.WeibullAH.fit,
        data.x,
        data.Z,
        c=data.c,
        n=data.n,
        fixed={"beta": 2.6},
    )
    assert held.maximum in PASSED_CHECKS
    lo, hi = np.ravel(no_warnings(held.cb, 2.0, Z, method="lr"))
    assert 0 < lo < hi < 1


def test_a_bound_not_found_is_nan_and_said(weibull, monkeypatch):
    from surpyval.univariate.regression.additive_hazards import _linear_region

    data = weibull.data
    model = quietly(sp.WeibullAH.fit, data.x, data.Z, c=data.c, n=data.n)
    monkeypatch.setattr(
        _linear_region.LinearRegion, "_climb", lambda *args: None
    )
    for call in (
        lambda: model.cb(3.0, Z, method="lr"),
        lambda: model.param_cb("alpha", method="lr"),
        lambda: model.quantile_cb(0.5, Z, method="lr"),
        lambda: model.rmst_cb(3.0, Z, method="lr"),
    ):
        with pytest.warns(RuntimeWarning, match="could not be found"):
            assert np.all(np.isnan(call()))
