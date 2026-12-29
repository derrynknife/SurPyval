"""The Laplace draws of a Bayesian fit to panel data, whose likelihoods are
found together (``PanelTarget.log_lik_of_draws``), against one at a time
(``Target.log_lik``)."""

import functools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    _draws,
    parametric_panel,
)
from surpyval.multistate._bounds import rebuild
from surpyval.multistate.panel_bayes import PanelTarget
from surpyval.utils.aliases import is_own

ONE_WAY = [("ok", "worn"), ("ok", "dead"), ("worn", "dead")]
BACK = ONE_WAY + [("worn", "ok")]


def visits(transitions, seed, units=60, Z=False, timed=False):
    """Units moving at constant rates, seen at random times until dead:
    ``timed`` with deaths at their times, every move of some units, and
    visits that found a unit alive only."""
    rng = np.random.default_rng(seed)
    rates = dict(zip(BACK, (0.25, 0.05, 0.2, 0.3)))
    x, s, i, z, kind = [], [], [], [], []
    for u in range(units):
        zu = float(u % 3)
        seen = np.r_[0.0, np.cumsum(rng.exponential(1.5, 6))]
        t, state = 0.0, "ok"
        path = [(0.0, "ok")]
        while state != "dead" and t < seen[-1]:
            out = [m for m in transitions if m[0] == state]
            r = np.array([rates[m] for m in out]) * np.exp(0.3 * zu * Z)
            t += rng.exponential(1.0 / r.sum())
            state = out[rng.choice(len(out), p=r / r.sum())][1]
            path.append((t, state))
        rows = [(v, [b for a, b in path if a <= v][-1], "panel") for v in seen]
        if timed:
            rows = [
                (v, "alive" if v and b != "dead" and u % 4 == 1 else b, k)
                for v, b, k in rows
            ]
            rows += [(a, b, "exact_entry") for a, b in path[1:] if b == "dead"]
            if u % 5 == 0:
                rows += [(a, b, "exact") for a, b in path[1:] if b != "dead"]
            if u % 5 == 2 and path[1][0] > 0.1:
                # (known to have been "ok" all that time)
                rows += [(0.9 * path[1][0], "ok", "exact")]
        rows = sorted(r for r in rows if r[0] <= seen[-1])
        dead = [j for j, r in enumerate(rows) if r[1] == "dead"]
        for v, b, k in rows[: dead[0] + 1] if dead else rows:
            x.append(v)
            s.append(b)
            kind.append(k)
            i.append(u)
            z.append([zu])
    out = dict(x=x, s=s, i=i, transitions=transitions)
    if timed:
        out.update(obstype=kind, censored={"alive": ["ok", "worn"]})
    if Z:
        out["Z"] = np.array(z)
    return out


def target_of(transitions, laws, seed=3, **kw):
    """The target of the maximum-likelihood fit of ``laws`` (each once)."""
    return _target_of(tuple(transitions), tuple(laws), seed, **kw)


@functools.cache
def _target_of(transitions, laws, seed, **kw):
    kind = "model" if kw.get("Z") else "dist"
    fitter = (
        ParametricPanelMultiStateRegression
        if kw.get("Z")
        else ParametricPanelMultiState
    )
    clock = kw.pop("clock", "forward")
    laws = dict(zip(transitions, laws))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PanelTarget(
            fitter.fit(
                **visits(transitions, seed, **kw), **{kind: laws}, clock=clock
            )
        )


def spread(target, n, size, seed=2):
    """``n`` rows of parameters about the fit's, ``size`` apart (in the
    logarithm, of a positive one)."""
    rng = np.random.default_rng(seed)
    theta = np.tile(np.asarray(target.estimates(), float), (n, 1))
    for j, limit in enumerate(target.bounds):
        e = size * rng.normal(size=n)
        theta[:, j] = (
            theta[:, j] * np.exp(e) if limit == (0, None) else theta[:, j] + e
        )
    return theta


def compared(target, theta, rtol=1e-11):
    """The two, no warning of either, and the same where one is infinite."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got, want = target.log_lik_of_draws(theta), target.log_lik(theta)
    assert got.shape == want.shape == (len(np.atleast_2d(theta)),)
    np.testing.assert_allclose(got, want, rtol=rtol)
    return want


WEI, LOGN, EXP, GAM = sp.Weibull, sp.LogNormal, sp.Exponential, sp.Gamma
PH = [sp.WeibullPH, sp.ExponentialPH, sp.LogNormalAFT, sp.ExponentialPH]


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize(
    "transitions, laws",
    [(ONE_WAY, [WEI, EXP, LOGN]), (BACK, [WEI, EXP, GAM, LOGN])],
)
def test_distributions(transitions, laws, timed):
    target = target_of(transitions, laws, timed=timed)
    kinds = set(target.lik.pdata.kind)
    assert kinds == ({0, 1, 2} if timed else {0})
    for size in (0.1, 1.0):
        want = compared(target, spread(target, 30, size))
        assert np.isfinite(want).sum() > 15


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("transitions", [ONE_WAY, BACK])
def test_regressions(transitions, timed):
    target = target_of(transitions, PH, Z=True, timed=timed)
    assert target.lik.n_patterns == 3
    for size in (0.1, 1.0):
        want = compared(target, spread(target, 30, size))
        assert np.isfinite(want).sum() > 15


def test_below_at_and_above_the_size_of_a_piece(monkeypatch):
    target = target_of(BACK, PH, Z=True)
    theta = spread(target, 13, 0.2)
    whole = target.log_lik_of_draws(theta)
    size = target.lik.size()
    assert size == 9 * (
        sum(g.size for g in target.lik.grids) + target.lik.gap_row.size
    )
    sizes = []
    real = type(target.lik).neg_ll_of
    monkeypatch.setattr(
        type(target.lik),
        "neg_ll_of",
        lambda self, many: sizes.append(len(many)) or real(self, many),
    )
    for most in (1, 12, 13, 14):
        monkeypatch.setattr(_draws, "MOST_NUMBERS", most * size)
        sizes.clear()
        got = target.log_lik_of_draws(theta)
        assert max(sizes) == min(most, 13) and sum(sizes) == 13
        np.testing.assert_allclose(got, whole, rtol=1e-13)
    # (a piece of one, however large the grid)
    monkeypatch.setattr(_draws, "MOST_NUMBERS", 1)
    np.testing.assert_allclose(
        target.log_lik_of_draws(theta), whole, rtol=1e-13
    )
    np.testing.assert_allclose(
        target.log_lik_of_draws(theta[3]), whole[3:4], rtol=1e-13
    )


def test_a_draw_with_a_chance_of_0_or_no_law():
    """``-inf`` for those, and the others as if they were not there: a rate
    of 0 where a move was seen, one so large that no unit is left, and
    parameters that are no law's. (Rates of 1e-320 have a logarithm.)"""
    target = target_of(BACK, [EXP] * 4)
    theta = spread(target, 12, 0.2)
    theta[1, 0] = 0.0
    theta[3] = 1e-320
    theta[4, 1] = 1e300
    theta[6, 0] = np.nan
    theta[8, 2] = -1.0
    theta[9, 3] = 0.0
    want = compared(target, theta)
    np.testing.assert_array_equal(
        np.isneginf(want), np.isin(np.arange(12), [1, 4, 6, 8, 9])
    )


def test_a_weibull_law_that_runs_off_is_asked_alone(monkeypatch):
    """Its hazard is lost as nan where ``beta / alpha`` is 0, and found from
    its cumulative hazard (``_the_lost_rates``)."""
    target = target_of(ONE_WAY, [EXP, WEI, EXP])
    theta = spread(target, 5, 0.1)
    theta[2, 1:3] = [1e308, 1e-28]
    alone = []
    real = type(target).log_lik
    monkeypatch.setattr(
        type(target),
        "log_lik",
        lambda self, rows: alone.append(len(rows)) or real(self, rows),
    )
    got = target.log_lik_of_draws(theta)
    assert alone == [1] and np.isfinite(got).all()
    np.testing.assert_allclose(got, target.log_lik(theta), rtol=1e-11)


def test_draws_far_from_an_ordinary_size(monkeypatch):
    """A law takes its logarithms, or cannot, by a choice for the whole of an
    array: a draw that is far off is read alone, and the next to it is as if
    it were not there."""
    target = target_of(ONE_WAY, [sp.WeibullAFT] * 3, Z=True)
    theta = spread(target, 6, 0.1)
    near = target.log_lik_of_draws(theta[[0, 2, 4]])
    theta[1, :3] = [1e305, 1.5, 0.1]
    theta[3, 3:6] = [1e-299, 0.01, -370.0]
    theta[5, 6:9] = [1e-10, 1.0, 200.0]
    many = []
    real = _draws.Together.__call__
    monkeypatch.setattr(
        _draws.Together,
        "__call__",
        lambda self, t, rate: many.append(self.size) or real(self, t, rate),
    )
    got = target.log_lik_of_draws(theta)
    assert set(many) == {3}
    np.testing.assert_allclose(got[[0, 2, 4]], near, rtol=1e-12)
    compared(target, theta)
    # (none of an ordinary size)
    compared(target, theta[[1, 3, 5]])


class _Mine(type(sp.Weibull)):  # type: ignore[misc]
    """A Weibull law of the user's, that takes one draw's numbers."""

    __module__ = "mine"
    refuses = np.inf

    def Hf(self, x, alpha, beta):
        assert np.ndim(alpha) == np.ndim(beta) == 0
        if alpha > self.refuses:
            raise ValueError("not here")
        return super().Hf(x, alpha, beta)

    def hf(self, x, alpha, beta):
        assert np.ndim(alpha) == np.ndim(beta) == 0
        return super().hf(x, alpha, beta)


def test_a_users_own_law(monkeypatch):
    """One draw a call; a draw that it refuses is ``-inf``, the others are
    not."""
    mine = _Mine("Weibull")
    assert not is_own(mine)
    target = target_of(ONE_WAY, [WEI, EXP, mine])
    theta = spread(target, 6, 0.1)
    assert np.isfinite(compared(target, theta)).all()
    alphas = theta[:, target.names.index("worn -> dead: alpha")]
    monkeypatch.setattr(_Mine, "refuses", np.sort(alphas)[-2])
    assert np.isneginf(compared(target, theta)).sum() == 1


@pytest.mark.parametrize("value", [np.inf, np.nan])
def test_a_law_without_a_finite_hazard_at_a_time(monkeypatch, value):
    """No likelihood for the draw that has none at an exact time."""
    target = target_of(
        ONE_WAY, [EXP, EXP, _Mine("Weibull")], timed=True, units=30
    )
    theta = spread(target, 5, 0.1)
    pdata = target.lik.pdata
    at = pdata.x[(pdata.kind == 2) & (pdata.x > 0)]
    alphas = theta[:, target.names.index("worn -> dead: alpha")]
    real = _Mine.hf

    def hf(self, x, alpha, beta):
        out = real(self, x, alpha, beta)
        return np.where(np.isin(x, at) & (alpha == alphas[2]), value, out)

    monkeypatch.setattr(_Mine, "hf", hf)
    want = compared(target, theta)
    np.testing.assert_array_equal(np.isneginf(want), np.arange(5) == 2)
    many = [rebuild(target.mle._models(), row) for row in theta]
    with np.errstate(all="ignore"):
        lost = np.isnan(target.lik.neg_ll_of(many))
    np.testing.assert_array_equal(lost, np.isnan(value) & np.isneginf(want))


def test_the_reset_clock_is_as_it_was(monkeypatch):
    target = target_of(ONE_WAY, [EXP] * 3, clock="reset", units=8)
    monkeypatch.setattr(
        parametric_panel, "Together", lambda *a: pytest.fail("not here")
    )
    theta = spread(target, 4, 0.2)
    np.testing.assert_array_equal(
        target.log_lik_of_draws(theta), target.log_lik(theta)
    )


@pytest.mark.parametrize("Z", [False, True])
def test_a_fit(monkeypatch, Z):
    """The peak bit for bit, the search for it as it was, and the draws'
    weights and the answers to rounding."""
    fitter, kind, laws = (
        (
            ParametricPanelMultiStateRegression,
            "model",
            [sp.ExponentialPH] * 3,
        )
        if Z
        else (ParametricPanelMultiState, "dist", [WEI, EXP, EXP])
    )
    between = sp.prior.between
    law = {"alpha": between(2, 20), "beta": between(0.7, 3)}
    rate = {"failure_rate": between(0.05, 0.6)}
    if Z:
        rate["z0"] = sp.Normal.from_params([0.0, 0.4])
    priors = dict(zip(ONE_WAY, (rate if Z else law, rate, rate)))
    data = visits(ONE_WAY, 5, Z=Z, timed=True)

    def fit():
        return fitter.fit_bayes(
            **data, **{kind: dict(zip(ONE_WAY, laws))}, priors=priors
        )

    rows = []
    real = PanelTarget.log_lik_of_draws
    monkeypatch.setattr(
        PanelTarget,
        "log_lik_of_draws",
        lambda self, t: rows.append(len(t)) or real(self, t),
    )
    new = fit()
    # (the curvature's points, the peak and the two sets of draws)
    size = PanelTarget.laplace_draws
    assert rows.count(size) == 2 and rows[0] > 1 and 1 in rows
    monkeypatch.setattr(
        PanelTarget, "log_lik_of_draws", lambda self, t: self.log_lik(t)
    )
    old = fit()
    assert new.method == old.method == "laplace"
    np.testing.assert_array_equal(
        new.diagnostics["mode"], old.diagnostics["mode"]
    )
    np.testing.assert_allclose(new.params, old.params, rtol=1e-6)
    row = ([1.0],) if Z else ()
    for of in ("occupancy", "occupancy_cri"):
        got, want = (
            getattr(m, of)([1.0, 4.0], *row, "worn") for m in (new, old)
        )
        np.testing.assert_allclose(got, want, rtol=1e-6)
