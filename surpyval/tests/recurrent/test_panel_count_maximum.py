"""What the panel-count fits claim of their maximum: the ceilings of
``_panel_proof`` against working likelihoods written from the rows, on random
samples (seeds fixed before the results were seen)."""

import math
import warnings
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import accumulate

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.recurrent import (
    CauseSpecificPanelCountMCF,
    CauseSpecificPanelCountRegression,
    PanelCountMCF,
    PanelCountRegression,
)
from surpyval.recurrent import _panel_proof as proof
from surpyval.recurrent import panel_count as pc
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

HOWS = ("pseudo", "MLE")


def _panel(rng, units, p=0, events=1.0):
    """Inspections of each unit at whole times, and its counts."""
    x, n, i, Z = [], [], [], []
    beta = np.linspace(-0.6, 0.8, p)
    for unit in range(units):
        k = int(rng.integers(1, 5))
        t = np.sort(rng.choice(np.arange(1.0, 13.0), k, replace=False))
        z = np.round(rng.normal(size=p), 2)
        rate = events * rng.gamma(2.0) / 2.0 * np.exp(z @ beta)
        x += list(t)
        n += list(rng.poisson(rate * np.diff(np.r_[0, t]) * 0.4))
        i += [unit] * k
        Z += [z] * k
    return np.array(x), np.array(n), np.array(i), np.array(Z)


def _log_lik(x, n, i, how, lam, eta):
    """The working log-likelihood, a row at a time: ``lam`` a value at each
    of the times ``1 .. 12``, ``eta`` each row's log ratio."""
    out, before, seen = 0.0, {}, {}
    for t, m, u, e in zip(x, n, i, eta):
        mean = lam[int(t) - 1]
        if how == "MLE":
            mean, before[u] = mean - before.get(u, 0.0), mean
        else:
            seen[u] = m = seen.get(u, 0) + m
        mean = mean * np.exp(e)
        if m > 0:
            if not mean > 0:
                return -np.inf
            out += m * np.log(mean)
        out -= mean
    return out


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("seed", range(5))
def test_no_mean_function_is_above_the_ceiling(how, seed):
    rng = np.random.default_rng([10, seed])
    x, n, i, _ = _panel(rng, 7)
    panel = pc.panel_data(x, i, n)
    counts = proof.counts_of(panel, how)
    ones = np.ones(len(counts.last))
    cells = panel.rel if how == "MLE" else np.arange(panel.grid.size)

    def value(delta):
        lam = np.zeros(panel.grid.size)
        lam[cells] = np.cumsum(delta)
        lam = np.maximum.accumulate(lam)
        at = np.searchsorted(panel.grid, np.arange(1, 13), "right") - 1
        full = np.where(at >= 0, lam[np.maximum(at, 0)], 0.0)
        return _log_lik(x, n, i, how, full, np.zeros(len(x)))

    fitted = np.diff(
        np.r_[0.0, PanelCountMCF.fit(x, n, i, how).mcf_hat[cells]]
    )
    draws = rng.gamma(0.4, 1.0, (400, counts.L))
    best = max(value(fitted), max(map(value, draws)))
    # The ceiling of any steps, good or bad, is over all of them
    for delta in [fitted, *(0.9 * fitted + 0.1 * draws[:20]), *draws[:20]]:
        gap = proof.mean_shortfall(counts, ones, delta)
        assert best <= value(delta) + gap + 1e-9


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("units", [1, 4, 30, 300])
def test_mean_functions_are_proven(how, units):
    for seed in range(4):
        rng = np.random.default_rng([20, seed, units])
        x, n, i, _ = _panel(rng, units, events=[1.0, 0.1, 5.0, 40.0][seed])
        model = PanelCountMCF.fit(x, n, i=i, how=how)
        assert model.maximum == "verified" and model.converged
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
        again = sp.from_dict(model.to_dict())
        assert again.maximum_gap == pytest.approx(model.maximum_gap, abs=1e-12)


@pytest.mark.parametrize("how", HOWS)
def test_no_events_is_a_mean_of_0(how):
    model = PanelCountMCF.fit([2, 5, 3], [0, 0, 0], i=[1, 1, 2], how=how)
    assert (model.maximum, model.maximum_gap) == ("verified", 0.0)
    assert not model.mcf_hat.any()


def test_a_search_that_stops_short_is_taken_to_the_maximum():
    rng = np.random.default_rng(30)
    x, n, i, _ = _panel(rng, 40)
    panel = pc.panel_data(x, i, n)
    best = PanelCountMCF.fit(x, n, i=i).mcf_hat
    ones = np.ones(panel.n_units)
    short, _ = pc._full_mean(panel, ones, tol=1e-3)
    lam = panel.expand(np.cumsum(short))
    counts = proof.counts_of(panel, "MLE")
    assert proof.mean_shortfall(counts, ones, short) > PROVEN_WITHIN
    moved, gap = proof.mean_proof(panel, "MLE", lam)
    assert gap <= PROVEN_WITHIN
    np.testing.assert_allclose(moved, best, atol=1e-6)


def test_the_mean_at_other_inspections_is_not_determined():
    # Nothing is found at 3, by a unit that goes on: any mean there between
    # those at 1 and 6 is as likely
    x, n, i = [1, 3, 6, 6], [2, 0, 0, 4], [1, 1, 1, 2]
    model = PanelCountMCF.fit(x, n, i=i)
    assert model.maximum == "verified"
    rows = (x, n, i, "MLE")

    def value(at_3):
        lam = np.interp(np.arange(1, 13), [1, 6], model.mcf([1, 6]))
        lam[2] = at_3
        return _log_lik(*rows, lam, np.zeros(4))

    low, high = model.mcf([1, 6])
    assert value(low) == pytest.approx(value(0.5 * (low + high)), abs=1e-12)


def _direct(x, n, i, Z, how, start):
    """The highest working likelihood that a general search finds, over the
    logs of the steps at each distinct time and the coefficients."""
    times = np.unique(x).astype(int)

    def neg(u):
        lam = np.zeros(12)
        lam[times - 1] = np.exp(np.clip(u[: len(times)], -40, 10))
        value = _log_lik(x, n, i, how, np.cumsum(lam), Z @ u[len(times) :])
        return -value if np.isfinite(value) else 1e10

    out = minimize(neg, start, method="Powell", options={"maxiter": 60})
    return -float(out.fun)


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("seed", range(3))
def test_no_coefficients_are_above_a_proven_fit(how, p, seed):
    rng = np.random.default_rng([40, seed, p])
    x, n, i, Z = _panel(rng, 9, p)
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = PanelCountRegression.fit(x, Z, n, i=i, how=how)
    if model.maximum == "no finite maximum":
        # Nor is it proven to have one
        assert model.maximum_gap is None
        assert (
            proof.regression_proof(
                model._panel, how, model.params, model.baseline_hat
            )[2]
            is None
        )
        return
    assert model.maximum == "verified" and model.converged
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    lam = np.nan_to_num(
        model.baseline_mcf(np.minimum(np.arange(1, 13), x.max()))
    )
    mine = _log_lik(x, n, i, how, lam, Z @ model.params)
    top = mine + model.maximum_gap + 1e-9
    # beside the fit, and far from it
    for scale in (1e-3, 1e-1, 1.0):
        for _ in range(100):
            beta = model.params + scale * rng.normal(size=p)
            steps = np.diff(np.r_[0.0, lam])
            steps = np.maximum(steps + scale * rng.normal(0, 0.1, 12), 0)
            value = _log_lik(x, n, i, how, np.cumsum(steps), Z @ beta)
            assert not value > top
    times = np.unique(x).astype(int)
    first = np.log(np.diff(np.r_[0.0, lam[times - 1]]) + 0.05)
    found = _direct(x, n, i, Z, how, np.r_[first, np.zeros(p)])
    assert found <= top


@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("units", [12, 60, 400])
def test_regressions_are_proven(how, units):
    for p in (1, 3):
        rng = np.random.default_rng([50, units, p])
        x, n, i, Z = _panel(rng, units, p)
        model = PanelCountRegression.fit(x, Z, n, i=i, how=how)
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN


@pytest.mark.parametrize("how", HOWS)
def test_coefficients_that_stop_short_are_taken_to_the_maximum(how):
    rng = np.random.default_rng(60)
    x, n, i, Z = _panel(rng, 60, 2)
    model = PanelCountRegression.fit(x, Z, n, i=i, how=how)
    start = model.params + [0.05, -0.05]
    beta, lam, gap = proof.regression_proof(
        model._panel, how, start, model.baseline_hat
    )
    assert gap <= PROVEN_WITHIN
    np.testing.assert_allclose(beta, model.params, atol=1e-4)
    np.testing.assert_allclose(lam, model.baseline_hat, rtol=1e-3, atol=1e-9)


def test_a_step_that_the_fit_has_not_is_let_in():
    """The best mean function at one of the points about this fit has a step
    more than the fit's own: held to the fit's it falls 0.0002 short."""
    rng = np.random.default_rng([20, 1, 4, 4])
    rows = []
    for unit in range(20):
        t = np.sort(rng.uniform(1, 20, rng.integers(1, 6)))
        rows.append((unit, t, rng.normal(size=1)))
    rate = [np.exp(-0.5 * z[0]) for _, _, z in rows]
    ends = sum(r * t[-1] ** 1.3 for r, (_, t, _) in zip(rate, rows))
    x, n, i, Z = [], [], [], []
    for r, (unit, t, z) in zip(rate, rows):
        x += list(t)
        n += list(rng.poisson(np.diff(np.r_[0, t**1.3]) * r * 1e4 / ends))
        i += [unit] * len(t)
        Z += [z] * len(t)
    model = PanelCountRegression.fit(x, np.array(Z), n, i=i, how="MLE")
    assert model.maximum == "verified"


def test_the_sums_of_the_ceiling_are_within_their_bounds():
    """Against exact sums, of numbers of very different sizes."""
    rng = np.random.default_rng(75)
    for _ in range(40):
        L, m = int(rng.integers(1, 40)), int(rng.integers(1, 60))
        lo = rng.integers(0, L, m)
        hi = np.array([rng.integers(a, L) for a in lo])
        runs = proof.SharpRuns(lo, hi, L)
        v, w = (
            np.where(rng.random(k) < 0.2, 0.0, 10 ** rng.uniform(-9, 9, k))
            for k in (L, m)
        )
        exact_v, exact_w = ([Fraction(float(a)) for a in b] for b in (v, w))
        found, wrong = runs.sums(v)
        for a, b, one, most in zip(lo, hi, found, wrong):
            true = sum(exact_v[a : b + 1], Fraction(0))
            assert abs(Fraction(float(one)) - true) <= Fraction(float(most))
        found, wrong = runs.cover(w)
        for k, (one, most) in enumerate(zip(found, wrong)):
            held = np.flatnonzero((lo <= k) & (k <= hi))
            true = sum((exact_w[i] for i in held), Fraction(0))
            assert abs(Fraction(float(one)) - true) <= Fraction(float(most))


@pytest.mark.parametrize("how", HOWS)
def test_covariates_that_separate_are_refused_and_never_proven(how):
    x, i = [4.0] * 6, range(6)
    n, Z = [2, 1, 3, 0, 0, 0], [1.0, 1, 1, 0, 0, 0]
    with pytest.raises(NoFiniteMaximumError, match="keeps increasing"):
        PanelCountRegression.fit(x, Z, n, i=i, how=how)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = PanelCountRegression.fit(x, Z, n, i=i, how=how)
    assert (model.maximum, model.maximum_gap) == ("no finite maximum", None)


def test_whether_there_is_a_maximum():
    x, i, n = [4.0, 6, 5, 6], [1, 1, 2, 2], [1, 0, 0, 2]
    assert proof.has_maximum(pc.panel_data(x, i, n), "MLE")[0] is True
    for how in HOWS:
        both = pc.panel_data(x, i, n, [0.0, 0, 1, 1])
        assert proof.has_maximum(both, how)[0] is True
        one = pc.panel_data(x, i, [1, 1, 0, 0], [0.0, 0, 1, 1])
        assert proof.has_maximum(one, how)[0] is False
        # No single best answer, but a ray of them (unit 1 has a mean of 3 at
        # 1 and unit 2 one of 5 at 2 for any beta of log(3 / 5) or more)
        ray = pc.panel_data([1.0, 2], [1, 2], [3, 5], [1.0, 0])
        assert proof.has_maximum(ray, how)[0] is None
        none = pc.panel_data(x, i, [0] * 4, [0.0, 0, 1, 1])
        assert proof.has_maximum(none, how)[0] is True


@pytest.mark.parametrize("how", HOWS)
def test_a_refused_fit_says_there_is_none_only_where_there_is_none(how):
    for x, n, Z, exists in (
        ([5.0, 5], [0, 1], [0.0, 1], False),
        ([1.0, 2], [3, 5], [1.0, 0], None),
    ):
        with fit_anyway(), pytest.warns(UserWarning, match="No "):
            model = PanelCountRegression.fit(x, Z, n, i=[1, 2], how=how)
        assert model.maximum == "no finite maximum"
        assert model.maximum_exists is exists


def test_a_model_of_several_causes_is_as_proven_as_each():
    rng = np.random.default_rng(70)
    x, n, i, Z = _panel(rng, 30, 1)
    other = rng.poisson(0.5, len(x))
    data = {
        "x": np.r_[x, x],
        "n": np.r_[n, other],
        "i": np.r_[i, i],
        "e": ["seal"] * len(x) + ["motor"] * len(x),
    }
    for how in HOWS:
        for model in (
            CauseSpecificPanelCountMCF.fit(**data, how=how),
            CauseSpecificPanelCountRegression.fit(
                Z=np.r_[Z, Z], **data, how=how
            ),
        ):
            assert model.maximum == "verified"
            parts = [m.maximum_gap for m in model.models.values()]
            assert model.maximum_gap == sum(parts) <= 2 * PROVEN_WITHIN


@pytest.mark.parametrize("how", HOWS)
def test_a_fit_that_is_not_proven_does_not_say_so(how, monkeypatch):
    """``"verified"`` comes from the proof alone."""
    rng = np.random.default_rng(76)
    x, n, i, Z = _panel(rng, 20, 1)
    monkeypatch.setattr(pc, "mean_proof", lambda panel, how, lam: (lam, None))
    monkeypatch.setattr(
        pc, "regression_proof", lambda panel, how, b, lam: (b, lam, None)
    )
    for model in (
        PanelCountMCF.fit(x, n, i=i, how=how),
        PanelCountRegression.fit(x, Z, n, i=i, how=how),
    ):
        assert model.maximum in ("not proven", "unverified")
        assert model.maximum_gap is None


def test_a_mean_function_that_is_short_of_the_maximum_is_not_proven():
    """The pseudo-likelihood's answer, held to it: another is not within the
    limit, and nothing takes it there."""
    rng = np.random.default_rng(77)
    x, n, i, _ = _panel(rng, 20, 1)
    model = PanelCountMCF.fit(x, n, i=i, how="pseudo")
    for off, near in ((1.0, True), (1.01, False)):
        lam, gap = proof.mean_proof(
            model._panel, "pseudo", off * model.mcf_hat
        )
        assert (gap is not None) == near


def test_a_panel_model_pickled_before_there_was_a_maximum():
    rng = np.random.default_rng(78)
    x, n, i, Z = _panel(rng, 20, 1)
    for model in (
        PanelCountMCF.fit(x, n, i=i),
        PanelCountRegression.fit(x, Z, n, i=i),
    ):
        old = type(model).__new__(type(model))
        old.__dict__.update(model.__dict__)
        del old.__dict__["maximum"], old.__dict__["maximum_gap"]
        assert (old.maximum, old.maximum_gap) == ("unknown", None)


@pytest.mark.parametrize("how", HOWS)
def test_the_ceiling_is_never_below_its_formula(how):
    """The shortfall of a mean function, against the same in 50 digits, where
    it is next to nothing and rounding is all there is."""
    rng = np.random.default_rng(79)
    for _ in range(60):
        x, n, i, _ = _panel(rng, 12, 1)
        n = n * 10 ** int(rng.integers(0, 6))
        model = PanelCountMCF.fit(x, n, i=i, how=how)
        counts = proof.counts_of(model._panel, how)
        at = model._panel.rel if how == "MLE" else np.arange(counts.L)
        delta = np.diff(np.r_[0.0, model.mcf_hat[at]])
        w = np.ones(len(counts.last))
        found = proof.mean_shortfall(counts, w, delta)
        with localcontext() as context:
            context.prec = 50
            steps = [Decimal(float(d)) for d in delta]
            before = list(accumulate(steps, initial=Decimal(0)))
            G = [Decimal(0)] * counts.L
            for a, b, m in zip(counts.lo, counts.hi, counts.n):
                share = Decimal(float(m)) / (before[b + 1] - before[a])
                for k in range(a, b + 1):
                    G[k] += share
            R = [int(np.sum(counts.last >= k)) for k in range(counts.L)]
            events = Decimal(float(np.sum(counts.n)))
            left = sum((r * d for r, d in zip(R, steps)), Decimal(0))
            most = max(g / r for g, r in zip(G, R))
            true = events * most.ln() + left - events
        assert Decimal(found) >= true
        assert found <= float(true) + 1e-13 * float(events) + 1e-15


@pytest.mark.parametrize("how", HOWS)
def test_coefficients_a_little_off_are_below_the_best_by_the_gap_at_most(how):
    """The ceiling at coefficients some 0.0003 standard errors from the best
    holds the best, which is higher by about half the square of that."""
    rng = np.random.default_rng(83)
    x, n, i, Z = _panel(rng, 60, 2)
    model = PanelCountRegression.fit(x, Z, n, i=i, how=how)
    panel = model._panel
    counts = proof.counts_of(panel, how)
    by_unit = (panel.Z - panel.Z.mean(axis=0)) / panel.Z.std(axis=0)
    mle = how == "MLE"
    of, total = (
        (by_unit, panel.total)
        if mle
        else (
            by_unit[panel.unit],
            panel.N,
        )
    )

    def at(b, near, curved):
        return proof._profile(counts, of, total, b, how, near, curved)

    def height(b, p):
        mean = counts.sharp_runs.sums(p.delta)[0]
        return math.fsum(
            [*(counts.n * np.log(mean)), *(total * (of @ b)), *-p.mean]
        )

    b = model.params * panel.Z.std(axis=0)
    cells = panel.rel if mle else np.arange(counts.L)
    base = np.exp(panel.Z.mean(axis=0) @ model.params)
    near = np.diff(np.r_[0.0, model.baseline_hat[cells] * base])
    p = at(b, near, True)
    for _ in range(30):
        b = b + np.linalg.solve(p.bend, p.slope)
        p = at(b, p.delta, True)
    off = b + 3e-4 * proof.inverse_root(p.bend) @ np.array([0.6, 0.8])
    q = at(off, p.delta, True)
    gap = proof._ceiling(at, off, q, of, total)
    short = height(b, p) - height(off, q)
    assert short == pytest.approx(0.5 * 3e-4**2, rel=0.1)
    assert short <= gap <= PROVEN_WITHIN
