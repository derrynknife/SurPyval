"""Proof of the maximum of a Weibull life on two clocks, and with a power
rate of ageing since a service, where units entered late:
:mod:`surpyval.univariate._late_entry_proof`. The seeds were fixed before any
result was seen."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate._equivalence_proof import judge
from surpyval.univariate._late_entry_proof import LateEntry, highest


def _sample(rng, size, late=0.5):
    """Units on two clocks: ages, entries, whether running, starts an hour."""
    rate = rng.choice([0.1, 0.5, 2.0], size)
    entry = np.where(rng.random(size) < late, rng.uniform(1, 10, size), 0.0)
    life = np.sqrt(entry**2 + 400.0 * rng.exponential(1.0, size))
    running = rng.random(size) < 0.3
    running[0] = False
    pace = 1 + 2 * rate
    return life / pace, entry / pace, running, rate


def _rows(rng, size, late=0.5, power=False):
    hours, entry, running, rate = _sample(rng, size, late)
    order = np.argsort(running, kind="stable")
    unit = np.array([hours.max(), (hours * rate).max()])
    failed = int(np.sum(~running))
    return LateEntry(
        np.c_[hours, hours * rate][order] / unit,
        np.c_[entry, entry * rate][order] / unit,
        rng.integers(1, 4, size).astype(float),
        failed,
        rng.uniform(0.2, 3.0, failed) if power else None,
    )


def test_the_likelihood_with_the_scale_taken_out():
    """Against the log-likelihood written out, at the best of many scales."""
    rng = np.random.default_rng(1)
    for power in (False, True):
        rows = _rows(rng, 12, power=power)
        q, s = 0.3, 1.7
        age = (1 - q) * rows.h + q * rows.s
        late = (1 - q) * rows.hl + q * rows.sl
        scales = np.geomspace(0.05, 20, 200001)
        f = slice(None, rows.failed)
        each = (
            rows.R * (np.log(s) - s * np.log(scales))
            + s * rows.nf @ np.log(age[f])
            - scales**-s * (rows.n @ age**s - rows.nl @ late**s)
        )
        if power:
            each += rows.nf @ np.log(((1 - q) + q * rows.w) / age[f])
        found = rows.value(np.array([q]), np.array([s]))[0]
        assert found == pytest.approx(each.max(), abs=1e-6)


@pytest.mark.parametrize("late", [0.3, 1.0])
@pytest.mark.parametrize("power", [False, True])
def test_nowhere_above_the_ceilings(power, late):
    rng = np.random.default_rng([2, int(power), int(10 * late)])
    looked = 0
    with np.errstate(all="ignore"):
        for _ in range(40):
            rows = _rows(rng, int(rng.integers(3, 15)), late, power)
            # Rectangles, wide and narrow
            q0 = rng.uniform(0, 0.9, 8)
            q1 = q0 + (1 - q0) * 10 ** rng.uniform(-3, 0, 8)
            s0 = np.exp(rng.normal(0.5, 1.0, 8))
            s1 = s0 * (1 + 10 ** rng.uniform(-3, 0, 8))
            tops = rows.ceilings(np.column_stack([q0, q1, s0, s1]))
            for _ in range(20):
                u, v = rng.random((2, 8))
                q, s = q0 + u * (q1 - q0), s0 + v * (s1 - s0)
                there = rows.value(q, s)
                assert np.all(there <= tops + 1e-9)
                looked += np.isfinite(tops).sum()
            # and close to it where they are narrow
            narrow = np.column_stack([q0, q0 + 1e-4, s0, s0 * 1.0001])
            near = rows.ceilings(narrow)
            fine = np.isfinite(near)
            assert np.all((near - rows.value(q0, s0))[fine] < 0.05)
            # Shapes below and above
            for s in (0.05, 0.3):
                top = rows.before(s)
                shapes = s * rng.random(30)
                assert np.all(rows.value(rng.random(30), shapes) <= top + 1e-9)
            for s in (8.0, 40.0):
                top = rows.past(q0, q1, s)
                for _ in range(10):
                    q = q0 + rng.random(8) * (q1 - q0)
                    shapes = s / np.maximum(rng.random(8), 0.05)
                    there = rows.value(q, shapes)
                    assert np.all((there <= top + 1e-9) | np.isnan(there))
    assert looked > 3000


def test_a_value_that_is_beaten_is_not_proven():
    rows = _rows(np.random.default_rng(4), 20)
    with np.errstate(all="ignore"):
        q, s = np.meshgrid(
            np.linspace(0.01, 0.99, 60), np.linspace(0.5, 5, 60)
        )
        best = np.nanmax(rows.value(q.ravel(), s.ravel()))
        found = highest(rows, best - 0.01)
        assert found.top is None and found.better is not None
        at = [np.array([v]) for v in found.better]
        assert rows.value(*at)[0] > best - 0.01


@pytest.mark.parametrize("which", ["clocks", "power"])
def test_no_search_beats_a_proven_fit(which):
    rng = np.random.default_rng([5, which == "power"])
    proven = 0
    for turn in range(8):
        size = (8, 25)[turn % 2]
        hours, entry, running, rate = _sample(rng, size)
        c = running.astype(int)
        if which == "clocks":
            clock = sp.SecondaryClock(hours * rate, tl=entry * rate)
            model = sp.WeibullEquivalence.fit(hours, clock, c=c, tl=entry)

            def ages(kappa):
                T, late = (
                    each * (1 + kappa * rate) for each in (hours, entry)
                )
                return T, late, 1 + kappa * rate

        else:
            life, late_at = hours * (1 + 2 * rate), entry * (1 + 2 * rate)
            gaps = rng.choice([2.0, 5.0, 9.0], size)
            services = [np.arange(g, t, g) for g, t in zip(gaps, life)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = sp.WeibullServiceAgeing.fit(
                    life,
                    services,
                    c=c,
                    tl=late_at,
                    rate="power",
                    fixed={"p": 1.0},
                )

            def ages(kappa):
                out = []
                for side in (life, late_at):
                    cuts = [
                        np.diff(np.r_[0.0, q[q < t], t])
                        for q, t in zip(services, side)
                    ]
                    out.append(
                        np.array([np.sum(g + kappa * g**2 / 2) for g in cuts])
                    )
                    if side is life:
                        since = np.array([g[-1] for g in cuts])
                return *out, 1 + kappa * since

        def value(v):
            alpha, beta, kappa = np.exp(v)
            T, late, factor = ages(kappa)
            density = np.log(beta / alpha) + (beta - 1) * np.log(T / alpha)
            rows = np.where(running, 0.0, density + np.log(factor))
            return np.sum(rows - (T / alpha) ** beta + (late / alpha) ** beta)

        if model.maximum != "verified":
            continue
        proven += 1

        def fall(v):
            with np.errstate(all="ignore"):
                out = value(v)
            return -out if np.isfinite(out) else 1e10

        best = max(
            -minimize(
                fall,
                [3.0, 0.7, u],
                method="Nelder-Mead",
                options={"maxiter": 900, "xatol": 1e-8, "fatol": 1e-11},
            ).fun
            for u in (-4.0, -1.0, 1.0, 3.0)
        )
        assert best <= -model.neg_ll() + model.maximum_gap + 1e-8
    assert proven >= 6


def test_units_with_no_starts_yet():
    """A reading of 0 on the second clock, at entry or since: at k = infinity
    those units have an age of 0."""
    rng = np.random.default_rng(6)
    looked = 0
    with np.errstate(all="ignore"):
        for _ in range(60):
            rows = _rows(rng, int(rng.integers(4, 15)))
            none = rng.random(rows.h.size) < 0.3
            none[-1] = False
            rows.s[none] = 0.0
            rows.sl[none[rows.late] | (rng.random(rows.late.size) < 0.3)] = 0.0
            if rows.whole(1):
                continue
            grid = np.meshgrid(
                np.linspace(0, 0.999, 80), np.geomspace(0.1, 9, 80)
            )
            best = np.nanmax(rows.value(*(each.ravel() for each in grid)))
            found = highest(rows, best + 0.5)
            low = rows.before(0.2)
            shapes = 0.2 * rng.random(50)
            assert np.all(rows.value(rng.random(50), shapes) <= low + 1e-9)
            for target in (best, best + 3.0):
                strip = rows.last_strip(1e-6, target)
                if strip is None:
                    continue
                q = 1.0 - 1e-6 * rng.random(200)
                there = rows.value(q, np.geomspace(0.02, 50, 200))
                assert np.all((there <= target + 1e-9) | np.isnan(there))
                looked += 1
            assert found.top is None or found.top >= best - 1e-9
    assert looked > 20


def test_a_proof_stops_at_its_budget():
    """The work allowed at a fit is less than what is allowed on request."""
    rng = np.random.default_rng(7)
    hours, entry, running, rate = _sample(rng, 60)
    clock = sp.SecondaryClock(hours * rate, tl=entry * rate)
    model = sp.WeibullEquivalence.fit(
        hours, clock, c=running.astype(int), tl=entry
    )
    assert model.maximum == "verified"
    found = judge(
        "WeibullEquivalence",
        model.dist,
        model._data,
        np.array(model.params[:2]),
        model.k,
        np.empty(0),
        full=True,
    )
    assert found.gap == model.maximum_gap
    order = np.argsort(running, kind="stable")
    unit = np.array([hours.max(), (hours * rate).max()])
    rows = LateEntry(
        np.c_[hours, hours * rate][order] / unit,
        np.c_[entry, entry * rate][order] / unit,
        np.ones(60),
        int(np.sum(~running)),
    )
    inner = model.k * unit[1] / unit[0]
    at = np.array([inner / (1 + inner)]), np.array([model.params[1]])
    with np.errstate(all="ignore"):
        best = float(rows.value(*at)[0])
        assert highest(rows, best, 1e4).top is None
        assert highest(rows, best).top - best <= 1e-6


def test_the_ceiling_of_the_second_clock_alone():
    """No shape does better there than the ceiling, which is close to the
    best of a fine grid."""
    rng = np.random.default_rng(2042)
    for turn in range(20):
        rows = _rows(rng, int(rng.integers(3, 30)), power=turn % 2 == 1)
        s = np.geomspace(0.01, 100.0, 20001)
        best = np.nanmax(rows.value(np.ones(s.size), s))
        top = rows.at_the_end()
        assert best <= top + 1e-10 * max(1.0, abs(best))
        assert top <= best + 1e-4
