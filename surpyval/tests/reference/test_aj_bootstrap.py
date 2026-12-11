"""The bootstrap of the Aalen-Johansen estimates (#1637): the ideal
bootstrap, every ordered resample of a tiny sample enumerated, against R.

R's draws cannot be matched (its ``boot`` draws with R's random numbers),
so the reference is the ideal bootstrap (Efron and Tibshirani 1993,
section 6.2): each of the K^K ordered resamples of the K units refitted.
``scripts/reference/reference_r_aj_bootstrap.R`` refits each with R's
``survfit``; here each is refitted by the model's own bootstrap refit
(the function its ``cb(method='bootstrap')`` draws from) and, in exact
arithmetic, by the textbook formulas. The three agree on every resample's
mean and variance, and the percentile interval at a large ``n_boot`` is
the ideal bootstrap's quantiles.
"""

import itertools
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from surpyval import CompetingRisks
from surpyval._bootstrap import Resample
from surpyval.multistate import MultiState

# Printed by scripts/reference/reference_r_aj_bootstrap.R (R 4.3.3,
# survival 3.5.8): (missing, mean, variance) of the ideal bootstrap.
R_VALUES = {
    ("cr", 3.5): (31, 0.19715578539107953, 0.031071419169825955),
    ("cr", 4.5): (31, 0.46477052359405302, 0.066632187159583647),
    ("ms", "ill", 5.0): (0, 0.5, 0.0625),
    ("ms", "dead", 6.5): (0, 0.5, 0.0625),
    ("ms", "ill", 7.5): (65, 0.33507853403141363, 0.034319234670102242),
}

# -- competing risks --------------------------------------------------------

X = [1, 2, 3, 4, 5]
E = ["a", None, "b", "a", None]


def _cif_exact(drawn, t):
    """The Aalen-Johansen incidence of 'a' at ``t`` of the units ``drawn``
    (indices into X, with repeats), in exact arithmetic: the sum over the
    event times of the Kaplan-Meier survival just before, times the
    share of the at-risk failing of 'a' (Aalen 1978). None past the
    resample's last time unless every unit there failed (which settles
    it)."""
    last = max(X[i] for i in drawn)
    if t > last and any(E[i] is None for i in drawn if X[i] == last):
        return None
    S, F = Fraction(1), Fraction(0)
    for u in sorted({X[i] for i in drawn if E[i] is not None}):
        if u > t:
            break
        r = sum(1 for i in drawn if X[i] >= u)
        d = sum(1 for i in drawn if X[i] == u and E[i] is not None)
        d_a = sum(1 for i in drawn if X[i] == u and E[i] == "a")
        F += S * Fraction(d_a, r)
        S *= Fraction(r - d, r)
    return F


def _moments(values):
    kept = [v for v in values if v is not None]
    mean = sum(kept, Fraction(0)) / len(kept)
    var = sum(((v - mean) ** 2 for v in kept), Fraction(0)) / len(kept)
    return len(values) - len(kept), mean, var


@pytest.mark.parametrize("t", [3.5, 4.5])
def test_competing_risks_ideal_bootstrap_matches_r(t):
    model = CompetingRisks.fit(X, E)
    rs = model._resampling()
    every = list(itertools.product(range(5), repeat=5))
    exact = [_cif_exact(drawn, t) for drawn in every]
    missing, mean, var = _moments(exact)
    want = R_VALUES[("cr", t)]
    assert missing == want[0]
    np.testing.assert_allclose(float(mean), want[1], rtol=1e-13)
    np.testing.assert_allclose(float(var), want[2], rtol=1e-12)
    # The model's own refit of each resample is the exact value.
    from surpyval.univariate.competing_risks.nonparametric.competing_risks import (  # noqa: E501
        _table_value,
    )

    k = model.event_idx_map["a"]
    for drawn, value in zip(every, exact):
        counts = np.bincount(drawn, minlength=5)
        table = rs.refit(Resample(counts, np.sort(drawn)))
        got = _table_value(table, "cif", k, model.how, np.array([t]))[0]
        if value is None:
            assert np.isnan(got)
        else:
            assert got == pytest.approx(float(value), rel=1e-14, abs=1e-15)


def _ideal_quantile(values, p):
    """inf{v: G(v) >= p} of the ideal bootstrap distribution G of the
    values not missing, and the distance of ``p`` from G's nearest
    step."""
    kept = [v for v in values if v is not None]
    G = Counter(kept)
    cumulative, steps = Fraction(0), []
    for value in sorted(G):
        cumulative += Fraction(G[value], len(kept))
        steps.append((value, cumulative))
    q = next(v for v, cum in steps if cum >= p)
    return q, min(abs(cum - p) for _, cum in steps)


@pytest.mark.parametrize(
    "t, bound, alpha_ci",
    [(3.5, "two-sided", 0.3), (4.5, "lower", 0.15), (4.5, "upper", 0.3)],
)
def test_competing_risks_percentile_is_the_ideal_quantile(t, bound, alpha_ci):
    # With n_boot = 4999 the (B + 1) p-th smallest refit not missing is
    # the ideal bootstrap's p quantile unless p is near one of G's steps:
    # each level here is at least five standard errors from every step
    # (31 of the 3125 resamples are missing, so ~4950 refits are kept).
    levels = {
        "two-sided": (alpha_ci / 2, 1 - alpha_ci / 2),
        "lower": (alpha_ci,),
        "upper": (1 - alpha_ci,),
    }[bound]
    every = list(itertools.product(range(5), repeat=5))
    exact = [_cif_exact(drawn, t) for drawn in every]
    want = []
    for p in levels:
        q, margin = _ideal_quantile(exact, Fraction(p).limit_denominator(100))
        assert margin >= 5 * np.sqrt(p * (1 - p) / 4900)
        want.append(float(q))
    model = CompetingRisks.fit(X, E)
    got = model.cb(
        t,
        "a",
        alpha_ci=alpha_ci,
        bound=bound,
        method="bootstrap",
        n_boot=4999,
        random_state=7,
    )
    np.testing.assert_allclose(
        np.atleast_1d(got), want, rtol=1e-14, atol=1e-15
    )


# -- multi-state --------------------------------------------------------------

SPELLS = dict(
    x=[2, 6, 3, 8, 4, 7],
    e=["ill", "dead", "ill", None, "dead", None],
    state=["healthy", "ill", "healthy", "ill", "healthy", "healthy"],
    tl=[0, 2, 0, 3, 0, 0],
    i=[1, 1, 2, 2, 3, 4],
)
STATES = ("dead", "healthy", "ill")


def _occupancy_exact(units, t, state):
    """The Aalen-Johansen probability of ``state`` at ``t`` of the units
    ``units`` (subject indices 0-3, with repeats; each copy a unit of its
    own), in exact arithmetic: everyone starts healthy, and the product
    integral of the Nelson-Aalen increments moves them (Aalen and
    Johansen 1978). None past the resample's last time unless every
    unit seen then died (which settles it)."""
    rows = [
        (SPELLS["tl"][j], SPELLS["x"][j], SPELLS["state"][j], SPELLS["e"][j])
        for u in units
        for j in range(6)
        if SPELLS["i"][j] == u + 1
    ]
    last = max(r[1] for r in rows)
    if t > last and any(r[3] != "dead" for r in rows if r[1] == last):
        return None
    p = {s: Fraction(int(s == "healthy")) for s in STATES}
    for time in sorted({r[1] for r in rows if r[3] is not None}):
        if time > t:
            break
        new = dict(p)
        for g in STATES:
            at_risk = sum(1 for r in rows if r[2] == g and r[0] < time <= r[1])
            for h in STATES:
                moves = sum(
                    1 for r in rows if r[2] == g and r[1] == time and r[3] == h
                )
                if moves:
                    flow = p[g] * Fraction(moves, at_risk)
                    new[g] -= flow
                    new[h] += flow
        p = new
    return p[state]


@pytest.mark.parametrize(
    "state, t", [("ill", 5.0), ("dead", 6.5), ("ill", 7.5)]
)
def test_multistate_ideal_bootstrap_matches_r(state, t):
    model = MultiState.fit(**SPELLS)
    rs = model._resampling()
    every = list(itertools.product(range(4), repeat=4))
    exact = [_occupancy_exact(u, t, state) for u in every]
    missing, mean, var = _moments(exact)
    want = R_VALUES[("ms", state, t)]
    assert missing == want[0]
    np.testing.assert_allclose(float(mean), want[1], rtol=1e-13)
    np.testing.assert_allclose(float(var), want[2], rtol=1e-12)
    # The model's own refit of each resample (drawn by subject) is the
    # exact value.
    for units, value in zip(every, exact):
        times = np.bincount(units, minlength=4)
        refit = rs.refit(Resample(times[rs.units], np.asarray(units)))
        got = refit.occupancy(t, state)
        if value is None:
            data = refit._data
            assert t > refit.last
            assert np.any(data.h[data.x == refit.last] != STATES.index("dead"))
        else:
            assert got == pytest.approx(float(value), rel=1e-14, abs=1e-15)
