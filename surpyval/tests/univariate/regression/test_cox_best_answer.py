"""When Cox's partial likelihood has a highest point, and one only: the
conditions of ``docs/proofs/cox.rst`` against the likelihood itself, in
fractions, and against what ``CoxPH.fit`` says of the same data."""

import warnings
from fractions import Fraction
from itertools import combinations
from math import atan2, gcd

import numpy as np
import pytest

from surpyval import CoxPH
from surpyval.utils.no_maximum import NoFiniteMaximumError

TIES = ("breslow", "efron", "kalbfleisch-prentice", "exact")
LEVEL_TIES = ("breslow", "efron")


def events(x, c, tl, strata):
    """``(deaths, survivors)`` of every event, as rows."""
    out = []
    for s in np.unique(strata):
        here = strata == s
        for t in np.unique(x[here & (c == 0)]):
            risk = here & (tl < t) & (x >= t)
            dead = risk & (x == t) & (c == 0)
            out.append((np.flatnonzero(dead), np.flatnonzero(risk & ~dead)))
    return out


def likelihood(v, X, sets, ties):
    """The partial likelihood where a row's hazard is ``X ** v``, with whole
    numbers ``v`` and a rational ``X``: exactly."""
    risk = [Fraction(X) ** int(value) for value in v]
    out = Fraction(1)
    for dead, alive in sets:
        D, S = [risk[i] for i in dead], [risk[i] for i in alive]
        m, d, s = len(D), sum(D), sum(S, Fraction(0))
        if ties in LEVEL_TIES:
            for j, r in enumerate(D):
                share = Fraction(j, m) if ties == "efron" else 0
                out *= r / (s + (1 - share) * d)
        elif not S:
            continue
        elif ties == "exact":
            # That the deaths come before the first of the others
            out *= sum(
                (-1) ** k * s / (s + sum(group))
                for k in range(m + 1)
                for group in combinations(D, k)
            )
        else:
            product = Fraction(1)
            for r in D:
                product *= r
            # The sum over the groups of m at risk, one row after another
            groups = [Fraction(1)] + [Fraction(0)] * m
            for r in D + S:
                for k in range(m, 0, -1):
                    groups[k] += r * groups[k - 1]
            out *= product / groups[m]
    return out


def rises_and_level(v, sets, ties):
    """Whether no event's term falls along the direction with the values
    ``v``, and whether none moves (Theorems 1 to 3 of the page)."""
    never_falls = moves_none = True
    for dead, alive in sets:
        both = np.r_[dead, alive]
        if ties in LEVEL_TIES:
            never_falls &= v[dead].min() == v[both].max()
        elif len(alive):
            never_falls &= v[dead].min() >= v[alive].max()
        else:
            continue
        moves_none &= v[both].min() == v[both].max()
    return bool(never_falls), bool(moves_none)


def sample(s, columns):
    """A few units with whole-number covariates; half of the samples have
    late entries, a third two strata and a fifth counts."""
    r = np.random.default_rng([1401, s])
    n = int(r.integers(4, 11))
    x = r.integers(1, int(r.integers(3, 9)), n) * 1.0
    Z = r.integers(0, int(r.integers(2, 5)), (n, columns))
    c = (r.random(n) < r.choice([0, 0.3, 0.6])).astype(int)
    tl = np.zeros(n)
    if s % 2:
        tl = np.where(r.random(n) < 0.4, np.floor(x * r.random(n)), 0.0)
    strata = r.integers(0, 2, n) if s % 3 == 0 else np.zeros(n, int)
    count = r.integers(1, 3, n) if s % 5 == 0 else np.ones(n, int)
    return x, Z, c, count, np.minimum(tl, x - 1), strata


def test_the_ends_of_a_line_are_as_the_condition_says():
    """Far out on a line the likelihood rises, falls or stays by the
    condition, and its log curves down unless the line is level."""
    far, further = Fraction(2) ** 200, Fraction(2) ** 201
    seen = set()
    for s in range(300):
        x, Z, c, count, tl, strata = sample(s, 1)
        rows = np.repeat(np.arange(x.size), count)
        v = Z[rows, 0]
        sets = events(x[rows], c[rows], tl[rows], strata[rows])
        for ties in TIES:
            for way in (v, -v):
                never_falls, level = rises_and_level(way, sets, ties)
                one, two = (
                    likelihood(way, X, sets, ties) for X in (far, further)
                )
                assert (two >= one) == never_falls
                assert (two == one) == level
                seen.add((ties, never_falls, level))
            left, middle, right = (
                likelihood(v, X, sets, ties)
                for X in (Fraction(1, 2), Fraction(3, 2), Fraction(9, 2))
            )
            assert left * right <= middle**2
            assert (left * right == middle**2) == level
    # rises for ever, stays and falls, with every way of ties
    assert len(seen) == 3 * len(TIES)


def test_a_case_outside_its_risk_set_counts_with_the_others():
    """Self-Prentice's pseudo-likelihood: a case is compared with the
    subcohort at risk and is not among them, so one can gain what another
    loses, and it is the sum over the cases that decides (Theorem 5)."""
    far, further = Fraction(2) ** 200, Fraction(2) ** 201
    alone, together = 0, 0
    for s in range(300):
        x, Z, c, _, _, _ = sample(6 * s + 2, 1)
        c[0] = 0
        v = Z[:, 0].astype(int)
        inside = np.random.default_rng([1402, s]).random(x.size) < 0.6
        inside[np.argmax(x)] = True
        cases = [
            (i, np.flatnonzero(inside & (x >= x[i])))
            for i in np.flatnonzero(c == 0)
        ]
        for way in (v, -v):
            short = [int(way[i] - way[risk].max()) for i, risk in cases]
            level = sum(short) == 0 and all(
                np.ptp(way[risk]) == 0 for _, risk in cases
            )

            def value(X):
                out = Fraction(1)
                for i, risk in cases:
                    out *= X ** int(way[i]) / sum(
                        X ** int(k) for k in way[risk]
                    )
                return out

            one, two = value(far), value(further)
            assert (two >= one) == (sum(short) >= 0)
            assert (two == one) == level
            rises = sum(short) >= 0 and not level
            alone += rises and min(short) >= 0
            together += rises and min(short) < 0
    assert alone > 20 and together > 20


def directions(Z, sets):
    """Every direction in the plane on which two rows at risk together are
    level, those at right angles, and one between each two neighbours."""
    found = set()
    for dead, alive in sets:
        both = np.r_[dead, alive]
        for i in both:
            for j in both:
                a, b = (int(value) for value in Z[i] - Z[j])
                if a or b:
                    g = gcd(a, b)
                    a, b = a // g, b // g
                    found |= {(-b, a), (b, -a), (a, b)}
    found = sorted(found, key=lambda d: atan2(d[1], d[0]))
    between = [
        (p[0] + q[0], p[1] + q[1])
        for p, q in zip(found, found[1:] + found[:1])
    ]
    return [np.array(d) for d in found + between if any(d)]


@pytest.mark.parametrize("ties", TIES)
def test_the_fit_asks_exactly_this(ties):
    """``CoxPH.fit`` refuses the data with a direction along which the
    likelihood rises for ever and no others, proves the rest to be at the
    maximum, and leaves out as many coefficients as there are level
    directions."""
    refused = 0
    for s in range(120):
        x, Z, c, count, tl, strata = sample(s, 2)
        if not np.any(c == 0):
            continue
        rows = np.repeat(np.arange(x.size), count)
        sets = events(x[rows], c[rows], tl[rows], strata[rows])
        runs_off = any(
            never_falls and not level
            for never_falls, level in (
                rises_and_level(Z[rows] @ d, sets, ties)
                for d in directions(Z[rows], sets)
            )
        )
        apart = [
            Z[rows][i] - Z[rows][both[0]]
            for dead, alive in sets
            if ties in LEVEL_TIES or len(alive)
            for both in [np.r_[dead, alive]]
            for i in both
        ]
        told = np.linalg.matrix_rank(np.array(apart)) if apart else 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            keywords = {"c": c, "n": count, "tl": tl, "tie_method": ties}
            if s % 3 == 0:
                keywords["strata"] = strata
            if runs_off:
                refused += 1
                with pytest.raises(NoFiniteMaximumError):
                    CoxPH.fit(x, Z, **keywords)
                continue
            model = CoxPH.fit(x, Z, **keywords)
        assert model.maximum == "verified", s
        assert np.isnan(model.params).sum() == 2 - told, s
    assert refused > 20


def test_the_examples_of_the_page():
    """The deaths above the survivors but not level; everyone at risk
    failing at once; a covariate that varies, but not among units at risk
    together at a failure."""
    tied = ([2, 2, 5, 6], [[3], [2], [1], [0]], [0, 0, 1, 1])
    for ties in LEVEL_TIES:
        model = CoxPH.fit(tied[0], tied[1], c=tied[2], tie_method=ties)
        assert model.maximum == "verified"
    for ties in ("kalbfleisch-prentice", "exact"):
        with pytest.raises(NoFiniteMaximumError):
            CoxPH.fit(tied[0], tied[1], c=tied[2], tie_method=ties)

    for ties in LEVEL_TIES:
        model = CoxPH.fit([1, 1], [[1], [0]], tie_method=ties)
        assert model.params == pytest.approx([0.0], abs=1e-12)
    for ties in ("kalbfleisch-prentice", "exact"):
        with pytest.warns(UserWarning, match="cannot be estimated"):
            model = CoxPH.fit([1, 1], [[1], [0]], tie_method=ties)
        assert np.isnan(model.params[0])

    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = CoxPH.fit([1, 2, 3], [[1], [0], [0]], c=[1, 0, 0])
    assert np.isnan(model.params[0])


def test_a_lasso_can_have_a_segment_of_best_answers():
    """The same covariate twice: with a lasso alone only the sum of the two
    coefficients counts, and a part of ridge makes them equal."""
    x = [1, 2, 3, 4, 5, 6]
    Z = np.array([[2, 0, 3, 1, 0, 1]] * 2).T
    keywords = {"x": x, "Z": Z, "penalizer": 0.05}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lasso = CoxPH.fit(l1_ratio=1.0, **keywords)
        both = CoxPH.fit(l1_ratio=0.5, **keywords)
    a, b = lasso.params
    assert a > 0 and b > 0

    def objective(beta, ratio):
        beta = np.asarray(beta, dtype=float)
        penalty = ratio * np.abs(beta).sum() + (1 - ratio) / 2 * beta @ beta
        return negative_log(x, Z, beta) / 6 + 0.05 * penalty

    here = objective([a, b], 1.0)
    for other in ([a + b, 0.0], [0.0, a + b], [(a + b) / 3, 2 * (a + b) / 3]):
        assert objective(other, 1.0) == pytest.approx(here, abs=1e-14)
    a, b = both.params
    assert a == pytest.approx(b, abs=1e-6)
    assert objective([a, b], 0.5) < objective([a + b, 0.0], 0.5) - 1e-5


def negative_log(x, Z, beta):
    """The negative log partial likelihood of failures at distinct ages in
    order of age."""
    eta = np.asarray(Z, dtype=float) @ beta
    return -sum(eta[i] - np.log(np.exp(eta[i:]).sum()) for i in range(len(x)))
