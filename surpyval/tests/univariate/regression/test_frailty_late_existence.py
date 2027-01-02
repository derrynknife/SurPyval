"""Theorem 20's condition asked the long way, of small data: every choice of
the atom that is the largest at the entries of each group, and a linear
programme for each. Held to what ``_late_existence`` answers."""

import itertools

import numpy as np
from scipy.optimize import linprog

from surpyval.univariate.regression.frailty._late_existence import has_maximum


def feasible(ub, eq, bounds):
    """Whether a v that is not 0 meets ub v <= 0 and eq v = 0."""
    d = len(bounds)
    for j in range(d):
        for sign in (1, -1):
            pin = np.zeros((1, d))
            pin[0, j] = 1
            low, high = bounds[j]
            if sign < 0 and low == 0:
                continue
            found = linprog(
                np.zeros(d),
                np.array(ub) if ub else None,
                np.zeros(len(ub)) if ub else None,
                np.vstack([*eq, pin]),
                np.r_[np.zeros(len(eq)), sign],
                bounds=bounds,
            )
            if found.status == 0:
                return True
    return False


def by_hand(x, c, tl, Z, inv, shaped):
    ones = np.ones((len(x), 1))
    exits = np.hstack([ones, Z])
    entries = exits.copy()
    if shaped:
        exits = np.hstack([exits, np.log(x)[:, None]])
        with np.errstate(divide="ignore"):
            entries = np.hstack([entries, np.log(tl)[:, None]])
    d = exits.shape[1]
    bounds = [(None, None)] * d
    if shaped:
        bounds[-1] = (0, None)
    groups = [np.flatnonzero(inv == g) for g in np.unique(inv)]
    # alpha_g is 0, or one of the entry atoms: each has to be reached
    choices = [[None, *[i for i in rows if tl[i] > 0]] for rows in groups]
    for chosen in itertools.product(*choices):
        ub, eq = [], []
        for rows, top in zip(groups, chosen):
            roof = np.zeros(d) if top is None else entries[top]
            ub += [exits[i] - roof for i in rows]
            fails = [i for i in rows if c[i] == 0]
            for f in fails:
                ub.append(-exits[f])
                ub += [exits[i] - exits[f] for i in rows]
        if feasible(ub, eq, bounds):
            return "escapes"
    if shaped:
        ub = [
            exits[i] - exits[f]
            for rows in groups
            for f in rows
            if c[f] == 0
            for i in rows
        ]
        pin = [(None, None)] * (d - 1) + [(1, 1)]
        if (
            linprog(
                np.zeros(d), np.array(ub), np.zeros(len(ub)), bounds=pin
            ).status
            == 0
        ):
            return "gathers"
        if np.all(tl[c == 0] > 0):
            return "none from the start"
    return ""


def drawn(rng, many):
    """Small data sets, some with columns that others make up."""
    for _ in range(many):
        size, held = int(rng.integers(4, 10)), int(rng.integers(2, 5))
        inv = np.unique(rng.integers(0, held, size), return_inverse=True)[1]
        x = rng.integers(2, 12, size).astype(float)
        c = (rng.random(size) < 0.35).astype(float)
        late = rng.random(size) < rng.choice([0.3, 0.7])
        tl = np.where(late, x * rng.choice([0.25, 0.5], size), 0.0)
        Z = rng.integers(-2, 3, (size, int(rng.integers(0, 3)))).astype(float)
        if not np.any(c == 0):
            continue
        yield x, c, tl, Z, inv, bool(rng.random() < 0.5)


def held_to_it(rng, many):
    """How often each was said, by what the definition says (``""`` for a best
    answer)."""
    count = {}
    for x, c, tl, Z, inv, shaped in drawn(rng, many):
        said, _, by = has_maximum(
            x, c, np.ones(x.size), tl, Z, inv, shaped, "gamma"
        )
        hand = by_hand(x, c, tl, Z, inv, shaped)
        assert said is not True or (hand == "" and by == 21), (
            x,
            c,
            tl,
            Z,
            inv,
        )
        key = said, hand
        count[key] = count.get(key, 0) + 1
    return count


def test_it_is_never_said_where_the_definition_says_otherwise():
    count = held_to_it(np.random.default_rng(2026122701), 250)
    assert count[True, ""] >= 50 and count[None, "escapes"] >= 50
    # it asks for a little more than the theorem
    assert count.get((None, ""), 0) <= 0.05 * count[True, ""]
