"""Whether a frailty fit to units inspected has a best answer
(``frailty/_inspected_existence.py``), against the definitions written out as
linear programmes of their own, and against the likelihood far out. The seeds
were fixed before the results were seen."""

import numpy as np
import pytest
from scipy.optimize import linprog, minimize

import surpyval as sp
from surpyval.univariate.regression.frailty import _inspected_existence as ie
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def ask(x, c, inv, Z=None, shaped=True, family="gamma"):
    x = np.array([v if np.ndim(v) else (v, v) for v in x], dtype=float)
    Z = np.zeros((len(x), 0)) if Z is None else np.asarray(Z, dtype=float)
    out = ie.has_maximum(
        x, np.array(c), np.ones(len(x)), Z, np.array(inv), shaped, family
    )
    return out[0], out[2]


def test_a_separating_direction():
    """Units with the covariate failed early, and the others late."""
    x, c = [(1, 2), (1, 2), (3, 4), (3, 4)], [2, 2, 2, 2]
    Z = [[1], [1], [0], [0]]
    assert ask(x, c, [0, 1, 0, 1], Z) == (False, 16)
    # with the ages overlapping there is one
    x = [(1, 4), (3, 5), (2, 3), (4, 6), (1, 2), (5, 7)]
    Z = [[1], [0], [1], [0], [0], [1]]
    inv = [0, 1, 0, 1, 0, 1]
    assert ask(x, [2] * 6, inv, Z, family="inverse_gaussian") == (True, 18)
    # (the units of each group have an age in common: a frailty explains them)
    assert ask(x, [2] * 6, inv, Z) == (None, 0)


def test_what_a_frailty_alone_explains():
    """The two units of each group failed in the same interval: groups that
    differ, and nothing within them."""
    x = [(1, 2), (1, 2), (5, 6), (5, 6), (9, 10), (9, 10)]
    inv = [0, 0, 1, 1, 2, 2]
    assert ask(x, [2] * 6, inv) == (None, 0)
    # the inverse Gaussian has one all the same
    assert ask(x, [2] * 6, inv, family="inverse_gaussian") == (True, 18)
    # one group whose units differ is enough for the Weibull
    x[5] = (3, 4)
    assert ask(x, [2] * 6, inv) == (True, 17)


def test_a_covariate_can_gather():
    """In every group the unit with the covariate failed first, and dividing
    its ages by 1.5 to 1.6 puts it beside the other: that and the frailties
    explain all, as the shape grows. The groups overlap, so nothing
    separates."""
    x = [(1, 2), (3, 4), (3, 4), (5, 6), (5, 6), (7, 8), (2, 4), (1, 3)]
    inv = [0, 0, 1, 1, 2, 2, 3, 3]
    Z = [[1], [0], [1], [0], [1], [0], [0], [0]]
    assert ask(x, [2] * 8, inv, Z) == (None, 0)
    # one that is the same within each group can't
    Z = [[1], [1], [0], [0], [1], [1], [0], [0]]
    assert ask(x, [2] * 8, inv, Z) == (True, 17)


def test_a_covariate_can_gather_without_a_shape():
    """The unit with the covariate was found failed and the other of its group
    was running. Two units of groups of their own keep it from separating."""
    x, c, inv = [(2, 2), (3, 3), (4, 4), (1, 1)], [-1, 1, 1, -1], [0, 0, 1, 2]
    Z = [[1], [0], [1], [0]]
    assert ask(x, c, inv, Z, shaped=False) == (None, 0)
    assert ask(x, c, inv, shaped=False) == (True, 17)


def test_what_is_not_known():
    # (a law that lies between 5 and 6 explains these: there is none)
    x = [(4, 4), (5, 5), (6, 6), (7, 7)]
    assert ask(x, [1, 1, -1, -1], [0, 1, 0, 1]) == (False, 16)
    running, found = [(4, 4), (7, 7)], [(6, 6), (5, 5)]
    # looked at once: a Weibull's shape can fall to 0, an Exponential has none
    x, c = running + found, [1, 1, -1, -1]
    assert ask(x, c, [0, 1, 0, 1])[0] is None
    assert ask(x, c, [0, 1, 0, 1], shaped=False)[0] in (True, None)
    # no group with both
    x, c = [(1, 2), (3, 4), *found], [2, 2, -1, -1]
    assert ask(x, c, [0, 0, 1, 1], family="inverse_gaussian")[0] is None
    assert ask(running + found, c=[1, 1, -1, -1], inv=[0, 0, 1, 1])[0] is None
    assert ask(x, c, [0, 0, 1, 1], family="positive_stable") == (None, 0)


def test_separation_is_asked_first():
    """Units each looked at once: a Weibull's shape may fall to 0, and where a
    covariate separates them there is none all the same."""
    x, c = [(4, 4), (5, 5), (3, 3), (2, 2)], [1, 1, -1, -1]
    Z = [[0], [0], [1], [1]]
    assert ask(x, c, [0, 1, 0, 1], Z) == (False, 16)


def test_an_exponential_with_a_failure_in_every_held_group():
    """Theorem 17a: no direction needs asking. A covariate gathers here."""
    x = [(2, 2), (3, 3), (4, 4), (1, 1), (5, 5), (1, 3)]
    c, inv = [0, 1, 1, 0, 1, 2], [0, 0, 1, 2, 2, 3]
    Z = [[1], [0], [1], [0], [1], [0]]
    known = ask(x[:5], c[:5], inv[:5], Z[:5], shaped=False)
    assert known == (True, "17a")
    # an interval alone in its group is held, and has none
    assert ask(x, c, inv, Z, shaped=False)[1] != "17a"


def test_columns_that_the_levels_make_up():
    inv = np.array([0, 0, 1, 1, 2, 2])
    level = np.array([0.1, 0.1, 0.7, 0.7, 0.2, 0.2])
    own = np.array([0.3, 0.6, 0.1, 0.9, 0.4, 0.5])
    # (0.1 + 0.2 is not 0.3 in floats, and is one in the decimals written)
    both = np.round(level + own, 1)
    Z = np.column_stack([level, own, both, own**2])
    assert ie._own_columns(Z, inv).tolist() == [1, 3]


def gathers(low, high, Z, inv, shaped):
    """By the definition: a number for each held group, at or above its
    floors and at or below its roofs in ``v'y``, for a ``v`` that is not one
    that moves every group's rows alike."""
    exact, has_low, has_high = low == high, low > 0, high < np.inf
    held = [
        g
        for g in np.unique(inv)
        if exact[inv == g].any()
        or (has_low[inv == g].any() and has_high[inv == g].any())
    ]
    rows, apart = [], []
    p = Z.shape[1] + shaped

    def row(i, age):
        return np.r_[[np.log(age)] if shaped else [], Z[i]]

    for k, g in enumerate(held):
        level = np.eye(len(held))[k]
        ys = []
        for i in np.flatnonzero(inv == g):
            if has_low[i]:
                rows.append(np.r_[row(i, low[i]), -level])
                ys.append(row(i, low[i]))
            if has_high[i]:
                rows.append(np.r_[-row(i, high[i]), level])
                ys.append(row(i, high[i]))
        apart += [y - ys[0] for y in ys[1:]]
    if shaped:
        apart.append(np.eye(p)[0])
    if p == 0 or not held:
        return False
    A, apart = np.array(rows), np.array(apart).reshape(-1, p)
    least = 0.0 if shaped else -1.0
    bounds = [(least, 1.0)] + [(-1.0, 1.0)] * (p - 1)
    bounds = bounds[:p] + [(None, None)] * len(held)
    for a in apart:
        for sign in (1.0, -1.0):
            cost = np.r_[-sign * a, np.zeros(len(held))]
            res = linprog(cost, A, np.zeros(len(A)), bounds=bounds)
            if res.status == 0 and -res.fun > 1e-7:
                return True
    return False


def data(seed):
    rng = np.random.default_rng([2026122609, seed])
    G, m = int(rng.integers(2, 6)), int(rng.integers(1, 4))
    inv = np.repeat(np.arange(G), m)
    k = int(rng.integers(0, 3))
    Z = rng.integers(0, 3, (G * m, k)).astype(float)
    at = rng.integers(1, 6, G * m).astype(float)
    kind = rng.choice([0, 1, -1, 2], G * m, p=[0.2, 0.2, 0.1, 0.5])
    low = np.where(kind == -1, 0.0, at)
    wide = at + rng.integers(1, 3, G * m)
    high = np.select([kind == 1, kind == 2], [np.inf, wide], at)
    x = np.column_stack([np.where(kind == -1, high, low), high])
    x[kind == 1, 1] = low[kind == 1]
    return x, kind, Z, inv, low, high


def test_gathering_against_its_definition():
    """300 samples of whole ages and covariates, with ties and with levels
    that repeat: never a maximum where the definition gathers, and nearly
    always one where it does not."""
    said, could = 0, 0
    for seed in range(300):
        x, c, Z, inv, low, high = data(seed)
        # (as the fits: without the columns that a constant makes up)
        Z = Z[:, ie._own_columns(Z, np.zeros(len(Z), dtype=int))]
        for shaped in (True, False):
            known, _, by = ie.has_maximum(
                x, c, np.ones(len(x)), Z, inv, shaped, "gamma"
            )
            if by == "17a":
                assert not shaped
            if by == 17:
                assert not gathers(low, high, Z, inv, shaped), seed
                said += 1
            elif known is None:
                apart = ie.has_maximum(
                    x,
                    c,
                    np.ones(len(x)),
                    Z,
                    inv,
                    shaped,
                    "inverse_gaussian",
                )
                if apart[0] and not gathers(low, high, Z, inv, shaped):
                    could += 1
    assert said > 60
    assert could <= 0.1 * said


def best_at(theta, low, high, Z, inv, starts):
    """The best log-likelihood at a variance, a Weibull with a gamma, by
    products of intervals written out as sums of exponentials."""
    G, k = inv.max() + 1, 1 / theta

    def f(v):
        b, eta = np.exp(v[1]), v[0] + Z @ v[2:]
        out = 0.0
        for g in range(G):
            rows = np.flatnonzero(inv == g)
            sums = [(1.0, 0.0)]
            for i in rows:
                A = np.exp(eta[i]) * low[i] ** b if low[i] > 0 else 0.0
                new = [(s, H + A) for s, H in sums]
                if high[i] < np.inf:
                    B = np.exp(eta[i]) * high[i] ** b
                    new += [(-s, H + B) for s, H in sums]
                sums = new
            P = sum(s * np.exp(-k * np.log1p(theta * H)) for s, H in sums)
            out += np.log(max(P, 1e-300))
        return -out

    return max(
        -minimize(f, s, method="Nelder-Mead", options={"maxiter": 2000}).fun
        for s in starts
    )


def test_the_likelihood_falls_where_it_is_said_to():
    """Far out the best log-likelihood falls by half a log for each doubling
    or so where there is a best answer, and tends to a number where only a
    frailty orders the units."""
    x = [(1, 2), (1, 2), (5, 6), (5, 6), (9, 10), (3, 4)]
    inv = np.array([0, 0, 1, 1, 2, 2])
    Z = np.zeros((6, 0))
    starts = [np.array([-b, np.log(b)]) for b in (1.0, 4.0, 20.0)]
    low, high = np.array(x, dtype=float).T
    assert ask(x, [2] * 6, inv) == (True, 17)
    far = [best_at(t, low, high, Z, inv, starts) for t in (5.0, 50.0, 500.0)]
    assert np.all(np.diff(far) < -1.0)


@pytest.mark.parametrize("family", ["gamma", "lognormal"])
@pytest.mark.parametrize("dist", [sp.Weibull, sp.Exponential])
def test_the_fits_say_it(family, dist):
    rng = np.random.default_rng([2026122610])
    inv = np.repeat(np.arange(8), 3)
    u = rng.gamma(1, 1, 8)[inv]
    low = np.floor(5 * rng.exponential(1, 24) / u)
    model = FrailtyFitter.create(dist, family).fit(
        np.column_stack([low, low + 1]), groups=inv
    )
    assert model.maximum_exists is True
    assert model.maximum != "verified"
    check = model.maximum_check()
    assert check.status in ("exists", "proven") and check.maximum_exists
    # with late entry nothing is said
    late = FrailtyFitter.create(dist, family).fit(
        np.column_stack([low + 1, low + 2]),
        groups=inv,
        tl=0.5,
        entry_selects="units",
    )
    assert late.maximum_exists is None
