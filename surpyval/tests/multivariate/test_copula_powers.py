"""Rows that only touch perfect dependence: the count of powers that decides
whether a copula's likelihood has a best answer (Theorem 1 of
docs/proofs/copulas.rst)."""

import numpy as np
import pytest

import surpyval.multivariate as mv
from surpyval.multivariate.parametric.copula import _powers
from surpyval.multivariate.parametric.copula._existence import maximum_exists
from surpyval.multivariate.parametric.copula._proof_nd import ProblemND
from surpyval.multivariate.parametric.copula.archimedean_nd import for_axes
from surpyval.utils.no_maximum import NoFiniteMaximumError


def rows(*series):
    """The series' rows, each as ``(low, high)``: an observed one has both the
    same, a censored one 0 or 1 for an end."""
    out = []
    for s in series:
        low, high = np.array(s, dtype=float).T
        c = np.select(
            [low == high, (low == 0) & (high < 1), high == 1], [0, -1, 1], 2
        )
        u = np.select([c == 0, c == -1, c == 1], [low, high, low], 0.5)
        out.append(
            {
                "c": c,
                "u": np.clip(u, 1e-10, 1 - 1e-10),
                "ulo": low,
                "uhi": high,
                "ul": 0 * u,
                "ur": 0 * u + 1,
                "logf": 0 * u,
                "has_trunc": False,
            }
        )
    return out


class Itself:
    """A margin that leaves the values as they are."""

    def ff(self, x):
        return np.asarray(x, dtype=float)

    def df(self, x):
        return np.ones_like(np.asarray(x, dtype=float))


TIED = ([(0.5, 0.5)], [(0.5, 0.5)])
APART = ([(0, 0.3)], [(0.3, 1)])


@pytest.mark.parametrize(
    "row, power",
    [
        (TIED, 1),
        (APART, -1),
        (([(0.5, 0.5)], [(0.5, 1)]), 0),
        (([(0.5, 0.5)], [(0.2, 0.5)]), 0),
        (([(0.5, 0.5)], [(0.2, 0.9)]), 0),
        (([(0.5, 0.5)], [(0, 1)]), 0),
        (([(0, 0.4)], [(0.3, 1)]), 0),
        (([(0.1, 0.4)], [(0.4, 0.7)]), -1),
        (([(0.5, 0.5)], [(0.6, 0.6)]), -np.inf),
        (([(0.5, 0.5)], [(0.6, 1)]), -np.inf),
        (([(0, 0.3)], [(0.4, 1)]), -np.inf),
        # nearer than two numbers can be told apart
        (([(0.5, 0.5)], [(0.5 + 1e-14, 0.5 + 1e-14)]), np.nan),
        (([(0, 0.3)], [(0.3 - 1e-14, 1)]), np.nan),
        # (an end only just past what is shared may in truth fall short of it)
        (([(0.5, 0.5)], [(0.5 - 5e-13, 1)]), np.nan),
        (([(0.5, 0.5)], [(0, 0.5 + 5e-13)]), np.nan),
        (([(0.5, 0.5)], [(0.5, 0.5)], [(0.5 - 5e-13, 1)]), np.nan),
        (([(0.5, 0.5)], [(0.5, 0.5)], [(0, 0.5 + 5e-13)]), np.nan),
        (([(0.5, 0.5)], [(0.5, 0.5)], [(0.5 + 5e-13, 1)]), np.nan),
        (([(0, 0.5)], [(0.5, 1)], [(0.5 - 5e-13, 1)]), np.nan),
        (([(0.5, 0.5)], [(0.5, 0.5)], [(0.5, 0.5)]), 2),
        (([(0.5, 0.5)], [(0.5, 0.5)], [(0.5, 1)]), 1),
        (([(0, 0.4)], [(0.4, 1)], [(0.1, 0.8)]), -1),
        # cut off next to 0, but where that end is not what is shared
        (([(0.5, 0.5)], [(1e-12, 1)]), 0),
    ],
)
def test_the_power_of_a_row(row, power):
    np.testing.assert_equal(_powers.powers(rows(*row))[0], power)


@pytest.mark.parametrize("name", ["Clayton", "Gumbel", "Joe", "Frank"])
@pytest.mark.parametrize("series", [2, 3])
def test_the_likelihood_goes_as_its_power(name, series):
    rng = np.random.default_rng(3)
    family = getattr(mv, name)
    kinds = [(0.5, 0.5), (0, 0.5), (0.5, 1), (0.2, 0.5), (0.3, 0.9), (0, 1)]
    seen = set()
    for _ in range(25):
        row = [[kinds[i]] for i in rng.integers(0, len(kinds), series)]
        dims = rows(*row)
        power = _powers.powers(dims)[0]
        if sum(r[0] != (0, 1) for r in row) < 2:
            continue
        seen.add(power)
        at = np.array([200.0, 800.0])
        if series == 2:
            values = [-family.neg_ll([t], dims, np.ones(1)) for t in at]
        else:
            problem = ProblemND(for_axes(name, 3), dims, [1.0], np.inf)
            values = [problem.value(t)[0] for t in at]
        slope = (values[1] - values[0]) / np.log(4.0)
        assert slope == pytest.approx(power, abs=0.03), row
    assert len(seen) >= 3


# One row observed at (1/2, 1/2), and ``n`` of the first below 0.3 and the
# second above it; what perfect dependence rules out none of
def fitted(family, n, series=2):
    x = np.array([[0.5] * series, [0.3] * series])
    c = np.array([[0] * series, [-1] + [1] * (series - 1)])
    return family.fit(x, c=c, n=[1, n], margins=[Itself()] * series)


@pytest.mark.parametrize("name", ["Clayton", "Gumbel", "Joe"])
def test_rows_that_fall_outweigh_the_tied(name):
    model = fitted(getattr(mv, name), 2)
    assert maximum_exists(model).exists is True
    assert model.maximum != "no finite maximum"


@pytest.mark.parametrize("name", ["Clayton", "Gumbel", "Joe", "Frank"])
def test_the_same_for_three_series(name):
    # (three tied series have the power 2)
    assert maximum_exists(fitted(getattr(mv, name), 3, 3)).exists is True
    with pytest.raises(NoFiniteMaximumError, match="without bound"):
        fitted(getattr(mv, name), 1, 3)


@pytest.mark.parametrize("name", ["Frank", "Gaussian"])
def test_both_ends_are_counted(name):
    # towards the opposite order the same rows have the sum 1
    with pytest.raises(NoFiniteMaximumError, match="opposite"):
        fitted(getattr(mv, name), 2)


@pytest.mark.parametrize(
    "name", ["Clayton", "Gumbel", "Joe", "Frank", "Gaussian", "StudentT"]
)
def test_tied_ages_with_one_series_censored(name):
    # Failures of both at one age, and of one that ends the watch of the
    # other: nothing holds the dependence back
    x = np.array([[0.2, 0.2], [0.5, 0.5], [0.7, 0.7]])
    c = np.array([[0, 0], [0, 1], [1, 0]])
    with pytest.raises(NoFiniteMaximumError, match="same order"):
        getattr(mv, name).fit(x, c=c, margins=[Itself()] * 2)
    # and one row that perfect dependence rules out does
    x, c = np.vstack([x, [0.2, 0.6]]), np.vstack([c, [0, 0]])
    if name in ("Clayton", "Gumbel", "Joe", "Frank", "Gaussian"):
        model = getattr(mv, name).fit(x, c=c, margins=[Itself()] * 2)
        assert maximum_exists(model).exists is True


def test_a_turned_family_is_counted_on_its_own_side():
    x, c = np.array([[0.25, 0.75], [0.5, 0.5]]), np.array([[0, 0], [0, 1]])
    with pytest.raises(NoFiniteMaximumError, match="opposite"):
        mv.Clayton.rotated(90).fit(x, c=c, margins=[Itself()] * 2)


def test_the_sum_of_weights_that_are_not_whole():
    # ten times the double 0.1 is a little more than 1, and is lost in a sum
    # of doubles
    away = rows([(0.5, 0.5)] * 10 + [(0, 0.3)], [(0.5, 0.5)] * 10 + [(0.3, 1)])
    n = [0.1] * 10 + [1.0]
    assert not np.sum(n[:10]) - 1.0 > 0
    assert _powers.total(away, n) > 0
