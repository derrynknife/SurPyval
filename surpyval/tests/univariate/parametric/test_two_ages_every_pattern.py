"""What the readers of the larger families say of rows that name one or two
ages only, against the exact answer: every pattern of units found failed, still
running or failed between the ages, with weights 0, 1 and 2.

With ``p <= q`` for the chances of failure by the two ages the likelihood is
``p^a (1 - p)^b q^c (1 - q)^d (q - p)^e``. A family with a position, a spread
and a shape more has a member through any ``0 < p < q < 1`` at each value of
the shape. So there is a best answer if and only if the highest point is
inside, and then a whole curve of members is best. (A Beta4 is no such family:
an end of its support can be between the ages, for a ``p`` of 0 or a ``q`` of
1, so its best can be there too.)"""

import itertools

import pytest

import surpyval as sp
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.utils.no_maximum import NoFiniteMaximumError

ROWS = [([3, 3], -1), ([3, 3], 1), ([5, 5], -1), ([5, 5], 1), ([3, 5], 2)]


def best_is_inside(a, b, c, d, e):
    if a + b + e == 0:
        return c > 0 and d > 0
    if c + d + e == 0:
        return a > 0 and b > 0
    if e == 0 and min(b, c) == 0:
        return False  # (p rises to q, or q falls to p)
    if a == 0 or d == 0:
        return False  # (p falls to 0, or q rises to 1)
    return e > 0 or a * (c + d) < c * (a + b)


def one_age(a, b, c, d, e):
    return e == 0 and (a + b == 0 or c + d == 0)


def data(weights):
    kept = [(x, c, n) for (x, c), n in zip(ROWS, weights) if n]
    return dict(zip("xcn", map(list, zip(*kept))))


@pytest.mark.parametrize(
    "dist",
    [
        sp.ExpoWeibull,
        sp.GeneralizedGamma,
        sp.GeneralizedF,
        sp.Discretize(sp.ExpoWeibull),
    ],
    ids=lambda dist: dist.name,
)
def test_none_is_said_only_where_there_is_none(dist):
    said = 0
    for weights in itertools.product((0, 1, 2), repeat=5):
        if not any(weights):
            continue
        answer = read_data(dist, sp.SurpyvalData(**data(weights)))
        exists = best_is_inside(*weights)
        if answer is None or answer.few:
            continue
        said += 1
        assert answer.level == (exists and one_age(*weights)), weights
        assert (answer.refusal is None) == (exists and not answer.level)
    # (all but the two ages at which a curve of members ties with the limit
    # laws)
    if dist.name != "GeneralizedF":
        assert said == 165


@pytest.mark.parametrize(
    "dist", [sp.ExpoWeibull, sp.GeneralizedGamma, sp.GeneralizedF, sp.Beta4]
)
@pytest.mark.parametrize(
    "weights", [(0, 0, 3, 2, 0), (1, 3, 3, 1, 0), (2, 0, 0, 2, 3)]
)
def test_a_curve_of_best_members_is_refused_without_a_claim(dist, weights):
    """By the count, as it was, or as units all seen at one age."""
    assert best_is_inside(*weights)
    with pytest.raises(NoFiniteMaximumError) as refused:
        dist.fit(**data(weights))
    said = str(refused.value)
    assert "too few to pin" in said or "no single best answer" in said
