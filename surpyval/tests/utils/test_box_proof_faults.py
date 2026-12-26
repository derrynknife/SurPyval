"""What a second reader found in the first ``box_proof`` and ``enclosures``:
each of these said "proven", or gave a range the wrong way round, where it
should not have. Then the faults of the same kinds found on looking for them.
"""

from fractions import Fraction

import numpy as np
import pytest

from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en
from surpyval.utils import enclosures_special as es
from surpyval.utils.enclosures import Iv, Jet

mp = pytest.importorskip("mpmath")


def test_1_slope_of_log1p_ratio_across_its_domain():
    y = Jet(Iv(np.array([-3.0]), np.array([1.0])), {0: Iv(1.0)})
    slope = en.log1p_ratio(y).g[0]
    assert slope.lo[0] <= 4 * np.log(2) - 4  # the slope at y = -1/2


@pytest.mark.parametrize("ends", [(-3, 3), (-3, 4), (-4, 2), (-1.5, 2)])
def test_1_a_whole_proof_on_the_lower_peak(ends):
    """25.485 at -0.9694, and the fit's 10.007 at 0.9526."""

    def terms(p):
        bump = 40.0 * en.exp((p[0] - 1.0).square() * -8.0)
        return -en.log1p_ratio(p[0]) - 30.0 * p[0] + bump

    at = bp.climb(terms, [0.95])
    found = bp.prove_maximum(terms, at, [ends[0]], [ends[1]], -np.inf)
    assert found.status != "proven"


def test_2_a_level_below_the_peak_that_is_left_out():
    def terms(p):
        return -p[0].square()

    top = bp.peak(terms, [0.0])
    found = bp.nowhere_above(terms, [-10], [10], -8.0, top)
    assert found.status != "proven"  # -4.6 just outside the peak's box


def test_3_no_maximum_at_an_upper_end():
    def terms(p):  # highest at 1e9 - 1
        return -3e6 * (p[0] - 1e9 + 1.0).square()

    assert bp.local_maximum(terms, [1e9], upper=[1e9]) is None


@pytest.mark.parametrize("level", [3.0, 50.0])
def test_4_a_pole(level):
    found = bp.nowhere_above(lambda p: p[0].inverse(), [-1], [1], level)
    assert found.status != "proven"


def test_5_a_sum_that_overflows_on_the_way():
    x = np.array([-1.7e308, -1.7e308, 1.7e308, 1.7e308])
    total = Iv(x).sum()
    assert total.lo <= float(sum(map(Fraction, x.tolist()))) <= total.hi


def test_6_nan_is_not_0():
    x = np.array([1.0, 2.0, np.nan, 6.0])
    found = None
    try:
        found = bp.prove_maximum(
            lambda p: en.log(p[0]) - p[0] * x, [4 / 9], [0.01], [10.0], -13.8
        )
    except ValueError:
        pass
    assert found is None or found.status != "proven"


def test_7_within_is_kept():
    found = bp.prove_maximum(
        lambda p: -p[0].square(), [7e-4], [-2], [2], -4.0, within=1e-9
    )
    assert found.status != "proven" or found.gap <= 1e-9


# -- of the same kinds --------------------------------------------------------


@pytest.mark.parametrize("level", [0.9, 0.99])
def test_a_jump_that_is_hidden_in_a_bounded_function(level):
    """The slope of ``p + 1 / (1 + exp(1 / p))`` is above 1 but at 0, where it
    falls from 1 to 0: near 0 it is 1 from the left."""

    def terms(p):
        return p[0] + (1.0 + en.exp(p[0].inverse())).inverse()

    found = bp.nowhere_above(terms, [-1.0], [0.5], level, boxes=3000)
    assert found.status != "proven"


def test_minus_a_log_is_not_a_better_point():
    """Nothing outside the domain is one."""

    def terms(p):
        return -en.log(p[0]) - p[0].square()

    found = bp.nowhere_above(terms, [-2.0], [-1.0], 5.0, boxes=300)
    assert found.status == "unfinished"
    # and minus infinity is not reached by rising to 0 from the right
    found = bp.nowhere_above(terms, [-1.0], [3.0], 5.0, boxes=3000)
    assert found.status != "proven"


def test_a_power_has_no_bound_below_0():
    x = Jet(Iv(np.array([-1.0]), np.array([2.0])), {0: Iv(1.0)})
    out = en.power(x, 2.5)
    for part in (out.v, out.g[0], out.h[0, 0]):
        assert part.lo[0] == -np.inf and part.hi[0] == np.inf


def test_a_sum_of_rows_that_cannot_happen_stays_out():
    lost = -np.finfo(float).max
    total = Iv(np.full(5000, lost), np.full(5000, lost)).sum()
    assert total.hi <= -1e300


def test_a_range_with_no_slope_given_has_none():
    """Not a slope of 0."""

    def terms(p):
        return [-(p[0] + 1.0).square(), Jet(p[0].v * 9.0)]

    out = bp.evaluate(terms, [[0.0]], [[1.0]], 2)
    assert out.slope.hi[0, 0] == np.inf
    assert bp.local_maximum(terms, [-1.0]) is None


def test_what_is_refused():
    def terms(p):
        return -p[0].square()

    prove, at = bp.prove_maximum, [0.0]
    for args, more in [
        (([np.nan], [-1], [1], -1.0), {}),
        ((at, [1], [-1], -1.0), {}),
        ((at, [-1], [np.nan], -1.0), {}),
        ((at, [-1], [1], np.nan), {}),
        ((at, [0.5], [1], -1.0), {}),
        ((at, [-1], [1], -1.0), {"lower": [0.5]}),
        ((at, [-1], [1], -1.0), {"lower": [-0.5]}),
    ]:
        with pytest.raises(ValueError):
            prove(terms, *args, **more)
    with pytest.raises(ValueError):
        bp.local_maximum(terms, [2.0], upper=[1.0])
    with pytest.raises(ValueError):
        en.log(en.constant([1.0, np.inf]))


def test_nothing_is_proven_where_numpy_is_off(monkeypatch):
    """``exp`` off by a part in 10^13: the stored exact values show it."""
    assert en.trusted()
    exp = np.exp
    monkeypatch.setattr(np, "exp", lambda x: exp(x) * (1.0 + 1e-13))
    en.trusted.cache_clear()
    try:
        assert not en.trusted()

        def terms(p):
            return -p[0].square()

        assert bp.local_maximum(terms, [0.0]) is None
        found = bp.prove_maximum(terms, [0.0], [-1], [1], -1.0)
        assert found.status == "unfinished"
    finally:
        monkeypatch.undo()
        en.trusted.cache_clear()
    assert en.trusted()


def test_the_stored_values_are_exact():
    from surpyval.utils._exact_values import EXACT

    with mp.workdps(60):
        for name, table in EXACT.items():
            for x, value, rest in table:
                exact = getattr(mp, name)(mp.mpf(x))
                off = mp.fabs(exact - mp.mpf(value) - mp.mpf(rest))
                assert off <= mp.fabs(exact) * mp.mpf(2) ** -100


def test_the_top_of_the_part_left_out():
    """A level between the fit and the peak's edge is told as it is."""

    def terms(p):
        return -p[0].square()

    top = bp.peak(terms, [0.0])
    assert 0.0 <= top.top < 1e-300 or top.top < 1e-12
    found = bp.nowhere_above(terms, [-10], [10], -8.0, top)
    assert found.status == "higher"
    assert terms_value(found.point[0]) > -8.0


def terms_value(p):
    return -p * p


# -- found on a second reading ------------------------------------------------


@pytest.mark.parametrize("at", [-1e-3, -0.02])
def test_a_jump_through_an_inverse(at):
    """It tends to 0 as p rises to 0, and is below 0 at every p."""

    def terms(p):
        return en.log_expit(-p[0].inverse()) - p[0].square() * 1e-3

    found = bp.prove_maximum(terms, [at], [-1], [1], -np.inf)
    assert not found.exists


def test_a_jump_of_a_power():
    """-1 at p = 0, and close to 0 for every p just above it."""

    def terms(p):
        return -en.power(np.array([0.0]), p[0]) - 1e-8 * p[0]

    found = bp.prove_maximum(terms, [1e-3], [0.0], [1.0], -np.inf)
    assert not found.exists


def test_a_maximum_exists_on_the_authors_word():
    """Two peaks as high as each other: nothing but a continuous
    log-likelihood says that the top is reached."""

    def terms(p):
        return -(p[0].square() - 1.0).square()

    at = bp.climb(terms, [0.9])
    found = bp.prove_maximum(terms, at, [-3.0], [3.0], -np.inf)
    assert found.status == "proven"
    assert not found.exists and not found.only_one
    sure = bp.prove_maximum(terms, at, [-3.0], [3.0], -np.inf, continuous=True)
    assert sure.exists and not sure.only_one


def test_the_corners_of_the_incomplete_beta_function():
    """``1 - x`` rounded either way, at a second argument so large that its
    last place shows: against the closed form at ``a = 1``."""
    from surpyval.utils.enclosures_special import log_betainc

    rng = np.random.default_rng(41)
    b = 10.0 ** rng.uniform(0, 14, 300)
    x = 10.0 ** rng.uniform(-3, 1, 300) / b
    x = x / (1.0 + x)
    out = log_betainc(Iv(1.0), Iv(b), Iv(x))
    with mp.workdps(60):
        for i in range(b.size):
            tail = mp.mpf(b[i]) * mp.log1p(-mp.mpf(x[i]))
            exact = mp.log(-mp.expm1(tail))
            assert out.lo[i] <= exact <= out.hi[i]


# -- found on writing the proof out -------------------------------------------


def test_sums_next_to_the_smallest_numbers():
    """Where half a unit in the last place is a few times the smallest
    number there is, in exact arithmetic."""
    rng = np.random.default_rng(42)
    least = 5e-324
    a = 2.0 ** rng.integers(-1022, -960, 4000) * rng.integers(1, 3, 4000)
    a = a + least * rng.integers(0, 9, 4000)
    b = least * 2.0 ** rng.integers(0, 60, 4000) * rng.choice([-1, 1], 4000)
    for found, sign in ((Iv(a) + Iv(b), 1), (Iv(a) - Iv(b), -1)):
        for i in range(a.size):
            exact = Fraction(a[i]) + sign * Fraction(b[i])
            assert Fraction(float(found.lo[i])) <= exact
            assert exact <= Fraction(float(found.hi[i]))
    nothing = Iv(a) - Iv(a)
    assert np.all(nothing.holds(0.0))


def test_no_slope_next_to_a_jump():
    """0 times minus infinity, 0 to the power 0 and 1 / 0."""
    zero = np.array([0.0])
    one = np.array([1.0])
    w = Jet(Iv(zero, one), {0: Iv(1.0)})
    v = Jet(Iv(zero, one), {1: Iv(1.0)})
    for out in (
        w * en.log(v),
        en.power(w, v),
        (1.0 + en.exp((w + v).inverse())).inverse(),
    ):
        for i in (0, 1):
            assert out.g[i].lo[0] == -np.inf and out.g[i].hi[0] == np.inf


def test_a_box_with_an_unbounded_slope_is_not_left_out():
    """Its slope keeps its sign, and yet it is halved, or cut to a face."""

    def terms(p):  # rises in p[0] everywhere, as fast as one likes at 0
        return en.power(p[0], 0.5) + p[0] - p[1].square()

    search = bp._Search(
        terms, np.zeros(2), np.ones(2) * 4, 9.0, 9.0, 9.0, True, 1
    )
    search.level = search.aim = search.high = -1e9
    search.high = np.inf
    lo, hi = np.array([[0.0, 0.0]]), np.array([[1.0, 1.0]])
    assert search.step(lo.copy(), hi.copy())[0].shape[0] == 2
    # Away from 0 the same slope is bounded, and that settles it
    lo, hi = np.array([[1.0, 0.0]]), np.array([[2.0, 1.0]])
    assert search.step(lo.copy(), hi.copy())[0].shape[0] == 0


def test_one_over_0_is_infinity_from_either_side():
    for ends in ((-1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (-1.0, 1.0)):
        assert Iv(*ends).inverse().hi == np.inf


def test_a_parameter_held_where_there_is_no_ceiling():
    """The slope off the edge is below 0, and yet there is no maximum on it:
    the log-likelihood has no upper end over any box there."""

    def terms(p):
        return -en.log(p[1]) - p[0].square()

    here = [0.0, 0.0]
    assert bp.local_maximum(terms, here, lower=[-np.inf, 0.0]) is None


@pytest.mark.parametrize("at", [1e-150, 1e-162, 1e-170, 1e-300])
def test_a_slope_whose_square_is_lost(at):
    """The peak is at 0; the square of the slope at 1e-170 is less than any
    double, and the peak was said to be at the fit exactly."""
    found = bp.local_maximum(lambda p: -p[0].square(), [at])
    assert found is not None and at <= found.within[0] < 1e-148


def test_a_shape_next_to_0_is_not_a_false_proof():
    """The sums of the gamma series overflow there, and an infinite sum was
    taken as a lower end: the slope was "at most -1.8e308", and the fit
    proven, 4 lower than the other end of the region."""

    def terms(p):
        s = p[0] * 1e155
        return es.log_gammainc(p[0], Iv(2.0)) + 10.0 * s * (s - 0.6)

    lo, hi = [1e-200], [1e-155]
    found = bp.prove_maximum(terms, lo, lo, hi, -np.inf)
    assert found.status != "proven"
    there = bp.evaluate(terms, np.array([hi]), np.array([hi])).value
    assert there.lo[0] > 3.9


def _series(first, ratio):
    total = term = first
    k = 0
    while term > total * 1e-300 * 1e-300:
        term = term * ratio(k)
        total, k = total + term, k + 1
    return total


@pytest.mark.parametrize("small", [1e-300, 1e-160, 1e-154, 1e-120, 1e-103])
@pytest.mark.parametrize("name", ["P", "Q", "I", "J"])
def test_the_special_functions_next_to_a_shape_of_0(name, small):
    mp = pytest.importorskip("mpmath")

    def lower(a):
        total = _series(1 / a, lambda n: 2 / (a + n + 1))
        return a * mp.log(2) - 2 + mp.log(total) - mp.loggamma(a)

    def beta(a, b):
        total = _series(mp.mpf(1), lambda k: (a + b + k) / 2 / (a + 1 + k))
        logs = (a + b) * mp.log(0.5) + mp.log(total) - mp.log(a)
        return logs + mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b)

    mine, exact = {
        "P": (lambda a: es.log_gammainc(a, Iv(2.0)), lower),
        "Q": (
            lambda a: es.log_gammaincc(a, Iv(2.0)),
            lambda a: mp.log1p(-mp.exp(lower(a))),
        ),
        "I": (
            lambda a: es.log_betainc(a, Iv(0.7), Iv(0.5)),
            lambda a: beta(a, mp.mpf(0.7)),
        ),
        "J": (
            lambda a: es.log_betainc(Iv(0.7), a, Iv(0.5)),
            lambda a: beta(mp.mpf(0.7), a),
        ),
    }[name]
    at = np.array([[small]])
    out = bp.evaluate(lambda p: mine(p[0]), at, at, 2)
    with mp.workdps(900):
        a = mp.mpf(small)
        h = a * mp.mpf(10) ** -100
        up, middle, down = exact(a + h), exact(a), exact(a - h)
        for found, true in (
            (out.value, middle),
            (out.slope[0], (up - down) / (2 * h)),
            (out.bend[0, 0], (up - 2 * middle + down) / h**2),
        ):
            lo, hi = float(found.lo[0]), float(found.hi[0])
            assert lo <= hi
            # (what the differences leave out is about 1e-198 of it)
            assert mp.mpf(lo) <= true <= mp.mpf(hi)


def test_no_peak_where_the_likelihood_is_minus_infinity():
    ends = {"lower": [-np.inf, 0.0], "upper": [np.inf, 0.0]}
    found = bp.local_maximum(
        lambda p: en.log(p[1]) - p[0].square(), [0.0, 0.0], **ends
    )
    assert found is None


def test_a_curvature_whose_scale_is_lost():
    """``r_i r_j`` underflows, and the second derivative is next to the
    largest number."""
    bend = Iv(np.full((1, 1, 1), 1.7e308))
    m = bp._curved(bend, np.array([[1.4e-162]]))
    assert Fraction(float(m[0])) >= Fraction(1.7e308) * Fraction(1.4e-162) ** 2


def test_no_box_is_lost_where_many_wait():
    """With many rows a few boxes are worked on at once and the others wait.
    The one with the highest point is among those that wait."""
    rows = np.full(20_000, 1.0 / 20_000)

    def terms(p):
        return [
            (0.02 * s * q - (q.square() - 1.0).square()) * rows
            for s, q in zip((1.0, -1.0), p)
        ]

    found = bp.nowhere_above(terms, [-3, -3], [3, 3], 0.0399)
    assert found.status == "higher"
    np.testing.assert_allclose(found.point, [1.0, -1.0], atol=0.1)


def test_the_ceiling_from_a_point_is_the_formula():
    """``L + g h + m h^2 / 2r^2`` at the end of the box, for ``h`` to either
    side."""
    m, r = np.array([3.0]), np.array([[2.0]])
    for g in (-1.5, 0.0, 0.7):
        for down, up in ((1.0, 3.0), (3.0, 1.0), (2.0, 2.0)):
            got = bp._from_point(
                np.array([5.0]),
                Iv(np.array([[g]])),
                np.array([[down]]),
                np.array([[up]]),
                m,
                r,
            )[0]
            ends = (
                g * up + 1.5 * (up / 2.0) ** 2,
                -g * down + 1.5 * (down / 2.0) ** 2,
            )
            # (a slope that falls away is taken as 0)
            most = max(
                max(g * up, 0.0) + 1.5 * (up / 2.0) ** 2,
                max(-g * down, 0.0) + 1.5 * (down / 2.0) ** 2,
            )
            assert 5.0 + max(ends) <= got <= 5.0 + most + 1e-12


def test_a_sum_is_raised_by_more_than_its_rounding():
    rng = np.random.default_rng(99)
    for _ in range(300):
        a, b = rng.normal(size=(2, 40)) * 10.0 ** rng.uniform(-3, 3, (2, 40))
        exact = sum(Fraction(u) * Fraction(v) for u, v in zip(a, b))
        products = a * b
        total, sizes = np.cumsum(products)[-1], np.sum(np.abs(products))
        assert Fraction(float(bp._raised(total, sizes))) >= exact
