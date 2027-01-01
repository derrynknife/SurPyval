"""The fit by moments of a Weibull with an offset to units seen through
windows (``fitters.moments_offset_windows``, Theorems 1 to 9 of
``docs/proofs/moments_offset_windows.rst``): that a law whose moments the ages
have is found, that there are as many answers as the page says, and what is
said where there is none or where no offset can be told."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve

import surpyval as sp
from surpyval.univariate.parametric.fitters import (
    moments_offset_windows as moments,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

NONE = np.inf


def given(gamma, alpha, beta, start, end, center=0.0):
    """The first three moments about ``center`` of a Weibull with an offset,
    given its window, by integrals over the hazard since the start."""
    before = (max(start - gamma, 0.0) / alpha) ** beta
    whole = ((end - gamma) / alpha) ** beta - before
    last = min(whole, 700.0)
    kept = -np.expm1(-last)

    def moment(k):
        def part(h):
            age = gamma + alpha * (before + h) ** (1.0 / beta)
            return (age - center) ** k * np.exp(-h)

        cuts = [v for v in (1e-6, 1e-3, 0.1, 1, 5, 20, 60, 200) if v < last]
        ends = [0.0, *cuts, last]
        pieces = [
            quad(part, a, b, epsabs=0, epsrel=1e-11, limit=200)[0]
            for a, b in zip(ends, ends[1:])
        ]
        return sum(pieces) / kept

    return np.array([moment(k) for k in (1, 2, 3)])


def ages_with_the_moments(law, windows, share, part=0.3):
    """Ages that have the moments of ``law``, and a first failure between the
    earliest that one can have and their mean."""
    share = np.asarray(share, dtype=float) / np.sum(share)
    mean = share @ [given(*law, *w)[0] for w in windows]
    _, two, three = share @ [given(*law, *w, center=mean) for w in windows]
    sd = np.sqrt(two)
    start, end = np.array(windows, dtype=float).T
    least = max(law[0], start.min())
    first = least + part * (mean - least)
    return moments.Ages(
        (start - mean) / sd,
        (end - mean) / sd,
        share,
        three / sd**3,
        (first - mean) / sd,
        mean,
        sd,
        bool(np.all(np.diff(end[np.argsort(start)]) >= 0) or end[0] == NONE),
    )


def has(found, law):
    return any(one[:3] == pytest.approx(law, rel=1e-5) for one in found)


@pytest.mark.parametrize(
    "law, window, others",
    [
        ((-3.0, 8.0, 2.5), (1.0, NONE), 0),
        ((2.0, 8.0, 2.5), (1.0, NONE), 0),
        ((-3.0, 8.0, 0.7), (1.0, NONE), 1),
        ((2.0, 8.0, 0.7), (1.0, NONE), 1),
        ((-3.0, 8.0, 2.5), (1.0, 9.0), 0),
        ((2.0, 8.0, 1.4), (-NONE, 9.0), 0),
        ((2.0, 8.0, 1.0), (1.0, 9.0), 0),
    ],
)
def test_the_law_of_one_window_is_found(law, window, others):
    """With a shape of 1 or more it is the only one. With one below 1 and a
    late entry there is one on the other side of the entry too."""
    seen = ages_with_the_moments(law, [window], [1], part=0.05)
    # (Theorem 4 is of offsets up to any age: here up to the first failure)
    if others:
        seen = seen._replace(first=-1e-3)
    found = moments.answers(seen)
    assert has(found, law)
    assert len(found) == 1 + others
    if others:
        before, after = found
        assert before.gamma < window[0] < after.gamma
        assert before.beta < 1 and after.beta < 1
    for one in found:
        mean, two, three = given(*one[:3], *window, center=seen.mean)
        assert mean == pytest.approx(0, abs=1e-7 * seen.sd)
        assert two == pytest.approx(seen.sd**2, rel=1e-7)
        assert three == pytest.approx(seen.skew * seen.sd**3, rel=1e-6)


@pytest.mark.parametrize(
    "law, windows",
    [
        ((-3.0, 8.0, 2.5), [(0, NONE), (2, NONE), (4, NONE)]),
        ((1.0, 8.0, 0.8), [(0, NONE), (2, NONE), (4, NONE)]),
        ((-3.0, 8.0, 2.5), [(0, 9), (2, 12), (4, 20)]),
        ((1.0, 8.0, 1.5), [(0, 9), (2, 12), (4, 20)]),
    ],
)
def test_the_law_of_windows_of_their_own_is_found(law, windows):
    seen = ages_with_the_moments(law, windows, [3, 2, 4])
    assert has(moments.answers(seen), law)


def test_one_late_entry_is_read_off_the_ages():
    """Theorem 4 says the same as a look over all offsets."""
    rng = np.random.default_rng(1)
    said = []
    for _ in range(60):
        n = int(rng.integers(4, 30))
        shape = np.exp(rng.uniform(-1.0, 1.5))
        x = rng.uniform(0, 1) + 10 * rng.weibull(shape, n)
        x[0] *= rng.choice([1, 4])
        seen = moments.ages_of(
            x, np.ones(n), np.tile([0, NONE], (n, 1)), x.min()
        )
        known = moments.what_is_known(seen)
        with np.errstate(all="ignore"):
            looked = moments._along(seen)
        assert known.theorem == 4
        # (the offsets looked at end a million deviations before the mean)
        assert known.exists is bool(looked), x
        said.append((known.exists, known.why.split()[0]))
        assert len(moments.answers(seen)) == len(looked)
    assert {True, False} == {one for one, _ in said}


def _of_ratio(ratio):
    """Ages that are seen from an entry on, with the standard deviation
    ``ratio`` times their mean since then, and the skewness 0."""
    start, end = np.array([-1.0 / ratio]), np.array([NONE])
    return moments.Ages(start, end, np.ones(1), 0.0, -1e-3, 0.0, 1.0, True)


@pytest.mark.parametrize("ratio", [0.2, 0.6, 0.95, 1.1, 1.5])
def test_the_limits_are_those_of_the_laws_next_to_them(ratio):
    """Theorem 4: from that of an offset at the entry the skewness goes to
    the limit's as the offset goes as far as one can."""
    limits = moments.limits_of(ratio)
    seen = _of_ratio(ratio)
    # One over the distance of the offset from the mean: a shape next to 0
    # puts the offset before the entry by (1 - w) / w of the mean time since
    last = 0.0 if ratio < 1 else ratio * (ratio**2 - 1) / (2 * ratio**2)
    over = []
    for share in (1.0, 0.5, 0.25, 0.125):
        with np.errstate(all="ignore"):
            (one,) = moments._at(seen, last + share * (ratio - last))
        over.append(one.over)
        assert (one.shape > 1) == (ratio < 1)
    assert over[0] == pytest.approx(limits.at_entry, rel=1e-9)
    left = np.abs(np.array(over) - limits.limit)
    assert np.all(np.diff(left) < 0)
    assert np.sign(limits.limit - over[0]) == np.sign(limits.limit - over[-1])


def test_the_limits_by_hand():
    wait = moments._gompertz(0.5)

    def part(k, w, at=0.0):
        return quad(
            lambda s: (np.log1p(w * s) - at) ** k * np.exp(-s),
            0,
            60,
            limit=300,
        )[0]

    def over(w):
        mean = part(1, w)
        return np.sqrt(part(2, w, mean)) / mean - 0.5

    w = brentq(over, 1, 1e4)
    mean = part(1, w)
    own = part(3, w, mean) / part(2, w, mean) ** 1.5
    assert wait == pytest.approx(own, rel=1e-6)
    # A Lomax law with the shape 5: mean 1/4, mean square 1/6, mean cube 1/4
    mean, two, three = 1 / 4, 1 / 6, 1 / 4
    var = two - mean**2
    skew = (three - 3 * mean * two + 2 * mean**3) / var**1.5
    assert moments._lomax(np.sqrt(var) / mean) == pytest.approx(skew)
    assert moments._lomax(1.8) == np.inf


def _fit(x, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.Weibull.fit(x, how="MOM", offset=True, **options)
    return model, " ".join(str(one.message) for one in caught)


def test_a_fit_that_is_the_only_one():
    x = [12, 13, 15, 16, 17, 19, 21, 24, 28]
    model, warned = _fit(x, tl=10)
    assert not warned
    mean, two, three = given(
        model.gamma, *model.params, 10, NONE, center=np.mean(x)
    )
    off = np.array(x) - np.mean(x)
    assert mean == pytest.approx(0, abs=1e-8)
    assert two == pytest.approx(np.mean(off**2), rel=1e-8)
    assert three == pytest.approx(np.mean(off**3), rel=1e-7)
    said = model.maximum_check()
    assert said.status == "proven" and "just one" in said.why
    assert said.exists_theorem.endswith("moments_offset_windows: Theorem 4")


def test_two_answers_are_both_named():
    """With late entry and a shape below 1 a second Weibull, which starts
    after the entry, can have the same three moments."""
    x, n = [11, 12, 13, 14, 17, 19, 23, 67], [26, 8, 16, 13, 11, 9, 7, 3]
    model, warned = _fit(x, n=n, tl=10)
    assert "2 Weibulls with an offset were found" in warned
    assert model.gamma == pytest.approx(10.134, abs=1e-3)
    assert "gamma = 9.95" in warned
    assert "two offset Weibulls" in model.maximum_check().why


def test_ages_of_an_exponential_tell_no_offset():
    """Three ages with the first three moments of an Exponential of the mean
    1 past the entry, 1, 2 and 6, to the last digit."""
    with pytest.raises(NoFiniteMaximumError, match="surpyval.Exponential"):
        sp.Weibull.fit(
            [10.5, 12, 14], n=[32, 7, 3], tl=10, how="MOM", offset=True
        )
    # Without the entry an offset can be told
    model, warned = _fit([10.5, 12, 14], n=[32, 7, 3])
    assert not warned and model.beta == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize(
    "x, tl, why",
    [
        ([12, 30, 31, 33, 34], 10, "no less than -0.149"),
        ([10.05, 10.1, 10.3, 10.6, 11, 11.5, 12, 13.5, 16, 24], 10, "3.31"),
    ],
)
def test_it_says_when_there_is_none(x, tl, why):
    model, warned = _fit(x, tl=tl)
    assert "None has them" in warned and why in warned
    said = model.maximum_check()
    assert said.status == "none" and why in said.why
    assert model.maximum_exists is False
    # What is given back has the mean and the spread of the ages
    mean, two, _ = given(
        model.gamma, *model.params, tl, NONE, center=np.mean(x)
    )
    assert mean == pytest.approx(0, abs=1e-5)
    assert two == pytest.approx(np.var(x), rel=1e-5)


@pytest.mark.parametrize("unit, move", [(1e-6, 0.0), (1e8, 0.0), (1, 1e5)])
def test_the_answer_does_not_depend_on_the_unit(unit, move):
    x = np.array([12, 13, 15, 16, 17, 19, 21, 24, 28.0])
    tl = np.array([10, 9, 8, 11, 12, 3, 7, 9, 14.0])
    one, _ = _fit(x, tl=tl)
    other, _ = _fit(move + unit * x, tl=move + unit * tl)
    assert other.beta == pytest.approx(one.beta, rel=1e-6)
    assert (other.gamma - move) / unit == pytest.approx(one.gamma, rel=1e-6)


def test_an_answer_that_was_not_found_is_not_denied(monkeypatch):
    """Next to the limits of Theorem 4 the shape can be too near 0 to be
    found, and the ages still say that there is an answer."""
    monkeypatch.setattr(moments, "answers", lambda seen: [])
    model, warned = _fit([12, 13, 15, 16, 17, 19, 21, 24, 28], tl=10)
    assert "None has them" not in warned
    said = model.maximum_check()
    assert said.status == "exists" and model.maximum_exists is True
    assert "the look did not find it" in said.why


def test_other_families_and_held_parameters_are_searched_for():
    x = [12, 13, 15, 16, 17, 19, 21, 24, 28]
    model, _ = _fit(x, tl=10, fixed={"beta": 2.0})
    assert model.maximum_check().status == "not known"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.LogNormal.fit(x, how="MOM", offset=True, tl=10)
    assert model.maximum_check().status == "not known"


def test_an_offset_with_every_start_past_the_mean_has_none():
    """The look for the widest law had no end where the mean of the starts is
    above that of the ages, which no data have."""
    seen = moments.Ages(
        np.array([-3.0, -0.1, 0.05, 0.7]),
        np.full(4, NONE),
        np.array([1, 3, 2, 5]) / 11,
        -2.0,
        -2.6,
        0.0,
        1.0,
        True,
    )
    assert moments._at(seen, 1 / 2.7) == []


def _shape_of(density, start, end):
    """The mean, the variance and the skewness of a law on a window, given
    its density but for a factor."""

    def part(k, at=0.0):
        cuts = np.linspace(start, end, 9)
        return sum(
            quad(lambda x: (x - at) ** k * density(x), a, b, epsabs=0)[0]
            for a, b in zip(cuts, cuts[1:])
        )

    mass = part(0)
    mean = part(1) / mass
    var = part(2, mean) / mass
    return mean, var, part(3, mean) / mass / var**1.5


@pytest.mark.parametrize(
    "start, end", [(-1.5, 2.5), (-2.5, 1.5), (-1.2, 2.2), (-1.3, 9.0)]
)
def test_the_limits_in_a_window_with_an_end(start, end):
    """Theorems 6, 7 and 9: the widest law, and those with the lowest and the
    highest skewness, against sums of their own."""
    c, var = moments._even(start, end)
    mean, own, _ = _shape_of(lambda x: np.exp(c * x), start, end)
    assert mean == pytest.approx(0, abs=1e-9)
    assert var == pytest.approx(own, rel=1e-9)
    # A power of the distance to the start, with the mean 0
    k = -start / end
    from_start = end**2 * k / (k + 2)
    assert moments.widest_of(start, end) == pytest.approx(
        max(var, from_start), rel=1e-9
    )
    if var > 1:
        low = moments._gumbel(start, end)

        def density(v, x):
            return np.exp(v[0] * x - np.exp(v[0] * x + v[1]))

        def off(v):
            one = _shape_of(lambda x: density(v, x), start, end)
            return [one[0], one[1] - 1]

        v = fsolve(off, [1.0, -0.5], xtol=1e-12)
        own = _shape_of(lambda x: density(v, x), start, end)
        assert own[:2] == pytest.approx((0, 1), abs=1e-8) and v[0] > 0
        assert low == pytest.approx(own[2], abs=1e-7)
    if var < 1 < from_start:
        high = moments._power_end(start, end)

        def power(v, x):
            return (x - start + np.exp(v[0])) ** v[1]

        def over(v):
            one = _shape_of(lambda x: power(v, x), start, end)
            return [one[0], one[1] - 1]

        v = fsolve(over, [0.0, -1.0], xtol=1e-12)
        own = _shape_of(lambda x: power(v, x), start, end)
        assert own[:2] == pytest.approx((0, 1), abs=1e-8)
        assert high == pytest.approx(own[2], abs=1e-7)


@pytest.mark.parametrize("tl", [0.0, -NONE])
def test_one_window_with_an_end_is_read_off_the_ages(tl):
    """Theorem 9 says that there is none, and how many there are, as a look
    over all offsets does."""
    rng = np.random.default_rng(2)
    said = []
    while len(said) < 25:
        n = int(rng.integers(4, 30))
        x = rng.uniform(0, 1) + 10 * rng.weibull(np.exp(rng.uniform(-1, 1)), n)
        tr = rng.uniform(5, 30)
        x = x[x < tr]
        if np.unique(x).size < 4:
            continue
        seen = moments.ages_of(
            x, np.ones(x.size), np.tile([tl, tr], (x.size, 1)), x.min()
        )
        with np.errstate(all="ignore"):
            looked = moments._along(seen)
        found = moments.answers(seen)
        known = moments.what_is_known(seen, found[0] if found else None)
        assert len(found) == len(looked), x
        assert known.exists is bool(looked), x
        assert ("just one" in known.why) == (len(looked) == 1), x
        said.append(known.exists)
    assert {True, False} == set(said)


def test_two_answers_in_a_window_with_an_end():
    """Theorem 8: two, and no more, with shapes below 1 and offsets on either
    side of the start of the window."""
    window = (1.0, 60.0)
    seen = ages_with_the_moments((-3.0, 8.0, 0.7), [window], [1], part=0.05)
    seen = seen._replace(first=seen.start[0] + 0.3)
    before, after = moments.answers(seen)
    assert before[:3] == pytest.approx((-3.0, 8.0, 0.7), rel=1e-6)
    assert before.gamma < 1.0 < after.gamma
    assert 1 > before.beta > 0 and 1 > after.beta > 0
    mean, two, three = given(*after[:3], *window, center=seen.mean)
    assert mean == pytest.approx(0, abs=1e-7 * seen.sd)
    assert two == pytest.approx(seen.sd**2, rel=1e-7)
    assert three == pytest.approx(seen.skew * seen.sd**3, rel=1e-6)
    known = moments.what_is_known(seen, before)
    assert known.exists and "two offset Weibulls have" in known.why
    # With a first failure nearer the start there is one alone
    nearer = seen._replace(first=(after.gamma - seen.mean) / seen.sd - 1e-6)
    (one,) = moments.answers(nearer)
    assert one[:3] == pytest.approx(before[:3], rel=1e-9)
    assert "just one" in moments.what_is_known(nearer, one).why


@pytest.mark.parametrize(
    "x, tl, tr, why",
    [
        ([10.1, 10.2, 10.3, 19.7, 19.8, 19.9], 10, 20, "has one below 2.887"),
        ([1, 15, 16, 17, 18, 19], None, 20, "has one below 5.667"),
        ([11, 12, 13, 15, 17, 18], 10, 20, "by no less than 0.216"),
        ([11, 11.2, 11.3, 11.5, 12, 19], 10, 20, "by less than 0.988"),
        ([12, 12.1, 12.2, 12.3, 12.5, 19], None, 20, "by less than 1.04"),
    ],
)
def test_it_says_when_there_is_none_in_a_window(x, tl, tr, why):
    options = {"tr": tr} if tl is None else {"tl": tl, "tr": tr}
    model, warned = _fit(x, **options)
    assert "None has them" in warned and why in warned
    said = model.maximum_check()
    assert said.status == "none" and why in said.why
    assert said.theorem.endswith("moments_offset_windows: Theorem 9")
    # What is given back has the mean of the ages
    low = -NONE if tl is None else tl
    start = max(low, model.gamma)
    mean = given(model.gamma, *model.params, start, tr, center=np.mean(x))[0]
    assert mean == pytest.approx(0, abs=1e-4)


def test_a_fit_that_comes_near_is_not_taken_for_an_answer():
    """Ages that are skewed by 0.0002 further than any offset Weibull with
    their mean and spread in the window: the fit comes that near."""
    x = [10, 10.5, 11, 11.2, 11.5, 12, 13, 22.957]
    model, warned = _fit(x, tr=30)
    assert "None has them" in warned
    said = model.maximum_check()
    assert said.status == "none" and "less than 2.06" in said.why
    assert model.maximum_exists is False


def test_the_reason_holds_of_offsets_before_the_first_failure():
    """Some offset Weibull is skewed as far as these ages and further, but it
    starts after the first of them."""
    x = [10, 12, 13, 14, 15, 16, 26]
    _, warned = _fit(x, tl=5, tr=30)
    assert "that starts before the first failure, with" in warned
    assert "is skewed by less than 1.12" in warned
    seen = moments.ages_of(
        np.array(x, dtype=float), np.ones(7), np.tile([5, 30], (7, 1)), 10
    )
    (one,) = moments._at(seen, seen.sd / (seen.mean - 11.5))
    assert seen.skew + one.over == pytest.approx(1.429, abs=1e-3)


@pytest.mark.parametrize("shape", [0.05, 0.1, 0.2])
def test_rounding_at_the_start_hides_no_answer(shape):
    """With a low shape a share of the ages that can be seen is within the
    rounding of an offset: one that starts with the window starts at 0."""
    seen = ages_with_the_moments(
        (10 + 1e-6, 1.0, shape), [(10.0, 15.0)], [1], part=1e-3
    )
    found = moments.answers(seen)
    known = moments.what_is_known(seen, found[0] if found else None)
    assert known.exists is not False
    windows = moments._windows(seen, -1.0 / seen.start[0])
    assert windows.start[0] == 0.0
