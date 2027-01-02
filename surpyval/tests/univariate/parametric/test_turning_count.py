"""The count of the peaks by the turning of the slope
(``docs/proofs/turning_count.rst``): the rings, the two ends, the fine strips
and the bounds that each of them rests on, against numbers of many digits."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import (
    THREE,
    _built,
    _quietly,
)
from surpyval.univariate.parametric.fitters import _curve_count as cc
from surpyval.univariate.parametric.fitters import _curve_ends as ends
from surpyval.univariate.parametric.fitters import _curve_fine as fine
from surpyval.univariate.parametric.fitters import _curve_turns as rings
from surpyval.univariate.parametric.fitters import _one_curve as oc

mp = pytest.importorskip("mpmath")

inf = np.inf
MOST = 4_000_000


def _curve(name="Weibull", **data):
    return oc.curve_of(getattr(sp, name), sp.SurpyvalData(**data))


def _count(curve):
    near = [oc.member_at(curve, t.params)[0] for t in oc.every_peak(curve)]
    return cc.count(curve, near, MOST)


# -- data ---------------------------------------------------------------------


def _any_rows(rng):
    """Whole ages, few rows, every kind of row and window."""
    rows = {"x": [], "c": [], "n": [], "tl": [], "tr": []}
    top = int(rng.integers(4, 9))
    for _ in range(int(rng.integers(2, 7))):
        a = np.sort(rng.choice(np.arange(1, top + 1), 4, replace=False))
        c = int(rng.choice([0, 1, -1, 2, 2]))
        x = {-1: a[[2, 2]], 2: a[[1, 2]]}.get(c, a[[1, 1]])
        late, shut = rng.random(2) < [0.6, 0.5]
        row = (x, c, int(rng.integers(1, 30)), a[0] * late)
        row = (*row, a[3] if shut else inf)
        for name, v in zip(rows, row):
            rows[name].append(v)
    return rows


def _late_rows(rng):
    """Units that joined late, in windows with two ends, and some from the
    start that are only known to have failed."""
    n = int(rng.integers(2, 6))
    wide = [1, rng.choice([1, 6]), rng.choice([0.1, 1]), rng.choice([0.1, 1])]
    a = np.exp(
        np.cumsum(rng.exponential(size=(n, 4)) * wide, axis=1)
        * rng.choice([0.3, 1])
        - 1
    )
    late = rng.random(n) < 0.6
    exact = late & (rng.random(n) < 0.3)
    ran = late & ~exact & (rng.random(n) < 0.4)
    x = np.where((late & ~exact)[:, None], a[:, [1, 2]], a[:, [2, 2]])
    x[ran] = a[ran][:, [1, 1]]
    c = np.select([exact, ran, late], [0, 1, 2], -1)
    tr = np.where(~late & (rng.random(n) < 0.5), inf, a[:, 3])
    n = rng.integers(1, 40, n)
    return {"x": x, "c": c, "n": n, "tl": np.where(late, a[:, 0], 0), "tr": tr}


def _one_inspection(rng):
    """One age at which all from one start were looked at, and others that
    joined later, some of them after it."""
    a = np.sort(np.exp(rng.normal(size=8) * rng.choice([0.3, 1])))
    start, P = a[0] * (rng.random() < 0.5), a[1]
    rows = {"x": [], "c": [], "n": [], "tl": [], "tr": []}
    for i in range(int(rng.integers(3, 7))):
        u = np.sort(rng.choice(a[2:], 3, replace=False))
        kind = int(rng.integers(0, 5)) if i else 0
        x, c, tl, tr = {
            0: ((P, P), -1, start, u[0]),
            1: ((P, P), 1, start, u[0]),
            2: ((P, u[0]), 2, start, u[1]),
        }.get(kind, ((u[0], u[1]), 2, u[0], u[2]))
        tr = inf if rng.random() < 0.5 else tr
        for name, v in zip(rows, (x, c, int(rng.integers(1, 30)), tl, tr)):
            rows[name].append(v)
    return rows


KINDS = {"any": _any_rows, "late": _late_rows, "one age": _one_inspection}


def _curves(kind, seed, many):
    """The curves of some such data, of those that have a best answer or may
    have one."""
    for i in range(many):
        rng = np.random.default_rng([2026, seed, i])
        try:
            curve = _curve(**KINDS[kind](rng))
        except ValueError:
            continue
        if curve is not None:
            yield curve


# -- the slope with many digits -----------------------------------------------


def _exact_slopes(some, b, log_k):
    """The slopes in the log of ``k`` and in ``b``, of the pieces."""
    b, k = mp.mpf(b), mp.exp(log_k)
    in_k = mp.mpf(some.exact)
    in_b = mp.mpf(float(some.ages.mid) if some.exact else 0)
    for failed, y, d, n in zip(
        some.failed, some.end, some.length, some.weight
    ):
        y, n = mp.mpf(float(y)), mp.mpf(float(n))
        size, mean = mp.exp(b * y) / b, y - 1 / b
        if np.isfinite(d):
            d = mp.mpf(float(d))
            size *= -mp.expm1(-b * d)
            mean += d / mp.expm1(b * d)
        w = k * size
        each = -w
        if failed:
            each = w / mp.expm1(w) if w > mp.mpf(10) ** -50 else 1 - w / 2
        in_k += n * each
        in_b += n * each * mean
    return in_k, in_b


def _sign_at(curve, some, b):
    """The sign of the slope of the curve, 0 where no ``k`` is the best or it
    is too small to say."""
    start = float(oc.follow(curve, np.array([float(b)])).log_k[0])
    if not np.isfinite(start):
        return 0
    with mp.workdps(70):
        lo = hi = mp.mpf(start)
        for way in (1, -1):
            step = mp.mpf(10) ** -6
            while step < 1e4:
                at = hi if way > 0 else lo
                if way * _exact_slopes(some, b, at)[0] < 0:
                    break
                lo, hi = (lo, hi + step) if way > 0 else (lo - step, hi)
                step *= 2
            else:
                return 0
        at = mp.findroot(
            lambda c: _exact_slopes(some, b, c)[0],
            (lo, hi),
            solver="anderson",
            tol=mp.mpf(10) ** -120,
            verify=False,
        )
        slope = _exact_slopes(some, b, at)[1]
        return int(mp.sign(slope)) if abs(slope) > mp.mpf(10) ** -50 else 0


# -- the numbers that are taken on trust --------------------------------------


def test_the_stored_complex_values_are_exact():
    from surpyval.utils._exact_values import COMPLEX

    with mp.workdps(60):
        for name, table in COMPLEX.items():
            for *x, re, im in table:
                exact = getattr(mp, name)(mp.mpc(*x))
                for part, stored in ((exact.real, re), (exact.imag, im)):
                    assert abs(part - stored) <= abs(part) * mp.mpf(2) ** -53
    assert rings.trusted()


def test_the_bounds_of_the_share():
    # Lemma 3: |D^j eta(w)| / |w| - 1/2, over |w|, for |w| <= 1
    with mp.workdps(40):
        for j, c in enumerate(rings._NEAR):
            for r in (0.05, 0.5, 1.0):
                for a in np.linspace(0, np.pi, 41):
                    w = r * mp.expj(a)
                    value = mp.nsum(
                        lambda i: mp.bernoulli(int(i))
                        / mp.factorial(int(i))
                        * int(i) ** j
                        * w ** int(i),
                        [1, 40],
                        method="d",
                    )
                    assert abs(value) <= r * (0.5 + c * r)


# -- the rings ----------------------------------------------------------------


@pytest.mark.parametrize("k", range(6))
def test_the_rings_and_the_strips_count_the_same(k):
    """Two arguments, with nothing in common but the ends."""
    seen = 0
    for curve in _curves("any", 10 + k, 12):
        found = cc._first(curve, [1.0])
        if isinstance(found, str) or found[0] == 0:
            continue
        by_ring = rings.between(curve, *found, MOST // 4)
        by_strip = fine.by_fine_strips(curve, *found, MOST // 4)
        if by_ring.left or by_strip.left:
            continue
        seen += 1
        assert len(by_ring.peaks) == len(by_strip.peaks)
        for a, b in zip(sorted(by_ring.peaks), sorted(by_strip.peaks)):
            # (they hold the same peak)
            assert max(a[0], b[0]) < min(a[1], b[1])
    assert seen >= 3


def test_a_ring_counts_the_level_points_inside():
    curve = _curve(**THREE)
    peaks = [oc.member_at(curve, t.params)[0] for t in oc.every_peak(curve)]
    for low, high in ((0.05, 0.3), (0.5, 1.5), (0.3, 7.0), (0.05, 7.0)):
        found = rings.between(curve, low, high, MOST)
        inside = [b for b in peaks if low < b < high]
        assert not found.left and len(found.peaks) == len(inside)


def test_a_change_that_nobody_saw_is_not_passed_over(monkeypatch):
    """With no more points looked at than the ring's own, a stretch with more
    level points than were seen is left."""
    curve = _curve(**THREE)
    monkeypatch.setattr(rings._Stretches, "seen", lambda *args: 0)
    found = rings.between(curve, 0.05, 7.0, 200_000)
    assert not found.peaks and found.left


def test_what_the_rings_leave_adds_up_with_what_they_settle():
    """Where the best scale is 0 up to some shape the rings say nothing of
    what is beside it. They keep what they settled, and no peak is counted
    twice or not at all."""
    curve = _curve(
        x=[1.51, [0.49, 0.65], [0.78, 1.77], [2.02, 2.26], 1.76, 0.66, 0.7],
        c=[1, 2, 2, 2, -1, 1, 0],
        tl=[1.26, 0, 0.64, 0.91, 0, 0, 0.4],
        tr=[3.0, 1.84, 1.88, 3.36, 3.66, 3.26, 2.27],
    )
    low, high = cc._first(curve, [1.0])
    found = rings.between(curve, low, high, MOST)
    settled = high - low - sum(b - a for a, b in found.left)
    assert found.left and settled > 0.5 * (high - low)
    in_all = fine.by_fine_strips(curve, low, high, MOST)
    assert not in_all.left
    peaks = list(found.peaks)
    for a, b in found.left:
        some = fine.by_fine_strips(curve, a, b, MOST)
        assert not some.left
        peaks += some.peaks
    assert len(peaks) == len(in_all.peaks) == _count(curve).number


@pytest.mark.parametrize("parts", [2, 5, 16])
def test_into_how_many_a_strip_is_cut_moves_no_peak(monkeypatch, parts):
    monkeypatch.setattr(fine, "_PARTS", parts)
    curve = _curve(**THREE)
    found = fine.by_fine_strips(curve, 0.05, 60.0, MOST)
    peaks = [oc.member_at(curve, t.params)[0] for t in oc.every_peak(curve)]
    assert not found.left and len(found.peaks) == len(peaks) == 3
    for b, (low, high) in zip(sorted(peaks), found.peaks):
        assert low < b < high


# -- the two ends -------------------------------------------------------------

RULES = (
    "_rate_0",
    "_as_fast",
    "_not_as_fast",
    "_seen_from_0",
    "_none_ran_from_0",
    "_only_beyond",
)


@pytest.mark.parametrize("kind", KINDS)
def test_the_slope_beyond_an_end_has_one_sign(kind, monkeypatch):
    """Theorems 5 and 6: many digits at some ``b`` beyond each end shown."""
    said = set()
    for name in RULES:
        rule = getattr(ends, name)

        def told(*args, rule=rule, name=name):
            known = rule(*args)
            if known:
                said.add(name)
            return known

        monkeypatch.setattr(ends, name, told)
    shown = 0
    for curve in _curves(kind, 20, 40):
        some = ends.pieces_of(curve)
        near = [B for B in (1.0, 0.3, 0.05) if ends.none_near_0(curve, B)]
        far = [B for B in (4.0, 12.0, 40.0) if ends.none_far_out(curve, B)]
        for B, parts in (
            *((B, (1, 0.5, 0.1, 0.01)) for B in near[:1]),
            *((B, (1, 1.3, 2)) for B in far[:1]),
        ):
            signs = {_sign_at(curve, some, B * x) for x in parts} - {0}
            assert len(signs) <= 1
            shown += 1
    assert shown >= 15
    assert (
        said
        >= {
            "any": {"_seen_from_0"},
            "late": {"_rate_0", "_not_as_fast"},
            "one age": {"_seen_from_0", "_only_beyond"},
        }[kind]
    )


def test_many_peaks_under_one_age_are_all_counted():
    # (no end could be shown for these: one age explains every row)
    for many in (2, 3):
        curve = _curve(**_built(many, 40, 2000))
        assert not any(cc.none_above(curve, B) for B in 10.0 ** np.arange(9))
        assert _count(curve).number == many


# -- the fine strips ----------------------------------------------------------


def _strips(curve, rng, many):
    """Strips at random places, narrow and wide, with a line through each."""
    b = np.exp(rng.uniform(-3, 5, many))
    w = np.exp(rng.uniform(-14, -1.2, many))
    lo, hi = b * (1 - w), b * (1 + w)
    f = [oc.follow(curve, x).log_k for x in (lo, 0.5 * (lo + hi), hi)]
    there = np.isfinite(sum(f))
    lo, hi, f = lo[there], hi[there], [x[there] for x in f]
    return lo, hi, f[1], (f[0] - f[2]) / (hi - lo)


def _holds(x, i, exact):
    return mp.mpf(float(x.lo[i])) <= exact <= mp.mpf(float(x.hi[i]))


@pytest.mark.parametrize("kind", ["any", "late"])
def test_the_ranges_over_a_strip_hold_the_exact_slopes(kind):
    rng = np.random.default_rng([2026, 30])
    points = 0
    for curve in _curves(kind, 31, 16):
        some = ends.pieces_of(curve)
        lo, hi, c, tau = _strips(curve, rng, 4)
        if not len(lo):
            continue
        strips = fine._Strips(some, lo, hi, c, tau)
        reach = np.exp(rng.uniform(-12, -1, len(lo)))
        at, over = strips.at_middle(), strips.over(reach)
        along = strips.slope_in_k()
        held, S = strips.fixed.held, strips.fixed.S
        middle = strips.b[:, 0]
        with mp.workdps(400):
            for i in range(len(lo)):
                h = int(held[i])
                for x, off, found in (
                    (middle[i], 0.0, at),
                    (lo[i], reach[i], over),
                    (hi[i], -reach[i], over),
                ):
                    b, t = mp.mpf(float(x)), mp.mpf(float(tau[i]))
                    on = mp.mpf(float(c[i])) - t * (b - float(middle[i]))
                    line, _ = _exact_slopes(some, b, on)
                    assert _holds(along, i, line)
                    a, f = _exact_slopes(some, b, on + mp.mpf(float(off)))
                    mean = mp.mpf(float(some.end[h])) - 1 / b
                    if np.isfinite(some.length[h]):
                        d = mp.mpf(float(some.length[h]))
                        mean += d / mp.expm1(b * d)
                    f = (f - mean * a) * mp.exp(mp.mpf(float(S[i, 0])))
                    if found is at:
                        assert _holds(at.a, i, a) and _holds(at.f, i, f)
                    points += 1
    assert points > 60


def test_where_the_best_rate_is_0_no_level_point_is_missed():
    """Every failure is in a window that ends, and at some shapes no rate is
    the best: the strips there say so, and the curve has no summit on them."""
    seen = 0
    for curve in _curves("late", 40, 40):
        some = ends.pieces_of(curve)
        if np.sum(some.weight[some.failed]) + some.exact != 0:
            continue
        b = np.geomspace(0.1, 60, 60)
        lo, hi = b * (1 - 1e-3), b * (1 + 1e-3)
        f = [oc.follow(curve, x).log_k for x in (lo, b, hi)]
        if np.all(np.isfinite(f[1])):
            continue
        sign = fine._next_to_0(some, lo, hi, np.column_stack(f))[0]
        for i in np.flatnonzero(sign):
            inside = oc.follow(curve, np.linspace(lo[i], hi[i], 9))
            if np.all(np.isfinite(inside.log_k)):
                steps = np.diff(inside.value)
                least = 1e-10 * np.max(np.abs(inside.value))
                assert not (np.any(steps > least) and np.any(steps < -least))
        seen += np.count_nonzero(sign)
    assert seen > 200


# -- the whole ----------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_every_fit_gets_a_number(kind):
    """None of these is left at *not known*, and none has fewer than a search
    finds; one whose best is a limit can have none."""
    seen, none = 0, 0
    for i in range(16):
        data = KINDS[kind](np.random.default_rng([2026, 50, i]))
        try:
            fit = _quietly(sp.Weibull.fit, **data)
        except ValueError:
            # (no maximum, or no rows that say anything)
            continue
        curve = _curve(**data)
        counted = _count(curve)
        assert counted.number is not None, counted.why
        if fit.maximum == "no finite maximum":
            none += counted.number == 0
        else:
            assert counted.number >= len(fit.other_peaks) + 1
        edges = [x for strip in counted.strips for x in strip]
        assert edges == sorted(edges) and len(edges) == 2 * counted.number
        seen += 1
    assert seen >= 4 and none < seen


@pytest.mark.parametrize("name", ["Gumbel", "GumbelLEV"])
def test_the_families_of_one_curve_agree(name):
    for curve_data in (THREE, _built(2, 40, 2000)):
        data = {
            k: np.asarray(v, dtype=float)
            for k, v in curve_data.items()
            if k in ("x", "tl", "tr")
        }
        with np.errstate(divide="ignore"):
            y = {k: np.log(v) for k, v in data.items()}
        c = np.asarray(curve_data.get("c", np.zeros(len(y["x"]))), dtype=int)
        if name == "GumbelLEV":
            x = y["x"][:, ::-1] if y["x"].ndim == 2 else y["x"]
            y = {
                "x": -x,
                "tl": -y.get("tr", np.array(inf)),
                "tr": -y.get("tl", np.array(-inf)),
            }
            c = np.where(np.abs(c) == 1, -c, c)
        here = _curve(name, **y, c=c, n=curve_data["n"])
        assert _count(here).number == _count(_curve(**curve_data)).number


def test_the_count_of_a_fit_says_what_it_rests_on():
    count = _quietly(sp.Weibull.fit, **THREE).solution.count_optima()
    assert count.number == 3 and "turning_count" in count.theorem


def _inspected(share):
    """Units inspected at one age, and some that failed far earlier in windows
    that end. In whole numbers the weights add up to 0 at one age; in tenths
    of them the last digits do not."""
    age = [float(np.exp(y)) for y in (0.1, 0.075, 0.5, -0.5)]
    late, later, last, first = age
    rows = [
        (last, last, 1, later, inf, 10),
        (last, last, -1, later, inf, 20),
        (last, last, 1, late, inf, 11),
        (last, last, -1, late, inf, 10),
        (last, last, 1, 0.0, inf, 20),
        (last, last, -1, 0.0, inf, 10),
    ]
    ends = np.exp([-0.495, -0.49, -0.48, -0.47, -0.46])
    for end, start, n in zip(
        ends, [0.0, 0.0, first, 0.0, first], [10, 15, 19, 1, 3]
    ):
        rows.append((float(end), 1.0, 2, start, 1.0, n))
    x0, x1, c, tl, tr, n = (np.array(v) for v in zip(*rows))
    return dict(x=np.column_stack([x0, x1]), c=c, tl=tl, tr=tr, w=n * share)


@pytest.mark.parametrize("share", [0.1, 0.3, 1 / 3])
def test_weights_count_as_whole_numbers_do(share):
    # The sum of the weights at an age is 0, and not some 1e-16
    whole, part = (
        cc.count(_curve(**_inspected(v)), [], MOST) for v in (1.0, share)
    )
    assert (whole.number, part.number) == (1, 1)


def test_the_weights_are_made_whole():
    n = np.array([0.1, 0.2, 0.7])
    np.testing.assert_array_equal(cc.in_whole_numbers(n), [1, 2, 7])
    n = np.array([1 / 3, 2 / 3, np.pi])
    whole = cc.in_whole_numbers(n)
    assert np.all(whole == np.round(whole)) and whole.sum() <= 2.0**50
    # (a power of 2 times the weights, each to the nearest whole number: that
    # is half of one in 2**49 at most, of what they add up to)
    size = 2.0 ** np.round(np.log2(whole.sum() / n.sum()))
    assert np.all(np.abs(whole / size - n) <= 2.0**-50 * n.sum())
    # One that is lost beside the others
    assert cc.in_whole_numbers(np.array([1 / 3, 1e-14])) is None


@pytest.mark.parametrize("best", [1e-9, 3e-4, 1.0, 700.0])
@pytest.mark.parametrize("below, above", [(0, 0), (0.1, 2), (5, 0.2)])
def test_the_best_rate_is_between_two_known_signs(best, below, above):
    """The slope in the rate is only known away from the best one, and not as
    far to one side as to the other."""

    def slope(rate):
        x = np.log(best / rate.lo)
        return ends.Iv(x - below, x + above)

    found = ends._best_between(slope)
    assert slope(ends.Iv(found.lo)).lo > 0 > slope(ends.Iv(found.hi)).hi
    assert found.lo < best < found.hi
    # (and not much farther off than they have to be)
    assert np.log(best / found.lo) < below + 0.01
    assert np.log(found.hi / best) < above + 0.01


def test_no_best_rate_where_a_sign_is_not_known():
    for lo, hi in ((-1, 1), (1, 2), (-2, -1), (np.nan, np.nan)):
        assert ends._best_between(lambda rate: ends.Iv(lo * 1.0, hi)) is None


def test_what_is_between_two_ranges_holds_both():
    one, other = ends.Iv(np.array([1.0]), np.array([9.0])), ends.Iv(
        np.array([2.0])
    )
    for a, b in ((one, other), (other, one)):
        x = ends._between(a, b)
        assert (x.lo[0], x.hi[0]) == (1.0, 9.0)


@pytest.mark.parametrize("high", [1e-4, 5e-4, 1e-2])
def test_strips_up_to_a_small_shape(high):
    curve = _curve(x=[4, 7, 9, 12, 15], tl=[1, 2, 1, 3, 2])
    counted = cc._by_strips(curve, cc.side_of(curve), (0.0, high), [], MOST)
    assert counted.number == 0


@pytest.mark.parametrize("base, step", [(1.7e9, 1e-3), (1e6, 1e-6), (1, 0.1)])
def test_a_gap_is_given_room_for_the_digits_that_the_logs_lost(base, step):
    # Late ages that are next to each other: their logs differ in the last
    # digits, and the gaps of the scaled ones are off by far more than 4e-16
    ages = base + step * np.array([3.0, 5.0, 10.0, 12.0])
    s, p, e, P = ages
    data = sp.SurpyvalData(
        xl=[P, 0, p], xr=[inf, P, e], n=[5, 7, 30], tl=[0, 0, s], tr=[inf] * 3
    )
    curve = oc.curve_of(sp.Weibull, data)
    room = ends._off_by(ends.pieces_of(curve), curve)
    scaled = (np.log(ages) - curve.middle) / curve.wide
    with mp.workdps(40):
        logs = [mp.log(mp.mpf(float(age))) for age in ages]
        for j in range(4):
            for k in range(j):
                gap = (logs[j] - logs[k]) / mp.mpf(float(curve.wide))
                off = abs(gap - mp.mpf(float(scaled[j] - scaled[k])))
                assert off <= room
