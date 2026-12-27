"""Regressions on units seen through windows (``tl``, ``tr``): whether the
data have a maximum, told before the search.

The answers of ``utils/windowed_maximum_proof.py`` are compared with a direct
search of a likelihood written out here: over the spread of the law, and at
each spread over the place of the law in each group. Seeds and counts were
fixed before the first run.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.special import erfcx, log_ndtr

import surpyval as sp
from surpyval import AcceleratedLife, life_models
from surpyval.univariate.regression import _no_maximum
from surpyval.utils import windowed_maximum_proof as windowed
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    fit_anyway,
    quiet_maximum_warnings,
)
from surpyval.utils.no_maximum_proof import Model, prove, rows_of
from surpyval.utils.windowed_maximum_proof import (
    Seen,
    _early_in_every_group,
    _ended,
    _flat,
    _flat_probit,
    _held_right,
    _top,
    _Top,
    _turns,
    windowed_proof,
)

mp = pytest.importorskip("mpmath")

INF = np.inf
LINKS = ["cloglog", "probit"]


def _answer(link, s, e, tl, tr=INF, Z=None, n=None, log=True):
    """What is proven of units still running at ``s`` and failed by ``e``."""
    s, e = np.asarray(s, float), np.asarray(e, float)
    Z = np.zeros((s.size, 0)) if Z is None else np.asarray(Z, float)
    start = 0.0 if log else -INF
    rows = rows_of(s, e, Z, n, tl, tr, start)
    model = Model(link=link, concave=True, log=log)
    return windowed_proof(model, rows) or prove(rows, model)


def _word(proof):
    if proof.why:
        return "none"
    if proof.exists:
        return "maximum"
    return "not told" if proof.to_beat is None else "to beat"


# -- a likelihood of its own --------------------------------------------------


def _log_lives_on(link, z, step):
    """The log of the chance that a unit alive at ``z`` still is at ``z +
    step``: without a difference of two large numbers."""
    if link == "cloglog":
        on = np.where(
            step < 1,
            -np.exp(np.minimum(z, 700)) * np.expm1(np.minimum(step, 1)),
            np.exp(np.minimum(z, 700)) - np.exp(np.minimum(z + step, 700)),
        )
        first = -np.exp(np.minimum(step, 700))
    else:
        far = z / np.sqrt(2), (z + step) / np.sqrt(2)
        on = np.where(
            z > 0,
            np.log(erfcx(far[1]) / erfcx(far[0])) - step * (z + step / 2),
            log_ndtr(-z - step) - log_ndtr(-z),
        )
        first = log_ndtr(-step)
    # (from the start of all ages ``step`` is the ``z`` that is reached)
    on = np.where(np.isneginf(z), first, on)
    return np.where(np.isposinf(step), -INF, on)


def _log_hazard(link, z):
    if link == "cloglog":
        return z
    return 0.5 * np.log(2 / np.pi) - np.log(erfcx(z / np.sqrt(2)))


def _log_like(link, y, b, m):
    """The log-likelihood of the log ages ``y`` (a row for each of s, e, l
    and r) under laws of the spread ``1 / b`` at each place of ``m``. A
    LogNormal's above the ages is taken from the other side."""
    m = np.asarray(m, float)
    total = _log_like_below(link, y, b, m)
    if link == "cloglog":
        return total
    above = _log_like_below(link, -y[[1, 0, 3, 2]], b, -m)
    return np.where(m > np.max(y[np.isfinite(y)]), above, total)


def _log_like_below(link, y, b, m):
    s, e, low, high = y
    exact, m = s == e, m[:, None]
    with np.errstate(all="ignore"):
        entry, last = b * (low - m), b * (s - m)

        def step(a, z):
            return np.where(np.isneginf(a), b * (z - m), b * (z - a))

        on = _log_lives_on(link, entry, step(low, s))
        on = np.where(s == low, 0.0, on)
        failed = np.log(-np.expm1(_log_lives_on(link, last, step(s, e))))
        failed = np.where(exact, np.log(b) + _log_hazard(link, last), failed)
        seen = np.log(-np.expm1(_log_lives_on(link, entry, step(low, high))))
        total = (on + failed - seen).sum(axis=1)
    return np.where(np.isfinite(total), total, -INF)


def _best(link, y, b):
    """The highest log-likelihood of the log ages at one spread ``1 / b``,
    over the place of the law."""
    every = y[np.isfinite(y)]
    place = np.linspace(every.min() - 40 / b, every.max() + 40 / b, 401)
    if link == "probit":
        # a flat law with the rate r has its place r / b^2 below the ages, and
        # one that rises over windows that end as far above them
        far = np.linspace(0, 60, 401) / b**2
        ends = every.min() - far, every.max() + far
        place = np.sort(np.concatenate([*ends, place]))
    best = -INF
    for _ in range(4):
        total = _log_like(link, y, b, place)
        at = int(np.argmax(total))
        best = max(best, float(total[at]))
        low, high = place[max(at - 1, 0)], place[min(at + 1, place.size - 1)]
        place = np.linspace(low, high, 81)
    return best


def _profile(link, y, group, spreads):
    """The highest log-likelihood at each of ``spreads``, each group having a
    place of its own."""
    return np.array(
        [
            sum(_best(link, y[:, group == g], b) for g in np.unique(group))
            for b in spreads
        ]
    )


def _sample(rng, kind, groups):
    """Units of one kind: "exact" failures and running units that entered
    late, with "ranges" too, "ranges alone", units found failed that were
    all watched "from the start" and others still running, and exact failures
    in windows that "end". In half of the samples the failures come soon
    after the units entered and others run for long, or lie at both ends of
    their windows: many of those have no maximum."""
    size = int(rng.integers(3 * groups, 5 * groups + 3))
    against, late = rng.random() < 0.5, rng.random() < 0.7
    rows = []
    for i in range(size):
        a, b = np.sort(rng.choice(np.arange(3, 31), 2, replace=False))
        first = i < groups
        how = {
            "exact": 0 if first else rng.choice([0, 0, 3]),
            "ranges": 0 if first else rng.integers(0, 4),
            "ranges alone": 1 if first else rng.integers(1, 4),
            "from the start": 2 if first else rng.integers(2, 4),
            "end": 0,
        }[kind]
        tl, tr = max(a - rng.integers(1, 12), 1), INF
        if kind == "end" and against:
            a = rng.choice([2, 3, 4, 26, 28, 30])
            tl, tr = 1, 31
        elif kind == "end" and rng.random() < 0.7:
            tr = a + rng.integers(1, 20)
        elif against and how == 3:
            tl, a = a // 3 + 1, a + 12
        elif against:
            a, b = a // 3 + 2, b // 3 + 4
            tl = a - rng.integers(1, 3)
        if not late and rng.random() < 0.3:
            tl = 0
        if kind == "from the start":
            if not against:
                a, b = a // 2 + 3, rng.choice([a, b])
            tl = max(a - rng.integers(1, 12), 1)
            tl = 0 if how == 2 or rng.random() < 0.5 else tl
        s, e = [(a, a), (a, b), (tl, b), (a, INF)][how]
        rows.append((s, e, tl, tr))
    return np.array(rows, dtype=float).T, np.arange(size) % groups


@pytest.mark.parametrize("link", LINKS)
def test_the_likelihood_searched_is_that_of_the_law(link):
    law = sp.LogNormal.from_params([2.2, 0.8])
    place, spread = 2.2, 0.8
    if link == "cloglog":
        law = sp.Weibull.from_params([9.0, 1.5])
        place, spread = np.log(9.0), 1 / 1.5
    rng = np.random.default_rng(5)
    for kind in ("ranges", "ranges alone", "end"):
        s, e, tl, tr = _sample(rng, kind, 1)[0]
        with np.errstate(divide="ignore"):
            y = np.log(np.array([s, e, tl, tr]))
        own = _log_like(link, y, 1 / spread, [place])[0] - y[0][s == e].sum()

        def alive(age):
            return np.where(np.isinf(age), 0.0, law.sf(np.minimum(age, 99.0)))

        chance = np.where(s == e, law.df(np.maximum(s, 1.0)), 0.0)
        chance = chance + alive(s) - alive(e)
        chance = chance / (alive(tl) - alive(tr))
        assert own == pytest.approx(np.log(chance).sum(), rel=1e-9)


KINDS = {
    "exact": ["probit"],
    "ranges": LINKS,
    "ranges alone": LINKS,
    "from the start": LINKS,
    "end": ["probit"],
}


def _agree(link, s, e, tl, tr, group, spreads):
    """What is proven of units in groups, compared with a direct search over
    ``spreads``, a law spread out nearly for ever to one all but gathered at
    one age."""
    proof = _answer(link, s, e, tl, tr, _columns(group))
    word = _word(proof)
    if proof.why == "covariates":
        # (a group's place runs off, at any spread)
        return word
    with np.errstate(divide="ignore"):
        y = np.log(np.array([s, e, tl, tr]))
    found = _profile(link, y, group, spreads)
    # the likelihood of the ages, not of their logs
    found -= y[0][s == e].sum()
    flat, tight, best = found[0], found[-1], found.max()
    # on to a law spread out for ever, along a parabola
    limit = max(best, np.polyfit(spreads[:3], found[:3], 2)[-1])
    where = (link, s, e, tl, tr, group, proof, found)
    if proof.why == "level":
        assert np.ptp(found) < 1e-6, where
    elif word == "none":
        # nothing is above both ends (the exact failures' has none)
        assert best <= max(flat, tight) + 1e-6, where
        if proof.why in ("late", "window", "flat"):
            assert flat >= best - 1e-9, where
        elif proof.why != "entered":
            assert tight >= best - 1e-9, where
    elif word == "maximum":
        # (what a law that gathers gains over its limit can be far below a
        # double's last digit)
        gained = best > max(flat, tight)
        assert gained or _gain_at_the_touch(link, s, e, tl) > 0, where
    elif word == "to beat":
        assert -proof.to_beat <= limit + 1e-3, where
        assert -proof.to_beat >= max(flat, tight) - 1e-3, where
    return word


def _gain_at_the_touch(link, s, e, tl):
    """By how much a law that gathers at the one age at which ranges touch
    can be above its limit there, in 80 digits: the highest of the laws of
    some spreads that give that age the chance the limit does. (Less than
    1e-75 is the rounding of those digits, and counts as nothing.)"""
    at = np.min(e)
    before, after = np.sum(e == at), np.sum((s == at) & (s > tl))
    if not after or np.max(s) != at:
        return -INF
    with mp.workdps(80):
        share = mp.mpf(int(after)) / int(before + after)
        if link == "cloglog":
            start = mp.log(-mp.log(share))
        else:
            start = -mp.sqrt(2) * mp.erfinv(2 * share - 1)
        limit = before * mp.log(1 - share) + after * mp.log(share)

        def alive(age, b):
            if age == 0 or np.isinf(age):
                return mp.mpf(int(age == 0))
            z = start + b * mp.log(mp.mpf(age) / mp.mpf(at))
            if link == "cloglog":
                return mp.exp(-mp.exp(z))
            return mp.erfc(z / mp.sqrt(2)) / 2

        most = max(
            mp.fsum(
                mp.log((alive(a, b) - alive(f, b)) / alive(entry, b))
                for a, f, entry in zip(s, e, tl)
            )
            - limit
            for b in np.geomspace(3, 300, 30)
        )
        return most if abs(most) > mp.mpf("1e-75") else mp.mpf(0)


def _columns(group):
    """The covariates that name the groups."""
    names = np.unique(group)
    return np.column_stack([group == g for g in names]).astype(float)[:, 1:]


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize(
    "kind, link", [(kind, link) for kind in KINDS for link in KINDS[kind]]
)
def test_the_answer_is_that_of_a_direct_search(kind, link, groups):
    rng = np.random.default_rng([91, len(kind), len(link), groups])
    # (further out the LogNormal's flat laws lose too many digits; those of
    # units watched from the start have a place near the ages)
    near = link == "cloglog" or kind == "from the start"
    spreads = np.geomspace(1e-4 if near else 1e-2, 3e2, 30)
    said = {"none": 0, "maximum": 0, "to beat": 0, "not told": 0}
    for _ in range(40):
        rows, group = _sample(rng, kind, groups)
        said[_agree(link, *rows, group, spreads)] += 1
    # few are left open, and each answer is met
    assert said["not told"] <= 4
    # (units looked at from the start seldom fail when old and last when young)
    # (with ranges and covariates little is told but the number to beat)
    assert said["none"] + (groups == 2) * said["to beat"] >= 3


@pytest.mark.parametrize("link", LINKS)
def test_a_group_looked_at_once_beside_one_that_entered_late(link):
    """Its units share out a chance while the others follow a law spread out
    for ever: that is a way out too."""
    rng = np.random.default_rng([94, len(link)])
    spreads = np.geomspace(1e-4 if link == "cloglog" else 1e-2, 3e2, 30)
    met = set()
    for _ in range(60):
        rows, group = [], []
        for _ in range(rng.integers(2, 5)):
            age = int(rng.integers(3, 31))
            failed = rng.random() < 0.5
            rows.append((0, age, 0) if failed else (age, INF, 0))
            group.append(0)
        for i in range(rng.integers(3, 6)):
            entry = int(rng.integers(1, 9))
            age = entry + int(rng.integers(1, 4 if i < 2 else 20))
            rows.append((age, INF if i > 1 and age > 9 else age, entry))
            group.append(1)
        s, e, tl = np.array(rows, dtype=float).T
        tr = np.full(s.size, INF)
        met.add(_agree(link, s, e, tl, tr, np.array(group), spreads))
    assert "not told" in met


@pytest.mark.parametrize("link", LINKS)
def test_ranges_that_touch_at_one_age(link):
    """Some end there and others start there: a law gathering at that age
    gains by the shortest stretch that ends there, and loses by the shortest
    range on the other side."""
    rng = np.random.default_rng([95, len(link)])
    spreads = np.geomspace(1e-2, 3e2, 40)
    said = dict.fromkeys(("none", "maximum", "to beat", "not told"), 0)
    for _ in range(80):
        at, rows = float(rng.integers(8, 20)), []
        for i in range(rng.integers(2, 6)):
            near = at * np.exp(-rng.choice([0.05, 0.1, 0.2, 0.5, 1.0]))
            far = at * np.exp(rng.choice([0.05, 0.1, 0.2, 0.5, INF]))
            entry = near * rng.choice([1.0, 0.9])
            how = i if i < 2 else rng.integers(0, 3)
            if how == 0:
                rows.append((near, at, rng.choice([entry, 0.0])))
            elif how == 1:
                rows.append((at, far, rng.choice([near, 0.0], p=[0.8, 0.2])))
            else:
                rows.append((near, far, entry))
        s, e, tl = np.array(rows).T
        s = np.maximum(s, tl)
        tr = np.full(s.size, INF)
        group = np.zeros(s.size, int)
        word = _agree(link, s, e, tl, tr, group, spreads)
        said[word] += 1
        if _answer(link, s, e, tl).why == "touch":
            assert _gain_at_the_touch(link, s, e, tl) <= 0
    assert min(said["none"], said["maximum"]) >= 3


# -- answers known beforehand -------------------------------------------------

#: Units (s, e, tl, tr), and what is proven under each link.
KNOWN = {
    # the failures' mean log age against the middle of the time watched
    "failures early in the time watched": (
        [(5, 5, 4, INF), (6, 6, 4, INF), (20, INF, 5, INF)],
        {"cloglog": "none", "probit": "none"},
    ),
    "failures late in the time watched": (
        [(15, 15, 4, INF), (16, 16, 4, INF), (17, INF, 5, INF)],
        {"cloglog": "maximum", "probit": "maximum"},
    ),
    # the slope is below 0 here, and yet a shape of 7.75 (or a spread of 0.2)
    # is far better: only the number to beat may be said
    "a slope below 0 that proves nothing": (
        [(1.5, 80, 1.5, INF)] * 20
        + [(33, INF, 12, INF)] * 100
        + [(11, 30, 11, INF), (61, 61, 1.5, INF)],
        {"cloglog": "to beat", "probit": "to beat"},
    ),
    "ranges that touch, the running unit watched for longer": (
        [(1, 2, 1, INF), (2, 3, 0.5, INF), (2, 4, 1, INF)],
        {"cloglog": "none", "probit": "none"},
    ),
    "ranges with an age in common": (
        [(1, 3, 1, INF), (2, 5, 1, INF), (2, INF, 1, INF)],
        {"cloglog": "none", "probit": "none"},
    ),
    # looked at once from the start, and one that ran on after a late entry
    "found failed when older": (
        [(0, 5, 0, INF), (0, 20, 0, INF), (4, INF, 0, INF), (15, INF, 0, INF)]
        + [(7, INF, 6, INF)],
        {"cloglog": "maximum", "probit": "maximum"},
    ),
    "found failed when younger": (
        [(0, 5, 0, INF), (0, 6, 0, INF), (14, INF, 0, INF), (15, INF, 0, INF)]
        + [(17, INF, 6, INF)],
        {"cloglog": "to beat", "probit": "to beat"},
    ),
    "found failed from the start, running from a late entry": (
        [(0, 5, 0, INF), (0, 9, 0, INF), (14, INF, 4, INF), (15, INF, 6, INF)],
        {"cloglog": "none", "probit": "none"},
    ),
    # only the chance of failing in (1, 2] counts, and laws of any spread give
    # it any value
    "one stretch": (
        [(1, 2, 1, INF)] * 2 + [(2, INF, 1, INF)] * 3,
        {"cloglog": "none", "probit": "none"},
    ),
    # the two that failed were still running before the stretch, so a tight
    # law does best
    "one stretch, the failed units watched before it": (
        [(1, 2, 0.5, INF)] * 2 + [(2, INF, 1, INF)] * 3,
        {"cloglog": "none", "probit": "none"},
    ),
    "failures spread over their windows": (
        [(2, 2, 1, 16), (4, 4, 1, 16), (15, 15, 1, 16)],
        {"probit": "none"},
    ),
    "failures in the middle of their windows": (
        [(4, 4, 1, 16), (4.5, 4.5, 1, 16), (5, 5, 1, 16)],
        {"probit": "maximum"},
    ),
    "failures at the end of their windows": (
        [(16, 16, 1, 16), (12, 12, 1, 12), (20, 20, 3, 20)],
        {"probit": "none"},
    ),
}


@pytest.mark.parametrize(
    "name, link", [(name, link) for name in KNOWN for link in KNOWN[name][1]]
)
def test_known_answers(name, link):
    rows, said = KNOWN[name]
    assert _word(_answer(link, *zip(*rows))) == said[link]


#: Units (s, e, tl, group) said to have a maximum where they have none, or
#: where it was not known (found by a second reader of the proofs).
NOT_A_MAXIMUM = {
    # The first group shares out a chance, and the second follows a law
    # spread out for ever: 2 log(1/2) + 3 log(3 / 11.35) - 3 is not reached
    "a share beside a flat law": (
        [(0, 2, 0, 0), (3, INF, 0, 0)]
        + [(1.05, 1.05, 1, 1), (1.1, 1.1, 1, 1), (1.2, 1.2, 1, 1)]
        + [(6, INF, 1, 1), (7, INF, 1, 1)],
        ["probit"],
    ),
    # A range that starts where the others end, and closes soon after
    "a short range past the age they touch at": (
        [(5, 5.3, 3, 0), (0, 5, 0, 0), (2, 5, 2, 0)],
        ["probit"],
    ),
    # All hold the ages from 5 to 5.000001
    "ranges that overlap by next to nothing": (
        [(5, INF, 1, 0), (2, 5 + 1e-6, 1, 0), (4, 9, 2, 0)],
        LINKS,
    ),
}


@pytest.mark.parametrize("log", [True, False], ids=["log age", "age"])
@pytest.mark.parametrize(
    "name, link",
    [
        (name, link)
        for name, (_, links) in NOT_A_MAXIMUM.items()
        for link in links
    ],
)
def test_no_maximum_is_said_where_there_is_none(name, link, log):
    s, e, tl, group = np.array(NOT_A_MAXIMUM[name][0], dtype=float).T
    if not log:
        s, tl = (np.where(v == 0, -INF, v) for v in (s, tl))
    proof = _answer(link, s, e, tl, Z=_columns(group), log=log)
    assert not proof.exists


def test_a_share_beside_a_flat_law_is_above_every_law():
    rows = np.array(NOT_A_MAXIMUM["a share beside a flat law"][0], float)
    s, e, tl, group = rows.T
    # (these numbers taken as the log ages)
    s, tl = (np.where(v == 0, -INF, v) for v in (s, tl))
    y = np.array([s, e, tl, np.full(s.size, INF)])
    limit = 2 * np.log(0.5) + 3 * np.log(3 / 11.35) - 3
    below = limit - _profile("probit", y, group, [1e-4, 1e-2, 1, 5])
    assert np.all(np.diff(np.r_[0, below]) > 0)
    assert below[0] == pytest.approx(8.0e-5, rel=0.02)
    with np.errstate(over="ignore"):
        ages = {"x": np.exp(np.where(np.isinf(e), s, e)), "tl": np.exp(tl)}
    c = np.where(np.isinf(e), 1, np.where(s == e, 0, -1))
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.LogNormalAFT.fit(**ages, c=c, Z=group)
    assert model.maximum == "no finite maximum"


def test_the_number_to_beat():
    rows = KNOWN["a slope below 0 that proves nothing"][0]
    for link in LINKS:
        # (of the ages: the one exact failure is at 61)
        to_beat = _answer(link, *zip(*rows)).to_beat
        assert to_beat - np.log(61) == pytest.approx(35.582161834, abs=1e-8)


@pytest.mark.parametrize(
    "why, name",
    [
        ("late", "failures early in the time watched"),
        ("law", "ranges with an age in common"),
        ("touch", "ranges that touch, the running unit watched for longer"),
        ("window", "failures spread over their windows"),
        ("end", "failures at the end of their windows"),
        ("entered", "found failed from the start, running from a late entry"),
        ("level", "one stretch"),
        ("touch", "one stretch, the failed units watched before it"),
    ],
)
def test_the_reason_given(why, name):
    assert _answer("probit", *zip(*KNOWN[name][0])).why == why


#: Units (s, e, tl) of two groups, each group watched over one stretch.
LEVEL = {
    "the same stretch": (
        [(1, 2, 1)] * 2 + [(2, INF, 1)] * 3,
        [(1, 2, 1)] * 3 + [(2, INF, 1)] * 2,
    ),
    "a stretch for each group": (
        [(1, 2, 1)] * 2 + [(2, INF, 1)] * 3,
        [(3, 7, 3)] * 3 + [(7, INF, 3)] * 2,
    ),
    "one group watched from the start": (
        [(0, 2, 0)] * 2 + [(2, INF, 0)] * 3,
        [(3, 7, 3)] * 3 + [(7, INF, 3)] * 2,
    ),
}


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("name", LEVEL)
def test_laws_of_any_spread_fit_one_stretch_equally_well(name, link):
    rows = np.array(LEVEL[name][0] + LEVEL[name][1], dtype=float)
    (s, e, tl), group = rows.T, np.repeat([0, 1], 5)
    assert _answer(link, s, e, tl, Z=group[:, None]).why == "level"
    # the best likelihood is that of the two shares, whatever the spread
    with np.errstate(divide="ignore"):
        y = np.log(np.array([s, e, tl, np.full(10, INF)]))
    best = 2 * (2 * np.log(0.4) + 3 * np.log(0.6))
    found = _profile(link, y, group, [0.2, 1, 5, 25])
    assert found == pytest.approx(np.full(4, best), abs=1e-6)
    # one more unit that says anything else, and one spread is the best
    s, e, tl = np.append(s, 1.5), np.append(e, INF), np.append(tl, 1)
    group = np.append(group, 0)
    assert _answer(link, s, e, tl, Z=group[:, None]).why != "level"


@pytest.mark.parametrize("link", LINKS)
def test_a_covariate_that_varies_within_no_group_can_settle_the_spread(link):
    # three stresses on one line: the shares are no longer free
    s, e = np.tile([1, 1, 2, 2], 3), np.tile([2, 2, INF, INF], 3)
    Z = np.repeat([1, 2, 4], 4)[:, None]
    assert _answer(link, s, e, np.ones(12), Z=Z).why == ""


@pytest.mark.parametrize("gap", [1e-7, 1e-8, 1e-9])
def test_ages_that_the_covariates_explain_nearly_are_no_mix(gap):
    """A linear programme takes ages a breadth of 1e-8 off for explained, and
    these were said to have no maximum: they have one, at a tiny spread."""
    x = np.array([1, 1 + gap, 2, 2])
    Z = [[0], [0], [1], [1]]
    tr = [3, 3, INF, INF]
    assert _word(_answer("probit", x, x, 0, tr, Z)) != "none"
    x[1] = 1
    assert _word(_answer("probit", x, x, 0, tr, Z)) == "none"


def test_a_very_short_range_next_to_a_tie():
    """The slope is -5e-11 of its terms here, and came out above 0: "there is
    a maximum", which nothing proves."""
    rows = [
        (1, 1, 0.75, INF),
        (8.25, 8.250000025, 0, INF),
        (2.75, INF, 0.75, INF),
        (10.521238229734974, INF, 8.250000025, INF),
    ]
    assert _word(_answer("cloglog", *zip(*rows), log=False)) == "to beat"


@pytest.mark.parametrize("name", KNOWN)
def test_the_unit_of_time_changes_no_answer(name):
    rows, said = KNOWN[name]
    for link in said:
        for unit in (1e-6, 3.7, 1e6):
            scaled = zip(*[[unit * v for v in row] for row in rows])
            assert _word(_answer(link, *scaled)) in (said[link], "to beat")


@pytest.mark.parametrize("name", KNOWN)
def test_the_origin_changes_no_answer_on_the_age(name):
    """A Gumbel's and a Normal's age has no origin."""
    rows, said = KNOWN[name]
    for link in said:
        words = set()
        for origin in (0.0, -3.0, 1e4):
            moved = [
                [v if np.isinf(v) else v + origin for v in row] for row in rows
            ]
            words.add(_word(_answer(link, *zip(*moved), log=False)))
        # (far from 0 the ages' rounding may leave it open)
        assert len(words - {"to beat"}) <= 1


@pytest.mark.parametrize("link", LINKS)
def test_a_row_for_several_units_is_as_many_rows(link):
    rng = np.random.default_rng(17)
    for kind in ("ranges", "ranges alone", "end"):
        if link not in KINDS[kind]:
            continue
        for _ in range(25):
            (s, e, tl, tr), group = _sample(rng, kind, 2)
            n = rng.integers(1, 5, s.size)
            Z = group[:, None]
            one = _answer(link, s, e, tl, tr, Z, n)
            many = [np.repeat(v, n, axis=0) for v in (s, e, tl, tr, Z)]
            other = _answer(link, *many)
            assert (one.why, one.exists) == (other.why, other.exists)
            if one.to_beat is not None:
                assert one.to_beat == pytest.approx(other.to_beat, abs=1e-9)


# -- through the fits ---------------------------------------------------------

Z = np.array([0, 0, 0, 1, 1, 1.0])
REFUSED = [
    (
        "LogNormalAFT",
        dict(x=[5, 6, 20, 7, 5, 22], c=[0, 0, 1] * 2, tl=[4, 4, 5, 5, 4, 6]),
        "every unit entered late, and the failures came no later",
    ),
    (
        "LogNormalAFT",
        dict(x=[2, 4, 15, 2, 3, 15], tl=[1] * 6, tr=[16] * 6),
        "spread at least as widely as under a power of the age",
    ),
    (
        "LogNormalAFT",
        dict(
            x=[30, 30, 32, 40, 33, 34],
            tl=[1, 2, 5, 1, 2, 4],
            tr=[30, 30, 32, 40, 33, 34],
        ),
        "come nearest to one age",
    ),
    (
        "WeibullPH",
        dict(x=[5, 6, 20, 7, 5, 22], c=[-1, -1, 1] * 2, tl=[0, 0, 5, 0, 0, 6]),
        "every unit found failed was watched from the start and every unit",
    ),
    (
        "WeibullPH",
        dict(
            x=[[1, 3], [2, 5], [2, 2], [6, 9], [7, 12], [8, 8]],
            c=[2, 2, 1] * 2,
            tl=[0.5] * 6,
        ),
        "together separate the units found failed from those still running",
    ),
]


@pytest.mark.parametrize("name, data, words", REFUSED)
def test_a_fit_refuses_data_with_no_maximum(name, data, words):
    fitter = getattr(sp, name)
    with pytest.raises(NoFiniteMaximumError, match="No finite maximum") as err:
        fitter.fit(Z=Z, **data)
    message = str(err.value)
    # what happened, and what to do
    assert words in message and "fixed={...}" in message


def _level_data(name):
    s, e, tl = np.array(LEVEL[name][0] + LEVEL[name][1], dtype=float).T
    c = np.where(np.isinf(e), 1, 2)
    x = np.column_stack([s, np.where(np.isinf(e), s, e)])
    return dict(x=x, c=c, tl=tl, Z=np.repeat([1.0, 2.0], 5))


LIVES = {
    "Weibull": (sp.Weibull, life_models.Power, {"beta": 2.0}),
    "LogNormal": (sp.LogNormal, life_models.Power, {"sigma": 0.5}),
    "Normal": (sp.Normal, life_models.Linear, {"sigma": 2.0}),
}
HELD = {
    "WeibullPH": {"beta": 2.0},
    "WeibullAFT": {"beta": 2.0},
    "GumbelPH": {"sigma": 1.5},
    "LogNormalAFT": {"sigma": 0.5},
}


@pytest.mark.parametrize("data", LEVEL)
@pytest.mark.parametrize("name", [*HELD, *LIVES])
def test_no_single_best_fit_unless_the_spread_is_held(name, data):
    """There is a highest likelihood, so it is not called a missing maximum;
    the fit with the spread held gives the shares seen, in each group."""
    if name in LIVES:
        law, life, held = LIVES[name]
        fitter = AcceleratedLife(law, life)
    else:
        fitter, held = getattr(sp, name), HELD[name]
    data = _level_data(data)
    with pytest.raises(NoFiniteMaximumError) as err:
        fitter.fit(**data)
    said = str(err.value)
    assert said.startswith("No single best fit: the units of each group")
    assert "at more than one age" in said and "fixed={...}" in said
    model = fitter.fit(**data, fixed=held)
    best = -2 * (2 * np.log(0.4) + 3 * np.log(0.6))
    assert model.neg_ll() == pytest.approx(best, abs=1e-6)
    assert model.maximum != "no finite maximum"


def test_no_single_best_fit_in_the_same_words_without_windows():
    data = dict(x=[1, 1, 3, 3], c=[-1, 1, -1, 1], Z=[0, 0, 1, 1])
    with pytest.raises(NoFiniteMaximumError) as err:
        sp.WeibullPH.fit(**data)
    said = str(err.value)
    assert said.startswith("No single best fit: the age and the covariates")
    assert "at more than one age" in said and "fixed={...}" in said
    model = sp.WeibullPH.fit(**data, fixed={"beta": 2.0})
    assert model.neg_ll() == pytest.approx(4 * np.log(2), abs=1e-9)


@pytest.mark.parametrize(
    "law, life, rate",
    [
        ("LogNormal", "Power", "at a rate that falls as one over the age"),
        ("Normal", "Linear", "at a constant rate"),
    ],
)
def test_a_life_model_is_asked_too(law, life, rate):
    stress = np.array([1, 1, 1, 2, 2, 2.0])
    fitter = AcceleratedLife(getattr(sp, law), getattr(life_models, life))
    x, tl = [5, 6, 20, 7, 5, 22], [4, 4, 5, 5, 4, 6]
    with pytest.raises(
        NoFiniteMaximumError, match="every unit entered late"
    ) as err:
        fitter.fit(x=x, c=[0, 0, 1] * 2, tl=tl, Z=stress)
    assert rate in str(err.value) and "the stresses" in str(err.value)


def test_a_fit_below_the_number_to_beat_is_no_maximum():
    """One late failure in a long window: neither refused nor settled. A fit
    that is no better than the law spread out for ever says so."""
    rows = KNOWN["a slope below 0 that proves nothing"][0]
    s, e, tl, _ = np.array(rows, dtype=float).T
    c = np.where(s == e, 0, np.where(np.isinf(e), 1, 2))
    x = np.column_stack([s, np.where(np.isinf(e), s, e)])
    group = np.arange(len(s)) % 2
    model = sp.WeibullPH.fit(x=x, c=c, tl=tl, Z=group.astype(float))
    limit = _answer("cloglog", s, e, tl, Z=group[:, None])
    assert limit.to_beat is not None
    assert model.neg_ll() < limit.to_beat


def test_not_asked_where_a_refusal_is_not_wanted(monkeypatch):
    """A bootstrap's refits and ``fit_anyway`` do without it."""

    def asked(*args):
        raise AssertionError("asked")

    monkeypatch.setattr(_no_maximum, "windowed_proof", asked)
    data = dict(x=[15, 16, 12, 17, 19, 14], tl=[4, 4, 5, 5, 4, 6], Z=Z)
    with pytest.raises(AssertionError, match="asked"):
        sp.LogNormalAFT.fit(**data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():
            sp.LogNormalAFT.fit(**data)
        with quiet_maximum_warnings():
            sp.LogNormalAFT.fit(**data)


def test_not_asked_without_a_window(monkeypatch):
    def asked(*args):
        raise AssertionError("asked")

    monkeypatch.setattr(_no_maximum, "windowed_proof", asked)
    sp.LogNormalAFT.fit(x=[15, 16, 12, 17, 19, 14], Z=Z)


def test_two_alike_settle_it_where_some_entered_late():
    """Theorem 14: a unit from the start alive at some age, and one like it
    that failed, leave no flat way; Corollary 4: one exact failure from the
    start is both."""
    s, e = [9, 0, 10, 1, 3], [9, 5, 11, INF, INF]
    Z = [[1], [0], [1], [0], [1]]
    late, one = [3, 4, 4, 0, 2], [0, 4, 4, 0, 2]
    for tl in (late, one):
        assert _answer("cloglog", s, e, tl, Z=Z).exists
    # Where a rule explains every row it is not claimed
    for alike in (
        _answer("cloglog", [4, 4, 2], [4, 4, INF], [0, 3, 0]),
        _answer("cloglog", [2, 6], [2, 6], [0, 3], Z=[[0], [1]]),
    ):
        assert not alike.exists


def test_a_fit_that_stops_short_of_a_proven_maximum_says_there_is_one():
    x = [[9, 9], [5, 5], [10, 11], [1, 1], [3, 3]]
    with pytest.warns(UserWarning, match="have a best answer") as said:
        model = sp.WeibullPH.fit(
            x, Z=[1, 0, 1, 0, 1], c=[0, -1, 2, 1, 1], tl=[3, 4, 4, 0, 2]
        )
    assert len(said) == 1
    assert "may have no maximum" not in str(said[0].message)
    assert model.maximum == "unverified" and model.maximum_exists is True
    assert model.params[1] == pytest.approx(15.1006, abs=1e-3)


# -- a top that is one --------------------------------------------------------


@pytest.mark.parametrize(
    "power, exists, none", [(10, 1, 1), (20, 1, 0), (40, 0, 0)]
)
def test_no_answer_from_a_climb_that_stops_short(power, exists, none):
    """Three groups, two of which differ by ``apart`` in one covariate. The
    best flat law gives each group its own rate, failures over time watched,
    and its slope tells whether there is a maximum. A climb whose steps are
    damped moves the two nearly equal groups together, and stopped at another
    law: of 200 samples 12 were answered wrongly. Data are only refused where
    the likelihood bends well in every direction."""
    apart = 2.0**-power
    group = np.array([0, 0, 1, 1, 2, 2, 2])
    X = np.array([[1, 0, 0], [1, 1, 1], [1, 0, apart]], float)[group]
    ones, ever = np.ones(7), np.full(7, INF)
    for seed in range(200):
        rng = np.random.default_rng([21, seed])
        s = np.round(rng.random(7), 2) + 0.01
        entry = np.round(s * rng.random(7), 2) * 0.9
        seen = Seen(s, s.copy(), entry, ever, X, ones, 1e-10, 0.0)
        watched = s - entry
        rate = (np.bincount(group) / np.bincount(group, watched))[group]
        slope = np.sum(s / rate + 1 / rate**2)
        slope -= np.sum((s**2 - entry**2) / 2 + watched / rate)
        with np.errstate(all="ignore"):
            way = _flat(seen, "probit")
        assert (way is None) is not (exists or none)
        if way is not None:
            # (the rows alone can show it too)
            shown = none or _early_in_every_group(seen)
            assert way.rises == (slope > 0)
            assert way.top == bool(slope < 0 and shown)


def test_a_point_short_of_the_top_is_not_taken_for_it(monkeypatch):
    def hill(k):
        off = k - np.array([1.0, 2.0])
        return -0.5 * float(off @ off), -off, -np.eye(2)

    assert _top(hill, np.zeros(2)).firm
    monkeypatch.setattr(windowed, "_climb", lambda f, k: k)
    near = np.array([1.0, 2.0])
    assert _top(hill, near + 1e-9) is not None
    assert _top(hill, near + 1e-7) is None


def test_a_refusal_allows_for_what_is_missing():
    one, none = np.ones(2), np.full(2, INF)
    seen = Seen(one, one, 0 * one, none, np.eye(2), one, 1e-10, 0.0)
    top, slope = _Top(one, bend=np.eye(2)), -2e-6
    assert top.none(slope, seen)
    # with nothing missing there is still room for rounding
    assert not top.none(-5e-7, seen)
    assert top._replace(missing=1e-14).none(slope, seen)
    assert not top._replace(missing=1e-13).none(slope, seen)
    # and for rows that count for less than a unit
    light = seen._replace(n=np.array([1.0, 0.01]))
    assert not top._replace(missing=1e-14).none(slope, light)
    assert not top._replace(firm=False).none(slope, seen)
    # (a weight so small that the bound itself does not hold)
    light = seen._replace(n=np.array([1.0, 1e-15]))
    assert not top._replace(missing=1e-17).none(-0.95, light)


def test_whether_the_top_is_near():
    top = _Top(np.ones(2), missing=1e-6, bend=np.diag([1.0, 1e-4]))
    assert top.near(np.eye(2), np.array([1.0, 1.0]))
    # the third derivative bound that a half of A allows, and one beyond
    assert top.near(np.eye(2), np.array([1.0, 4.9]))
    assert not top.near(np.eye(2), np.array([1.0, 5.1]))
    # what the function still rises to, by the lemma
    assert top.ceiling(0.0) >= 1.39e-6


def test_how_fast_a_bend_falls():
    """The bend a step ``d`` away beside ``exp(-c |d|)`` of it."""
    s, entry = np.array([0.5, 0.5, 0.5]), np.array([0.2, 0.2, 0.2])
    e, never = np.array([0.5, 0.9, INF]), np.full(3, INF)
    seen = Seen(s, e, entry, never, np.eye(3), np.ones(3), 1e-10, 0.0)

    def bend(link, eta):
        # of an exact failure and of a range, by the definition
        if link == "probit":
            half = 0.2 * eta[1]
            return np.array([eta[0] ** -2, (0.2 / np.sinh(half)) ** 2])
        x = 0.4 * np.exp(eta[1])
        q = x / np.expm1(x)
        found = q * (x + q - 1) + 0.3 * np.exp(eta[1])
        return np.array([0.3 * np.exp(eta[0]), found])

    for link, places in (("probit", (0.3, 3, 30)), ("cloglog", (-3, 1, 3))):
        for place in places:
            k = np.full(3, float(place))
            turns = _turns(seen, link, k)[:2]
            for part in (-1.0, -0.3, 0.3, 1.0):
                step = part * np.log(2) / turns
                there = bend(link, k[:2] + step)
                least = np.exp(-turns * np.abs(step)) * bend(link, k)
                assert np.all(there >= least * (1 - 1e-12))


@pytest.mark.parametrize("ended", [False, True])
def test_a_slope_alone_does_not_show_a_maximum(monkeypatch, ended):
    """With covariates a law has to be found above every flat one."""
    s, one = np.array([0.5, 0.6, 0.4, 0.55]), np.ones(4)
    X = np.array([[1, 0], [1, 0], [1, 1], [1, 1]], float)
    end = one if ended else np.full(4, INF)
    seen = Seen(s, s, 0 * s, end, X, one, 1e-10, 0.0)

    def rises():
        with np.errstate(all="ignore"):
            return (_ended(seen) if ended else _flat(seen, "probit")).rises

    assert rises()
    monkeypatch.setattr(windowed, "law_above", lambda *asked: False)
    assert not rises()


def test_nothing_is_told_where_the_top_may_be_far(monkeypatch):
    s, one = np.array([0.5, 0.9, 0.4, 0.8]), np.ones(4)
    X = np.array([[1, 0], [1, 0], [1, 1], [1, 1]], float)
    for end in (np.full(4, INF), one):
        seen = Seen(s, s, 0 * s, end, X, one, 1e-10, 0.0)
        ways = [_ended] if end is one else [_flat]
        for way in ways:
            asked = (seen,) if way is _ended else (seen, "probit")
            with np.errstate(all="ignore"):
                assert way(*asked) is not None
                with monkeypatch.context() as held:
                    held.setattr(_Top, "near", lambda self, X, turns: False)
                    assert way(*asked) is None


def test_whether_units_are_rightly_held_at_the_corner(monkeypatch):
    """Two failures, at z = 0 and 1, and a unit still running at z = -1 that
    pulls between. By hand: with ``x'k = (a, 2 a, 0)`` the slopes are 0 for
    a share ``c`` of its 0.6 where ``1/a - 0.5 + 1/(2 a) - 0.9 = 0.6 c``
    and ``1/(2 a) - 0.9 = -0.6 c``."""
    X = np.array([[1, 0], [1, 1], [1, -1]], float)
    s = np.array([0.5, 0.9, 0.6])
    e, never = np.array([0.5, 0.9, INF]), np.full(3, INF)
    seen = Seen(s, e, 0 * s, never, X, np.ones(3), 1e-10, 0.0)
    corner = np.array([False, False, True])
    a = 2 / 2.3
    share = (0.9 - 0.5 / a) / 0.6
    assert 0 < share < 1
    assert _held_right(seen, np.array([a, a]), corner)
    # the search finds it, and tells nothing where it is not right
    with np.errstate(all="ignore"):
        assert_allclose(_flat_probit(seen)[1].k, [a, a], rtol=1e-6)
        with monkeypatch.context() as held:
            held.setattr(windowed, "_held_right", lambda *asked: False)
            assert _flat_probit(seen) is None
    # another rate, or a unit that runs for too short a time to balance it
    assert not _held_right(seen, np.array([a, a]) * 1.001, corner)
    s[2] = 0.3
    assert not _held_right(seen, np.array([a, a]), corner)


def test_a_best_value_with_units_at_the_corner_is_the_best_or_not_known():
    """The fourth unit still ran with next to the covariates of the failure
    before it. Held at 0 it leaves a value 0.54 below another flat law's."""
    X = np.array(
        [[1, -0.3, -0.1, -0.4]] * 2
        + [[1, -1.2, -1.3, 0.2]]
        + [[1, -1.2000014216419435, -1.3000009046812369, 0.19999870759823324]]
        + [[1, -0.3, 0.3, 0.7]] * 2
        + [[1, 1.5, 0.3, 0.4]] * 2
    )
    failed = np.array([1, 1, 1, 0, 1, 1, 1, 0], dtype=bool)
    n = np.array([105630, 297004, 3, 33974, 14628, 175, 836193, 977.0])
    s = np.array(
        [0.15166461159062883, 0.2651048088779285, 1.0, 0.5745992601726264]
        + [0.39950678175092474, 0.23674475955610355]
        + [0.016029593094944512, 0.7299630086313192]
    )
    entry = np.array([0.08645, 0.03135, 0.06175, 0.13015])
    entry = np.r_[entry, 0.09785, 0.0969, 0.01045, 0.15675]
    e, never = np.where(failed, s, INF), np.full(8, INF)
    seen = Seen(s, e, entry, never, X, n, 1e-10, 0.0)
    with np.errstate(all="ignore"):
        found = _flat_probit(seen)
    assert found is None or found[0] > 3677738.06


def test_a_group_with_a_failure_is_not_held_at_the_corner():
    """The last group's rate is a millionth of the first's. With its unit that
    still ran held at 0, the best value came out 39 too low."""
    group = np.repeat(np.arange(4), 2)
    X = np.array(
        [[1, -0.6, 1.3, -2.5], [1, -0.6749999999999999, 1.1875, -2.45]]
        + [[1, -1.6, 1.1, -0.7], [1, -1.1, 0.3, 0.6]]
    )[group]
    n = np.array([552774, 7788, 13, 88, 173765, 3890, 2, 178565.0])
    failed = np.array([1, 1, 1, 1, 1, 0, 1, 0], dtype=bool)
    ages = [0.134, 0.457, 0.043, 0.716, 0.944, 0.918, 0.975, 0.85]
    s = np.array(ages) / 0.975
    entry = 0.95 * np.array(
        [0.11, 0.175, 0.03, 0.149, 0.429, 0.447, 0.457, 0.34]
    )
    e, none = np.where(failed, s, INF), np.full(8, INF)
    seen = Seen(s, e, entry, none, X, n, 1e-10, 0.0)
    rate = np.bincount(group, n * failed)
    rate = (rate / np.bincount(group, n * (s - entry)))[group]
    assert rate.min() < 1e-6 * rate.max()
    with np.errstate(all="ignore"):
        value, _ = _flat_probit(seen)
    best = np.sum(n * failed * np.log(rate) - n * rate * (s - entry))
    assert value == pytest.approx(best, rel=1e-9)
