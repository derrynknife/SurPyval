"""Windows of two causes, of which one alone has no best law: refused only
where the two together are proven to have none
(``competing_risks._alone``)."""

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.competing_risks import (
    ParametricCompetingRisks,
    _alone,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway
from surpyval.utils.warnings import ignoring_warnings

#: The windows of cause "a" reach past the only one of "b"
WIDE = ([[1, 2]] * 10 + [[5.9, 8]] * 10 + [[5, 6]], ["a"] * 20 + ["b"])


def _fit(rows, causes, c=None, dist=surv.Weibull):
    x = np.array(rows, dtype=float)
    c = [2] * len(x) if c is None else c
    with ignoring_warnings():
        return ParametricCompetingRisks.fit(x, causes, c=c, dist=dist)


def _none(rows, causes, c=None, dist=surv.Weibull, cause="b"):
    x = np.array(rows, dtype=float)
    c = np.array([2] * len(x) if c is None else c)
    e = np.array(causes, dtype=object)
    start = float(dist.support[0])
    seen = _alone.seen_by(
        cause, ["a", "b"], start, x, c, np.ones(len(x)), e, None
    )
    return _alone.proven_none(dist, seen, start)


def test_a_cause_that_would_gather_in_anothers_window_is_fitted():
    """ "b" alone gathers in (5.9, 6]; with the ten units of "a" that failed
    up to 8 that costs more than it gives."""
    assert not _none(*WIDE)
    model = _fit(*WIDE)
    # (Nelder and Mead's method on the likelihood by the trapezium rule)
    assert model.neg_ll() == pytest.approx(44.760439, abs=1e-4)
    np.testing.assert_allclose(
        model.models["b"].params, [11.8277, 4.3465], rtol=1e-3
    )
    # ever more gathered it is far less likely
    assert model.maximum != "no finite maximum"


@pytest.mark.parametrize(
    "rows, c",
    [
        # every window of "a" is over by the time "b" would gather at
        ([[1, 2], [3, 4], [5, 6]], [2, 2, 2]),
        ([[1, 2], [3, 5], [5, 6]], [2, 2, 2]),
        # at a known age, in a window of "a"
        ([[1, 2], [3, 8], [5, 5]], [2, 2, 0]),
    ],
)
def test_no_best_answer(rows, c):
    causes = ["a", "a", "b"]
    assert _none(rows, causes, c)
    with pytest.raises(NoFiniteMaximumError):
        _fit(rows, causes, c)


@pytest.mark.parametrize(
    "rows, causes, c",
    [
        # "b" would gather after 5.5, by when "a" has taken more units
        ([[1, 2], [3, 5.5], [5, 6]], ["a", "a", "b"], [2, 2, 2]),
        # "a" would gather about 7, two years after its window opened
        (
            [[2, 2], [4, 4], [5, 7], [7, 7]],
            [None, "b", "a", None],
            [1, 0, 2, 1],
        ),
    ],
)
def test_gathering_later_than_the_window_opens_proves_nothing(rows, causes, c):
    for cause in "ab":
        assert not _none(rows, causes, c, cause=cause)
    try:
        model = _fit(rows, causes, c)
    except ValueError as err:
        # (the search came to no peak, and nothing is claimed of the data)
        assert type(err) is NoFiniteMaximumError
        assert "whether there is one is not known" in str(err)
    else:
        # (nor, where the search finds it, is it hidden)
        assert model.maximum in ("not proven", "no finite maximum")


def test_a_window_that_starts_at_the_known_age_is_not_enough():
    """ "b" failed at 5, and two units of "a" in windows from 5: a law of "b"
    gathered there leaves them no chance."""
    rows, causes = [[1, 2], [5, 8], [5, 9], [5, 5]], ["a", "a", "a", "b"]
    assert not _none(rows, causes, [2, 2, 2, 0])


def test_the_same_chance_at_every_age():
    """Every failure of "b" was found at a first look, and later looks
    found no larger share."""
    rows = [[0, 1], [0, 1], [2, 3], [3, 4], [6, 6], [7, 7]]
    causes, c = ["b", "b", "a", "a", None, None], [-1, -1, 2, 2, 1, 1]
    assert _none(rows, causes, c)
    # a rise with age gives "b" a law
    later = [[0, 9], [0, 9], *rows[2:], [10, 10]]
    assert not _none(later, [*causes, None], [*c, 1])


def test_an_exponential_of_first_looks_alone():
    rows = [[0, 1], [0, 2]]
    assert _none(rows, ["b", "b"], [-1, -1], surv.Exponential)
    assert not _none(rows, ["a", "b"], [-1, -1], surv.Exponential)


def test_few_ages_of_a_family_with_more_parameters():
    """Three parameters for one window: too few to be known well, which does
    not prove that there is no best answer; and the search finds none."""
    rows = [[1, 2], [3, 4], [5, 6], [8, 8]]
    args = rows, ["a", "a", "b", None], [2, 2, 2, 1], surv.ExpoWeibull
    with pytest.raises(
        NoFiniteMaximumError, match="is not known.*cause 'b'"
    ) as err:
        _fit(*args)
    assert type(err.value) is NoFiniteMaximumError


def test_moves_that_a_law_cannot_be_spread_by_do_not_refuse_the_data():
    from surpyval.multistate import ParametricMultiState

    x = [[1, 2], [5.9, 8], [5.9, 8], [1, 2], [5, 6]]
    with ignoring_warnings():
        model = ParametricMultiState.fit(
            x,
            ["a", "a", "a", "a", "b"],
            ["s"] * 5,
            dist=surv.Weibull,
        )
    assert np.isfinite(model.neg_ll())


W, L, G = surv.Weibull, surv.LogNormal, surv.Gamma


@pytest.mark.parametrize(
    "rows, c, causes, dist",
    [
        ([[0, 3]] + [[3, 3]] * 199, [2] + [1] * 199, "a", W),
        ([[0, 3]] * 5 + [[3, 3]] * 3, [2] * 5 + [1] * 3, "abbbd", (W, L, W)),
        ([[0, 3]] * 5 + [[3, 3]] * 3, [2] * 5 + [1] * 3, "abbbd", (W, G, W)),
        ([[0, 1]] * 9 + [[1, 1]] * 4, [2] * 9 + [1] * 4, "aaaabbbbb", (W, L)),
    ],
)
def test_all_seen_at_one_age_have_no_single_best_answer(rows, c, causes, dist):
    """Any shapes give the shares seen by the one age (Theorem 25)."""
    causes = list(causes) + [None] * (len(rows) - len(causes))
    if isinstance(dist, tuple):
        dist = dict(zip("abd", dist))
    with pytest.raises(NoFiniteMaximumError, match="no single best answer"):
        _fit(rows, causes, c, dist)


@pytest.mark.parametrize("dist", [surv.Normal, W, L, surv.Gumbel])
@pytest.mark.parametrize(
    "rows, c, causes",
    [
        ([[0.75, 1]] * 20, [2] * 20, "a" * 8 + "b" * 7 + "d" * 5),
        ([[0.5, 1]] * 8 + [[0.6, 2]] * 7, [2] * 15, "a" * 8 + "b" * 7),
    ],
)
def test_one_age_in_every_window_has_no_best_answer(rows, c, causes, dist):
    with pytest.raises(NoFiniteMaximumError, match="no maximum"):
        _fit(rows, list(causes), c, dist)


def test_laws_stretched_about_an_age_in_every_window():
    """The two halves of Theorem 25 on the likelihood itself."""
    # (the chances by plain sums)
    y = np.linspace(-30, 30, 200001)

    def chances(places, slopes, low, high):
        z = [(y - m) * b for m, b in zip(places, slopes)]
        s = [np.exp(-np.exp(np.minimum(v, 700))) for v in z]
        f = [
            b * np.exp(np.minimum(v, 700)) * w for b, v, w in zip(slopes, z, s)
        ]
        inside = (y > low) & (y <= high)
        step = y[1] - y[0]
        return [float(np.sum(f[k] * s[1 - k] * inside) * step) for k in (0, 1)]

    places, slopes = np.array([0.7, 1.2]), np.array([1.3, 0.6])
    tau = 0.4
    was = chances(places, slopes, -np.inf, tau)
    inside = chances(places, slopes, 0.1, 0.8)
    for s in (0.5, 0.2):
        to = tau + s * (places - tau)
        now = chances(to, slopes / s, -np.inf, tau)
        np.testing.assert_allclose(now, was, atol=1e-3)
        closer = chances(to, slopes / s, 0.1, 0.8)
        assert np.all(np.array(closer) > inside)
        inside = closer


def _together(rows, c, causes, dists):
    x, c = np.array(rows, dtype=float), np.array(c)
    e = np.array(causes, dtype=object)
    return _alone.together(dists, ["a", "b"], x, c, np.ones(len(x)), e, None)


def test_what_is_not_proven_of_all_the_laws_at_once():
    one = [[0, 3], [0, 3], [3, 3]], [2, 2, 1], ["a", "b", None]
    assert _together(*one, [W, W]) == "many"
    # one parameter each: the shares fix it
    rate = [surv.Exponential, surv.Rayleigh]
    assert _together(*one, rate) is None
    # a unit running at another age, or a second age of inspection
    other = [[0, 3], [0, 3], [2, 2]], [2, 2, 1], ["a", "b", None]
    assert _together(*other, [W, L]) == "none"
    assert _together(*other, [W, G]) is None
    later = [[0, 3], [0, 3], [4, 4]], [2, 2, 1], ["a", "b", None]
    assert _together(*later, [W, W]) is None
    # a known age
    known = [[0, 3], [2, 2]], [2, 0], ["a", "b"]
    assert _together(*known, [W, W]) is None


def test_a_late_entry_is_not_covered():
    """A chance given the entry can be higher than the limit is."""
    x, c = np.array([[0, 3], [1, 3], [3, 3]], dtype=float), np.array([2, 2, 1])
    e = np.array(["a", "b", None], dtype=object)
    for rows in (x, np.array([[0, 3], [1, 4], [0.5, 3.5]])):
        c_k = c if rows is x else np.array([2, 2, 2])
        e_k = e if rows is x else np.array(["a", "b", "a"], dtype=object)
        # the second unit entered at 1
        entry = np.array([-np.inf, 1.0, -np.inf])
        got = [
            _alone.together([W, W], ["a", "b"], rows, c_k, np.ones(3), e_k, t)
            for t in (None, np.full(3, -np.inf), entry)
        ]
        assert got[2] is None
        assert got[0] == got[1]
    assert got[0] == "none"


@pytest.mark.parametrize(
    "rows, c, dists",
    [
        # a Normal gives a chance to the ages before 0, or before 1
        ([[0, 2]] * 4 + [[2, 2]] * 3, [2] * 4 + [1] * 3, (surv.Normal, W)),
        ([[1, 2]] * 4 + [[2, 2]] * 3, [2] * 4 + [1] * 3, (surv.Gumbel, L)),
        ([[0, 5]] * 4, [2] * 4, (surv.Normal, surv.Exponential)),
    ],
)
def test_a_law_that_begins_before_the_only_window(rows, c, dists):
    """The third part of Theorem 25: the shares seen are never reached."""
    causes = ["a", "b", "b", "b", None, None, None][: len(rows)]
    assert _together(rows, c, causes, list(dists)) == "none"
    with pytest.raises(NoFiniteMaximumError):
        _fit(rows, causes, c, dict(zip("ab", dists)))


def test_a_law_before_one_of_two_windows_is_not_covered():
    rows, c = [[0, 2], [1, 2], [2, 2]], [2, 2, 1]
    causes = ["a", "b", None]
    assert _together(rows, c, causes, [surv.Normal, W]) is None
    # a cause without a failure, of which the best share is 0
    one = [[0, 2], [0, 2], [2, 2]], c, ["a", "a", None]
    assert _together(*one, [surv.Normal, W]) is None
    early = [[2, 2], [2, 2], [0, 0]], [-1, -1, 1], ["a", "b", None]
    assert _together(*early, [surv.Normal, W]) is None


def test_a_search_on_its_way_to_a_limit_is_refused():
    """All found failed, in two windows: the best chances have a sum of 1."""
    rows = [[1, 5], [0, 1], [1, 5], [1, 5]]
    x, c, n = np.array(rows, dtype=float), [2] * 4, np.ones(4)
    e = np.array(list("abbb"), dtype=object)
    since = np.full(4, -np.inf)
    most = 4 * np.log(4) - 2 * np.log(2)
    assert _alone.at_a_limit(x, c, n, e, since, 0.0, most + 1e-7)
    assert not _alone.at_a_limit(x, c, n, e, since, 0.0, most + 1e-3)
    # no such limit where windows overlap, or with one that has no end
    for other in ([1, 4], [1, np.inf]):
        rows_ = np.vstack([x[:3], other])
        assert not _alone.at_a_limit(rows_, c, n, e, since, 0.0, 0.0)
    with pytest.raises(
        NoFiniteMaximumError, match="whether there is one is not known"
    ):
        # (of three causes, for which nothing is proven)
        _fit([*rows, [1, 5]], list("abbdd"), None, L)


@pytest.mark.parametrize(
    "windows, causes, entry, most",
    [
        # a cause not known: its chance holds those of the known causes
        (
            [[5, 7]] * 5 + [[3, 5], [1, 3]],
            ["b", "a", None, None, None, "a", None],
            None,
            10.32,
        ),
        # late entries: each chance is divided by that of getting there
        (
            [[8, 11]] * 3 + [[11, 13], [8, 11], [11, 13], [11, 13]],
            list("aaaaaba"),
            [7.2, 0, 7.2, 5.5, 4, 5.5, 9.9],
            6.690,
        ),
    ],
)
def test_no_such_limit_for_other_data(windows, causes, entry, most):
    """The fit is higher than the shares of the windows would allow."""
    x = np.array(windows, dtype=float)
    with ignoring_warnings(), fit_anyway():
        model = ParametricCompetingRisks.fit(x, causes, c=[2] * 7, tl=entry)
    assert model.neg_ll() < most - 0.1
    since = np.zeros(7) if entry is None else np.array(entry)
    e = np.array(causes, dtype=object)
    n = np.ones(7)
    assert not _alone.at_a_limit(x, [2] * 7, n, e, since, 0.0, model.neg_ll())
    if entry is None:
        # an ordinary peak, which is given
        assert model.maximum == "not proven"
        given = ParametricCompetingRisks.fit(x, causes, c=[2] * 7)
        assert given.neg_ll() == pytest.approx(model.neg_ll(), abs=1e-9)


def test_a_family_that_need_not_gather_is_not_covered():
    """A Gamma gives a chance to the ages before 1, and Theorem 25 asks for
    a location and a slope there."""
    rows, c = [[1, 3], [1, 3], [3, 3]], [2, 2, 1]
    assert _together(rows, c, ["a", "b", None], [W, W]) == "none"
    assert _together(rows, c, ["a", "b", None], [W, G]) is None


@pytest.mark.parametrize("dist", [W, L])
@pytest.mark.parametrize(
    "windows, causes, n",
    [
        (
            [[0, 1], [1, 2], [2, 4], [4, 6], [6, 7], [6, 7]],
            "aaaaab",
            [7, 8, 3, 5, 1, 8],
        ),
        ([[0, 1], [1, 3], [3, 6], [6, 9], [6, 9]], "aaaab", [2, 3, 2, 1, 8]),
        # with a unit running before the window, and a cause not known in it
        ([[0, 1], [6, 9], [6, 9], [6, 9], [5, 5]], "aab??", [2, 3, 2, 1, 8]),
    ],
)
def test_all_of_one_cause_in_the_last_window(windows, causes, n, dist):
    """The law gathers inside the window (Theorem 26)."""
    e = [None if k == "?" else k for k in causes]
    x = np.array(windows, dtype=float)
    c = np.where(x[:, 0] == x[:, 1], 1, 2)
    args = x, c, np.array(n), np.array(e, dtype=object), None
    law = _alone.in_the_last_window([dist, dist], ["a", "b"], *args)
    assert law == "b"
    with pytest.raises(NoFiniteMaximumError):
        ParametricCompetingRisks.fit(x, e, c=c, n=n, dist=dist)
    # not where a unit outlived the window, a third cause was in it, or one
    # not known failed before it
    for row, k, flag in (([9, 9], None, 1), ([0, 1], None, 2)):
        more = np.vstack([x, row]), np.append(c, flag), np.append(n, 1)
        after = *more, np.append(args[3], [k]), None
        assert (
            _alone.in_the_last_window([dist, dist], ["a", "b"], *after) is None
        )
    three = [dist] * 3, ["a", "b", "d"]
    assert _alone.in_the_last_window(*three, *args) is None


def test_no_law_does_as_well_as_one_gathered_in_the_last_window():
    """Theorem 26 on the chances themselves, by sums over a fine axis."""
    t = np.linspace(0, 12, 240001)[1:]
    rng = np.random.default_rng(26)
    low, high = 3.0, 5.0
    inside = (t > low) & (t <= high)
    step = t[1] - t[0]
    for _ in range(20):
        a, b = (
            surv.Weibull.from_params(
                [rng.uniform(1.5, 8), rng.uniform(0.6, 6)]
            )
            for _ in range(2)
        )
        S, f = a.sf(t), a.df(t)
        p = float(np.sum(b.df(t) * S * inside) * step)
        q = float(np.sum(f * b.sf(t) * inside) * step)
        at = np.linspace(low, high, 20001)[1:-1]
        theirs, ours = float(a.sf(low)) - a.sf(at), a.sf(at)
        assert np.any((ours > p) & (theirs > q))


def test_a_law_that_shrinks_inside_a_window_is_no_peak():
    """With a cause not known before the window nothing is proven, and the
    law of "b" runs off: to the shares of the data, the most there is."""
    windows = [[0, 1], [0, 1], [1, 2], [1, 2], [1, 2]]
    causes, n = ["a", None, "a", "b", None], [4, 1, 5, 6, 1]
    x = np.array(windows, dtype=float)
    with pytest.warns(UserWarning, match="cause 'b' gathers at the one age 1"):
        model = ParametricCompetingRisks.fit(x, causes, c=[2] * 5, n=n)
    assert model.maximum == "no finite maximum"
    most = 5 * np.log(5 / 17) + 12 * np.log(12 / 17)
    # (of the twelve in the second window, the causes of eleven are known)
    most += 5 * np.log(5 / 11) + 6 * np.log(6 / 11)
    assert model.neg_ll() == pytest.approx(-most, abs=1e-5)


def test_the_theorems_are_asked_before_every_search():
    """One failure of "b", found at a first look: by itself it has a law, of
    a spread that is ever wider (Theorem 20, part 3)."""
    x = np.array([[0, 2], [3, 4], [5, 6], [6, 6], [7, 7]], dtype=float)
    causes, c = ["b", "a", "a", None, None], [2, 2, 2, 1, 1]
    data = x, np.array(c), np.ones(5), np.array(causes, dtype=object), None
    if _alone.refusal([L, L], ["a", "b"], *data):
        with pytest.raises(NoFiniteMaximumError):
            ParametricCompetingRisks.fit(x, causes, c=c, dist=L)
    else:
        raise AssertionError("the example is no longer one")


def test_a_failure_in_an_earlier_window_too_is_not_covered():
    """The cause has failures in the last window, and one before it."""
    x = np.array([[1, 2], [5, 7], [5, 7], [3, 3]], dtype=float)
    data = x, np.array([2, 2, 2, 0]), np.ones(4)
    e = np.array(["b", "b", "a", "a"], dtype=object)
    args = [W, W], ["a", "b"], *data
    assert _alone.in_the_last_window(*args, e, None) is None
    e[0] = "a"
    assert _alone.in_the_last_window(*args, e, None) == "b"


def test_the_limit_of_the_shares_with_causes_not_known():
    """The laws spread over both windows, and what they come to is the most
    that there is for these shares."""
    windows, causes = [[0, 1], [1, 2], [1, 2], [1, 2]], [None, "a", "b", None]
    x, n = np.array(windows, dtype=float), np.array([4, 3, 3, 4])
    most = 4 * np.log(4 / 14) + 10 * np.log(10 / 14) + 6 * np.log(1 / 2)
    e = np.array(causes, dtype=object)
    args = x, [2] * 4, n, e, np.zeros(4), 0.0
    assert _alone.at_a_limit(*args, -most + 1e-7)
    assert not _alone.at_a_limit(*args, -most + 1e-3)
    with pytest.warns(UserWarning, match="the laws run off together"):
        model = ParametricCompetingRisks.fit(x, causes, c=[2] * 4, n=n)
    assert model.maximum == "no finite maximum"
    assert model.neg_ll() == pytest.approx(-most, abs=1e-6)


RUN_OFF = [[0, 1], [1, 2], [1, 2], [2, 3]]


def test_a_law_that_gathers_where_two_windows_touch():
    """Told of, with the cause and the age (#2383)."""
    with pytest.warns(UserWarning, match="cause 'b' gathers at the one age 2"):
        model = ParametricCompetingRisks.fit(
            RUN_OFF, list("aabb"), c=[2] * 4, dist=surv.LogLogistic
        )
    assert model.maximum == "no finite maximum"
    assert model.neg_ll() == pytest.approx(4 * np.log(4), abs=1e-6)


@pytest.mark.parametrize("dist", [W, L, surv.LogLogistic, surv.Normal])
def test_a_steeper_law_with_a_chance_held(dist):
    p = dist.fit([3.0, 4.0, 6.0]).params
    for times in (10.0, 0.5):
        q = _alone._steeper(dist.name, p, 4.0, times)
        assert float(dist.ff(4.0, *q)) == pytest.approx(
            float(dist.ff(4.0, *p)), rel=1e-9
        )
        ends = [
            float(np.diff(dist.qf(np.array([0.3, 0.6]), *v))[0] > 0)
            for v in (p, q)
        ]
        assert ends == [1.0, 1.0]
        wide = [np.ptp(dist.qf(np.array([0.45, 0.55]), *v)) for v in (p, q)]
        assert (wide[1] < wide[0]) == (times > 1)


def test_laws_that_run_off_together():
    """Both gather where the two windows of every unit touch, and neither
    alone does better by it."""
    windows = [[0, 4], [0, 4], [4, 8], [4, 8], [4, 8], [0, 4]]
    with pytest.warns(UserWarning, match="the laws run off together"):
        model = ParametricCompetingRisks.fit(
            windows, list("abbaab"), c=[2] * 6, dist=surv.LogLogistic
        )
    assert model.maximum == "no finite maximum"


def test_a_narrow_law_that_is_a_peak_is_none_of_these():
    """Failures at known ages hold the spread."""
    # (that of "a" are before, and leave it alone)
    x = [[4.0, 4.0], [4.01, 4.01], [3.99, 3.99], [1, 2], [2, 3], [3, 5]]
    with ignoring_warnings():
        model = ParametricCompetingRisks.fit(
            x, list("bbbaab"), c=[0, 0, 0, 2, 2, 2]
        )
    assert model.models["b"].params[1] > 100
    assert model.maximum == "not proven"


def _limit_by_hand(gone, a, x, causes):
    """The log-likelihood with the law ``a`` of cause "a", and "b" at the
    start with the chance ``gone``, or never."""
    out = 0.0
    for (low, high), k in zip(x, causes):
        if k == "b":
            out += np.log(gone)
        else:
            out += np.log((1 - gone) * float(a.sf(low) - a.sf(high)))
    return out


def test_a_law_that_runs_off_to_the_start_or_never():
    x = [[0, 3], [6, 9], [0, 3], [0, 3], [3, 6], [0, 3], [3, 6]]
    causes = list("babaaaa")
    with pytest.warns(UserWarning, match="cause 'b' runs off to a limit") as w:
        model = ParametricCompetingRisks.fit(x, causes, c=[2] * 7, dist=L)
    assert model.maximum == "no finite maximum"
    said = [str(m.message) for m in w]
    text = next(m for m in said if "runs off to a limit" in m)
    assert not any("did not reach a verified maximum" in m for m in said)
    gone = float(model.models["b"].ff(4.5))
    limit = _limit_by_hand(gone, model.models["a"], x, causes)
    assert f"the chance {gone:.3g}" in text
    assert limit > -model.neg_ll()
    assert f"{limit + model.neg_ll():.2g} higher" in text
    # the best share is that of the data
    assert gone == pytest.approx(2 / 7, abs=0.01)


def test_a_search_on_its_way_to_the_limit_is_made_again():
    """The first search runs off, and laws of ordinary slopes do far
    better."""
    x = np.array(
        [[0, 4], [0, 4], [0, 4], [4, 8], [0, 4], [4, 8], [0, 4]]
        + [[4.7, 4.7], [0, 4]]
    )
    causes, c = list("aabbbbabb"), [2] * 7 + [0, 2]
    with ignoring_warnings():
        model = ParametricCompetingRisks.fit(x, causes, c=c, dist=W)
    # (the limit with a's share of the data is at 10.67 for the first end)
    assert model.neg_ll() < 10.2


def test_the_limit_at_the_start_with_every_kind_of_row():
    """Against an integral with a law all but at it."""
    x = [[0, 2], [2, 5], [3, 3], [6, 6], [0, 5], [2, 5]]
    c = np.array([2, 2, 0, 1, 2, 2])
    e = np.array(["b", "a", "a", None, None, None], dtype=object)
    a = W.from_params([4.0, 1.7])
    slope = 1e-7
    gone = 0.3
    H = -np.log1p(-gone)

    class Flat:
        """A Weibull that the parameters cannot hold."""

        name, support = "Weibull", (0, np.inf)

        @staticmethod
        def Hf(t, *_):
            return H * (np.asarray(t) / 3.0) ** slope

        @staticmethod
        def ff(t, *_):
            return -np.expm1(-Flat.Hf(t))

    rows = np.array(x, dtype=float), c, np.ones(6), e, np.zeros(6)
    S = lambda t: float(a.sf(t))  # noqa: E731
    keep = 1 - gone
    want = sum(
        np.log(v)
        for v in (
            gone,
            keep * (S(2) - S(5)),
            keep * float(a.df(3)),
            keep * S(6),
            1 - keep * S(5),
            keep * (S(2) - S(5)),
        )
    )
    before = _alone.own_name
    try:
        _alone.own_name = lambda dist: "Weibull"
        found = _alone.at_once_or_never(
            [W, Flat], [a.params, []], ["a", "b"], rows, -want + 0.5
        )
    finally:
        _alone.own_name = before
    assert [(k, round(p, 5)) for k, p, _ in found] == [(1, gone)]
    assert found[0][2] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("dist", [W, L, surv.LogLogistic, surv.Normal])
def test_a_law_with_a_slope(dist):
    p = np.asarray(dist.fit([3.0, 4.0, 6.0]).params)
    for slope in (0.5, 4.0):
        q = _alone.with_slope(dist, p, 4.0, slope)
        own = q[1] if dist.name in ("Weibull", "LogLogistic") else 1 / q[1]
        unit = 4.0 if dist.name == "Normal" else 1.0
        assert own * unit == pytest.approx(slope)
        assert float(dist.ff(4.0, *q)) == pytest.approx(
            float(dist.ff(4.0, *p)), rel=1e-9
        )
    # and from a law that is all before, or after
    for far in (p * 1e6, p * 1e-6):
        q = _alone.with_slope(dist, far, 4.0, 1.0)
        assert np.all(np.isfinite(q))
        assert 0.04 < float(dist.ff(4.0, *q)) < 0.96


def test_two_flat_laws_give_the_best_of_the_ends_that_ran_off():
    """Laws ever flatter come to the shares of the data, two fifths, two
    fifths and one, and never reach them. The first end is far below its
    limit (-15.52 beside -5.38), and another search's is near its own."""
    x = [[0, 2], [0, 2], [3, 3], [0, 1], [3, 3]]
    e = np.array(["b", "b", None, "a", None], dtype=object)
    with ignoring_warnings():
        model = ParametricCompetingRisks.fit(
            np.array(x, dtype=float),
            e,
            c=[2, 2, 1, 2, 1],
            dist={"a": W, "b": L},
        )
    most = 4 * np.log(0.4) + np.log(0.2)
    assert most - 0.2 < -model.neg_ll() < most


def test_a_fit_is_not_refused_because_it_ran_off():
    """Cause "b" alone has no best law, and the search stops on the way to a
    limit: told of, and not refused as if nothing were known."""
    x = [[4, 4], [0, 4], [0, 4], [4, 6], [0, 1]]
    e = np.array([None, "b", "a", "a", "a"], dtype=object)
    with pytest.warns(UserWarning, match="cause 'b' runs off to a limit"):
        model = ParametricCompetingRisks.fit(
            np.array(x, dtype=float),
            e,
            c=[1, 2, 2, 2, 2],
            dist={"a": W, "b": L},
        )
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("wide, late", [(50, 1), (20, 5), (5, 5), (2, 20)])
def test_a_cause_that_cannot_come_so_soon(wide, late):
    """ "a", a Normal, failed twice at -1, where every row lets it gather. But
    a Weibull has no chance up to -1 of the windows of "b", which that would
    take to 0: this is no proof that there is no best answer. What is said is
    that ages below 0 are not for a Weibull."""
    rows = [[-1, -1]] * 2 + [[-2, 5]] * wide + [[-3, 3]] * late
    causes = ["a"] * (2 + wide) + ["b"] * late
    c = [0, 0] + [2] * (wide + late)
    x, e = np.array(rows, dtype=float), np.array(causes, dtype=object)
    data = (x, np.array(c), np.ones(len(x)), e, None)
    dists = [surv.Normal, surv.Weibull]
    assert _alone.refusal(dists, ["a", "b"], *data) is None
    # (with a Normal for "b" too it is one)
    assert _alone.refusal([surv.Normal] * 2, ["a", "b"], *data)
    with pytest.raises(ValueError, match="outside the support of the Weibull"):
        _fit(rows, causes, c, {"a": surv.Normal, "b": surv.Weibull})


@pytest.mark.parametrize("end, refused", [(8.0, True), (np.inf, False)])
def test_the_last_window_has_to_end(end, refused):
    """Theorem 26 is of a window that ends. (A fit is not asked of one that
    does not: such a row is refused before.)"""
    x = np.array([[4.0, end], [4.0, end], [2.0, 2.0]])
    e, c = np.array(["a", "b", "b"], dtype=object), np.array([2, 2, 0])
    found = _alone.in_the_last_window(
        [surv.Weibull] * 2, ["a", "b"], x, c, np.ones(3), e, None
    )
    assert found == ("a" if refused else None)
