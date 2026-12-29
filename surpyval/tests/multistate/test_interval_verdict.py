"""What a fit to interval-censored moves says of its maximum where one time
explains a transition's moves, or their intervals only touch.

Such a likelihood rises for as long as the distribution gathers around that
time. The joint fit stopped on the way and called it a verified maximum, on
12% of small samples, because its integrals went wrong there. A transition
whose likelihood is that of an interval-censored distribution now gets what
that distribution's own fit says; one tied to others is refused where a
move at a known time proves that there is no maximum, and is never called
verified otherwise.
"""

import itertools
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

import surpyval as sp
from surpyval.multistate import (
    ParametricMultiState,
    ParametricMultiStateRegression,
    TransitionMatrix,
)
from surpyval.multistate._data import check_spells
from surpyval.multistate._interval import IntervalLikelihood
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    warn_unverified,
)

#: A row ``(l, r)``: the move was made after ``l`` and by ``r``, at ``l``
#: where they are equal, or not by ``l`` where ``r`` is ``None``.
TOUCH_AT_2 = [(2, 3), (0, 2), (2, 5), (2, 3), (1, 2)]
TOUCH_AT_3 = [(3, 4), (3, None), (2, 3), (3, 6), (3, 4)]
ALL_AT_3 = [(1, None), (2, None), (3, 4), (3, 3), (1, 4), (3, 4)]


def _outcome(fit):
    """``(maximum, params, neg_ll, warnings of the maximum)``, or a refusal
    in the first's place."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = fit()
        except NoFiniteMaximumError:
            return "refused", None, None, 0
    said = [str(w.message) for w in caught]
    count = sum("aximum" in m for m in said)
    return model.maximum, model.params, model.neg_ll(), count


def _moves(rows, dist):
    x = [[lo, lo if hi is None else hi] for lo, hi in rows]
    e = [None if hi is None else "down" for _, hi in rows]
    return _outcome(
        lambda: ParametricMultiState.fit(
            x, state=["up"] * len(rows), e=e, dist=dist
        )
    )


def _lifetimes(rows, dist):
    x = [[lo, lo if hi is None else hi] for lo, hi in rows]
    c = [1 if hi is None else 0 if hi == lo else 2 for lo, hi in rows]
    return _outcome(lambda: dist.fit(x=x, c=c))


def _log_likelihood(rows, dist, params):
    """The likelihood itself: a density, a chance of lasting, and a
    difference of two."""
    a, b = params
    total = 0.0
    with np.errstate(divide="ignore"):
        for lo, hi in rows:
            if dist is sp.Weibull:
                H = [(t / a) ** b for t in (lo, lo if hi is None else hi)]
                if hi is None:
                    total -= H[0]
                elif hi == lo:
                    total += np.log(b / a * (lo / a) ** (b - 1)) - H[0]
                else:
                    total += -H[0] + np.log(-np.expm1(H[0] - H[1]))
                continue
            z = [(np.log(t) - a) / b for t in (lo, lo if hi is None else hi)]
            if hi is None:
                total += norm.logsf(z[0])
            elif hi == lo:
                total += norm.logpdf(z[0]) - np.log(b * lo)
            else:
                # (from the tail that is the smaller)
                z = z if z[0] < 0 else [-z[1], -z[0]]
                top, less = norm.logcdf(z[1]), norm.logcdf(z[0])
                total += top + np.log(-np.expm1(less - top))
    return total


def _has_maximum(rows):
    """None where one time lies in every row's range or at its end; and
    none, with every row ``(0, r]`` or still up, unless the first have the
    higher mean log time (whole numbers, so an exact comparison of
    products)."""
    first = min((hi for _, hi in rows if hi is not None), default=None)
    if first is None or max(lo for lo, _ in rows) <= first:
        return False
    if any(hi is not None and lo > 0 for lo, hi in rows):
        return True
    down = [hi for _, hi in rows if hi is not None]
    up = [lo for lo, hi in rows if hi is None]
    a, b = 1, 1
    for t in down:
        a *= t ** len(up)
    for t in up:
        b *= t ** len(down)
    return a > b


@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal], ids=["W", "LN"])
@pytest.mark.parametrize("rows", [TOUCH_AT_2, TOUCH_AT_3, ALL_AT_3])
def test_one_time_is_never_a_verified_maximum(rows, dist):
    got, _, _, said = _moves(rows, dist)
    assert got == _lifetimes(rows, dist)[0]
    assert got in ("refused", "no finite maximum")
    assert said == (got != "refused")


def test_what_is_said_names_the_transition():
    x = [[lo, lo if hi is None else hi] for lo, hi in ALL_AT_3]
    e = [None if hi is None else "down" for _, hi in ALL_AT_3]
    named = r"the transition \('up', 'down'\): "
    with pytest.raises(NoFiniteMaximumError, match=named):
        ParametricMultiState.fit(x, state=["up"] * 6, e=e, dist=sp.Weibull)


KINDS = (
    [(lo, lo + w) for lo in range(4) for w in (1, 2, 3)]
    + [(t, t) for t in range(1, 5)]
    + [(t, None) for t in range(1, 5)]
)


@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal], ids=["W", "LN"])
def test_small_samples_against_the_likelihood_itself(dist):
    """One in 11 of every sample of three rows; all of them were run by
    hand."""
    samples = [
        rows
        for rows in itertools.combinations_with_replacement(KINDS, 3)
        if any(hi is not None and hi > lo for lo, hi in rows)
    ]
    assert len(samples) == 1420
    verified = 0
    for rows in samples[::11]:
        maximum, params, neg_ll, said = _moves(rows, dist)
        plain = _lifetimes(rows, dist)
        assert maximum == plain[0], rows
        assert (said > 0) == (maximum == "no finite maximum"), rows
        if maximum not in PASSED_CHECKS:
            continue
        assert _has_maximum(rows), rows
        assert_allclose(params, plain[1], rtol=1e-12)
        value = _log_likelihood(rows, dist, params)
        assert_allclose(-neg_ll, value, rtol=1e-10, atol=1e-10)
        for step in ([1.01, 1], [0.99, 1], [1, 1.01], [1, 0.99]):
            moved = _log_likelihood(rows, dist, params * np.array(step))
            assert moved < value, rows
        verified += 1
    assert verified > 40


# -- transitions that are tied together ---------------------------------------

THREE = [("well", "ill"), ("well", "dead"), ("ill", "dead")]


def _three(units, dist=sp.Weibull, clock="forward", transitions=THREE):
    """Units ``("dead", t)``, ``("alive", t)`` (well all along), and
    ``("ill", l, r, "dead" or "alive", t)``: ill after ``l`` and by ``r``."""
    x, e, state, tl, i = [], [], [], [], []
    for k, (what, *times) in enumerate(units):
        if what != "ill":
            x.append([times[0]] * 2)
            e.append("dead" if what == "dead" else None)
            state.append("well")
            tl.append(0.0)
            i.append(k)
            continue
        lo, hi, then, end = times
        x += [[lo, hi], [end, end]]
        e += ["ill", "dead" if then == "dead" else None]
        state += ["well", "ill"]
        tl += [0.0, float(hi)]
        i += [k, k]
    options = dict(x=x, e=e, state=state, tl=tl, i=i, transitions=transitions)
    return options, lambda: ParametricMultiState.fit(
        **options, dist=dist, clock=clock
    )


def _as_death_gathers(options, clock, at, shapes):
    """The log-likelihood with the move from well to dead ever nearer to
    the time ``at``."""
    given = {k: v for k, v in options.items() if k != "transitions"}
    tm = TransitionMatrix(options["transitions"])
    data = check_spells(**given, transitions=tm, intervals=True)

    def hazard(model, t, rows, rate):
        return model.hf(t) if rate else model.Hf(t)

    lik = IntervalLikelihood(data, clock, hazard, [0.0] * 3)
    ill, dead = (sp.Weibull.from_params(p) for p in ([5.0, 1.5], [6.0, 1.5]))
    return [
        -lik.neg_ll([ill, sp.Weibull.from_params([at, shape]), dead])
        for shape in shapes
    ]


#: The two moves out of "well" have many times, and so has the one out of
#: "ill", on either clock
ORDINARY = [
    ("ill", 1, 2, "dead", 4),
    ("ill", 2, 3, "dead", 9),
    ("ill", 4, 5, "dead", 6),
    ("ill", 5, 7, "dead", 8),
    ("ill", 3, 4, "alive", 10),
    ("dead", 2),
    ("dead", 5),
    ("dead", 8),
    ("alive", 9),
    ("alive", 9),
]


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal], ids=["W", "LN"])
def test_an_ordinary_sample_is_verified_in_silence(dist, clock):
    maximum, *_, said = _outcome(_three(ORDINARY, dist, clock)[1])
    assert maximum == "not proven" and said == 0


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_a_known_time_that_explains_the_rest_is_refused(clock):
    """Everyone who was well at 4 or before may have been to die at 4, as
    one did."""
    units = [
        ("ill", 1, 2, "dead", 4),
        ("ill", 2, 3, "dead", 9),
        ("ill", 2, 4, "alive", 7),
        ("dead", 4),
        ("alive", 3),
        ("alive", 4),
    ]
    options, fit = _three(units, clock=clock)
    with pytest.raises(
        NoFiniteMaximumError, match="a single time, 4, .*'well -> dead'"
    ):
        fit()
    # and the likelihood rises there by the log of the shape
    rise = np.diff(_as_death_gathers(options, clock, 4.0, (1e2, 1e4, 1e6)))
    assert_allclose(rise, np.log(100.0), rtol=0.05)


def test_a_law_of_the_users_own_is_told_of_a_known_time():
    """What is proven of SurPyval's Weibull is not proven of theirs."""
    # (a class with something that cannot be told is the user's own)
    theirs = {"__module__": "users", "_a_change": True}
    mine = type("Mine", (type(sp.Weibull),), theirs)("Mine")
    units = [
        ("ill", 1, 2, "dead", 4),
        ("ill", 2, 3, "dead", 9),
        ("ill", 2, 4, "alive", 7),
        ("dead", 4),
        ("alive", 3),
        ("alive", 4),
    ]
    with pytest.warns(
        UserWarning, match="With SurPyval's Weibull .* a single time, 4, "
    ):
        model = _three(units, mine)[1]()
    assert model.maximum == "unverified" and model.maximum_exists is None


def test_a_known_time_that_one_spell_rules_out_is_not_refused():
    """The unit ill after 4 had not died by then."""
    units = ORDINARY[:5] + [("dead", 2), ("dead", 2), ("alive", 2)]
    maximum, *_ = _outcome(_three(units)[1])
    assert maximum == "not proven"


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_a_known_time_at_the_start_of_another_move_proves_nothing(clock):
    """One died at 2 and the others fell ill after 2: a death gathered at 2
    leaves nobody to fall ill after it, however soon."""
    units = [
        ("dead", 2),
        ("ill", 2, 3, "dead", 5),
        ("ill", 2, 4, "dead", 8),
        ("ill", 2, 5, "alive", 9),
        ("alive", 1),
    ]
    options, fit = _three(units, clock=clock)
    with pytest.warns(UserWarning, match="a single time .* 'well -> dead'"):
        assert fit().maximum == "unverified"
    # and gathered there it is less likely, not more
    rise = np.diff(_as_death_gathers(options, clock, 2.0, (1e2, 1e3, 1e4)))
    assert np.all(rise < -1.0)


@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal], ids=["W", "LN"])
def test_intervals_that_share_a_time_are_not_verified(dist):
    """All fell ill after 2 and by 3, or were not ill by 2: the times of
    death are many."""
    units = [
        ("ill", 2, 3, "dead", 4),
        ("ill", 1, 3, "dead", 9),
        ("ill", 2, 4, "dead", 6),
        ("ill", 2, 3, "alive", 7),
        ("dead", 1),
        ("dead", 2),
        ("alive", 2),
    ]
    with pytest.warns(UserWarning, match="did not reach a verified") as said:
        model = _three(units, dist)[1]()
    assert model.maximum == "unverified"
    text = " ".join(str(w.message) for w in said)
    assert "a single time" in text and "'well -> ill'" in text
    assert "'ill -> dead'" not in text and "Exponential" in text


@pytest.mark.parametrize("clock", ["forward", "reset"])
@pytest.mark.parametrize("dist", [sp.Weibull, sp.LogNormal], ids=["W", "LN"])
def test_a_chance_that_does_not_rise_with_time_is_not_verified(dist, clock):
    """All who fell ill were ill at the first look, by 3, and those still
    well were looked at later: the likelihood rises as the hazard flattens
    towards one chance of falling ill at once. The moves made in the first
    instants were lost, and the search stopped there."""
    units = [
        ("ill", 0, 1, "dead", 4),
        ("ill", 0, 3, "dead", 9),
        ("ill", 0, 2, "dead", 5),
        ("ill", 0, 3, "alive", 8),
        ("ill", 0, 1, "dead", 7),
        ("dead", 4),
        ("dead", 6),
        ("dead", 9),
        ("alive", 7),
        ("alive", 9),
        ("alive", 9),
    ]
    maximum, *_, said = _outcome(_three(units, dist, clock)[1])
    assert maximum in ("unverified", "no finite maximum") and said == 1


def test_the_data_are_not_refused_for_what_starts_the_search():
    """Every move put at the middle of its interval is one time, 2, and the
    intervals are not; and a move made once has a maximum too."""
    units = [
        ("ill", 1, 3, "dead", 5),
        ("ill", 0, 4, "dead", 8),
        ("ill", 1, 3, "alive", 9),
        ("alive", 6),
        ("alive", 5),
        ("dead", 4),
    ]
    maximum, params, *_ = _outcome(_three(units)[1])
    assert maximum == "not proven" and np.all(np.isfinite(params))


def test_a_transition_apart_is_its_own_fit():
    """Beside the three states a machine that only goes down: nothing ties
    the two together."""
    options, _ = _three(ORDINARY)
    rows = [(1, 2), (3, 5), (4, 4), (2, 3), (6, None), (6, None)]
    options["x"] += [[lo, lo if hi is None else hi] for lo, hi in rows]
    options["e"] += [None if hi is None else "down" for _, hi in rows]
    options["state"] += ["up"] * 6
    options["tl"] += [0.0] * 6
    options["i"] += list(range(100, 106))
    options["transitions"] = THREE + [("up", "down")]
    both = ParametricMultiState.fit(**options, dist=sp.Weibull)
    tied = _three(ORDINARY)[1]()
    x = [[lo, lo if hi is None else hi] for lo, hi in rows]
    alone = sp.Weibull.fit(x=x, c=[2, 2, 0, 2, 1, 1])
    at = [n.startswith("up -> down") for n in both.covariance_names]
    at = np.array(at)
    assert both.maximum == "not proven"
    assert_allclose(both.params[at], alone.params, rtol=1e-12)
    assert_allclose(both.params[~at], tied.params, rtol=1e-6)
    assert_allclose(both.neg_ll(), tied.neg_ll() + alone.neg_ll(), rtol=1e-9)
    cov = both.covariance()
    assert_allclose(cov[np.ix_(at, at)], alone.covariance(), rtol=1e-9)
    assert_allclose(cov[np.ix_(~at, ~at)], tied.covariance(), rtol=1e-3)
    assert np.all(cov[np.ix_(at, ~at)] == 0)
    restored = ParametricMultiState.from_dict(both.to_dict())
    assert_allclose(restored.covariance(), cov)
    assert restored.maximum == "not proven"


def _regression(name):
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(60, 1))
    t = 8 * rng.weibull(1.6, 60) * np.exp(-0.3 * Z[:, 0])
    x = np.column_stack([np.floor(t), np.floor(t) + 1])
    c = np.full(60, 2)
    x[t > 9], c[t > 9] = 9, 1
    fitter = getattr(sp, name)
    e = ["down" if k == 2 else None for k in c]
    return (
        lambda: fitter.fit(x, Z, c=c),
        lambda: ParametricMultiStateRegression.fit(
            x, Z=Z, e=e, state=["up"] * 60, model=fitter
        ),
    )


@pytest.mark.parametrize("name", ["WeibullPH", "LogNormalAFT", "WeibullAH"])
def test_a_regression_apart_is_its_own_fit(name):
    """The joint search of an additive hazards model started where a hazard
    is negative, and gave back a log-likelihood of -1e300."""
    plain, moves = (_outcome(fit) for fit in _regression(name))
    assert_allclose(moves[2], plain[2], rtol=1e-9)
    assert_allclose(moves[1], plain[1], rtol=1e-4)


@pytest.mark.parametrize("name", ["WeibullPH", "LogNormalPO"])
def test_a_search_that_did_not_verify_its_maximum_is_taken_up(
    name, monkeypatch
):
    """The transition's own fit is made to stop 2% short, and to say so.
    The search goes on from there, and what the first said is not said."""
    own_fit = ParametricMultiStateRegression._fit_one
    stopped = []

    def stops_short(*args):
        model = own_fit(*args)
        short = model.with_params(1.02 * np.asarray(model._estimates()))
        short.maximum = "unverified"
        warn_unverified("The search")
        stopped.append(np.asarray(short.params))
        return short

    fit, moves = _regression(name)
    with warnings.catch_warnings():
        # (whether the search verifies this one itself is not asked here)
        warnings.simplefilter("ignore")
        plain = fit()
    monkeypatch.setattr(
        ParametricMultiStateRegression, "_fit_one", staticmethod(stops_short)
    )
    maximum, params, neg_ll, said = _outcome(moves)
    assert len(stopped) == 1
    assert np.all(np.abs(stopped[0] / plain.params - 1) > 0.019)
    assert maximum == "not proven" and said == 0
    assert_allclose(params, plain.params, rtol=1e-3)
    assert neg_ll <= plain.neg_ll() + 1e-6
