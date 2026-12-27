"""Fits to visits that run off to a limit, told of in place of being called a
peak (#2379)."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import surpyval as sp
from surpyval.multistate import panel, parametric_panel

ILL = [("a", "b"), ("a", "d"), ("b", "d")]
#: The law of a -> d runs off to "at once or never"
PATHS = ["abbd", "aab", "abdd", "aabb", "add", "aabd"]


def _fit(paths, **kwargs):
    x = [t for p in paths for t in range(len(p))]
    i = [k for k, p in enumerate(paths) for _ in p]
    return sp.ParametricPanelMultiState.fit(
        x, list("".join(paths)), i=i, transitions=ILL, **kwargs
    )


def _at_once(paths, ab, bd, stay):
    """The log-likelihood with the law of a -> d at its limit: a unit dies at
    the start with the chance ``1 - stay``."""
    f, S = (lambda t: float(ab.df(t))), (lambda t: float(ab.sf(t)))
    B = lambda t: float(bd.sf(t))  # noqa: E731
    out = 0.0
    for path in paths:
        for s, move in enumerate(zip(path, path[1:])):
            t, first = s + 1, stay if s == 0 else 1.0
            aa = first * S(t) / S(s)
            ill = quad(lambda u: f(u) / S(s) * B(t) / B(u), s, t)[0]
            chance = {
                ("a", "a"): aa,
                ("a", "b"): first * ill,
                ("a", "d"): 1 - aa - first * ill,
                ("b", "b"): B(t) / B(s),
                ("b", "d"): 1 - B(t) / B(s),
                ("d", "d"): 1.0,
            }[move]
            out += np.log(chance)
    return out


def test_a_law_that_runs_off_to_at_once_or_never():
    with pytest.warns(UserWarning, match="a -> d runs off to a limit") as said:
        model = _fit(PATHS, dist=sp.Weibull)
    assert model.maximum == "no finite maximum"
    assert not [w for w in said if issubclass(w.category, RuntimeWarning)]
    ab, ad, bd = (model.models[pair] for pair in ILL)
    stay = float(ad.sf(1.5))
    limit = _at_once(PATHS, ab, bd, stay)
    # no parameters reach it, and it is higher
    assert limit > -model.neg_ll() + 1e-4
    text = str(next(w for w in said if "runs off" in str(w.message)).message)
    assert f"the chance {1 - stay:.3g}" in text
    assert f"{limit + model.neg_ll():.2g} higher" in text
    # its variances are not given, and the others' are
    known = np.isfinite(np.diag(model._joint.cov))
    assert known.tolist() == [True, True, False, False, True, True]


def test_ordinary_laws_are_not_flagged():
    """One with a slowly falling hazard among them."""
    rng = np.random.default_rng(2379)
    paths = []
    for _ in range(60):
        t, ill = 2.5 * rng.weibull(0.7), rng.random() < 0.6
        end = t + 2.0 * rng.weibull(1.5)
        paths.append(
            "".join(
                "a" if v < t else "b" if ill and v < end else "d"
                for v in range(5)
            )
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fit(paths, dist=sp.Weibull)
        assert model.maximum == "not proven"
        # asked of any law, the limit is far lower
        lik = model._panel_likelihood()
        flat = parametric_panel._NEARLY_FLAT
        try:
            parametric_panel._NEARLY_FLAT = np.inf
            after = parametric_panel.flag_at_once(
                model._joint,
                lik,
                model._panel.tm,
                np.array([1.0, 4.0]),
                "forward",
            )
        finally:
            parametric_panel._NEARLY_FLAT = flat
    assert after is model._joint


#: The search came to rates without end, or not, by the last places
VISITS = [
    [0.29, 1.02, 2.22, 3.39, 4.09],
    [0.17, 1.02, 2.32, 3.06, 4.26],
    [0.09, 1.38, 2.35, 3.22, 4.26],
    [0.33, 1.07, 2.07, 3.02, 4.2],
    [0.18, 1.08, 2.36, 3.39, 4.4],
]
STATES = [
    [2, 0, 0, 0, 0],
    [2, 0, 1, 0, 2],
    [1, 1, 1, 0, 1],
    [0, 2, 2, 1, 2],
    [1, 1, 2, 2, 0],
]
ROUND = [(0, 1), (1, 2), (2, 0), (1, 0)]


def _round(visits=VISITS, states=STATES, moves=ROUND):
    return sp.PanelMultiState.fit(
        np.ravel(visits),
        np.ravel(states).tolist(),
        np.repeat(np.arange(len(visits)), np.shape(visits)[1]),
        transitions=moves,
    )


def test_a_search_at_rates_without_end_goes_on_from_slower_ones(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _round()
        assert model.neg_ll() == pytest.approx(21.773409, abs=1e-6)
        # from where the search ends on some processors
        fast = [13.25196722, 14.81628628, 14.81627621, 2.85304387]
        lik, tm = model._likelihood(), model.transitions
        theta = np.log(fast) + np.log(model._scale)
        assert lik.fun(theta) == pytest.approx(21.7779995, abs=1e-7)
        assert panel._ever_faster(lik, theta, tm, 4)
        assert not panel._ever_faster(lik, model._theta, tm, 4)
        monkeypatch.setattr(panel, "_searched", lambda *a, **k: theta)
        again = _round()
    assert again.neg_ll() == pytest.approx(21.773409, abs=1e-6)


def test_rates_without_end_that_nothing_beats_are_told():
    """Two states, and as many units found in each whatever they were before:
    no rates are better than ever faster ones."""
    visits = np.tile([0.0, 1.0], (4, 1))
    states = [["a", "a"], ["a", "b"], ["b", "a"], ["b", "b"]]
    moves = [("a", "b"), ("b", "a")]
    from surpyval.utils.no_maximum import fit_anyway

    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = _round(visits, states, moves)
    assert model.maximum == "no finite maximum"
    assert model.neg_ll() == pytest.approx(4 * np.log(2), abs=1e-6)


#: Visits whose likelihood has a peak at finite rates, next to nothing above
#: the limit of rates without end: times, states, and visits of each unit
NEXT_TO_NOTHING = [
    (
        [1.17, 2.0, 2.94, 4.2, 5.13, 0.59, 1.5, 2.07, 1.4, 2.89, 4.38, 1.1]
        + [2.21, 0.95, 2.02, 3.35, 4.05, 5.15, 1.19, 2.29, 3.02],
        [0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1],
        [5, 3, 3, 2, 5, 3],
        [(0, 1), (1, 0)],
        7.505552,
    ),
    (
        [1.22, 2.03, 2.93, 4.31, 1.01, 2.04, 1.4, 2.44, 3.23, 3.81, 4.87]
        + [1.18, 1.95, 2.75, 1.13, 2.29, 3.46, 4.84, 0.86, 1.46, 2.17],
        [1, 0, 2, 1, 2, 0, 2, 1, 2, 1, 2, 2, 2, 2, 0, 0, 2, 1, 2, 2, 0],
        [4, 2, 5, 3, 4, 3],
        ROUND,
        15.908287,
    ),
]


@pytest.mark.parametrize("x, s, size, moves, best", NEXT_TO_NOTHING)
def test_a_peak_next_to_nothing_above_the_limit(x, s, size, moves, best):
    units = np.repeat(np.arange(len(size)), size)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", ".*observed moves.*")
        model = sp.PanelMultiState.fit(x, s, units, transitions=moves)
    assert model.neg_ll() == pytest.approx(best, abs=2e-6)
    assert model.maximum == "not proven"
    assert np.max(model.params) < 20


def test_all_in_an_absorbing_state_is_not_called_ever_faster():
    """The likelihood is 1 at any rates: they are not said to rise."""
    from surpyval.utils.no_maximum import fit_anyway

    moves = [("a", "b"), ("b", "a"), ("b", "d")]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        with fit_anyway():
            model = _round([[0.0, 1.0]] * 3, [["d", "d"]] * 3, moves)
    assert model.neg_ll() == pytest.approx(0.0, abs=1e-9)
    assert not any("rise together" in str(w.message) for w in said)


def test_at_once_is_said_of_the_start_of_the_clock():
    """On the forward clock those that come to b later never make the move;
    on the clock of the stay every unit makes it at once or never."""
    paths = ["bd"] * 4 + ["bbbbb"] * 5
    paths += ["aabbb", "abbbb", "aaabb", "aad", "ad", "aaad", "aaaab", "aabbb"]
    model_of = {}
    for clock, words in (
        ("forward", "in the state at the start of the clock makes that move"),
        ("reset", "a unit makes that move at once"),
    ):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            model_of[clock] = _fit(paths, dist=sp.Weibull, clock=clock)
        told = [
            str(w.message) for w in said if "runs off to" in str(w.message)
        ]
        assert all(words in text for text in told)
        assert bool(told) or clock == "reset"
    assert model_of["forward"].maximum == "no finite maximum"


def test_two_moves_that_rise_together_are_told():
    """Between two of the three states units go back and forth ever faster, at
    rates of one ratio: the likelihood is no lower the faster they do."""
    x = [1.34, 2.19, 3.37, 4.29, 5.61, 1.31, 2.02, 2.74, 3.87, 5.34, 0.66]
    x += [1.87, 2.78, 3.38, 4.52, 1.25, 2.53, 3.34]
    s = [0, 0, 0, 0, 2, 0, 1, 0, 2, 2, 0, 1, 0, 1, 2, 1, 1, 1]
    units = np.repeat(np.arange(4), [5, 5, 5, 3])
    moves = [(0, 1), (1, 0), (1, 2)]
    with pytest.warns(UserWarning, match="0 -> 1, 1 -> 0 runs to 0 or to inf"):
        model = sp.PanelMultiState.fit(x, s, units, transitions=moves)
    assert model.maximum == "no finite maximum"
    lik = model._likelihood()
    theta = np.array(model._theta)
    theta[:2] = np.log(100.0) + theta[:2] - theta[0]
    ends = []
    for times in (0.03, 0.1, 1.0, 1e3):
        at = theta.copy()
        at[:2] += np.log(times)
        ends.append(lik.fun(at))
    assert np.all(np.diff(ends) < 1e-6)
    assert ends[-1] == pytest.approx(model.neg_ll(), abs=1e-6)
