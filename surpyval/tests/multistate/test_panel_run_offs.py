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
                model._joint, lik, model._panel.tm, np.array([1.0, 4.0])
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
        lik = model._likelihood()
        unit = np.log(np.ravel(model.params)) - model._theta
        theta = np.log(fast) - unit
        assert lik.fun(theta) == pytest.approx(21.7779995, abs=1e-7)
        assert panel._ever_faster(lik, theta, 4)
        assert not panel._ever_faster(lik, model._theta, 4)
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
