"""A law whose hazard leaps between two visits: the grid of the likelihood
has to see when, and a step past the leap gives chances
(``_panel_likelihood._where_they_leave``, ``_forward._step_values``)."""

import numpy as np
import pytest

import surpyval as surv
from surpyval.multistate import _forward, _panel_likelihood
from surpyval.multistate.parametric_panel import ParametricPanelMultiState
from surpyval.utils.warnings import ignoring_warnings

ILLNESS = [("a", "b"), ("a", "d"), ("b", "d")]
PATHS = ["bbbd", "bbd", "ad", "ad", "aabbd", "bbbd"]
PATHS += ["bd", "aad", "ad", "bbbd", "ad", "ad"]
#: Nearly every unit still in "a" leaves it for "b" at 1.12.
LAWS = [(1.1196, 198.6), (0.8048, 1.038), (2.2985, 2.5099)]


def _data(paths):
    x = [t for path in paths for t in range(len(path))]
    i = [k for k, path in enumerate(paths) for _ in path]
    return x, list("".join(paths)), i


def _own(laws, paths):
    """The negative log-likelihood by an integral over the hazard of a -> b
    since the last visit, by Gauss's rule on many pieces."""
    H = [lambda t, a=a, b=b: np.power(t / a, b) for a, b in laws]
    (scale, shape), points = laws[0], np.polynomial.legendre.leggauss(30)

    def comes(s, t):
        rise = min(H[0](t) - H[0](s), 60.0)
        if rise == 0.0:
            return 0.0
        ends = np.r_[0.0, np.geomspace(rise * 1e-9, rise, 600)]
        half = np.diff(ends)[:, None] / 2
        v = ends[:-1, None] + half * (1 + points[0])
        u = scale * (H[0](s) + v) ** (1 / shape)
        log = -v - (H[1](u) - H[1](s)) - (H[2](t) - H[2](u))
        return float(np.sum(half * points[1] * np.exp(log)))

    total = 0.0
    for path in paths:
        for s, (one, two) in enumerate(zip(path, path[1:])):
            t = s + 1.0
            stay = np.exp(-(H[0](t) - H[0](s)) - (H[1](t) - H[1](s)))
            well = np.exp(-(H[2](t) - H[2](s)))
            chance = {
                "aa": stay,
                "ab": comes(s, t),
                "ad": 1 - stay - comes(s, t),
                "bb": well,
                "bd": 1 - well,
            }
            total -= np.log(chance[one + two])
    return total


def _fit(paths, dist=surv.Weibull):
    x, state, i = _data(paths)
    with ignoring_warnings():
        return ParametricPanelMultiState.fit(
            x, state, i, transitions=ILLNESS, dist=dist, clock="forward"
        )


@pytest.mark.parametrize("shape", [20.0, 198.6, 500.0])
@pytest.mark.parametrize("age", [1.02, 1.1196, 1.9])
def test_the_likelihood_of_a_law_that_leaps_between_visits(age, shape):
    model = _fit(PATHS, surv.Exponential)
    laws = [(age, shape), *LAWS[1:]]
    models = [surv.Weibull.from_params(list(law)) for law in laws]
    lik = ParametricPanelMultiState._likelihood(
        model._panel, [surv.Weibull] * 3, "forward"
    )
    lik.plan(models)
    assert lik.neg_ll(models) == pytest.approx(_own(laws, PATHS), abs=1e-6)


def test_the_nodes_go_to_the_largest_errors_where_they_do_not_suffice():
    """A leap of b -> d after 2.2 asks for thousands of nodes, for errors that
    are next to nothing, and a -> d is all at the start: that was left with an
    error of 6e-4."""
    laws = [(3.11417, 0.662293), (1.40018e-313, 0.000129833)]
    laws += [(2.22934, 472.966)]
    frm, to = np.array([0, 0, 1]), np.array([1, 2, 2])
    models = [surv.Weibull.from_params(list(law)) for law in laws]

    def hazards(t, rate):
        with np.errstate(all="ignore"):
            return np.stack([(m.hf if rate else m.Hf)(t) for m in models], 1)

    start = np.array([0.0, 1.0, 2.0, 2.2, 2.25, 3.0, 4.0])
    args = 4.0, 1e-9, frm, to, 3, 1e-13
    nodes, left, _ = _forward.refine(hazards, start, *args, 4096)
    assert nodes.size == 4096
    assert left < 1e-8
    # and as many as it takes are the same however they are given
    enough, none, _ = _forward.refine(hazards, start, *args, 2**16)
    assert none == 0.0
    assert np.all(np.isin(nodes, enough))


def test_an_interval_of_the_grid_is_looked_at_once():
    """Hazards without end at 0 are halved towards it some hundred times: all
    the intervals were compared again each time."""
    frm, to = np.array([0, 0]), np.array([1, 2])
    laws = [surv.Weibull.from_params([1.0, b]) for b in (0.02, 0.5)]
    asked = []

    def hazards(t, rate):
        asked.append(t.size)
        return np.stack([(m.hf if rate else m.Hf)(t) for m in laws], axis=1)

    nodes, left, _ = _forward.refine(
        hazards, np.array([0.0, 1.0]), 1.0, 1e-7, frm, to, 3, 1e-13, 4096
    )
    assert left == 0.0 and len(asked) > 100
    assert sum(asked) < 20 * nodes.size


@pytest.mark.parametrize("rise", [1e3, 1e30, 1e72, 1e200])
def test_a_step_past_the_leap_gives_chances(rise):
    """The commutator of two rates that large is all rounding."""
    frm, to = np.array([0, 0, 1]), np.array([1, 2, 2])
    r1 = np.array([[rise, 1.3, 1.4]])
    r2 = np.array([[1.7 * rise, 1.4, 1.5]])
    dH = np.array([[1.35 * rise, 1.35, 1.45]]) * 1e-4
    P = _forward._step_values(
        np.array([1e-4]), r1, r2, np.zeros((1, 3)), dH, frm, to, 3
    )[0]
    assert np.all((P >= -1e-12) & (P <= 1 + 1e-12))
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.slow
def test_the_fit_reports_the_likelihood_of_its_laws():
    model = _fit(PATHS)
    laws = [tuple(model.models[move].params) for move in ILLNESS]
    assert model.neg_ll() == pytest.approx(_own(laws, PATHS), abs=1e-6)
    # (level in the shape of a -> b from here on)
    assert model.neg_ll() == pytest.approx(13.1819647, abs=1e-6)


def test_a_law_that_rises_at_1e_minus_134_is_seen_there():
    """0 -> 1 has risen by 1 at 1e-134, and 0 -> 2 by 2,000: all
    are in 2. No halving of the gap from 0 comes to such times, and a grid
    without them gave each move a chance of its own."""
    laws = [(1.5e-134, 0.303), (1e-200, 0.05), (1.0, 1.0)]

    def cumhaz(t, rate):
        at = np.maximum(np.asarray(t, dtype=float), 5e-324)[:, None]
        alpha, beta = np.array(laws).T
        H = np.exp(beta * (np.log(at) - np.log(alpha)))
        return H * beta / at if rate else np.where(t[:, None] > 0, H, 0.0)

    frm = np.array([0, 0, 1])
    nodes = _panel_likelihood._where_they_leave(
        cumhaz, np.array([0.0, 0.2, 1.0]), frm
    )
    H = cumhaz(nodes, False)[:, :2].sum(axis=1)
    for level in _panel_likelihood._RISES:
        assert np.min(np.abs(H / level - 1.0)) < 1e-9
