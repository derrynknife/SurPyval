"""A fit of the parametric panel models ends, whatever the hazards run to,
and says what it reached.

Two things made it run on. The matrix exponential lost accuracy in
proportion to the rates where units go back and forth between two states,
and the grid of the likelihood was halved, from 36 nodes to 39,183, in
search of an accuracy it could not have. And a step far too long for its
hazards had "probabilities" above 1, so that the search climbed a likelihood
that the data do not have."""

import warnings

import numpy as np
import pytest

from surpyval import LogLogistic, Weibull, WeibullPH
from surpyval.multistate import (
    PanelMultiStateRegression,
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    _forward,
    panel,
)
from surpyval.multistate._generator import transition_matrix
from surpyval.multistate._panel_likelihood import ForwardPanelLikelihood
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.utils.no_maximum import fit_anyway


def _generator(rates, frm, to, k):
    return _forward._generators(np.asarray(rates, float), frm, to, k)


@pytest.mark.parametrize("size", [1e2, 1e5, 1e8, 1e12, 1e20, 1e29])
def test_the_exponential_of_two_states_is_its_closed_form(size):
    # P(0 -> 0) = (b + a exp(-(a + b))) / (a + b)
    frm, to = np.array([0, 1]), np.array([1, 0])
    a, b = size * np.array([0.7, 0.37]), size * np.array([0.2, 1.1])
    P = _forward.exponential(_generator(np.c_[a, b], frm, to, 2))
    left = np.exp(-(a + b))
    stay = (b + a * left) / (a + b), (a + b * left) / (a + b)
    # (scipy's is off by about 1e-16 times the rate: all of it at 1e20)
    np.testing.assert_allclose(P[:, 0, 0], stay[0], rtol=1e-13)
    np.testing.assert_allclose(P[:, 1, 1], stay[1], rtol=1e-13)
    np.testing.assert_allclose(P.sum(axis=2), 1.0, rtol=1e-13)


def test_the_exponential_is_that_of_constant_rates():
    # ``transition_matrix`` takes the rates alone, and never subtracts.
    rng = np.random.default_rng(8)
    frm, to = np.nonzero(~np.eye(4, dtype=bool))
    frm, to = frm[frm < 3], to[frm < 3]  # (the last state is for ever)
    rates = 10.0 ** rng.uniform(-3, 0, (40, frm.size))
    rates *= 10.0 ** rng.integers(0, 25, (40, 1))
    rates[:, to == 3] = rng.uniform(0.1, 1.0, (40, 3))
    want, _ = transition_matrix(rates, frm, to, 4)
    got = _forward.exponential(_generator(rates, frm, to, 4))
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-300)


def test_an_ordinary_exponential_is_scipy_s():
    from scipy.linalg import expm

    rng = np.random.default_rng(9)
    frm, to = np.nonzero(~np.eye(3, dtype=bool))
    omega = _generator(rng.uniform(0, 40, (30, frm.size)), frm, to, 3)
    np.testing.assert_array_equal(_forward.exponential(omega), expm(omega))


def test_a_step_too_long_for_its_hazards_is_a_chain():
    """Rates that change a thousandfold within a step, some past the largest
    number: every element between 0 and 1, but for the little that the
    commutator may take."""
    rng = np.random.default_rng(10)
    frm, to = np.array([0, 0, 1, 1]), np.array([1, 2, 0, 2])
    n = 300
    r1 = 10.0 ** rng.uniform(-3, 8, (n, 4))
    r2 = r1 * 10.0 ** rng.uniform(0, 3, (n, 4))
    r2[:3, 0] = 1e200, 1e305, np.inf
    P = _forward._step_values(
        np.ones(n), r1, r2, np.zeros((n, 4)), 0.5 * (r1 + r2), frm, to, 3
    )
    assert np.isfinite(P).all()
    np.testing.assert_allclose(P.sum(axis=2), 1.0, rtol=1e-9)
    assert P.min() > -0.06 and P.max() < 1.06


def test_a_grid_within_its_nodes_halves_the_worst_first():
    # (units going back and forth, at hazards that change in time)
    frm, to = np.array([0, 1]), np.array([1, 0])

    def H(t, rate):
        t = np.asarray(t, dtype=float)
        return np.c_[6 * t**5, 6 * t] if rate else np.c_[t**6, 3 * t**2]

    start, asked = np.linspace(0.0, 2.0, 5), (2.0, 1e-9, frm, to, 2, 0.0)
    whole, left, _ = _forward.refine(H, start, *asked, 10_000)
    assert left == 0.0
    few, left, worst = _forward.refine(H, start, *asked, 40)
    assert few.size == 40 < whole.size and np.isin(few, whole).all()
    assert left > 1e-9 and np.isin(start, few).all()
    # (no step of it is worse than the one it names)
    _, diff = _forward._halves(H, few, H(few, False), frm, to, 2)
    assert diff.max() == left == diff[worst]


def _resampled(name, rng, times):
    """The case's data with its subjects drawn again, the last of ``times``
    draws."""
    data = CASE_BY_NAME[name].data()
    i = np.asarray(data["i"])
    units = np.unique(i)
    for _ in range(times):
        drawn = rng.choice(units, units.size)
    rows = [np.flatnonzero(i == u) for u in drawn]
    at = np.concatenate(rows)
    out = {
        k: np.asarray(v)[at] if np.shape(v)[:1] == i.shape else v
        for k, v in data.items()
    }
    return {
        **out,
        "i": np.repeat(np.arange(len(rows)), [r.size for r in rows]),
    }


@pytest.fixture
def counted(monkeypatch):
    """``[evaluations, most nodes]`` of the likelihoods taken."""
    seen = [0, 0]
    taken = ForwardPanelLikelihood.neg_ll

    def neg_ll(self, models):
        seen[0] += 1
        seen[1] = max(seen[1], self.nodes.size)
        return taken(self, models)

    monkeypatch.setattr(ForwardPanelLikelihood, "neg_ll", neg_ll)
    return seen


def test_a_coefficient_that_runs_off_does_not_need_a_finer_grid(counted):
    # At a covariate of 1 the rates between healthy and ill run off, to 1e7
    # and on. Constant hazards need no node but the visits' times. (39,183,
    # at 0.2 s an evaluation: it had not ended after nine minutes.)
    data = _resampled(
        "ParametricPanelMultiStateRegression", np.random.default_rng(0), 6
    )
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        model = CASE_BY_NAME["ParametricPanelMultiStateRegression"].fit(data)
    assert counted[1] <= 40 and counted[0] < 2000
    assert model.maximum in ("not proven", "no finite maximum")
    assert model.neg_ll() == pytest.approx(35.288768, abs=2e-5)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_likelihood_climbed_is_one(counted):
    # (it went to -20 on the way, and the fit to a likelihood of 0)
    data = _resampled(
        "ParametricPanelMultiStateRegression",
        np.random.default_rng([77, 3]),
        1,
    )
    with fit_anyway():
        model = ParametricPanelMultiStateRegression.fit(
            **data, model=WeibullPH
        )
    assert counted[1] <= 3 * 1365
    assert 25.0 < model.neg_ll() < 32.0
    assert model.maximum in ("unverified", "no finite maximum")


def test_a_fit_whose_grid_is_held_says_so(monkeypatch):
    # (from its first start alone, and with few nodes: from better rates these
    # data's fit ends higher, 29.00 for 29.44, and needs no large grid)
    from surpyval.multistate import _panel_likelihood

    monkeypatch.setattr(
        ParametricPanelMultiState, "_middle_starts", lambda *a: []
    )
    monkeypatch.setattr(_panel_likelihood, "MOST_NODES", 12)
    monkeypatch.setattr(_panel_likelihood, "_OF_A_PATTERN", 12)
    data = _resampled(
        "ParametricPanelMultiState", np.random.default_rng([77, 5]), 1
    )
    with pytest.warns(UserWarning, match="change so fast.*visit more often"):
        model = ParametricPanelMultiState.fit(**data, dist=Weibull)
    assert model.maximum == "unverified"


def test_a_wald_bound_past_the_largest_number_is_infinite():
    # (a rate that the visits hardly tell: numpy's overflow was the user's)
    from surpyval.utils.linalg import wald_bound_on_support

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = wald_bound_on_support(1e-3, 1e4, 0.0, None, 0.05, "two-sided")
        flipped = wald_bound_on_support(
            -1e-3, 1e4, None, 0.0, 0.05, "two-sided"
        )
    assert got.tolist() == [0.0, np.inf]
    assert flipped.tolist() == [-np.inf, 0.0]


#: Four units, of which one moves (0 -> 1 -> 2), and a yes/no covariate.
ONE_THAT_MOVES = [
    (0, 0.0, 0),
    (0, 5.18, 0),
    (1, 0.0, 0),
    (1, 0.92, 1),
    (1, 5.32, 2),
    (2, 0.0, 0),
    (2, 4.41, 0),
    (2, 7.78, 0),
    (3, 0.0, 0),
    (3, 6.23, 0),
]


@pytest.mark.parametrize("rounded", [False, True])
def test_a_polish_that_cannot_step_leaves_the_search_its_answer(rounded):
    """The Hessian at the search's end has one direction of 0, and rounding
    let its factors be taken: the fit stopped with "Singular matrix". With
    whole ages it did not."""
    i, x, s = map(np.array, zip(*ONE_THAT_MOVES))
    x = np.round(x) if rounded else x
    Z = (i % 2).astype(float)[:, None]
    with pytest.warns(UserWarning, match="0 -> 1 runs to 0 or to infinity"):
        model = PanelMultiStateRegression.fit(
            x=x, s=s, i=i, Z=Z, transitions=[(0, 1), (1, 2)]
        )
    assert model.maximum == "no finite maximum"
    assert np.isfinite(model.neg_ll())


def test_a_polish_on_a_singular_hessian(monkeypatch):
    """Whatever this machine's rounding makes of such a matrix."""

    class Level:
        """Level along one direction."""

        def fun(self, at):
            return float(at[0] ** 2)

        def jac(self, at):
            return np.array([2.0 * at[0], 0.0])

        def hess(self, at):
            return np.diag([2.0, 0.0])

    monkeypatch.setattr(np.linalg, "cholesky", lambda H: H)
    at = np.array([0.1, 3.0])
    np.testing.assert_array_equal(panel._newton_polish(Level(), at), at)


@pytest.mark.parametrize(
    "dist, i, x, s, least",
    [
        # (a move 1 -> 0 is never seen, and the constant rates that the first
        # search starts from lead the shapes to 3.716 and 5.925)
        (
            LogLogistic,
            [0, 0, 1, 1, 1, 1, 2, 2, 3, 3],
            [0, 0.57, 0, 1.42, 5.85, 6.49, 0, 0.35, 0, 0.25],
            [0, 2, 0, 0, 1, 2, 0, 2, 0, 2],
            2.2524,
        ),
        (
            Weibull,
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3],
            [0, 3.06, 7.7, 0, 2.86, 5.74, 0, 3.0, 9.59, 0, 0.38],
            [0, 0, 2, 0, 1, 1, 0, 0, 1, 0, 1],
            4.9366,
        ),
        # (0 -> 1 is past the largest number at 2, where the grid has points:
        # the likelihood was 0 there, and neg_ll() 1e300)
        (
            Weibull,
            [0, 0, 1, 1, 1, 2, 2, 3, 3],
            [0, 1.42, 0, 0.11, 2.03, 0, 0.56, 0, 1.19],
            [0, 1, 0, 0, 2, 0, 0, 0, 0],
            1e-4,
        ),
    ],
)
def test_a_doubtful_two_way_fit_is_searched_again(dist, i, x, s, least):
    """Four units and a way back: the fit is no lower than the end that a
    search from other rates finds, and says that it is no maximum."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricPanelMultiState.fit(
            x,
            s,
            i=i,
            transitions=[(0, 1), (1, 0), (0, 2), (1, 2)],
            dist=dist,
        )
    assert model.neg_ll() <= least + 1e-3
    assert model.maximum == "no finite maximum"


def test_a_search_leaves_an_end_where_the_likelihood_is_0():
    """The first grid does not see that what is seen has no chance at the end
    of its search, the one planned there does: neg_ll() was 1e300, as every
    search after it began there."""
    x = [0, 0.55, 0.87, 6.41, 0, 0.19, 0, 0.99, 0, 3.66, 5.0]
    s = [0, 1, 1, 2, 0, 2, 0, 2, 0, 1, 1]
    i = np.repeat([0, 1, 2, 3], [4, 2, 2, 3])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = ParametricPanelMultiStateRegression.fit(
            x=x,
            s=s,
            i=i,
            Z=(i % 2)[:, None],
            transitions=[(0, 1), (1, 0), (0, 2), (1, 2)],
            model=WeibullPH,
        )
    # (the laws run off, and where the search stops hangs on the last digits:
    # 2.97 to 3.07 on four interpreters and processors)
    assert model.neg_ll() < 10.0
    assert model.maximum == "no finite maximum"
    assert any("no finite maximum" in str(w.message).lower() for w in said)
