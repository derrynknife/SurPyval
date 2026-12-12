"""The cap on a step's cumulative hazard increment on the forward clock
(``_forward._CERTAIN``).

The cap only keeps the matrix exponential finite. It must not be small:
holding a rate's increment at it changes the chances of the paths through
its state, not only of staying. At 700 it gave a wrong panel likelihood
wherever a step's increment passed it, as on a grid planned at other
rates. The references are ``scripts/reference/panel_stiff_rate_mpmath.py``
(``mpmath.expm`` at 50 digits, no SurPyval code).
"""

import warnings

import numpy as np
import pytest
from scipy.linalg import expm

from surpyval import Exponential
from surpyval.multistate import ParametricPanelMultiState, _forward
from surpyval.tests.multistate.test_parametric_panel_bootstrap import (
    ID,
    _draws,
    _illness_death,
    _rows_of,
)


def test_the_exponential_at_the_cap_is_a_transition_matrix():
    """A dense four-state generator (one absorbing state) with every rate
    at the cap: finite, no entry below 0, rows summing to 1. A build of
    scipy whose exponential cannot take the cap fails here, not with a
    nan likelihood."""
    cap = _forward._CERTAIN
    rates = np.random.default_rng(0).uniform(0.5, 1.0, (4, 4))
    np.fill_diagonal(rates, 0.0)
    rates[3] = 0.0
    dH = rates[rates > 0] * cap
    frm, to = np.nonzero(rates)
    A = _forward._generators(dH[None, :], frm, to, 4)[0]
    assert np.all(np.isfinite(A))
    P = expm(A)
    assert np.all(np.isfinite(P))
    assert np.all(P >= -1e-15)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)


#: The negative log-likelihood of the third resample of ``n_boot=40,
#: random_state=2`` of the stiff illness-death fixture, with ill -> dead
#: at the multiple of the fit's rate, by ``mpmath.expm`` at 50 digits
#: (``scripts/reference/panel_stiff_rate_mpmath.py``).
MPMATH = {
    1: 37.4919588180211,
    2: 37.4991905460458,
    10: 37.5075677214081,
    100: 37.5094529593666,
    1000: 37.5096414668737,
}
RATES = (0.11954531267658879, 9.705321531425614e-09, 68.49073497855872)


@pytest.fixture(scope="module")
def stiff():
    d, _ = _illness_death(25, 13, q=(0.04, 0.08, 0.5))
    rows = _rows_of(d, _draws(25, 40, 2)[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricPanelMultiState.fit(
            **rows, transitions=ID, dist=Exponential
        )
    lik = ParametricPanelMultiState._likelihood(
        model._panel, model._fitters, model.clock
    )
    at = [
        model.models[p].with_params([r]) for p, r in zip(ID.transitions, RATES)
    ]
    return lik, at


@pytest.mark.parametrize("factor", sorted(MPMATH))
def test_a_stiff_rate_on_a_grid_planned_elsewhere_is_exact(stiff, factor):
    """On the grid planned at the fit's rates, the likelihood with ill ->
    dead at up to 1000 times its rate is mpmath's (it was 33.32 at 100
    times and 10.96 at 1000 times, the increment held at 700), and the
    grid planned at the stiff rate is the same grid: these hazards are
    constant, so one step is exact and there is nothing to refine (with
    hazards that change, the refinement still adds nodes where the
    Magnus step needs them)."""
    lik, at = stiff
    stiffer = list(at)
    stiffer[2] = at[2].with_params([RATES[2] * factor])
    lik.plan(at)
    nodes = lik.nodes.copy()
    np.testing.assert_allclose(lik.neg_ll(stiffer), MPMATH[factor], rtol=1e-12)
    lik.plan(stiffer)
    np.testing.assert_array_equal(lik.nodes, nodes)
