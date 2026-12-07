"""The Cox model per transition on the reset clock
(``MultiStateProportionalHazards(clock="reset")``) against R ``survival``
and ``mstate``.

The values are in ``data/r_multistate_reset_cox.json``, written by
``scripts/reference/reference_r_multistate_reset_cox.R``, on the two
fixtures of ``test_multistate.py``: "mgus2_multistate" (no way back) and
"multistate" (an illness-death model with recovery).

What is compared:

- ``coxph(Surv(time, status) ~ ... + strata(trans))`` with ``time`` the
  time spent in the state: the coefficients, their standard errors and
  the log partial likelihood;
- ``msfit``: each transition's predicted cumulative hazard for one
  covariate profile;
- the state occupation probabilities from the first state: for the model
  with no way back, the sum over the times the middle state is entered
  at, written out in the R script from ``msfit``'s hazards (equal to
  rounding; the same sum in R's arithmetic, so a check of the hazards
  and the bookkeeping rather than of the method); and ``mssample``'s
  simulation of 50,000 paths, mstate's own way and the independent
  check, to four of its Monte Carlo standard errors.

The rule for predicted hazards that add up to more than 1 (every unit
left leaves) is not checked here: ``mssample`` cannot sample from such
hazards, and the comparisons stop before the first such time. It is
checked in ``tests/multistate/test_cox_reset.py`` against a recursion
and a path simulation that apply the same rule.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from surpyval.multistate import MultiStateProportionalHazards

from ._data import values
from .test_multistate import STATES, TRANSITIONS, _spells

SOURCE = "r_multistate_reset_cox"
CASES = {
    "reset_cox_mgus2_efron": ("mgus2_multistate", "efron"),
    "reset_cox_mgus2_breslow": ("mgus2_multistate", "breslow"),
    "reset_cox_sim_efron": ("multistate", "efron"),
}


def _model(name, ties):
    d = _spells(name)
    if name == "mgus2_multistate":
        Z = d["covariates"]["male"]
    else:
        # zb of the R script: 1 for every third unit
        Z = (d["id"] % 3 == 0).astype(float)
    return MultiStateProportionalHazards.fit(
        d["x"],
        Z,
        d["e"],
        d["state"],
        tl=d["tl"],
        i=d["id"],
        transitions=TRANSITIONS[name],
        tie_method=ties,
        clock="reset",
    )


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    name, ties = CASES[request.param]
    return _model(name, ties), values(SOURCE, request.param), STATES[name]


def test_coefficients_are_coxph_on_the_time_in_the_state(case):
    model, v, states = case
    assert len(v["coef_names"]) == len(model.parameter_names)
    # mstate numbers the transitions by their 'from' state, then their
    # 'to' state, in the order of the states
    pairs = list(model.transitions.transitions)
    order = sorted(
        range(len(pairs)),
        key=lambda h: (states.index(pairs[h][0]), states.index(pairs[h][1])),
    )
    assert_allclose(model.params[order], v["coef"], rtol=1e-7)
    assert_allclose(model.standard_errors()[order], v["se_coef"], rtol=1e-7)
    assert_allclose(model.log_likelihood, v["loglik"], rtol=1e-10)


def test_cumulative_hazards_are_msfit(case):
    model, v, _ = case
    z = [float(v["profile"])]
    for a, b in model.transitions.transitions:
        got = model.cumulative_hazard(v["durations"], z, a, b)
        assert_allclose(got, v[f"Haz_{a}_{b}"], rtol=1e-7, atol=1e-12)


# (hazards that add up to more than 1 late on, past the times compared)
@pytest.mark.filterwarnings("ignore:For the covariates")
def test_occupancy_with_no_way_back_is_the_exact_sum(case):
    model, v, states = case
    if "exact" not in v:
        pytest.skip("a model with a way back: mssample alone")
    z = [float(v["profile"])]
    for state in states:
        got = model.occupancy(v["times"], z, state, from_state=states[0])
        assert_allclose(got, v["exact"][state], rtol=1e-7, atol=1e-10)


@pytest.mark.filterwarnings("ignore:For the covariates")
def test_occupancy_is_mssample_to_its_monte_carlo_error(case):
    model, v, states = case
    z = [float(v["profile"])]
    t = np.atleast_1d(v["sim_times"])
    assert t.size >= 2 and np.all(t < v["cut"])
    for state in states:
        got = model.occupancy(t, z, state, from_state=states[0])
        want = np.atleast_1d(v["mssample"][state])
        se = np.sqrt(np.maximum(got * (1 - got), 1e-12) / v["M"])
        assert np.all(np.abs(got - want) < 4 * se), (state, got, want)
