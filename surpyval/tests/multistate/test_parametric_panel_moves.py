"""The observed moves of each transition of a parametric panel fit, and
the warning where a transition has fewer than ``FEW_MOVES`` of them
(its Wald bounds are then unreliable; SurPyval #1599)."""

import re
import warnings

import numpy as np
import pandas as pd
import pytest

from surpyval import Exponential
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    TransitionMatrix,
)
from surpyval.multistate import parametric_panel as pp
from surpyval.multistate.panel import _check_panel
from surpyval.tests.multistate._inspected import NAMES, visits

# (a progressive illness-death model, whose fits take seconds; the count
# and the warning do not depend on the model's structure)
PARS = {
    ("healthy", "ill"): (8.0, 1.3),
    ("healthy", "dead"): (30.0, 1.0),
    ("ill", "dead"): (10.0, 1.2),
}
TM = TransitionMatrix(list(PARS))
CYCLES = TransitionMatrix(
    [
        ("healthy", "ill"),
        ("healthy", "dead"),
        ("ill", "healthy"),
        ("ill", "dead"),
    ]
)
CENSORED = {"alive": ("healthy", "ill")}


def _found(caught):
    return [
        str(w.message) for w in caught if "observed moves" in str(w.message)
    ]


def _warnings_of(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    return model, _found(caught)


@pytest.fixture(scope="module")
def data():
    """Visits of the illness-death model (deaths timed exactly), and each
    transition's moves counted by hand."""
    ids, times, states, _ = visits(60, [1599, 10], PARS, clock="reset")
    s = np.array([NAMES[int(v)] for v in states], dtype=object)
    counts = dict.fromkeys(TM.transitions, 0)
    for k in range(1, len(ids)):
        if ids[k] == ids[k - 1] and s[k] != s[k - 1]:
            counts[(s[k - 1], s[k])] += 1
    d = dict(
        x=np.array(times),
        s=s,
        i=np.array(ids),
        obstype=np.where(s == "dead", "exact_entry", "panel"),
    )
    return d, [counts[p] for p in TM.transitions]


@pytest.fixture(scope="module")
def fitted(data):
    d, _ = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ParametricPanelMultiState.fit(
            transitions=TM, clock="reset", **d
        )


def test_observed_moves_are_counted_between_consecutive_visits(data):
    d, counts = data
    pdata = _check_panel(
        d["x"], d["s"], d["i"], None, d["obstype"], TM, None, None, None
    )
    np.testing.assert_array_equal(pp.observed_moves(pdata), counts)
    assert min(counts) > 0


def test_a_censored_state_and_the_order_of_rows():
    """A visit seen only as one of several states counts neither of its
    gaps; rows given out of order are counted in time order; an exactly
    timed death counts from the state seen at the visit before it."""
    x = [2, 0, 1, 3, 0, 1, 2.5, 0, 1, 2]
    s = ["healthy", "healthy", "ill", "dead", "healthy", "ill", "dead",
         "healthy", "alive", "ill"]  # fmt: skip
    i = [1, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    obstype = ["panel"] * 3 + ["exact_entry"] + ["panel"] * 2
    obstype += ["exact_entry"] + ["panel"] * 3
    pdata = _check_panel(x, s, i, None, obstype, CYCLES, CENSORED, None, None)
    # healthy -> ill 2, healthy -> dead 1, ill -> healthy 1, ill -> dead 1
    np.testing.assert_array_equal(pp.observed_moves(pdata), [2, 1, 1, 1])


def test_the_warning_names_each_transition_with_few_moves(
    fitted, data, monkeypatch
):
    _, counts = data
    order = np.argsort(counts, kind="stable")
    # (the threshold just above the fewest: one transition, if the
    # next has more)
    assert counts[order[1]] > counts[order[0]]
    monkeypatch.setattr(pp, "FEW_MOVES", counts[order[0]] + 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted._check_moves()
    found = _found(caught)
    assert len(found) == 1
    text = found[0]
    few = order[:1]
    names = TM.transition_names()
    listed = ", ".join(f"{names[k]} {counts[k]}" for k in few)
    assert text.startswith(
        f"1 of the 3 transitions had fewer than {pp.FEW_MOVES} observed "
        f"moves (a unit seen in the first state at one visit and in the "
        f"second at the next): {listed}."
    )
    for k in order[1:]:
        assert f"{names[k]} {counts[k]}" not in text
    # (what happened, why it matters, and what to do)
    assert re.search(r"Wald bounds .*unreliable", text)
    assert "no likelihood-ratio or bootstrap bound" in text
    assert "add units or follow-up" in text


def test_no_warning_from_the_threshold_up(fitted, data, monkeypatch):
    _, counts = data
    monkeypatch.setattr(pp, "FEW_MOVES", min(counts))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted._check_moves()


def test_the_default_threshold(fitted, data):
    """``FEW_MOVES`` is 15 (scripts/studies/panel_multistate_wald_moves.py)
    and these data have a transition below it."""
    _, counts = data
    assert pp.FEW_MOVES == 15
    assert min(counts) < 15
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted._check_moves()
    n = sum(c < 15 for c in counts)
    assert len(_found(caught)) == 1
    assert _found(caught)[0].startswith(
        f"{n} of the 3 transitions had fewer than 15 observed moves"
    )


def test_every_entry_point_warns(data):
    """Each fit and fit_from_df, with and without covariates, gives the
    warning once, the same."""
    d, _ = data
    z = (d["i"] % 2).astype(float)
    df = pd.DataFrame({"t": d["x"], "s": d["s"], "i": d["i"], "z": z})
    df["o"] = d["obstype"]
    fits = [
        lambda: ParametricPanelMultiState.fit(
            transitions=TM, clock="reset", **d
        ),
        lambda: ParametricPanelMultiState.fit_from_df(
            df, "t", "s", "i", "o", transitions=TM, clock="reset",
        ),
        lambda: ParametricPanelMultiStateRegression.fit(
            d["x"], z, d["s"], d["i"], d["obstype"], transitions=TM,
            clock="reset",
        ),
        lambda: ParametricPanelMultiStateRegression.fit_from_df(
            df, "t", ["z"], "s", "i", "o", transitions=TM,
            clock="reset",
        ),
    ]  # fmt: skip
    found = [_warnings_of(f)[1] for f in fits]
    assert all(len(f) == 1 for f in found)
    assert all(f == found[0] for f in found)


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_both_clocks_warn(monkeypatch, clock):
    # (a progressive model, so that the reset clock's fit is quick)
    tm = TransitionMatrix(
        [("healthy", "ill"), ("healthy", "dead"), ("ill", "dead")]
    )
    d = dict(
        x=[0, 1, 2, 0, 1, 2, 3, 0, 1],
        s=["healthy", "ill", "dead", "healthy", "healthy", "ill", "ill",
           "healthy", "dead"],
        i=[1, 1, 1, 2, 2, 2, 2, 3, 3],
    )  # fmt: skip
    monkeypatch.setattr(pp, "FEW_MOVES", 2)
    _, found = _warnings_of(
        lambda: ParametricPanelMultiState.fit(
            transitions=tm, dist=Exponential, clock=clock, **d
        )
    )
    # healthy -> ill 2, healthy -> dead 1, ill -> dead 1
    assert len(found) == 1
    assert "2 of the 3 transitions" in found[0]
    assert "healthy -> dead 1, ill -> dead 1." in found[0]
