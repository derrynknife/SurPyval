"""The observed moves of each transition of a parametric panel fit, and
the warning where a transition has fewer than ``FEW_MOVES`` of them
(its Wald bounds are then unreliable; SurPyval #1599)."""

import re
import warnings

import numpy as np
import pytest

from surpyval import Exponential, ExponentialPH
from surpyval.multistate import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
    TransitionMatrix,
)
from surpyval.multistate import parametric_panel as pp
from surpyval.multistate.panel import _check_panel

TM = TransitionMatrix(
    [
        ("healthy", "ill"),
        ("healthy", "dead"),
        ("ill", "healthy"),
        ("ill", "dead"),
    ]
)

# Unit 1: healthy, ill, healthy, dead; unit 2: healthy, healthy, ill,
# ill, dead; unit 3: healthy, a visit seen only as "alive" (healthy or
# ill: not counted, nor the gap after it), ill.
X = [0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2]
S = [
    "healthy", "ill", "healthy", "dead",
    "healthy", "healthy", "ill", "ill", "dead",
    "healthy", "alive", "ill",
]  # fmt: skip
I = [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3]
CENSORED = {"alive": ("healthy", "ill")}
#: healthy -> ill, healthy -> dead, ill -> healthy, ill -> dead
COUNTS = [2, 1, 1, 1]


def _warnings_of(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit()
    found = [
        str(w.message) for w in caught if "observed moves" in str(w.message)
    ]
    return model, found


def _fit():
    return ParametricPanelMultiState.fit(
        X, S, I, transitions=TM, dist=Exponential, censored=CENSORED
    )


def test_observed_moves_are_counted_between_consecutive_visits():
    pdata = _check_panel(X, S, I, None, None, TM, CENSORED, None, None)
    np.testing.assert_array_equal(pp.observed_moves(pdata), COUNTS)


def test_the_warning_names_each_transition_with_few_moves(monkeypatch):
    monkeypatch.setattr(pp, "FEW_MOVES", 2)
    _, found = _warnings_of(_fit)
    assert len(found) == 1
    text = found[0]
    assert text.startswith(
        "3 of the 4 transitions had fewer than 2 observed moves"
    )
    assert "healthy -> dead 1, ill -> healthy 1, ill -> dead 1." in text
    assert "healthy -> ill" not in text
    # (what happened, why it matters, and what to do)
    assert re.search(r"Wald bounds .*unreliable", text)
    assert "no likelihood-ratio or bootstrap bound" in text
    assert "add units or follow-up" in text


def test_no_warning_from_the_threshold_up(monkeypatch):
    monkeypatch.setattr(pp, "FEW_MOVES", min(COUNTS))
    _, found = _warnings_of(_fit)
    assert found == []


def test_the_default_threshold_warns_on_these_few_moves():
    assert pp.FEW_MOVES > max(COUNTS)
    _, found = _warnings_of(_fit)
    assert len(found) == 1
    assert found[0].startswith(
        f"4 of the 4 transitions had fewer than {pp.FEW_MOVES} observed"
    )


def test_the_regression_and_fit_from_df_warn_alike(monkeypatch):
    import pandas as pd

    monkeypatch.setattr(pp, "FEW_MOVES", 2)
    z = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0], dtype=float)
    _, reg = _warnings_of(
        lambda: ParametricPanelMultiStateRegression.fit(
            X,
            z,
            S,
            I,
            transitions=TM,
            model=ExponentialPH,
            censored=CENSORED,
        )
    )
    df = pd.DataFrame({"t": X, "s": S, "i": I})
    _, frame = _warnings_of(
        lambda: ParametricPanelMultiState.fit_from_df(
            df,
            "t",
            "s",
            "i",
            transitions=TM,
            dist=Exponential,
            censored=CENSORED,
        )
    )
    _, plain = _warnings_of(_fit)
    assert reg == frame == plain
    assert len(plain) == 1


@pytest.mark.parametrize("clock", ["forward", "reset"])
def test_both_clocks_warn(monkeypatch, clock):
    # (a progressive model, so that the reset clock's fit is quick)
    tm = TransitionMatrix(
        [("healthy", "ill"), ("healthy", "dead"), ("ill", "dead")]
    )
    d = dict(
        x=[0, 1, 2, 0, 1, 2, 3, 0, 1, 2],
        s=["healthy", "ill", "dead", "healthy", "healthy", "ill", "ill",
           "healthy", "dead", "dead"],
        i=[1, 1, 1, 2, 2, 2, 2, 3, 3, 3],
    )  # fmt: skip
    d["x"], d["s"], d["i"] = d["x"][:9], d["s"][:9], d["i"][:9]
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
