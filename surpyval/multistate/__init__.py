"""
Multi-state models: units that move between several states.

A multi-state model follows each unit through a set of states -- healthy,
ill and dead; working, degraded and failed -- and estimates how likely it
is to be in each state over time. Competing risks (one starting state and
an absorbing state per cause) and ordinary survival (two states) are its
simplest cases.

- :class:`TransitionMatrix`: the states and the allowed transitions.
- :class:`MultiState`: the non-parametric (Aalen-Johansen) transition and
  state occupation probabilities, with their variances and bounds.
- :class:`MultiStateProportionalHazards`: a Cox model for each transition
  (with effects shared across transitions where asked), and the
  probabilities predicted from it for given covariates.
- :class:`ParametricMultiState` and :class:`ParametricMultiStateRegression`:
  a parametric distribution (or regression) for each transition, and the
  probabilities from the Kolmogorov forward equations, smooth and
  extendable past the data.
- :class:`DiscreteTimeMultiState`: states recorded on every count
  (cycles, months, inspections), the chance of each move on a count a
  function of covariates and of the count.
- :class:`PanelMultiState` and :class:`PanelMultiStateRegression`: a
  Markov model of states seen only at visits (panel data, R's ``msm``),
  with covariates on the intensities in the second.
- :class:`ParametricPanelMultiState`: states seen only at visits with a
  parametric distribution per transition (a Weibull, say), on the time
  since the start (non-homogeneous Markov) or the time in the state
  (semi-Markov, progressive models), and with covariates in
  :class:`ParametricPanelMultiStateRegression`.
- :func:`to_stacked` and :func:`from_stacked`: the long form the models
  take (one row per spell in a state) and the stacked form (one row per
  possible transition, as R's ``mstate`` uses).
"""

from surpyval.multistate._data import from_stacked, to_stacked
from surpyval.multistate.discrete_time import DiscreteTimeMultiState
from surpyval.multistate.nonparametric import MultiState
from surpyval.multistate.panel import (
    PanelMultiState,
    PanelMultiStateRegression,
)
from surpyval.multistate.parametric import (
    ParametricMultiState,
    ParametricMultiStateRegression,
)
from surpyval.multistate.parametric_panel import (
    ParametricPanelMultiState,
    ParametricPanelMultiStateRegression,
)
from surpyval.multistate.regression import MultiStateProportionalHazards
from surpyval.multistate.transitions import TransitionMatrix

__all__ = [
    "DiscreteTimeMultiState",
    "MultiState",
    "MultiStateProportionalHazards",
    "PanelMultiState",
    "PanelMultiStateRegression",
    "ParametricMultiState",
    "ParametricMultiStateRegression",
    "ParametricPanelMultiState",
    "ParametricPanelMultiStateRegression",
    "TransitionMatrix",
    "from_stacked",
    "to_stacked",
]
