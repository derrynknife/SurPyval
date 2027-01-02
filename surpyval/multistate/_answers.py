"""What ``model.maximum_exists`` and ``model.maximum_check()`` say of the
models of several causes or states whose parameters are fitted together: the
proofs of this area, asked of a fitted model (the table ``PROOFS`` of
:mod:`surpyval.utils.maximum_check`). The theorems are in
``docs/proofs/multistate.rst``.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np

from surpyval.multistate import _constant_rates as rates
from surpyval.univariate.competing_risks._alone import (
    every_cause_alone,
    in_the_last_window,
    proven_none,
    refusal,
    seen_by,
)
from surpyval.univariate.competing_risks._alone import (
    together as _alone_together,
)
from surpyval.univariate.competing_risks._constant_rates import (
    maximum_exists as constant_rates_exist,
)
from surpyval.univariate.competing_risks._constant_rates import (
    power_of as constant_power_of,
)
from surpyval.univariate.competing_risks._constant_rates import (
    rows_of as constant_rate_rows,
)
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.utils.maximum_check import Existence, MaximumCheck
from surpyval.utils.no_maximum import NoFiniteMaximumError

_PAGE = "proofs/multistate"
_FIRST = "Proofs That a Fit Has a Solution: Theorems 5 and 6"
_ALONE = "each cause alone, of what is known of it, has a best law"
_NO_HIGHER = "searches from further starts ended no higher"
_RAN_OUT = (
    "the proof takes more work than it is given, and was stopped; nothing was "
    "found against the fit"
)
_NOT_ALONE = "a cause alone would have no best law, or it is not known"


def _by(*numbers: int) -> str:
    if len(numbers) == 1:
        return f"{_PAGE}: Theorem {numbers[0]}"
    listed = ", ".join(map(str, numbers[:-1])) + f" and {numbers[-1]}"
    return f"{_PAGE}: Theorems {listed}"


def _said(found: tuple, theorem: str) -> Existence:
    exists, why = found
    return Existence(exists, why, "" if exists is None else theorem)


def _of_causes(labels: list, dists: list, data: tuple) -> Existence:
    """Of lives that end from one of several causes, without covariates:
    ``data`` is ``(x, c, n, cause, entry)``."""
    x, c, n, e, entry = data
    e = np.asarray(e, dtype=object)
    power = constant_power_of(dists)
    if power is not None:
        rows = constant_rate_rows(labels, x, c, n, e, entry, power)
        return _said(constant_rates_exist(rows), _by(1))
    if every_cause_alone(dists, labels, x, c, n, e, entry):
        return Existence(True, _ALONE, _by(19))
    found = _alone_together(dists, labels, x, c, n, e, entry)
    if found == "none":
        why = "all the laws gather at an age that every unit's window holds"
        return Existence(False, why, _by(25))
    if found == "many":
        why = "there are many: all were seen at one age, which any shapes fit"
        return Existence(True, why, _by(25))
    for k, dist in zip(labels, dists):
        start = float(dist.support[0])
        seen = seen_by(k, labels, start, x, c, n, e, entry)
        if proven_none(dist, seen, start):
            why = f"the law of {k!r} does ever better as it runs to its edge"
            return Existence(False, why, _by(20))
    k = in_the_last_window(dists, labels, x, c, n, e, entry)
    if k is not None:
        why = f"the law of {k!r} does ever better as it gathers"
        return Existence(False, why, _by(26))
    return Existence(None, _NOT_ALONE)


# -- competing risks


def causes_exist(model: Any) -> Existence:
    """Of ``ParametricCompetingRisks`` and its regression, fitted to
    windows."""
    kept = getattr(model, "_fit_rows", None)
    if model._joint is None or kept is None:
        return Existence(None)
    likelihood = getattr(model, "_joint_likelihood", None)
    if likelihood is None:
        x, c, n, e, t = kept["rows"]
        if "models" not in vars(model) or np.asarray(t).ndim != 2:
            return Existence(None)
        dists = [model.models[k].dist for k in model.causes]
        return _of_causes(model.causes, dists, (x, c, n, e, t[:, 0]))
    x, Z, e, c, n, tl = kept["rows"]
    begun = likelihood.causes
    power = constant_power_of([k.model.distribution for k in begun])
    if power is None:
        return Existence(None, "each cause has a shape, and covariates")
    labels = [k.label for k in begun]
    rows = constant_rate_rows(labels, x, c, n, e, tl, power)
    return _said(constant_rates_exist(rows, begun, Z), _by(4))


def check_causes(model: Any) -> MaximumCheck:
    """The slower proof for two causes with a shape each."""
    from surpyval.univariate.competing_risks._shape_ratio_proof import (
        RanOut,
        of_fit,
    )

    if model._joint is None:
        return MaximumCheck.not_known("")
    try:
        gap = of_fit(model)
    except RanOut:
        return MaximumCheck.not_known(_RAN_OUT)
    return _of_gap(
        gap,
        "a ceiling over every ratio of the two shapes",
        _by(22, 23),
    )


def _of_gap(gap: Any, why: str, theorem: str) -> MaximumCheck:
    from dataclasses import replace

    if gap is None:
        return MaximumCheck.not_known(
            "the ceilings on the likelihood that SurPyval has do not cover "
            "this model and data, or gave up"
        )
    return replace(MaximumCheck.proven(gap, why), theorem=theorem)


# -- visits


def _of_visits(data: Any, design: Any) -> Existence:
    """Of visits (``panel._PanelData``) under constant intensities."""
    exists, why = rates.has_maximum(data, design)
    if exists is None:
        return Existence(None, why)
    if not rates._single(data):
        number = 7
    elif rates.unseen_state(data) is not None:
        number = 8
    elif rates.ends_there(data.tm):
        number = 5 if design is None else 4
    elif rates.seen_later(data) and design is None:
        number = 7
    elif rates._two_way_shares(data) is not None:
        number = 9
    else:
        number = 10 if exists else 13
        if exists is False and _one_end(data):
            number = 10
    return Existence(exists, why, _by(number))


def _one_end(data: Any) -> bool:
    """Whether every gap ends in the same state."""
    ended = np.argmax(data.obs, axis=1)[data.intervals()]
    return bool(np.all(ended == ended[0]))


def panel_exists(model: Any) -> Existence:
    """Of ``PanelMultiState`` and its regression."""
    if getattr(model, "_hidden", None) is not None:
        return Existence(
            None,
            "no condition is known for states that can be recorded wrongly",
        )
    return _of_visits(model._data, model._gap_design(False))


def parametric_panel_exists(model: Any) -> Existence:
    """Of ``ParametricPanelMultiState`` and its regression."""
    data, models = model._panel, model._models()
    if data is None:
        return Existence(None)
    if rates._constant(models):
        design: Any = None
        if model._regression:
            if not rates.ends_there(data.tm):
                return Existence(None, "covariates, and moves out of a state")
            design = partial(_design_at, models, data.Z)
        found = _of_visits(data, design)
        if found.exists and not rates.every_move_needed(data):
            return Existence(
                None,
                "there is one if a move can have the intensity 0, which may "
                "be the best, and an Exponential's cannot be 0",
            )
        return found
    return _of_one_state(model)


def _of_one_state(model: Any) -> Existence:
    found = rates.lives_of(model)
    if found is None:
        return Existence(
            None, "shapes, with covariates or moves out of several states"
        )
    dists = [m.dist for m in model._models()]
    return _of_causes(found[0], dists, found[1])


def refuse_lives(
    cls: type, tm: Any, clock: str, fitters: list, panel: Any, data: Any
) -> None:
    """Refuse a fit by SurPyval's class ``cls`` of units that leave one state
    for good, to visits (``panel``) or to moves between two times (``data``),
    where there is proven to be no best answer, or no single one."""
    ours = f"{cls.__module__}.".startswith("surpyval.")
    if not ours or not refusal_wanted() or rates.constant_fitters(fitters):
        return
    found = rates.lives_of(
        SimpleNamespace(
            transitions=tm,
            clock=clock,
            _panel=panel,
            _data=data,
            _regression=False,
        )
    )
    if found is None:
        return
    labels, (x, c, n, e, entry) = found
    names = dict(zip(labels, tm.transition_names()))
    e = np.array([names.get(k) for k in e], dtype=object)
    why = refusal(fitters, list(names.values()), x, c, n, e, entry)
    if why:
        raise NoFiniteMaximumError(why)


def _design_at(models: list, Z: Any, gaps: Any) -> Any:
    return _plain_design(models, Z[gaps.visit])


def _plain_design(models: list, Z: Any) -> Any:
    """The log hazards at the rows ``Z``, as given, by a constant and a
    coefficient for each covariate, of each transition."""
    size, p = Z.shape
    H = len(models)
    out = np.zeros((size, H, H * (1 + p)))
    for h in range(H):
        out[:, h, h * (1 + p)] = 1.0
        out[:, h, h * (1 + p) + 1 : (h + 1) * (1 + p)] = Z
    return out


def check_states(model: Any) -> MaximumCheck:
    """The slower proofs for visits, and for two ways out of one state with a
    shape each."""
    from surpyval.univariate.competing_risks._shape_ratio_proof import RanOut

    if getattr(model, "_joint", True) is None:
        return MaximumCheck.not_known("")
    constant = not hasattr(model, "_models") or rates._constant(
        model._models()
    )
    two = model.transitions.n_states == 2
    numbers = (22, 23) if not constant else (12,) if two else (15, 16)
    try:
        gap = rates.checked_gap(model)
    except RanOut:
        again = _searched_again(model)
        if again.status != "not known":
            return again
        looked = "; " + _NO_HIGHER if _NO_HIGHER in again.why else ""
        return MaximumCheck.not_known(_RAN_OUT + looked)
    found = _of_gap(
        gap, "a ceiling over every value of the parameters", _by(*numbers)
    )
    return _searched_again(model) if found.status == "not known" else found


def _searched_again(model: Any) -> MaximumCheck:
    """What a search from every further start finds
    (:mod:`surpyval.multistate._starts`), of the fits that have some."""
    from surpyval.multistate._starts import every_start
    from surpyval.utils.no_maximum import (
        PASSED_CHECKS,
        fit_anyway,
        quiet_maximum_warnings,
    )
    from surpyval.utils.warnings import ignoring_warnings

    none = MaximumCheck.not_known(
        "the ceilings on the likelihood that SurPyval has do not cover this "
        "model and data, or gave up"
    )
    with every_start(), fit_anyway(), quiet_maximum_warnings():
        with ignoring_warnings():
            if getattr(model, "_hidden", None) is not None:
                shared = [j for j, b in enumerate(model.shared) if b]
                other = type(model)._fit(
                    model._data,
                    list(model.covariate_names),
                    shared,
                    model._hidden,
                    model._on_intensities,
                )
            elif (
                getattr(model, "_panel", None) is not None
                and not model._regression
                and model._fitters is not None
            ):
                other = model._refit_panel(model._panel)
            else:
                return none
    by = float(model.neg_ll() - other.neg_ll())
    if by > 1e-6 and other.maximum in PASSED_CHECKS:
        better = dict(
            zip(other.covariance_names, np.ravel(other._estimates()).tolist())
        )
        return MaximumCheck.beaten(
            better, by, "a search from another start ended higher"
        )
    return MaximumCheck.not_known(
        "no ceiling on the likelihood is known for this model and data; "
        + _NO_HIGHER
    )


# -- spells


def spells_exist(model: Any) -> Existence:
    """Of ``ParametricMultiState`` and its regression, fitted together, and
    of their forms for visits."""
    from surpyval.multistate import _truncated_times_proof as truncated

    if model._joint is None:
        return Existence(None)
    if getattr(model, "_panel", None) is not None:
        return parametric_panel_exists(model)
    data, models = model._data, model._models()
    if not rates._constant(models):
        return _of_one_state(model)
    if model._regression:
        return Existence(None, "covariates, and moves at times not known")
    if data.tr is not None:
        found = truncated.reached_of(data)
        if found is None:
            return Existence(None, "several ways to the state, or back")
        if np.all(found.left > 0):
            why = "every move was made on another way than to the state too"
            return Existence(True, why, _by(18))
        return Existence(
            None, "a move was made by no other unit: its best rate can be 0"
        )
    return _of_unknown_times(model)


def _of_unknown_times(model: Any) -> Existence:
    from surpyval.multistate import _interval, _unknown_times_proof
    from surpyval.multistate.parametric import _lows

    data = model._data
    if model._fitters is None:
        return Existence(None)
    lik = _interval.IntervalLikelihood(
        data,
        model.clock,
        type(model)._row_hazard(model._Z, True),
        _lows(model._fitters),
    )
    states = np.unique(data.tm.from_index())
    times = _unknown_times_proof.times_of(data, lik, states)
    if np.all(times.moves > 0) and np.all(times.least > 0):
        why = "units are known to have spent time in every state that is left"
        return Existence(True, why, _by(17))
    return Existence(
        None, "no unit is known to have spent any time in one of the states"
    )


# -- the fits that are proven as they are made


def theorem_of_fit(model: Any) -> str:
    """The theorems that a ``"verified"`` fit is the best by."""
    if getattr(model, "_joint", True) is None:
        return ""
    if hasattr(model, "causes"):
        if getattr(model, "_joint_likelihood", None) is None:
            return _by(2)
        return f"{_by(3)}; {_FIRST}"
    if getattr(model, "_hidden", None) is not None:
        return ""
    data = getattr(model, "_panel", None)
    if data is None and hasattr(model, "_layout"):
        data = model._data
    if data is not None:
        if not rates.ends_there(data.tm):
            return _by(6)
        if hasattr(model, "_models") and not rates._constant(model._models()):
            return _FIRST
        plain = (
            not model._regression
            if hasattr(model, "_regression")
            else model._gap_design(True) is None
        )
        return _by(2, 5) if plain else f"{_by(3)}; {_FIRST}"
    data = model._data
    if data.tr is not None:
        return f"{_by(18)}; {_FIRST}"
    if model._regression:
        return f"{_by(3)}; {_FIRST}"
    return _by(2, 17)
