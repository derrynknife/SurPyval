"""The likelihood-ratio and bootstrap bounds of the parametric multi-state
models (:class:`~surpyval.multistate.ParametricMultiState` and its
regression), on the engines every model shares.

**Likelihood ratio.** The bound on a state occupation probability (or an
expected length of stay) is the set of its values whose profile deviance
over every transition's parameters is within the chi-squared critical
value with one degree of freedom (Cox & Hinkley 1974 §9.3; Meeker &
Escobar 1998 §8.3), through ``profile_bounds``. The likelihood is the
model's: the product of one factor per transition where every move's
time is known (Andersen, Borgan, Gill & Keiding 1993 §II.7 and §VI.2;
Kalbfleisch & Lawless 1985 for states seen at visits), else the joint
likelihood the model was fitted by. The search is on the logit of the
probability (of the fraction of the time spent in the state), which keeps
the bounds in range; the interval itself does not depend on the scale.
The set is over the closed parameter space: where a transition's hazard
runs to 0 (``parametric_panel.flag_run_off``), its maximum is on the edge
of ``[0, inf)``, and the set holds that edge, the model without the
transition, and the hazards above it within the quantile. An Exponential
transition (as a multiplicative regression's baseline too) reaches it at
its rate 0, from which the search starts (the engine takes a parameter
on its edge, #1703). Another model (a family whose hazard reaches 0 only
as a limit no member reaches, as a Weibull's; one whose 0 is not built
here; an additive-hazards regression) has the likelihood-ratio bounds
refused (``no_lr_at_limit``), pointing to the bootstrap.

**Bootstrap.** The percentile interval (Efron & Tibshirani 1993 ch. 13;
Davison & Hinkley 1997 §5.2) over case-bootstrap refits, the unit being
the subject: each drawn subject comes with every row it has (Davison &
Hinkley 1997 §3.8, for clustered data), through ``surpyval._bootstrap``.
Where every move's time is known, or lies in a window with its states
known, a transition no drawn subject makes has its likelihood highest as
its hazard runs to 0: the refit is the model without it (its limit), and
is counted in the warning. With right-truncated units the chance of
reaching the state depends on that hazard too, so it is not at 0 there,
and the estimator is not defined (the fit itself refuses such data,
``_truncation.check_events``): the resample is left out and counted as
having no estimate.
Where the states are seen at visits (Kalbfleisch & Lawless 1985), each
drawn subject comes with all its visits (covariates coarsened again as
``fit`` did), and every resample is refitted with every transition: a
transition with no move seen between two visits can still be made
unseen between them, so it is not at a known limit, and the fit decides.
Its refit is kept; a hazard its fit finds running to 0 (the likelihood
with it at 0 at least the fit's, ``parametric_panel.flag_run_off``)
enters at its limit, the model without that transition (#1683's rule),
and the refit is counted in the warning as having no finite maximum.
"""

from __future__ import annotations

import copy
from dataclasses import fields, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.competing_risks.parametric._bounds import (
    joint_region,
    no_data_error,
)
from surpyval.utils.aliases import own_name
from surpyval.utils.no_maximum import NoFiniteMaximumError, estimates_only


def lr_gap(model: Any) -> tuple[str, str] | None:
    """The documented likelihood-ratio gap of a transition's model
    (``lr_gaps``: an additive hazards regression on a baseline
    outside ``LR_CHECKED_ADDITIVE``),
    as ``(why, use)``, or ``None`` where no transition has one (or
    ``model`` holds no transitions' models)."""
    from surpyval.univariate.regression._inference import lr_gaps

    if not hasattr(model, "transitions") or not hasattr(model, "_models"):
        return None
    return lr_gaps(
        (f"the move {name}", m)
        for name, m in zip(
            model.transitions.transition_names(), model._models()
        )
    )


def refit_advice(model: Any) -> str:
    """What the refits' warning advises: the bounds that need no refits,
    where the model has them. A model whose own likelihood has no finite
    maximum has no Wald bound (its covariance is not defined at the edge).
    Its likelihood-ratio bound stands where what ran off is a transition
    whose hazard the search reaches at 0 (``run_off``, with
    ``no_lr_at_limit`` ``None``: an Exponential's rate), so the advice
    names it; elsewhere it is refused too, and the
    advice is the fit's own: change the model as its warning says, which
    depends on what ran off (a transition, a covariate, a probability, a
    hazard under truncation). A model a transition of which refuses the
    likelihood ratio as a documented gap (``lr_gap``) is not sent to it,
    nor to the Wald bound, which that refusal does not name (#1949)."""
    gap = lr_gap(model) is not None
    if getattr(model, "maximum", None) != "no finite maximum":
        if gap:
            # (nor the Wald bound, which the refusal of the likelihood
            # ratio does not name either: not sound enough there, #1929)
            return "treat the bounds as rough"
        return "treat the bounds as rough, or use method='lr' or method='wald'"
    # (only a transition's hazard at 0 is an edge the search reaches; a
    # fit with no finite maximum for another reason, or a model without
    # the transitions' own fits, has no likelihood-ratio bound here)
    lr = bool(run_off(model)) and no_lr_at_limit(model) is None and not gap
    if lr:
        return (
            "treat the bounds as rough, or use method='lr', whose set "
            "includes the hazard at 0 (this model's likelihood has no "
            "finite maximum, so it has no Wald bound)"
        )
    return (
        "treat the bounds as rough. This model's own likelihood has no "
        "finite maximum, so its Wald and likelihood-ratio bounds are not "
        "available either: change the model as its fit's warning says, "
        "and bound the refitted model"
    )


def no_refits_alternative(model: Any) -> str | None:
    """The bounds that need no refits which the refits' warning of a value
    every refit is on one side of names (#1949), as :func:`refit_advice`
    names them: the likelihood-ratio and Wald bounds of a model with a
    finite maximum; the likelihood-ratio bound alone of one without,
    where its set includes the hazard at 0; and none on a model a
    transition of which refuses the likelihood ratio as a documented
    gap (``lr_gap``), or one without a finite maximum otherwise."""
    if lr_gap(model) is not None:
        return None
    if getattr(model, "maximum", None) != "no finite maximum":
        return "method='lr' or method='wald'"
    if run_off(model) and no_lr_at_limit(model) is None:
        return "method='lr'"
    return None


def zero_at(model: Any) -> int | None:
    """The position (in ``covariance_names``) of the parameter at whose 0
    a transition's hazard is 0 at every time, the model without that
    transition: the rate of an Exponential (as a regression's baseline
    too, where the hazard is the rate times a function of the
    covariates); ``None`` otherwise: a family whose hazard reaches 0 only
    as a limit no member reaches (a Weibull's), one whose 0 this search
    does not build, or an additive-hazards regression, whose hazard at
    the rate 0 is ``beta'Z``, not 0."""
    dist = getattr(model, "dist", None)
    names = list(model.covariance_names)
    additive = getattr(model, "_is_additive", None)
    if additive is not None and additive():
        return None
    if own_name(dist) == "Exponential" and names[:1] == ["failure_rate"]:
        return 0
    return None


def rebuild(models: list, values: npt.NDArray) -> list:
    """Each transition's model at its part of ``values`` (in the order of
    the models' ``covariance_names``), by its own ``with_params``; one
    whose hazard is 0 there (``zero_at``) is the model without that
    transition (``parametric_panel._AtZero``)."""
    from surpyval.multistate.parametric_panel import _AtZero

    out, start = [], 0
    for m in models:
        size = len(m.covariance_names)
        part = values[start : start + size]
        z = zero_at(m)
        if z is not None and part[z] == 0:
            out.append(_AtZero())
        else:
            out.append(m.with_params(part))
        start += size
    return out


def run_off(model: Any) -> tuple:
    """The positions of the transitions whose hazard the fit found
    running to 0 (``JointFit.run_off``); none for a fit without them."""
    joint = getattr(model, "_joint", None)
    return tuple(getattr(joint, "run_off", ()) or ())


def no_lr_at_limit(model: Any) -> tuple[str, str] | None:
    """Why the likelihood-ratio bounds cannot be searched, where a
    transition's hazard runs to 0 and its family reaches 0 only as a
    limit no member reaches (``None`` where they can)."""
    models = model._models()
    names = model.transitions.transition_names()
    gone = [names[h] for h in run_off(model) if zero_at(models[h]) is None]
    if not gone:
        return None
    return (
        f"the hazard of {', '.join(gone)} runs to 0 (no finite maximum), "
        "an edge the likelihood-ratio set includes, and the search here "
        "reaches a hazard of 0 only at an Exponential rate of 0 (a "
        "regression's too, its covariates acting as a multiplier), not "
        "in this model",
        "method='bootstrap' (its refits take such a hazard at its limit)",
    )


def at_params(model: Any, values: npt.NDArray) -> Any:
    """``model`` with every transition's parameters at ``values``: it
    predicts (its cache of predictions emptied), and has no fit."""
    from surpyval.multistate.parametric_panel import _AtZero
    from surpyval.multistate.transitions import TransitionMatrix

    out = copy.copy(model)
    tm = model.transitions
    models = rebuild(model._models(), values)
    kept = [k for k, m in enumerate(models) if not isinstance(m, _AtZero)]
    if len(kept) < len(models):
        # (a hazard at 0: the model without that transition, as a refit
        # at its limit is, ``at_limit``)
        out.transitions = TransitionMatrix(
            [tm.transitions[k] for k in kept], states=tm.states
        )
    out.models = {tm.transitions[k]: models[k] for k in kept}
    out._cache = {}
    return out


def at_models(model: Any, fitted: Any) -> Any:
    """``model`` with a refit's transitions and their models (a
    transition the refit left out, at its limit, is not among them): its
    predictions from ``model``'s own start and starting distribution,
    which the bounds take as known, as the Wald and likelihood-ratio
    bounds do."""
    out = copy.copy(model)
    out.transitions = fitted.transitions
    out.models = dict(fitted.models)
    out._cache = {}
    return out


def stuck_on_the_boundary(model: Any) -> bool:
    """Whether a transition is an additive hazards fit on the boundary of its
    support, from which the search of :func:`likelihood_region` does not get
    away, with a warning (``warn_no_search_from_the_boundary``). Transitions
    fitted together do not hold their data, so they are not judged."""
    from surpyval.univariate.regression.additive_hazards._boundary import (
        warn_no_search_from_the_boundary,
    )

    names = model.transitions.transition_names()
    named = [(f"of {name}", m) for name, m in zip(names, model._models())]
    return warn_no_search_from_the_boundary(named, "transition")


def likelihood_region(model: Any) -> Any:
    """The model's likelihood over every transition's parameters, in the
    order of ``covariance_names``, as a ``LikelihoodRegion``: the joint
    likelihood of a fit to states seen at visits, interval-censored moves
    or right-truncated units (``lik.neg_ll(models)``), else the sum of
    the transitions' own (each transition's model, or its regression's
    ``lr_search``)."""
    from surpyval.multistate._joint import Packer, _bounds
    from surpyval.univariate.parametric.parametric import Parametric
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
        lr_search,
    )

    if model._joint is None and model._ties():
        raise ValueError(
            "method='lr' profiles the likelihood of the data, and where "
            "two or more ways out of a state can be taken at the same "
            "instant (two transitions on counts, say) the transitions' "
            "separate likelihoods, which the fit maximises, are not "
            "that likelihood. Use method='wald' or method='bootstrap'."
        )
    names = list(model.covariance_names)
    models = model._models()
    try:
        cov = model.covariance()
    except (ValueError, np.linalg.LinAlgError):
        cov = None
    if getattr(model, "_panel", None) is not None:
        lik = model._panel_likelihood()
    else:
        lik = model._interval_likelihood()
    if lik is not None:
        packer = Packer.of(models)
        # (a parameter the fit held, such as an aliased coefficient, nan
        # in the estimates, is held where its model holds it: 0)
        est = np.where(np.isnan(packer.est), 0.0, packer.est)
        # (a hazard the fit found running to 0 is at that edge, the
        # maximum over the closed space, where its family has one)
        sizes = np.r_[0, np.cumsum([len(m.covariance_names) for m in models])]
        for h in run_off(model):
            z = zero_at(models[h])
            if z is not None:
                est[sizes[h] + z] = 0.0
        held = set(np.flatnonzero(~packer.free).tolist())
        bounds = [b for m in models for b in _bounds(m)]

        def nll(theta: npt.NDArray) -> float:
            return float(lik.neg_ll(rebuild(models, theta)))

        return LikelihoodRegion(nll, est, names, bounds, held, cov)
    from surpyval.univariate.competing_risks.parametric._bounds import (
        cause_neg_ll,
        held_positions,
    )

    parts, starts = [], []
    for pair, m in zip(model.transitions.transitions, models):
        if isinstance(m, Parametric):
            if getattr(m, "surv_data", None) is None:
                raise no_data_error(
                    "lr",
                    f"the model of {pair!r} has none (a model restored "
                    "with from_dict keeps no transition's data)",
                    model,
                    fix=f"Refit it with {type(model).__name__}.fit",
                )
            parts.append(
                (
                    cause_neg_ll(m),
                    len(m.covariance_names),
                    list(m.parameter_bounds),
                    held_positions(m),
                )
            )
            starts.append(np.asarray(m._estimates(), dtype=float))
            continue
        try:
            search = lr_search(m, reported=True)
        except ValueError as err:
            raise no_data_error(
                "lr",
                f"the model of {pair!r} has none (a model restored with "
                "from_dict keeps no transition's data)",
                model,
                fix=f"Refit it with {type(model).__name__}.fit",
            ) from err
        parts.append(
            (
                search.neg_ll,
                len(search.names),
                list(search._bounds),
                sorted(search._held_idx),
            )
        )
        starts.append(np.asarray(search.params, dtype=float))
    return joint_region(names, np.concatenate(starts), parts, cov)


def check_rows(model: Any, method: str = "bootstrap") -> None:
    """Refuse the bootstrap (``method``, ``"bootstrap"`` or ``"bca"``) of
    a model that does not hold how it was fitted."""
    if getattr(model, "_fitters", None) is None:
        raise no_data_error(
            method,
            "this model does not hold how it was fitted (a model restored "
            "with from_dict)",
            model,
            fix=f"Refit it with {type(model).__name__}.fit",
        )


class Refit:
    """One bootstrap refit: the model fitted to the resample, at the
    limit of the transitions no drawn subject made (left out of it), and
    what its fit reached."""

    def __init__(self, model: Any, maximum: str) -> None:
        self.model = model
        self.maximum = maximum
        self.held_at = getattr(model, "held_at", None)


def panel_resample(pdata: Any, drawn: npt.NDArray) -> Any:
    """The visits of the subjects ``drawn`` (unit codes, in the order
    drawn), each draw a unit of its own with every visit the subject
    has."""
    first = pdata.first_rows()
    ends = np.r_[first[1:], pdata.size]
    rows = np.concatenate([np.arange(first[u], ends[u]) for u in drawn])
    sizes = (ends - first)[drawn]
    changes: dict = {
        "x": pdata.x[rows],
        "unit": np.repeat(np.arange(drawn.size), sizes),
        # (a subject drawn twice is two units, so each draw is labelled
        # by its place in the draw)
        "ids": list(range(drawn.size)),
        "labels": [pdata.labels[r] for r in rows],
        "obs": pdata.obs[rows],
        "kind": pdata.kind[rows],
        "Z": pdata.Z[rows],
    }
    if pdata.coded is not None:
        changes["coded"] = pdata.coded[rows]
    return replace(pdata, **changes)


def refit(model: Any, counts: npt.NDArray, drawn: npt.NDArray) -> Refit:
    """``model`` fitted again to its rows with the counts ``counts`` (each
    drawn subject's rows, as many times as it was drawn), or, fitted to
    states seen at visits, to the visits of the subjects ``drawn``."""
    from surpyval.multistate.transitions import TransitionMatrix

    if getattr(model, "_panel", None) is not None:
        raw = getattr(model, "_raw_panel", None)
        pdata = model._panel if raw is None else raw
        # (from one start, and at its limit where it has no maximum)
        with estimates_only():
            fitted = model._refit_panel(panel_resample(pdata, drawn))
        return Refit(at_limit(fitted), fitted.maximum)

    data = model._data
    keep = counts > 0
    n = data.x.size
    changes = {}
    for f in fields(data):
        value = getattr(data, f.name)
        if isinstance(value, np.ndarray) and value.shape[:1] == (n,):
            changes[f.name] = value[keep]
    changes["n"] = counts[keep].astype(float)
    sub = replace(data, **changes)
    tm = data.tm
    frm, to = tm.from_index(), tm.to_index()
    made = [
        bool(np.any((sub.g == frm[h]) & (sub.h == to[h])))
        for h in range(tm.n_transitions)
    ]
    fitters = list(model._fitters)
    if not all(made):
        if sub.tr is not None:
            raise NoFiniteMaximumError(
                "the resample makes no move of "
                f"{[p for p, m in zip(tm.transitions, made) if not m]} "
                "and its units are right truncated"
            )
        kept = [h for h in range(tm.n_transitions) if made[h]]
        if not kept:
            # (every hazard at its limit, 0: no one moves)
            return Refit(None, "no finite maximum")
        # (the same states, so the rows' state codes stay as they are)
        sub = replace(
            sub,
            tm=TransitionMatrix(
                [tm.transitions[h] for h in kept], states=tm.states
            ),
        )
        fitters = [fitters[h] for h in kept]
    Z = np.asarray(model._Z, dtype=float)[keep]
    # (not judged again for a higher peak or a limit: only a warning, held
    # back here, would say so)
    with estimates_only():
        fitted = model._refit_spells(sub, Z, fitters)
    state = "no finite maximum" if not all(made) else fitted.maximum
    return Refit(fitted, state)


def at_limit(fitted: Any) -> Any:
    """A panel refit at its limit: without the transitions whose hazard
    its fit found running to 0 (``JointFit.run_off``), as a spell refit
    is without those no drawn subject makes; ``None`` where every hazard
    runs to 0 (no one moves)."""
    from surpyval.multistate.transitions import TransitionMatrix

    gone = fitted._joint.run_off
    if not gone:
        return fitted
    tm = fitted.transitions
    kept = [p for h, p in enumerate(tm.transitions) if h not in gone]
    if not kept:
        return None
    out = copy.copy(fitted)
    out.transitions = TransitionMatrix(kept, states=tm.states)
    out.models = {p: fitted.models[p] for p in kept}
    out._cache = {}
    return out


def refits(model: Any, n_boot: Any, random_state: Any) -> Any:
    """The case-bootstrap refits of ``model``, the subjects drawn with
    replacement (``surpyval._bootstrap``). Kept on the model for an
    integer seed."""
    from surpyval._bootstrap import bootstrap_draws, check_n_boot

    check_rows(model)
    n_boot = check_n_boot(n_boot)
    key = (
        (n_boot, int(random_state))
        if isinstance(random_state, (int, np.integer))
        and not isinstance(random_state, bool)
        else None
    )
    kept = model.__dict__.setdefault("_boot_refits", {})
    if key is not None and key in kept:
        return kept[key]
    found = bootstrap_draws(resampling(model), None, n_boot, random_state)
    if key is not None:
        kept[key] = found
    return found


def resampling(model: Any) -> Any:
    """What the case bootstrap of ``model`` draws (the subjects, each
    with every row or visit it has; without ``i`` each row's ``n``
    units, each on its own) and how it refits (:func:`refit`)."""
    from surpyval._bootstrap import Resampling

    if getattr(model, "_panel", None) is not None:
        # (the subjects, each with every visit it has)
        counts = np.ones(model._panel.size)
        units = model._panel.unit
    else:
        data = model._data
        # (the subjects where they are named; without ``i`` each row
        # stands for its ``n`` identical units, each drawn on its own)
        counts = np.asarray(data.n)
        units = (
            np.unique(data.cluster, return_inverse=True)[1]
            if data.ids_given
            else None
        )
    return Resampling(
        counts, lambda r: refit(model, r.counts, r.drawn), units=units
    )


def warn_may_stop_short(
    what: str,
    searched: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
    refits: bool = True,
) -> None:
    """Warn that a likelihood-ratio bound on ``what``, a function of a
    panel fit's parameters, is not known to be its region's: the search
    ends at the furthest of the extremes it finds, and there can be others
    (#2016). Once a call, whatever is asked, where any value is
    ``searched`` (not one at its limit): not at a one-sided 0.5, where the
    region is the fit. ``refits`` is whether the model can bootstrap (a
    restored parametric model cannot)."""
    import warnings

    from surpyval.utils.warnings import caller_stacklevel

    if bound != "two-sided" and alpha_ci == 0.5:
        return
    if not np.any(searched):
        return
    warnings.warn(
        f"The likelihood-ratio bound on {what} of a panel fit may stop "
        "short of its region: the values the data do not reject can reach "
        "further in more than one direction, and the search does not find "
        "every one. "
        + ("Compare it" if refits else "Refit the model and compare it")
        + " with method='bootstrap'.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def logit_bounds(
    rebuild_at: Any,
    region: Any,
    est: npt.NDArray,
    span: npt.NDArray,
    value_at: Any,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The likelihood-ratio bound at each point ``j`` on a value between 0
    and ``span[j]`` (``value_at(m, j)`` of a model ``m``), searched on the
    logit of its share of the span; where the estimate is not strictly
    inside, both bounds are it."""
    from scipy.special import expit

    from surpyval.univariate.competing_risks.parametric._bounds import profile

    width = 2 if bound == "two-sided" else 1
    out = np.repeat(est[:, None], width, axis=1)
    for j in range(est.size):
        if not (np.isfinite(est[j]) and 0 < est[j] < span[j]):
            continue

        def psi(m: Any, j: int = j) -> float:
            f = float(value_at(m, j)) / span[j]
            return float(np.log(f) - np.log1p(-f))

        out[j] = span[j] * expit(
            profile(rebuild_at, region, psi, alpha_ci, bound)
        )
    return out if bound == "two-sided" else out[:, 0]


def _warn_no_value(lost: int, n_refits: int, alternative: str | None) -> None:
    """Warn that ``lost`` of the bootstrap's refits have no value at some
    of the times: a hazard of theirs goes from almost 0 to past the largest
    float within an instant."""
    import warnings

    from surpyval._bootstrap import NO_REFITS
    from surpyval.utils.warnings import caller_stacklevel

    warnings.warn(
        f"{lost} of the {n_refits} bootstrap refits have no value at some of "
        "the queried times: the hazard of a transition goes from almost 0 to "
        "past the largest number a float holds within an instant in them (in "
        "their resample, nearly every such move came at the same time). The "
        "bounds there are from the other refits, and nan where more than half "
        f"have none: compare them with {alternative or NO_REFITS}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def _warn_absent(
    names: Any, absent: int, n_refits: int, alternative: str | None
) -> None:
    """Warn that ``absent`` of the bootstrap's refits have no value of the
    parameter ``names``, their transition's hazard being 0."""
    import warnings

    from surpyval._bootstrap import NO_REFITS
    from surpyval.utils.warnings import caller_stacklevel

    use = (
        f"compare them with {alternative}"
        if alternative
        else f"use {NO_REFITS}"
    )
    warnings.warn(
        f"{absent} of the {n_refits} bootstrap refits put the hazard of the "
        f"transition of {', '.join(map(repr, names))} at 0 (their subjects "
        "made none of its moves, or none the fit needs), where the parameter "
        "has no value. The bounds are from the other "
        f"{n_refits - absent}, conditional on such a move being seen: {use}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def bootstrap_bounds(
    model: Any,
    est: npt.NDArray,
    value_of: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    method: str = "bootstrap",
    nan_skip: bool = False,
    names: Any = None,
) -> npt.NDArray:
    """The percentile bound over the refits of ``value_of(m)``: the values
    at every point of ``model`` with a refit's transition models
    (:func:`at_models`), or ``value_of(None)`` for a refit with no
    transition (every hazard at 0). With ``method="bca"``, Efron's BCa
    interval of the same refits, its acceleration from the jackknife over
    the same units (each subject left out once; without ``i``, each row
    of count ``n`` once, standing for its ``n`` units), its refits kept
    on the model with the bootstrap's. With ``nan_skip`` a refit that has
    no value of one of the ``names`` is left out of its bound, and counted;
    past half of the refits the bound is refused."""
    from surpyval._bootstrap import percentile_interval
    from surpyval.multistate._support import is_additive

    found = refits(model, n_boot, random_state)

    def value(fit: Any) -> npt.NDArray:
        m = None if fit.model is None else at_models(model, fit.model)
        return np.ravel(value_of(m))

    draws = np.empty((len(found.fits), est.size))
    with np.errstate(all="ignore"):
        for b, fit in enumerate(found.fits):
            draws[b] = value(fit)
    alternative = no_refits_alternative(model)
    # (a refit whose hazard runs to 0 is the model without it: its limit;
    # one with no value there is left out, and said on its own)
    absent = int(np.sum(np.isnan(draws).any(axis=1))) if nan_skip else 0
    there = replace(found, no_maximum=max(found.no_maximum - absent, 0))
    there.warn(advice=refit_advice(model), at_limit=True)
    if absent:
        _warn_absent(names, absent, len(found.fits), alternative)
    # (nor has a refit a value past an instant its hazard leaps in; one
    # outside the support of an additive hazard makes the bound nan)
    if not nan_skip and not any(map(is_additive, model._models())):
        lost = np.isnan(draws) & ~np.isnan(est)
        nan_skip = bool(lost.any())
        if nan_skip:
            _warn_no_value(
                int(np.sum(lost.any(axis=1))), len(found.fits), alternative
            )
    if method == "bootstrap":
        return np.asarray(
            percentile_interval(
                draws,
                alpha_ci,
                bound,
                est,
                nan_skip=nan_skip,
                names=names,
                alternative=alternative,
            )
        )
    from surpyval._bootstrap import (
        jackknife_draws,
        kept_jackknife_fits,
        warn_jackknife,
    )
    from surpyval.univariate._refit_bounds import bca_bounds

    rs = resampling(model)
    kept = model.__dict__.setdefault("_boot_refits", {})
    if "jackknife" not in kept:
        kept["jackknife"] = kept_jackknife_fits(rs)
    warn_jackknife(kept["jackknife"])
    jack, weights = jackknife_draws(rs, value, kept["jackknife"])
    return bca_bounds(
        draws, est, jack, weights, alpha_ci, bound, alternative=alternative
    )
