"""The likelihood-ratio and bootstrap bounds of a
:class:`~surpyval.univariate.competing_risks.ParametricCompetingRisks`
model, on the engines every model shares.

**Likelihood ratio.** The bound at level ``alpha_ci`` on a quantity
``psi`` of every cause's parameters (a cause's cumulative incidence, the
all-cause cumulative hazard, a cause's net cumulative hazard or its
restricted mean time lost) is the set of values whose profile deviance

    2 [l(theta_hat) - sup{l(theta) : psi(theta) = psi}]

is within the chi-squared critical value with one degree of freedom
(Cox & Hinkley 1974 §9.3; Meeker & Escobar 1998 §8.3 and Appendix B;
Kalbfleisch & Prentice 2002 §8.2 for the competing-risks likelihood). The
likelihood ``l`` is the model's: the product over the causes of each
cause's own likelihood, with every other cause's failures right
censored, where it factorises (Kalbfleisch & Prentice 2002 §8.2.3), and
the joint likelihood of a fit to left- or interval-censored rows, where
it does not. The search is the one front door, ``profile_bounds``
(``surpyval._likelihood_ratio.profile``), over a ``LikelihoodRegion`` of
that likelihood, with its edges.

**Bootstrap.** The percentile interval (Efron & Tibshirani 1993 ch. 13;
Davison & Hinkley 1997 §5.2) of the quantity over case-bootstrap refits:
the units drawn with replacement, each with its time or window, cause,
censoring and entry, and the model fitted again to each resample (Efron
1981; Davison & Hinkley 1997 §3.5), through ``surpyval._bootstrap``. A
resample with no failure of some cause has no finite maximum of that
cause's likelihood: its cumulative hazard runs to 0, so the refit is
kept at that limit (the cause's cumulative incidence and time lost 0,
its net survival 1), and counted in the one warning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from autograd import grad

from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as joint,
)
from surpyval.univariate.parametric.parametric import Parametric
from surpyval.utils.no_maximum import NoFiniteMaximumError

if TYPE_CHECKING:
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    from .parametric_competing_risks import ParametricCompetingRisks


def no_data_error(
    method: str,
    why: str,
    model: ParametricCompetingRisks | None = None,
    fix: str = "Refit it with ParametricCompetingRisks.fit",
) -> ValueError:
    """The refusal of ``method`` on a model without what it needs, naming
    the fix and only the other methods ``model`` can give."""
    others = []
    if model is not None:
        try:
            model.covariance()
            others.append("method='wald'")
        except ValueError:
            pass
        if method == "bootstrap":
            try:
                likelihood_region(model)
                others.append("method='lr'")
            except ValueError:
                pass
    use = f", or use {' or '.join(others)}" if others else ""
    return ValueError(
        f"method={method!r} {'profiles' if method == 'lr' else 'refits'} "
        f"the likelihood of the data the model was fitted to, and {why}. "
        f"{fix}{use}."
    )


def held_positions(m: Parametric) -> list[int]:
    """The positions in ``m``'s ``covariance_names`` of the parameters
    fixed at fit time. ``_user_fixed_idx`` gives ``param_map`` indices,
    which an offset model's ``gamma`` (no covariance row) shifts by one:
    read by name. A fixed ``gamma`` is held already (it has no row)."""
    by_index = {v: k for k, v in m.param_map.items()}
    names = list(m.covariance_names)
    return [
        names.index(by_index[j])
        for j in sorted(m._user_fixed_idx())
        if by_index[j] != "gamma"
    ]


def likelihood_region(model: ParametricCompetingRisks) -> LikelihoodRegion:
    """The model's likelihood over every cause's parameters, in the order
    of ``covariance_names``, as a ``LikelihoodRegion``: the joint
    likelihood of a joint fit, else the sum of the causes' own negative
    log-likelihoods (each cause fitted to its own view of the data, the
    other causes' failures right censored). A parameter held fixed in a
    cause's fit is held; an offset ``gamma``, which no covariance row
    holds, stays at its estimate, as in the Wald bounds."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    names = list(model.covariance_names)
    try:
        cov = model.covariance()
    except ValueError:
        cov = None
    state = model._joint_state
    if state is not None:
        data = state["data"]

        def nll_joint(theta: npt.NDArray) -> float:
            return float(joint.neg_ll(np.asarray(theta, dtype=float), data))

        gradient = grad(lambda theta: joint.neg_ll(theta, data))

        def nll_grad(theta: npt.NDArray) -> npt.NDArray:
            return np.asarray(
                gradient(np.asarray(theta, dtype=float)), dtype=float
            )

        return LikelihoodRegion(
            nll_joint,
            state["theta"],
            names,
            list(data.bounds),
            set(),
            cov,
            neg_ll_grad=nll_grad,
        )
    if model._joint is not None:
        raise no_data_error(
            "lr", "a model restored with from_dict does not keep them", model
        )
    parts = []
    held: set[int] = set()
    start = 0
    for k in model.causes:
        m = model.models[k]
        if not isinstance(m, Parametric):
            raise no_data_error(
                "lr",
                f"cause {k!r}'s model ({type(m).__name__}) gives no "
                "likelihood to profile",
                model,
            )
        if getattr(m, "surv_data", None) is None:
            raise no_data_error(
                "lr",
                f"cause {k!r}'s model has none (it was built from "
                "parameters or restored with from_dict)",
                model,
            )
        if m.method != "MLE":
            raise no_data_error(
                "lr",
                f"cause {k!r}'s model was fitted by {m.method}, whose "
                "objective is not a likelihood",
                model,
                fix="Refit it with how='MLE'",
            )
        if m.weighted:
            raise ValueError(
                f"method='lr' is not valid for cause {k!r}, fitted with "
                "sampling weights w: the weighted likelihood is not a "
                "likelihood, so its ratio has no chi-squared reference. "
                "Use method='wald', which takes the robust covariance."
            )
        size = len(m.covariance_names)
        held.update(start + j for j in held_positions(m))
        parts.append((m, start, size))
        start += size

    def nll(theta: npt.NDArray) -> float:
        total = 0.0
        for m, at, size in parts:
            values = theta[at : at + size]
            n_core = len(m.parameter_names)
            extra = dict(zip(m.covariance_names[n_core:], values[n_core:]))
            total += float(
                m.dist._neg_ll_func(
                    m.surv_data,
                    *values[:n_core],
                    m.gamma,
                    extra.get("f0", m.f0),
                    extra.get("lfp_p", m.lfp_p),
                    hr=getattr(m, "hr", 1.0),
                )
            )
        return total

    return LikelihoodRegion(
        nll,
        model._estimates(),
        names,
        list(model._declared_bounds()),
        held,
        cov,
    )


@dataclass
class Refit:
    """One bootstrap refit: the model fitted to the resample, ``missing``
    the causes with no failure in it (at their limit, a cumulative hazard
    of 0), and what its fit reached."""

    model: Any
    missing: tuple
    maximum: str


def refit_rows(model: ParametricCompetingRisks, counts: npt.NDArray) -> Refit:
    """``model``'s fit again, to its rows with the counts ``counts``."""
    rows = model._fit_rows
    assert rows is not None
    x, c, n, e, t = rows["rows"]
    keep = counts > 0
    x, c, e, t = x[keep], c[keep], e[keep], t[keep]
    n = counts[keep].astype(float)
    from surpyval.univariate.competing_risks.labels import ordered_labels

    present = ordered_labels(e[c != 1])
    missing = tuple(k for k in model.causes if k not in present)
    unknown = np.array([v is None for v in e]) & (c != 1)
    if missing and unknown.any():
        # A failure of unknown cause in a window depends on every cause's
        # hazard there, so a cause with no failure of its own is not at
        # 0 (the limit) unless the hazards are proportional; its estimate
        # is not found here: left out, and counted (no estimate).
        raise NoFiniteMaximumError(
            f"the resample has no failure of cause(s) {list(missing)} "
            "but has failures of unknown cause"
        )
    if len(missing) == len(model.causes):
        # No failure of any cause: every cumulative hazard at its limit, 0.
        return Refit(None, missing, "no finite maximum")
    init = None
    state = model._joint_state
    if state is not None and not missing:
        init = state["theta"]
    dist = rows["dist"]
    fitted = type(model)._fit_arrays(
        x, c, n, e, t, dist, rows["how"], rows["truncated"], init=init
    )
    return Refit(
        fitted,
        missing,
        "no finite maximum" if missing else fitted.maximum,
    )


def check_rows(model: ParametricCompetingRisks) -> None:
    """Refuse the bootstrap of a model that holds no rows to resample."""
    if model._fit_rows is None:
        raise no_data_error(
            "bootstrap",
            "this model holds no rows to resample (it was assembled with "
            "from_fitted, built from parameters or restored with "
            "from_dict)",
            model,
        )


def refits(
    model: ParametricCompetingRisks, n_boot: Any, random_state: Any
) -> Any:
    """The case-bootstrap refits of ``model`` (``surpyval._bootstrap``):
    ``n_boot`` multinomial draws of the units over the rows. Kept on the
    model for an integer seed, so bounds at other times or on other
    functions reuse them."""
    from surpyval._bootstrap import Resampling, bootstrap_draws, check_n_boot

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
    rows = model._fit_rows
    assert rows is not None
    counts = np.asarray(rows["rows"][2])
    rs = Resampling(
        counts, lambda r: refit_rows(model, r.counts), multinomial=True
    )
    found = bootstrap_draws(rs, None, n_boot, random_state)
    if key is not None:
        kept[key] = found
    return found


def refit_value(fit: Refit, what: str, t: npt.NDArray, event: Any) -> Any:
    """The quantity ``what`` of one refit at the times ``t``: a cause's
    ``"cif"``, its net ``"sf"``/``"ff"``/``"Hf"`` (``event`` given), the
    all-cause ones (``event`` None), or ``"rmtl"`` to ``t`` (one
    horizon). A cause with no failure in the resample is at its limit,
    a cumulative hazard of 0."""
    m = fit.model
    if what == "rmtl":
        if event in fit.missing:
            return np.zeros(1)
        return np.array([m._rmtl_at(event, float(t[0]))])
    if what == "cif":
        if event in fit.missing:
            return np.zeros(t.shape)
        return np.asarray(m.cif(t, event), dtype=float)
    if event is not None:
        if event in fit.missing:
            H = np.zeros(t.shape)
        else:
            H = np.asarray(m.models[event].Hf(t), dtype=float)
    elif m is None:
        H = np.zeros(t.shape)
    else:
        H = np.asarray(m.Hf(t), dtype=float)
    if what == "sf":
        return np.exp(-H)
    if what == "ff":
        return -np.expm1(-H)
    return H
