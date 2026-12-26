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

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from autograd import grad
from scipy.special import expit

from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.univariate.competing_risks.parametric import (
    _interval_likelihood as joint,
)
from surpyval.univariate.parametric.parametric import Parametric
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

if TYPE_CHECKING:
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    from .parametric_competing_risks import ParametricCompetingRisks


def no_data_error(
    method: str,
    why: str,
    model: Any = None,
    fix: str | None = None,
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
        if method in ("bootstrap", "bca"):
            try:
                model._lr_region()
                others.append("method='lr'")
            except ValueError:
                pass
    use = f", or use {' or '.join(others)}" if others else ""
    if fix is None:
        fix = f"Refit it with {type(model).__name__}.fit"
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

    if model._joint_state is None and model._ties() is not None:
        raise ValueError(
            "method='lr' profiles the likelihood of the data, and where two "
            "or more causes can fail at the same instant (two causes on "
            "counts, say) the causes' separate likelihoods, which the fit "
            "maximises, are not that likelihood. Use method='wald' or "
            "method='bootstrap'."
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
        parts.append(
            (
                cause_neg_ll(m),
                len(m.covariance_names),
                list(m.parameter_bounds),
                held_positions(m),
            )
        )
    return joint_region(names, model._estimates(), parts, cov)


def cause_neg_ll(m: Parametric) -> Any:
    """A ``Parametric`` cause's negative log-likelihood at its values in
    the order of its ``covariance_names`` (its parameters, then
    ``lfp_p`` and ``f0`` where it has them), its offset at its
    estimate."""
    n_core = len(m.parameter_names)
    extras = list(m.covariance_names[n_core:])

    def nll(values: npt.NDArray) -> float:
        extra = dict(zip(extras, values[n_core:]))
        return float(
            m.dist._neg_ll_func(
                m.surv_data,
                *values[:n_core],
                m.gamma,
                extra.get("f0", m.f0),
                extra.get("lfp_p", m.lfp_p),
                hr=getattr(m, "hr", 1.0),
            )
        )

    return nll


@dataclass
class Refit:
    """One bootstrap refit: the model fitted to the resample, ``missing``
    the causes with no failure in it (at their limit, a cumulative hazard
    of 0), and what its fit reached."""

    model: Any
    missing: tuple
    maximum: str

    @property
    def held_at(self) -> Any:
        """The model's own."""
        return getattr(self.model, "held_at", None)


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


def check_rows(model: Any, method: str = "bootstrap") -> None:
    """Refuse the bootstrap (``method``, ``"bootstrap"`` or ``"bca"``) of
    a model that holds no rows to resample."""
    if model._fit_rows is None:
        raise no_data_error(
            method,
            "this model holds no rows to resample (it was assembled with "
            "from_fitted, built from parameters or restored with "
            "from_dict)",
            model,
        )


def refits(model: Any, n_boot: Any, random_state: Any) -> Any:
    """The case-bootstrap refits of ``model`` (``surpyval._bootstrap``):
    ``n_boot`` multinomial draws of the units over the rows of its fit
    (``_fit_rows["n"]``), each refitted by ``model._refit(counts)``. Kept
    on the model for an integer seed, so bounds at other times or on
    other functions reuse them."""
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
    """What the case bootstrap of ``model`` draws (a multinomial of the
    units over the rows of its fit, ``_fit_rows["n"]``) and how it refits
    (``model._refit(counts)``)."""
    from surpyval._bootstrap import Resampling

    rows = model._fit_rows
    assert rows is not None
    counts = np.asarray(rows["n"])
    return Resampling(
        counts, lambda r: model._refit(r.counts), multinomial=True
    )


def no_refits_alternative(model: Any) -> str | None:
    """The bounds that need no refits which the model's bounds over every
    cause offer, for the bootstrap's warnings (#1949): the
    likelihood-ratio bound where every cause has a likelihood to profile
    (:func:`likelihood_region`), and the Wald bound where every cause has
    a covariance; none on a fit by ``how="MPP"`` or ``"MPS"``, which has
    neither."""
    from surpyval._bootstrap import offered_alternative

    def check(method: str) -> None:
        if method == "lr":
            likelihood_region(model)
        else:
            model.covariance()

    return offered_alternative(check)


def bca(
    model: Any,
    draws: npt.NDArray,
    estimate: npt.ArrayLike,
    value: Any,
    alpha_ci: float,
    bound: str,
    alternative: str | None = None,
) -> npt.NDArray:
    """Efron's BCa interval (:func:`surpyval.univariate._refit_bounds.
    bca_bounds`) of the case bootstrap's ``draws`` (one refit a row) about
    ``estimate``, the acceleration from the jackknife over the same units
    (each row of count ``n`` left out once, standing for its ``n`` units),
    ``value(refit)`` of each leave-one-out refit. The jackknife's refits
    are kept on the model with the bootstrap's. ``alternative`` is the
    bound that needs no refits a warning of a value every refit is on one
    side of names (by default none in particular)."""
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
        draws,
        estimate,
        jack,
        weights,
        alpha_ci,
        bound,
        alternative=alternative,
    )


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


def profile(
    rebuild: Any, region: Any, psi: Any, alpha_ci: float, side: str
) -> npt.NDArray:
    """The profile-likelihood bound (``profile_bounds``) on ``psi``, a
    function of a model at other parameters (``rebuild(theta)``, ``theta`` in
    the order of ``covariance_names``) on the scale it is searched on,
    over the likelihood ``region``: ``[lower, upper]`` or the one
    ``side``."""
    from surpyval._likelihood_ratio.profile import profile_bounds

    def psi_of(theta: npt.NDArray) -> float:
        with np.errstate(all="ignore"), ignoring_warnings():
            return float(psi(rebuild(theta)))

    return profile_bounds(region, psi_of, alpha_ci, side)


def lr_curve(
    model: Any,
    region: Any,
    on: str,
    est: npt.NDArray,
    value_at: Any,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``model``'s likelihood-ratio bound at each point ``j`` on a cumulative
    incidence (``on="cif"``: ``value_at(m, j)`` is it, searched on its
    logit) or on ``sf``, ``ff`` or ``Hf`` (``value_at(m, j)`` is the
    cumulative hazard, searched on its log; each is a monotone function
    of it), over ``region``. ``est`` is the estimate of the value at each
    point. Where it is at an end of its scale (0, or 1 on a cumulative
    incidence and ``inf`` on a cumulative hazard) there is nothing to
    search from and both bounds are the estimate: no failure is possible
    yet, or one is certain. The incidence that a cause levels off at,
    ``cif(inf)``, is no such end: it is as uncertain as any other (#2167).
    A bound that is the estimate where other parameters give another value
    (:func:`moves`) is warned of."""
    # The side on the searched scale each asked side comes from: the
    # survival falls as the cumulative hazard rises.
    rebuild = model.with_params
    side = bound
    if on == "sf" and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]
    width = 2 if side == "two-sided" else 1
    out = np.repeat(est[:, None], width, axis=1)
    top = 1.0 if on == "cif" else np.inf
    # (one side at one half is the estimate)
    level = bound != "two-sided" and alpha_ci == 0.5
    still = 0
    for j in range(est.size):
        if np.isnan(est[j]):
            continue

        def value(m: Any, j: int = j) -> float:
            return float(value_at(m, j))

        def scaled(v: float) -> float:
            if on == "cif":
                return float(np.log(v) - np.log1p(-v))
            return float(np.log(v))

        def psi(m: Any) -> float:
            return scaled(value(m))

        def probability(m: Any) -> float:
            v = value(m)
            return v if on == "cif" else float(-np.expm1(-v))

        if 0 < est[j] < top:
            # (a warning names the side asked for on sf)
            with bound_as_asked(bound):
                found = profile(rebuild, region, psi, alpha_ci, side)
            out[j] = expit(found) if on == "cif" else np.exp(found)
            # (on the searched scale: near 1 an end can be next to the
            # estimate, and far from it as a share of what is left)
            at = scaled(est[j])
            stayed = not level and np.any(np.isclose(found, at, 1e-9, 1e-9))
            still += bool(stayed) and moves(rebuild, region, psi, at, 1e-6)
        elif not level:
            end = est[j] if on == "cif" else float(-np.expm1(-est[j]))
            still += share_missed(
                rebuild, region, probability, end, alpha_ci, bound
            )
    if still:
        warn_not_searched(
            model, f" at {still} of the {est.size} points" * (est.size > 1)
        )
    if on == "sf":
        out = np.exp(-(out[:, ::-1] if side == "two-sided" else out))
    elif on == "ff":
        out = -np.expm1(-out)
    return out if bound == "two-sided" else out[:, 0]


def _missed(est: float) -> float:
    """How far other parameters must move a probability estimated at 0 or 1
    for a bound given as that estimate to be warned of: 0.1% of a 1, and
    next to nothing beside a 0."""
    return 1e-3 if est >= 1 else 1e-9


def moves(
    rebuild: Any, region: Any, of: Any, est: float, by: float, far: float = 1.0
) -> bool:
    """Whether ``of(m)`` of a model ``m`` is more than ``by`` from ``est``,
    its value at the estimates, ``far`` standard errors away in some
    parameter that ``region`` leaves free. It is not where it is known, as an
    incidence at time 0 is."""
    theta = np.asarray(region.params, dtype=float)
    cov = region.hess_inv
    for i in region._free():
        sd = np.nan if cov is None else np.sqrt(np.asarray(cov)[i, i])
        if not (np.isfinite(sd) and sd > 0):
            sd = 0.05 * (abs(theta[i]) or 1.0)  # (no covariance)
        for step in (-far * sd, far * sd):
            at = theta.copy()
            at[i] += step
            low, high = region._bounds[i]
            if (low is not None and at[i] <= low) or (
                high is not None and at[i] >= high
            ):
                at[i] = theta[i] - step / 2
            with np.errstate(all="ignore"), ignoring_warnings():
                v = float(of(rebuild(at)))
            if abs(v - est) > by:
                return True
    return False


def share_missed(
    rebuild: Any,
    region: Any,
    of: Any,
    est: float,
    alpha_ci: float,
    bound: str,
) -> bool:
    """Whether a probability ``of(m)`` estimated at 0 or 1, ``est``, and so
    not searched for its bounds, is one that the data do not fix
    (:func:`moves`), as many standard errors away as the bound is."""
    far = float(np.sqrt(critical_value(*signed_side(alpha_ci, bound))))
    return moves(rebuild, region, of, est, _missed(est), far)


def sure_by_ff(
    est: npt.NDArray, bound: str, cif: Any, ff: Any
) -> npt.NDArray | None:
    """With one cause its incidence is the all-cause ``ff``, whose bounds
    are searched on the cumulative hazard. An incidence ``est`` that is 1 to
    rounding has none to search from on its own scale, and takes them:
    ``cif(k)`` and ``ff(k)`` give the bounds at the points ``k``; ``None``
    where no point is so."""
    sure = est >= 1
    if not sure.any():
        return None
    out = np.empty(est.shape + ((2,) if bound == "two-sided" else ()))
    for points, bounds in ((sure, ff), (~sure, cif)):
        if points.any():
            out[points] = bounds(points)
    return out


def warn_not_searched(model: Any, where: str = "") -> None:
    """Warn that a likelihood-ratio bound of ``model`` is the estimate
    itself though the data do not fix it, naming a bound that the model
    has; ``where`` says at how many points."""
    use = "Refit the model to its data and use method='bootstrap'"
    if getattr(model, "_fit_rows", None) is not None:
        use = "Use method='bootstrap'"
    else:
        try:
            model.covariance()
            use = "Use method='wald'"
        except ValueError:
            pass
    warnings.warn(
        f"The likelihood-ratio bound is the estimate itself{where}, though "
        "other parameters give another value: the search could not leave "
        f"the estimate, so the bound is too narrow. {use}.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def joint_region(
    names: list, estimates: npt.NDArray, parts: list, cov: Any
) -> LikelihoodRegion:
    """The joint ``LikelihoodRegion`` over every cause's (or transition's)
    parameters at once, in the order of ``names``, of a likelihood that
    factorises: its negative log-likelihood is the sum of the parts',
    ``parts`` one ``(neg_ll, size, bounds, held)`` a cause, its negative
    log-likelihood a function of its own ``size`` parameters, ``held``
    their positions held fixed. A function profiled over it (a
    cumulative incidence, an occupation probability) depends on every
    cause's parameters, so the profile is over all of them jointly."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    starts = np.cumsum([0] + [p[1] for p in parts])
    held = {int(a) + j for a, p in zip(starts, parts) for j in p[3]}
    bounds = [b for p in parts for b in p[2]]

    def nll(theta: npt.NDArray) -> float:
        return float(
            sum(p[0](theta[a : a + p[1]]) for a, p in zip(starts[:-1], parts))
        )

    return LikelihoodRegion(nll, estimates, names, bounds, held, cov)
