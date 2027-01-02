"""The likelihood-ratio and bootstrap bounds of a fitted
:class:`~surpyval.MixtureModel` (``method="lr"``, ``"bootstrap"`` and
``"bca"`` on ``cb``, ``param_cb`` and ``quantile_cb``), and every bound on
its conditional survival and mean (``cs_cb``, ``mean_cb``).

**Likelihood ratio.** The profile-likelihood bound at level ``alpha_ci``
on a quantity ``psi`` of the parameters is
``{psi : 2[l(theta_hat) - sup{l(theta) : psi(theta) = psi}] <= c}``,
``c`` the chi-squared critical value with one degree of freedom (Cox &
Hinkley 1974, section 9.3; Meeker & Escobar 1998, section 8.3 and
Appendix B; Pawitan 2001, section 3.4), found by the one front door,
:func:`surpyval._likelihood_ratio.profile.profile_bounds`, over the
mixture's likelihood in the coordinates: each component's parameters,
then the ``m - 1`` log-ratios ``log(w_j / w_{m-1})`` of the weights
(free on the line, so the weights stay on the simplex). A component's
parameter is the profile walked out from the estimate to its first
crossing of ``c``; a weight, the survival function and its kin, and a
quantile are functions of the parameters, each the extreme of the
function over the region ``{deviance <= c}`` (Meeker & Escobar 1998,
section 8.3.2). A weight is bounded on its logit, ``sf``, ``ff`` and
``Hf`` on ``log Hf``, ``hf`` and ``df`` on their logs and a quantile on
its log above the support's start, each mapped back.

The likelihood is invariant to relabelling the components, so a
component's profile may reach the estimate of another component's
parameter before it reaches ``c``: the data then do not tell the two
components apart at that level, and the interval is what the profile
gives (McLachlan & Peel 2000, section 1.14 and 2.16).

**Bootstrap.** The case bootstrap (Efron 1981; Efron & Tibshirani 1993,
ch. 13; Davison & Hinkley 1997, section 3.5) through
``surpyval._bootstrap``: the units drawn with replacement, each with its
time or interval, censoring and truncation, and the mixture refitted to
each resample as it was fitted (``fit`` with its ``em``). The percentile
interval (``"bootstrap"``) and the BCa interval (``"bca"``, its
acceleration from the jackknife on the units) are read from the refits.

A refit's components carry labels of their own, unrelated to the fit's
(label switching), so before a refit's parameters or weights are read
its components are put in the order of the fit's: the permutation that
makes them closest, in the sum over components of the squared distance
between the refit's and the fit's component on the scale the fit
searches (the log of a positive parameter, the logit between two
bounds; and the log weight), found as an assignment problem (McLachlan
& Peel 2000, section 2.16, on the bootstrap of a mixture). The
mixture's ``sf``, its kin and its quantiles do not depend on the labels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logsumexp

from surpyval._bootstrap import Resample, Resampling
from surpyval._function_bounds import (
    FROM_HAZARD,
    Scale,
    Source,
    function_bounds,
    life_scale,
    over_refits,
    past_a_mean,
)
from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.utils.no_maximum import estimates_only, quiet_maximum_warnings
from surpyval.utils.surpyval_data import SurpyvalData

from . import _mixture_optima

if TYPE_CHECKING:
    from .mixture_model import MixtureModel


def _check(model: MixtureModel, kind: str) -> None:
    """Refuse a mixture with nothing to bound from: no data, or no
    finite maximum."""
    if model.params is None or model.data is None:
        raise ValueError(
            f"A {kind} bound needs a mixture fitted to data, and this one "
            "has none (unfitted, built with from_params, or restored with "
            "from_dict): fit it to the data (MixtureModel.fit) to bound it."
        )
    if model.maximum == "no finite maximum":
        raise ValueError(
            f"{kind.capitalize()} bounds need a finite maximum of the "
            "likelihood, and this mixture has none (a component collapsed "
            "onto a point mass, where the likelihood grows without "
            "bound): fit fewer components (a smaller m), or a single "
            "distribution."
        )


# -- likelihood ratio -----------------------------------------------------


def _split(model: MixtureModel, theta: npt.NDArray) -> tuple:
    """The weights and the ``(m, k)`` parameters at the region's
    coordinates ``theta``."""
    m, k = model.m, model.dist.k
    logits = np.r_[theta[m * k :], 0.0]
    w = np.exp(logits - logsumexp(logits))
    return w, np.reshape(theta[: m * k], (m, k))


def _point(model: MixtureModel) -> npt.NDArray:
    """The coordinates of the region (:func:`_split`) of a mixture's own
    parameters and weights."""
    with np.errstate(divide="ignore"):
        logits = np.log(model.w[:-1]) - np.log(model.w[-1])
    return np.r_[np.ravel(model.params), logits].astype(float)


def _covariance(model: MixtureModel) -> npt.NDArray:
    """The covariance in those coordinates: that of the fit's own, carried
    over by the delta method. Refused where the fit has none."""
    from autograd import jacobian
    from autograd import numpy as anp

    def ours(u: Any) -> Any:
        _, params = model._unpack(u)
        return anp.concatenate([anp.ravel(params), u[: model.m - 1]])

    packed = model._pack(model.w, model.params)
    jac = np.asarray(jacobian(ours)(packed), dtype=float)
    return jac @ model._theta_covariance() @ jac.T


def _region(model: MixtureModel) -> Any:
    """The likelihood-ratio searches over the mixture's likelihood
    (``LikelihoodRegion``), kept while its parameters are as they are."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    m = model.m
    theta = _point(model)
    point = theta.tobytes()
    kept = model.__dict__.get("_lr_search")
    if kept is not None and kept.point == point:
        return kept
    names = [
        f"{name}_{i}" for i in range(m) for name in model.dist.parameter_names
    ] + [f"log_w_{j}" for j in range(m - 1)]
    # (the scale the searches start from)
    try:
        cov = _covariance(model)
    except (ValueError, np.linalg.LinAlgError):
        cov = None

    def neg_ll(th: npt.NDArray) -> float:
        w, params = _split(model, th)
        return float(model.neg_ll_of(w, params))

    search = LikelihoodRegion(
        neg_ll,
        theta,
        names,
        list(model.dist.bounds) * m + [(None, None)] * (m - 1),
        set(),
        cov,
        point,
    )
    model.__dict__["_lr_search"] = search
    return search


def _lr_function(
    model: MixtureModel,
    psi: Any,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``profile_bounds`` of the function ``psi(w, params)``: ``[lower,
    upper]``, or the one side; the estimate where ``psi`` is not finite
    there (no spread to bound)."""
    region = _region(model)
    with np.errstate(all="ignore"):
        at = float(psi(*_split(model, region.params)))
    if not np.isfinite(at):
        return np.full(2 if bound == "two-sided" else 1, at)
    return profile_bounds(
        region, lambda th: psi(*_split(model, th)), alpha_ci, bound
    )


def lr_param_cb(
    model: MixtureModel, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``param_cb(method="lr")``: a component's parameter by its profile;
    a weight by the extreme of its logit over the region."""
    _check(model, "likelihood-ratio")
    names = model.covariance_names
    idx = names.index(name)
    n_params = model.m * model.dist.k
    if idx < n_params:
        return profile_bounds(_region(model), name, alpha_ci, bound)
    j = idx - n_params

    def logit_w(w: npt.NDArray, params: npt.NDArray) -> float:
        return float(np.log(w[j]) - np.log1p(-w[j]))

    return expit(_lr_function(model, logit_w, alpha_ci, bound))


def _log_mixture(model: MixtureModel, fn: str, x: float) -> Any:
    """``log`` of the mixture's ``fn`` (``"sf"`` or ``"df"``) at ``x``,
    as a function of ``(w, params)``."""
    log_fn = getattr(model.dist, "log_" + fn)

    def value(w: npt.NDArray, params: npt.NDArray) -> float:
        with np.errstate(divide="ignore"):
            terms = [
                np.log(w[i]) + float(log_fn(x, *params[i]))
                for i in range(model.m)
            ]
        return float(logsumexp(terms))

    return value


def _log_target(model: MixtureModel, on: str, x: float) -> Any:
    """The function ``lr_cb`` bounds at ``x``, of ``(w, params)``:
    ``log Hf`` for ``sf``, ``ff`` and ``Hf``; ``log hf``; ``log df``."""
    log_sf = _log_mixture(model, "sf", x)
    log_df = _log_mixture(model, "df", x)

    def psi(w: npt.NDArray, params: npt.NDArray) -> float:
        if on == "df":
            return log_df(w, params)
        if on == "hf":
            return log_df(w, params) - log_sf(w, params)
        return float(np.log(-log_sf(w, params)))

    return psi


def lr_cb(
    model: MixtureModel,
    t: npt.NDArray,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``cb(method="lr")`` at each of the times ``t``: ``sf``, ``ff``
    and ``Hf`` from one bound on ``log Hf``; ``hf`` and ``df`` on their
    logs."""
    _check(model, "likelihood-ratio")
    # sf falls as Hf rises: its lower bound is Hf's upper
    side = bound
    if on == "sf" and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]
    rows = []
    for x in t:
        if np.isnan(x):
            rows.append(np.full(2 if bound == "two-sided" else 1, np.nan))
            continue
        psi = _log_target(model, on, float(x))
        # (a warning names the side asked for on sf)
        with bound_as_asked(bound):
            rows.append(_lr_function(model, psi, alpha_ci, side))
    cb = np.exp(np.array(rows, dtype=float))
    if on == "sf":
        cb = np.exp(-cb[:, ::-1])
    elif on == "ff":
        cb = -np.expm1(-cb)
    return cb if bound == "two-sided" else cb[:, 0]


def lr_quantile_cb(
    model: MixtureModel, p: npt.NDArray, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``quantile_cb(method="lr")``: each quantile bounded on its log
    above the support's start (itself, for a support on the whole
    line)."""
    _check(model, "likelihood-ratio")
    lower = float(model.dist.support[0])
    shift = np.isfinite(lower)
    cls = type(model)
    rows = []
    for prob in p:

        def psi(w: Any, params: Any, prob: float = float(prob)) -> float:
            q = float(cls.from_params(model.dist, params, w).qf(prob))
            return float(np.log(q - lower)) if shift else q

        rows.append(_lr_function(model, psi, alpha_ci, bound))
    cb = np.array(rows, dtype=float)
    if shift:
        cb = lower + np.exp(cb)
    return cb if bound == "two-sided" else cb[:, 0]


# -- any function of the mixture ------------------------------------------


def _bounds_of(
    model: MixtureModel,
    value: Any,
    size: int,
    scale: Scale,
    how: tuple,
    names: list[str],
    past: Any = None,
) -> npt.NDArray:
    """The ``method`` bounds of ``size`` values, ``value(mixture, at)``
    (:func:`~surpyval._function_bounds.function_bounds`, whose ``past`` is
    given in the same form)."""
    method, alpha_ci, bound, n_boot, random_state = how
    if method != "wald":
        kind = "likelihood-ratio" if method == "lr" else "bootstrap"
        _check(model, kind)

    def read(of: Any) -> Any:
        def values(what: Any, at: npt.NDArray) -> npt.NDArray:
            # (coordinates, or a refit)
            mixture = what
            if isinstance(what, np.ndarray):
                w, params = _split(model, what)
                mixture = type(model).from_params(model.dist, params, w)
            return np.asarray(of(mixture, at), dtype=float)

        return values

    return function_bounds(
        Source(
            _point(model),
            lambda: _covariance(model),
            lambda: _region(model),
            over_refits(lambda: refit_bounds(model), lambda refit: refit),
        ),
        read(value),
        size,
        scale,
        method,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        names,
        None if past is None else read(past),
    )


def cs_cb(
    model: MixtureModel,
    more: npt.NDArray,
    age: npt.NDArray,
    on: str,
    *how: Any,
) -> npt.NDArray:
    """``cs_cb``: the bounds of the cumulative hazard between ``age`` and
    ``age + more``, mapped to ``on``."""

    def value(mixture: Any, at: npt.NDArray) -> npt.NDArray:
        ends = np.concatenate([age[at] + more[at], age[at]])
        H = np.asarray(mixture.Hf(ends), dtype=float).reshape(2, -1)
        return H[0] - H[1]

    names = [f"time {v:g} from {a:g}" for v, a in zip(more, age)]
    return _bounds_of(
        model, value, more.size, FROM_HAZARD[on], how, names=names
    )


def mean_cb(model: MixtureModel, *how: Any) -> npt.NDArray:
    """``mean_cb``: on the log of the mean, or on a scale that an infinite
    mean (a component with too heavy a tail) is an ordinary point of."""

    def value(mixture: Any, at: npt.NDArray) -> npt.NDArray:
        return np.array([float(mixture.mean())])

    def past(mixture: Any, at: npt.NDArray) -> npt.NDArray:
        return np.array([past_a_mean(mixture.Hf)])

    start = float(model.dist.support[0])
    typical = float(model.qf(0.5))
    scale = life_scale(how[0], start, typical)
    return _bounds_of(
        model, value, 1, scale, how, names=["the mean"], past=past
    )


# -- bootstrap ------------------------------------------------------------


def _coords(model: MixtureModel, w: Any, params: Any) -> npt.NDArray:
    """Each component's coordinates on the scale the fit searches, one
    row each: its parameters (the log of a positive one, the logit
    between two bounds) and its log weight."""
    m = model.m
    with np.errstate(divide="ignore"):
        packed = model._pack(w, params)[m - 1 :].reshape(m, -1)
        return np.column_stack([packed, np.log(np.asarray(w, dtype=float))])


def align(model: MixtureModel, refit: MixtureModel) -> MixtureModel:
    """``refit`` with its components put in the order of ``model``'s:
    the permutation closest to them (see the module docstring)."""
    fit = _coords(model, model.w, model.params)
    own = _coords(model, refit.w, refit.params)
    with np.errstate(all="ignore"):
        cost = np.sum((fit[:, None, :] - own[None, :, :]) ** 2, axis=2)
    # A component with an infinite coordinate (a weight of 0) is the
    # farthest from every other, not unplaceable.
    cost = np.nan_to_num(cost, nan=1e300 / model.m, posinf=1e300 / model.m)
    _, order = linear_sum_assignment(cost)
    out = type(model).from_params(
        model.dist, refit.params[order], refit.w[order]
    )
    out.maximum = refit.maximum
    return out


def _resampling(model: MixtureModel) -> Resampling:
    data = model.data
    em = model._em_method

    def refit(resample: Resample) -> MixtureModel:
        keep = resample.counts > 0
        sample = SurpyvalData(
            x=data.x[keep],
            c=data.c[keep],
            n=resample.counts[keep],
            t=data.t[keep],
        )
        with quiet_maximum_warnings(), estimates_only():
            if model._solved:
                # (the peak of the fit's own, and not that of EM)
                near = _mixture_optima.refitted(model, sample)
                if near is not None:
                    return near
            fit = type(model)(dist=model.dist, m=model.m)
            fit.fit(x=sample.x, c=sample.c, n=sample.n, t=sample.t, em=em)
        return fit

    return Resampling(data.n, refit)


def refit_bounds(model: MixtureModel) -> RefitBounds:
    """The case bootstrap of ``model``, kept while its parameters are as
    they are; each refit aligned to the fit (:func:`align`)."""
    point = model._estimates()
    kept = model.__dict__.get("_refit_bounds")
    if kept is not None and kept.point == point.tobytes():
        return kept
    out = RefitBounds(
        lambda: _resampling(model),
        point,
        lambda f: align(model, f),
        alternative="method='lr'",
    )
    model.__dict__["_refit_bounds"] = out
    return out


def _warn(
    model: MixtureModel, boot: RefitBounds, n_boot: Any, seed: Any
) -> Any:
    fits = boot.refits(n_boot, seed)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='lr', which needs no refits"
    )
    return fits


def boot_param_cb(
    model: MixtureModel,
    name: str,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``param_cb(method=kind)``: the refits' (aligned) parameter or
    weight ``name``."""
    _check(model, "bootstrap")
    idx = model.covariance_names.index(name)
    boot = refit_bounds(model)
    fits = _warn(model, boot, n_boot, random_state)
    est = np.array([model._estimates()[idx]])
    cb = boot.interval(
        kind,
        lambda f: [f._estimates()[idx]],
        est,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
    )
    return np.atleast_1d(cb[0])


def boot_cb(
    model: MixtureModel,
    t: npt.NDArray,
    on: str,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``cb(method=kind)``: the refits' ``on`` at each ``t``; ``sf``,
    ``ff`` and ``Hf`` from one interval on ``Hf``."""
    _check(model, "bootstrap")
    boot = refit_bounds(model)
    fits = _warn(model, boot, n_boot, random_state)
    fn = "Hf" if on in ("sf", "ff") else on
    side = bound
    if on == "sf" and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]

    def value(f: MixtureModel) -> Any:
        return getattr(f, fn)(t)

    cb = boot.interval(
        kind, value, value(model), alpha_ci, side, n_boot, random_state, fits
    )
    with np.errstate(over="ignore"):
        if on == "sf":
            return np.exp(-(cb[..., ::-1] if bound == "two-sided" else cb))
        if on == "ff":
            return -np.expm1(-cb)
    return cb


def boot_quantile_cb(
    model: MixtureModel,
    p: npt.NDArray,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``quantile_cb(method=kind)``: the refits' quantiles ``qf(p)``."""
    _check(model, "bootstrap")
    boot = refit_bounds(model)
    fits = _warn(model, boot, n_boot, random_state)

    def value(f: MixtureModel) -> Any:
        return f.qf(p)

    return boot.interval(
        kind, value, value(model), alpha_ci, bound, n_boot, random_state, fits
    )
