"""Starting values for the joint fit (#891), and the two-stage fit
(``fit(..., how="two-stage")``), which is those values: the marker's path
fitted to each item alone, the spread of those fits, then the survival
part with each item's path plugged in.

1. **Per-item paths.** The path model's own ``fit(ages, readings)`` on
   each item with readings at as many ages as the path has parameters
   (the others are left out of this step). The readings' noise is the
   pooled residual variance of those fits. A reading known as a range has a
   number in its place in this step and the next (:func:`completed`).
2. **The population.** The fitted parameters regressed on the
   (centred) covariates give the means and the covariates' shifts; the
   spread of the varying ones about that, less their sampling variance
   (``sigma^2 (J'J)^-1``), is a moment estimate of ``D``.
3. **Survival plug-in.** Each item's most likely path given its readings
   and that population, as a known time-varying covariate of a Weibull
   proportional hazards fit (an accelerated one, for the accelerated
   survival part), gives the survival part.

This two-stage estimate is biased (a predicted path is not the true one,
and the readings stop when an item fails): the joint fit only starts from
it. Asked for as a fit of its own, its survival part's covariance is the
plug-in likelihood's (:func:`survival_stage`), which treats each item's
predicted path as known and so understates the uncertainty.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd import hessian, value_and_grad
from scipy.linalg import block_diag
from scipy.optimize import minimize

from surpyval.utils.linalg import finite_lstsq, finite_pinv, psd_floor
from surpyval.utils.reading import limits
from surpyval.utils.warnings import ignoring_warnings

from ._likelihood import (
    JointArrays,
    Layout,
    Model,
    PathFunction,
    _path_params,
    lifetime_functions,
    modes,
    path_jacobian,
)


def per_item_fits(
    path_model: Any, ages: list, values: list
) -> tuple[list, npt.NDArray, list, float]:
    """``(items, fits, jacobians, sigma2)``: the items whose readings the
    path could be fitted to alone, their fitted parameters ``(n, P)``,
    the path's Jacobian at each, and the pooled residual variance."""
    P = len(path_model.parameter_names)
    items, fits, jacs = [], [], []
    rss, dof = 0.0, 0
    for i, (t, y) in enumerate(zip(ages, values)):
        if len(np.unique(t)) < P:
            continue
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                theta = np.asarray(path_model.fit(t, y), dtype=float)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        with np.errstate(all="ignore"):
            r = y - np.asarray(path_model.path(t, *theta), dtype=float)
        if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(r))):
            continue
        items.append(i)
        fits.append(theta)
        jacs.append(path_jacobian(path_model, t, np.tile(theta, (len(t), 1))))
        rss += float(r @ r)
        dof += len(t) - P
    all_values = np.concatenate([v for v in values if len(v)])
    if dof > 0 and rss > 0:
        sigma2 = rss / dof
    else:
        sigma2 = 1e-2 * max(float(np.var(all_values)), 1e-12)
    return items, np.array(fits).reshape(-1, P), jacs, sigma2


def read_enough(path_model: Any, ages: list) -> int:
    """How many items have readings at as many ``ages`` as the path has
    parameters."""
    P = len(path_model.parameter_names)
    return sum(1 for a in ages if len(np.unique(a)) >= P)


def known(
    path_model: Any, varying: int, ages: list, values: list
) -> tuple[list, list]:
    """The items' readings whose value is known, ``(ages, values)``: those not
    known as a range (:func:`~surpyval.utils.reading.as_array`). Where they
    are too few to see how the paths differ in their ``varying`` parameters,
    a range closed on both sides counts too, at its middle: every reading of
    an instrument that rounds is one."""
    if all(v.ndim == 1 for v in values):
        return ages, values
    ends = [limits(v) for v in values]
    found: tuple = ([], [])
    for closed in (False, True):
        with np.errstate(invalid="ignore"):
            middle = [(low + high) / 2 for low, high in ends]
            at = [
                np.isfinite(m) & (closed | (low == high))
                for m, (low, high) in zip(middle, ends)
            ]
        found = (
            [a[on] for a, on in zip(ages, at)],
            [m[on] for m, on in zip(middle, at)],
        )
        if read_enough(path_model, found[0]) >= varying + 2:
            break
    return found


def completed(path_model: Any, varying: int, ages: list, values: list) -> list:
    """The items' readings with a number for each known as a range, to start a
    search from: the nearest one in the range to the path through the item's
    own readings with a value (:func:`known`), or, with too few of them,
    through every item's."""
    if all(v.ndim == 1 for v in values):
        return values
    t, y = known(path_model, varying, ages, values)
    items, fits, _, _ = per_item_fits(path_model, t, y)
    try:
        with ignoring_warnings(), np.errstate(all="ignore"):
            typical = path_model.fit(np.concatenate(t), np.concatenate(y))
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        typical = np.median(fits, axis=0)
    own = dict(zip(items, fits))
    out = []
    for i, (a, v) in enumerate(zip(ages, values)):
        low, high = limits(v)
        with np.errstate(all="ignore"):
            m = np.asarray(path_model.path(a, *own.get(i, typical)), float)
        nearest = np.clip(m, low, high)
        # (a path that is not a number there: an end of the range)
        end = np.where(np.isfinite(high), high, low)
        out.append(np.where(np.isfinite(nearest), nearest, end))
    return out


def pooled_spline_fits(
    path_model: Any, varying: list, ages: list, values: list
) -> tuple[list, npt.NDArray, list, float]:
    """:func:`per_item_fits` for a spline path whose bends are common to
    the items: one least squares fit of every item's readings together,
    the common parameters shared and each item's varying ones its own.

    Each item fitted alone sees only the bends its readings reach: one
    that fails before a knot has no reading of the bend after it, and
    the bend before it is then fitted to a few readings and is wild. The
    mean of such fits started ``SplinePath.natural(df=3)`` on a fleet
    whose readings stop at failure far from the readings' curve, and the
    search stalled there. Pooled, each common bend is told by every
    reading past its knot. The path is linear in its parameters, so the
    common ones are the least squares solution with each item's varying
    ones profiled out (``y_i - X_i v_i`` projected off ``X_i``'s varying
    columns), and each item's varying ones are its own fit given them.
    Items with fewer distinct reading ages than varying parameters are
    left out, as :func:`per_item_fits` leaves out items with fewer than
    the path's parameters."""
    P = len(path_model.parameter_names)
    V = list(varying)
    C = [j for j in range(P) if j not in V]
    kept, designs = [], []
    for i, (t, y) in enumerate(zip(ages, values)):
        t = np.asarray(t, dtype=float)
        if len(np.unique(t)) < len(V):
            continue
        kept.append(i)
        designs.append((path_model.basis(t), np.asarray(y, dtype=float)))
    if not kept:
        return per_item_fits(path_model, ages, values)
    lhs = np.zeros((len(C), len(C)))
    rhs = np.zeros(len(C))
    for X, y in designs:
        A, B = X[:, V], X[:, C]
        # the residual maker of the item's varying columns
        M = np.eye(len(y)) - A @ finite_pinv(A)
        lhs += B.T @ M @ B
        rhs += B.T @ M @ y
    common = finite_lstsq(lhs, rhs, rcond=None)[0]
    fits, jacs = [], []
    rss, n_read = 0.0, 0
    for X, y in designs:
        A, B = X[:, V], X[:, C]
        own = finite_lstsq(A, y - B @ common, rcond=None)[0]
        theta = np.zeros(P)
        theta[V], theta[C] = own, common
        r = y - X @ theta
        rss += float(r @ r)
        n_read += len(y)
        fits.append(theta)
        jacs.append(X)
    dof = n_read - len(kept) * len(V) - len(C)
    if dof > 0 and rss > 0:
        sigma2 = rss / dof
    else:
        all_values = np.concatenate([v for v in values if len(v)])
        sigma2 = 1e-2 * max(float(np.var(all_values)), 1e-12)
    return kept, np.array(fits).reshape(-1, P), jacs, sigma2


def marker_start(
    model: Model,
    ages: list,
    values: list,
    Z: npt.NDArray,
    w: npt.NDArray,
) -> dict:
    """The marker part of the start: ``mu``, ``Delta``, ``L`` (the
    Cholesky factor of ``D``, 0 between the layout's blocks) and
    ``sigma``."""
    layout = model.layout
    path_model = model.path.model
    if getattr(path_model, "name", None) == "Spline" and len(
        layout.varying
    ) < len(path_model.parameter_names):
        items, fits, jacs, sigma2 = pooled_spline_fits(
            path_model, list(layout.varying), ages, values
        )
    else:
        items, fits, jacs, sigma2 = per_item_fits(path_model, ages, values)
    p = Z.shape[1]
    weights = np.sqrt(w[items])
    # each path parameter regressed on the covariates that shift it
    mu = np.zeros(layout.P)
    Delta = np.zeros((layout.P, p))
    fitted = np.zeros_like(fits)
    for j in range(layout.P):
        cols = np.flatnonzero(layout.shifts[j])
        X = np.column_stack([np.ones(len(items)), Z[items][:, cols]])
        coef, *_ = finite_lstsq(
            X * weights[:, None], fits[:, j] * weights, rcond=None
        )
        mu[j] = coef[0]
        Delta[j, cols] = coef[1:]
        fitted[:, j] = X @ coef
    V = list(layout.varying)
    resid = (fits - fitted)[:, V]
    spread = np.atleast_2d(np.cov(resid.T, aweights=w[items]))
    sampling = []
    for J in jacs:
        info = J[:, V].T @ J[:, V]
        try:
            sampling.append(sigma2 * np.linalg.inv(info))
        except np.linalg.LinAlgError:
            continue
    D = spread - (np.mean(sampling, axis=0) if sampling else 0.0)
    # floored on the scale of each parameter's spread (their units differ:
    # a level and a rate a day), so that no variance is lost to another's
    size = np.sqrt(np.maximum(np.diag(spread), 1e-300))
    D = psd_floor(np.atleast_2d(D) / np.outer(size, size), 1e-2, 1e-2)
    D = D * np.outer(size, size)
    # uncorrelated between the blocks of the random effects (a principal
    # block of a positive definite matrix is positive definite)
    D = np.where(layout.correlated, D, 0.0)
    return {
        "mu": mu,
        "Delta": Delta,
        "L": np.linalg.cholesky(D),
        "sigma": np.sqrt(sigma2),
    }


#: The most rounds of :func:`settled_marker_start`, and the relative
#: change of every spread and of the noise below which it stops.
_SETTLE_ROUNDS = 50
_SETTLE_TOL = 1e-3


def settled_marker_start(
    model: Model,
    arrays: JointArrays,
    ages: list,
    values: list,
) -> dict:
    """A start for the marker part that does not rest on the mean and
    covariance of the items' own fits, which a few wild ones spoil (a
    path of many parameters fitted to an item with barely as many
    readings): their median and their median absolute deviation (as a
    standard deviation, uncorrelated), then rounds of the marker's own
    mixed model, with no lifetimes, by expectation-maximisation: each
    item's most likely varying parameters given its readings and the
    current population (:func:`modes`) with their covariance there, from
    which the means and the covariates' shifts of the varying parameters
    (least squares), their spread and the noise are taken again. A
    common parameter stays at its median."""
    path_model = model.path.model
    # The marker's part alone: no effect of it on a hazard, nor failure modes
    path = PathFunction(path_model, ())
    layout = replace(
        model.layout,
        links=(),
        n_causes=1,
        survival="PH",
        shared_beta=False,
        shared_hazard=None,
        shared_links=None,
    )
    _, fits, _, sigma2 = per_item_fits(path_model, ages, values)
    V = list(layout.varying)
    w = arrays.w
    Z = arrays.Z
    mu = np.median(fits, axis=0)
    mad = 1.4826 * np.median(np.abs(fits - mu), axis=0)
    size = np.where(mad > 0, mad, np.maximum(np.abs(mu), 1.0) * 1e-2)[V]
    theta = {
        "mu": mu,
        "Delta": np.zeros((layout.P, layout.p)),
        "L": np.diag(size),
        "sigma": float(np.sqrt(sigma2)),
        "log_alpha": 0.0,
        "beta": 1.0,
        "gamma": np.zeros(layout.p),
        "zeta": np.zeros(layout.n_links),
    }
    zero = np.zeros(len(w))
    total = float(np.sum(w))
    n_read = float(np.sum(w * arrays.n_read))
    for _ in range(_SETTLE_ROUNDS):
        try:
            with np.errstate(all="ignore"):
                b, root = modes(theta, layout, path, arrays, zero, zero, 0.0)
        except np.linalg.LinAlgError:
            break
        cov = np.einsum("nij,nkj->nik", root, root)
        new_mu = np.array(theta["mu"], dtype=float)
        new_Delta = np.array(theta["Delta"], dtype=float)
        fitted = np.zeros_like(b)
        for k, j in enumerate(V):
            cols = np.flatnonzero(layout.shifts[j])
            X = np.column_stack([np.ones(len(w)), Z[:, cols]])
            root_w = np.sqrt(w)
            coef, *_ = finite_lstsq(
                X * root_w[:, None], b[:, k] * root_w, rcond=None
            )
            new_mu[j] = coef[0]
            new_Delta[j, cols] = coef[1:]
            fitted[:, k] = X @ coef
        resid = b - fitted
        D = (
            np.einsum("n,ni,nj->ij", w, resid, resid)
            + np.einsum("n,nij->ij", w, cov)
        ) / total
        params = np.asarray(
            _path_params(theta, layout, Z, b[:, None, :]), dtype=float
        )[:, 0, :]
        P_all = np.broadcast_to(
            params[:, None, :], arrays.ages.shape + (layout.P,)
        )
        with np.errstate(all="ignore"):
            m = path_model.path(arrays.ages, *np.moveaxis(P_all, -1, 0))
            J = path_jacobian(path_model, arrays.ages, np.array(P_all))[..., V]
        r = np.where(arrays.mask, arrays.values - m, 0.0)
        J = np.where(arrays.mask[..., None], J, 0.0)
        ss = np.sum(r**2, axis=1) + np.einsum("nri,nij,nrj->n", J, cov, J)
        new_sigma = float(np.sqrt(np.sum(w * ss) / n_read))
        scale = np.sqrt(np.maximum(np.diag(D), 1e-300))
        D = psd_floor(D / np.outer(scale, scale), 1e-2, 1e-2)
        D = np.where(layout.correlated, D * np.outer(scale, scale), 0.0)
        if not (np.all(np.isfinite(D)) and np.isfinite(new_sigma)):
            break
        old = np.sqrt(np.sum(np.asarray(theta["L"]) ** 2, axis=1))
        moved = max(
            float(np.max(np.abs(scale / old - 1.0))),
            abs(new_sigma / theta["sigma"] - 1.0),
        )
        theta.update(
            mu=new_mu,
            Delta=new_Delta,
            L=np.linalg.cholesky(D),
            sigma=new_sigma,
        )
        if moved < _SETTLE_TOL:
            break
    return {key: theta[key] for key in ("mu", "Delta", "L", "sigma")}


#: The gradient of the plug-in likelihood, in standard errors of each
#: parameter, below which stage two of the two-stage fit is taken as at its
#: maximum: a step of at most this many standard errors is left.
_STAGE_TWO_GTOL = 1e-3

#: The most Newton steps from where stage two's search stopped to there.
_STAGE_TWO_STEPS = 5


#: A search for a start that takes the Weibull's ``log alpha`` or ``log beta``
#: as far as this from 0 has run off.
_LARGEST_LOG = 300.0


def each_mode(model: Model, arrays: JointArrays) -> list:
    """``(model, arrays)`` of each failure mode alone: the model of one
    mode, and the items as that mode sees them, a failure by another mode
    an item still running at that age. (Given its path an item's likelihood
    is a product of one factor a mode, each of these, where it failed at a
    known age by a known mode or is still running, and the modes have no
    parameter in common. The start of the joint fit takes it for the other
    kinds of item too: one found failed by another mode as still running
    when last seen working, and one that is in the data because it failed by
    some age as there for a failure by its own mode only. For another mode
    it would be one that is still running, given that it fails: the less
    that mode's hazard the likelier, and its fit ran off to none.)"""
    layout = model.layout
    single = Model(
        replace(
            layout,
            n_causes=1,
            shared_beta=False,
            shared_hazard=None,
            shared_links=None,
        ),
        model.path,
        model.centre,
        model.integration,
    )
    out = []
    for k in range(layout.n_causes):
        mine = arrays.e == k
        other = ~mine & np.isfinite(arrays.U)
        fields = {
            name: getattr(arrays, name) for name in arrays.__dataclass_fields__
        }
        fields["d"] = np.where(mine, arrays.d, 0.0)
        fields["U"] = np.where(other, np.inf, arrays.U)
        fields["Rt"] = np.where(mine, arrays.Rt, np.inf)
        fields["e"] = np.full(len(arrays.w), -1, dtype=int)
        # found failed by another mode before it was ever seen working:
        # nothing about this one
        out.append(
            (
                single,
                JointArrays(**fields).take(~(other & (arrays.T <= 0))),
            )
        )
    return out


def _joined_modes(layout: Any, found: list) -> dict:
    """The parameters ``found`` of each mode's own fit as those of the model
    of every mode, a parameter the modes share at its mean over them."""
    out = dict(found[0])
    out["log_alpha"] = np.array([float(th["log_alpha"]) for th in found])
    log_beta = np.log([float(th["beta"]) for th in found])
    gamma = np.array([np.asarray(th["gamma"], dtype=float) for th in found])
    zeta = np.array([np.asarray(th["zeta"], dtype=float) for th in found])
    if layout.shared_beta:
        log_beta[:] = log_beta.mean()
    gamma[:, layout.shared_hazard] = gamma[:, layout.shared_hazard].mean(
        axis=0
    )
    zeta[:, layout.shared_links] = zeta[:, layout.shared_links].mean(axis=0)
    out["beta"], out["gamma"], out["zeta"] = np.exp(log_beta), gamma, zeta
    return out


def refuse_what_ties_modes(model: Model, arrays: JointArrays) -> None:
    """Refuse a two-stage fit of failure modes whose second stage is not a
    fit of each mode by itself (:func:`each_mode`): an item found failed
    between two ages or before one (the chance of a mode in an interval
    depends on the others' hazards there), one of unknown mode (a sum over
    the modes), one known of only because it failed by some mode, or a
    parameter the modes share."""
    layout = model.layout
    if layout.n_causes == 1:
        return
    found = np.isfinite(arrays.U)
    kinds = (
        (found, "failed in an interval or before an age"),
        (
            (arrays.d > 0) & ~found & (arrays.e < 0),
            "failed of an unknown mode",
        ),
        (np.isfinite(arrays.Rt), "are right truncated (tr)"),
    )
    said = [
        f"{float(np.sum(arrays.w[rows])):g} item(s) {what}"
        for rows, what in kinds
        if rows.any()
    ]
    if (
        layout.shared_beta
        or np.any(layout.shared_hazard)
        or np.any(layout.shared_links)
    ):
        said.append("the modes share a parameter (shared=)")
    if said:
        raise ValueError(
            "The two-stage estimate of failure modes fits each mode by "
            "itself, the other modes' failures as items still running. That "
            "is right only for failures at known ages by known modes, items "
            "still running and modes with nothing in common, and here "
            f"{' and '.join(said)}. Fit the joint likelihood, which takes "
            "them: how='MLE'."
        )


def survival_start(
    model: Model,
    arrays: JointArrays,
    theta: dict,
    plain: bool = False,
    covariates: bool = True,
) -> dict:
    """``theta`` (the marker part filled in) with the survival part --
    the Weibull ``alpha`` and ``beta``, ``gamma`` and the marker's effect
    ``zeta`` -- from the fit with each item's path taken as its most
    likely one given its readings: its lifetime given that path, from
    its entry age. With several causes (competing failure modes), each
    cause's from that fit of its own failures, the other causes'
    censored (an item found failed by another cause as still running
    when last seen working), and a parameter the causes share at its
    mean over them. ``plain``: the lifetimes' own Weibull regression
    instead, with no effect of the marker (:func:`_lifetimes_alone`), nor,
    without ``covariates``, of those."""
    layout = model.layout

    def fitted(model: Model, arrays: JointArrays) -> dict:
        if plain:
            return _lifetimes_alone(model.layout, arrays, theta, covariates)
        return _plug_in_fit(model, arrays, theta)[0]

    if layout.n_causes == 1:
        return fitted(model, arrays)
    found = [fitted(single, own) for single, own in each_mode(model, arrays)]
    return _joined_modes(layout, found)


def survival_stage(
    model: Model, arrays: JointArrays, theta: dict
) -> tuple[dict, npt.NDArray | None, str | None]:
    """Stage two of the two-stage fit: ``(theta, cov, reason)``.
    ``theta`` is :func:`survival_start`'s (the same search, so the
    two-stage fit is exactly where the joint fit starts); ``cov`` the
    covariance of the survival part's internal parameters (``log alpha``,
    ``log beta``, the hazard's coefficients and the effects, in the order
    of :meth:`Layout.pack`), the inverse Hessian of the plug-in
    likelihood, which takes each item's predicted path as known (``None``
    where it is not positive definite); and why the search is not a
    verified maximum of that likelihood (``None`` where it is). With
    several failure modes, each mode's own (:func:`each_mode`), the
    covariance 0 between them."""
    layout = model.layout
    if layout.n_causes > 1:
        each = [
            survival_stage(single, own, theta)
            for single, own in each_mode(model, arrays)
        ]
        covs = [cov for _, cov, _ in each]
        reasons = [
            f"mode {k + 1} of {len(each)}: {reason}"
            for k, (_, _, reason) in enumerate(each)
            if reason is not None
        ]
        return (
            _joined_modes(layout, [out for out, _, _ in each]),
            (
                None
                if any(cov is None for cov in covs)
                else block_diag(*[np.asarray(cov) for cov in covs])
            ),
            "; ".join(reasons) or None,
        )
    out, objective, v, scales, finite = _plug_in_fit(model, arrays, theta)
    if not finite:
        return out, None, "the search did not reach a finite point"
    total = float(np.sum(arrays.w))
    # the effects were searched in units of their spread over the items
    to_u = np.concatenate([np.ones(v.size - scales.size), scales])
    for step in range(_STAGE_TWO_STEPS + 1):
        with ignoring_warnings(), np.errstate(all="ignore"):
            value, grad = value_and_grad(objective)(v)
            H = np.asarray(hessian(objective)(v), dtype=float) * total
        grad = np.asarray(grad, dtype=float) * total
        cov_v, why = _inverse_information(H)
        if cov_v is None:
            return out, None, why
        cov = cov_v * np.outer(to_u, to_u)
        if np.max(np.abs(grad) * np.sqrt(np.diag(cov_v))) < _STAGE_TWO_GTOL:
            return out, cov, None
        # The search stops on the slope a unit of weight, which for a mode
        # few of the items failed by is short of its peak: Newton's steps
        trial = v - cov_v @ grad
        with ignoring_warnings(), np.errstate(all="ignore"):
            better = float(objective(trial)) <= float(value)
        if step == _STAGE_TWO_STEPS or not better:
            break
        v = trial
        k = v.size - 2 - scales.size
        gamma = np.zeros(layout.p)
        gamma[layout.hazard] = v[2 : 2 + k]
        out = dict(out, gamma=gamma, zeta=v[2 + k :] * scales)
        out["log_alpha"], out["beta"] = float(v[0]), float(np.exp(v[1]))
    return out, cov, "the gradient is not zero there"


def _inverse_information(
    H: npt.NDArray,
) -> tuple[npt.NDArray | None, str | None]:
    """The inverse of the Hessian ``H``, judged and inverted in each
    parameter's own scale, or ``None`` and why it has none."""
    H = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H)):
        return None, "the Hessian could not be evaluated there"
    diag = np.diag(H)
    ok = diag > 0
    size = np.where(ok, 1.0 / np.sqrt(np.where(ok, diag, 1.0)), 1.0)
    scaled = H * np.outer(size, size)
    try:
        positive = bool(np.all(np.linalg.eigvalsh(scaled) > 0))
    except np.linalg.LinAlgError:
        positive = False
    if not positive:
        return None, "the Hessian is not positive definite there"
    return np.linalg.inv(scaled) * np.outer(size, size), None


#: The most steps of :func:`_lifetimes_alone`, and what its last one gains
#: in the log-likelihood.
_ALONE_STEPS = 200
_ALONE_TOL = 1e-10


def _lifetimes_alone(
    layout: Layout, arrays: JointArrays, theta: dict, covariates: bool = True
) -> dict:
    """``theta`` with the survival part of the Weibull regression of the
    lifetimes on the hazard's covariates (on none, without ``covariates``),
    with no effect of the marker: the joint likelihood with ``zeta`` at 0 has
    its maximum there.

    ``log H(t) = k (log t - m) + a + g z`` is linear in ``k``, ``a`` and
    ``g``, and the log-likelihood of exact, censored and interval-censored
    lifetimes is concave in them. So Newton's steps go to its maximum from
    anywhere, however large the shape ``k``: they double it at most. (In
    ``log alpha`` and ``log beta`` a search stalls on the way to a shape of
    1,000.)"""
    used = np.asarray(layout.hazard, dtype=bool) & covariates
    X = arrays.Z[:, used]
    interval, late = np.isfinite(arrays.U), np.isfinite(arrays.Rt)
    entered = arrays.L > 0
    last = np.where(interval, arrays.U, arrays.T)
    seen = last > 0
    middle = float(np.average(np.log(last[seen]), weights=arrays.w[seen]))

    def log_age(t: npt.NDArray) -> npt.NDArray:
        # (far below any where there is none)
        some = np.isfinite(t) & (t > 0)
        return np.where(some, np.log(np.where(some, t, 1.0)) - middle, -1e6)

    # each age's row of (k, a, g), whose product with them is log H there
    rows = [
        np.column_stack([log_age(t), np.ones(len(X)), X])
        for t in (arrays.T, arrays.U, arrays.L, arrays.Rt)
    ]
    at_T, at_U, at_L, at_R = rows
    w = arrays.w
    died = w * arrays.d

    def parts(v: npt.NDArray) -> tuple:
        """The negative log-likelihood at ``v``, its gradient and Hessian."""
        if np.max(at_T @ v) > _LARGEST_LOG:
            # (no one lives through such a hazard. Of an item that came late
            # it would cancel that to its entry, both held at the largest,
            # and a search ran off there)
            return np.inf, np.zeros(v.size), np.zeros((v.size, v.size))
        H_T, H_U, H_L, H_R = (
            np.exp(np.minimum(row @ v, _LARGEST_LOG)) for row in rows
        )
        value = np.sum(w * (H_T - np.where(entered, H_L, 0.0)))
        value -= np.sum(died * (np.log(v[0]) + at_T @ v))
        grad = -(at_T.T @ died)
        grad[0] -= np.sum(died) / v[0]
        curve = np.zeros((v.size, v.size))
        curve[0, 0] = np.sum(died) / v[0] ** 2

        def add(share: npt.NDArray, row: npt.NDArray) -> None:
            grad[:] += row.T @ share
            curve[:] += (row * share[:, None]).T @ row

        add(w * H_T, at_T)
        add(np.where(entered, -w * H_L, 0.0), at_L)
        # the chance of failing between two ages, of an item found failed,
        # and of one that is there because it failed by the second
        for some, sign, lo, hi, first, last in (
            (interval, 1.0, at_T, at_U, H_T, H_U),
            (late, -1.0, at_L, at_R, np.where(entered, H_L, 0.0), H_R),
        ):
            if some.any():
                between = np.where(some, last - first, 1.0)
                value -= sign * np.sum(
                    np.where(some, w * np.log(-np.expm1(-between)), 0.0)
                )
                slope = np.where(some, sign * w / np.expm1(between), 0.0)
                add(-slope * last, hi)
                add(slope * first, lo)
                change = last[:, None] * hi - first[:, None] * lo
                bend = -slope / np.expm1(-between)
                curve += (change * bend[:, None]).T @ change
        return value, grad, curve

    v = np.zeros(2 + X.shape[1])
    v[0] = 1.0
    with np.errstate(all="ignore"):
        value, grad, curve = parts(v)
        for _ in range(_ALONE_STEPS):
            if not np.all(np.isfinite(curve)):
                break
            # (each eigenvalue by its size: with truncated items the likelihood
            # may curve up)
            own = 1.0 / np.sqrt(np.maximum(np.abs(np.diag(curve)), 1e-300))
            each, ways = np.linalg.eigh(curve * np.outer(own, own))
            each = np.maximum(np.abs(each), 1e-15)
            step = -own * (ways @ ((ways.T @ (own * grad)) / each))
            to_gain, size, gained = -float(grad @ step), 1.0, 0.0
            while size > 1e-10 and not gained > 0:
                at = v + size * step
                if at[0] > 0:
                    ahead = parts(at)
                    if ahead[0] <= value - 1e-4 * size * to_gain:
                        gained = value - ahead[0]
                        v, (value, grad, curve) = at, ahead
                size /= 2
            if not gained > _ALONE_TOL:
                break
    beta = float(v[0])
    gamma = np.zeros(layout.p)
    # (an accelerated model's covariates act on the age)
    gamma[used] = v[2:] / (beta if layout.survival == "AFT" else 1.0)
    return dict(
        theta,
        log_alpha=middle - float(v[1]) / beta,
        beta=beta,
        gamma=gamma,
        zeta=np.zeros(layout.n_links),
    )


def _plug_in_fit(model: Model, arrays: JointArrays, theta: dict) -> tuple:
    """The survival part fitted with each item's predicted path plugged
    in: ``(theta, objective, v, scales, finite)``: the search's objective
    (the negative log-likelihood a unit of weight) and its answer ``v``
    (``log alpha``, ``log beta``, the hazard's coefficients, then the
    effects divided by ``scales``), and whether that answer was finite and
    in range (else ``v`` is the search's start)."""
    from surpyval import Weibull

    # (this search places no nodes, where the split is chosen: enough of it
    # for a shape of 100, or a hazard that changes by up to e^200)
    model = model.split(2)
    layout = model.layout
    log_cumhaz, log_event, log_fails_between = lifetime_functions(layout)
    p = layout.p
    # the hazard's estimated coefficients
    k = layout.n_hazard
    interval = np.isfinite(arrays.U)
    left = interval & (arrays.T <= 0)
    x = np.column_stack(
        [
            np.where(left, arrays.U, arrays.T),
            np.where(interval, arrays.U, arrays.T),
        ]
    )
    c = np.where(arrays.d > 0, 0, np.where(left, -1, np.where(interval, 2, 1)))
    with ignoring_warnings(), np.errstate(all="ignore"):
        try:
            own = Weibull.fit(
                x,
                c=c,
                n=arrays.w,
                tl=arrays.L,
                tr=arrays.Rt,
            )
            alpha, beta = (float(v) for v in own.params)
        except Exception:
            alpha, beta = float(np.mean(arrays.T)), 1.0
    if not (np.isfinite(alpha) and np.isfinite(beta)):
        alpha, beta = float(np.mean(arrays.T)), 1.0
    n_links = layout.n_links
    trial = dict(
        theta,
        log_alpha=np.log(alpha),
        beta=beta,
        gamma=np.zeros(p),
        zeta=np.zeros(n_links),
    )
    zero = np.zeros(len(arrays.w))
    b, _ = modes(
        trial,
        layout,
        model.path,
        arrays,
        zero,
        zero,
        model.centre,
        readings=True,
    )
    params = np.asarray(
        _path_params(trial, layout, arrays.Z, b[:, None, :]), dtype=float
    )
    entered = arrays.L > 0
    late = np.isfinite(arrays.Rt)
    # A slope's or an area's effect is searched in units of its spread
    # over the items (at the age each left observation): their sizes are
    # far from 1, and this search has no other scaling. The value's is
    # searched as it is.
    scales = np.ones(n_links)
    at = np.where(interval, arrays.U, arrays.T)
    for j, (link, followed, _) in enumerate(model.path.terms):
        if link == "value":
            continue
        with np.errstate(all="ignore"):
            spread = np.asarray(
                followed.path(at, *params[:, 0, :].T), dtype=float
            )
        spread = spread[np.isfinite(spread)]
        if spread.size and np.std(spread) > 0:
            scales[j] = 1.0 / float(np.std(spread))

    def objective(v: Any) -> Any:
        th = dict(trial)
        th["log_alpha"], th["beta"] = v[0], anp.exp(v[1])
        th["gamma"] = layout._gamma(v[2 : 2 + k])
        th["zeta"] = v[2 + k :] * scales
        H_T = anp.exp(
            log_cumhaz(th, model.path, params, arrays, arrays.T, model.centre)
        )[:, 0]
        ll = (
            arrays.d
            * log_event(th, model.path, params, arrays, model.centre)[:, 0]
            - H_T
        )
        if interval.any():
            ll = (
                ll
                + log_fails_between(
                    th,
                    model.path,
                    params,
                    arrays,
                    arrays.T,
                    arrays.U,
                    model.centre,
                )[:, 0]
            )
        if entered.any():
            H_L = anp.exp(
                log_cumhaz(
                    th, model.path, params, arrays, arrays.L, model.centre
                )
            )[:, 0]
            ll = ll + anp.where(entered, H_L, 0.0)
        if late.any():
            ll = (
                ll
                - log_fails_between(
                    th,
                    model.path,
                    params,
                    arrays,
                    arrays.L,
                    arrays.Rt,
                    model.centre,
                )[:, 0]
            )
        return -anp.sum(arrays.w * ll) / anp.sum(arrays.w)

    v0 = np.concatenate([[np.log(alpha), np.log(beta)], np.zeros(k + n_links)])
    with ignoring_warnings(), np.errstate(all="ignore"):
        result = minimize(
            value_and_grad(objective),
            v0,
            jac=True,
            method="BFGS",
        )
    # (a marker that explains the lifetimes by itself can take the shape
    # towards 0 and alpha with it, past the smallest number there is)
    finite = bool(
        np.all(np.isfinite(result.x))
        and np.all(np.abs(result.x[:2]) < _LARGEST_LOG)
    )
    v = result.x if finite else v0
    out = dict(trial)
    out["log_alpha"], out["beta"] = float(v[0]), float(np.exp(v[1]))
    gamma = np.zeros(p)
    gamma[layout.hazard] = v[2 : 2 + k]
    out["gamma"], out["zeta"] = gamma, v[2 + k :] * scales
    return out, objective, v, scales, finite
