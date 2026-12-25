"""Bayesian fits of the Royston-Parmar (spline-baseline) models.

``RoystonParmar.fit_bayes(x, c, ...)`` comes here, and the regressions
(``RoystonParmarPH.fit_bayes``, through
:mod:`surpyval.bayes.regression`) take from here what a spline baseline
needs. The knots are fixed from the data as ``fit`` fixes them; the
posterior is over the spline coefficients ``gamma_0, gamma_1, ...``
(and, in a regression, the covariates' coefficients).

What is particular to a spline
------------------------------
- **The model stops where the spline stops rising.** The coefficients
  are a survival distribution only where the spline's slope in log time
  is nowhere below 0 and is above 0 beyond both boundary knots
  (:func:`inside_model`, the rule of ``RoystonParmarModel.with_params``):
  elsewhere the cumulative hazard would fall. The posterior is the
  priors times the likelihood *on that set*, and 0 outside it. A
  normal's draws do not know where the set ends, so a Laplace fit's
  draws are always reweighted by the exact posterior (the engine's
  ``importance=True``): a draw outside has no weight, and is left out
  of the result (their number is ``diagnostics["outside_model"]``).
  Where the engine's check does not allow the reweighting the fit is
  refused, naming a smaller ``df`` and the fit without a spline.
- **The intercept moves with the unit of time.** In log time the spline
  is ``gamma_0 + gamma_1 log t + ...``: with the times multiplied by
  ``k`` (and the knots moved with them), ``gamma_0`` becomes ``gamma_0 -
  gamma_1 log k`` and nothing else changes. The engines therefore work
  with the spline's value at the middle of the boundary knots in place
  of ``gamma_0`` (:func:`centring_row`; a regression adds the baseline
  at the covariates' means): coordinates that are the same in every
  unit of time, in which the peak search's steps are taken. The change
  is linear with a Jacobian of 1, so flat priors, the posterior and
  every summary are the parameters' own.
- **Default priors**: a spline coefficient given none is flat (over the
  set above). It has no unit: the posterior is the same in hours as in
  days, ``gamma_0`` carried as above.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes.engines.grid import weighted_quantile
from surpyval.bayes.posterior import Posterior
from surpyval.bayes.prior import BoundPriors, PowerPrior, PriorSpec
from surpyval.bayes.result import (
    BayesianResult,
    fit_target,
    interval_levels,
)
from surpyval.bayes.target import (
    Reparameterisation,
    Target,
    register_target,
)
from surpyval.serialisation import require_model_tag, stamp_schema
from surpyval.utils.no_maximum import PASSED_CHECKS
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

#: The Laplace engine's draws for a spline fit.
DRAWS = 1024
_ON = ("sf", "ff", "Hf", "hf", "df")


# ---------------------------------------------------------------------------
# Where the coefficients are a model
# ---------------------------------------------------------------------------
def lowest_slopes(knots: npt.NDArray, gamma: npt.NDArray) -> tuple:
    """For rows of spline coefficients ``gamma`` (``(N, k)``): the lowest
    slope of the spline in log time over the whole line, and its slopes
    beyond the first and the last knot, ``(lowest, first, last)``, each
    ``(N,)``.

    Beyond a boundary knot the slope is constant; between two knots it
    is a quadratic in log time (the basis is cubic), whose least value
    is at an end of the stretch or at its vertex. Exact, with no grid,
    as ``royston_parmar._lowest_slope`` is for one row.

    Examples
    --------
    A straight line (no internal knot) has one slope everywhere:

    >>> import numpy as np
    >>> from surpyval.bayes.spline import lowest_slopes
    >>> low, first, last = lowest_slopes(
    ...     np.array([0.0, 2.0]), np.array([[-3.0, 1.5]]))
    >>> float(low[0]), float(first[0]), float(last[0])
    (1.5, 1.5, 1.5)
    """
    from surpyval.univariate.parametric.royston_parmar import rcs_deriv

    knots = np.asarray(knots, dtype=float)
    gamma = np.atleast_2d(np.asarray(gamma, dtype=float))
    a, b = knots[:-1], knots[1:]
    half = 0.5 * (b - a)
    at = np.concatenate([a, 0.5 * (a + b), b])
    slopes = gamma @ rcs_deriv(at, knots).T
    m = len(a)
    s_a, s_m, s_b = slopes[:, :m], slopes[:, m : 2 * m], slopes[:, 2 * m :]
    lowest = np.minimum(s_a, s_b)
    with np.errstate(all="ignore"):
        c1 = (s_b - s_a) / (2.0 * half)
        c2 = (s_a - 2.0 * s_m + s_b) / (2.0 * half**2)
        vertex = -c1 / (2.0 * c2)
        inside = (c2 > 0) & (np.abs(vertex) < half)
        at_vertex = s_m - c1**2 / (4.0 * c2)
    lowest = np.where(inside, np.minimum(lowest, at_vertex), lowest)
    return lowest.min(axis=1), s_a[:, 0], s_b[:, -1]


def inside_model(knots: npt.NDArray, gamma: npt.NDArray) -> npt.NDArray:
    """Whether each row of spline coefficients is a survival
    distribution: the spline falls nowhere in log time and rises beyond
    both boundary knots (the rule of
    ``RoystonParmarModel.with_params``), so that the cumulative hazard
    never falls and the survival runs from 1 to 0.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.bayes.spline import inside_model
    >>> knots = np.array([0.0, 2.0])
    >>> inside_model(knots, np.array([[-3.0, 1.5], [-3.0, -0.1]])).tolist()
    [True, False]
    """
    lowest, first, last = lowest_slopes(knots, gamma)
    out: npt.NDArray = (
        np.all(np.isfinite(np.atleast_2d(gamma)), axis=1)
        & (lowest >= 0)
        & (first > 0)
        & (last > 0)
    )
    return out


# ---------------------------------------------------------------------------
# Coordinates that do not move with the unit of time
# ---------------------------------------------------------------------------
def centring_row(
    knots: npt.NDArray,
    bound: Any,
    extra: dict[str, float] | None = None,
) -> tuple[int, npt.NDArray, float] | None:
    """The engines' working coordinate in place of ``gamma_0``: ``u_0 =
    gamma_0 + gamma_1 m + sum(extra[name] * value of name)``, ``m`` the
    middle of the boundary knots (log time) and ``extra`` a regression's
    covariate means on its coefficients (signed). Returns ``(the free
    index of gamma_0, the row a over the free parameters with u_0 =
    gamma_0 + a'phi, the part from fixed parameters)``, or ``None``
    where ``gamma_0`` is held fixed (nothing to centre)."""
    knots = np.asarray(knots, dtype=float)
    if "gamma_0" not in bound.free_names:
        return None
    weights = {"gamma_1": 0.5 * float(knots[0] + knots[-1])}
    weights.update(extra or {})
    i0 = bound.free_names.index("gamma_0")
    row = np.zeros(bound.d)
    const = 0.0
    for name, w in weights.items():
        if name in bound.free_names:
            row[bound.free_names.index(name)] = w
        elif name in bound.fixed:
            const += w * float(bound.fixed[name])
    return i0, row, const


def centred_reparam(
    knots: npt.NDArray, bound: Any, extra: dict[str, float] | None = None
) -> Reparameterisation | None:
    """The reparameterisation of :func:`centring_row`: linear, with a
    Jacobian of 1, every coordinate but ``gamma_0``'s the parameter's
    own. ``None`` where there is nothing to centre."""
    found = centring_row(knots, bound, extra)
    if found is None:
        return None
    i0, row, const = found
    if not np.any(row) and const == 0.0:
        return None

    def forward(phi: npt.NDArray) -> npt.NDArray:
        u = np.array(np.atleast_2d(phi), dtype=float)
        u[:, i0] = u[:, i0] + u @ row + const
        return u

    def inverse(u: npt.NDArray) -> npt.NDArray:
        phi = np.array(np.atleast_2d(u), dtype=float)
        phi[:, i0] = phi[:, i0] - phi @ row - const
        return phi

    def log_det(u: npt.NDArray) -> npt.NDArray:
        return np.zeros(len(np.atleast_2d(u)))

    names = list(bound.free_names)
    names[i0] = "the spline at the middle of its knots"
    return Reparameterisation(
        names,
        forward,
        inverse,
        log_det,
        same=[j for j in range(bound.d) if j != i0],
        affine=True,
    )


def centred_scales(
    knots: npt.NDArray,
    bound: Any,
    theta: npt.NDArray,
    cov: npt.NDArray,
    extra: dict[str, float] | None = None,
) -> npt.NDArray | None:
    """The peak search's scale of each free parameter in the working
    coordinates of :func:`centred_reparam`: the maximum-likelihood
    fit's standard errors along each axis there (``cov`` carried to
    those coordinates, then :func:`~surpyval.bayes.target.axis_scales`'
    rule, one over the square root of the information's diagonal). They
    are the same in every unit of time, which the scales in the
    parameters' own coordinates are not (``gamma_1``'s information
    there holds ``log k`` of ``gamma_0``'s)."""
    found = centring_row(knots, bound, extra)
    k = len(bound.names)
    theta = np.asarray(theta, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    if theta.size != k or cov.shape != (k, k):
        return None
    idx = np.asarray(bound.free_idx, dtype=int)
    block = cov[np.ix_(idx, idx)]
    out = np.full(bound.d, np.nan)
    if not np.all(np.isfinite(block)):
        return out
    T = np.eye(bound.d)
    if found is not None:
        i0, row, _ = found
        T[i0] = T[i0] + row
    try:
        info = np.linalg.inv(T @ block @ T.T)
    except np.linalg.LinAlgError:
        return out
    with np.errstate(all="ignore"):
        scale = 1.0 / np.sqrt(np.diag(info))
    good = np.isfinite(scale) & (scale > 0)
    out[good] = scale[good]
    return out


# ---------------------------------------------------------------------------
# The refusals a spline's edge needs
# ---------------------------------------------------------------------------
def edge_refusal(what: str, smaller: str, plain: str) -> ValueError:
    """The refusal of a fit whose posterior peaks where the spline stops
    rising: ``smaller`` is the same fit with a smaller ``df``, ``plain``
    the Bayesian fit with no spline at all."""
    return ValueError(
        f"The posterior of this {what} peaks on the edge of the model: "
        "the fitted spline's slope in log time is 0 somewhere (the "
        "cumulative hazard stops rising there), so no normal "
        "approximation can be made at it. The spline has more knots than "
        f"the data support: fit with a smaller df ({smaller}; df=1 has "
        f"no internal knot), or without a spline ({plain})."
    )


def unweighted_refusal(
    what: str,
    smaller: str,
    plain: str,
    k: float,
    df: int,
    outside: int,
    draws: int,
) -> ValueError:
    """The refusal of a fit whose draws the engine could not reweight
    (so that those outside the model would count): Pareto ``k``, the
    spline's ``df``, and how many of the normal's ``draws`` are
    ``outside`` the model. A smaller ``df`` is named only where there is
    one."""
    from surpyval.bayes.engines.laplace import K_BAD

    said = (
        f"The normal approximation of this {what} is too far from its "
        f"posterior to be reweighted (Pareto k {k:.2f}, above "
        f"{K_BAD:g}). "
    )
    if outside > 0:
        verb = "is" if outside == 1 else "are"
        said += (
            f"{outside} of its {draws} draws {verb} outside the model (the "
            "spline's cumulative hazard falls somewhere), and only "
            "reweighting leaves those out. "
        )
    else:
        said += (
            f"None of its {draws} draws is outside the model: the "
            "posterior is too far from a normal at its peak for its draws "
            "to be reweighted. "
        )
    if df > 1:
        said += (
            "The spline may have more knots than the data support: fit "
            f"with a smaller df ({smaller}; this fit has df={df}, and df=1 "
            f"has no internal knot), or without a spline ({plain})."
        )
    else:
        said += (
            "The spline has no internal knot (df=1), so there is no "
            f"smaller df: fit without a spline ({plain}), or give the "
            "spline's coefficients an informative prior."
        )
    return ValueError(said)


def _outside_count(target: Any, theta: npt.NDArray) -> int:
    """How many rows of ``theta`` (every parameter, the spline's
    coefficients first) are not a survival distribution."""
    k = int(getattr(target.mle, "k_dist", len(target.names)))
    gamma = np.atleast_2d(np.asarray(theta, dtype=float))[:, :k]
    finite = np.all(np.isfinite(gamma), axis=1)
    inside = np.zeros(len(gamma), dtype=bool)
    if finite.any():
        inside[finite] = inside_model(target.knots, gamma[finite])
    return int(np.sum(~inside))


def fit_spline_target(
    target: Any,
    priors: Any,
    importance: bool,
    method: str,
    result: Any,
    what: str,
    smaller: str,
    plain: str,
) -> Any:
    """``fit_target`` for a target with a spline baseline: on the
    Laplace engine the draws are always reweighted by the exact
    posterior (those outside the model then have no weight and are left
    out), and a fit the engine cannot reweight, or whose peak is on the
    edge, is refused, naming the fit with a smaller ``df`` (``smaller``)
    and the fit without a spline (``plain``)."""
    laplace = method in ("auto", "laplace")
    try:
        model = fit_target(
            target,
            priors,
            method=method,
            importance=True if laplace else importance,
            result=result,
        )
    except ValueError as err:
        if "edge of where the density" not in str(err):
            raise
        raise edge_refusal(what, smaller, plain) from None
    diagnostics = model.diagnostics
    if model.method == "laplace" and not diagnostics["importance"]:
        draws = np.asarray(model.posterior.points, dtype=float)
        raise unweighted_refusal(
            what,
            smaller,
            plain,
            float(diagnostics["pareto_k"]),
            len(np.asarray(target.knots)) - 1,
            _outside_count(target, draws),
            len(draws),
        )
    return model


def check_same_knots(bound: Any, knots: npt.NDArray, fix: str) -> None:
    """Refuse a prior from an earlier Bayesian spline fit
    (``prior.from_model(earlier_bayesian_fit)``) whose knots are not
    ``knots``: a spline's coefficients are those of its basis on its
    knots, so on other knots the same numbers are another curve. ``fix``
    is the call that fixes the knots to the earlier fit's."""
    spec = bound.spec
    for prior in list(spec.single.values()) + list(spec.joint):
        earlier = getattr(prior, "earlier_knots", None)
        if earlier is None:
            earlier = getattr(getattr(prior, "target", None), "knots", None)
        if earlier is None:
            continue
        earlier = np.asarray(earlier, dtype=float)
        here = np.asarray(knots, dtype=float)
        if earlier.shape == here.shape and np.allclose(
            earlier, here, rtol=1e-12, atol=0.0
        ):
            continue

        def listed(v: npt.NDArray) -> str:
            return "[" + ", ".join(repr(float(u)) for u in v) + "]"

        raise ValueError(
            "The prior is from an earlier spline fit on other knots: a "
            "spline's coefficients are a curve only on their own knots. "
            f"The earlier fit's knots (log time) are K = {listed(earlier)}, "
            f"this fit's {listed(here)}. Fit on the earlier fit's knots, "
            f"{fix}, or give the coefficients priors of their own."
        )


# ---------------------------------------------------------------------------
# The univariate model's target
# ---------------------------------------------------------------------------
class _SplineFamily:
    """What the priors see as a Royston-Parmar model's family: its name
    and its coefficients' names and ranges."""

    name = "RoystonParmar"
    support = (0.0, np.inf)

    def __init__(self, k: int) -> None:
        self.k = int(k)
        self.parameter_names = [f"gamma_{i}" for i in range(self.k)]
        self.bounds = [(None, None)] * self.k
        self.param_map = {nm: i for i, nm in enumerate(self.parameter_names)}


def row_log_lik(
    data: Any, knots: npt.NDArray, scale: str, gamma: npt.NDArray
) -> npt.NDArray:
    """The log-likelihood of each row of ``data`` at rows of spline
    coefficients ``gamma``, ``(N, k) -> (N, rows)``: a failure's log
    density, a right-censored row's log survival, a left-censored row's
    log failure probability, an interval's log probability (a censored
    row cut by its own truncation bound is the interval inside its
    window), each less the log probability of the row's truncation
    window. Their sum, by the counts ``n``, is the likelihood ``fit``
    maximises."""
    from surpyval.univariate.parametric.royston_parmar import (
        rcs_basis,
        rcs_deriv,
        scale_terms,
        sf_from_eta,
    )

    gamma = np.atleast_2d(np.asarray(gamma, dtype=float))
    c = np.asarray(data.c)
    t = np.asarray(data.t, dtype=float)
    out = np.zeros((len(gamma), len(c)))

    def survival(times: npt.NDArray) -> npt.NDArray:
        times = np.asarray(times, dtype=float)
        sf = np.empty((len(gamma), len(times)))
        pos = np.isfinite(times) & (times > 0)
        if pos.any():
            eta = gamma @ rcs_basis(np.log(times[pos]), knots).T
            sf[:, pos] = sf_from_eta(eta, scale)
        sf[:, ~pos] = np.where(np.isposinf(times[~pos]), 0.0, 1.0)
        return sf

    # The rows as the data hand them to a likelihood: a left-censored
    # row with a finite tl is the interval (tl, x], a right-censored row
    # with a finite tr the interval (x, tr] (docs/Conventions.rst), so
    # the masks and times are the data's, not c and x.
    with np.errstate(all="ignore"):
        exact = np.asarray(data.mask_o, dtype=bool)
        if exact.any():
            lx = np.log(np.asarray(data.x_o, dtype=float))
            eta = gamma @ rcs_basis(lx, knots).T
            slope = gamma @ rcs_deriv(lx, knots).T
            _, log_neg_ds = scale_terms(eta, scale)
            out[:, exact] = log_neg_ds + np.log(slope) - lx
        right = np.asarray(data.mask_r, dtype=bool)
        if right.any():
            xr = np.asarray(data.x_r, dtype=float)
            eta = gamma @ rcs_basis(np.log(xr), knots).T
            out[:, right] = scale_terms(eta, scale)[0]
        left = np.asarray(data.mask_l, dtype=bool)
        if left.any():
            xl = np.asarray(data.x_l, dtype=float)
            eta = gamma @ rcs_basis(np.log(xl), knots).T
            out[:, left] = np.log1p(-np.exp(scale_terms(eta, scale)[0]))
        interval = np.asarray(data.mask_i, dtype=bool)
        if interval.any():
            out[:, interval] = np.log(
                survival(np.asarray(data.x_il, dtype=float))
                - survival(np.asarray(data.x_ir, dtype=float))
            )
        truncated = np.isfinite(t[:, 0]) | np.isfinite(t[:, 1])
        truncated &= ~((t[:, 0] <= 0) & np.isposinf(t[:, 1]))
        if truncated.any():
            out[:, truncated] -= np.log(
                survival(t[truncated, 0]) - survival(t[truncated, 1])
            )
    return np.where(np.isnan(out), -np.inf, out)


@register_target
class SplineTarget(Target):
    """The Royston-Parmar model's side of a Bayesian fit
    (:mod:`surpyval.bayes.target`): the likelihood ``fit`` maximises on
    the fit's knots, 0 where the coefficients are not a survival
    distribution.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.bayes.spline import SplineTarget
    >>> from surpyval.utils.surpyval_data import SurpyvalData
    >>> x = sp.Weibull.random(60, 10.0, 2.0, random_state=1)
    >>> data = SurpyvalData(x=x, group_and_sort=True)
    >>> target = SplineTarget(sp.RoystonParmar.fit(data, df=2), data)
    >>> target.names
    ['gamma_0', 'gamma_1', 'gamma_2']
    >>> import numpy as np
    >>> bool(np.isfinite(target.neg_ll(target.start())))
    True
    >>> bool(np.isinf(target.neg_ll([-3.0, -1.0, 0.0])))
    True
    """

    tag = "royston_parmar"
    family = "Royston-Parmar model"
    unit_name = "row"
    default_method = "laplace"
    laplace_draws = DRAWS
    laplace_only = True
    drop_weightless = True

    def __init__(self, mle: Any, data: Any) -> None:
        from surpyval.univariate.parametric.royston_parmar import (
            spline_objective,
        )

        self.mle = mle
        self.data = data
        self.knots = np.asarray(mle.knots, dtype=float)
        self.scale = str(mle.scale)
        self.names = list(mle.parameter_names)
        self.bounds = [(None, None)] * len(self.names)
        self.fixed = {}
        self.dist = _SplineFamily(len(self.names))
        self.family = f"Royston-Parmar model ({self.scale} scale)"
        self._objective = spline_objective(data, self.knots, self.scale)

    # -- the likelihood --------------------------------------------------
    def neg_ll(self, theta: npt.NDArray) -> float:
        theta = np.asarray(theta, dtype=float)
        if not inside_model(self.knots, theta[None, :])[0]:
            return float("inf")
        with np.errstate(all="ignore"):
            return float(self._objective(theta))

    def log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        rows = row_log_lik(self.data, self.knots, self.scale, theta)
        out = rows @ np.asarray(self.data.n, dtype=float)
        out = np.where(inside_model(self.knots, theta), out, -np.inf)
        return np.where(np.isnan(out), -np.inf, out)

    def covariance(self) -> npt.NDArray:
        return np.asarray(self.mle.covariance(), dtype=float)

    def mle_interval(self, name: str, alpha_ci: float) -> tuple | None:
        from scipy.stats import norm

        try:
            cov = self.covariance()
        except ValueError:
            return None
        i = self.names.index(name)
        se = float(np.sqrt(cov[i, i]))
        if not np.isfinite(se):
            return None
        z = float(norm.ppf(1 - alpha_ci / 2))
        est = float(self.mle.params[i])
        return est - z * se, est + z * se

    def reparam(self, bound: Any) -> Any | None:
        return centred_reparam(self.knots, bound)

    def coordinate_scales(self, bound: Any) -> npt.NDArray | None:
        try:
            cov = self.covariance()
        except ValueError:
            return None
        return centred_scales(self.knots, bound, self.estimates(), cov)

    # -- units: one row --------------------------------------------------
    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        return row_log_lik(self.data, self.knots, self.scale, theta)

    def unit_counts(self) -> npt.NDArray:
        return np.asarray(self.data.n, dtype=float)

    # -- models and replicates -------------------------------------------
    def with_params(self, theta: npt.NDArray) -> Any:
        return self.mle.with_params(np.asarray(theta, dtype=float))

    def _design(self) -> dict:
        """What a replicate keeps from the data: each unit's entry time
        and when it would be censored (a censored unit its own time, a
        failed one the latest time in the data where the data have any
        censoring), as the regressions' check does."""
        d = self.data
        c = np.asarray(d.c)
        if np.any(np.isin(c, (-1, 2))):
            raise ValueError(
                "A posterior predictive check simulates lives and censors "
                "them as the data were; left- and interval-censored rows "
                "come from an inspection scheme the data do not record, so "
                "it is not available for them. The Laplace checks are in "
                "model.diagnostics."
            )
        t = np.asarray(d.t, dtype=float)
        if np.isfinite(t[:, 1]).any():
            raise ValueError(
                "A posterior predictive check is not available for "
                "right-truncated data: a unit is in them because it "
                "failed early, which a replicate cannot be made to do."
            )
        n = np.asarray(d.n)
        if np.any(n != np.round(n)):
            raise ValueError(
                "A posterior predictive check simulates each unit, so the "
                "counts n must be whole numbers."
            )
        x = np.asarray(d.x, dtype=float)
        x = x if x.ndim == 1 else x[:, 0]
        latest = float(np.max(x)) if np.any(c == 1) else np.inf
        rep = n.astype(int)
        return {
            "censor": np.repeat(np.where(c == 1, x, latest), rep),
            "entry": np.repeat(
                np.where(np.isfinite(t[:, 0]), t[:, 0], 0.0), rep
            ),
            "x": np.repeat(x, rep),
            "c": np.repeat(c, rep),
        }

    def simulate(self, theta: npt.NDArray, rng: Any) -> dict:
        design = self._design()
        model = self.with_params(theta)
        entry = design["entry"]
        lo = np.zeros(len(entry))
        late = entry > 0
        if late.any():
            lo[late] = np.asarray(model.ff(entry[late]), dtype=float)
        u = lo + (1.0 - lo) * rng.random(len(entry))
        life = np.asarray(model.qf(u), dtype=float)
        censored = life > design["censor"]
        return {
            "x": np.where(censored, design["censor"], life),
            "c": censored.astype(int),
        }

    def observed(self) -> dict:
        design = self._design()
        return {"x": design["x"], "c": design["c"]}

    def statistics(self) -> dict:
        out = {}
        if np.any(np.asarray(self.data.c) == 1):
            out["number of failures"] = lambda d: float(np.sum(d["c"] == 0))
        out["total time on test"] = lambda d: float(np.sum(d["x"]))
        out["shortest time"] = lambda d: float(np.min(d["x"]))
        return out

    # -- priors ----------------------------------------------------------
    def check(self, bound: BoundPriors) -> None:
        for j in bound.spec.joint:
            if isinstance(j, PowerPrior):
                raise ValueError(
                    "prior.from_data holds the lives of a life "
                    "distribution for that distribution's parameters, "
                    "which a spline's coefficients are not. For an "
                    "earlier Bayesian Royston-Parmar fit use "
                    "prior.from_model(earlier_bayesian_fit), fitting on "
                    "its knots (knots=earlier_bayesian_fit.knots). "
                    "from_model does not take a maximum-likelihood "
                    "Royston-Parmar fit: refit the earlier data with "
                    "RoystonParmar.fit_bayes first."
                )
        check_same_knots(
            bound,
            self.knots,
            "RoystonParmar.fit_bayes(..., knots=K)",
        )

    def check_flat(self, bound: BoundPriors) -> None:
        improper = bound.improper_names
        if not improper:
            return
        if not np.any(np.asarray(self.data.c) != 1):
            raise ValueError(
                "With no failures, the data do not determine "
                f"{', '.join(improper)}; give each a prior."
            )
        every = set(improper) == set(bound.free_names)
        if every and self.mle.maximum not in PASSED_CHECKS:
            raise ValueError(
                "Every spline coefficient has no prior (flat), and the "
                "data alone do not determine them: the maximum-likelihood "
                f"fit's maximum is {self.mle.maximum!r}. Fit with a "
                "smaller df, or give the coefficients priors."
            )

    # -- words -----------------------------------------------------------
    def describe_data(self) -> str:
        n = np.asarray(self.data.n)
        c = np.asarray(self.data.c)
        total, failed = int(n.sum()), int(n[c == 0].sum())
        return f"{total} items ({failed} failed), {len(self.knots)} knots"

    def same_data(self, other: Any) -> bool:
        a, b = self.data, other.data
        for name in ("x", "c", "n", "t"):
            u = np.asarray(getattr(a, name))
            v = np.asarray(getattr(b, name))
            if u.shape != v.shape or not np.array_equal(u, v):
                return False
        return True

    def to_dict(self) -> dict:
        return {
            "target": self.tag,
            "mle": self.mle.to_dict(),
            "data": self.data.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> SplineTarget:
        import surpyval

        with ignoring_warnings():
            mle = surpyval.from_dict(d["mle"])
        return cls(mle, SurpyvalData.from_dict(d["data"]))


# ---------------------------------------------------------------------------
# The univariate model's result
# ---------------------------------------------------------------------------
def _log_time_at(
    knots: npt.NDArray, gamma: npt.NDArray, eta: npt.NDArray
) -> npt.NDArray:
    """The log time at which each row's spline (``gamma``, ``(M, k)``)
    reaches its ``eta`` (``(M,)``), by bisection between brackets found
    from the spline's straight ends; ``nan`` where a row is not a
    survival distribution or the target is not finite."""
    from surpyval.univariate.parametric.royston_parmar import (
        rcs_basis,
        rcs_deriv,
    )

    gamma = np.atleast_2d(np.asarray(gamma, dtype=float))
    eta = np.asarray(eta, dtype=float)
    out = np.full(len(gamma), np.nan)
    ok = inside_model(knots, gamma) & np.isfinite(eta)
    if not ok.any():
        return out
    g, target = gamma[ok], eta[ok]
    ends = np.array([knots[0], knots[-1]])
    e = g @ rcs_basis(ends, knots).T
    s = g @ rcs_deriv(ends, knots).T
    below = target <= e[:, 0]
    above = target >= e[:, 1]
    found = np.where(
        below,
        knots[0] + (target - e[:, 0]) / s[:, 0],
        knots[-1] + (target - e[:, 1]) / s[:, 1],
    )
    mid = ~below & ~above
    if mid.any():
        lo = np.full(int(mid.sum()), float(knots[0]))
        hi = np.full(int(mid.sum()), float(knots[-1]))
        gm, tm = g[mid], target[mid]
        for _ in range(200):
            at = 0.5 * (lo + hi)
            value = np.einsum("ij,ij->i", gm, rcs_basis(at, knots))
            up = value < tm
            lo = np.where(up, at, lo)
            hi = np.where(up, hi, at)
            if np.all(hi - lo <= 4 * np.finfo(float).eps * np.abs(at)):
                break
        found[mid] = 0.5 * (lo + hi)
    out[ok] = found
    return out


@names_its_missing_bounds
class BayesianRoystonParmar(BayesianResult):
    """
    A Bayesian fit of a Royston-Parmar (spline) model: the posterior of
    the spline coefficients on the fit's knots, and the posterior
    predictive distribution of a new unit's life.

    Built by ``RoystonParmar.fit_bayes`` (or ``fit_bayes_from_df``).

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians of the spline coefficients ``gamma_0,
        gamma_1, ...``.
    posterior : Posterior
        The posterior's draws: every one a survival distribution (a
        Laplace fit's draws outside the model are left out).
    knots, scale
        The knots (log time) and the link scale, as the
        maximum-likelihood fit's.
    mle : RoystonParmarModel
        The maximum-likelihood fit to the same data.
    diagnostics : dict
        How the posterior was computed and its checks (``pareto_k``,
        ``approximation``, and ``outside_model``, the number of the
        normal's draws that were not survival distributions).

    Examples
    --------
    >>> import surpyval as sp
    >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
    >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
    >>> model.parameter_names
    ['gamma_0', 'gamma_1', 'gamma_2']
    >>> lo, hi = model.cri(8.0)
    >>> bool(0 < lo < model.sf(8.0) < hi < 1)
    True
    """

    model_tag = "BayesianRoystonParmar"

    def __init__(
        self,
        target: Any,
        posterior: Posterior,
        priors: PriorSpec,
        default_priors: dict[str, str],
        diagnostics: dict,
    ) -> None:
        diagnostics = {"method": "laplace", **dict(diagnostics)}
        super().__init__(
            target, posterior, priors, default_priors, diagnostics
        )
        self.knots = np.asarray(target.knots, dtype=float)
        self.scale = target.scale
        self.unit = getattr(self.mle, "unit", None)

    def at_params(self) -> Any:
        """The plug-in Royston-Parmar model at the posterior medians.
        (Each coefficient's median is taken on its own; where together
        they are not a survival distribution this refuses, saying so:
        use the predictive functions.)"""
        return self.target.with_params(self.params)

    # -- every draw's functions -------------------------------------------
    def _draws(self) -> npt.NDArray:
        return self.posterior.points

    def _weights(self) -> npt.NDArray:
        return self.posterior.weights

    def _per_draw(self, fname: str, x: npt.NDArray) -> npt.NDArray:
        """``fname`` at the times ``x`` (flat) for every draw, ``(draws,
        len(x))``: 1 (``sf``) or 0 at and below time 0."""
        from surpyval.univariate.parametric.royston_parmar import (
            rcs_basis,
            rcs_deriv,
            scale_terms,
        )

        g = self._draws()
        x = np.asarray(x, dtype=float)
        out = np.full((len(g), len(x)), 1.0 if fname == "sf" else 0.0)
        pos = np.isfinite(x) & (x > 0)
        late = np.isposinf(x)
        if fname == "sf":
            out[:, late] = 0.0
        if fname == "ff":
            out[:, late] = 1.0
        if fname == "Hf":
            out[:, late] = np.inf
        # a missing time has a missing value
        out[:, np.isnan(x)] = np.nan
        if not pos.any():
            return out
        lx = np.log(x[pos])
        with np.errstate(all="ignore"):
            eta = g @ rcs_basis(lx, self.knots).T
            log_sf, log_neg_ds = scale_terms(eta, self.scale)
            if fname == "sf":
                out[:, pos] = np.exp(log_sf)
            elif fname == "ff":
                out[:, pos] = -np.expm1(log_sf)
            elif fname == "Hf":
                out[:, pos] = -log_sf
            else:
                slope = g @ rcs_deriv(lx, self.knots).T
                log_df = log_neg_ds + np.log(slope) - lx
                if fname == "df":
                    out[:, pos] = np.exp(log_df)
                else:  # hf
                    out[:, pos] = np.exp(log_df - log_sf)
        return out

    def _mean(self, fname: str, x: Any) -> npt.NDArray:
        flat = np.reshape(np.asarray(x, dtype=float), -1)
        return np.reshape(
            self.posterior.expectation(self._per_draw(fname, flat)),
            np.shape(x),
        )

    def _probabilities(self, x: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The predictive ``(ff, sf)``: the posterior averages of the
        draws' own ``ff`` and ``sf``, the smaller of the two kept and the
        other one minus it, as the parametric fits' are (``BayesianParametric.
        _probabilities``). So the pair sums to 1 and is exactly ``(0, 1)``
        at and below time 0: the weights sum to 1 only to a rounding,
        which ``sf`` would otherwise read there (a survival of
        1.0000000000000004, and a negative cumulative hazard)."""
        F = np.clip(self._mean("ff", x), 0.0, 1.0)
        S = np.clip(self._mean("sf", x), 0.0, 1.0)
        small = F <= S
        return np.where(small, F, 1.0 - S), np.where(small, 1.0 - F, S)

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> Any:
        """The posterior predictive survival function: the probability
        that a new unit survives past ``x``, the uncertainty in the
        spline averaged in.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
        >>> model.sf([5.0, 10.0]).shape
        (2,)
        """
        return self._probabilities(x)[1]

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> Any:
        """The posterior predictive CDF, ``1 - sf``."""
        return self._probabilities(x)[0]

    @keeps_query_shape
    def df(self, x: npt.ArrayLike) -> Any:
        """The posterior predictive density."""
        return self._mean("df", x)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike) -> Any:
        """The hazard of the posterior predictive distribution, ``df /
        sf`` (not the posterior mean of the hazard: the units that
        survive are those with low hazards)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._mean("df", x) / self._probabilities(x)[1]

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike) -> Any:
        """The cumulative hazard of the posterior predictive
        distribution, ``-log sf``."""
        with np.errstate(divide="ignore"):
            # (0.0 - log: Hf is 0, not -0.0, where nothing has happened)
            return 0.0 - np.log(self._probabilities(x)[1])

    def _draw_quantiles(self, p: npt.NDArray) -> npt.NDArray:
        """Each draw's own quantiles at ``p`` (flat): ``(draws,
        len(p))``."""
        from surpyval.univariate.parametric.royston_parmar import (
            eta_of_probability,
        )

        g = self._draws()
        out = np.full((len(g), len(p)), np.nan)
        for j, pj in enumerate(p):
            if not np.isfinite(pj) or not 0 <= pj <= 1:
                continue
            if pj in (0.0, 1.0):
                out[:, j] = 0.0 if pj == 0 else np.inf
                continue
            eta = eta_of_probability(np.array([pj]), self.scale)[0]
            out[:, j] = np.exp(
                _log_time_at(self.knots, g, np.full(len(g), eta))
            )
        return out

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> Any:
        """
        The quantile function of the posterior predictive distribution:
        the time by which a new unit has failed with probability ``p``
        (:meth:`ff` inverted between the smallest and the largest of the
        draws' own quantiles). A probability outside [0, 1] gives
        ``nan``, with a warning.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
        >>> b10 = model.qf(0.1)
        >>> bool(abs(model.ff(b10) - 0.1) < 1e-8)
        True
        """
        from scipy.optimize import brentq

        from surpyval.utils.validation import warn_outside_unit_interval

        shape = np.shape(p)
        flat = np.reshape(np.asarray(p, dtype=float), -1)
        warn_outside_unit_interval(flat)
        per_draw = self._draw_quantiles(flat)
        w = self._weights()
        out = np.full(len(flat), np.nan)
        for i, pi in enumerate(flat):
            if not np.isfinite(pi) or not 0 <= pi <= 1:
                continue
            q = per_draw[w > 0, i]
            if pi in (0.0, 1.0) or not np.all(np.isfinite(q)):
                out[i] = np.nanmin(q) if pi == 0 else np.nanmax(q)
                continue
            lo, hi = float(q.min()), float(q.max())
            if lo == hi:
                out[i] = lo
                continue

            def gap(t: float, pi: float = pi) -> float:
                return float(self.ff(t)) - pi

            out[i] = brentq(gap, lo, hi, xtol=1e-300, rtol=1e-13)
        return np.reshape(out, shape)

    def random(self, size: int, random_state: Any = None) -> npt.NDArray:
        """
        ``size`` lives drawn from the posterior predictive distribution:
        for each, a posterior draw at random, and a life from it.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
        >>> model.random(5, random_state=3).shape
        (5,)
        """
        from surpyval.univariate.parametric.royston_parmar import (
            eta_of_probability,
        )
        from surpyval.utils.rng import as_generator

        size = int(size)
        rng = as_generator(random_state)
        g = self._draws()
        which = rng.choice(len(g), size=size, p=self._weights())
        u = rng.random(size)
        eta = eta_of_probability(u, self.scale)
        out: npt.NDArray = np.exp(_log_time_at(self.knots, g[which], eta))
        return out

    # -- credible intervals ------------------------------------------------
    def cri(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        A credible interval for a function of the model at the times
        ``x``: the posterior's ``alpha_ci / 2`` and ``1 - alpha_ci / 2``
        points of the function's value over the draws.

        Parameters
        ----------
        x : array like or scalar
            The times.
        on : {'sf', 'ff', 'Hf', 'hf', 'df'}, optional
            The function (``'R'`` and ``'F'`` are ``'sf'`` and
            ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            1 minus the credible level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided adds a last ``[lower, upper]`` axis.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
        >>> model.cri([5.0, 10.0], on="Hf").shape
        (2, 2)
        """
        check_alpha_ci(alpha_ci)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        if on not in _ON:
            raise ValueError(
                f"on must be one of {', '.join(_ON)}; got {on!r}. "
                "(quantile_cri gives the interval of a quantile, param_cri "
                "of a parameter.)"
            )
        levels = interval_levels(alpha_ci, bound)
        shape = np.shape(x)
        flat = np.reshape(np.asarray(x, dtype=float), -1)
        # ff and Hf are falling functions of sf: their interval is sf's,
        # transformed, so that the three agree exactly
        via_sf = on in ("ff", "Hf")
        values = self._per_draw("sf" if via_sf else on, flat)
        out = []
        for level in levels:
            at = 1.0 - level if via_sf else level
            value = weighted_quantile(values, self._weights(), at)
            if via_sf:
                with np.errstate(divide="ignore"):
                    value = 1.0 - value if on == "ff" else -np.log(value)
            out.append(np.reshape(value, shape))
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    def quantile_cri(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        A credible interval for the ``p`` quantile of life (a B10 life):
        the posterior's points of each draw's own quantile.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
        >>> lo, hi = model.quantile_cri(0.1)
        >>> bool(lo < model.qf(0.1) < hi)
        True
        """
        check_alpha_ci(alpha_ci)
        from surpyval.utils.validation import warn_outside_unit_interval

        levels = interval_levels(alpha_ci, bound)
        shape = np.shape(p)
        flat = np.reshape(np.asarray(p, dtype=float), -1)
        warn_outside_unit_interval(flat, "quantile_cri")
        per_draw = self._draw_quantiles(flat)
        out = [
            np.reshape(
                weighted_quantile(per_draw, self._weights(), level), shape
            )
            for level in levels
        ]
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    def _refuse_cb(self, what: str, instead: str) -> Any:
        raise ValueError(
            f"A Bayesian fit has credible intervals, not confidence "
            f"bounds: use {instead} in place of {what}."
        )

    def cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: a Bayesian fit's interval is :meth:`cri`."""
        return self._refuse_cb("cb", "cri(x, on=...)")

    def quantile_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`quantile_cri`."""
        return self._refuse_cb("quantile_cb", "quantile_cri(p)")

    def param_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`param_cri`."""
        return self._refuse_cb("param_cb", "param_cri(name)")

    # -- saving ------------------------------------------------------------
    def to_dict(self) -> dict:
        """
        A strict-JSON dictionary of the fit: the maximum-likelihood fit
        (with the knots and the scale), the data, the priors, the
        posterior's draws and the diagnostics. ``surpyval.from_dict``
        reads it.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(80, 10.0, 2.0, random_state=1)
        >>> model = sp.RoystonParmar.fit_bayes(x, df=2)
        >>> again = sp.from_dict(model.to_dict())
        >>> bool(again.sf(8.0) == model.sf(8.0))
        True
        """
        return stamp_schema(super().to_dict())

    @classmethod
    def from_dict(cls, model_dict: dict) -> BayesianRoystonParmar:
        """Rebuild a model from :meth:`to_dict`."""
        require_model_tag(
            model_dict, cls.model_tag, "a Bayesian Royston-Parmar fit"
        )
        out: BayesianRoystonParmar = super().from_dict(model_dict)
        return out


# ---------------------------------------------------------------------------
# The fit
# ---------------------------------------------------------------------------
def fit(
    fitter: Any,
    data: Any,
    *,
    df: int = 3,
    scale: str = "hazard",
    knots: Any = None,
    priors: Any = None,
    importance: bool = False,
    method: str = "auto",
) -> BayesianRoystonParmar:
    """The Bayesian fit of a Royston-Parmar model to ``data`` (a
    ``SurpyvalData``); see ``RoystonParmar.fit_bayes``."""
    from surpyval.utils.no_maximum import quiet_maximum_warnings

    try:
        with ignoring_warnings():
            with quiet_maximum_warnings(), np.errstate(all="ignore"):
                mle = fitter.fit(data, df=df, scale=scale, knots=knots)
    except ValueError as e:
        raise ValueError(
            "fit_bayes starts from the maximum-likelihood fit, which "
            f"refuses these data: {e}"
        ) from None
    model: BayesianRoystonParmar = fit_spline_target(
        SplineTarget(mle, data),
        priors,
        importance,
        method,
        BayesianRoystonParmar,
        "Royston-Parmar fit",
        "RoystonParmar.fit_bayes(..., df=...)",
        "Weibull.fit_bayes, or another life distribution's",
    )
    return model
