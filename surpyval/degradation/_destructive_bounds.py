"""The Wald and likelihood-ratio bounds of a destructive degradation model
(``DestructiveDegradationModel.cb(method="wald")`` and ``"lr"``).

With a location-scale degradation distribution (``Normal``, ``Logistic``,
``Gumbel``, or ``LogNormal`` on the log of the response) the induced
failure probability at time ``t`` depends on the parameters only through

    z(t) = (h(D_f) - beta0 - beta1 phi(t)) / sigma,

``h`` the log for a log-location-scale response and the identity
otherwise: ``F(t) = G(z(t))`` for degradation that decreases to the
threshold and ``1 - G(z(t))`` for degradation that increases to it, ``G``
the family's standard distribution (Meeker & Escobar 1998, sections 21.3
and 21.5; Nelson 1990, ch. 11). Each bound is a bound on ``z(t)``, mapped
through ``G``:

* **Wald** -- ``z_hat +- z_(1-a) se(z_hat)``, the standard error by the
  delta method from the inverse observed information in ``(beta0, beta1,
  log sigma)``, the coordinates the fit searched (Meeker & Escobar 1998,
  section 21.3.4);
* **likelihood ratio** -- the extreme of ``z(t)`` over the region
  ``{2[l_hat - l(theta)] <= chi2_1(1 - a)}``, through
  :func:`surpyval._likelihood_ratio.profile.profile_bounds` (Meeker &
  Escobar 1998, section 8.3.2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.utils.linalg import safe_inv, scale_free_hessian

if TYPE_CHECKING:
    from .destructive import DestructiveDegradationModel


def _check(model: DestructiveDegradationModel, kind: str) -> None:
    """Refuse a model whose bound is not one on ``z``, or that cannot
    give it, saying why and what to use."""
    dist = model.distribution
    if list(dist.parameter_names) != ["mu", "sigma"]:
        raise ValueError(
            f"{kind} bounds of a destructive degradation model are bounds "
            "on the standardised distance to the threshold, for a "
            "location-scale degradation distribution (Normal, Logistic, "
            "Gumbel, LogNormal); "
            f"{dist.name}'s parameters ({', '.join(dist.parameter_names)}) "
            "are not a location and a scale. Use method='bootstrap'."
        )
    if model.data is None:
        raise ValueError(
            f"{kind} bounds need the fit data, which this model does not "
            "carry (it was restored from a dictionary written before the "
            "data was stored, or built from its parameters); refit it."
        )
    if model.maximum == "no finite maximum":
        raise ValueError(
            f"{kind} bounds need a finite maximum of the likelihood, and "
            "this fit has none (as it warned: the measurements lie on the "
            "fitted line, sigma 0); there is no uncertainty to bound."
        )


def _h(model: DestructiveDegradationModel) -> Any:
    """The response's scale for the location: the log for a positive
    (log-location-scale) response, else the identity."""
    return np.log if model.distribution.support[0] == 0 else (lambda v: v)


def _neg_ll(model: DestructiveDegradationModel) -> Any:
    """The negative log-likelihood of ``[beta0, beta1, log sigma]``."""
    from .destructive import _TRANSFORMS, DestructiveDegradation

    d = model.data
    assert d is not None
    phi_t = _TRANSFORMS[model.transform][0](np.asarray(d["x"], dtype=float))
    y, c = np.asarray(d["y"], dtype=float), np.asarray(d["c"])

    def neg_ll(v: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            value = float(
                DestructiveDegradation._neg_ll(
                    model.distribution, phi_t, y, c, v
                )
            )
        return value if np.isfinite(value) else np.inf

    return neg_ll


def _z(model: DestructiveDegradationModel, t: float) -> Any:
    """``z(t)`` as a function of ``[beta0, beta1, log sigma]``."""
    target = float(_h(model)(model.threshold))
    phi = float(model._phi(np.array([t]))[0])

    def z(v: npt.NDArray) -> float:
        return float((target - v[0] - v[1] * phi) / np.exp(v[2]))

    return z


def _point(model: DestructiveDegradationModel) -> npt.NDArray:
    return np.array([*model.beta, np.log(model.sigma)], dtype=float)


def _F_of_z(model: DestructiveDegradationModel, z: npt.NDArray) -> Any:
    """The failure probability at the standardised distance ``z``."""
    target = float(_h(model)(model.threshold))
    loc = target - np.asarray(z, float) * model.sigma
    fn = model.distribution.ff
    if model.direction == "increasing":
        fn = model.distribution.sf
    return np.asarray(fn(model.threshold, loc, model.sigma), dtype=float)


def covariance(model: DestructiveDegradationModel) -> npt.NDArray:
    """The inverse observed information in ``[beta0, beta1, log sigma]``,
    kept while the parameters are as they are."""
    point = _point(model)
    held = model.__dict__.get("_cov_v")
    if held is not None and held[0] == point.tobytes():
        return held[1]
    with np.errstate(all="ignore"):
        H = scale_free_hessian(_neg_ll(model), point)
    cov = safe_inv(0.5 * (H + H.T))
    model.__dict__["_cov_v"] = (point.tobytes(), cov)
    return cov


def _region(model: DestructiveDegradationModel) -> Any:
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    point = _point(model)
    held = model.__dict__.get("_lr_search")
    if held is not None and held.point == point.tobytes():
        return held
    cov = covariance(model)
    search = LikelihoodRegion(
        _neg_ll(model),
        point,
        ["beta0", "beta1", "log_sigma"],
        [(None, None)] * 3,
        set(),
        cov if np.all(np.isfinite(cov)) else None,
        point.tobytes(),
    )
    model.__dict__["_lr_search"] = search
    return search


def z_bounds(
    model: DestructiveDegradationModel,
    t: npt.NDArray,
    method: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The ``method`` bound on ``z`` at each time ``t``: ``[[lower,
    upper], ...]``, one column for one side; ``z`` itself where it is
    infinite (``phi(t)`` at its limit, as ``log t`` at 0), and ``nan``
    where it is not defined."""
    _check(model, "Wald" if method == "wald" else "Likelihood-ratio")
    point = _point(model)
    width = 2 if bound == "two-sided" else 1
    out = np.full((t.size, width), np.nan)
    for i, ti in enumerate(t):
        z = _z(model, float(ti))
        with np.errstate(all="ignore"):
            z_hat = z(point)
        if np.isnan(z_hat):
            continue
        if not np.isfinite(z_hat):
            # phi(t) at its limit (log or 1/t at t = 0): F is 0 or 1 for
            # every parameter value, the estimate's
            out[i] = z_hat
            continue
        if method == "lr":
            out[i] = profile_bounds(_region(model), z, alpha_ci, bound)
            continue
        cov = covariance(model)
        if not np.all(np.isfinite(cov)):
            raise ValueError(
                "The Wald bound needs the inverse observed information, and "
                "this fit's information matrix is singular (the data do not "
                "determine every parameter): use method='lr' or "
                "method='bootstrap'."
            )
        # dz / d(beta0, beta1, log sigma), in closed form
        phi = float(model._phi(np.array([ti]))[0])
        g = np.array([-1.0, -phi, -z_hat * model.sigma]) / model.sigma
        with np.errstate(all="ignore"):
            se = float(np.sqrt(max(g @ cov @ g, 0.0)))
        if bound == "two-sided":
            q = ndtri(1 - alpha_ci / 2)
            out[i] = [z_hat - q * se, z_hat + q * se]
        else:
            q = ndtri(1 - alpha_ci)
            out[i] = [z_hat - q * se if bound == "lower" else z_hat + q * se]
    return out


def cb(
    model: DestructiveDegradationModel,
    t: npt.NDArray,
    on: str,
    method: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``cb`` by ``method``: the bound on ``z`` mapped to ``F``, then to
    ``on``. ``F`` rises with ``z`` for decreasing degradation and falls
    with it for increasing degradation."""
    rising = model.direction == "decreasing"
    # the side of z that gives the side asked for of F, then of on
    side_F = bound
    if on == "sf" and bound != "two-sided":
        side_F = {"lower": "upper", "upper": "lower"}[bound]
    side_z = side_F
    if not rising and bound != "two-sided":
        side_z = {"lower": "upper", "upper": "lower"}[side_F]
    with bound_as_asked(bound):
        zb = z_bounds(model, t, method, alpha_ci, side_z)
    F = _F_of_z(model, zb)
    if bound == "two-sided":
        F = np.sort(F, axis=1)
    else:
        F = F[:, 0]
    if on == "ff":
        return F
    target = float(_h(model)(model.threshold))
    loc = target - zb * model.sigma
    if on == "sf":
        # from the survival itself, as the model's sf is; it falls as F rises
        fn = model.distribution.sf if rising else model.distribution.ff
        sf = np.asarray(fn(model.threshold, loc, model.sigma), dtype=float)
        return np.sort(sf, axis=1) if bound == "two-sided" else sf[:, 0]
    # Hf from the log survival itself, as the model's Hf is, so it stays
    # exact where sf underflows; it rises with F, so its side is F's
    log_sf = model.distribution.log_sf if rising else model.distribution.log_ff
    with np.errstate(divide="ignore"):
        H = 0.0 - np.asarray(
            log_sf(model.threshold, target - zb * model.sigma, model.sigma),
            float,
        )
    return np.sort(H, axis=1) if bound == "two-sided" else H[:, 0]
