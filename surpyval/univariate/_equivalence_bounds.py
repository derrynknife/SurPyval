"""The likelihood-ratio and bootstrap bounds of a fitted
:class:`~surpyval.univariate.equivalence.EquivalenceModel`
(``method="lr"``, ``"bootstrap"`` and ``"bca"`` on ``param_cb``, ``cb``,
``cb_at_usage`` and ``quantile_cb_at_usage``).

**Likelihood ratio.** The profile-likelihood bound at level ``alpha_ci``
on a quantity ``psi`` of the parameters ``(theta, k)`` is
``{psi : 2[l(theta_hat, k_hat) - sup{l : psi(theta, k) = psi}] <= c}``,
``c`` the chi-squared critical value with one degree of freedom (Cox &
Hinkley 1974, section 9.3; Meeker & Escobar 1998, section 8.3 and
Appendix B; Pawitan 2001, section 3.4), found by the one front door,
:func:`surpyval._likelihood_ratio.profile.profile_bounds`, over the
model's likelihood. A parameter (``k`` among them) is its profile walked
out from the estimate to its first crossing of ``c``; ``k >= 0``, and
where the deviance stays below ``c`` down to ``k = 0`` the bound is 0.
``sf``, ``ff`` and ``Hf`` at a combined age, or at an age on the first
clock along a usage path, are one bound on ``log Hf``, and the life
along a path on its log, each the extreme of the function over the
region ``{deviance <= c}`` (Meeker & Escobar 1998, section 8.3.2).

**Bootstrap.** The case bootstrap (Efron 1981; Efron & Tibshirani 1993,
ch. 13; Davison & Hinkley 1997, section 3.5) through
``surpyval._bootstrap``: the units drawn with replacement, each with its
readings on both clocks, censoring and entry, and the model refitted to
each resample from its estimate. The percentile (``"bootstrap"``) and
BCa (``"bca"``) intervals are read from the refits. A refit in which
``k`` runs off to infinity (no finite maximum) has ``k`` at that limit,
``inf`` (``surpyval._bootstrap.at_limit``); its functions are read from
the refit as returned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling, at_limit
from surpyval._function_bounds import (
    Source,
    function_bounds,
    life_scale,
    over_refits,
    past_a_mean,
)
from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.univariate._refit_bounds import RefitBounds

if TYPE_CHECKING:
    from surpyval.univariate.equivalence import EquivalenceModel


def _data(model: EquivalenceModel, kind: str) -> Any:
    d = model.__dict__.get("_data")
    if d is None:
        raise ValueError(
            f"{kind} bounds need the data the model was fitted to, which a "
            "model restored from a dictionary or built from parameters "
            "does not have: refit it, or use the Wald bound "
            "(method='wald')."
        )
    if model.maximum == "no finite maximum":
        a, b = model.clocks
        raise ValueError(
            f"{kind} bounds need a finite maximum of the likelihood, and "
            f"this fit has none (k runs off to infinity: {a} adds nothing "
            f"beside {b}): fit the distribution to {b} alone, or swap the "
            f"clocks (fit({b}, {a})), where the same finding is k = 0."
        )
    return d


# -- likelihood ratio -----------------------------------------------------


def region(model: EquivalenceModel) -> Any:
    """The likelihood-ratio searches over the model's likelihood in
    ``(theta, k)`` (``LikelihoodRegion``), kept while its parameters are
    as they are."""
    from surpyval.univariate.equivalence import _log_lik
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    d = _data(model, "Likelihood-ratio")
    params, at = model._estimated(), model._k_at
    point = np.asarray(model.params, dtype=float).tobytes()
    kept = model.__dict__.get("_lr_search")
    if kept is not None and kept.point == point:
        return kept
    dist = model.dist

    def neg_ll(phi: npt.NDArray) -> float:
        return float(
            -_log_lik(dist, d, list(phi[:at]), phi[at], phi[at + 1 :])
        )

    search = LikelihoodRegion(
        neg_ll,
        params,
        _estimated_names(model),
        [
            *dist.bounds,
            (0, None),
            *([(None, None)] * (params.size - at - 1)),
        ],
        set(),
        None if model._covariance is None else model._estimated_covariance(),
        point,
    )
    model.__dict__["_lr_search"] = search
    return search


def _estimated_names(model: EquivalenceModel) -> list[str]:
    """The parameters' names, less those of coefficients that were not
    estimated."""
    known = np.isfinite(np.asarray(model.params, dtype=float))
    return [q for q, keep in zip(model.parameter_names, known) if keep]


def lr_param_cb(
    model: EquivalenceModel, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``param_cb(method="lr")``: the parameter's profile."""
    return profile_bounds(region(model), name, alpha_ci, bound)


def _lr_function(
    model: EquivalenceModel, psi: Any, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``profile_bounds`` of ``psi(phi)``; the estimate where it is not
    finite there (no spread to bound)."""
    search = region(model)
    with np.errstate(all="ignore"):
        at = float(psi(search.params))
    if not np.isfinite(at):
        return np.full(2 if bound == "two-sided" else 1, at)
    return profile_bounds(search, psi, alpha_ci, bound)


def _without_the_first_clock(model: EquivalenceModel) -> float:
    """The deviance of the fit's limit as ``k`` runs to infinity, where the
    first clock adds nothing and the life on it, at no use of the second,
    is ever longer: infinite where a unit failed (or may have) with nothing
    on the second. Worked out far enough out that it is the limit's to
    1e-9 a unit: the distributions are closed under a change of scale."""
    from surpyval.univariate.equivalence import _profile

    d = _data(model, "Likelihood-ratio")
    if ((d.s == 0) & (d.c != 1)).any():
        return np.inf
    far, _ = _profile(model.dist, d, 1e10 * d.k_ref())
    return float(2.0 * (-model._neg_ll - far))


def _open_above(
    model: EquivalenceModel, rate: npt.NDArray, alpha_ci: float, bound: str
) -> npt.NDArray:
    """Which of the lives at the rates of use ``rate`` have no upper
    likelihood-ratio bound: those at a rate of 0, where the region runs on
    to an infinite ``k``. A search for the end of one stopped where the
    arithmetic did, at 6e13 on one processor and at infinity on another."""
    at_none = np.asarray(rate, dtype=float) == 0.0
    alpha_ci, side = signed_side(alpha_ci, bound)
    if side == "lower" or not at_none.any():
        return np.zeros(at_none.shape, dtype=bool)
    inside = _without_the_first_clock(model) < critical_value(alpha_ci, side)
    return at_none & inside


def lr_sf_band(
    model: EquivalenceModel,
    t: npt.NDArray,
    rate: npt.NDArray | None,
    on: str,
    alpha_ci: float,
    bound: str,
    Z: Any = None,
) -> npt.NDArray:
    """``cb`` (``rate`` None: ``t`` combined ages) or ``cb_at_usage``
    (``t`` ages on the first clock at ``rate``) by the likelihood ratio:
    one bound on ``log Hf`` at the combined age, mapped to ``on``."""
    dist = model.dist
    side = bound
    if on == "sf" and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]
    rows = []
    at, covariates = model._k_at, model._rows(Z, t.size)
    for i, x in enumerate(t):
        r = 0.0 if rate is None else float(rate[i])

        def psi(
            phi: npt.NDArray,
            x: float = float(x),
            r: float = r,
            z: npt.NDArray = covariates[i],
        ) -> float:
            T = x * (1.0 + phi[at] * r) * np.exp(z @ phi[at + 1 :])
            return float(np.log(-dist.log_sf(T, *phi[:at])))

        with bound_as_asked(bound):
            rows.append(_lr_function(model, psi, alpha_ci, side))
    H = np.exp(np.array(rows, dtype=float))
    if on == "sf":
        return np.exp(-H[:, ::-1])
    if on == "ff":
        return -np.expm1(-H)
    return H


def lr_life_band(
    model: EquivalenceModel,
    p: npt.NDArray,
    rate: npt.NDArray,
    alpha_ci: float,
    bound: str,
    Z: Any = None,
) -> npt.NDArray:
    """``quantile_cb_at_usage`` by the likelihood ratio: the life
    ``qf(p) / (1 + k rate)`` on its log, less the covariates' part."""
    dist = model.dist
    rows = []
    at, covariates = model._k_at, model._rows(Z, p.size)
    open_above = _open_above(model, rate, alpha_ci, bound)
    for prob, r, z, endless in zip(p, rate, covariates, open_above):

        def psi(
            phi: npt.NDArray,
            prob: float = float(prob),
            r: float = float(r),
            z: npt.NDArray = z,
        ) -> float:
            q = float(dist.qf(prob, *phi[:at]))
            return float(np.log(q) - np.log1p(phi[at] * r) - z @ phi[at + 1 :])

        if not endless:
            rows.append(_lr_function(model, psi, alpha_ci, bound))
        elif bound == "two-sided":
            lower = _lr_function(model, psi, alpha_ci / 2.0, "lower")
            rows.append(np.append(lower, np.inf))
        else:
            rows.append(np.array([np.inf]))
    return np.exp(np.array(rows, dtype=float))


# -- bootstrap ------------------------------------------------------------


def _resampling(model: EquivalenceModel) -> Resampling:
    from surpyval.univariate.equivalence import EquivalenceFitter, _refit
    from surpyval.univariate.regression._aliasing import collect_aliased

    d = _data(model, "Bootstrap")
    fitter = EquivalenceFitter(model.dist)
    init = model._estimated()

    def refit(resample: Resample) -> Any:
        # (a covariate that a resample can't tell from the others is not
        # warned of: its coefficient is nan in that refit)
        with collect_aliased():
            return _refit(fitter, d.resample(resample.counts), init)

    return Resampling(d.n, refit)


def refit_bounds(model: EquivalenceModel) -> RefitBounds:
    """The case bootstrap of ``model``, kept while its parameters are as
    they are."""
    _data(model, "Bootstrap")
    point = np.asarray(model.params, dtype=float)
    kept = model.__dict__.get("_refit_bounds")
    if kept is not None and kept.point == point.tobytes():
        return kept
    out = RefitBounds(
        lambda: _resampling(model), point, alternative="method='lr'"
    )
    model.__dict__["_refit_bounds"] = out
    return out


def _params(fit: EquivalenceModel) -> npt.NDArray:
    """A refit's parameters, ``k`` at its limit where it ran off."""
    params = np.asarray(fit.params, dtype=float)
    if fit.maximum == "no finite maximum":
        return at_limit(params, [fit._k_at])
    return params


def boot(
    model: EquivalenceModel,
    kind: str,
    value: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The ``kind`` interval of ``value(fit)`` over the refits, about its
    value at the model, with the one warning about the refits."""
    rb = refit_bounds(model)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='lr', which needs no refits"
    )
    return rb.interval(
        kind,
        value,
        value(model),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
    )


def _pace(fit: EquivalenceModel, z: npt.NDArray) -> Any:
    """How many times as fast units with the covariates ``z`` (those the
    model estimated) age by a refit. A coefficient that its resample can't
    tell is ``nan``: a value that needs it is too."""
    if not z.shape[1]:
        return 1.0
    beta = fit.coefficients
    used = np.where(z != 0, z * beta, 0.0)
    return np.exp(np.sum(used, axis=1))


def boot_param_cb(
    model: EquivalenceModel,
    i: int,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``param_cb(method=kind)``: the refits' parameter ``i`` (of the
    parameters that were estimated, which the refits have alone)."""
    place = int(np.sum(np.isfinite(np.asarray(model.params, float)[:i])))
    cb = boot(
        model,
        kind,
        lambda f: [_params(f)[place]],
        alpha_ci,
        bound,
        n_boot,
        random_state,
    )
    return np.atleast_1d(cb[0])


def boot_sf_band(
    model: EquivalenceModel,
    t: npt.NDArray,
    rate: npt.NDArray | None,
    on: str,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    Z: Any = None,
) -> npt.NDArray:
    """``cb`` / ``cb_at_usage`` by the bootstrap: one interval on ``Hf``
    at the combined age, mapped to ``on``."""
    side = bound
    if on == "sf" and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]

    z = model._rows(Z, t.size)

    def value(f: EquivalenceModel) -> Any:
        T = t if rate is None else t * (1.0 + f.k * rate)
        return f._base.Hf(T * _pace(f, z))

    H = boot(model, kind, value, alpha_ci, side, n_boot, random_state)
    with np.errstate(over="ignore"):
        if on == "sf":
            return np.exp(-(H[..., ::-1] if bound == "two-sided" else H))
        if on == "ff":
            return -np.expm1(-H)
    return H


def boot_life_band(
    model: EquivalenceModel,
    p: npt.NDArray,
    rate: npt.NDArray,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    Z: Any = None,
) -> npt.NDArray:
    """``quantile_cb_at_usage`` by the bootstrap: the refits' lives
    along the path."""
    z = model._rows(Z, p.size)

    def value(f: EquivalenceModel) -> Any:
        life = np.asarray(f._base.qf(p), dtype=float)
        return life / (1.0 + f.k * rate) / _pace(f, z)

    return boot(
        model,
        kind,
        value,
        alpha_ci,
        bound,
        n_boot,
        random_state,
    )


# -- the mean life --------------------------------------------------------


def mean_life_band(
    model: EquivalenceModel,
    rate: npt.NDArray,
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    Z: Any = None,
) -> npt.NDArray:
    """``mean_cb_at_usage``: the mean combined life over ``1 + k rate``
    and the covariates' pace, by each method
    (:mod:`surpyval._function_bounds`); an infinite mean is an ordinary
    point of its scale but for the Wald bound's."""
    dist, k = model.dist, model._k_at
    z = model._rows(Z, rate.size)
    # (the parameters without the coefficients the fit could not tell)
    kept = np.r_[
        np.arange(k + 1),
        k + 1 + np.flatnonzero(np.isfinite(model.coefficients)),
    ]

    def mean(phi: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
        # (a coefficient that a resample can't tell matters where used)
        pace = np.exp(np.sum(np.where(z[at] != 0, z[at] * phi[k + 1 :], 0), 1))
        return float(dist.mean(*phi[:k])) / (1.0 + phi[k] * rate[at]) / pace

    def past(phi: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
        if phi[k] == np.inf:  # (a mean of 0: a refit whose k ran off)
            return np.zeros(at.size)
        far = past_a_mean(lambda t: dist.Hf(t, *phi[:k]))
        return np.full(at.size, far)

    names = [f"rate {r:g}" for r in rate]

    def bounds(rows: npt.NDArray, alpha_ci: float, bound: str) -> npt.NDArray:
        return function_bounds(
            Source(
                model._estimated(),
                model._estimated_covariance,
                lambda: region(model),
                over_refits(
                    lambda: refit_bounds(model), lambda fit: _params(fit)[kept]
                ),
            ),
            lambda phi, at: mean(phi, rows[at]),
            rows.size,
            life_scale(method, 0.0, float(np.ravel(model._base.qf(0.5))[0])),
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            [names[i] for i in rows],
            past,
        )

    every = np.arange(rate.size)
    if method != "lr":
        return bounds(every, alpha_ci, bound)
    endless = _open_above(model, rate, alpha_ci, bound)
    out = np.full(
        (rate.size, 2) if bound == "two-sided" else rate.size, np.inf
    )
    if not endless.all():
        out[~endless] = bounds(every[~endless], alpha_ci, bound)
    if endless.any() and bound == "two-sided":
        out[endless, 0] = bounds(every[endless], alpha_ci / 2.0, "lower")
    return out
