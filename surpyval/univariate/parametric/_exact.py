"""Exact (closed-form) intervals of the one-parameter families whose data
give a pivot with a known law (``method="exact"``, #1639).

- *Exponential*, *Rayleigh*, and *Weibull with its shape fixed*: with
  ``sf(x) = exp(-(x / theta)^k)`` (``k = 1``, ``2`` and ``beta``; ``theta``
  is ``1 / lambda``, ``sigma sqrt(2)`` and ``alpha``), each
  ``(x / theta)^k`` is a standard exponential, so for complete data and
  for type II censored data (every censored unit at the ``r``-th, and
  largest, failure)

  .. math::  2 S / \\theta^k \\sim \\chi^2_{2r}, \\qquad S = \\sum x^k,

  the sum over every unit, failed or censored (Epstein and Sobel 1953;
  Lawless 2003, section 3.5; Meeker and Escobar 1998, section 7.6; the
  Rayleigh, Johnson, Kotz and Balakrishnan 1994, chapter 18). Type I
  data (every censored unit at one time above the last failure) have no
  exact interval: the number of failures is random and the total time
  on test is not a pivot.
- *Poisson*: the total count ``K`` of ``N`` complete counts is
  Poisson(``N mu``), and Garwood's (1936) interval inverts its two
  tails: ``chi2_{alpha}(2K) / 2N`` and ``chi2_{1-alpha}(2K + 2) / 2N``,
  with 0 below where ``K = 0``, the two-sided interval of
  :func:`~surpyval.poisson_rate_bounds`.

Each family is ordered stochastically in its parameter, and every
function bounded here (``sf``, ``ff``, ``Hf``, ``hf``, the quantiles,
the mean, the mean residual life, the restricted mean and the
conditional survival) is monotone in it (the hazard is, by the families'
monotone likelihood ratio, and so are the conditional survival and the
mean residual life, which follow the hazard's order). So the interval of
the parameter carries through: a bound of a function is the function at
the parameter's bound (Lehmann and Romano 2005, section 3.5). The
density is not monotone in the parameter, and has no exact bound here.
"""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np

#: The families with an exact interval here, and ``k``: the power of
#: ``x / theta`` in ``-log sf`` (``None``: the shape, fixed at fit time),
#: or ``"poisson"``.
FAMILIES: dict[str, Any] = {
    "Exponential": 1.0,
    "Rayleigh": 2.0,
    "Weibull": None,
    "Poisson": "poisson",
}

#: The use an exact refusal of the data names.
USE = "method='lr'"


def refusal(model: Any) -> str | None:
    """Why ``model`` (not its data) has no exact interval here, or
    ``None`` where it has one."""
    name = model.dist.name
    if name not in FAMILIES:
        return "no closed-form (exact) interval is built for it"
    if model.data is None:
        return (
            "it is computed from the data the model was fitted to, which "
            "this model does not have (fit it, or save it with "
            "to_dict(with_data=True))"
        )
    if model.method != "MLE":
        return (
            "it is built for a maximum-likelihood fit (how='MLE'), whose "
            "estimate it holds"
        )
    if not model._plain():
        return (
            "an offset, limited-failure proportion, zero-inflation fraction "
            "or hazard ratio is a second parameter, and no closed-form "
            "(exact) interval is built with one"
        )
    fixed = model._user_fixed_idx()
    if name == "Weibull":
        if model.param_map["beta"] not in fixed:
            return (
                "with its shape estimated, no closed-form (exact) interval "
                "is built for it (with the shape fixed, fit(x, "
                "fixed={'beta': ...}), it has one)"
            )
        fixed = fixed - {model.param_map["beta"]}
    if fixed:
        return (
            "its parameter was fixed at fit time, so it is known and has "
            "no interval to build"
        )
    return None


def offers(model: Any) -> bool:
    return model.dist.name in FAMILIES and refusal(model) is None


def _refuse(what: str, reason: str, use: str = USE) -> ValueError:
    """``what`` is ``"<model>.<bound method>"``."""
    return ValueError(
        f"{what}(method='exact') has no exact bound for these data: "
        f"{reason}. Use {use}."
    )


def _rows(model: Any, what: str) -> tuple:
    """The data as ``x, c, n`` (counts), with the refusals of data that
    are not right censored at most, untruncated and unweighted."""
    if model.weighted:
        raise _refuse(
            what,
            "the fit has weights 'w', and the pivot is of counts",
            "method='wald' (the robust covariance)",
        )
    d = model.data
    x = np.asarray(d["x"], dtype=float)
    c = np.asarray(d["c"], dtype=int)
    n = np.asarray(d["n"], dtype=float)
    t = np.asarray(d["t"], dtype=float).reshape(-1, 2)
    if x.ndim != 1 or not np.isin(c, (0, 1)).all():
        raise _refuse(what, "some rows are left or interval censored")
    if np.isfinite(t).any():
        raise _refuse(what, "some rows are truncated")
    return x, c, n


def _chi2_design(model: Any, what: str) -> tuple:
    """``(M, S, r, k)``: the scale ``M`` (the largest time), the total
    ``S = sum n (x / M)^k``, the failures ``r`` and the power ``k``, for
    complete or type II censored data; else a refusal saying why."""
    x, c, n = _rows(model, what)
    k = FAMILIES[model.dist.name]
    if k is None:
        k = float(model.params[model.param_map["beta"]])
    failed = c == 0
    r = float(n[failed].sum())  # (at least 1: a fit needs a failure)
    last = x[failed].max()
    stops = np.unique(x[~failed])
    if stops.size == 1 and stops[0] > last:
        raise _refuse(
            what,
            f"they are type I censored (every censored unit at {stops[0]:g}, "
            "after the last failure), so the number of failures is random "
            "and 2 S / theta^k is not chi-square; no exact interval exists "
            "(Lawless 2003, section 3.5.2; Meeker and Escobar 1998, section "
            "7.6)",
            "method='lr', or surpyval.test_planning.demonstrated_mtbf for "
            "the conservative handbook bound on 2r + 2 degrees of freedom",
        )
    if stops.size and not (stops.size == 1 and stops[0] == last):
        raise _refuse(
            what,
            "the exact interval is for complete or type II censored data "
            "(every censored unit at the last failure), and these are "
            "censored at other times",
        )
    M = float(x.max())
    S = float(np.sum(n * (x / M) ** k))
    return M, S, r, k


def _poisson_design(model: Any, what: str) -> tuple:
    """``(K, N)``: the total count and the number of counts, for complete
    counts; else a refusal."""
    x, c, n = _rows(model, what)
    if (c != 0).any():
        raise _refuse(
            what,
            "Garwood's interval is for complete counts, and some are "
            "right censored",
        )
    return float(np.sum(n * x)), float(n.sum())


def _at(model: Any, params: Any) -> Any:
    """``model`` with other parameters (an end of an interval, possibly
    the edge 0 of the Poisson mean, which ``with_params`` refuses), its
    cached mean dropped."""
    out = copy(model)
    out.params = np.asarray(params, dtype=float)
    vars(out).pop("_mean", None)
    return out


def ends(model: Any, alpha: float, what: str) -> tuple:
    """The stochastically smaller and larger models at the ends of the
    parameter's exact interval with tail probability ``alpha`` on each
    side (the two one-sided ``1 - alpha`` bounds)."""
    from scipy.stats import chi2

    what = f"{model.dist.name}.{what}"
    if model.dist.name == "Poisson":
        K, N = _poisson_design(model, what)
        if K == 0 and what.endswith(("mrl_cb", "cs_cb")):
            raise _refuse(
                what,
                "with no events the lower end of the mean is 0, where "
                "every count is 0 and a function given a count above one "
                "is not defined (only its limit is, which is not built)",
            )
        low = chi2.ppf(alpha, 2 * K) / (2 * N) if K > 0 else 0.0
        high = chi2.ppf(1 - alpha, 2 * K + 2) / (2 * N)
        return _at(model, [low]), _at(model, [high])
    M, S, r, k = _chi2_design(model, what)

    def at(q: float) -> Any:
        theta = M * (2 * S / q) ** (1 / k)
        if model.dist.name == "Exponential":
            return _at(model, [1 / theta])
        if model.dist.name == "Rayleigh":
            return _at(model, [theta / np.sqrt(2)])
        params = np.array(model.params, dtype=float)
        params[model.param_map["alpha"]] = theta
        return _at(model, params)

    return at(chi2.ppf(1 - alpha, 2 * r)), at(chi2.ppf(alpha, 2 * r))


def bound(
    model: Any,
    value_of: Any,
    alpha_ci: float,
    bound: str,
    what: str,
    rising: bool = True,
) -> np.ndarray:
    """The exact bound of ``value_of(m)``, a function of the model
    monotone in its parameter: rising with the lifetimes' (or counts')
    size (``rising``), else falling. Two-sided bounds put ``[lower,
    upper]`` on a last axis; a one-sided bound has the value's shape."""
    from surpyval.utils.linalg import bound_signs

    alpha, _ = bound_signs(alpha_ci, bound)
    small, large = ends(model, alpha, what)
    low_m, high_m = (small, large) if rising else (large, small)
    with np.errstate(all="ignore"):
        if bound == "lower":
            return np.asarray(value_of(low_m), dtype=float)
        if bound == "upper":
            return np.asarray(value_of(high_m), dtype=float)
        lower = np.asarray(value_of(low_m), dtype=float)
        upper = np.asarray(value_of(high_m), dtype=float)
    return np.stack([lower, upper], axis=-1)


#: Whether each parameter rises with the size of the lifetimes (counts).
PARAM_RISING = {
    "failure_rate": False,
    "sigma": True,
    "alpha": True,
    "beta": True,  # (fixed: the interval is the value)
    "mu": True,
}

#: Whether each function of ``cb`` rises with the lifetimes' size.
ON_RISING = {"sf": True, "ff": False, "Hf": False, "hf": False}
