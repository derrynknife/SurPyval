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

from surpyval.utils.aliases import canonical_name, ours_behind, own_name

#: The families with an exact interval here, and ``k``: the power of
#: ``x / theta`` in ``-log sf`` (``None``: the shape, fixed at fit time),
#: or ``"poisson"``.
FAMILIES: dict[str, Any] = {
    "Exponential": 1.0,
    "Rayleigh": 2.0,
    "Weibull": None,
    "Poisson": "poisson",
    "Uniform": "two",
    "Normal": "two",
    "LogNormal": "two",
    "Gumbel": "lawless",
}

#: The use an exact refusal of the data names.
USE = "method='lr'"


def refusal(model: Any) -> str | None:
    """Why ``model`` (not its data) has no exact interval here, or
    ``None`` where it has one."""
    name = own_name(model.dist)
    if not name and canonical_name(ours_behind(model.dist)) in FAMILIES:
        return (
            "it is built for SurPyval's own distribution, and this one is a "
            "distribution of your own"
        )
    if name not in FAMILIES or model.dist._own_law():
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
    # (a Weibull with its shape fixed is a one-parameter family)
    one = name == "Weibull" and model.param_map["beta"] in fixed
    if one:
        fixed = fixed - {model.param_map["beta"]}
    two = name in TWO_PARAMETER or name == "Gumbel"
    if fixed and (two or (name == "Weibull" and not one)):
        return (
            "a parameter was fixed at fit time, and no closed-form (exact) "
            "interval is built with one fixed"
        )
    if fixed:
        return (
            "its parameter was fixed at fit time, so it is known and has "
            "no interval to build"
        )
    return None


def offers(model: Any) -> bool:
    return own_name(model.dist) in FAMILIES and refusal(model) is None


def data_allow(model: Any) -> bool:
    """Whether the data of a fit that has exact intervals
    (:func:`offers`) allow one: complete, or type II censored where the
    family's takes that. A refusal of another ``method`` lists
    ``'exact'`` only where they do."""
    try:
        if _is_lawless(model):
            _lawless_rows(model, "")
        elif own_name(model.dist) in TWO_PARAMETER:
            _complete(model, "")
        elif own_name(model.dist) == "Poisson":
            _poisson_design(model, "")
        else:
            _chi2_design(model, "")
    except ValueError:
        return False
    return True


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
    k = FAMILIES[own_name(model.dist)]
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
    if own_name(model.dist) == "Poisson":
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
        if own_name(model.dist) == "Exponential":
            return _at(model, [1 / theta])
        if own_name(model.dist) == "Rayleigh":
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

    if own_name(model.dist) in TWO_PARAMETER or _is_lawless(model):
        raise two_parameter_refusal(
            model,
            what,
            "it is a function of both parameters with no pivot of its "
            "own, and no closed-form (exact) interval is built for it",
        )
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


# -- the two-parameter families: Uniform, Normal, LogNormal (#1639 b) --------

#: The families of two parameters with exact intervals on complete data.
TWO_PARAMETER = ("Uniform", "Normal", "LogNormal")


def _complete(model: Any, what: str) -> np.ndarray:
    """The values of complete data, each repeated by its count (at least
    two distinct); else a refusal."""
    what = f"{model.dist.name}.{what}"
    x, c, n = _rows(model, what)
    if (c != 0).any():
        raise _refuse(
            what,
            "its exact interval is for complete data, and some rows are "
            "censored",
        )
    values = np.repeat(x, n.astype(int))
    if np.unique(values).size < 2:
        raise _refuse(what, "it needs at least two distinct values")
    return values


def _uniform_quantile(model: Any, p: Any, alpha: float, what: str) -> tuple:
    """The one-sided ``1 - alpha`` bounds of a Uniform's ``qf(p)``.

    The spacings of a uniform sample of ``m`` are exchangeable, Dirichlet
    (1, ..., 1) (David and Nagaraja 2003, section 6.4), so with
    ``R = X(m) - X(1)``,

    .. math:: \\frac{q_p - p X_{(m)} - (1 - p) X_{(1)}}{R}
              = \\frac{p E_1 - (1 - p) E_2}{G},

    ``E_1``, ``E_2`` standard exponential and ``G`` Gamma(``m - 1``), all
    independent: a pivot, whose distribution function is
    ``1 - p (1 + y / p)^-(m - 1)`` above 0 and ``(1 - p)(1 - y / (1 -
    p))^-(m - 1)`` below. At ``p = 0`` and 1 it is the end's pivot,
    ``(X(1) - a) / R = V / (1 - V)`` with ``V`` Beta(1, ``m - 1``)
    (Lehmann and Romano 2005, section 3.5)."""
    x = _complete(model, what)
    p = np.asarray(p, dtype=float)
    q = 1.0 - p
    k = 1.0 / (x.size - 1)
    lo, hi = float(x.min()), float(x.max())

    def y(pi: float) -> Any:
        with np.errstate(divide="ignore", invalid="ignore"):
            above = p * ((p / (1.0 - pi)) ** k - 1.0)
            below = -q * ((q / pi) ** k - 1.0)
        return np.where(pi >= q, above, below)

    centre = p * hi + q * lo
    return centre + (hi - lo) * y(alpha), centre + (hi - lo) * y(1 - alpha)


def _normal_sample(model: Any, what: str) -> tuple:
    """``(mean, s, m)`` of the data (of their logs for a LogNormal), ``s``
    on ``m - 1`` degrees of freedom."""
    x = _complete(model, what)
    if own_name(model.dist) == "LogNormal":
        x = np.log(x)
    return float(x.mean()), float(x.std(ddof=1)), x.size


def _normal_quantile(model: Any, p: Any, alpha: float, what: str) -> tuple:
    """The one-sided ``1 - alpha`` bounds of a (Log)Normal's ``qf(p)``:
    ``sqrt(m) (xbar - x_p) / s`` is noncentral t on ``m - 1`` degrees of
    freedom with noncentrality ``-z_p sqrt(m)`` (Owen 1968; Meeker, Hahn
    and Escobar 2017, section 4.4); at ``p = 0.5`` it is Student's t."""
    from scipy.stats import nct, norm

    mean, s, m = _normal_sample(model, what)
    delta = -norm.ppf(np.asarray(p, dtype=float)) * np.sqrt(m)
    lower = mean - s * nct.ppf(1 - alpha, m - 1, delta) / np.sqrt(m)
    upper = mean - s * nct.ppf(alpha, m - 1, delta) / np.sqrt(m)
    if own_name(model.dist) == "LogNormal":
        return np.exp(lower), np.exp(upper)
    return lower, upper


def _quantile_ends(model: Any, p: Any, alpha: float, what: str) -> tuple:
    if own_name(model.dist) == "Uniform":
        return _uniform_quantile(model, p, alpha, what)
    return _normal_quantile(model, p, alpha, what)


def _ff_ends(model: Any, x: Any, alpha: float, what: str) -> tuple:
    """The one-sided ``1 - alpha`` bounds of ``ff(x)``: the inverses of
    the quantile bounds, which rise with ``p`` (``F(x) >= p_L`` exactly
    when the upper bound of the quantile at ``F(x)`` is at or above
    ``x``). For the (Log)Normal the bounds returned are of ``F``'s
    normal score, ``norm.ppf(F(x))``, from the noncentrality at which the
    observed ``sqrt(m) (xbar - x) / s`` is at its ``1 - alpha`` or
    ``alpha`` noncentral t quantile (Owen 1968), so that ``sf`` and
    ``Hf`` are formed on the survival side and keep their digits in the
    upper tail."""
    from scipy.optimize import brentq
    from scipy.stats import nct, norm

    x = np.atleast_1d(np.asarray(x, dtype=float))
    lower, upper = np.full(x.shape, np.nan), np.full(x.shape, np.nan)
    if own_name(model.dist) == "Uniform":

        def end(i: int, xi: float) -> float:
            # the p at which the bound i (0 lower, 1 upper) of qf is xi
            def gap(p: float) -> float:
                return float(_uniform_quantile(model, p, alpha, what)[i]) - xi

            if gap(0.0) >= 0:
                return 0.0
            if gap(1.0) <= 0:
                return 1.0
            return brentq(
                gap, 0.0, 1.0, xtol=1e-300, rtol=4 * np.finfo(float).eps
            )

        for j, xi in enumerate(x):
            if np.isinf(xi):
                lower[j] = upper[j] = float(xi > 0)
            elif np.isfinite(xi):
                lower[j], upper[j] = end(1, xi), end(0, xi)
        return lower, upper
    mean, s, m = _normal_sample(model, what)
    if own_name(model.dist) == "LogNormal":
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(x <= 0, -np.inf, np.log(np.where(x > 0, x, np.nan)))

    def delta_at(t0: float, prob: float) -> float:
        # nct.cdf(t0, m - 1, delta) falls from 1 to 0 as delta rises
        def gap(d: float) -> float:
            return float(nct.cdf(t0, m - 1, d)) - prob

        # The bracket starts at the normal approximation of the
        # noncentral t (mean delta, variance 1 + delta^2 / 2(m - 1)):
        # scipy's nct.cdf is nan far from the root.
        sd = np.sqrt(1.0 + t0**2 / (2.0 * (m - 1)))
        start, step = t0 - norm.ppf(prob) * sd, 0.25 * sd
        low, high = start - step, start + step
        for _ in range(64):
            if gap(low) >= 0 and gap(high) <= 0:
                try:
                    return brentq(
                        gap,
                        low,
                        high,
                        xtol=1e-12,
                        rtol=4 * np.finfo(float).eps,
                    )
                except ValueError:  # (a nan inside the bracket)
                    break
            step *= 2.0
            low, high = start - step, start + step
        raise ValueError(
            f"{model.dist.name}.cb(method='exact') could not bound F at a "
            f"time whose statistic is {t0:g}: the noncentral t "
            "distribution function is not finite there (scipy). Use "
            "method='lr'."
        )

    # The bounds on z_F(x) = -delta / sqrt(m), F's normal score: F is
    # norm.cdf of it, and sf norm.sf of it, each on its own side.
    for j, xj in enumerate(x):
        if np.isinf(xj):
            lower[j] = upper[j] = xj
        elif np.isfinite(xj):
            t0 = np.sqrt(m) * (mean - xj) / s
            lower[j] = -delta_at(t0, alpha) / np.sqrt(m)
            upper[j] = -delta_at(t0, 1 - alpha) / np.sqrt(m)
    return lower, upper


def _sigma_ends(model: Any, alpha: float, what: str) -> tuple:
    """``(m - 1) s^2 / sigma^2`` is chi-square on ``m - 1``."""
    from scipy.stats import chi2

    _, s, m = _normal_sample(model, what)
    return (
        s * np.sqrt((m - 1) / chi2.ppf(1 - alpha, m - 1)),
        s * np.sqrt((m - 1) / chi2.ppf(alpha, m - 1)),
    )


def _sides(ends: Any, alpha_ci: float, bound: str) -> np.ndarray:
    """``ends(alpha) -> (lower, upper)`` as a bound method returns it."""
    from surpyval.utils.linalg import bound_signs

    alpha, _ = bound_signs(alpha_ci, bound)
    with np.errstate(all="ignore"):
        lower, upper = (np.asarray(e, dtype=float) for e in ends(alpha))
    if bound == "lower":
        return lower
    if bound == "upper":
        return upper
    return np.stack([lower, upper], axis=-1)


def built_for(model: Any, name: str) -> bool:
    """Whether the bound method ``name`` has an exact interval, on a fit
    that has them (:func:`offers`): every one of a family of one
    parameter; a parameter, a probability and a quantile of one of two, and
    the mean where it is the median (the others refuse it,
    :func:`two_parameter_refusal`)."""
    lawless = _is_lawless(model)
    if not (lawless or own_name(model.dist) in TWO_PARAMETER):
        return True
    if name == "mean_cb":
        return not lawless and own_name(model.dist) != "LogNormal"
    return name in ("param_cb", "cb", "quantile_cb")


def two_parameter_refusal(model: Any, what: str, why: str) -> ValueError:
    use = "method='lr'"
    if own_name(model.dist) != "Uniform":
        use += " or method='wald'"
    return ValueError(
        f"{model.dist.name}.{what}, method='exact', has no exact bound: "
        f"{why}. Use {use}."
    )


def param_cb(model: Any, name: str, alpha_ci: float, side: str) -> Any:
    """``param_cb(method="exact")``; ``side`` is its ``bound``."""
    if _is_lawless(model):
        return np.atleast_1d(
            _sides(lambda a: _lawless_param(model, name, a), alpha_ci, side)
        )
    if own_name(model.dist) not in TWO_PARAMETER:
        idx = model.dist.param_map[name]
        return np.atleast_1d(
            bound(
                model,
                lambda m: m.params[idx],
                alpha_ci,
                side,
                "param_cb",
                PARAM_RISING[name],
            )
        )
    ends_of: Any
    if name == "sigma":

        def ends_of(a: float) -> tuple:
            return _sigma_ends(model, a, "param_cb")

    elif own_name(model.dist) == "Uniform":
        p = 0.0 if name == "a" else 1.0

        def ends_of(a: float) -> tuple:
            return _uniform_quantile(model, p, a, "param_cb")

    else:
        # mu: the median (Student's t), on the log scale for a LogNormal

        def ends_of(a: float) -> tuple:
            low, high = _normal_quantile(model, 0.5, a, "param_cb")
            if own_name(model.dist) == "LogNormal":
                return np.log(low), np.log(high)
            return low, high

    return np.atleast_1d(_sides(ends_of, alpha_ci, side))


def quantile_cb(model: Any, probs: Any, alpha_ci: float, side: str) -> Any:
    """``quantile_cb(method="exact")``."""
    if _is_lawless(model):
        w = np.log(-np.log1p(-np.asarray(probs, dtype=float)))
        return _sides(
            lambda a: _lawless_y(model, w, a, "quantile_cb"), alpha_ci, side
        )
    if own_name(model.dist) not in TWO_PARAMETER:
        return bound(
            model, lambda m: m.qf(probs), alpha_ci, side, "quantile_cb"
        )
    return _sides(
        lambda a: _quantile_ends(model, probs, a, "quantile_cb"),
        alpha_ci,
        side,
    )


def mean_cb(model: Any, alpha_ci: float, side: str) -> Any:
    """``mean_cb(method="exact")``: a Uniform's and a Normal's mean is
    their median."""
    if _is_lawless(model):
        raise two_parameter_refusal(
            model,
            "mean_cb",
            "no closed-form (exact) interval is built for the mean",
        )
    if own_name(model.dist) == "LogNormal":
        raise two_parameter_refusal(
            model,
            "mean_cb",
            "no closed-form exact interval exists for the mean "
            "exp(mu + sigma^2 / 2): Land's (1971) exact interval inverts a "
            "conditional test numerically, and is not built",
        )
    if own_name(model.dist) not in TWO_PARAMETER:
        return bound(model, lambda m: m.mean(), alpha_ci, side, "mean_cb")
    return quantile_cb(model, 0.5, alpha_ci, side)


def cb(model: Any, t: Any, on: str, alpha_ci: float, side: str) -> Any:
    """``cb(method="exact")``: the function at the ends of the
    parameter's exact interval, or, for two parameters, ``ff`` from the
    inverted quantile bounds and ``sf`` and ``Hf`` from it."""
    on = {"F": "ff", "R": "sf"}.get(on, on)
    if on == "df":
        raise ValueError(
            f"{model.dist.name}.cb(on='df', method='exact'): the density "
            "is not monotone in the parameter, so the ends of the "
            "parameter's exact interval do not bound it. Use method='lr'."
        )
    if on == "hf" and (
        own_name(model.dist) in TWO_PARAMETER or _is_lawless(model)
    ):
        raise two_parameter_refusal(
            model,
            "cb(on='hf')",
            "no closed-form (exact) interval is built for the hazard of "
            "a family of two parameters",
        )
    if _is_lawless(model):

        def from_w(a: float) -> tuple:
            low, high = _lawless_log_Hf(model, t, a, "cb")
            if on == "Hf":
                return np.exp(low), np.exp(high)
            if on == "sf":
                return np.exp(-np.exp(high)), np.exp(-np.exp(low))
            return -np.expm1(-np.exp(low)), -np.expm1(-np.exp(high))

        return _sides(from_w, alpha_ci, side)
    if own_name(model.dist) not in TWO_PARAMETER:
        return bound(
            model,
            lambda m: getattr(m, on)(t),
            alpha_ci,
            side,
            "cb",
            ON_RISING[on],
        )

    def ends_of(a: float) -> tuple:
        # (_ff_ends gives probabilities for the Uniform, normal scores
        # for the (Log)Normal: see its docstring)
        low, high = _ff_ends(model, t, a, "cb")
        if own_name(model.dist) != "Uniform":
            # (normal scores: sf and Hf from the survival side)
            from scipy.stats import norm

            if on == "ff":
                return norm.cdf(low), norm.cdf(high)
            if on == "sf":
                return norm.sf(high), norm.sf(low)
            return -norm.logsf(low), -norm.logsf(high)
        if on == "ff":
            return low, high
        if on == "sf":
            return 1 - high, 1 - low
        return -np.log1p(-low), -np.log1p(-high)

    return _sides(ends_of, alpha_ci, side)


# -- Lawless's conditional intervals: Weibull and Gumbel (#1639 c) -----------


def _is_lawless(model: Any) -> bool:
    """A Gumbel, or a Weibull with its shape estimated."""
    if own_name(model.dist) == "Gumbel":
        return True
    return own_name(model.dist) == "Weibull" and not model._user_fixed_idx()


def _lawless_rows(model: Any, what: str) -> tuple:
    """``(x, n, failed)`` of complete or type II censored data; else a
    refusal."""
    what = f"{model.dist.name}.{what}"
    x, c, n = _rows(model, what)
    failed = c == 0
    stops = np.unique(x[~failed])
    if stops.size and not (stops.size == 1 and stops[0] == x[failed].max()):
        raise _refuse(
            what,
            "Lawless's conditional interval is exact for complete or type "
            "II censored data (every censored unit at the last failure), "
            "and these are censored at other times (with type I censoring "
            "it is approximate, Lawless 2003, section 5.2.3, and not built)",
        )
    return x, n, failed


def _lawless(model: Any, what: str) -> tuple:
    """``(law, u_hat, b_hat)``: the conditional law of the pivots given
    the ancillaries (:class:`._lawless.Conditional`) and the estimates of
    the extreme value location and scale (of ``log x`` for a Weibull),
    for complete or type II censored data; else a refusal."""
    from ._lawless import Conditional

    x, n, failed = _lawless_rows(model, what)
    if own_name(model.dist) == "Weibull":
        y = np.log(x)
        u_hat = float(np.log(model.params[model.param_map["alpha"]]))
        b_hat = 1.0 / float(model.params[model.param_map["beta"]])
    else:
        y = x
        u_hat = float(model.params[model.param_map["mu"]])
        b_hat = float(model.params[model.param_map["sigma"]])
    return Conditional((y - u_hat) / b_hat, n, failed), u_hat, b_hat


def _lawless_y(model: Any, ys: Any, alpha: float, what: str) -> tuple:
    """The one-sided ``1 - alpha`` bounds of the quantiles with ``w_p =
    ys`` (on the log scale for a Weibull)."""
    law, u_hat, b_hat = _lawless(model, what)
    ws = np.atleast_1d(np.asarray(ys, dtype=float))
    lower, upper = np.full(ws.shape, np.nan), np.full(ws.shape, np.nan)
    for j, w in enumerate(ws.flat):
        if np.isfinite(w):
            lower.flat[j] = u_hat - b_hat * law.pivot_quantile(alpha, w, True)
            upper.flat[j] = u_hat - b_hat * law.pivot_quantile(alpha, w)
        elif not np.isnan(w):
            lower.flat[j] = upper.flat[j] = w
    if own_name(model.dist) == "Weibull":
        return np.exp(lower), np.exp(upper)
    return lower, upper


def _lawless_param(model: Any, name: str, alpha: float) -> tuple:
    if name in ("alpha", "mu"):
        low, high = _lawless_y(model, 0.0, alpha, "param_cb")
        return float(low[0]), float(high[0])
    law, u_hat, b_hat = _lawless(model, "param_cb")
    # Z2 = b_hat / b: beta = Z2 / b_hat rises with Z2, sigma falls
    low, high = law.scale_quantile(alpha), law.scale_quantile(alpha, True)
    if name == "beta":
        return low / b_hat, high / b_hat
    return b_hat / high, b_hat / low


def _lawless_log_Hf(model: Any, t: Any, alpha: float, what: str) -> tuple:
    """The one-sided ``1 - alpha`` bounds of ``log Hf(t)`` (``w``, from
    which ``sf``, ``ff`` and ``Hf`` are formed, so none loses its digits
    where another rounds): the quantile bounds inverted, at the ``w``
    where the pivot's lower tail at ``(u_hat - y) / b_hat`` is ``alpha``
    (the lower bound) or its upper tail is (the upper)."""
    law, u_hat, b_hat = _lawless(model, what)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    lower, upper = np.full(t.shape, np.nan), np.full(t.shape, np.nan)
    for j, tj in enumerate(t.flat):
        if np.isnan(tj):
            continue
        if (own_name(model.dist) == "Weibull" and tj <= 0) or np.isinf(tj):
            lower.flat[j] = upper.flat[j] = np.inf if tj > 0 else -np.inf
            continue
        y = np.log(tj) if own_name(model.dist) == "Weibull" else tj
        z0 = (u_hat - y) / b_hat
        lower.flat[j] = law.w_at(z0, alpha)
        upper.flat[j] = law.w_at(z0, alpha, True)
    return lower, upper
