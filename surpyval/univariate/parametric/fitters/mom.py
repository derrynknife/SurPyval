import warnings
from collections.abc import Callable
from math import comb
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..parametric import Parametric

import numpy.typing as npt
from scipy.optimize import OptimizeResult, minimize

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters import (
    preconditioned_bfgs,
    search_floor,
)
from surpyval.utils.warnings import caller_stacklevel

from .direct_moments_and_spacings import match_moments
from .direct_shape import DIRECT


def raw_to_central(moments: npt.NDArray) -> npt.NDArray:
    """``(mean, var, mu3, ...)`` from raw moments ``E[X], E[X^2], ...``.

    ``mu_k = sum_j C(k, j) (-1)^(k-j) E[X^j] mean^(k-j)``, with the mean
    kept in the leading slot because the first central moment is zero by
    construction and carries no information.

    The transform is exact and bijective, so matching the first ``k``
    central moments is the same estimator as matching the first ``k``
    raw ones -- it is only better conditioned. See ``mom_fun``.
    """
    mean = moments[0]
    central = [mean]
    for k in range(2, len(moments) + 1):
        acc = (-1) ** k * mean**k  # the j = 0 term, where E[X^0] = 1
        for j in range(1, k + 1):
            acc = acc + comb(k, j) * (-1) ** (k - j) * moments[j - 1] * (
                mean ** (k - j)
            )
        central.append(acc)
    return np.array(central)


def sample_central(x: npt.NDArray, k: int) -> npt.NDArray:
    """``(mean, var, mu3, ...)``, ``k`` of them, of the sample ``x``, from
    its distances to its mean: from its raw moments the spread of a sample
    far from 0 loses its digits."""
    mean = x.mean()
    away = x - mean
    return np.array([mean, *((away**j).mean() for j in range(2, k + 1))])


def model_central(dist: Any, params: Any, offset: bool, k: int) -> npt.NDArray:
    """The same of the model at ``params`` (the offset first with
    ``offset``, which moves only the mean), its variance by its own
    formula, and all of them so where it has one (``_central_moments``)."""
    gamma, own = (params[0], params[1:]) if offset else (0.0, params)
    if hasattr(dist, "_central_moments"):
        central = np.array(dist._central_moments(k, *own))
    else:
        central = raw_to_central(dist.mom_moment_gen(*own, k=k))
        if k > 1:
            central[1] = dist._var(*own)
    central[0] = central[0] + gamma
    return central


def mom_fun(
    params: npt.NDArray,
    dist: Any,
    inv_trans: Callable[..., Any],
    const: Callable[..., Any],
    offset: bool,
    sample: npt.NDArray,
    sd: float | None = None,
) -> Any:
    """Squared mismatch between the moments of the ``sample``
    (:func:`sample_central`) and of the model.

    Compared as *central* moments scaled by the sample's own standard
    deviation, so every term is dimensionless and of comparable size:
    the mean in units of sigma, then the relative variance error, then
    the skewness difference, and so on.

    Raw moments describe the same estimator but hide it. Once a
    distribution is offset, ``E[X^k]`` is dominated by ``gamma^k`` and
    the shape contributes only a fractional correction -- 0.5% of
    ``E[X^3]`` for a Gamma(3, 4) shifted by 10. The optimiser is then
    reading three parameters off the third decimal place of a large
    number, and offset fits converged to parameter sets that matched the
    sample moments *better than the true parameters did* while being
    nowhere near them: a shape of 17.7 against a true 3.

    Central moments remove the offset by construction, so the shape
    information is the whole of ``mu_3`` rather than a rounding error in
    it. For unshifted fits the two agree to several decimal places,
    because there the conditioning was never the problem.

    ``sd`` is the sample's standard deviation. It used to be read off
    the sample's second central moment, which is only there when two or
    more moments are matched; a one-parameter fit (a Rayleigh, or a
    Weibull with one parameter fixed) fell back to ``sigma = 1`` and its
    mismatch was in the data's squared units. That made the objective,
    and with it the optimiser's stopping test, scale dependent: a
    Rayleigh fitted to data in thousandths started with a mismatch of
    2e-9 already, stopped where it began and came back 1.2% off. Without
    ``sd`` the old behaviour is kept.
    """
    model = model_central(dist, inv_trans(const(params)), offset, len(sample))

    # sigma^k puts every term on a common footing. Taken from the sample
    # alone so the scale is a constant of the problem, not something the
    # optimiser can shrink to flatter itself.
    if sd is not None:
        sigma = sd
    else:
        sigma = np.sqrt(np.abs(sample[1])) if len(sample) > 1 else 1.0
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    scale = np.array([sigma ** (k + 1) for k in range(len(sample))])

    value = (((sample - model) / scale) ** 2).sum()
    # Where the model's moments do not exist (a LogLogistic with shape at
    # or below the moment's order, say) the mismatch is nan. nan compares
    # false against everything, so an optimiser that stepped there lost
    # track of the best point and the search ended *on* the nan. A huge
    # finite penalty instead reads as "worse than anything", and the line
    # searches and Nelder-Mead back away from it. (Not inf: the gradient
    # search's finite differences would then take inf - inf.)
    return value if np.isfinite(value) else _NO_MOMENTS


# The objective's value where the model's moments do not exist.
_NO_MOMENTS = 1e300
# The objective below which the moments are matched: each is then within
# 0.001 of the sample's, in standard deviations (to its power), which is
# past the digits anyone reads.
MATCHED = 1e-6


def _start_with_moments(
    model: "Parametric", init: npt.NDArray, x: npt.NDArray, moments: int
) -> npt.NDArray:
    """``init``, the search's starting point, with the distribution's own
    parameters moved to where its first ``moments`` moments exist
    (``_mom_start``, given the data less the offset); the offset and any
    fixed parameter stay."""
    info = model.fitting_info
    params = np.array(info["inv_trans"](info["const"](init)), dtype=float)
    fixed = list(info["fixed_idx"])
    held = params[fixed]
    first = int(bool(model.offset))
    gamma = params[0] if first else 0.0
    params[first:] = model.dist._mom_start(x - gamma, moments)
    params[fixed] = held
    free = [i for i in range(params.size) if i not in fixed]
    return np.asarray(info["transform"](params))[free]


def _described_moments(central: npt.NDArray) -> list[float]:
    """The mean, standard deviation, skewness and kurtosis (as many as
    there are ``central`` moments, the mean first) of a distribution."""
    out = [float(central[0])]
    if len(central) > 1:
        sd = float(np.sqrt(max(central[1], 0.0)))
        out.append(sd)
        out += [
            float(m) / sd**k if sd > 0 else float("nan")
            for k, m in enumerate(central[2:], start=3)
        ]
    return out


def _told_apart(a: float, b: float) -> tuple[str, str]:
    """``a`` and ``b`` in four digits, or in as many more as it takes to
    tell them apart: two means of 1e8 a unit apart need nine."""
    for digits in range(4, 18):
        shown = f"{a:.{digits}g}", f"{b:.{digits}g}"
        if shown[0] != shown[1]:
            break
    return shown


def _warn_unmatched(
    dist: Any,
    params: npt.NDArray,
    offset: bool,
    sample: npt.NDArray,
    sd: float,
) -> None:
    """Say which moments of the fit are not those of the ``sample``
    (:func:`sample_central`), and by how much: ``params`` lead with the
    offset where there is one."""
    with np.errstate(all="ignore"):
        # (parameters that ran off can have moments past the doubles)
        fitted = model_central(dist, params, offset, len(sample))
    names = ("mean", "standard deviation", "skewness", "kurtosis")
    parts = []
    for k, (name, got, want) in enumerate(
        zip(names, _described_moments(fitted), _described_moments(sample))
    ):
        # (the first two in standard deviations, as the search takes them)
        if not abs(got - want) <= 1e-4 * (sd if k < 2 else 1.0):
            a, b = _told_apart(got, want)
            parts.append(f"{name} {a} (the sample's is {b})")
    warnings.warn(
        "MOM optimisation did not match the sample moments: the closest "
        f"{dist.name} found has {', '.join(parts)}. The family does not "
        "reach the sample's moments, or the search stopped short of them, "
        "so the parameters are not a method of moments estimate: use "
        "how='MLE', or try another `init`.",
        stacklevel=caller_stacklevel(),
    )


def _without_a_search(
    model: "Parametric", x: npt.NDArray
) -> "tuple[npt.NDArray, Any] | None":
    """The parameters of a plain fit to the ages ``x`` by the direct solution
    (``fitters.direct_moments_and_spacings``), and a search's result of them;
    ``None`` for any other fit, and where the family's own moments there are
    not the sample's: some function of the family was replaced, or its
    moments are past the doubles."""
    info = model.fitting_info
    if model.offset or len(info["fixed_idx"]):
        return None
    with np.errstate(all="ignore"):
        params = match_moments(model.dist, x)
        if params is None:
            return None
        at = np.asarray(info["transform"](params), dtype=float)
        sample, sd = sample_central(x, len(params)), float(np.std(x))
        value = mom_fun(
            at, model.dist, info["inv_trans"], info["const"], False, sample, sd
        )
    if not (np.all(np.isfinite(at)) and value <= MATCHED):
        return None
    res = OptimizeResult(
        x=at,
        success=True,
        status=0,
        fun=float(value),
        message="The one solution of the moment equations was found.",
        optimizer=DIRECT,
    )
    return params, res


def mom(model: "Parametric") -> Any:
    """
    MOM: Method of Moments.

    This is one of the simplest ways to calculate the parameters of a
    distribution. This method is quick but only works with uncensored data.
    """
    dist = model.dist
    x, n = model.data["x"], model.data["n"]

    const = model.fitting_info["const"]
    inv_trans = model.fitting_info["inv_trans"]
    init = model.fitting_info["init"]
    offset = model.offset

    x_ = np.repeat(x, n)
    if dist._of_the_parent("moment"):
        # (a law of the user's own, #2360)
        warnings.warn(
            f"{dist.name} changes the law of the distribution it is built on "
            "and takes over its moments, so the moments matched are that "
            "distribution's and the parameters are not a fit of "
            f"{dist.name}. Give it its own moment(n, *params), or use "
            "how='MLE'.",
            stacklevel=caller_stacklevel(),
        )

    # The closed-form moment estimate cannot honour fixed parameters or
    # an offset, so only use it for a plain fit
    if (
        dist._formula("_mom") is not None
        and not offset
        and not model.fitting_info["fixed_idx"]
    ):
        return {"params": np.atleast_1d(dist._mom(x_)), "gamma": 0.0}
    # Likewise an exact offset solution, where the distribution has one
    # and the sample admits it (see ``LogNormal._mom_offset``)
    if (
        dist._formula("_mom_offset") is not None
        and offset
        and not model.fitting_info["fixed_idx"]
    ):
        closed = dist._mom_offset(x_)
        if closed is not None:
            return {"params": np.atleast_1d(closed[1:]), "gamma": closed[0]}

    direct = _without_a_search(model, x_)
    if direct is not None:
        return _mom_results(direct[0], False, direct[1])

    # One equation per *free* parameter. A fixed parameter is known, so
    # matching a moment for it too over-determined the system: the fit
    # could only match every moment if the fixed value happened to agree
    # with the data, and otherwise warned of a failed match -- routinely,
    # e.g. for a Weibull with its shape fixed.
    n_free = model.k - len(model.fitting_info["fixed_idx"])
    if n_free == 0:
        # Every parameter is fixed; there is nothing to match.
        params = inv_trans(const(np.array(init)))
        return _mom_results(params, offset, None)

    sample = sample_central(x_, n_free)
    # The spread ``mom_fun`` would take from the second central moment,
    # but available however few moments are matched
    sd = float(np.std(x_))
    args = (dist, inv_trans, const, offset, sample, sd)

    # A start at which the model's moments do not exist (a heavy tail, as
    # for the Beta-Geometric at a <= 2) makes the objective nan, and every
    # optimiser then stops where it began and reports it -- the starting
    # point came back as the fit, and since ``nan > 1e-2`` is False not
    # even the mismatch warning below fired.
    with np.errstate(all="ignore"):
        start_value = mom_fun(np.array(init), *args)
    if not start_value < _NO_MOMENTS and hasattr(dist, "_mom_start"):
        # The family knows where its moments exist: start there, at the
        # same offset and fixed parameters.
        init = _start_with_moments(model, np.array(init), x_, n_free)
        with np.errstate(all="ignore"):
            start_value = mom_fun(init, *args)
    if not start_value < _NO_MOMENTS:
        raise ValueError(
            f"Method of moments cannot start: the {dist.name} moments are "
            "not finite at the initial guess "
            f"{np.asarray(inv_trans(const(np.array(init))))} (they may not "
            "exist there). Pass `init` with parameters at which the first "
            f"{n_free} moment(s) exist, or use how='MLE'."
        )

    # A loose tolerance here silently returned parameters far from the
    # moment-matching solution for offset/fixed fits (#275): use a tight
    # tolerance, polish with Nelder-Mead if needed, and warn when the
    # relative moment mismatch remains large.
    # BFGS rescaled as for the other estimators (see
    # ``preconditioned_bfgs``); plain BFGS judged convergence by an
    # absolute gradient, in whatever units the transformed parameters
    # happened to be in. Differenced gradients, as before: the moment
    # generators are not all differentiable by autograd.
    with np.errstate(all="ignore"):
        res = preconditioned_bfgs(
            mom_fun, np.array(init), args, floor=search_floor(model)
        )
    # Reported as ``model.optimizer``
    res.optimizer = "BFGS"
    if not res.success or res.fun > 1e-8:
        with np.errstate(all="ignore"):
            res_nm = minimize(
                mom_fun,
                res.x if np.all(np.isfinite(res.x)) else np.array(init),
                method="Nelder-Mead",
                options={"maxiter": 10000, "xatol": 1e-12, "fatol": 1e-12},
                args=args,
            )
        if np.isfinite(res_nm.fun) and res_nm.fun < res.fun:
            res = res_nm
            res.optimizer = "Nelder-Mead"
    if not np.isfinite(res.fun):
        # Never report a nan objective as a fit (see the start check).
        raise ValueError(
            f"Method of moments failed for {dist.name}: the model moments "
            "became non-finite during the search. Try a different `init`, "
            "or how='MLE'."
        )
    params = inv_trans(const(res.x))
    # Fits land in one of two places: at about 1e-12 where the moment
    # equations have a solution, or, almost always above 1e-5, where no
    # member of the family has the sample's moments (a third moment is
    # noisy, and an offset is held below the first failure). The second
    # kind does not do what the method says, so it is said (principle 12).
    if res.fun > MATCHED:
        _warn_unmatched(dist, params, offset, sample, sd)

    return _mom_results(params, offset, res)


def _mom_results(params: npt.NDArray, offset: bool, res: Any) -> Any:
    """Split the full parameter vector into the results dict."""
    results = {}
    if offset:
        results["gamma"] = params[0]
        results["params"] = params[1:]
    else:
        results["gamma"] = 0.0
        results["params"] = params

    results["res"] = res

    return results
