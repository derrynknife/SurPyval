import warnings
from collections.abc import Callable
from math import comb
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from ..parametric import Parametric

import numpy as onp
import numpy.typing as npt
from scipy.optimize import OptimizeResult, minimize, root

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters import (
    preconditioned_bfgs,
    search_floor,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from . import moments_in_windows as in_windows
from . import moments_offset_windows as with_offset
from .concave import family_of
from .direct_moments_and_spacings import match_moments
from .direct_shape import DIRECT
from .moments_given_a_window import about, moments_given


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

#: How near a search must have come for its answer to be solved for
_NEAR = 1e-2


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
    _warn_of(dist, fitted, sample, sd)


def _warn_of(
    dist: Any,
    fitted: npt.NDArray,
    sample: npt.NDArray,
    sd: float,
    given: str = "",
    why: str = "",
) -> None:
    """The warning, with the central moments of the fit, and ``why`` none has
    those of the ages, where that is known."""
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
        f"{dist.name} found has{given} {', '.join(parts)}. "
        + (
            f"None has them: {why}. So"
            if why
            else "The family does not reach the sample's moments, or the "
            "search stopped short of them, so"
        )
        + " the parameters are not a method of moments estimate: use "
        + ("how='MLE'." if why else "how='MLE', or try another `init`."),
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
    Of truncated data the moments are those given each unit's window
    (``moments_in_windows``).
    """
    dist = model.dist
    x, n = model.data["x"], model.data["n"]
    seen = ages_in_windows(model)
    if seen is not None:
        return _mom_in_windows(model, seen)

    const = model.fitting_info["const"]
    inv_trans = model.fitting_info["inv_trans"]
    init = model.fitting_info["init"]
    offset = model.offset

    x_ = np.repeat(x, n)

    # The closed-form moment estimate cannot honour fixed parameters or
    # an offset, so only use it for a plain fit
    if (
        hasattr(dist, "_mom")
        and not offset
        and not model.fitting_info["fixed_idx"]
    ):
        return {"params": np.atleast_1d(dist._mom(x_)), "gamma": 0.0}
    # Likewise an exact offset solution, where the distribution has one
    # and the sample admits it (see ``LogNormal._mom_offset``)
    if (
        hasattr(dist, "_mom_offset")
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

    res = _search(model, mom_fun, np.array(init), args)
    params = inv_trans(const(res.x))
    # Fits land in one of two places: at about 1e-12 where the moment
    # equations have a solution, or, almost always above 1e-5, where no
    # member of the family has the sample's moments (a third moment is
    # noisy, and an offset is held below the first failure). The second
    # kind does not do what the method says, so it is said (principle 12).
    if res.fun > MATCHED:
        _warn_unmatched(dist, params, offset, sample, sd)

    return _mom_results(params, offset, res)


def _search(
    model: "Parametric", fun: Callable[..., Any], init: npt.NDArray, args: Any
) -> Any:
    """The parameters with the least mismatch ``fun``, from ``init``."""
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
        res = preconditioned_bfgs(fun, init, args, floor=search_floor(model))
    # Reported as ``model.optimizer``
    res.optimizer = "BFGS"
    if not res.success or res.fun > 1e-8:
        with np.errstate(all="ignore"):
            res_nm = minimize(
                fun,
                res.x if np.all(np.isfinite(res.x)) else init,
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
            f"Method of moments failed for {model.dist.name}: the model "
            "moments "
            "became non-finite during the search. Try a different `init`, "
            "or how='MLE'."
        )
    return res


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


# -- units seen through windows ----------------------------------------------


class AgesInWindows(NamedTuple):
    """The ages of a fit, the number of units with each, and their windows."""

    x: npt.NDArray
    n: npt.NDArray
    t: npt.NDArray


def ages_in_windows(model: "Parametric") -> "AgesInWindows | None":
    """The data of a fit some unit of which has a window that cuts ages off
    that the distribution has; ``None`` for any other."""
    t = onp.asarray(model.data["t"], dtype=float)
    low, high = (float(v) for v in model.dist.support)
    if not onp.isnan(low) and not model.offset:
        t = onp.column_stack(
            [
                onp.where(t[:, 0] <= low, -onp.inf, t[:, 0]),
                onp.where(t[:, 1] >= high, onp.inf, t[:, 1]),
            ]
        )
    if not onp.any(onp.isfinite(t)):
        return None
    return AgesInWindows(
        onp.asarray(model.data["x"], dtype=float),
        onp.asarray(model.data["n"], dtype=float),
        t,
    )


def _mom_in_windows(model: "Parametric", seen: AgesInWindows) -> Any:
    """The fit by moments where the units were seen through windows."""
    info = model.fitting_info
    offset = bool(model.offset)
    solve = _worked_out_offset if offset else _worked_out
    found = solve(model, seen)
    if found is not None:
        params, off = found
        res = OptimizeResult(
            x=onp.asarray(info["transform"](params), dtype=float)[
                [i for i in range(params.size) if i not in info["fixed_idx"]]
            ],
            success=True,
            status=0,
            fun=off,
            message=(
                "A solution of the moment equations was found."
                if off <= MATCHED
                else "No solution of the moment equations was found."
            ),
            optimizer=DIRECT,
        )
        return _mom_results(params, offset, res)
    dist = model.dist
    n_free = model.k - len(info["fixed_idx"])
    init = onp.array(info["init"], dtype=float)
    if n_free == 0:
        params = info["inv_trans"](info["const"](init))
        return _mom_results(params, model.offset, None)
    target = _Target.of(model, seen, n_free)
    args = (target,)
    if equations_of_the_likelihood(model):
        return _with_the_likelihood(model, seen)
    with onp.errstate(all="ignore"):
        res = None
        if _mismatch(init, *args) < _NO_MOMENTS:
            res = _search(model, _mismatch, init, args)
        if res is None or res.fun > MATCHED:
            # The start takes no heed of the windows. That of the likelihood
            # does.
            other = _start_by_likelihood(model, seen)
            if other is not None and _mismatch(other, *args) < _NO_MOMENTS:
                again = _search(model, _mismatch, other, args)
                if res is None or again.fun < res.fun:
                    res = again
    if res is None:
        raise ValueError(
            f"Method of moments cannot start: the {dist.name} moments given "
            "the windows (tl, tr) are not finite at the initial guess. Pass "
            f"`init` with parameters at which the first {n_free} moment(s) "
            "exist, or use how='MLE'."
        )
    res = _closed_in(res, args)
    params = info["inv_trans"](info["const"](res.x))
    if res.fun > MATCHED:
        with onp.errstate(all="ignore"):
            fitted = target.of_model(params)
        _warn_of(
            dist,
            _central(fitted, target.at),
            _central(target.sample, target.at),
            target.sd,
            " inside the windows",
            _why_no_offset(model, seen),
        )
    return _mom_results(params, model.offset, res)


def equations_of_the_likelihood(model: "Parametric") -> bool:
    """Whether the equations of the moments of ages in windows are those of
    the highest likelihood: for a Normal, and a LogNormal, whose moments are
    those of the logs. (For an Exponential they are too, which is solved by
    itself.)"""
    held = model.offset or len(model.fitting_info["fixed_idx"])
    return family_of(model.dist) in ("Normal_", "LogNormal_") and not held


def by_the_likelihood(model: "Parametric") -> "Parametric":
    """The likelihood fit to the data of ``model``, a fit by moments."""
    data = model.data
    with ignoring_warnings():
        return model.dist.fit(data["x"], n=data["n"], t=data["t"])


def _gathered(seen: AgesInWindows) -> bool:
    """Whether every unit failed at one age, or at the end of its window
    before that."""
    ended = seen.x >= seen.t[:, 1]
    ages = seen.x[~ended]
    last = onp.max(seen.x)
    return bool(ages.size == 0 or (onp.all(ages == last)))


#: What the likelihood says of data that no member fits best
_HAS_NONE = ("no finite maximum",)


def _with_the_likelihood(model: "Parametric", seen: AgesInWindows) -> Any:
    """The fit of a Normal or a LogNormal: the likelihood's."""
    try:
        other = by_the_likelihood(model)
        found = other.maximum not in _HAS_NONE
    except NoFiniteMaximumError:
        found = False
    name, logs = model.dist.name, family_of(model.dist) == "LogNormal_"
    if not found:
        whose = "the logs of these ages" if logs else "these ages"
        if _gathered(seen):
            raise NoFiniteMaximumError(
                f"No {name} has the mean and the spread of {whose} inside "
                "their windows (tl, tr): every unit failed at one age, or at "
                f"the end of its window before that, and every {name} is "
                "spread wider. Provide failures at different ages before the "
                "ends of their windows"
            )
        raise NoFiniteMaximumError(
            f"No {name} was found with the mean and the spread of {whose} "
            "inside their windows (tl, tr): by the likelihood, whose "
            "equations these are, they are spread wider than those of any. "
            "Use another distribution, or how='MPS'"
        )
    params = onp.asarray(other.params, dtype=float)
    if logs:
        from surpyval import Normal

        with onp.errstate(divide="ignore"):
            t = onp.log(onp.maximum(seen.t, 0.0))
        law, seen = Normal, seen._replace(x=onp.log(seen.x), t=t)
    else:
        law = model.dist
    target = _Target.of(model, seen, 2)._replace(dist=law)
    res = OptimizeResult(
        x=onp.asarray(model.fitting_info["transform"](params), dtype=float),
        success=True,
        status=0,
        fun=_apart(target.of_model(params), target),
        message="The equations of the moments are those of the likelihood.",
        optimizer=getattr(other, "optimizer", None),
    )
    if not res.fun <= MATCHED:
        _warn_of(
            model.dist,
            _central(target.of_model(params), target.at),
            _central(target.sample, target.at),
            target.sd,
            f" inside the windows{', of the logs,' if logs else ''}",
        )
    return _mom_results(params, False, res)


def _worked_out(
    model: "Parametric", seen: AgesInWindows
) -> "tuple[npt.NDArray, float] | None":
    """The parameters of a Weibull, an Exponential or a Rayleigh, and how far
    its moments are off; ``None`` for another family, or a parameter held that
    is not the shape."""
    shape = in_windows.family_in_windows(model.dist)
    fixed = model.fitting_info["fixed_idx"]
    if shape is None or len(fixed) and (shape > 0 or list(fixed) != [1]):
        return None
    windows = in_windows.windows_of(*seen)
    if windows is None or not onp.isfinite(windows.unit):
        return None
    name = model.dist.name
    if len(fixed):
        info = model.fitting_info
        shape = float(info["inv_trans"](info["const"](info["init"]))[1])
    if shape > 0:
        if not in_windows.scale_is_settled(windows, shape):
            raise NoFiniteMaximumError(
                f"No {name} was found with the mean of these ages inside "
                "their windows: it is at the limit of those of them all but "
                "for the last digits, as the units failed late in windows "
                "that all have an end (tr). Use a distribution with another "
                "parameter"
            )
        one = in_windows.weibull_of_shape(windows, shape)
        if one is None:
            raise NoFiniteMaximumError(
                f"No {name} has the mean of these ages inside their windows: "
                "it is above that of every one, as the units failed late in "
                "windows that all have an end (tr). Use a distribution with "
                "another parameter"
            )
        if not in_windows.within_reach(one) or not one.off < 1e-9:
            raise ValueError(
                f"One {name} of the shape {shape:g} has the mean of these "
                "ages inside their windows, but its scale is beyond the "
                "numbers of the computer. Use how='MLE', or hold another shape"
            )
        if model.dist.k == 2:
            return onp.array([one.alpha, shape]), one.off
        scale = 1 / one.alpha if shape == 1 else one.alpha / onp.sqrt(2.0)
        return onp.array([scale]), one.off
    return _worked_out_weibull(seen, windows)


def _worked_out_weibull(
    seen: AgesInWindows, windows: in_windows.Windows
) -> "tuple[npt.NDArray, float]":
    known = in_windows.weibull_settled(windows)
    all_found: "list[in_windows.Solved]" = []
    if known.exists is not False:
        first = in_windows.match_shape(windows)
        all_found = in_windows.all_in_windows(windows, first)
    within = [one for one in all_found if in_windows.within_reach(one)]
    if not within:
        if known.exists:
            beyond = (
                "its parameters are beyond the numbers of the computer"
                if all_found
                else "its shape is none of those that are looked at (0.001 "
                "to 1e9)"
            )
            raise ValueError(
                "A Weibull has the mean and the spread of these ages inside "
                f"their windows, but {beyond}. Use how='MLE'"
            )
        found = "has" if known.exists is False else "was found with"
        if all_found:
            # (at the limit but for the last digits)
            found = "within the numbers of the computer was found with"
        raise NoFiniteMaximumError(
            f"No Weibull {found} the mean and the spread of these ages inside "
            f"their windows (tl, tr): {known.why}. Use how='MLE' or "
            "how='MPS', or a distribution with fewer parameters"
        )
    pairs = [onp.array([one.alpha, one.beta]) for one in within]
    if len(all_found) == 1:
        return pairs[0], within[0].off
    ll = [in_windows.log_likelihood(*seen, *pair) for pair in pairs]
    best = int(onp.argmax(ll))
    others = "; ".join(
        [
            f"alpha = {alpha:.5g}, beta = {beta:.5g}"
            for i, (alpha, beta) in enumerate(pairs)
            if i != best
        ]
        + [
            f"beta = {one.beta:.5g}, with an alpha beyond the numbers of the "
            "computer, which was not compared"
            for one in all_found
            if not in_windows.within_reach(one)
        ]
    )
    warnings.warn(
        f"{len(all_found)} Weibulls were found with the mean and the spread "
        "of these ages inside their windows, one of which lies inside "
        "another: this is the one with the highest likelihood, and the other "
        f"found {'is' if len(all_found) == 2 else 'ones are'} {others}. Use "
        "how='MLE', which compares them",
        stacklevel=caller_stacklevel(),
    )
    return pairs[best], within[best].off


def offset_ages(
    model: "Parametric", seen: AgesInWindows
) -> "with_offset.Ages | None":
    """The ages of a fit of a Weibull with an offset, and nothing held;
    ``None`` for any other."""
    held = len(model.fitting_info["fixed_idx"])
    if not model.offset or held or family_of(model.dist) != "Weibull_":
        return None
    return with_offset.ages_of(*seen, float(onp.min(seen.x)))


def _why_no_offset(model: "Parametric", seen: AgesInWindows) -> str:
    """Why no Weibull with an offset has the moments of the ages, where that
    is known."""
    ages = offset_ages(model, seen)
    known = None if ages is None else with_offset.what_is_known(ages)
    return known.why if known is not None and known.exists is False else ""


def _worked_out_offset(
    model: "Parametric", seen: AgesInWindows
) -> "tuple[npt.NDArray, float] | None":
    """The offset, scale and shape of a Weibull with the mean, the spread and
    the skewness of the ages, and how far its own are off; ``None`` for
    another family, with a parameter held, and where none was found."""
    ages = offset_ages(model, seen)
    if ages is None:
        return None
    if with_offset.is_endless(ages):
        raise NoFiniteMaximumError(
            "No one offset has the mean, the spread and the skewness of these "
            "ages inside their windows (tl, tr): an Exponential has them, and "
            "as what it does after an age does not depend on what was before, "
            "every offset before the first window fits equally well. Fit "
            "surpyval.Exponential, or a Weibull with the offset held at a "
            "value that you know (fixed={'gamma': ...})"
        )
    found = with_offset.answers(ages)
    if not found:
        # (the search for the nearest in all three would run off for half a
        # minute)
        one = with_offset.nearest(ages)
        if one is None or not onp.all(onp.isfinite(one)):
            return None
        params = onp.array(one[:3])
        target = _Target.of(model, seen, 3)
        with onp.errstate(all="ignore"):
            fitted = target.of_model(params)
        _warn_of(
            model.dist,
            _central(fitted, target.at),
            _central(target.sample, target.at),
            target.sd,
            " inside the windows",
            _why_no_offset(model, seen),
        )
        return params, one.off
    ll = [
        in_windows.log_likelihood(
            seen.x - one.gamma, seen.n, seen.t - one.gamma, *one[1:3]
        )
        for one in found
    ]
    best = int(onp.argmax(ll))
    if len(found) > 1:
        others = "; ".join(
            f"gamma = {one.gamma:.5g}, alpha = {one.alpha:.5g}, "
            f"beta = {one.beta:.5g}"
            for i, one in enumerate(found)
            if i != best
        )
        warnings.warn(
            f"{len(found)} Weibulls with an offset were found with the mean, "
            "the spread and the skewness of these ages inside their windows: "
            "this is the one with the highest likelihood, and the other "
            f"found {'is' if len(found) == 2 else 'ones are'} {others}. If "
            "you know the offset, hold it with fixed={'gamma': ...}",
            stacklevel=caller_stacklevel(),
        )
    return onp.array(found[best][:3]), found[best].off


def _central(moments: npt.NDArray, at: float) -> npt.NDArray:
    """``(mean, variance, ...)`` from the moments about ``at``."""
    out = onp.array(raw_to_central(moments), dtype=float)
    out[0] += at
    return out


def _start_by_likelihood(
    model: "Parametric", seen: AgesInWindows
) -> "npt.NDArray | None":
    info = model.fitting_info
    names = list(model.dist.parameter_names)
    if model.offset:
        names = ["gamma", *names]
    held = onp.asarray(info["inv_trans"](info["const"](info["init"])))
    fixed = {names[i]: float(held[i]) for i in info["fixed_idx"]}
    with ignoring_warnings(), onp.errstate(all="ignore"):
        try:
            other = model.dist.fit(
                seen.x,
                n=seen.n.astype(int),
                t=model.data["t"],
                offset=bool(model.offset),
                fixed=fixed or None,
            )
        except (ValueError, ArithmeticError):
            return None
    params = onp.asarray(other.params, dtype=float)
    if model.offset:
        params = onp.append(other.gamma, params)
    at = onp.asarray(info["transform"](params), dtype=float)
    at = at[[i for i in range(at.size) if i not in info["fixed_idx"]]]
    return at if onp.all(onp.isfinite(at)) else None


class _Target(NamedTuple):
    """What a search by moments in windows goes for."""

    model: Any
    #: The different windows, and the share of the units in each
    start: npt.NDArray
    end: npt.NDArray
    share: npt.NDArray
    #: The mean and the standard deviation of the ages
    at: float
    sd: float
    #: The moments of the ages about their mean
    sample: npt.NDArray
    #: The law, where it is not the model's
    dist: Any = None

    @classmethod
    def of(cls, model: Any, seen: AgesInWindows, k: int) -> "_Target":
        pairs, which = onp.unique(seen.t, axis=0, return_inverse=True)
        share = seen.n / seen.n.sum()
        at = float(share @ seen.x)
        off = seen.x - at
        sample = onp.array([0.0, *(share @ off**j for j in range(2, k + 1))])
        held = onp.bincount(which.ravel(), weights=share)
        sd = float(onp.sqrt(share @ off**2))
        return cls(model, pairs[:, 0], pairs[:, 1], held, at, sd, sample)

    def of_model(self, params: npt.NDArray) -> npt.NDArray:
        """The moments about the same age, each unit's given its window."""
        gamma, own = 0.0, onp.asarray(params, dtype=float)
        if self.model.offset:
            gamma, own = own[0], own[1:]
        dist = self.model.dist if self.dist is None else self.dist
        k, at = self.sample.size, self.at - gamma
        whole = onp.full(k, onp.nan)
        if onp.any(onp.isposinf(self.end)):
            whole = about(model_central(dist, own, False, k), at)
        window = self.start - gamma, self.end - gamma
        return moments_given(dist, own, window, at, whole) @ self.share


def _mismatch(at: npt.NDArray, target: _Target) -> float:
    """The squared mismatch of the moments, as ``mom_fun`` has it."""
    info = target.model.fitting_info
    params = info["inv_trans"](info["const"](at))
    return _apart(target.of_model(params), target)


def _off(at: npt.NDArray, target: _Target) -> npt.NDArray:
    """How far each moment is from that of the ages, in their own spread."""
    info = target.model.fitting_info
    params = info["inv_trans"](info["const"](at))
    unit = target.sd if target.sd > 0 else 1.0
    scale = unit ** onp.arange(1, target.sample.size + 1)
    return (target.of_model(params) - target.sample) / scale


def _closed_in(res: Any, args: tuple[_Target]) -> Any:
    """The answer of a search that came near to the moments, solved for to the
    last digits; as it was where that comes no nearer."""
    if not res.fun < _NEAR:
        return res
    with onp.errstate(all="ignore"), ignoring_warnings():
        exact = root(_off, res.x, args=args, tol=1e-12)
        fun = _mismatch(exact.x, *args)
    return (
        OptimizeResult({**res, "x": exact.x, "fun": fun})
        if (fun < res.fun)
        else res
    )


def _apart(moments: npt.NDArray, target: _Target) -> float:
    unit = target.sd if target.sd > 0 else 1.0
    scale = unit ** onp.arange(1, target.sample.size + 1)
    off = (moments - target.sample) / scale
    value = float(off @ off)
    return value if onp.isfinite(value) else _NO_MOMENTS
