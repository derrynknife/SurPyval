"""The check a user runs on one bound on a parameter,
``Parametric.bound_check`` and ``ParametricRegressionModel.bound_check``
(#2004).

The parameter is held at the bound and everything else is fitted again by
the ordinary ``fit`` with ``fixed=``, on the model's own data and options.
How much worse that fit is, ``2 (neg_ll(held) - neg_ll(fit))``, is the
bound's *drop*. The likelihood-ratio region of a parameter is the values
whose drop is within the chi-squared critical value (one degree of
freedom), so a likelihood-ratio bound's drop is that critical value; and
for any bound, the chi-squared tail of the drop is the p-value the
likelihood gives it.

Independent of the searches: nothing here calls, or shares a numerical
helper with, ``surpyval._likelihood_ratio`` or the likelihood-ratio
bounds built on it (one name of it is used, to word the warnings of the
bound being checked: ``bound_as_asked``). The held refit is the user's own
``fit`` call, and the critical value is computed here.

The drop computed is never below the true one (a held refit that stopped
short of its maximum has too large a ``neg_ll``), so what a *small* drop
shows holds whatever the refit reached, and what a large or a matching
one shows holds only where the refit is at a verified maximum
(``_judge``).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.special import erfc, ndtri

from surpyval import plotting
from surpyval.utils.no_maximum import AT_A_MAXIMUM
from surpyval.utils.validation import (
    BOUNDS,
    canonical_bound_method,
    check_alpha_ci,
    check_option,
)
from surpyval.utils.warnings import ignoring_warnings

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: How near the drop at a bound must be to the drop expected for the two
#: to agree: this share of the drop expected, and ``ABSOLUTE`` beyond it
#: (all there is where the drop expected is 0).
#: Over the conformance registry's fits at 0.2, 0.05 and 0.01 a bound's
#: drop is within 6e-5 of the one expected, and moving the bound by 1% of
#: its distance from the estimate changes it by 1.4e-4 or more, but for an
#: ExpoWeibull's flat sides (3e-5).
RELATIVE = 1e-4
ABSOLUTE = 1e-6
#: How far outside a bound, relative to its distance from the estimate,
#: the parameter is held to see whether the likelihood has ended there.
OUTWARD = 1e-4

#: What each status says (``BoundCheck.verdicts``), in the user's words.
VERDICTS = {
    "agrees": (
        "agrees: the drop is the one expected, so the bound is on the edge "
        "of the likelihood-ratio region"
    ),
    "short": (
        "short: the drop is smaller than expected, so the region goes on "
        "past the bound, further from the estimate"
    ),
    "past": (
        "past: the drop is larger than expected, so the bound is past the "
        "region's edge, or the held refit stopped short of its maximum"
    ),
    "wrong side": (
        "wrong side: the bound is on the other side of the estimate from "
        "the one it bounds"
    ),
    "open": (
        "open: the bound is the edge of the parameter's space, with "
        "nothing past it to hold; not judged (look inside it with values=)"
    ),
    "missing": "missing: the method gave no bound (nan) on this side",
    "better fit": (
        "not confirmed: the held refit fits better than the model, so the "
        "model is not at its maximum; refit it from another start (init=)"
    ),
    "not confirmed": (
        "not confirmed: the held refit did not reach a verified maximum"
    ),
    "model not at a maximum": (
        "not confirmed: the model's own fit is not at a verified maximum, "
        "so a drop from it shows nothing"
    ),
    "refit failed": (
        "not confirmed: the model could not be fitted with the parameter "
        "held there"
    ),
    "on the edge": "on the edge of the likelihood-ratio region",
    "inside": "inside the likelihood-ratio region",
    "outside": "outside the likelihood-ratio region",
    "inside, past the bound": (
        "inside the likelihood-ratio region and past the bound: a piece "
        "of the region lies further out than the bound"
    ),
    "not bounded": (
        "on the side of the estimate a one-sided bound does not limit"
    ),
    "not judged": (
        "not judged: a one-sided bound at an alpha_ci above 0.5 is on the "
        "far side of the estimate, where the drop does not say which "
        "values it keeps"
    ),
    "": "",
}
#: What a warning about a bound says to do while the bound is checked.
_BEING_CHECKED = "The status this check gives the bound says whether it is"
#: The keywords of ``param_cb`` the check sets itself.
_OWN = ("name", "alpha_ci", "bound", "method")


@dataclass(frozen=True, repr=False)
class BoundCheck:
    """The result of ``bound_check`` on a parametric model or a
    parametric regression: how much worse the fit gets with a parameter
    held at its bound, against what a likelihood-ratio bound should give.

    One entry per value held: the sides of the bound (``"lower"``,
    ``"upper"``), then each of ``values`` (``"value"``).

    Attributes
    ----------
    x : str
        The parameter.
    on : str
        What is bounded: ``"param"``.
    method : str or None
        The bound's method, as asked for.
    alpha_ci : float
        The bound's significance level.
    bound : str
        ``"two-sided"``, ``"lower"`` or ``"upper"``.
    estimate : float
        The model's estimate of the parameter.
    sides : list of str
        What each entry is: ``"lower"``, ``"upper"`` or ``"value"``.
    held : numpy.ndarray
        The value the parameter was held at.
    drop : numpy.ndarray
        ``2 * (neg_ll(held) - neg_ll(fit))``, twice how far the
        log-likelihood falls with the parameter held there and everything
        else refitted; ``nan`` where nothing was held (an open side, a
        missing bound) or the refit failed.
    p_value : numpy.ndarray
        The p-value the likelihood gives the value: the chi-squared tail
        (one degree of freedom) beyond the drop. The likelihood-ratio
        bound at ``alpha_ci`` has the p-value ``alpha_ci`` for a two-sided
        bound, ``2 * alpha_ci`` for a one-sided one (up to 0.5).
    expected : float
        The drop at a likelihood-ratio bound, the chi-squared critical
        value; ``nan`` for another method, which has none.
    tolerance : float
        How near ``expected`` a drop must be to agree: 1e-4 of
        ``expected``, and 1e-6 beyond it.
    maximum : list of str or None
        What each held refit reached (``"verified"``,
        ``"local maximum"``, ``"unverified"``, ``"no finite maximum"``);
        ``None`` where nothing was fitted.
    status : list of str
        Each entry's verdict in a word or two: for a bound ``"agrees"``,
        ``"short"``, ``"past"``, ``"wrong side"``, ``"open"``,
        ``"missing"``, ``"better fit"``, ``"not confirmed"``, ``"model not
        at a maximum"`` or ``"refit failed"``; for one of ``values``
        ``"inside"``, ``"outside"``, ``"on the edge"``, ``"inside, past
        the bound"``, ``"not bounded"`` (the side a one-sided bound does
        not limit) or one of the last four; ``""`` for a method with no
        expected drop.
    messages : list of str
        What the refit said where it failed, else ``""``.

    Examples
    --------
    >>> import surpyval as surv
    >>> model = surv.Exponential.fit([3.1, 0.4, 2.2, 5.0, 1.7, 0.9, 2.6])
    >>> check = model.bound_check("failure_rate")
    >>> check.status, check.agrees
    (['agrees', 'agrees'], True)
    >>> check.drop.round(3), round(check.expected, 3)
    (array([3.841, 3.841]), 3.841)
    """

    x: str
    on: str
    method: str | None
    alpha_ci: float
    bound: str
    estimate: float
    sides: list[str]
    held: npt.NDArray
    drop: npt.NDArray
    p_value: npt.NDArray
    expected: float
    tolerance: float
    maximum: list[str | None]
    status: list[str]
    messages: list[str]

    @property
    def verdicts(self) -> list[str]:
        """Each entry's verdict in words (``""`` for a method with no
        expected drop).

        Examples
        --------
        >>> import surpyval as surv
        >>> model = surv.Exponential.fit([3.1, 0.4, 2.2, 5.0, 1.7, 0.9])
        >>> check = model.bound_check("failure_rate", bound="lower")
        >>> check.verdicts[0].split(":")[0]
        'agrees'
        """
        return [
            VERDICTS[status] + (f" ({said})" if said else "")
            for status, said in zip(self.status, self.messages)
        ]

    @property
    def agrees(self) -> bool | None:
        """Whether the whole bound is confirmed. ``True`` only where every
        side asked for was judged and agrees. ``False`` where any side
        does not: it is short of its region, past it, on the wrong side or
        missing, or the check could not confirm it (a refit, or the model,
        not at a verified maximum); or where one of ``values`` past the
        bound is inside the region. ``None`` where no side fails but one
        was not judged, as it is open, and for a method with no expected
        drop.

        Examples
        --------
        >>> import surpyval as surv
        >>> model = surv.Exponential.fit([3.1, 0.4, 2.2, 5.0, 1.7, 0.9])
        >>> model.bound_check("failure_rate").agrees
        True
        >>> model.bound_check("failure_rate", method="wald").agrees is None
        True
        """
        if not np.isfinite(self.expected):
            return None
        sides = [s for s, k in zip(self.status, self.sides) if k != "value"]
        if "inside, past the bound" in self.status or any(
            s not in ("agrees", "open") for s in sides
        ):
            return False
        return None if "open" in sides else True

    def __repr__(self) -> str:
        header = "Bound Check"
        lines = [
            header,
            "=" * len(header),
            f"Bound            : param_cb({self.x!r}), {self.bound}, "
            f"method={self.method or 'default'}, alpha_ci={self.alpha_ci:g}",
            f"Estimate         : {self.estimate:.6g}",
        ]
        if np.isfinite(self.expected):
            lines.append(f"Expected drop    : {self.expected:.6g}")
        else:
            lines.append(
                "Expected drop    : none for this method; the p-value is "
                "the one the likelihood gives"
            )
        lines += ["", f"{'':<6} {'held at':>12} {'drop':>10} {'p-value':>9}"]
        for k, side in enumerate(self.sides):
            row = (
                f"{side:<6} {self.held[k]:>12.6g} "
                f"{_number(self.drop[k], '.5g'):>10} "
                f"{_number(self.p_value[k], '.4g'):>9}"
            )
            if self.status[k]:
                row += f"  {self.status[k]}"
            lines.append(row)
        # (a status that says it all is not said again)
        said = dict.fromkeys(
            verdict
            for verdict, status in zip(self.verdicts, self.status)
            if status not in ("", "inside", "outside", "on the edge")
        )
        if said:
            lines += ["", *(v[0].upper() + v[1:] + "." for v in said)]
        if "agrees" in self.status:
            if "inside, past the bound" not in self.status:
                lines.append(
                    "This does not rule out another piece of the region "
                    "further out; hold values there with values=."
                )
            lines.append(
                "It says the bound is the end of its likelihood region, not "
                "that such intervals hold the true value at their stated "
                "rate: coverage_check measures that."
            )
        return "\n".join(lines)

    def plot(self, ax: Axes | None = None) -> Axes:
        """Draw the drop at each value held, with the drop expected of a
        likelihood-ratio bound as a line. Nothing is fitted again: only
        the values already held are drawn (``values=`` holds more), and
        the estimate, whose drop is 0.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            The axes to draw on. Without one a new figure is made.

        Returns
        -------
        matplotlib Axes
            The axes drawn on.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import surpyval as surv
        >>> model = surv.Exponential.fit([3.1, 0.4, 2.2, 5.0, 1.7, 0.9])
        >>> check = model.bound_check("failure_rate", values=[0.3, 0.6])
        >>> check.plot().get_xlabel()
        'failure_rate'
        """
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        plotting.style_axes(ax)
        ring = plotting.INK["surface"]
        kinds = np.array([side == "value" for side in self.sides])
        drawn = np.isfinite(self.held) & np.isfinite(self.drop)
        for label, chosen in (
            ("Bound", drawn & ~kinds),
            ("Values held", drawn & kinds),
        ):
            if chosen.any():
                ax.plot(
                    self.held[chosen],
                    self.drop[chosen],
                    "o",
                    color=plotting.next_color(ax),
                    markersize=plotting.MARKER_SIZE + 1,
                    markeredgecolor=ring,
                    label=label,
                )
        ax.plot(
            [self.estimate],
            [0.0],
            "D",
            color=plotting.INK["secondary"],
            markersize=plotting.MARKER_SIZE,
            markeredgecolor=ring,
            label="Estimate",
        )
        if np.isfinite(self.expected):
            ax.axhline(
                self.expected,
                color=plotting.INK["muted"],
                linestyle="--",
                linewidth=1.2,
                label=f"Expected drop, {self.expected:.4g}",
            )
        ax.set_xlabel(self.x)
        ax.set_ylabel("Drop, 2 (neg_ll held - neg_ll)")
        plotting.style_legend(ax, fontsize="small")
        return ax


def _number(value: float, spec: str) -> str:
    return "-" if np.isnan(value) else format(value, spec)


# -- the held refit ---------------------------------------------------------


@dataclass
class _Held:
    """One held refit: its ``neg_ll`` (``inf`` where none was found), what
    it reached, what the fit said where it raised, and the model."""

    neg_ll: float
    maximum: str | None = None
    message: str = ""
    model: Any = None


@dataclass(frozen=True)
class _Problem:
    """What the check needs of a model: the parameter's ``estimate``, its
    range ``low`` to ``high`` (infinite where unbounded), and
    ``fit(value, start)``, the ordinary fit with the parameter held at
    ``value``, from the fit's own start (``None``) or from ``start``, a
    fitted model. ``starts`` are those the parameter is held from: none,
    and the model itself where its fit takes a start."""

    estimate: float
    low: float
    high: float
    fit: Callable[[float, Any], Any]
    starts: tuple


#: The steps from the estimate to a held value a refit is followed along
#: where neither start reached a maximum (or the drop is larger than
#: expected, which a refit stopped short gives too).
STEPS = 8


def _hold(problem: _Problem, value: float) -> _Held:
    """The best of the refits with the parameter held at ``value``: from
    the fit's own start and from the model's estimate, and, where neither
    ran or reached a verified maximum, followed there (:func:`_follow`)."""
    best = _best_of(
        [lambda s=s: problem.fit(value, s) for s in problem.starts]
    )
    if best.maximum in (None, "unverified"):
        best = _follow(problem, value, best)
    return best


def _follow(problem: _Problem, value: float, best: _Held) -> _Held:
    """The better of ``best`` and the refit followed to ``value`` from the
    estimate: held at steps on the way, each refit the start of the next
    (even steps of a positive parameter's log)."""
    if len(problem.starts) < 2:
        return best
    positive = problem.low == 0 and problem.high == np.inf
    spaced = np.geomspace if positive and value > 0 else np.linspace
    way = spaced(problem.estimate, value, STEPS + 1)[1:-1]

    def fit() -> Any:
        at = problem.starts[-1]
        for step in [*way, value]:
            at = problem.fit(float(step), at)
        return at

    return _best_of([fit], best)


def _best_of(fits: list, best: _Held | None = None) -> _Held:
    """The best of the fits (functions to call) and ``best``; of two as
    good to rounding, one at a verified maximum."""
    best = best or _Held(np.inf)
    for fit in fits:
        with ignoring_warnings(), np.errstate(all="ignore"):
            try:
                found = fit()
                out = _Held(
                    float(found.neg_ll()), str(found.maximum), model=found
                )
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
                if not best.message:
                    best.message = str(e)
                continue
        if not np.isfinite(out.neg_ll):
            continue
        near = 1e-9 * max(1.0, abs(out.neg_ll))
        if out.neg_ll < best.neg_ll - near or (
            out.neg_ll <= best.neg_ll + near
            and out.maximum in AT_A_MAXIMUM
            and best.maximum not in AT_A_MAXIMUM
        ):
            best = out
    return best


class _Point:
    """A fit with nothing left to fit: the likelihood at the values
    held."""

    maximum = "verified"

    def __init__(self, value: float) -> None:
        self._value = float(value)

    def neg_ll(self) -> float:
        return self._value


def _plain_problem(model: Any, x: str) -> _Problem:
    """A ``Parametric`` model's held refits."""
    from . import _bootstrap

    index = model.param_map[x]
    low, high = model.bounds[index]
    estimate = _bootstrap._point(model)[_bootstrap._point_index(model, x)]
    held = _bootstrap._fixed(model)
    data = model.data
    t = np.asarray(data["t"], dtype=float).reshape(-1, 2)
    kwargs: dict[str, Any] = {
        "c": data["c"],
        "n": data["n"],
        "offset": model.offset,
        "lfp": model.lfp,
        "zi": model.zi,
    }
    if np.isfinite(t).any():
        kwargs["t"] = t
    if model.hr != 1:
        kwargs["hr"] = model.hr
    names = sorted(model.param_map, key=model.param_map.__getitem__)
    free = [n for n in names if n not in held and n != x]

    def init(start: Any) -> list:
        point = _bootstrap._point(start)
        out = []
        for name in free:
            at = float(point[_bootstrap._point_index(start, name)])
            if name in ("lfp_p", "f0") and name not in model.dist.param_map:
                # (on its edge the search's scale for it is infinite)
                at = float(np.clip(at, 1e-3, 0.999))
            out.append(at)
        return out

    def fit(value: float, start: Any) -> Any:
        more = {} if start is None else {"init": init(start)}
        fixed = {**held, x: value}
        return model.dist.fit(data["x"], fixed=fixed, **kwargs, **more)

    starts = (None, model) if free else (None,)
    return _Problem(float(estimate), _low(low), _high(high), fit, starts)


def _regression_problem(model: Any, x: str) -> _Problem:
    """A parametric regression model's held refits, on its own rows (its
    start-stop rows for a time-varying-covariate fit) by its own fitter,
    its columns named as they were."""
    from surpyval.univariate.regression._aliasing import covariate_columns
    from surpyval.univariate.regression._fit_skeleton import centred_copy

    names = list(model.parameter_names)
    index = names.index(x)
    low, high = model.parameter_bounds[index]
    held = {k: v for k, v in model.fixed.items() if k != model.life_parameter}
    # An aliased coefficient is 0 in the model. Left free, the refit would
    # estimate it in place of the one held, and find no drop at all.
    held.update({k: 0.0 for k in model._held() if k not in model.fixed})
    estimate = float(np.asarray(model.params, dtype=float)[index])
    data = model.data
    centred = model._has_center()
    if model.is_tvc:
        rows = model._tvc_fit_rows
        call, Z = model.model.fit_tvc, rows["Z"]
        kwargs = {k: rows[k] for k in ("i", "xl", "xr", "c", "n")}
    else:
        call, Z = model.model.fit, np.asarray(data.Z, dtype=float)
        kwargs = {"x": data.x, "c": data.c, "n": data.n}
        t = np.asarray(data.t, dtype=float)
        if np.isfinite(t).any():
            kwargs["t"] = t
    if centred:
        kwargs["center"] = True
    takes = inspect.signature(call).parameters
    takes_init = "init" in takes or any(
        p.kind is p.VAR_KEYWORD for p in takes.values()
    )
    known = {*model._held(), x}
    if model.life_parameter:
        known.add(model.life_parameter)
    nothing_free = len(known) == len(names)

    # Which way the others move with the parameter, to first order: the
    # refits start there, so that one held far from the estimate starts
    # near its maximum (a spline's coefficients move together, and moving
    # one alone makes a baseline that falls)
    lean = np.zeros(len(names))
    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            row = np.asarray(model.covariance(), dtype=float)[index]
            lean = np.nan_to_num(row / row[index], posinf=0.0, neginf=0.0)
        except (ValueError, np.linalg.LinAlgError):
            pass
    lean[index] = 1.0
    ranges = [(_low(a), _high(b)) for a, b in model.parameter_bounds]

    def fit(value: float, start: Any) -> Any:
        begin = np.array((start or model)._eval_params(), dtype=float)
        at = begin + (value - begin[index]) * lean
        inside = all(a < v < b for v, (a, b) in zip(at, ranges))
        if start is None or not inside:
            at = begin
        at[index] = value
        if nothing_free:
            # (the fit refuses to hold every parameter: the likelihood
            # there, by the fitter's own)
            rows_at = centred_copy(data, model.center) if centred else data
            return _Point(model.model.neg_ll(rows_at, *at))
        more = {} if start is None else {"init": at}
        with covariate_columns(
            model.feature_names, Z, getattr(model, "_model_spec", None)
        ):
            return call(Z=Z, fixed={**held, x: value}, **kwargs, **more)

    starts = (None, model) if takes_init and not nothing_free else (None,)
    return _Problem(estimate, _low(low), _high(high), fit, starts)


def _low(value: Any) -> float:
    return -np.inf if value is None else float(value)


def _high(value: Any) -> float:
    return np.inf if value is None else float(value)


# -- what can be checked ----------------------------------------------------


def _is_regression(model: Any) -> bool:
    from surpyval.univariate.regression.parametric_regression_model import (
        ParametricRegressionModel,
    )

    return isinstance(model, ParametricRegressionModel)


def _refuse_model(model: Any, regression: bool) -> None:
    """Refuse a model the check cannot refit with a parameter held."""
    fitter = model.model if regression else model.dist
    fit = getattr(fitter, "fit", None)
    if fit is None or "fixed" not in inspect.signature(fit).parameters:
        name = getattr(fitter, "name", type(fitter).__name__)
        raise ValueError(
            f"bound_check holds a parameter with fixed= and refits, and "
            f"{name}.fit takes no fixed=. Its parameter's exact bound, "
            "param_cb(method='exact') where it is offered, needs no "
            "likelihood approximation to check."
        )
    how = "MLE" if regression else model.method
    if how != "MLE" and getattr(model, "data", None) is not None:
        raise ValueError(
            "bound_check measures how far the likelihood falls from its "
            f"maximum, and this model was fitted by {how!r}, not maximum "
            "likelihood. Refit with how='MLE', or check the bound's "
            "coverage with coverage_check."
        )
    if getattr(model, "data", None) is None or (
        regression and model._restored
    ):
        raise ValueError(
            "bound_check refits the model to its data, which this one does "
            "not have (it was built from parameters, or restored with "
            "from_dict from a dict saved without them). Call it on the "
            "fitted model, or refit"
            + (
                "."
                if regression
                else ", or save the model with to_dict(with_data=True)."
            )
        )
    if getattr(model, "weighted", False):
        raise ValueError(
            "bound_check does not take a fit with weights w: the drop in a "
            "weighted likelihood is not chi-squared, so it has no expected "
            "value and no p-value. Use a bound from the robust covariance "
            "(param_cb(method='wald')) or the bootstrap (method="
            "'bootstrap')."
        )
    if getattr(model, "penalty", None) is not None:
        raise ValueError(
            "bound_check does not take a penalised fit: it has no "
            "confidence bounds to check. Refit without the penalty."
        )


def _refuse_parameter(model: Any, x: Any, regression: bool) -> None:
    """Refuse an ``x`` that is not an estimated parameter ``fixed=`` can
    hold."""
    if regression:
        names = [n for n in model.parameter_names if n != model.life_parameter]
        fixed = set(model.fixed)
    else:
        from . import _bootstrap

        names = sorted(model.param_map, key=model.param_map.__getitem__)
        fixed = set(_bootstrap._fixed(model))
    if not isinstance(x, str):
        raise ValueError(
            f"x: name the parameter whose bound to check, one of {names}; "
            f"got {x!r}."
        )
    if regression and x == model.life_parameter:
        raise ValueError(
            f"x: {x!r} is not a parameter of this accelerated life model: "
            f"it is {model._life_relation()} at each stress. Check one of "
            f"the parameters fitted, {names}."
        )
    if x not in names:
        raise ValueError(
            f"x: unknown parameter {x!r}; expected one of {names}."
        )
    if x in fixed:
        raise ValueError(
            f"x: {x!r} is fixed (fixed= at fit), not estimated, so it has "
            "no bound to check. Check another parameter, or refit with "
            f"{x!r} free."
        )
    if regression and x in model._held():
        raise ValueError(
            f"x: {x!r} is aliased: the data cannot determine it, so it has "
            "no bound to check. Check another parameter, or refit without "
            "the columns it repeats."
        )


def advice(model: Any, name: Any, alpha_ci: float, bound: str) -> str | None:
    """What a warning about the likelihood-ratio bound on parameter
    ``name`` says to do: check it with ``bound_check``, as the call to
    make, or compare it with another method. ``None`` where the model has
    no such check or it does not take the fit or the parameter, and the
    warning names the other methods alone."""
    if not hasattr(model, "bound_check"):
        return None
    try:
        regression = _is_regression(model)
        _refuse_model(model, regression)
        _refuse_parameter(model, name, regression)
    except ValueError:
        return None
    call = f"{name!r}, alpha_ci={alpha_ci:g}"
    if bound != "two-sided":
        call += f", bound={bound!r}"
    # (every ``Parametric`` fit's ``param_cb`` offers the bootstrap)
    other = (
        "another of the methods param_cb offers"
        if regression
        else "method='bootstrap'"
    )
    return (
        f"Check it with bound_check({call}), which fits the model again "
        f"with {name!r} held at the bound, or compare it with {other}"
    )


def _bound_options(model: Any, options: Any) -> dict:
    """The bound's further keywords, checked against ``param_cb``'s."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError(
            "bound_options must be a dict of param_cb's own keywords (such "
            f"as {{'n_boot': 999, 'random_state': 1}}); got {options!r}."
        )
    own = sorted(str(k) for k in options if k in _OWN)
    if own:
        raise ValueError(
            f"bound_options: pass {', '.join(own)} as bound_check's own "
            "argument (the parameter's name is x), not in bound_options."
        )
    if "Z" in options:
        raise ValueError(
            "bound_options: Z asks param_cb for the distribution's "
            "parameter at covariate rows, which is a function of the "
            "fitted parameters, and bound_check does not check bounds on "
            "functions yet. Leave Z out to check a fitted parameter."
        )
    takes = set(inspect.signature(type(model).param_cb).parameters)
    takes -= {"self", "Z", *_OWN}
    unknown = sorted(str(k) for k in options if k not in takes)
    if unknown:
        raise ValueError(
            f"bound_options: {', '.join(unknown)} is not a keyword of "
            f"param_cb; it takes {', '.join(sorted(takes))}."
        )
    return dict(options)


def _check_values(values: Any, x: str, problem: _Problem) -> npt.NDArray:
    if values is None:
        return np.empty(0)
    try:
        out = np.atleast_1d(np.asarray(values, dtype=float))
    except (TypeError, ValueError):
        out = np.array([np.nan])
    if out.ndim != 1 or not np.isfinite(out).all():
        raise ValueError(
            f"values: give finite numbers to hold {x!r} at, one or a 1-D "
            f"array; got {values!r}."
        )
    if ((out < problem.low) | (out > problem.high)).any():
        raise ValueError(
            f"values: {x!r} can be held only within its range, "
            f"{problem.low:g} to {problem.high:g}; got {values!r}."
        )
    return out


# -- the check --------------------------------------------------------------


def _expected_drop(alpha_ci: float, bound: str) -> tuple[float, bool]:
    """The drop at a likelihood-ratio bound, the square of the normal
    quantile of its tail, and whether the bound is on the far side of the
    estimate (a one-sided level above one half)."""
    tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
    return float(ndtri(tail) ** 2), tail > 0.5


def _ends_there(problem: _Problem, value: float, held: _Held) -> bool:
    """Whether the likelihood ends at ``value``, where ``held`` was fitted:
    just past it, away from the estimate, the data are impossible (the
    fit started at ``held`` finds no likelihood, or refuses), as past a
    Uniform's end on the extreme observation."""
    gap = value - problem.estimate
    step = OUTWARD * max(abs(gap), 1e-6 * abs(value), 1e-300)
    # (either way from a maximum on an end of the likelihood)
    ways = (-1.0, 1.0) if gap == 0 else (np.sign(gap),)
    starts = [None if s is None else held.model for s in problem.starts]
    return any(
        not np.isfinite(
            _best_of(
                [
                    lambda s=s, way=way: problem.fit(value + way * step, s)
                    for s in starts
                ]
            ).neg_ll
        )
        for way in ways
    )


def _judge(
    held: _Held, drop: float, expected: float, tol: float, model_at: str
) -> str:
    """The verdict on one held value from its drop alone: ``"on"``,
    ``"below"`` or ``"above"`` the drop expected, or why it shows
    nothing. A drop below is shown whatever the refit reached: the true
    one is smaller still."""
    if not np.isfinite(held.neg_ll):
        return "refit failed"
    if drop < -tol:
        return "better fit"
    if model_at not in AT_A_MAXIMUM:
        return "model not at a maximum"
    # (no comparison holds where there is no expected drop, nan)
    if drop < expected - tol:
        return "below"
    if held.maximum not in AT_A_MAXIMUM:
        return "not confirmed"
    return "above" if drop > expected + tol else "on"


def bound_check(
    model: Any,
    x: Any,
    on: str,
    alpha_ci: float,
    bound: str,
    method: str | None,
    values: Any,
    bound_options: Any,
) -> BoundCheck:
    """``Parametric.bound_check`` and
    ``ParametricRegressionModel.bound_check`` (see their docstrings)."""
    if on != "param":
        raise ValueError(
            "bound_check checks a bound on a parameter, on='param'; bounds "
            f"on functions are not checked yet. Got on={on!r}: measure how "
            "often such a bound holds the truth with coverage_check(x, "
            "on=...)."
        )
    check_option("bound", bound, BOUNDS)
    check_alpha_ci(alpha_ci)
    if method is not None and not isinstance(method, str):
        raise ValueError(
            "method must be the name of one of param_cb's methods (such as "
            f"'lr', 'wald' or 'bootstrap'), or None; got {method!r}."
        )
    regression = _is_regression(model)
    _refuse_model(model, regression)
    _refuse_parameter(model, x, regression)
    options = _bound_options(model, bound_options)
    problem = (_regression_problem if regression else _plain_problem)(model, x)
    extra = _check_values(values, x, problem)

    # The bound itself: what it refuses and warns of is the user's, but
    # for the advice to check it, which is being done
    from surpyval._likelihood_ratio.check import bound_as_asked

    with bound_as_asked(instead=_BEING_CHECKED):
        out = model.param_cb(
            x, alpha_ci=alpha_ci, bound=bound, method=method, **options
        )
    ends = np.asarray(out, dtype=float).reshape(-1)
    sides = ["lower", "upper"] if bound == "two-sided" else [bound]
    is_lr = method is not None and canonical_bound_method(method, ("lr",)) == (
        "lr"
    )
    expected, far = _expected_drop(alpha_ci, bound)
    tol = RELATIVE * expected + ABSOLUTE
    base = float(model.neg_ll())

    drops: list[float] = []
    maxima: list[str | None] = []
    status: list[str] = []
    messages: list[str] = []

    def add(value: float, side: str) -> None:
        drop, state, held = np.nan, "", _Held(np.inf)
        if np.isnan(value):
            state = "missing"
        elif side != "value" and not problem.low < value < problem.high:
            state = "open"
        else:
            held = _hold(problem, value)
            if np.isfinite(held.neg_ll):
                drop = 2.0 * (held.neg_ll - base)
            target = expected if is_lr else np.nan
            state = _judge(held, drop, target, tol, model.maximum)
            if (
                side != "value"
                and drop > target + tol
                and held.maximum != "unverified"
            ):
                # (that one was followed already)
                held = _follow(problem, value, held)
                drop = 2.0 * (held.neg_ll - base)
                state = _judge(held, drop, target, tol, model.maximum)
            if not is_lr:
                state = "" if state == "on" else state
            elif side == "value":
                state = _place(value, state)
            else:
                state = _side(value, side, state, held)
        drops.append(drop)
        maxima.append(held.maximum)
        status.append(state)
        messages.append(held.message if state == "refit failed" else "")

    def _side(value: float, side: str, state: str, held: _Held) -> str:
        """The verdict on a likelihood-ratio bound's side."""
        below = (side == "lower") != far
        gap = value - problem.estimate
        if expected > ABSOLUTE and (gap > 0 if below else gap < 0):
            return "wrong side"
        if state == "below":
            return "open" if _ends_there(problem, value, held) else "short"
        return {"on": "agrees", "above": "past"}.get(state, state)

    def _place(value: float, state: str) -> str:
        """Where one of ``values`` is, against the region and the bound."""
        if state not in ("on", "below", "above"):
            return state
        if far:
            return "not judged"
        if bound != "two-sided":
            limited = value - problem.estimate
            if limited > 0 if bound == "lower" else limited < 0:
                return "not bounded"
        if state != "below":
            return "on the edge" if state == "on" else "outside"
        low = ends[0] if bound != "upper" else -np.inf
        high = ends[-1] if bound != "lower" else np.inf
        return (
            "inside, past the bound"
            if value < low or value > high
            else ("inside")
        )

    for value, side in zip(ends, sides):
        add(float(value), side)
    for value in extra:
        add(float(value), "value")
    drop = np.array(drops, dtype=float)
    with np.errstate(invalid="ignore"):
        p_value = erfc(np.sqrt(np.maximum(drop, 0.0) / 2.0))
    return BoundCheck(
        x=x,
        on=on,
        method=method,
        alpha_ci=float(alpha_ci),
        bound=bound,
        estimate=problem.estimate,
        sides=[*sides, *["value"] * extra.size],
        held=np.concatenate([ends, extra]),
        drop=drop,
        p_value=np.where(np.isnan(drop), np.nan, p_value),
        expected=expected if is_lr else float("nan"),
        tolerance=tol if is_lr else float("nan"),
        maximum=maxima,
        status=status,
        messages=messages,
    )
