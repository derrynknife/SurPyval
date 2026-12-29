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
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar
from scipy.special import erfc, ndtri

from surpyval import plotting
from surpyval.utils.aliases import own_name
from surpyval.utils.no_maximum import (
    AT_A_MAXIMUM,
    PASSED_CHECKS,
    reached,
    state_of_checks,
)
from surpyval.utils.validation import (
    BOUNDS,
    canonical_bound_method,
    check_alpha_ci,
    check_option,
)
from surpyval.utils.warnings import ignoring_warnings

from ._coverage_check import (
    BOUND_METHOD,
    FUNCTIONS,
    ON,
    _is_regression,
    check_points,
)
from ._function_check import (
    KNOWN,
    LEVEL,
    NO_DIGITS,
    OFFSETS,
    FunctionProblem,
    Margins,
    NotKnown,
    NotMet,
    Refit,
    _at,
    plain_problem,
    regression_problem,
    rows_error,
)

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
#: Where a limited-failure model's shape is held in turn to start a refit
#: from (``_second_starts``), as shares of its estimate.
SHAPES = (0.4, 0.55, 0.7, 0.85, 1.2, 1.5, 2.0)
#: How far outside a bound, relative to its distance from the estimate,
#: the parameter is held to see whether the likelihood has ended there.
OUTWARD = 1e-4
#: A drop this share of the one expected, or less, but not agreeing with it,
#: is not said to be past the region where the best fit is on a level (it is
#: at a parameter's infinity, and creeps up to it).
NEARLY = 1.01
#: How near a bound no parameters reach must come to one they do for it to
#: be the function's own end: the share a bound may be out by.
WITHIN = 1e-3
#: And how far a function is: less than a bound too short to agree is
#: short by.
PAST = 1e-5

#: A function's bound below this is 0, as near as a double can hold it
#: (the smallest normal one is 2.2e-308, where a search for 0 stops).
NEXT_TO_0 = 1e-307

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
        "open: the bound is the edge of its space, with nothing past it to "
        "hold; not judged (look inside it with values=)"
    ),
    "not held": (
        "not confirmed: the bound is at the end of its space that has "
        "everything past it (0, for an upper bound), or on a mass at 0, and "
        "cannot be held itself; hold values past it with values=, where one "
        "inside the region shows that the bound is short"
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
        "not confirmed: the model could not be fitted with it held there"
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
#: The other names ``cb`` takes for a function.
OTHER_NAMES = {"R": "sf", "F": "ff"}
#: The keywords of ``param_cb`` the check sets itself.
_OWN = ("name", "alpha_ci", "bound", "method")
#: And of ``cb``, ``quantile_cb`` and ``mean_cb``.
_OWN_FUNCTION = ("x", "p", "Z", "on", "alpha_ci", "bound", "method")


@dataclass(frozen=True, repr=False)
class BoundCheck:
    """The result of ``bound_check`` on a parametric model or a
    parametric regression: how much worse the fit gets with a parameter,
    or a function of the parameters, held at its bound, against what a
    likelihood-ratio bound should give.

    One entry per value held: the sides of the bound (``"lower"``,
    ``"upper"``), then each of ``values`` (``"value"``).

    Attributes
    ----------
    x : str, float or None
        The parameter; the time of a function, the probability of a
        quantile, or ``None`` for the mean.
    on : str
        What is bounded: ``"param"``, a function (``"sf"``, ``"ff"``,
        ``"Hf"``, ``"hf"``, ``"df"``), ``"quantile"`` or ``"mean"``.
    method : str or None
        The bound's method, as asked for.
    alpha_ci : float
        The bound's significance level.
    bound : str
        ``"two-sided"``, ``"lower"`` or ``"upper"``.
    estimate : float
        The model's estimate of what is bounded.
    sides : list of str
        What each entry is: ``"lower"``, ``"upper"`` or ``"value"``.
    held : numpy.ndarray
        The value it was held at.
    drop : numpy.ndarray
        ``2 * (neg_ll(held) - neg_ll(fit))``, twice how far the
        log-likelihood falls with it held there and everything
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
        What each held refit reached (``"verified"``, ``"not proven"``,
        ``"local maximum"``, ``"unverified"``, ``"no finite maximum"``);
        ``None`` where nothing was fitted.
    status : list of str
        Each entry's verdict in a word or two: for a bound ``"agrees"``,
        ``"short"``, ``"past"``, ``"wrong side"``, ``"open"``, ``"not
        held"``, ``"missing"``, ``"better fit"``, ``"not confirmed"``,
        ``"model not at a maximum"`` or ``"refit failed"``; for one of
        ``values``
        ``"inside"``, ``"outside"``, ``"on the edge"``, ``"inside, past
        the bound"``, ``"not bounded"`` (the side a one-sided bound does
        not limit) or one of the last four; ``""`` for a method with no
        expected drop.
    messages : list of str
        What the refit said where it failed, or why a drop that is the one
        expected does not confirm the bound, else ``""``.
    Z : numpy.ndarray or None
        The covariate row of a regression's function; ``None`` for a
        parameter and for a plain model.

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

    x: str | float | None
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
    Z: npt.NDArray | None = None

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
            (
                f"not confirmed: {said}"
                if said and status == "not confirmed"
                else VERDICTS[status] + (f" ({said})" if said else "")
            )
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

    def _what(self) -> str:
        """What is bounded, in a few words."""
        if self.on == "param":
            return str(self.x)
        if self.on == "mean":
            return "Mean"
        if self.on == "quantile":
            return f"Quantile at p = {self.x:g}"
        return f"{self.on} at x = {self.x:g}"

    def _call(self) -> str:
        """The bound method called, on what."""
        return _call_text(BOUND_METHOD[self.on], self.x, self.on, self.Z)

    def __repr__(self) -> str:
        header = "Bound Check"
        lines = [
            header,
            "=" * len(header),
            f"Bound            : {self._call()}, {self.bound}, "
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
        ax.set_xlabel(self._what())
        ax.set_ylabel("Drop, 2 (neg_ll held - neg_ll)")
        plotting.style_legend(ax, fontsize="small")
        return ax


def _call_text(
    name: str, x: Any, on: str, Z: Any, *more: str, check: bool = False
) -> str:
    """The call ``name(x, ...)`` of a bound, or of the ``check`` of it."""
    parts = [] if on == "mean" else [repr(x)]
    if on in FUNCTIONS or (check and on != "param"):
        parts.append(f"on={on!r}")
    if Z is not None:
        row = np.ravel(np.asarray(Z, dtype=float)).tolist()
        parts.append(f"Z={row!r}")
    return f"{name}({', '.join([*parts, *more])})"


def _number(value: float, spec: str) -> str:
    return "-" if np.isnan(value) else format(value, spec)


# -- the held refit ---------------------------------------------------------


@dataclass
class _Held:
    """One held refit: its ``neg_ll`` (``inf`` where none was found), what
    it reached, what the fit said where it raised, the model, and whether
    the likelihood is ``level`` along some direction from it. ``slid`` is
    a refit that slid towards the first failure (:func:`_slid`): this one,
    or one that this one was found in place of."""

    neg_ll: float
    maximum: str | None = None
    message: str = ""
    model: Any = None
    level: bool = False
    slid: _Held | None = None


@dataclass(frozen=True)
class _Problem:
    """What the check needs of a model: the parameter's ``estimate``, its
    range ``low`` to ``high`` (infinite where unbounded), and
    ``fit(value, start)``, the ordinary fit with the parameter held at
    ``value``, from the fit's own start (``None``) or from ``start``, a
    fitted model. ``starts`` are those the parameter is held from: none,
    and the model itself where its fit takes a start. ``others`` gives
    more, for a model whose held refit can have a second maximum, and
    ``best`` is the ``neg_ll`` of the model's own fit. ``rise`` gives the
    highest drop on the way to the first failure of a model whose offset is
    free (:func:`_rise_before_the_first`). ``margins`` says when a refit's
    likelihood is known too poorly to judge it."""

    estimate: float
    low: float
    high: float
    fit: Callable[[float, Any], Any]
    starts: tuple
    others: Callable[[], list] = list
    best: float = -np.inf
    rise: Callable[[], float] | None = None
    margins: Margins = field(default_factory=Margins)


#: The steps from the estimate to a held value a refit is followed along
#: where neither start reached a maximum (or the drop is larger than
#: expected, which a refit stopped short gives too).
STEPS = 8
#: How often a refit that stopped short of a level is gone on from
#: (:func:`_to_its_level`).
ON_TO_THE_LEVEL = 10


def _hold(problem: _Problem | FunctionProblem, value: float) -> _Held:
    """The best of the refits with the parameter held at ``value``: from
    the fit's own start and from the model's estimate, and, where neither
    ran or reached a verified maximum, followed there (:func:`_follow`);
    then from the problem's ``others``, of which a verified maximum alone
    counts, and not one above the model's own (an offset run on to the
    first failure, where the likelihood is unbounded). One that counts
    replaces such a run, and one that slid towards there (:func:`_slid`)
    and is kept with it.
    A function's are :meth:`FunctionProblem.hold`'s."""
    if isinstance(problem, FunctionProblem):
        return _hold_function(problem, value)
    best = _best_of(
        [lambda s=s: problem.fit(value, s) for s in problem.starts]
    )
    if best.maximum == "no finite maximum":
        best = _to_its_level(best)
    if best.maximum in (None, "unverified"):
        best = _follow(problem, value, best)
    # (one that slid past the model's own fit is ``ran_off`` below)
    above = best.neg_ll >= problem.best - 1e-9 * max(1.0, abs(best.neg_ll))
    slid = best if problem.rise and above and _slid(best) else None
    for start in problem.others():
        other = _best_of([lambda s=start: problem.fit(value, s)])
        near = 1e-9 * max(1.0, abs(other.neg_ll))
        if not (
            other.maximum in AT_A_MAXIMUM
            and other.neg_ll >= problem.best - near
        ):
            continue
        ran_off = (
            best.maximum not in AT_A_MAXIMUM
            and best.neg_ll < problem.best - near
        )
        if ran_off or other.neg_ll < best.neg_ll - near or best is slid:
            best = other
    best.slid = slid
    return best


#: How near the first failure an offset next to it is, as a share of the
#: data's spread.
NEXT_TO = 0.01
#: How many times the highest drop found on the way there
#: (:func:`_rise_before_the_first`) the true one may be. Its peak can be
#: narrow, and what was found was up to a third below it.
NEAR_THE_RISE = 2.0


def _to_the_first(model: Any) -> tuple[float, float]:
    """The first time an offset cannot pass, and the data's spread."""
    times = np.asarray(model.surv_data.x, dtype=float)
    end = model.bounds[model.param_map["gamma"]][1]
    return float(end), float(np.ptp(times[np.isfinite(times)]))


def _slid(held: _Held) -> bool:
    """Whether a refit stopped on its way to where the likelihood has no
    upper limit: at no maximum, with the offset next to the first failure,
    and a better fit with it ten times nearer. Its drop says how far it
    slid, and nothing of the parameter held (#2106)."""
    model = held.model
    if model is None or held.maximum in AT_A_MAXIMUM:
        return False
    end, spread = _to_the_first(model)
    gap = end - float(model.gamma)
    if not 0 < gap < NEXT_TO * spread:
        return False
    nearer = model.dist._neg_ll_func(
        model.surv_data,
        *model.params,
        end - gap / 10,
        model.f0,
        model.lfp_p,
        hr=model.hr,
    )
    return bool(nearer < held.neg_ll)


def _rise_before_the_first(
    model: Any, held: dict, fit_held: Callable
) -> Callable[[], float]:
    """The highest drop of the best fits with the offset held between the
    estimate's and the first failure, found when first asked for and kept.
    A region whose drop is below it ends before the first failure, on every
    parameter; one above it reaches there."""
    kept: list = []

    def drop(log_gap: float) -> float:
        value = _to_the_first(model)[0] - float(np.exp(log_gap))
        best = _best_of(
            [
                lambda: fit_held({**held, "gamma": value}),
                lambda: fit_held({**held, "gamma": value}, start=model),
            ]
        )
        return 2.0 * (best.neg_ll - float(model.neg_ll()))

    def rise() -> float:
        if not kept:
            end, spread = _to_the_first(model)
            far = min(end - float(model.gamma), spread)
            gaps = np.log(np.geomspace(far, 1e-7 * spread, 15))
            drops = np.array([drop(g) for g in gaps])
            drops[~np.isfinite(drops)] = -np.inf
            k = int(np.argmax(drops))
            near = gaps[max(k - 1, 0)], gaps[min(k + 1, gaps.size - 1)]
            top = minimize_scalar(
                lambda g: -drop(g),
                bounds=(near[1], near[0]),
                method="bounded",
                options={"maxiter": 8},
            )
            kept.append(max(float(drops[k]), -float(top.fun)))
        return kept[0]

    return rise


@dataclass(frozen=True)
class _TowardsTheFirst:
    """What a refit that slid towards the first failure (:func:`_slid`)
    shows of a region whose drop is ``expected``: ``rise`` is the
    problem's, or ``None`` where no refit can slide or no drop is
    expected."""

    rise: Callable[[], float] | None
    expected: float

    def judged(self, held: _Held) -> _Held:
        """The refit to judge: the one found in place of one that slid, or
        that one, where the region reaches the first failure and holds
        it."""
        if self.rise is None or held.slid is None:
            return held
        return held if self.rise() > self.expected else held.slid

    def shows_nothing(self, held: _Held) -> bool:
        """Whether ``held`` slid, and the region ends before the first
        failure or may do so (the highest drop found on the way there can
        be too low)."""
        if self.rise is None or not _slid(held):
            return False
        return NEAR_THE_RISE * self.rise() >= self.expected


def _hold_function(
    problem: FunctionProblem, value: float, near: Any = None
) -> _Held:
    """The refit with a function held at ``value``, its ``model`` the
    point it reached."""
    try:
        found = problem.hold(value, near)
    except NotKnown:
        return _Held(np.inf, message=NO_DIGITS)
    except NotMet:
        return _Held(
            np.inf,
            message="no values of the parameters were found that bring the "
            "function there",
        )
    held = _held_function(found)
    if near is None and not found.verified:
        held = _wider(problem, value, held)
    if near is None:
        for limit in problem.limits:
            held = _nearer_a_limit(limit, value, held)
    return held


def _nearer_a_limit(
    limit: FunctionProblem, value: float, best: _Held
) -> _Held:
    """The better of ``best`` and the refit of a model the family tends to
    (``limit``) with the function held there. Members come as near that
    model as any do, but a refit of them stops on the way: it said "past"
    of the right upper bound on a quantile of an ExpoWeibull whose region
    ends at its power law."""
    try:
        found = limit.hold(value)
    except NotMet:
        return best
    nearly = (
        LEVEL if best.maximum not in PASSED_CHECKS and found.verified else 0.0
    )
    if not found.neg_ll < best.neg_ll + nearly:
        return best
    return replace(_held_function(found), model=None)


def _wider(problem: FunctionProblem, value: float, best: _Held) -> _Held:
    """The better of ``best`` and the refits started further out."""
    try:
        wide = problem.hold_wide(value)
    except NotKnown:
        return best
    if wide is None or wide.neg_ll > best.neg_ll:
        return best
    return _held_function(wide)


@dataclass(frozen=True)
class _SecondLook:
    """Whether a refit that has what is held outside the region, or on its
    edge, is at the lower of two maxima: the one to judge, found by a look
    elsewhere. ``over`` is the refit's drop less the one expected (``nan``
    where none is), and ``tol`` how near the two are to agree."""

    model: Any
    x: Any
    problem: _Problem | FunctionProblem
    first: _TowardsTheFirst
    tol: float

    def __call__(
        self, value: float, asked: bool, held: _Held, over: float
    ) -> _Held:
        """``asked`` says that ``value`` is the user's and not a bound."""
        if not over >= -self.tol:
            return held
        settled = held.maximum != "unverified"
        plain = not _is_regression(self.model)
        free = _free_parameters(self.model) if plain else 0
        if free == 2 and _is_truncated(self.model):
            found = _elsewhere(self.model, self.x, self.problem, value, held)
            now = over + 2.0 * (found.neg_ll - held.neg_ll)
            # (one that has not settled, and is outside or on the edge as
            # well, says less than one that has)
            if (
                not settled
                or found.maximum in PASSED_CHECKS
                or now < -self.tol
            ):
                held, over = found, now
        # (one that came unverified was followed already; and with two
        # parameters none of the values asked for was found to be wrong)
        if over > self.tol and settled and (free > 2 or not asked):
            followed = _follow(self.problem, value, held)
            if not self.first.shows_nothing(followed):
                return followed
        return held


def _free_parameters(model: Any) -> int:
    """How many parameters of a distribution were estimated."""
    from . import _bootstrap

    return len(set(model.param_map) - set(_bootstrap._fixed(model)))


def _elsewhere(
    model: Any,
    x: Any,
    problem: _Problem | FunctionProblem,
    value: float,
    best: _Held,
) -> _Held:
    """The better of ``best`` and the refits from the other places where
    what is held is ``value``, for a distribution with two free parameters
    (:meth:`FunctionProblem.hold_elsewhere`): a refit followed from the
    estimate stays at the nearer of two maxima."""
    if isinstance(problem, FunctionProblem):
        found = problem.hold_elsewhere(value, best.neg_ll)
        if found is None or not found.neg_ll < best.neg_ll - LEVEL:
            return best
        return _held_function(found)
    if model.offset or model.lfp or model.zi:
        return best
    from . import _bootstrap

    index = _bootstrap._point_index(model, x)
    function = plain_problem(model, "sf", 0.0)
    where = [c.index for c in function.surface.coordinates]
    if index not in where:
        return best
    k = where.index(index)
    at = function.surface.coordinates[k].to(value)
    found = function.hold_elsewhere(value, best.neg_ll, lambda z: z[k] - at)
    if found is None or not found.neg_ll < best.neg_ll - LEVEL:
        return best
    held = _held_function(found)
    theta = function.surface.theta(found.z)
    held.model = _at(model)
    held.model.params = np.array(theta[1 : 1 + len(model.params)])
    return held


def _held_function(found: Refit) -> _Held:
    state = reached(found.verified)
    return _Held(found.neg_ll, state, model=found.z, level=found.level)


def _follow(
    problem: _Problem | FunctionProblem, value: float, best: _Held
) -> _Held:
    """The better of ``best`` and the refit followed to ``value`` from the
    estimate: held at steps on the way, each refit the start of the next
    (even steps of a positive parameter's log). A function's refit was
    followed there to begin with, and is started again from further out."""
    if isinstance(problem, FunctionProblem):
        # (one not verified was already)
        done = best.maximum not in PASSED_CHECKS
        return best if done else _wider(problem, value, best)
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

    return _to_its_level(_best_of([fit], best))


def _to_its_level(held: _Held) -> _Held:
    """``held``, or where that refit stopped short of a maximum, the one
    gone on from it to the maximum, or to the level the likelihood rises to
    on the way to a parameter's infinity, by the refit that holds a function
    (:meth:`FunctionProblem.highest`). A GeneralizedGamma's best fit with
    ``mu`` held can be there, as ``lambda`` runs off, and an ordinary fit
    creeps up to it.

    Not with an offset to fit, whose likelihood can rise without end, nor
    for a regression."""
    from . import _bootstrap

    model = held.model
    if (
        model is None
        or held.maximum in AT_A_MAXIMUM
        or _is_regression(model)
        or not hasattr(model.dist, "_neg_ll_func")
        or (model.offset and "gamma" not in _bootstrap._fixed(model))
    ):
        return held
    with ignoring_warnings(), np.errstate(all="ignore"):
        # (nothing is held but what the fit held: any function will do)
        found = plain_problem(model, "sf", 0.0).highest(ON_TO_THE_LEVEL)
    if found is None or not found.neg_ll <= held.neg_ll + LEVEL:
        return held
    state = reached(True)
    return _Held(found.neg_ll, state, model=model, level=found.level)


def _best_of(fits: list, best: _Held | None = None) -> _Held:
    """The best of the fits (functions to call) and ``best``; of two as
    good to rounding, one at a verified maximum."""
    best = best or _Held(np.inf)
    for fit in fits:
        with ignoring_warnings(), np.errstate(all="ignore"):
            try:
                found = fit()
                out = _Held(
                    float(found.neg_ll()), state_of_checks(found), model=found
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
    held, and so its maximum."""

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

    def init(start: Any, names: list) -> list:
        point = _bootstrap._point(start)
        out = []
        for name in names:
            at = float(point[_bootstrap._point_index(start, name)])
            if name in ("lfp_p", "f0") and name not in model.dist.param_map:
                # (on its edge the search's scale for it is infinite)
                at = float(np.clip(at, 1e-3, 0.999))
            out.append(at)
        return out

    def fit_held(fixed: dict, start: Any = None) -> Any:
        free = [n for n in names if n not in fixed]
        more = {} if start is None else {"init": init(start, free)}
        return model.dist.fit(data["x"], fixed=fixed, **kwargs, **more)

    def fit(value: float, start: Any) -> Any:
        return fit_held({**held, x: value}, start)

    starts = (None, model) if free else (None,)
    others = _second_starts(model, free, held, fit_held)
    return _Problem(
        float(estimate),
        _low(low),
        _high(high),
        fit,
        starts,
        others,
        float(model.neg_ll()),
        (
            _rise_before_the_first(model, held, fit_held)
            if "gamma" in free
            else None
        ),
    )


def _second_starts(
    model: Any, free: list, held: dict, fit_held: Callable
) -> Callable[[], list]:
    """More starts for the refits of an offset or a limited-failure model
    with the parameter held, found when first asked for and kept: the ordinary
    fits with one more parameter held in turn at places to both sides of
    its estimate, the offset or else the distribution's last. With one
    held away from its estimate the likelihood can have two maxima, one
    near the first failure and one far from it, or two shapes with two
    scales (#2074), and a refit from the estimate stays at the one."""
    offset = "gamma" in free
    core = sorted(model.dist.param_map, key=model.dist.param_map.__getitem__)
    along = [n for n in reversed(core) if n in free]
    if len(free) < 2 or not (offset or (model.lfp and along)):
        return list
    kept: list = []
    asked: list = []

    def places() -> tuple[str, list]:
        if offset:
            times = np.asarray(model.surv_data.x, dtype=float)
            times = times[np.isfinite(times)]
            first = float(model.bounds[model.param_map["gamma"]][1])
            spread = float(np.ptp(times))
            return "gamma", [first - share * spread for share in OFFSETS]
        at = float(model.params[model.dist.param_map[along[0]]])
        return along[0], [at * share for share in SHAPES]

    def others() -> list:
        if not asked:
            asked.append(True)
            name, values = places()
            for value in values:
                with ignoring_warnings(), np.errstate(all="ignore"):
                    try:
                        kept.append(fit_held({**held, name: value}))
                    except (
                        ValueError,
                        ArithmeticError,
                        np.linalg.LinAlgError,
                    ):
                        continue
        return kept

    return others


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

    margins = Margins()

    def rows_of(center: Any) -> Any:
        return centred_copy(data, center) if centred else data

    def error(center: Any, at: Any) -> float:
        return rows_error(model.model, rows_of(center), at)

    known_at_fit = error(model.center, model._eval_params()) <= KNOWN

    def judged(found: Any, center: Any, at: Any) -> Any:
        """``found``, unless the error its likelihood can hold may change
        the verdict on it."""
        if known_at_fit and margins.unsafe(
            float(found.neg_ll()), error(center, at)
        ):
            raise ValueError(NO_DIGITS)
        return found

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
            rows_at = rows_of(model.center)
            point = _Point(model.model.neg_ll(rows_at, *at))
            return judged(point, model.center, at)
        more = {} if start is None else {"init": at}
        with covariate_columns(
            model.feature_names, Z, getattr(model, "_model_spec", None)
        ):
            found = call(Z=Z, fixed={**held, x: value}, **kwargs, **more)
        return judged(found, found.center, found._eval_params())

    starts = (None, model) if takes_init and not nothing_free else (None,)
    return _Problem(
        estimate, _low(low), _high(high), fit, starts, margins=margins
    )


def _is_truncated(model: Any) -> bool:
    """Whether the distribution was fitted to truncated data, on which the
    likelihood with something held has two maxima more often."""
    return bool(np.isfinite(np.asarray(model.data["t"], dtype=float)).any())


def _low(value: Any) -> float:
    return -np.inf if value is None else float(value)


def _high(value: Any) -> float:
    return np.inf if value is None else float(value)


# -- what can be checked ----------------------------------------------------


def _refuse_model(model: Any, regression: bool, on: str = "param") -> None:
    """Refuse a model the check cannot refit with a parameter, or a
    function (``on``), held."""
    fitter = model.model if regression else model.dist
    fit = getattr(fitter, "fit", None)
    if on != "param":
        _refuse_function(model, fitter, regression, on)
    elif fit is None or "fixed" not in inspect.signature(fit).parameters:
        name = getattr(fitter, "name", type(fitter).__name__)
        raise ValueError(
            f"bound_check holds a parameter with fixed= and refits, and "
            f"{name}.fit takes no fixed=. Its parameter's exact bound, "
            "param_cb(method='exact') where it is offered, needs no "
            "likelihood approximation to check."
        )
    how = getattr(model, "how", "MLE") if regression else model.method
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
            f"({BOUND_METHOD[on]}(method='wald')) or the bootstrap (method="
            "'bootstrap')."
        )
    if getattr(model, "penalty", None) is not None:
        raise ValueError(
            "bound_check does not take a penalised fit: it has no "
            "confidence bounds to check. Refit without the penalty."
        )


def _doubt(model: Any, regression: bool) -> str | None:
    """Why no drop confirms a likelihood-ratio bound of ``model``, though
    it is the one expected: its family says that the search for one can
    miss a part of the region (``_lr_can_be_short``), and a refit that is
    started around the same estimate can miss the same part. ``None`` for
    the other families."""
    from . import _bootstrap

    family = model.distribution if regression else model.dist
    says = getattr(family, "_lr_can_be_short", None)
    if says is None:
        return None
    return says(set(model.fixed) if regression else _bootstrap._fixed(model))


def _doubted(state: str, message: str, doubt: str | None) -> tuple[str, str]:
    """A verdict and what is said with it, where ``doubt`` (:func:`_doubt`)
    says why a drop as expected confirms nothing."""
    if doubt is None or state not in ("agrees", "on the edge"):
        return state, message if state == "refit failed" else ""
    return "not confirmed", (
        "the drop is the one expected, but this check can miss what the "
        f"search missed: {doubt}. Compare with method='bootstrap'"
    )


def function_advice(
    model: Any, on: str, x: Any, alpha_ci: float, bound: str, Z: Any = None
) -> str | None:
    """What a warning about the likelihood-ratio bound on a function says
    to do, as :func:`advice` does of a parameter's: the ``bound_check``
    call, for the one point ``x`` asked for or for each of several.
    ``Z`` is the bound's covariate rows, prepared. ``None`` where the
    check does not take the fit or the function, or cannot confirm it
    (:func:`_doubt`)."""
    if not hasattr(model, "bound_check"):
        return None
    if on not in (*OTHER_NAMES, *BOUND_METHOD):
        return None  # no function's name: the bound's own refusal says so
    on = OTHER_NAMES.get(on, on)
    try:
        regression = _is_regression(model)
        _refuse_model(model, regression, on)
    except ValueError:
        return None
    if _doubt(model, regression) is not None:
        return None
    points = np.ravel(np.asarray([0.0] if on == "mean" else x, dtype=float))
    more = [f"alpha_ci={alpha_ci:g}"]
    if bound != "two-sided":
        more.append(f"bound={bound!r}")
    parts = [] if on == "mean" else ["p" if on == "quantile" else "x"]
    several = points.size != 1
    if not several and parts:
        parts = [repr(float(points[0]))]
    parts.append(f"on={on!r}")
    if regression:
        rows = np.atleast_2d(np.asarray(Z, dtype=float))
        one = rows.shape[0] == 1
        several = several or not one
        parts.append(f"Z={rows[0].tolist()!r}" if one else "Z=row")
    call = f"bound_check({', '.join([*parts, *more])})"
    each = f" (one {'p' if on == 'quantile' else 'x'} a call)"
    if regression:
        each = " (one point and one covariate row a call)"
    each = each if several else ""
    name = BOUND_METHOD[on]
    other = (
        f"another of the methods {name} offers"
        if regression
        else "method='bootstrap'"
    )
    return (
        f"Check it with {call}{each}, which fits the model again with it "
        f"held at the bound, or compare it with {other}"
    )


def _refuse_function(
    model: Any, fitter: Any, regression: bool, on: str
) -> None:
    """Refuse a model none of whose functions, or not ``on``, the check
    can hold."""
    name = getattr(fitter, "name", type(fitter).__name__)
    if not hasattr(fitter, "neg_ll" if regression else "_neg_ll_func"):
        raise ValueError(
            f"bound_check of a bound on a function fits {name} again by its "
            "likelihood over its parameters, which it does not have."
        )
    if on == "quantile" and getattr(fitter, "discrete", False):
        raise ValueError(
            f"bound_check does not take a quantile of {name}, a discrete "
            "distribution: it moves in steps, so it cannot be held at a "
            "value. A bound k on it is read from the bounds on ff: check "
            "those with bound_check(k, on='ff')."
        )


def _function_point(on: str, x: Any) -> float | None:
    """The one time, or probability, a function's bound is checked at."""
    if on == "mean":
        if x is not None:
            raise ValueError(
                f"x: on='mean' checks mean_cb, which takes no x; got {x!r}. "
                "Leave x out."
            )
        return None
    points = check_points(on, x)
    if points.size != 1:
        raise ValueError(
            f"x: bound_check checks one bound at a time; got {points.size} "
            f"points for on={on!r}. Call it once for each."
        )
    return float(points[0])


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
    no such check, it does not take the fit or the parameter, or it cannot
    confirm the bound (:func:`_doubt`), and the warning names the other
    methods alone."""
    if not hasattr(model, "bound_check"):
        return None
    try:
        regression = _is_regression(model)
        _refuse_model(model, regression)
        _refuse_parameter(model, name, regression)
    except ValueError:
        return None
    if _doubt(model, regression) is not None:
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


def _bound_options(model: Any, options: Any, on: str = "param") -> dict:
    """The bound's further keywords, checked against its method's."""
    if options is None:
        return {}
    name = BOUND_METHOD[on]
    if not isinstance(options, dict):
        raise ValueError(
            f"bound_options must be a dict of {name}'s own keywords (such "
            f"as {{'n_boot': 999, 'random_state': 1}}); got {options!r}."
        )
    sets = _OWN if on == "param" else _OWN_FUNCTION
    own = sorted(str(k) for k in options if k in sets)
    if own:
        raise ValueError(
            f"bound_options: pass {', '.join(own)} as bound_check's own "
            "argument (what is bounded is x), not in bound_options."
        )
    if on == "param" and "Z" in options:
        raise ValueError(
            "bound_options: Z asks param_cb for the distribution's "
            "parameter at covariate rows, which is a function of the "
            "fitted parameters that bound_check does not check. Leave Z out "
            "to check a fitted parameter."
        )
    takes = set(inspect.signature(getattr(type(model), name)).parameters)
    takes -= {"self", "Z", *sets}
    unknown = sorted(str(k) for k in options if k not in takes)
    if unknown:
        raise ValueError(
            f"bound_options: {', '.join(unknown)} is not a keyword of "
            f"{name}; it takes {', '.join(sorted(takes))}."
        )
    return dict(options)


def _check_values(
    values: Any, what: str, problem: _Problem | FunctionProblem
) -> npt.NDArray:
    if values is None:
        return np.empty(0)
    try:
        out = np.atleast_1d(np.asarray(values, dtype=float))
    except (TypeError, ValueError):
        out = np.array([np.nan])
    if out.ndim != 1 or not np.isfinite(out).all():
        raise ValueError(
            f"values: give finite numbers to hold {what} at, one or a 1-D "
            f"array; got {values!r}."
        )
    if ((out < problem.low) | (out > problem.high)).any():
        raise ValueError(
            f"values: {what} can be held only within its range, "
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


def _function_ends_there(
    problem: FunctionProblem,
    value: float,
    held: _Held,
    highest: float,
    way: float,
) -> bool:
    """Whether a function's bound at ``value``, whose drop is smaller than
    expected, is right all the same: just past it, away from the estimate,
    no values of the parameters whose ``neg_ll`` is below ``highest``, the
    region's, are found (``way`` is -1 for a lower end, 1 for an upper
    one). So it is where the function has its own maximum inside the
    region (an Exponential's density at a time, over its rate), and where
    the likelihood ends. Where nothing brings the function to ``value``
    itself, a hair inside it must be in the region: the maximum is then at
    a parameter's infinity (a negative binomial's at its Poisson limit)."""
    gap = abs(value - problem.estimate)
    if gap <= 1e-9 * abs(value) or not np.isfinite(gap):
        gap = abs(value)
    if not np.isfinite(held.neg_ll):
        inside = _hold_function(problem, value - way * WITHIN * gap)
        return inside.neg_ll < highest
    past = value + way * PAST * gap
    if not problem.low < past < problem.high:
        return True
    return not (
        _hold_function(problem, past, held.model).neg_ll < highest
        or _hold_function(problem, past).neg_ll < highest
    )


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
    if held.level and expected + tol < drop < NEARLY * expected:
        return "not confirmed"
    return "above" if drop > expected + tol else "on"


def _checked(
    model: Any,
    x: Any,
    on: Any,
    alpha_ci: Any,
    bound: Any,
    method: Any,
    Z: Any,
) -> tuple[Any, npt.NDArray | None]:
    """The arguments checked: what is bounded, ``x``, and the covariate
    row of a regression's function (``None`` for the rest)."""
    if on not in ON:
        raise ValueError(
            f"on: bound_check checks a bound on one of {', '.join(ON)}; got "
            f"{on!r}. Compare another bound with the same bound by another "
            "method."
        )
    check_option("bound", bound, BOUNDS)
    check_alpha_ci(alpha_ci)
    if method is not None and not isinstance(method, str):
        raise ValueError(
            f"method must be the name of one of {BOUND_METHOD[on]}'s methods "
            f"(such as 'lr', 'wald' or 'bootstrap'), or None; got {method!r}."
        )
    regression = _is_regression(model)
    _refuse_model(model, regression, on)
    if on == "param":
        if Z is not None:
            raise ValueError(
                "Z: on='param' checks param_cb of a fitted parameter, which "
                f"takes no covariate row; got {Z!r}. Leave Z out."
            )
        _refuse_parameter(model, x, regression)
        return x, None
    x = _function_point(on, x)
    if not regression:
        return x, None
    from surpyval.univariate.regression._coverage_check import (
        covariate_vector,
    )

    return x, covariate_vector(model, Z, on)


def _bound_itself(
    model: Any, x: Any, row: npt.NDArray | None, on: str, asked: dict
) -> npt.NDArray:
    """The bound checked, by its own method. What it refuses and warns of
    is the user's, but for the advice to check it, which is being done."""
    from surpyval._likelihood_ratio.check import bound_as_asked

    given: list[Any] = [] if on == "mean" else [x]
    if row is not None:
        given.append(row)
    if on in FUNCTIONS:
        asked = {**asked, "on": on}
    # (where no check confirms it, the warning names another method)
    sure = _doubt(model, _is_regression(model)) is None
    with bound_as_asked(instead=_BEING_CHECKED if sure else None):
        out = getattr(model, BOUND_METHOD[on])(*given, **asked)
    return np.asarray(out, dtype=float).reshape(-1)


def _own_name(on: Any) -> Any:
    """The name the check has for the function ``cb`` calls ``on``."""
    return OTHER_NAMES.get(on, on) if isinstance(on, str) else on


def _or_0(problem: _Problem | FunctionProblem, value: float) -> float:
    """A bound, or 0 for one on a function that is next to it
    (``NEXT_TO_0``)."""
    next_to = isinstance(problem, FunctionProblem) and 0 < value < NEXT_TO_0
    return 0.0 if next_to else value


def _refitted_as(model: Any, name: str | None) -> Any:
    """The model whose refits hold the parameter ``name``, or a function
    (``None``): ``model`` itself, but for a coefficient or a function of
    an additive hazards model whose rate took in a constant column. Its
    rate at 0 stops at 0 where the model's hazard there does not, so it is
    refitted about the covariate means, as its bounds are worked out."""
    if not _is_regression(model):
        return model
    if name in list(model.parameter_names)[: model.k_dist]:
        return model
    from surpyval.univariate.regression.additive_hazards._about_means import (
        about_the_means,
    )

    return about_the_means(model)


def _set_up(
    model: Any,
    x: Any,
    row: npt.NDArray | None,
    on: str,
    asked: dict,
    values: Any,
) -> tuple[_Problem | FunctionProblem, npt.NDArray, npt.NDArray]:
    """The held refits, the further ``values`` to hold, and the bound."""
    problem: _Problem | FunctionProblem
    if on == "param":
        regression = _is_regression(model)
        make = _regression_problem if regression else _plain_problem
        problem = make(_refitted_as(model, x), x)
        extra = _check_values(values, repr(x), problem)
        return problem, extra, _bound_itself(model, x, row, on, asked)
    # (a model whose bound is refused may have no problem to make)
    ends = _bound_itself(model, x, row, on, asked)
    if row is None:
        problem = plain_problem(model, on, x)
        problem.limits = _limit_problems(model, on, x)
        problem.far = _far_members(model)
    else:
        problem = regression_problem(_refitted_as(model, None), on, x, row)
    return problem, _check_values(values, on, problem), ends


#: A family whose likelihood, with a function held, can have two peaks far
#: apart along one parameter: that parameter, a place by each peak, and the
#: estimate from which a fit is by the second.
FAR = {"ExpoWeibull": ("beta", 3.0, 100.0, 30.0)}


def _far_members(model: Any) -> Callable[[], list]:
    """The best member at the peak that the fit is not by (``FAR``), as a
    list of its parameters for a function's refits to start from, fitted
    when first asked for and kept. An ExpoWeibull's likelihood has a peak
    at a ``beta`` of a few units and one by the power law, at a ``beta`` of
    a hundred and more: a refit from the one stayed there, with a drop of
    2.93 where the other's is 1.59, or did not bring the function to the
    value at all."""
    from . import _bootstrap

    name, near, far, between = FAR.get(
        own_name(model.dist), ("", 0.0, 0.0, 0.0)
    )
    if not name or name in _bootstrap._fixed(model):
        return list
    kept: list = []

    def members() -> list:
        if not kept:
            at = float(model.params[model.dist.param_map[name]])
            held = _best_of(
                [
                    lambda: _plain_problem(model, name).fit(
                        near if at > between else far, None
                    )
                ]
            )
            kept.append(
                []
                if held.model is None
                else [np.array(_bootstrap._point(held.model), dtype=float)]
            )
        return kept[0]

    return members


def _limit_problems(model: Any, on: str, x: Any) -> list[FunctionProblem]:
    """The held refits of the same function of each model the family tends
    to at an edge of its parameters' space (``_lr_limit_fits``), for a
    model with none of an offset, a limited failure population, zero
    inflation and a hazard ratio."""
    if model.offset or model.lfp or model.zi or model.hr != 1:
        return []
    with ignoring_warnings(), np.errstate(all="ignore"):
        return [
            plain_problem(limit.model, on, x)
            for limit in model._lr_searches()._lr_limit_fits()
        ]


def _limit_level(model: Any) -> float | None:
    """The ``neg_ll`` of the model a family tends to at an edge of its
    parameters' space (the GeneralizedF's asymmetric Laplace, the
    ExpoWeibull's power law and Frechet), which the likelihood-ratio bounds
    are measured from where it is the better fit; ``None`` for a family
    without one, and where those bounds are refused."""
    if _is_regression(model):
        return None
    with ignoring_warnings(), np.errstate(all="ignore"):
        try:
            searches = model._lr_extended() or model._lr_searches()
        except ValueError:
            return None
        return searches._lr_supremum_nll()


def _measured_from(
    model: Any, problem: _Problem | FunctionProblem
) -> tuple[float, str]:
    """The ``neg_ll`` a drop is measured from, and what the model's fit is
    at (``Parametric.maximum``). A function's refits say more of a fit that
    is at no verified maximum: whether one from it finds a better."""
    base, state = float(model.neg_ll()), state_of_checks(model)
    if state == "local maximum" and not _is_regression(model):
        state = "no finite maximum"  # (a limit of the family is higher)
    if state == "no finite maximum":
        limit = _limit_level(model)
        if limit is not None and limit < base:
            return limit, reached(True)
    if state in AT_A_MAXIMUM or not isinstance(problem, FunctionProblem):
        return base, state
    highest = problem.highest()
    if highest is None:
        return base, state
    if state == "no finite maximum":
        # The fit stops on the way to the level the likelihood rises to,
        # and the region is measured from that level
        return min(base, highest.neg_ll), reached(True)
    settled = highest.neg_ll > base - LEVEL
    return base, reached(True) if settled else state


def bound_check(
    model: Any,
    x: Any,
    on: str,
    alpha_ci: float,
    bound: str,
    method: str | None,
    values: Any,
    bound_options: Any,
    Z: Any = None,
) -> BoundCheck:
    """``Parametric.bound_check`` and
    ``ParametricRegressionModel.bound_check`` (see their docstrings)."""
    on = _own_name(on)
    x, row = _checked(model, x, on, alpha_ci, bound, method, Z)
    regression = _is_regression(model)
    options = _bound_options(model, bound_options, on)
    asked = {"alpha_ci": alpha_ci, "bound": bound, "method": method, **options}
    problem, extra, ends = _set_up(model, x, row, on, asked, values)
    sides = ["lower", "upper"] if bound == "two-sided" else [bound]
    is_lr = method is not None and canonical_bound_method(method, ("lr",)) == (
        "lr"
    )
    expected, far = _expected_drop(alpha_ci, bound)
    tol = RELATIVE * expected + ABSOLUTE
    base, model_at = _measured_from(model, problem)
    levels = (base, base + expected / 2.0) if is_lr else (base,)
    problem.margins.levels = levels
    problem.margins.tol = tol / 2.0
    # A level that leaves the fit out has its region to one side of the
    # estimate, which a right bound can then be past
    holds_the_fit = 2.0 * (float(model.neg_ll()) - base) <= expected
    # (at a level of one half the bound is the estimate)
    doubt = _doubt(model, regression) if expected > ABSOLUTE else None

    drops: list[float] = []
    maxima: list[str | None] = []
    status: list[str] = []
    messages: list[str] = []

    rise = problem.rise if is_lr and isinstance(problem, _Problem) else None
    first = _TowardsTheFirst(rise, expected)
    again = _SecondLook(model, x, problem, first, tol)

    def add(value: float, side: str) -> None:
        drop, state, held = np.nan, "", _Held(np.inf)
        value = value if side == "value" else _or_0(problem, value)
        if np.isnan(value):
            state = "missing"
        elif side != "value" and not problem.low < value < problem.high:
            below = (side == "lower") != far
            near = value >= problem.high if below else value <= problem.low
            known = isinstance(problem, FunctionProblem) and problem.known
            state = "not held" if near and not known else "open"
        elif (
            side != "value"
            and isinstance(problem, FunctionProblem)
            and value == problem.over_a_range
        ):
            state = "not held"
        else:
            held = first.judged(_hold(problem, value))
            if np.isfinite(held.neg_ll):
                drop = 2.0 * (held.neg_ll - base)
            target = expected if is_lr else np.nan
            state = _judge(held, drop, target, tol, model_at)
            looked = again(value, side == "value", held, drop - target)
            if looked is not held:
                held = looked
                drop = 2.0 * (held.neg_ll - base)
                state = _judge(held, drop, target, tol, model_at)
            if first.shows_nothing(held):
                state = "not confirmed"
            if not is_lr:
                state = "" if state == "on" else state
            elif side == "value":
                state = _place(value, state)
            else:
                state = _side(value, side, state, held)
        state, said = _doubted(state, held.message, doubt)
        drops.append(drop)
        maxima.append(held.maximum)
        status.append(state)
        messages.append(said)

    def _side(value: float, side: str, state: str, held: _Held) -> str:
        """The verdict on a likelihood-ratio bound's side."""
        below = (side == "lower") != far
        gap = value - problem.estimate
        if (
            holds_the_fit
            and expected > ABSOLUTE
            and (gap > 0 if below else gap < 0)
        ):
            return "wrong side"
        if isinstance(problem, FunctionProblem):
            if state in ("below", "refit failed"):
                highest = base + expected / 2.0
                way = -1.0 if below else 1.0
                if _function_ends_there(problem, value, held, highest, way):
                    return "open"
        elif state == "below" and _ends_there(problem, value, held):
            return "open"
        if state == "below":
            return "short"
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
        Z=row,
    )
