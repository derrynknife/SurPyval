import math
import operator
import textwrap
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.recurrent.inference import (
    LikelihoodInferenceMixin,
    check_alpha_ci,
)
from surpyval.recurrent.renewal._aged import AGED_GAP, AgedHazard
from surpyval.recurrent.renewal.event_counts import EventCountsMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.parametric.parametric import Parametric
from surpyval.univariate.regression._summary import format_table
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.linalg import scale_free_hessian, wald_bound_on_support
from surpyval.utils.model_data import RecurrentData, event_data
from surpyval.utils.no_maximum import (
    maximum_entry,
    maximum_line,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.numeric import solve_bracketed
from surpyval.utils.pickling import Rebuilt
from surpyval.utils.recurrent_data import notes_text
from surpyval.utils.validation import (
    BOUNDS,
    ask_for_99_percent,
    check_bound_method,
    check_option,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings, warn_no_covariance
from surpyval.utils.ways_out import names_its_missing_bounds

#: The values of the restoration parameter at which each family is a
#: perfect and a minimal repair process (#513): the Kijima ``q`` of the
#: generalized renewal process is 0 as good as new and 1 as bad as old;
#: the ARA ``rho`` is 1 as good as new and 0 as bad as old; the ARI
#: ``rho = 1`` removes all the intensity at each failure (the most an ARI
#: repair can; it is not a renewal process) and ``rho = 0`` is minimal
#: repair; the G1 ``q = 0`` is a renewal process and G1 has no minimal
#: repair (``None``). ``label`` names the perfect end in the conclusions.
_REPAIR_VALUES: dict[str, dict[str, Any]] = {
    "Generalized Renewal": {
        "perfect": 0.0,
        "minimal": 1.0,
        "label": "perfect",
    },
    "G1 Renewal": {"perfect": 0.0, "minimal": None, "label": "perfect"},
    "ARA Renewal": {"perfect": 1.0, "minimal": 0.0, "label": "perfect"},
    "ARI Recurrence": {
        "perfect": 1.0,
        "minimal": 0.0,
        "label": "maximal",
    },
}
# With covariates (``renewal_regression``) the repair is the same one
_REPAIR_VALUES.update(
    {
        f"Proportional Intensity {kind}": _REPAIR_VALUES[kind]
        for kind in list(_REPAIR_VALUES)
    }
)
#: The public name of the repair values (``diagnose()``'s repair checks).
REPAIR_VALUES = _REPAIR_VALUES


#: What the printout says of a fit kept at an ordinary peak below a limit.
_BELOW_A_LIMIT = (
    "Maximum: local. The likelihood has no highest point on this data, and\n"
    "      these are the estimates at an ordinary peak of it. See\n"
    "      model.maximum_check()."
)
#: Why there is no likelihood-ratio test or interval of such a fit
_NOT_THE_BEST = (
    "the fit is a local maximum of a likelihood with no highest point, and a "
    "likelihood ratio is taken from the highest"
)

#: What the printout says of a fit whose likelihood has no highest point.
_NO_HIGHEST_POINT = (
    "Maximum: local. Some item failed twice at one time, and the likelihood\n"
    "      has no highest point then: it rises without limit for a repair as\n"
    "      good as new and a hazard that is infinite at age 0. These are the\n"
    "      usual estimates."
)


@dataclass(frozen=True)
class RestrictedRepairFit:
    """One likelihood-ratio test of :meth:`RenewalModel.repair_test`: the
    model refitted with its restoration parameter held at one kind of
    repair, and the test of the full fit against it.

    Attributes
    ----------
    hypothesis : str
        ``"perfect repair"`` (``"maximal repair"`` for ARI) or ``"minimal
        repair"``.
    parameter : str
        The restoration parameter's name, ``"q"`` or ``"rho"``.
    value : float
        The value it is held at.
    params : numpy.ndarray
        The restricted maximum-likelihood estimates of every parameter, in
        the order of the model's ``parameter_names`` (the first is
        ``value``); ``nan`` if the refit failed.
    log_likelihood : float
        The restricted maximum of the log-likelihood.
    statistic : float
        The likelihood-ratio statistic, ``2 * (full - restricted)``.
    df : int
        Its degrees of freedom, 1.
    p_value : float
        Its p-value: the chi-squared(1) tail, halved where ``value`` is on
        the edge of the parameter's range (``boundary``).
    boundary : bool
        Whether ``value`` is on the edge of the parameter's range; the
        statistic is then a 50:50 mixture of chi-squared(0) and
        chi-squared(1) under the hypothesis (Self and Liang, 1987).
    message : str
        Why the test is unavailable (the refit failed); empty otherwise.
    """

    hypothesis: str
    parameter: str
    value: float
    params: np.ndarray
    log_likelihood: float
    statistic: float
    df: int
    p_value: float
    boundary: bool
    message: str = ""

    @property
    def available(self) -> bool:
        """Whether the restricted refit succeeded and the test ran."""
        return not self.message

    def rejected(self, alpha_ci: float = 0.05) -> bool:
        """Whether the hypothesis is rejected at level ``alpha_ci``."""
        return self.available and self.p_value < alpha_ci


@dataclass(frozen=True)
class RepairTestResult:
    """The likelihood-ratio tests of an imperfect-repair model against
    perfect and minimal repair (:meth:`RenewalModel.repair_test`).

    Attributes
    ----------
    kind : str
        The model, e.g. ``"Generalized Renewal"``.
    parameter : str
        The restoration parameter's name, ``"q"`` or ``"rho"``.
    estimate : float
        Its fitted value.
    log_likelihood : float
        The fitted model's log-likelihood.
    perfect : RestrictedRepairFit
        The test against perfect repair (``q = 0``; ``rho = 1``; for ARI
        the maximal repair ``rho = 1``).
    minimal : RestrictedRepairFit or None
        The test against minimal repair (``q = 1``; ``rho = 0``); ``None``
        for the G1 renewal process, which has no minimal repair.
    alpha_ci : float
        The level at which ``conclusion`` rejects a hypothesis.
    conclusion : str
        What the tests say together, in one line.
    """

    kind: str
    parameter: str
    estimate: float
    log_likelihood: float
    perfect: RestrictedRepairFit
    minimal: "RestrictedRepairFit | None"
    alpha_ci: float
    conclusion: str

    def __repr__(self) -> str:
        title = "Repair test (likelihood ratio)"
        lines = [
            title,
            "=" * len(title),
            f"Model               : {self.kind}",
            "Estimate            : {} = {:.4g}".format(
                self.parameter, self.estimate
            ),
            f"Log-likelihood      : {self.log_likelihood:.6g}",
            "Tests               :",
        ]
        rows = []
        tests = [t for t in (self.perfect, self.minimal) if t is not None]
        for test in tests:
            value = f"{test.parameter} = {test.value:g}"
            if not test.available:
                rows.append([test.hypothesis, value, "nan", "nan", "nan", ""])
                continue
            rows.append(
                [
                    test.hypothesis,
                    value,
                    f"{test.log_likelihood:.6g}",
                    f"{test.statistic:.4g}",
                    f"{test.p_value:.4g}",
                    "yes" if test.boundary else "no",
                ]
            )
        table = pd.DataFrame(
            rows,
            columns=[
                "hypothesis",
                "value",
                "log-lik",
                "LR (df 1)",
                "p-value",
                "on edge",
            ],
        )
        lines += [
            "    " + line for line in table.to_string(index=False).split("\n")
        ]
        notes = ["Note: " + t.message for t in tests if not t.available]
        notes.append(
            "Conclusion ({:g}% level): {}".format(
                100 * self.alpha_ci, self.conclusion
            )
        )
        lines += [
            textwrap.fill(note, width=70, subsequent_indent="      ")
            for note in notes
        ]
        return "\n".join(lines)


def _repair_conclusion(
    perfect: RestrictedRepairFit,
    minimal: "RestrictedRepairFit | None",
    estimate: float,
    label: str,
    alpha_ci: float,
) -> str:
    """The one-line conclusion of the repair tests at level ``alpha_ci``
    (see :meth:`RenewalModel.repair_test`)."""
    name = perfect.parameter
    if minimal is None:
        # G1: a renewal process (q = 0) or times between failures that
        # change by the factor 1 + q from one failure to the next.
        if not perfect.available:
            return "not available: " + perfect.message
        if not perfect.rejected(alpha_ci):
            return (
                "consistent with perfect repair (a renewal process); the "
                "G1 process has no minimal repair"
            )
        trend = "deterioration" if estimate < 0 else "improvement"
        return (
            "perfect repair (a renewal process) rejected: each time "
            "between failures is {:.4g} times the one before "
            "({})".format(1.0 + estimate, trend)
        )
    unavailable = [t for t in (perfect, minimal) if not t.available]
    if len(unavailable) == 2:
        return "not available: " + perfect.message
    if unavailable:
        # One test only: say what it says, and that the other is missing.
        (done,) = (t for t in (perfect, minimal) if t.available)
        verdict = "rejected" if done.rejected(alpha_ci) else "not rejected"
        return "{} {} ({} test not available)".format(
            done.hypothesis, verdict, unavailable[0].hypothesis
        )
    perfect_out = perfect.rejected(alpha_ci)
    minimal_out = minimal.rejected(alpha_ci)
    if not perfect_out and not minimal_out:
        return (
            "not determined: the data are consistent with both {} and "
            "minimal repair".format(label)
        )
    if perfect_out and not minimal_out:
        return "consistent with minimal repair; {} repair rejected".format(
            label
        )
    if minimal_out and not perfect_out:
        return "consistent with {} repair; minimal repair rejected".format(
            label
        )
    low, high = sorted((perfect.value, minimal.value))
    if low < estimate < high:
        where = f"between {label} and minimal repair"
    elif (estimate - minimal.value) * (minimal.value - perfect.value) > 0:
        where = "worse than minimal repair"
    else:
        where = "better than new"
    return "both {} and minimal repair rejected: {} = {:.4g} is {}".format(
        label, name, estimate, where
    )


#: Below this cumulative hazard the quantile function is accurate enough to
#: invert it: ``1 - p = exp(-H)`` then carries a relative error of about
#: ``eps * exp(H)``, which is 5e-8 at 20 (an error of 3e-9 in ``H``).
_QF_HAZARD_LIMIT = 20.0

_MACHINE_EPS = float(np.finfo(float).eps)
#: The values at which :meth:`RenewalModel._far_repairs` holds a restoration
#: parameter without an upper end.
_FAR_REPAIRS = (
    *(0.3, 1.0, 3.0, 10.0, 30.0, 1e2, 1e3, 1e4),
    *(1e7, 1e12, 1e20, 1e35, 1e60, 1e100, 1e170, 1e300),
)


def _furthest_along(
    far: list, ends: np.ndarray, ended: bool, at_q: Any
) -> Any:
    """The most of ``ends``, an end at each ``(q, neg_ll, params)`` of
    ``far``; between them, by ``at_q(q, params)``, which searches at a
    ``q``; and beyond the last where they ``ended`` as far out as can be
    calculated."""
    if not np.isfinite(ends).any():
        return np.fmax.reduce(ends)
    j = int(np.nanargmax(ends))
    if j == ends.size - 1:
        if ended and far[j][0] > 1e4 and np.isfinite(ends[j - 1]):
            # (it comes to the limit as 1 / log(q))
            near, last = (1.0 / np.log(far[i][0]) for i in (j - 1, j))
            step = (ends[j] - ends[j - 1]) * last / (near - last)
            return ends[j] + max(0.0, step)
        return ends[j]
    if j == 0 or not np.isfinite(ends[j - 1 : j + 2]).all():
        return ends[j]
    points = list(far[j - 1 : j + 2])
    x = np.log([q for q, *_ in points])
    y = np.array(ends[j - 1 : j + 2])
    for _ in range(6):
        t = _vertex(x, y)
        point, value = at_q(float(np.exp(t)), points[1][2])
        if not np.isfinite(value):
            break
        gain = value - y[1]
        i = 1 if t < x[1] else 2
        x, y = np.insert(x, i, t), np.insert(y, i, value)
        points.insert(i, point)
        top = min(max(int(np.argmax(y)), 1), 2)
        x, y = x[top - 1 : top + 2], y[top - 1 : top + 2]
        points = points[top - 1 : top + 2]
        if abs(gain) < 1e-5 * max(abs(y[1]), 1e-300):
            break
    return np.max(y)


def _vertex(x: np.ndarray, y: np.ndarray) -> float:
    """Where the parabola through three points, the middle one the highest,
    has its top, no nearer to an outer one than a tenth of the way."""
    u, v = x - x[1], y - y[1]
    c = (v[2] / u[2] - v[0] / u[0]) / (u[2] - u[0])
    top = -(v[0] / u[0] - c * u[0]) / (2.0 * c) if c < 0 else 0.0
    if abs(top) < 0.05 * (u[2] - u[0]):
        # (beside the middle one: a step into the wider half instead)
        top = 0.2 * (u[2] if u[2] > -u[0] else u[0])
    return float(x[1] + np.clip(top, 0.9 * u[0], 0.9 * u[2]))


#: A Newton step that moves the point by less than this fraction of itself
#: ends the search: the error left after it is about its square.
_NEWTON_RTOL = 1e-9

#: A Newton step below this fraction may also end the search when the
#: steps so far predict that the error left after it is below the double's
#: rounding (see ``_invert_cumulative_hazard``).
_NEWTON_ASYMPTOTIC = 1e-4

#: Newton steps before a draw is handed to the bracketing solver instead.
_NEWTON_MAXITER = 30


def conditional_gaps(
    lifetime: Any, v: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """
    Draw the time to the next failure of items whose virtual ages are
    ``v``, from the uniforms ``u``, for a virtual-age renewal model with
    the lifetime distribution ``lifetime``.

    The residual life ``X`` from age ``v`` has ``P(X > x) = S(v + x) /
    S(v)``, so ``H(v + X) = H(v) - log(u)``: the draw adds an Exp(1) amount
    to the cumulative hazard ``H`` and inverts it. Working with ``H``
    rather than the survival function keeps this exact at long horizons.
    The old draw, ``qf(1 - u * sf(v)) - v``, lost all precision once
    ``sf(v)`` fell below about 1e-16 (an expected count of about 37), so
    the next age came back as ``v`` itself and the simulated MCF went flat.
    ``H`` itself loses a gap that is short beside a large age, and there the
    hazard rate is integrated over the gap instead (``_aged.AgedHazard``).

    ``H`` is inverted with the quantile function while that is accurate
    and by Newton's method on ``H`` beyond it. A mixture's quantile
    function is itself a root search on its failure function, which loses
    about ``eps * exp(H)`` of the age, so a mixture's draws all take
    Newton's steps on ``H``, from a lower bound found from its components.

    Parameters
    ----------
    lifetime : model
        The lifetime distribution: a fitted or built univariate model
        (``Weibull.from_params(...)``, a ``MixtureModel``, ...), with its
        cumulative hazard ``Hf``.
    v : numpy.ndarray
        The items' virtual ages.
    u : numpy.ndarray
        Uniforms on (0, 1), one per item: ``u`` is the chance of surviving
        the gap drawn, so a smaller ``u`` gives a longer one.

    Returns
    -------
    numpy.ndarray
        The time from each virtual age to the next failure: a scalar for a
        scalar age and a scalar ``u``. From an age past the largest number
        (``inf``) it is 0 where the hazard rises with the age, and drawn at
        the rate the hazard tends to where it does not. It is ``nan`` where
        the hazard at an age cannot be calculated.

    Examples
    --------
    The median residual life of a Weibull at ages 0 and 5:

    >>> import numpy as np
    >>> from surpyval import Weibull
    >>> from surpyval.recurrent import conditional_gaps
    >>> life = Weibull.from_params([10.0, 2.0])
    >>> v, u = np.array([0.0, 5.0]), np.array([0.5, 0.5])
    >>> conditional_gaps(life, v, u).round(3)
    array([8.326, 4.712])
    """
    with np.errstate(divide="ignore"):
        energy = -np.log(np.asarray(u, dtype=float))
    return conditional_gaps_from_energy(lifetime, v, energy)


def conditional_gaps_from_energy(
    lifetime: Any, v: np.ndarray, energy: np.ndarray
) -> np.ndarray:
    """
    :func:`conditional_gaps` with the Exp(1) amount ``energy`` (``-log
    u``) given in place of ``u``: the residual life ``x`` from age ``v``
    with ``H(v + x) - H(v) = energy``. A quantile ``p`` of the residual
    life is ``energy = -log1p(-p)``, exact for a small ``p`` where
    ``-log(1 - p)`` is not.
    """
    v = np.asarray(v, dtype=float)
    energy = np.asarray(energy, dtype=float)
    if v.ndim == 0 and energy.ndim == 0:
        # A scalar age and draw give a scalar gap; the steps below index
        # arrays, so they work on one-element ones.
        return conditional_gaps_from_energy(lifetime, v[None], energy[None])[0]
    if v.size == 1 and energy.size == 1 and _is_mixture(lifetime):
        # One draw of a mixture (what the simulations ask for): the same
        # steps on floats, without numpy's per-call cost on one value.
        gap = _mixture_gap_one(lifetime, _first(v), _first(energy))
        if gap is not None and gap >= AGED_GAP * _first(v):
            return np.full(np.broadcast(v, energy).shape, gap)
    hazard, quantile, both = _lifetime_functions(lifetime)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        H_v = np.broadcast_to(hazard(v), v.shape)
        target = H_v + energy
    aged_gap, aged = AgedHazard(lifetime, hazard, both).gaps(v, energy, H_v)
    if aged.all():
        return aged_gap
    # No survival past age v (the end of a bounded support): the item
    # fails at once.
    at_once = ~aged & np.isinf(H_v) & (H_v > 0)
    # u == 0: an infinitely late event (and none is known where H is not).
    never = ~aged & ~at_once & ~np.isfinite(target)
    mixture = both is not None and _is_mixture(lifetime)
    rest = ~aged & ~at_once & ~never
    easy = rest & (target <= _QF_HAZARD_LIMIT)
    if mixture:
        easy[...] = False
    hard = rest & ~easy
    x = np.array(v, dtype=float)
    if easy.any():
        x[easy] = quantile(-np.expm1(-target[easy]))
    if hard.any():
        start = (
            _mixture_start(lifetime, v[hard], target[hard])
            if mixture
            else None
        )
        x[hard] = _invert_cumulative_hazard(
            hazard,
            v[hard],
            target[hard],
            both=both,
            H_v=H_v[hard],
            start=start,
        )
    with np.errstate(invalid="ignore"):
        gap = np.maximum(x - v, 0.0)
    gap[at_once] = 0.0
    gap[never] = np.where(np.isnan(H_v[never]), np.nan, np.inf)
    gap[aged] = aged_gap[aged]
    return gap


def _is_mixture(lifetime: Any) -> bool:
    """Whether ``lifetime`` is a continuous mixture whose components
    bound its cumulative hazard (see ``_mixture_start``)."""
    return (
        callable(getattr(lifetime, "_hazard_and_rate", None))
        and getattr(lifetime, "params", None) is not None
        and getattr(lifetime, "w", None) is not None
        and not getattr(getattr(lifetime, "dist", None), "discrete", False)
    )


def _mixture_start(
    lifetime: Any, v: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """A point at or below each root of ``H(x) = target`` (``x >= v``)
    for a mixture with weights ``w_i`` and components' cumulative hazards
    ``H_i``, from which Newton's method starts.

    The mixture's survival ``S = sum_i w_i S_i`` is at least its smallest
    component's survival, and at least each ``w_i S_i``; so ``H`` is
    below the target wherever every ``H_i`` is (before the smallest of
    the components' roots ``H_i(t) = target``) and wherever some ``H_i``
    is below ``target + log w_i``. The larger of the two bounds is close
    to the root at both ends: in the body, where the components' roots
    are close, and in the tail, where the longest-lived component's
    survivors are nearly all that is left. The components' roots come
    from their quantile functions, which are only a little out where
    ``exp(-target)`` is small; the solver checks the point's side
    rather than trusting it, and a component whose quantile is not
    finite gives no bound."""
    dist = lifetime.dist
    params = np.asarray(lifetime.params, dtype=float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_w = np.log(np.asarray(lifetime.w, dtype=float))

        lowest = np.full(target.shape, np.inf)
        bound = np.full(target.shape, -np.inf)
        for i, row in enumerate(params):
            # Both of the component's roots from one call of its qf.
            level = np.stack([target, target + log_w[i]])
            t = np.broadcast_to(
                np.asarray(
                    dist.qf(-np.expm1(-np.maximum(level, 0.0)), *row),
                    dtype=float,
                ),
                level.shape,
            )
            t = np.where(np.isfinite(t) & (level > 0), t, -np.inf)
            lowest = np.minimum(lowest, t[0])
            bound = np.maximum(bound, t[1])
        bound = np.maximum(bound, lowest)
    return np.where(np.isfinite(bound) & (bound > v), bound, v)


class _MixtureOne:
    """A continuous mixture's cumulative hazard, hazard rate and Newton
    start (``MixtureModel._component_hazards``, ``_hazard_and_rate`` and
    :func:`_mixture_start`) at one point, on floats: the same formulas,
    one component's ``Hf``, ``hf`` and ``qf`` called on a float each.
    Anything off the ordinary path (no survivors left, a component's
    value undefined, a float that overflows) raises ``_Fallback`` for the
    caller to take the array path instead."""

    def __init__(self, lifetime: Any) -> None:
        dist = lifetime.dist
        if not all(
            callable(getattr(dist, name, None)) for name in ("Hf", "hf", "qf")
        ):
            raise _Fallback
        self.dist = dist
        self.rows = [
            tuple(float(p) for p in row)
            for row in np.asarray(lifetime.params, dtype=float)
        ]
        self.w = [float(w) for w in np.ravel(lifetime.w)]
        self.log_w = [math.log(w) if w > 0 else -math.inf for w in self.w]

    def _each(self, name: str, x: float) -> list[float]:
        fn = getattr(self.dist, name)
        with np.errstate(all="ignore"):
            out = [float(fn(x, *row)) for row in self.rows]
        if any(math.isnan(value) for value in out):
            raise _Fallback
        return out

    def H(self, x: float) -> float:
        return self._combined(self._each("Hf", x))

    def _combined(self, H_i: list[float]) -> float:
        # The mixture's H from its components'.
        F = 0.0
        for w, H in zip(self.w, H_i):
            F += w * -math.expm1(-H)
        if F < 0.5:
            return -math.log1p(-F)
        terms = [lw - H for lw, H in zip(self.log_w, H_i)]
        top = max(terms)
        if not math.isfinite(top):
            raise _Fallback  # no survivors left
        total = 0.0
        for term in terms:
            total += math.exp(term - top)
        return -(top + math.log(total))

    def both(self, x: float) -> "tuple[float, float]":
        H_i = self._each("Hf", x)
        H = self._combined(H_i)
        h_i = self._each("hf", x)
        h = 0.0
        for w, Hc, hc in zip(self.w, H_i, h_i):
            share = w * math.exp(H - Hc)
            if share > 0:
                h += share * hc
        return H, h

    def start(self, v: float, target: float) -> float:
        lowest, bound = math.inf, -math.inf
        for lw, row in zip(self.log_w, self.rows):
            for k, level in enumerate((target, target + lw)):
                t = -math.inf  # no bound from this root
                if level > 0:
                    with np.errstate(all="ignore"):
                        t = float(self.dist.qf(-math.expm1(-level), *row))
                    if not math.isfinite(t):
                        t = -math.inf
                if k == 0:
                    lowest = min(lowest, t)
                else:
                    bound = max(bound, t)
        bound = max(bound, lowest)
        return bound if math.isfinite(bound) and bound > v else v


class _Fallback(Exception):
    """A one-draw float path that hands the draw to the array path."""


def _mixture_gap_one(lifetime: Any, v: float, energy: float) -> "float | None":
    """:func:`conditional_gaps_from_energy` for one draw of a continuous
    mixture, on floats (see :class:`_MixtureOne`); ``None`` where the
    array path is to take it."""
    try:
        one = _MixtureOne(lifetime)
        H_v = one.H(v)
        target = H_v + energy
        if not math.isfinite(target):
            return math.inf
        root = _newton_one(
            lambda x, H=None: one.both(x),
            v,
            target,
            None,
            one.start(v, target),
            floats=True,
        )
    except (_Fallback, ArithmeticError, ValueError):
        return None
    if root is None:
        return None
    return max(root - v, 0.0)


def _lifetime_functions(
    lifetime: Any,
) -> "tuple[Callable, Callable, Callable | None]":
    """``H``, the quantile function and ``both``, on arrays, for
    ``lifetime``: ``both(x)`` gives ``(H(x), h(x))``, the cumulative
    hazard and the hazard rate, for Newton's method (``both(x, H)`` skips
    finding an ``H`` already known, where that saves a call). The rate is
    the model's (or distribution's) ``hf``; ``exp(log f + H)`` from the
    density where there is no ``hf`` (from ``log_df`` where there is one);
    and, for a mixture, both come from one pass over the components.
    ``both`` is ``None`` where there is no hazard rate to use (a discrete
    or a non-parametric lifetime: the latter's ``hf`` is the jumps of a
    step function), and ``H`` is then inverted by bracketing.

    For a plain ``Parametric`` (no offset, cure fraction, zero-inflation
    or hazard ratio -- what the renewal fitters build) the distribution's
    own functions are called directly, skipping the model methods'
    argument handling. Any other lifetime is asked for its own: the
    distribution's alone gave a model built with ``hr`` the gaps of the
    model without it (#1904), and a Bayesian fit those at its posterior
    medians, not of its predictive distribution (#1911)."""
    if isinstance(lifetime, Parametric) and lifetime._plain():
        dist = lifetime.dist
        params = [float(p) for p in lifetime.params]
        lower = dist.support[0]

        def hazard(x: np.ndarray) -> np.ndarray:
            x = np.asarray(x, dtype=float)
            below = x < lower
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                h = dist.Hf(np.where(below, lower, x), *params)
            return np.where(below, 0.0, np.asarray(h, dtype=float))

        def quantile(p: np.ndarray) -> np.ndarray:
            return np.asarray(dist.qf(p, *params), dtype=float)

        def dist_rate(x: np.ndarray, H: np.ndarray) -> np.ndarray:
            x = np.asarray(x, dtype=float)
            below = x < lower
            inside = np.where(below, lower, x)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                if callable(getattr(dist, "hf", None)):
                    h = np.asarray(dist.hf(inside, *params), dtype=float)
                else:
                    h = np.exp(_log_density(dist, inside, *params) + H)
            return np.where(below, 0.0, h)

        def dist_both(
            x: np.ndarray, H: "np.ndarray | None" = None
        ) -> "tuple[np.ndarray, np.ndarray]":
            if H is None:
                H = hazard(x)
            return H, dist_rate(x, H)

        has_rate = callable(getattr(dist, "hf", None)) or callable(
            getattr(dist, "df", None)
        )
        if getattr(dist, "discrete", False) or not has_rate:
            return hazard, quantile, None
        return hazard, quantile, dist_both

    def model_hazard(x: np.ndarray) -> np.ndarray:
        return np.asarray(lifetime.Hf(x), dtype=float)

    def model_quantile(p: np.ndarray) -> np.ndarray:
        return np.asarray(lifetime.qf(p), dtype=float)

    dist = getattr(lifetime, "dist", None)
    if dist is None or getattr(dist, "discrete", False):
        return model_hazard, model_quantile, None
    # A mixture gives both from one pass over its components (``None``
    # where it cannot).
    joint = getattr(lifetime, "_hazard_and_rate", None)
    if callable(joint):

        def mixture_both(
            x: np.ndarray, H: "np.ndarray | None" = None
        ) -> "tuple[np.ndarray, np.ndarray]":
            # ``H`` is not needed: the pass finds it anyway.
            x = np.asarray(x, dtype=float)
            out = joint(x)
            if out is None:
                H = model_hazard(x)
                return H, np.asarray(lifetime.hf(x), dtype=float)
            return out

        return model_hazard, model_quantile, mixture_both
    if callable(getattr(lifetime, "hf", None)):

        def model_both(
            x: np.ndarray, H: "np.ndarray | None" = None
        ) -> "tuple[np.ndarray, np.ndarray]":
            if H is None:
                H = model_hazard(x)
            return H, np.asarray(lifetime.hf(x), dtype=float)

        return model_hazard, model_quantile, model_both
    if callable(getattr(lifetime, "df", None)):

        def density_both(
            x: np.ndarray, H: "np.ndarray | None" = None
        ) -> "tuple[np.ndarray, np.ndarray]":
            if H is None:
                H = model_hazard(x)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                return H, np.exp(_log_density(lifetime, x) + H)

        return model_hazard, model_quantile, density_both
    return model_hazard, model_quantile, None


def hazard_gained(lifetime: Any, v: Any, x: Any) -> np.ndarray:
    """``H(v + x) - H(v)`` for ``lifetime``: the hazard used up over the
    time ``x`` from the virtual age ``v``, for ages of any size."""
    hazard, _, both = _lifetime_functions(lifetime)
    return AgedHazard(lifetime, hazard, both).gained(v, x)


def _log_density(source: Any, x: np.ndarray, *params: float) -> np.ndarray:
    """``log f(x)``: ``source.log_df`` where it has one (finite where the
    density underflows), else the log of ``source.df``."""
    if callable(getattr(source, "log_df", None)):
        return np.asarray(source.log_df(x, *params), dtype=float)
    return np.log(np.asarray(source.df(x, *params), dtype=float))


def _newton_point(
    x: np.ndarray, H: np.ndarray, h: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """One Newton step towards ``H(x) = target`` from ``x``, where ``H``
    and its derivative ``h`` are known. Where ``x``, ``H`` and ``h`` are
    all positive the step is taken on ``log H`` against ``log x``, which is
    a straight line for a Weibull (one step is exact) and nearly so in the
    upper tail of most lifetimes; elsewhere on ``H`` against ``x``. NaN
    where neither step is defined (a zero hazard rate)."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        logs = (x > 0) & (H > 0) & (h > 0)
        log_step = np.log(target / H) * H / (x * h)
        out = np.where(logs, x * np.exp(log_step), x + (target - H) / h)
    return np.where(np.isfinite(out), out, np.nan)


def _invert_cumulative_hazard(
    hazard: Callable,
    v: np.ndarray,
    target: np.ndarray,
    both: "Callable | None" = None,
    H_v: "np.ndarray | None" = None,
    start: "np.ndarray | None" = None,
) -> np.ndarray:
    """Solve ``H(x_k) = target_k`` for ``x_k > v_k`` (where ``H(v_k) <
    target_k``), for every ``k`` at once.

    With ``both`` (``x -> (H(x), h(x))``, see ``_lifetime_functions``) this
    takes Newton steps from ``v`` (see ``_newton_point``), each kept
    inside a bracket ``lo < x < hi`` that every evaluation narrows: a step
    that would leave it bisects it instead (or, while no point above the
    root has been found, doubles the distance from ``v``). A draw is done

    - when a step moves it by less than ``_NEWTON_RTOL`` of itself (the
      error left is about that squared);
    - when a step below ``_NEWTON_ASYMPTOTIC`` follows another Newton step
      and the two predict an error after it below the double's rounding:
      Newton's error squares at each step, ``e' = K e^2``, and ``K`` is
      estimated as ``step / previous step^2``, so the error after a step
      ``s`` is about ``s^3 / previous^2``;
    - or when its bracket has closed to rounding.

    Two or three evaluations of ``both`` after the one at ``v`` usually
    do (``H_v``, the cumulative hazard at ``v`` if known, saves finding it
    again). A draw that meets an undefined or infinite ``H`` (past a
    bounded support), or has not converged in ``_NEWTON_MAXITER`` steps,
    is solved by bracketing instead (``_bracket_and_solve``), as is every
    draw where ``both`` is ``None``. One draw at a time (what the
    simulations ask for) runs the same steps on Python floats
    (``_newton_one``), without the array bookkeeping.

    ``start`` (``>= v``), where given, is where the steps begin in place
    of ``v`` (``H_v`` is then not used); which side of the root it lies on
    is found from ``H`` there, not assumed.
    """
    v = np.asarray(v, dtype=float)
    target = np.asarray(target, dtype=float)
    if both is None:
        return _bracket_and_solve(hazard, v, target)
    if start is not None:
        start = np.broadcast_to(np.asarray(start, dtype=float), v.shape)
        H_v = None
    if H_v is not None:
        H_v = np.broadcast_to(np.asarray(H_v, dtype=float), v.shape)
    if v.size == 1:
        root = _newton_one(
            both,
            float(v.reshape(-1)[0]),
            float(target.reshape(-1)[0]),
            None if H_v is None else float(H_v.reshape(-1)[0]),
            None if start is None else float(start.reshape(-1)[0]),
        )
        if root is not None:
            return np.full(v.shape, root)
        return _bracket_and_solve(hazard, v, target)
    n = v.size
    out = np.full(n, np.nan)
    lo = np.array(v, dtype=float)
    hi = np.full(n, np.inf)
    first = np.maximum(np.abs(v), 1.0)
    # The relative size of the last Newton step (inf after any other).
    previous = np.full(n, np.inf)
    x = np.array(v if start is None else start, dtype=float)
    # Without a start the first point is v, below the root by
    # construction; a start's side is found from H there.
    assume_below = start is None
    active = np.arange(n)
    give_up = np.zeros(n, dtype=bool)
    for k in range(_NEWTON_MAXITER + 1):
        if not active.size:
            break
        a = active
        xa = x[a]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            H, h = both(xa, None if k or H_v is None else H_v[a])
            H = np.broadcast_to(np.asarray(H, dtype=float), xa.shape)
            h = np.broadcast_to(np.asarray(h, dtype=float), xa.shape)
        g = H - target[a]
        # At v itself H is below the target by construction (rounding
        # aside); past a bounded support H is inf or nan.
        bad = ~np.isfinite(H)
        exact = (g == 0) & (k > 0)
        below = (g < 0) | ((k == 0) & assume_below)
        lo[a] = np.where(below & ~bad, xa, lo[a])
        hi[a] = np.where(~below & ~bad, xa, hi[a])
        lo_a, hi_a = lo[a], hi[a]
        step = _newton_point(xa, H, h, target[a])
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            size = np.abs(step - xa) / np.abs(xa)
            # No estimate of K without an earlier Newton step.
            predicted = np.where(
                np.isfinite(previous[a]), size**3 / previous[a] ** 2, np.inf
            )
        inside = np.isfinite(step) & (step > lo_a) & (step < hi_a)
        # Outside the bracket: bisect it, or reach further out while
        # nothing above the root has been found.
        with np.errstate(over="ignore"):
            fallback = np.where(
                np.isfinite(hi_a),
                lo_a + 0.5 * (hi_a - lo_a),
                v[a] + 2.0 * np.maximum(lo_a - v[a], first[a]),
            )
        tiny = np.isfinite(step) & (size <= _NEWTON_RTOL)
        settled = (
            inside & (size <= _NEWTON_ASYMPTOTIC) & (predicted <= _MACHINE_EPS)
        )
        closed = np.isfinite(hi_a) & (
            hi_a - lo_a
            <= 4 * _MACHINE_EPS * np.maximum(np.abs(lo_a), np.abs(hi_a))
        )
        # A step this small is done even if rounding puts it just outside
        # the bracket: the point itself is then the answer.
        out[a] = np.where(
            exact | (tiny & ~inside),
            xa,
            np.where(tiny | settled, step, lo_a + 0.5 * (hi_a - lo_a)),
        )
        previous[a] = np.where(inside, size, np.inf)
        give_up[a] = bad
        x[a] = np.where(inside, step, fallback)
        active = a[~(exact | tiny | settled | closed | bad)]
    give_up[active] = True
    if give_up.any():
        out[give_up] = _bracket_and_solve(hazard, v[give_up], target[give_up])
    return out


def _first(values: Any) -> float:
    """The one value of a one-element result, as a float."""
    return float(np.asarray(values, dtype=float).reshape(-1)[0])


def _newton_point_one(x: float, H: float, h: float, target: float) -> float:
    """``_newton_point`` for one draw, on floats (NaN where no step)."""
    try:
        if x > 0 and H > 0 and h > 0:
            out = x * math.exp(math.log(target / H) * H / (x * h))
        else:
            out = x + (target - H) / h
    except (ArithmeticError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def _newton_one(
    both: Callable,
    v: float,
    target: float,
    H_v: "float | None",
    start: "float | None" = None,
    floats: bool = False,
) -> "float | None":
    """``_invert_cumulative_hazard``'s Newton steps for one draw, on
    floats, with the same rules; ``None`` where it hands the draw to
    bracketing (an undefined or infinite ``H``, or no convergence).
    ``floats``: ``both`` takes and gives floats, not one-element
    arrays."""
    lo, hi = v, math.inf
    first = max(abs(v), 1.0)
    previous = math.inf
    x = v if start is None else start
    assume_below = start is None
    for k in range(_NEWTON_MAXITER + 1):
        if floats:
            H, h = both(x)
        else:
            point = np.array([x])
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                if k == 0 and H_v is not None:
                    H_arr, h_arr = both(point, np.array([H_v]))
                else:
                    H_arr, h_arr = both(point)
            H, h = _first(H_arr), _first(h_arr)
        if not math.isfinite(H):
            return None
        g = H - target
        if g == 0 and k > 0:
            return x
        if g < 0 or (k == 0 and assume_below):
            lo = x
        else:
            hi = x
        step = _newton_point_one(x, H, h, target)
        size = abs(step - x) / abs(x) if x != 0 else math.inf
        inside = lo < step < hi
        if size <= _NEWTON_RTOL:
            return step if inside else x
        if (
            inside
            and size <= _NEWTON_ASYMPTOTIC
            and math.isfinite(previous)
            and size**3 / previous**2 <= _MACHINE_EPS
        ):
            return step
        if math.isfinite(hi) and hi - lo <= 4 * _MACHINE_EPS * max(
            abs(lo), abs(hi)
        ):
            return lo + 0.5 * (hi - lo)
        previous = size if inside else math.inf
        if inside:
            x = step
        elif math.isfinite(hi):
            x = lo + 0.5 * (hi - lo)
        else:
            x = v + 2.0 * max(lo - v, first)
    return None


def _bracket_and_solve(
    hazard: Callable, v: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """``_invert_cumulative_hazard`` without a hazard rate: bracket each
    root by doubling a step out from ``v``, then ``solve_bracketed``."""

    def g(x: np.ndarray, sel: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return hazard(x) - target[sel]

    n = v.size
    everything = np.arange(n)
    lo = np.array(v, dtype=float)
    step = np.maximum(np.abs(lo), 1.0)
    with np.errstate(over="ignore"):
        hi = lo + step
    growing = everything
    for _ in range(2000):
        if not growing.size:
            break
        growing = growing[g(hi[growing], growing) < 0]
        # Still below the target at infinity: it is never reached.
        growing = growing[np.isfinite(hi[growing])]
        lo[growing] = hi[growing]
        with np.errstate(over="ignore"):
            step[growing] *= 2.0
            hi[growing] = lo[growing] + step[growing]
    # Where the doubling went past the largest float, the root is below
    # that float or past it: H there tells which (at infinity H is inf).
    hi = np.minimum(hi, np.finfo(float).max)
    # Past a bounded support H can be inf or nan; bisect until hi is a
    # finite point at or above the target so the root is bracketed.
    g_hi = g(hi, everything)
    for _ in range(200):
        bad = np.flatnonzero(~np.isfinite(g_hi))
        if not bad.size:
            break
        mid = 0.5 * lo[bad] + 0.5 * hi[bad]
        up = g(mid, bad) < 0
        lo[bad[up]] = mid[up]
        hi[bad[~up]] = mid[~up]
        g_hi[bad] = g(hi[bad], bad)
    # H jumps to infinity at the end of the support: fail there.
    out = np.where(np.isfinite(g_hi), hi, lo)
    # H never reaches the target (it levels off below it, as with a
    # limited-failure population, or reaches it past the largest float):
    # the event never comes.
    short = np.isfinite(g_hi) & (g_hi < 0)
    out[short] = np.inf
    rest = np.flatnonzero(np.isfinite(g_hi) & (g_hi > 0))
    if rest.size:
        out[rest] = solve_bracketed(
            lambda x, sel: g(x, rest[sel]),
            lo[rest],
            hi[rest],
            g(lo[rest], rest),
            g_hi[rest],
            xtol=4 * _MACHINE_EPS * 1e-300,
        )
    return out


def event_positions(item: np.ndarray) -> np.ndarray:
    """
    The position of each row within its own item: 0 for an item's first row,
    1 for its second, and so on, in the order the rows appear.

    The imperfect-repair likelihoods need it to evaluate their per-item
    recursions for all the items at once, one event position at a time,
    rather than one item and one event at a time.
    """
    item = np.asarray(item)
    if item.size == 0:
        return np.zeros(0, dtype=int)
    order = np.argsort(item, kind="stable")
    ordered = item[order]
    new_item = np.empty(item.size, dtype=bool)
    new_item[0] = True
    new_item[1:] = ordered[1:] != ordered[:-1]
    first = np.flatnonzero(new_item)
    counts = np.diff(np.append(first, item.size))
    position = np.empty(item.size, dtype=int)
    position[order] = np.arange(item.size) - np.repeat(first, counts)
    return position


def rows_by_position(position: np.ndarray) -> "list[np.ndarray]":
    """
    The row indices at each event position (see ``event_positions``):
    element ``k`` holds, in row order, the rows that are the ``k``-th of
    their item. With the rows grouped by item, ``rows - 1`` are then the
    same items' rows at position ``k - 1``.
    """
    position = np.asarray(position, dtype=int)
    if position.size == 0:
        return []
    order = np.argsort(position, kind="stable")
    counts = np.bincount(position)
    return np.split(order, np.cumsum(counts)[:-1])


def discount_weight_derivatives(
    rho: float, count: int, order: int
) -> np.ndarray:
    """The ``order``-th derivative in ``rho`` of the weights ``rho * (1 -
    rho)**j``, ``j = 0 .. count - 1``, that the ARA and ARI models put on
    the ``j``-th most recent term of their memory (#710). By Leibniz's
    rule it is ``rho D^n + n D^(n-1)``, with ``D^k`` the ``k``-th
    derivative of ``(1 - rho)**j``: ``(-1)**k j! / (j - k)! (1 -
    rho)**(j - k)``, and 0 for ``k > j``."""
    j = np.arange(count, dtype=float)

    def power_derivative(k: int) -> np.ndarray:
        if k < 0:
            return np.zeros(count)
        falling = np.ones(count)
        for t in range(k):
            falling = falling * (j - t)
        with np.errstate(divide="ignore", invalid="ignore"):
            power = (1.0 - rho) ** np.maximum(j - k, 0.0)
        return np.where(j >= k, (-1.0) ** k * falling * power, 0.0)

    return rho * power_derivative(order) + order * power_derivative(order - 1)


class DiscountedMemory:
    """
    For sequences simulated together, the discounted sum
    ``sum_{j < min(m, k)} (1 - rho)^j h_{k - j}`` of the values ``h_1 ..
    h_k`` recorded so far, newest first: the memory term of the ARA (with
    the arrival times) and ARI (with the intensities at the failures)
    models.

    ``record`` is called once per simulation round with the sequences still
    running, so every sequence it covers has the same number of values. With
    infinite memory the sum is carried forward, ``S_k = h_k + (1 - rho)
    S_{k-1}``; with memory ``m`` the last ``m`` rounds are kept and summed.
    """

    def __init__(self, n: int, rho: float, m: "int | float") -> None:
        self.n = n
        self.decay = 1.0 - rho
        self.infinite = bool(np.isinf(m))
        self.m = 0 if self.infinite else int(m)
        self.rounds = 0
        self.total = np.zeros(n)
        self.recent: list = []

    @classmethod
    def from_history(
        cls, histories: "list[np.ndarray]", rho: float, m: "int | float"
    ) -> "DiscountedMemory":
        """The memory of sequences that have each recorded their own
        values already, ``histories[k]`` oldest first (of any lengths):
        for sequences continued from units' current states."""
        memory = cls(len(histories), rho, m)
        if memory.infinite:
            for k, values in enumerate(histories):
                total = 0.0
                for value in np.asarray(values, dtype=float):
                    total = value + memory.decay * total
                memory.total[k] = total
            return memory
        depth = min(memory.m, max((len(h) for h in histories), default=0))
        # The last ``depth`` values of each, aligned at the newest; a
        # sequence with fewer has zeros (no term) before them.
        rows = np.zeros((depth, memory.n))
        for k, values in enumerate(histories):
            start = max(len(values) - depth, 0)
            recent = np.asarray(values, dtype=float)[start:]
            if depth and recent.size:
                rows[depth - recent.size :, k] = recent
        memory.recent = list(rows)
        return memory

    def value(self, idx: np.ndarray) -> np.ndarray:
        if self.infinite:
            return self.total[idx]
        out = np.zeros(idx.size)
        for j, row in enumerate(reversed(self.recent)):
            out += self.decay**j * row[idx]
        return out

    def record(self, idx: np.ndarray, values: np.ndarray) -> None:
        self.rounds += 1
        if self.infinite:
            self.total[idx] = values + self.decay * self.total[idx]
            return
        row = np.full(self.n, np.nan)
        row[idx] = values
        self.recent.append(row)
        if len(self.recent) > self.m:
            self.recent.pop(0)


@dataclass
class UnitStates:
    """Units' current states under a fitted renewal model: what the
    prediction of each unit's next failures starts from
    (:meth:`RenewalModel.unit_states` gives them as a table).

    Every array has one entry per unit, and times are on the model's clock
    (from new, or from entry for an item with delayed entry).
    """

    #: The units' labels (the fitted data's items), or ``None`` for units
    #: given by their ages.
    units: "list | None"
    #: Each unit's failure times so far, oldest first.
    failures: "list[np.ndarray]"
    #: The time now: the end of each unit's history.
    now: np.ndarray
    #: The time since the unit's last failure (or since new / entry).
    since_failure: np.ndarray
    #: The unit's virtual age just after its last repair (0 for G1 and
    #: ARI, which have none).
    after_repair: np.ndarray
    #: The age the lifetime distribution sees now: the virtual age now
    #: (GRP, ARA), the time since the last failure divided by
    #: ``(1 + q) ** j`` (G1), ``nan`` for ARI.
    age: np.ndarray
    #: The factor the next gap is scaled by: ``(1 + q) ** j`` for G1, 1
    #: otherwise.
    scale: np.ndarray
    #: The intensity reduction in force (ARI), 0 otherwise.
    reduction: np.ndarray
    #: The factor each unit's covariates multiply its intensity by
    #: (``exp(beta'Z)``), or ``None`` for a model without covariates.
    intensity_ratio: "np.ndarray | None" = None

    @property
    def failure_count(self) -> np.ndarray:
        """The number of failures of each unit so far."""
        return np.array([f.size for f in self.failures], dtype=int)

    def take(self, rows: np.ndarray) -> "UnitStates":
        """The states of the units ``rows`` (repeats allowed)."""
        rows = np.asarray(rows, dtype=int)
        return UnitStates(
            units=None,
            failures=[self.failures[r] for r in rows],
            now=self.now[rows],
            since_failure=self.since_failure[rows],
            after_repair=self.after_repair[rows],
            age=self.age[rows],
            scale=self.scale[rows],
            reduction=self.reduction[rows],
            intensity_ratio=(
                None
                if self.intensity_ratio is None
                else self.intensity_ratio[rows]
            ),
        )


#: The change of a log-likelihood, for its size, that is its round-off
#: (``RenewalModel._neg_ll_slopes``)
_LEVEL = 1e-12


@names_its_missing_bounds
class RenewalModel(
    ParameterBoundsMixin,
    DiagnoseMixin,
    SerialisableMixin,
    EventCountsMixin,
    LikelihoodInferenceMixin,
):
    """
    A fitted renewal / imperfect-repair recurrence model.

    This is the model object returned by the renewal-family fitters
    (``GeneralizedRenewal``, ``GeneralizedOneRenewal``, ``ARA``, ``ARI``), in
    the same way that the intensity fitters (``CrowAMSAA``, ``Duane``, ...)
    return a ``ParametricRecurrenceModel``. It holds the fitted underlying
    lifetime distribution and the restoration parameter, and provides the
    expected number of events (``mcf``, ``plot``), the simulations
    (``count_terminated_simulation``, ``time_terminated_simulation``) and the
    likelihood inference (``log_likelihood``, ``aic``, ``bic``,
    ``standard_errors``) via the shared mixins.

    These processes have no closed-form intensity. The mean cumulative
    function is calculated numerically.

    Parameters
    ----------
    model : Parametric
        The fitted underlying lifetime distribution.
    restoration : float
        The fitted restoration / repair parameter (``q`` for the generalized
        and G1 renewal processes, ``rho`` for ARA and ARI).
    restoration_name : str
        The attribute/label name of the restoration parameter (e.g. ``"q"`` or
        ``"rho"``); it is also exposed as an attribute of that name.
    restoration_label : str
        Human-readable label used in ``__repr__`` (e.g. ``"Restoration
        Factor"`` or ``"Repair Efficiency"``).
    kind : str
        Display name of the process (e.g. ``"Generalized Renewal"``).
    sampler_factory : callable
        ``sampler_factory(model, n) -> step`` returning the simulation
        sampler for ``n`` sequences simulated together: ``step(idx, u)``
        draws the next interarrival times of the sequences ``idx`` from the
        uniforms ``u`` (see
        :func:`surpyval.recurrent.simulation.simulate_sequences`).
    restoration_bounds : tuple, optional
        Natural-space ``(lower, upper)`` bounds of the restoration parameter
        (e.g. ``(0, 1)`` for ARA/ARI's ``rho``), used by ``param_cb`` to pick
        a transform that keeps its confidence bounds inside the support.

    Notes
    -----
    ``params`` is every parameter of the model in one vector, in the order
    of ``parameter_names``: the restoration parameter (``q`` or ``rho``)
    first, then the lifetime distribution's parameters (for ARI, the
    baseline intensity's) -- the order of :meth:`covariance`,
    :meth:`standard_errors` and ``param_cb`` too. The restoration parameter is
    also ``restoration`` (and ``q`` or ``rho``), and the distribution's
    parameters ``model.params``.

    Examples
    --------
    ``ARA.fit`` returns one. Two systems, repaired at each failure and
    observed to time 60:

    >>> import numpy as np
    >>> from surpyval.recurrent import ARA
    >>> x = np.array([3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60])
    >>> i = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    >>> c = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    >>> model = ARA.fit(x, i, c=c, m=2)

    The repair efficiency ``rho`` is 1 (as good as new), and the Weibull
    is that of the times between failures:

    >>> round(float(model.rho), 3)
    1.0
    >>> model.model.params.round(3)
    array([13.779,  1.917])
    >>> model.parameter_names
    ['rho', 'alpha', 'beta']
    >>> model.params.round(3)
    array([ 1.   , 13.779,  1.917])

    The expected number of failures per system by times 20 and 60, by
    simulation:

    >>> model.mcf(np.array([20.0, 60.0]), items=1000, random_state=0).round(3)
    array([1.296, 4.56 ])
    """

    #: The fitted histories as a SurpyvalData with units i
    #: (``_event_data`` keeps what the fits work on).
    data = RecurrentData()

    # What the fit made of the data it was given (from a SurpyvalData:
    # how the terminal flags a were read), shown by the repr; empty
    # for a fit from arrays.
    notes: tuple = ()

    # Set by the GeneralizedRenewal fitter for its Kijima sampler.
    _virtual_age_function: Any

    #: Set by the fitter for the generalized-renewal family (``"i"``/``"ii"``);
    #: absent otherwise.
    kijima_type: Any
    #: Set by the fitter for the ARA/ARI families (memory); absent otherwise.
    m: Any
    #: How the parameters were obtained: ``"MLE"`` for a fit, otherwise
    #: given (``from_params``). Kept through serialisation.
    how: str = "from_params"

    def __init__(
        self,
        model: Any,
        restoration: float,
        restoration_name: str,
        restoration_label: str,
        kind: str,
        sampler_factory: Callable,
        dist_label: str = "Distribution",
        restoration_bounds: tuple = (None, None),
    ) -> None:
        self.model = model
        self.restoration = restoration
        self._restoration_param_name = restoration_name
        self._restoration_label = restoration_label
        self._restoration_bounds = restoration_bounds
        self._dist_label = dist_label
        self.kind = kind
        self._sampler_factory = sampler_factory
        # Expose the restoration parameter under its conventional name
        # (``q``/``rho``) so existing usage keeps working.
        setattr(self, restoration_name, restoration)
        # What a maximum-likelihood fit reached, one of ``MAXIMUM_STATES``
        # (``surpyval.utils.no_maximum``), as its warnings say: set by the
        # fit; "not applicable" for a model built from its parameters,
        # "unknown" for one restored from a dict saved without it.
        self.maximum = "not applicable"
        # The most that the log-likelihood can be below its maximum, where
        # that is proven (``maximum`` is then ``"verified"``)
        self.maximum_gap: float | None = None
        # Whether ``maximum`` is ``"local maximum"`` because the likelihood
        # has no highest point (``_repair_proof``)
        self._no_highest_point = False

    # -- serialisation -----------------------------------------------------

    def _family(self) -> str:
        """Identify the renewal family from the fitted attributes."""
        if getattr(self, "kijima_type", None) is not None:
            return "GeneralizedRenewal"
        if getattr(self, "m", None) is not None:
            if self._dist_label == "Baseline Intensity":
                return "ARI"
            return "ARA"
        return "GeneralizedOneRenewal"

    def to_dict(self) -> dict:
        """
        Serialise this fitted renewal / imperfect-repair model to a plain,
        JSON-serialisable dict.

        These processes have no closed-form intensity -- their simulation is
        driven by a sampler closure built from the underlying distribution and
        the restoration parameter -- so what is stored is the family, the
        underlying distribution (by name) and its parameters, the restoration
        parameter, and the family's discrete option (``kijima_type`` for the
        generalized renewal, memory ``m`` for ARA/ARI). On load the family's
        fitter rebuilds the sampler from those, so ``mcf`` and the simulation
        methods reproduce exactly. A maximum-likelihood fit's parameter
        covariance (that of :meth:`covariance`) is stored too
        (``"covariance"``), so the reloaded model gives the same
        ``covariance()``, ``standard_errors()``, ``summary()`` and Wald
        ``param_cb``. The data and the likelihood are not stored: the
        likelihood, the information criteria, the repair test and the
        profile-likelihood intervals (``method="lr"``, and the restoration
        parameter's interval on the edge of its range) need a refit, and
        say so.

        See Also
        --------
        from_dict, to_json, from_json
        """
        return stamp_schema(self._dict_entries())

    def _dict_entries(self) -> dict:
        """What :meth:`to_dict` stores, before its schema stamp."""
        out: dict = {
            "model": "RenewalModel",
            "family": self._family(),
            "dist": self.model.dist.name,
            "params": np.asarray(self.model.params, dtype=float).tolist(),
            "restoration": float(self.restoration),
            "how": self.how,
            # What the Wald bounds need (null for a model with no
            # likelihood); optional on reading.
            "covariance": self._covariance_entry(),
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self._no_highest_point:
            out["no_highest_point"] = True
        if getattr(self, "kijima_type", None) is not None:
            out["kijima_type"] = self.kijima_type
        if getattr(self, "m", None) is not None:
            out["m"] = self.m
        return out

    @classmethod
    def from_dict(cls, model_dict: dict) -> "RenewalModel":
        """
        Rebuild a renewal model from a :meth:`to_dict` dictionary.

        The family's fitter is used to reconstruct the model from parameters
        (which regenerates the simulation sampler), so the result predicts
        identically to the original.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(model_dict, "RenewalModel", "a renewal model")
        out = RenewalModel._plain_from_dict(model_dict)
        # A reloaded fit still says it was fitted by MLE (it carries no
        # likelihood, as a reloaded parametric model does not).
        out.how = model_dict.get("how", "from_params")
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out._no_highest_point = bool(model_dict.get("no_highest_point"))
        out._restore_covariance(
            model_dict,
            np.r_[float(out.restoration), np.asarray(out.model.params)],
        )
        return out

    @staticmethod
    def _plain_from_dict(model_dict: dict) -> "RenewalModel":
        """The family's model at the parameters of a dictionary."""
        import surpyval.recurrent as recurrent

        family = model_dict["family"]
        fitters: "dict[str, Any]" = {
            "GeneralizedRenewal": recurrent.GeneralizedRenewal,
            "GeneralizedOneRenewal": recurrent.GeneralizedOneRenewal,
            "ARA": recurrent.ARA,
            "ARI": recurrent.ARI,
        }
        if family not in fitters:
            raise ValueError(f"Unknown renewal family {family!r}")
        return RenewalModel._rebuild(fitters[family], family, model_dict)

    def _covariance_entry(self) -> "list | None":
        """The covariance as ``to_dict`` saves it: the fit's
        :meth:`covariance` (with the restoration parameter's row and
        column ``nan`` on the edge of its range), a restored model's
        saved one, or ``None`` for a model with no likelihood."""
        if not hasattr(self, "_neg_ll"):
            if self._saved_covariance is None:
                return None
            return np.asarray(self._saved_covariance, dtype=float).tolist()
        with ignoring_warnings():
            return np.asarray(self.covariance(), dtype=float).tolist()

    @staticmethod
    def _rebuild(fitter: Any, family: str, model_dict: dict) -> "RenewalModel":
        from surpyval.recurrent.serialisation import intensity_dist_by_name

        params = model_dict["params"]
        restoration = model_dict["restoration"]

        if family == "ARI":
            # The ARI baseline is a recurrence intensity model, stored
            # under "dist" as every family's underlying model is (the file
            # layout did not change when ARI's argument became
            # ``baseline``, #507).
            baseline = intensity_dist_by_name(model_dict["dist"])
            return fitter.from_params(
                params, restoration, m=model_dict["m"], baseline=baseline
            )

        import surpyval
        from surpyval.univariate.parametric.parametric_fitter import (
            ParametricFitter,
        )

        # Restrict the lookup to known distribution fitters so an
        # untrusted model dict cannot resolve arbitrary surpyval
        # attributes (matches the guard in Parametric.from_dict).
        dist = getattr(surpyval, model_dict["dist"], None)
        if not isinstance(dist, ParametricFitter):
            raise ValueError(
                "Unknown distribution {!r}".format(model_dict["dist"])
            )
        if family == "GeneralizedRenewal":
            return fitter.from_params(
                params,
                restoration,
                kijima=model_dict["kijima_type"],
                dist=dist,
            )
        if family == "ARA":
            return fitter.from_params(
                params, restoration, m=model_dict["m"], dist=dist
            )
        # GeneralizedOneRenewal
        return fitter.from_params(params, restoration, dist=dist)

    def _new_batch_sampler(self, n: int) -> Callable:
        return self._sampler_factory(self, n)

    def _state_sampler(self, n: int, states: UnitStates) -> Callable:
        """The sampler of ``n`` sequences that go on from ``states``."""
        return self._sampler_factory(self, n, states)

    def _items_sampler(self, n: int) -> Callable:
        """The sampler of the ``n`` items of the fitted data, each from
        new, in the sorted order of their ids (the parametric
        bootstrap's)."""
        return self._new_batch_sampler(n)

    def _items_covariates(self) -> "np.ndarray | None":
        """The covariate row of each item of the fitted data, in the
        sorted order of their ids; ``None`` without covariates."""
        return None

    @property
    def params(self) -> np.ndarray:
        """Every parameter of the model, in the order of ``parameter_names``:
        the restoration parameter, then the distribution's parameters."""
        return np.concatenate(
            [[self.restoration], np.asarray(self.model.params, dtype=float)]
        ).astype(float)

    @property
    def covariance_names(self) -> list[str]:
        """
        The names of the rows (and columns) of :meth:`covariance`, in its
        order, which :meth:`with_params` takes: the restoration parameter
        (``q`` or ``rho``), then the lifetime distribution's (for ARI the
        baseline intensity's) parameters -- the ``parameter_names``.

        Examples
        --------
        >>> from surpyval.recurrent import ARA
        >>> ARA.from_params([10.0, 2.0], 0.4, m=2).covariance_names
        ['rho', 'alpha', 'beta']
        """
        return list(self.parameter_names)

    def _estimates(self) -> np.ndarray:
        """The parameters in the order of :attr:`covariance_names`."""
        return self.params

    def with_params(self, params: ArrayLike) -> "RenewalModel":
        """
        The same model -- family, lifetime distribution (or ARI baseline),
        Kijima type, memory ``m`` and unit -- at other parameters: for
        drawing a fit's parameters from its covariance and carrying them
        into a prediction or simulation, say.

        Parameters
        ----------
        params : array_like
            A flat vector in the order of :attr:`covariance_names`, the
            restoration parameter first, as a draw from :meth:`covariance`
            comes. The values are checked as ``from_params``
            checks them (a ``q`` below 0 for the generalized renewal
            process, a ``rho`` outside [0, 1], is refused).

        Returns
        -------
        RenewalModel
            A model built from parameters, as ``from_params``
            builds it: it has no data, covariance or fitted likelihood,
            since those belong to the fit of the original parameters, so
            data-based methods (bounds, ``repair_test``, prediction for
            the fitted items) are not available on it. A model fitted
            with weights becomes the plain model at these parameters.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params(
        ...     [10.0, 2.0], 0.5, kijima="ii")
        >>> other = model.with_params([0.2, 12.0, 2.5])
        >>> other.q, other.kijima_type, other.model.params
        (0.2, 'ii', array([12. ,  2.5]))
        >>> bool(np.allclose(model.with_params(model._estimates()).params,
        ...                  model.params))
        True
        """
        names = self.covariance_names
        values = np.asarray(params, dtype=float)
        if values.shape != (len(names),):
            raise ValueError(
                "params must be a flat vector of {} values in the order "
                "of covariance_names {}; got shape {}".format(
                    len(names), names, np.shape(params)
                )
            )
        self._check_with_params(values)
        import surpyval.recurrent as recurrent

        family = self._family()
        fitter = getattr(recurrent, family)
        restoration = float(values[0])
        dist_params = values[1:].tolist()
        out: RenewalModel
        if family == "ARI":
            out = fitter.from_params(
                dist_params, restoration, m=self.m, baseline=self.model.dist
            )
        elif family == "GeneralizedRenewal":
            out = fitter.from_params(
                dist_params,
                restoration,
                kijima=self.kijima_type,
                dist=self.model.dist,
            )
        elif family == "ARA":
            out = fitter.from_params(
                dist_params, restoration, m=self.m, dist=self.model.dist
            )
        else:
            out = fitter.from_params(
                dist_params, restoration, dist=self.model.dist
            )
        unit = getattr(self, "unit", None)
        if unit is not None:
            out.unit = unit
        return out

    def _check_with_params(self, values: np.ndarray) -> None:
        """Refuse a vector for :meth:`with_params` with a value that is
        not finite or is outside :attr:`parameter_bounds`: an end of the
        restoration parameter's range is allowed (``q = 0``, ``rho`` of
        0 or 1, as the fitters check them), an end of the lifetime's (or
        ARI baseline's) is not."""
        names = self.covariance_names
        bad = []
        for i, (low, high) in enumerate(self.parameter_bounds):
            v = values[i]
            closed = i == 0
            if not np.isfinite(v):
                bad.append(f"{names[i]} = {v} (not finite)")
            elif (low is not None and (v < low if closed else v <= low)) or (
                high is not None and (v > high if closed else v >= high)
            ):
                bad.append(f"{names[i]} = {v:.6g} (outside ({low}, {high}))")
        if bad:
            raise ValueError(
                "with_params got parameters the model is not defined at: "
                "{}. A draw from covariance() can fall outside a "
                "parameter's range where its standard error is large; draw "
                "inside parameter_bounds (on the log scale of a positive "
                "parameter, the logit of one between two ends).".format(
                    "; ".join(bad)
                )
            )

    def _parameter_names(self) -> list:
        # The restoration parameter (``q``/``rho``) leads ``_mle``, followed by
        # the underlying lifetime/intensity model's parameters.
        return [self._restoration_param_name, *self.model.dist.parameter_names]

    def _parameter_bounds(self) -> list:
        return [self._restoration_bounds, *self.model.dist.bounds]

    def residuals(self, kind: str = "cumulative_hazard") -> np.ndarray:
        """
        Residual diagnostics for the fitted imperfect-repair model, from the
        time-rescaling theorem applied to the process's *conditional*
        intensity (each interarrival is rescaled by the cumulative hazard
        accumulated over it given the model's virtual age / intensity
        reduction), so they extend the counting-process residuals to the
        renewal / virtual-age families.

        Parameters
        ----------

        kind: {'cumulative_hazard', 'pit', 'martingale'}, optional
            ``'cumulative_hazard'`` returns the rescaled interarrival
            increments of every observed event (pooled across items); see
            below for how far they are iid Exp(1). ``'pit'`` applies the
            probability integral transform ``1 - exp(-e)`` to those residuals
            (U(0, 1) under the same conditions). ``'martingale'`` returns
            one residual per item: its observed event count minus the
            compensator (the sum of the rescaled increments) accumulated
            over its observation.

            Only complete gaps (event to event) are returned. When an
            item's observation ends at a window close rather than at an
            event, its final gap is censored and left out, and that
            selection makes the returned residuals smaller than Exp(1) on
            average -- noticeably so with few events per item (a mean
            near 0.66 with about three events per item). So they are
            exactly iid Exp(1) only for failure-truncated items; otherwise
            read a Q-Q plot against Exp(1) with this downward bias in
            mind, or use ``cramer_von_mises``, which conditions on each
            item's window correctly.

        Returns
        -------

        numpy array
            The residuals.
        """
        self._check_has_data("residuals")
        from surpyval.recurrent import diagnostics

        diagnostics._validate_diagnostic_data(event_data(self), "Residuals")
        increments = np.asarray(
            self._fitter._rescaled_increments(self, event_data(self)),
            dtype=float,
        )
        c = np.asarray(event_data(self).c)

        def martingale() -> np.ndarray:
            residuals = []
            for item in np.unique(event_data(self).i):
                mask = event_data(self).i == item
                observed = int((c[mask] == 0).sum())
                residuals.append(observed - float(increments[mask].sum()))
            return np.array(residuals)

        return diagnostics.residuals_of(
            kind, lambda: increments[c == 0], martingale
        )

    def trend_test(
        self,
        test: str = "laplace",
        alternative: str = "two-sided",
        *,
        alpha_ci: float = 0.05,
    ) -> Any:
        """
        Run a trend test on the data this model was fitted to. The null
        hypothesis is a *homogeneous* Poisson process (no trend); the statistic
        uses only the event times and windows, not the fitted model, so it
        checks whether an imperfect-repair model was warranted at all.

        Parameters
        ----------

        test: {'laplace', 'mil_hdbk_189c'}, optional
            The trend test to run. Default is 'laplace'.
        alternative: {'two-sided', 'increasing', 'decreasing'}, optional
            The alternative hypothesis. Default is 'two-sided'.
        alpha_ci: float, optional
            The significance level at which the result's ``trend`` is
            judged (default 0.05, keyword only): a trend is named only when
            ``p_value < alpha_ci``.

        Returns
        -------

        TrendTestResult
            The test result, carrying the statistic, p-value, the
            direction of the statistic and the trend concluded at
            ``alpha_ci``.
        """
        self._check_has_data("trend_test")
        from surpyval.recurrent import diagnostics

        return diagnostics.trend_test(
            event_data(self),
            test=test,
            alternative=alternative,
            alpha_ci=alpha_ci,
        )

    def cramer_von_mises(
        self, n_boot: int = 1000, random_state: "int | None" = None
    ) -> Any:
        """
        Cramer-von Mises goodness-of-fit test of the fitted imperfect-repair
        model.

        These processes have no marginal cumulative intensity, so the
        conditionally-uniform transforms use the compensator built from each
        interval's rescaled increment (the conditional-intensity residual):
        conditional on an item's number of events, ``Lambda(t_k) /
        Lambda(close)`` are iid U(0, 1) when the fitted model is the true one,
        and the statistic measures their departure from uniformity. Because the
        restoration and lifetime / intensity parameters were estimated from the
        same data, the p-value is a parametric bootstrap: each item is
        resimulated from the fitted model the way it was observed -- an
        item whose last row is an end-of-observation (``c=1``) row over the
        same window, with however many events the model gives it there, and
        a failure-truncated item with its observed number of events -- the
        full model is refitted, and the statistic recomputed. Each replicate
        is a multi-start optimisation, so this is much slower than the
        residual diagnostics.

        Parameters
        ----------

        n_boot: int, optional
            Number of bootstrap replicates for the p-value. Default is 1000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible p-value.

        Returns
        -------

        GoodnessOfFitResult
            The observed statistic and its bootstrap p-value.
        """
        self._check_has_data("cramer_von_mises")
        from surpyval.recurrent import diagnostics

        return diagnostics.cramer_von_mises_renewal(
            self, n_boot=n_boot, random_state=random_state
        )

    # -- prediction from each unit's current state (#615) ------------------

    def _states(self, age: "ArrayLike | None" = None) -> UnitStates:
        """The units' current states: the fitted data's items at the end
        of their histories (``age=None``), or units that have run ``age``
        since new without a failure."""
        return self._state_of(*self._histories(age))

    def _histories(self, age: "ArrayLike | None" = None) -> tuple:
        """What :meth:`_state_of` takes for the units of :meth:`_states`:
        their labels, their failure times and their times now, none of
        which depends on the model's parameters."""
        if age is None:
            self._check_has_data("Prediction from each unit's history")
            data = event_data(self)
            item = np.asarray(data.i)
            order = np.argsort(item, kind="stable")
            x = np.asarray(data.x, dtype=float)[order]
            failed = np.asarray(data.c)[order] == 0
            _, first = np.unique(item[order], return_index=True)
            units = list(data.ids)
            times = np.split(x, first[1:])
            events = np.split(failed, first[1:])
            failures = [np.sort(t[e]) for t, e in zip(times, events)]
            now = np.array([t.max() for t in times], dtype=float)
        else:
            now = np.atleast_1d(np.asarray(age, dtype=float)).reshape(-1)
            if not np.all(np.isfinite(now)) or np.any(now < 0):
                raise ValueError(
                    "age must be finite times of at least 0 (each unit's "
                    "time since new, with no failure yet); got "
                    "{}".format(now[~(np.isfinite(now) & (now >= 0))][:5])
                )
            units = None
            failures = [np.zeros(0) for _ in now]
        return units, failures, now

    def _units_covariates(self, age: "ArrayLike | None", Z: Any) -> Any:
        """The covariates of the units of :meth:`_histories`, those given
        by ``age`` having ``Z``, for a model that has some."""
        return None

    def _units_after(self, histories: tuple, covariates: Any) -> UnitStates:
        """The states of the units of :meth:`_histories`, with their
        ``covariates``, at this model's parameters."""
        return self._state_of(*histories)

    def _state_of(
        self, units: "list | None", failures: list, now: np.ndarray
    ) -> UnitStates:
        """The states of units with the failure times ``failures`` (each
        oldest first) at the times ``now``, under this model's family."""
        k = len(failures)
        last = np.array([f[-1] if f.size else 0.0 for f in failures])
        since = now - last
        after = np.zeros(k)
        scale = np.ones(k)
        reduction = np.zeros(k)
        family = self._family()
        rate = float(self.restoration)
        if family == "GeneralizedRenewal":
            from .generalized_renewal import kijima_ii_from_prev_interarrival

            for r, f in enumerate(failures):
                if not f.size:
                    continue
                if self.kijima_type == "i":
                    # v_n = v_{n-1} + q x_n, so q times the last failure
                    after[r] = rate * f[-1]
                else:
                    gaps = np.diff(f, prepend=0.0)
                    after[r] = kijima_ii_from_prev_interarrival(gaps, rate)[-1]
            age = after + since
        elif family == "ARA":
            from .ara import ara_virtual_ages

            for r, f in enumerate(failures):
                if f.size:
                    # The age at the start of the gap after the last failure
                    after[r] = ara_virtual_ages(
                        np.append(f, now[r]), rate, self.m
                    )[-1]
            age = after + since
        elif family == "GeneralizedOneRenewal":
            scale = (1.0 + rate) ** np.array([f.size for f in failures])
            age = since / scale
        else:
            from .ari import ari_reduction

            for r, f in enumerate(failures):
                if f.size:
                    lam = np.asarray(self.model.iif(f), dtype=float)
                    reduction[r] = ari_reduction(lam, rate, self.m)
            age = np.full(k, np.nan)
        return UnitStates(
            units=units,
            failures=failures,
            now=now,
            since_failure=since,
            after_repair=after,
            age=age,
            scale=scale,
            reduction=reduction,
        )

    def unit_states(self, age: "ArrayLike | None" = None) -> pd.DataFrame:
        """
        Each unit's current state: where the prediction of its next
        failures (:meth:`next_failure_sf`, :meth:`next_failure_hf`,
        :func:`surpyval.forecast`) starts from.

        Parameters
        ----------
        age : array_like, optional
            By default the units are the fitted data's items, each at the
            end of its history (its last row: its end of observation, or
            its last failure). Give ``age`` for units that have instead
            run that long since new (or since entry) without a failure.

        Returns
        -------
        pandas.DataFrame
            One row per unit (indexed by the item label), with ``time``,
            the time now on the model's clock (from new, or from entry
            for an item with delayed entry); ``failures``, its number of
            failures so far; ``since_failure``, the time since its last
            failure (or since new); and the family's state: the
            ``virtual_age`` now (GRP and ARA; for G1 the time since the
            last failure on the base lifetime's axis, with the ``scale``
            ``(1 + q) ** failures`` of its next gap) or the intensity
            ``reduction`` in force (ARI).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
        >>> model.unit_states(age=[0.0, 4.0])
           time  failures  since_failure  virtual_age
        0   0.0         0            0.0          0.0
        1   4.0         0            4.0          4.0
        """
        states = self._states(age)
        table = pd.DataFrame(
            {
                "time": states.now,
                "failures": states.failure_count,
                "since_failure": states.since_failure,
            },
            index=states.units,
        )
        family = self._family()
        if family == "ARI":
            table["reduction"] = states.reduction
        else:
            table["virtual_age"] = states.age
        if family == "GeneralizedOneRenewal":
            table["scale"] = states.scale
        if states.units is not None:
            table.index.name = "item"
        return table

    def states(
        self,
        age: "ArrayLike | None" = None,
        *,
        failures: "list | None" = None,
        now: "ArrayLike | None" = None,
    ) -> UnitStates:
        """
        Units' current states as a :class:`UnitStates`, for
        :meth:`next_failure_random`, :meth:`next_failure_qf`,
        :meth:`next_failure_sf` and :meth:`next_failure_hf` (their
        ``states=``) and for :meth:`advance`. :meth:`unit_states` is the
        same as a table.

        Parameters
        ----------
        age : array_like, optional
            Units that have run this long since new without a failure.
        failures : list of array_like, optional
            Units with these failure histories instead (keyword only):
            each unit's failure times so far, on the model's clock (from
            new), each failure repaired at once.
        now : array_like, optional
            With ``failures`` (keyword only), the time now for each unit,
            at or after its last failure; by default its last failure (0
            for a unit with none).

        Without any of them the units are the fitted data's items, each
        at the end of its history.

        Returns
        -------
        UnitStates
            One entry per unit; the restoration rule's state is in
            ``age`` (the virtual age now, for G1 on the base lifetime's
            axis with ``scale``) or ``reduction`` (ARI).

        Examples
        --------
        A Kijima-I unit with ``q = 0.5`` that failed at 4 and 10 and has
        run to 12 has the virtual age :math:`0.5 \\times 10 + 2 = 7`:

        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
        >>> state = model.states(failures=[[4.0, 10.0]], now=[12.0])
        >>> state.age, state.failure_count
        (array([7.]), array([2]))
        """
        if failures is None:
            if now is not None:
                raise ValueError(
                    "now goes with failures (the time now after each "
                    "unit's failures); for units with no failure give "
                    "age instead"
                )
            return self._states(age)
        if age is not None:
            raise ValueError(
                "give the units by age (no failures yet) or by their "
                "failures (and now), not both"
            )
        histories = []
        for k, f in enumerate(failures):
            times = np.atleast_1d(np.asarray(f, dtype=float)).reshape(-1)
            if not np.all(np.isfinite(times)) or np.any(times < 0):
                raise ValueError(
                    "failures must be finite times of at least 0; unit "
                    f"{k} has {times[~(np.isfinite(times) & (times >= 0))]}"
                )
            histories.append(np.sort(times))
        last = np.array([h[-1] if h.size else 0.0 for h in histories])
        if now is None:
            times_now = last
        else:
            times_now = np.broadcast_to(
                np.asarray(now, dtype=float), last.shape
            ).copy()
            bad = ~np.isfinite(times_now) | (times_now < last)
            if bad.any():
                raise ValueError(
                    "now must be finite and at or after each unit's last "
                    "failure; units {} are not".format(np.flatnonzero(bad))
                )
        return self._state_of(None, histories, times_now)

    def advance(
        self, states: UnitStates, x: ArrayLike, failed: "ArrayLike" = True
    ) -> UnitStates:
        """
        The units' states a further ``x`` from now: after a failure at
        ``now + x``, repaired at once by the fitted restoration rule
        (``failed=True``), or after running ``x`` without one
        (``failed=False``).

        The repair is the model's own: the Kijima virtual age (``q`` of
        the generalized renewal process), the arithmetic reduction of age
        or of intensity with memory ``m`` (ARA, ARI) or the next gap's
        scale :math:`(1 + q)^j` (G1). With :meth:`next_failure_random`
        it steps units forward event by event, so a simulation can put
        its own events between failures; time a unit spends out of
        service is simply not added to its clock.

        Parameters
        ----------
        states : UnitStates
            The units' states now, from :meth:`states` or an earlier
            call.
        x : array_like
            Each unit's time ahead of now (at least 0, finite): one value
            for every unit, or one per unit.
        failed : bool or array_like of bool, optional
            Whether each unit fails at ``now + x`` (the default) or has
            only run on: one value for every unit, or one per unit.

        Returns
        -------
        UnitStates
            The new states; ``states`` itself is not changed.

        Examples
        --------
        Kijima I, ``q = 0.5``: a new unit that fails at 4 is repaired to
        the virtual age 2, and after running 3 more it is at 5:

        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
        >>> state = model.advance(model.states(age=[0.0]), 4.0)
        >>> state.after_repair, state.age
        (array([2.]), array([2.]))
        >>> model.advance(state, 3.0, failed=False).age
        array([5.])
        """
        if not isinstance(states, UnitStates):
            raise TypeError(
                "states must be a UnitStates, as model.states() or "
                f"model.advance() gives; got {type(states).__name__}"
            )
        ahead = np.broadcast_to(
            np.asarray(self._ahead(x), dtype=float), states.now.shape
        )
        if not np.all(np.isfinite(ahead)):
            raise ValueError(
                "x is each unit's time ahead of now, so it must be "
                f"finite; got {ahead[~np.isfinite(ahead)][:5]}"
            )
        now = states.now + ahead
        fails = np.broadcast_to(np.asarray(failed, dtype=bool), now.shape)
        failures = [
            np.append(f, t) if d else f
            for f, t, d in zip(states.failures, now, fails)
        ]
        return self._state_of(states.units, failures, now)

    def _resolve_states(
        self, age: "ArrayLike | None", states: "UnitStates | None"
    ) -> UnitStates:
        """The units the next-failure methods are about: ``states`` as
        given, else those of ``age`` (or the fitted data's items)."""
        if states is None:
            return self._states(age)
        if age is not None:
            raise ValueError("give age or states, not both")
        if not isinstance(states, UnitStates):
            raise TypeError(
                "states must be a UnitStates, as model.states() or "
                f"model.advance() gives; got {type(states).__name__}"
            )
        return states

    def _next_failure_hazard(
        self, states: UnitStates, x: np.ndarray
    ) -> np.ndarray:
        """``(units, len(x))``: the cumulative intensity each unit
        accumulates over ``(now, now + x]`` if it does not fail."""
        baseline = self._baseline_next_hazard(states, x)
        if states.intensity_ratio is None:
            return baseline
        return states.intensity_ratio[:, None] * baseline

    def _baseline_next_hazard(
        self, states: UnitStates, x: np.ndarray
    ) -> np.ndarray:
        """:meth:`_next_failure_hazard` without the units' covariates."""
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if self._family() == "ARI":
                from ._repair_counts import (
                    _baseline_functions,
                    reduced_exposure,
                )

                now = states.now[:, None]
                cif, rate = _baseline_functions(self)
                reduction = states.reduction[:, None]
                # (no reduction takes nothing off, even over all time)
                taken = np.where(reduction > 0.0, reduction * x, 0.0)
                grown = cif(now + x) - cif(now) - taken
                ends = rate(now + x)
                # Over all time with a reduction: without end, or nothing
                # where the repair took all of a constant intensity
                ever = np.isinf(x) & (reduction > 0.0)
                grown = np.where(ever & (ends > reduction), np.inf, grown)
                grown = np.where(ever & (ends == reduction), 0.0, grown)
                past = ends < reduction
                if past.any():
                    # A falling baseline: no intensity past its floor of 0
                    floored = reduced_exposure(
                        cif, rate, now, now + x, reduction
                    )
                    grown = np.where(past, floored, grown)
                return grown
            scaled = x / states.scale[:, None]
            return hazard_gained(self.model, states.age[:, None], scaled)

    @staticmethod
    def _ahead(x: ArrayLike) -> np.ndarray:
        values = np.asarray(x, dtype=float)
        if not np.all(values[~np.isnan(values)] >= 0):
            raise ValueError(
                "x is time ahead of now, so it cannot be negative; got "
                "{}".format(values[values < 0][:5])
            )
        return values

    def next_failure_sf(
        self,
        x: ArrayLike,
        age: "ArrayLike | None" = None,
        *,
        states: "UnitStates | None" = None,
    ) -> np.ndarray:
        """
        The chance that each unit runs a further ``x`` from now without a
        failure, given its history: the survival function of the time to
        its next failure.

        From each unit's current state (:meth:`unit_states`): for the
        virtual-age models (``GeneralizedRenewal``, ``ARA``) the lifetime
        distribution's conditional survival from the unit's virtual age
        now, :math:`S(v + x) / S(v)`; for G1, the same for the base
        lifetime from the time since the last failure, on the time scale
        :math:`(1 + q)^j` of the unit's next gap; for ARI,
        :math:`\\exp(-[\\Lambda_0(t + x) - \\Lambda_0(t) - R\\, x])` with
        the intensity reduction :math:`R` in force (an intensity that a
        falling baseline would take below 0 is 0 from there on: the unit
        fails no more, and the function levels off above 0).

        Parameters
        ----------
        x : array_like
            Times ahead of now (at least 0).
        age : array_like, optional
            Units that have run this long since new without a failure, in
            place of the fitted data's items (see :meth:`unit_states`).
        states : UnitStates, optional
            The units' states (keyword only), as :meth:`states` or
            :meth:`advance` gives them, in place of ``age`` or the fitted
            data's items.

        Returns
        -------
        numpy.ndarray
            ``(units, len(x))``, one row per unit (in the order of
            :meth:`unit_states`); ``(units,)`` for a scalar ``x``.

        Examples
        --------
        Under a Weibull lifetime (``alpha = 10``, ``beta = 2``), the
        chance of 5 more hours without a failure for a new unit and for
        one that has run 6 hours since new, :math:`e^{-(1.1^2 - 0.6^2)}`:

        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
        >>> model.next_failure_sf(5.0, age=[0.0, 6.0]).round(4)
        array([0.7788, 0.4274])

        For a fitted model, ``age`` is left out and the units are the
        fitted items, each from the state its own failures left it in.
        """
        values = self._ahead(x)
        states = self._resolve_states(age, states)
        flat = np.atleast_1d(values).reshape(-1)
        out = np.exp(-self._next_failure_hazard(states, flat))
        return out[:, 0] if values.ndim == 0 else out

    def next_failure_hf(
        self,
        x: ArrayLike,
        age: "ArrayLike | None" = None,
        *,
        states: "UnitStates | None" = None,
    ) -> np.ndarray:
        """
        Each unit's intensity a further ``x`` from now, if it has not
        failed by then: the hazard function of the time to its next
        failure (its conditional intensity until that failure).

        For the virtual-age models the lifetime hazard at the virtual age
        :math:`h(v + x)`; for G1 the base hazard on the next gap's time
        scale, :math:`h_0(s / c + x / c) / c` with :math:`c = (1 + q)^j`;
        for ARI :math:`\\lambda_0(t + x) - R`. See :meth:`next_failure_sf`
        for the arguments and the shape of the result.

        Examples
        --------
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
        >>> model.next_failure_hf(0.0, age=[0.0, 5.0]).round(4)
        array([0. , 0.1])
        """
        values = self._ahead(x)
        states = self._resolve_states(age, states)
        flat = np.atleast_1d(values).reshape(-1)[None, :]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if self._family() == "ARI":
                out = (
                    np.asarray(
                        self.model.iif(states.now[:, None] + flat), dtype=float
                    )
                    - states.reduction[:, None]
                )
                out = np.where(out < 0.0, 0.0, out)
            else:
                scale = states.scale[:, None]
                out = (
                    np.asarray(
                        self.model.hf(states.age[:, None] + flat / scale),
                        dtype=float,
                    )
                    / scale
                )
        if states.intensity_ratio is not None:
            out = states.intensity_ratio[:, None] * out
        return out[:, 0] if values.ndim == 0 else out

    def next_failure_qf(
        self,
        p: ArrayLike,
        age: "ArrayLike | None" = None,
        *,
        states: "UnitStates | None" = None,
    ) -> np.ndarray:
        """
        The time ahead of now by which each unit fails with probability
        ``p``, given its history: the quantile function of the time to
        its next failure, the inverse of :meth:`next_failure_sf`
        (``next_failure_sf(next_failure_qf(p)) == 1 - p``).

        From each unit's current state (:meth:`unit_states`): for the
        virtual-age models (``GeneralizedRenewal``, ``ARA``) the lifetime
        distribution's conditional quantile from the unit's virtual age
        :math:`v`, the :math:`x` with :math:`H(v + x) - H(v) =
        -\\log(1 - p)`; for G1 the same for the base lifetime on the time
        scale :math:`(1 + q)^j` of the unit's next gap; for ARI the
        :math:`x` with :math:`\\Lambda_0(t + x) - \\Lambda_0(t) - R\\, x =
        -\\log(1 - p)`, or ``inf`` where the chance that the unit ever fails
        again is below ``p`` (a falling baseline). Working on the
        cumulative hazard keeps the upper
        tail exact (a ``p`` near 1, a unit far into its life); a time is
        found to about the double's rounding of the unit's age, so a tiny
        gap after a long life carries that absolute error.

        Parameters
        ----------
        p : array_like
            Probabilities in [0, 1]. ``p = 0`` gives 0 and ``p = 1``
            ``inf``; a value outside [0, 1] gives ``nan``, with a
            warning.
        age : array_like, optional
            Units that have run this long since new without a failure, in
            place of the fitted data's items (see :meth:`unit_states`).
        states : UnitStates, optional
            The units' states (keyword only), as :meth:`states` or
            :meth:`advance` gives them, in place of ``age`` or the fitted
            data's items.

        Returns
        -------
        numpy.ndarray
            ``(units, len(p))``, one row per unit (in the order of
            :meth:`unit_states`); ``(units,)`` for a scalar ``p``.

        Examples
        --------
        Under a Weibull lifetime (``alpha = 10``, ``beta = 2``), the
        median time to the next failure of a new unit,
        :math:`10\\sqrt{\\log 2}`, and of one that has run 6 hours since
        new, :math:`10\\sqrt{0.36 + \\log 2} - 6`:

        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
        >>> model.next_failure_qf(0.5, age=[0.0, 6.0]).round(4)
        array([8.3255, 4.2614])
        >>> model.next_failure_sf(model.next_failure_qf(0.5, age=[6.0]),
        ...                       age=[6.0]).round(12)
        array([[0.5]])
        """
        values = np.asarray(p, dtype=float)
        outside = warn_outside_unit_interval(values, "next_failure_qf")
        unit_states = self._resolve_states(age, states)
        flat = np.where(outside, np.nan, values).reshape(-1)
        out = self._next_gaps(unit_states, flat[None, :])
        return out[:, 0] if values.ndim == 0 else out

    def next_failure_random(
        self,
        size: int,
        age: "ArrayLike | None" = None,
        *,
        states: "UnitStates | None" = None,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Draw each unit's time to its next failure, ahead of now, given its
        history: ``size`` draws per unit.

        Each draw is :meth:`next_failure_qf` at one uniform ``u``, the
        uniforms filling the ``(units, size)`` result row by row, so a
        draw can be repeated (common random numbers) by passing the same
        ``random_state``. With :meth:`advance` this steps units forward
        failure by failure under the fitted model -- alongside other
        events of a caller's own simulation (repairs that take time,
        maintenance, other components) -- and reproduces
        :meth:`time_terminated_simulation` and
        :meth:`count_terminated_simulation` in distribution, as below.

        Parameters
        ----------
        size : int
            The number of draws for each unit.
        age : array_like, optional
            Units that have run this long since new without a failure, in
            place of the fitted data's items (see :meth:`unit_states`).
        states : UnitStates, optional
            The units' states (keyword only), as :meth:`states` or
            :meth:`advance` gives them, in place of ``age`` or the fitted
            data's items.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a reproducible draw (keyword only); by
            default one seeded from numpy's global stream, so
            ``np.random.seed`` makes the draw reproducible.

        Returns
        -------
        numpy.ndarray
            ``(units, size)``: one row per unit (in the order of
            :meth:`unit_states`).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> model = GeneralizedRenewal.from_params([10.0, 2.0], 0.5)
        >>> model.next_failure_random(3, age=[0.0, 6.0],
        ...                           random_state=1).round(3)
        array([[ 8.468, 17.335,  3.946],
               [12.246,  2.566,  3.542]])

        Three units stepped through their first three failures, each
        repaired at once:

        >>> states = model.states(age=[0.0, 0.0, 0.0])
        >>> rng = np.random.default_rng(2)
        >>> for _ in range(3):
        ...     gap = model.next_failure_random(1, states=states,
        ...                                     random_state=rng)[:, 0]
        ...     states = model.advance(states, gap)
        >>> states.failure_count
        array([3, 3, 3])
        >>> states.now.round(3)
        array([ 9.173, 13.425, 21.141])
        """
        try:
            count = operator.index(size)
        except TypeError:
            count = -1
        if count < 0:
            raise ValueError(
                "size is the number of draws for each unit, a whole number "
                f"of at least 0; got {size!r}"
            )
        unit_states = self._resolve_states(age, states)
        from surpyval.utils.rng import as_generator

        u = as_generator(random_state).random((unit_states.now.size, count))
        return self._next_gaps(unit_states, u)

    def _next_gaps(self, states: UnitStates, p: np.ndarray) -> np.ndarray:
        """``(units, m)``: each unit's quantile ``p`` (broadcast to that
        shape) of the time to its next failure; see
        :meth:`next_failure_qf`. The gap is found from the Exp(1) amount
        ``-log1p(-p)`` by the samplers' own inversions
        (:func:`conditional_gaps_from_energy`, :func:`ari_gaps`)."""
        k = states.now.size
        p = np.broadcast_to(np.asarray(p, dtype=float), (k, np.shape(p)[1]))
        out = np.full(p.shape, np.nan)
        out[p == 0] = 0.0
        out[p == 1] = np.inf
        inside = (p > 0) & (p < 1)
        if not inside.any():
            return out
        rows = np.nonzero(inside)[0]
        energy = -np.log1p(-p[inside])
        if states.intensity_ratio is not None:
            energy = energy / states.intensity_ratio[rows]
        if self._family() == "ARI":
            from .ari import ari_gaps

            out[inside] = ari_gaps(
                self.model.dist,
                np.asarray(self.model.params, dtype=float),
                states.now[rows],
                states.reduction[rows],
                energy,
                polish=True,
            )
        else:
            scale = states.scale[rows]
            out[inside] = scale * conditional_gaps_from_energy(
                self.model, states.age[rows], energy
            )
        return out

    def _simulate_from_states(
        self,
        states: UnitStates,
        until: float,
        items: int,
        random_state: Any,
        tol: "float | None" = None,
        max_events: int = 10_000,
        ends: bool = False,
    ) -> "tuple[np.ndarray, ...]":
        """Simulate ``items`` futures of every unit from its state, over
        ``(now, now + until]``. Returns, for each simulated failure, its
        unit, its replicate and its time ahead of now. With ``ends``, also
        each future's stop (one per unit and replicate, unit by unit):
        ``inf`` where it ran to ``until``, else the time ahead at which
        its events piled up or reached ``max_events``, past which its
        count is unbounded; the warnings of those are then the caller's
        to give."""
        from surpyval.recurrent.simulation import (
            MAX_EVENTS_WARNING,
            UNKNOWN_NEXT,
            simulate_sequences,
            warn_ended_early,
        )
        from surpyval.utils.rng import as_generator

        k = len(states.now)
        rows = np.repeat(np.arange(k), items)
        run = simulate_sequences(
            self._state_sampler(rows.size, states.take(rows)),
            rows.size,
            as_generator(random_state),
            close=np.full(rows.size, float(until)),
            tol=tol,
            max_events=max_events,
        )
        from surpyval.utils.warnings import caller_stacklevel

        if np.isfinite(run.lost_from):
            raise ValueError(
                "Some simulated futures cannot be followed past "
                f"{run.lost_from:.4g} ahead: {UNKNOWN_NEXT}. Ask for a "
                "shorter time ahead."
            )
        failed = run.c == 0
        sequence = run.i[failed]
        if ends:
            closed = np.zeros(rows.size, dtype=bool)
            closed[run.i[run.c == 1]] = True
            last = np.zeros(rows.size)
            np.maximum.at(last, run.i, run.x)
            stop = np.where(closed, np.inf, last)
            return rows[sequence], sequence % items, run.x[failed], stop
        warn_ended_early(run, caller_stacklevel())
        if run.hit_max_events:
            warnings.warn(
                MAX_EVENTS_WARNING.format(max_events),
                stacklevel=caller_stacklevel(),
            )
        return rows[sequence], sequence % items, run.x[failed]

    def __repr__(self) -> str:
        title = f"{self.kind} SurPyval Model"
        lines = [
            title,
            "=" * len(title),
            f"{self._dist_label:<20}: {self.model.dist.name}",
            "Fitted by           : "
            + (
                "MLE"
                if hasattr(self, "_neg_ll") or self.how == "MLE"
                else "given parameters (not fitted)"
            ),
        ]
        if getattr(self, "kijima_type", None) is not None:
            lines.append(f"Kijima Type         : {self.kijima_type}")
        if getattr(self, "m", None) is not None:
            lines.append(f"Memory (m)          : {self.m}")
        lines.append(f"{self._restoration_label:<20}: {self.restoration}")
        if not hasattr(self, "_neg_ll"):
            # Built from parameters (or restored): no standard errors.
            param_string = "\n".join(
                f"{name:>10}" + ": " + str(p)
                for name, p in self._given_params()
            )
            return (
                "\n".join(lines)
                + "\nParameters          :\n"
                + param_string
                + "\nRepair test         : not available (no data)"
                + notes_text(self)
            )
        table = self.summary()
        lines.append("Parameters          : Wald 95% intervals")
        lines.append(format_table(table, list(table.columns)))
        note = self._edge_note(table)
        if note:
            lines.append(note)
        lines.append(self._repair_line())
        if self._no_highest_point:
            lines.append(_NO_HIGHEST_POINT)
        elif self.maximum == "local maximum":
            lines.append(_BELOW_A_LIMIT)
        return "\n".join(lines) + maximum_line(self) + notes_text(self)

    def _given_params(self) -> list:
        """The names and values the printed model lists where it has no
        standard errors (the restoration parameter has its own line)."""
        return list(zip(self.model.dist.parameter_names, self.model.params))

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The fitted parameters with their standard errors and Wald
        intervals, one row per entry of ``parameter_names``.

        The intervals are those of :meth:`param_cb`: on the log scale for
        a parameter bounded below (the Kijima ``q``, a positive scale), on
        the logit scale for one bounded on both sides (``rho`` of ARA and
        ARI), so they stay inside the parameter's range. A restoration
        parameter at the edge of its range (a ``q`` driven to 0) has no
        standard error (``nan``); its interval is the profile-likelihood
        one, which starts at the edge, and the other parameters' are
        those of the model with it held there (#461).

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.

        Returns
        -------
        pandas.DataFrame
            Columns ``estimate``, ``se``, ``lower <level>`` and
            ``upper <level>``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> x = np.array([1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2])
        >>> c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1])
        >>> i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
        >>> model = GeneralizedRenewal.fit(x, i, c)
        >>> model.summary().round(3)
               estimate     se  lower 95%  upper 95%
        q         0.000    NaN      0.000      0.092
        alpha     2.399  0.287      1.898      3.033
        beta      2.754  0.652      1.732      4.379
        """
        check_alpha_ci(alpha_ci)
        self._check_inference()
        with ignoring_warnings():
            # The boundary is reported in the table (nan), not warned.
            cov = self.covariance()
        level = f"{100 * (1 - alpha_ci):g}%"
        rows = []
        for k, (value, (lo, hi)) in enumerate(
            zip(self._mle, self._parameter_bounds())
        ):
            var = float(cov[k, k])
            if k == 0 and self._edge_value() is not None:
                if self.maximum == "local maximum":
                    rows.append([value, np.nan, np.nan, np.nan])
                    continue
                warn_past_tested(alpha_ci, "lr", instead=ask_for_99_percent)
                with ignoring_warnings():
                    cb = self.param_cb(
                        self._restoration_param_name, alpha_ci, method="lr"
                    )
                rows.append([value, np.nan, cb[0], cb[1]])
                continue
            if not var > 0:
                rows.append([value, np.nan, np.nan, np.nan])
                continue
            with ignoring_warnings():
                cb = wald_bound_on_support(
                    float(value), var, lo, hi, alpha_ci, "two-sided"
                )
            rows.append([value, np.sqrt(var), cb[0], cb[1]])
        return pd.DataFrame(
            rows,
            index=self.parameter_names,
            columns=["estimate", "se", f"lower {level}", f"upper {level}"],
            dtype=float,
        )

    def _restoration_at_edge(self) -> bool:
        """Whether the restoration parameter sits on a bound of its range
        (a ``q`` driven to 0), where a Wald interval does not hold."""
        return self._edge_value() is not None

    def _edge_value(self) -> "float | None":
        """The bound of its range the restoration parameter sits on
        (within 1e-6), or ``None``."""
        for edge in self._restoration_bounds:
            if edge is not None and abs(self.restoration - edge) < 1e-6:
                return float(edge)
        return None

    @says_its_state
    def covariance(self) -> np.ndarray:
        """
        Approximate parameter covariance matrix, ordered to match
        :attr:`parameter_names`: the inverse of the numerical Hessian of
        the negative log-likelihood at the MLE.

        Where the restoration parameter sits on the edge of its range (a
        ``q`` driven to 0, an ARA or ARI ``rho`` at 1), it has no Wald
        variance: its row and column are ``nan``, and :meth:`param_cb`
        with ``method="lr"`` gives its profile-likelihood interval. The
        other parameters' covariance is then the inverse information with
        it held on the edge, the model the data reached. The Hessian over every
        parameter took steps across the edge, where the likelihood is not
        the model's, and gave negative variances to the others too (-10.8
        for a Weibull ``alpha``, #461).

        A model restored with ``from_dict`` returns the covariance it was
        saved with.
        """
        if not hasattr(self, "_neg_ll") and self._saved_covariance is not None:
            # The saved one, edge row and all: as the fit gave it.
            return np.array(self._saved_covariance, dtype=float)
        self._check_fitted()
        edge = self._edge_value()
        if edge is None:
            return super().covariance()
        mle = self._mle_values()

        def neg_ll_rest(params: np.ndarray) -> float:
            return self._neg_ll(np.r_[mle[0], params])

        H = scale_free_hessian(neg_ll_rest, mle[1:])
        n = mle.size
        out = np.full((n, n), np.nan)
        if not np.all(np.isfinite(H)):
            warn_no_covariance()
            return out
        try:
            out[1:, 1:] = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            warn_no_covariance()
        return out

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound (``utils.wald_maximum``), where the
        model has the data for it."""
        return "method='lr'" if hasattr(self, "_neg_ll") else ""

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bound(s) on a fitted parameter.

        ``method="wald"`` (the default) is the delta method: the normal
        interval from the observed information, on a scale chosen from
        the parameter's range so it stays inside it (log for one bounded
        below, such as the Kijima ``q``; logit for one bounded on both
        sides, ``rho`` of ARA and ARI; natural otherwise). A restoration
        parameter on the edge of its range (a ``q`` driven to 0; an ARA
        or ARI ``rho`` at 1 or 0) has no Wald interval: the likelihood is
        not regular there and its variance is not defined (Self and
        Liang 1987), so it is ``nan`` with a warning that says to use
        ``method="lr"``. The other parameters' Wald bounds are then those
        of the model with the restoration parameter held on the edge (see
        :meth:`covariance`).

        ``method="lr"`` is the profile-likelihood interval on any
        parameter: the values ``psi`` at which twice the drop of the
        log-likelihood maximised with the parameter held at ``psi``, from
        its maximum, stays below the chi-squared(1) quantile
        for the level (Cox and Hinkley 1974, section 9.3; Meeker and
        Escobar 1998, section 8.3), walked out from the estimate to its
        first crossing on each side. A profile with several minima can
        have values outside this interval that the test does not reject:
        a Kijima-II ``alpha`` whose profile has a second minimum as ``q``
        grows without bound (#1739). On the edge of its range the
        restoration parameter's interval is one-sided, from the edge, so a
        one-sided bound towards the edge is the edge itself; where the
        profile does not reach the quantile the bound is the end of the
        range, with a warning that the side is open. The Wald interval
        on the restoration parameter can under-cover in samples of the
        usual size (for a Kijima-I ``q`` of
        0.4 with six units and about 70 failures, a nominal 90% interval
        covered 83% of the time).

        Parameters
        ----------

        name : str
            The parameter to bound; one of :attr:`parameter_names`.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : str, optional
            One of ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` and
            ``'parametric_bootstrap'``.
            ``"wald"`` (the default), the delta method, or ``"lr"``, the
            profile-likelihood interval, as above. ``"bootstrap"``: the
            percentile interval of the parameter refitted (by the same
            family, lifetime distribution, Kijima type and memory) to
            resamples of the systems, each drawn with all its failures
            (Cook and Lawless 2007, section 3.6); ``"bca"``: the BCa
            interval of the same refits, the acceleration from the
            jackknife over the systems. A refit whose restoration
            parameter is on the edge of its range is kept there, as it is
            a draw of the estimator. One system has no case bootstrap:
            its failures are one series, with no independent units to
            resample. ``"parametric_bootstrap"``: the percentile interval
            of the refits to data simulated from the fit (Efron and
            Tibshirani 1993, section 6.5; Davison and Hinkley 1997,
            section 2.2), each item as it was observed (to its close, or
            to its last failure), as the Cramer-von Mises test draws
            them; it is conditional on the model, needs no independent
            units, so one system has it, and needs exact event times
            from new. A draw that cannot be observed as the data were, or
            refitted, is left out and counted in one warning.
        n_boot : int, optional
            The bootstrap's refits. Default 1000.
        random_state : optional
            The bootstrap's seed.

        Returns
        -------

        numpy array
            The confidence bound(s) on the parameter.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> x = np.array([1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2])
        >>> c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1])
        >>> i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
        >>> model = GeneralizedRenewal.fit(x, i, c)
        >>> model.param_cb("q", method="lr").round(3)
        array([0.   , 0.092])
        >>> model.param_cb("q", bound="lower", method="lr").round(3)
        array([0.])
        >>> model.param_cb("alpha").round(3)
        array([1.898, 3.033])
        """
        from surpyval._bootstrap import check_refits
        from surpyval.recurrent.parametric._bounds import (
            bootstrap_cb,
            interval,
        )
        from surpyval.univariate.regression._aliasing import aliased_bound

        method = self._bound_kind("param_cb", method)
        self._check_inference()
        check_alpha_ci(alpha_ci)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        # A coefficient the data cannot determine, in a regression
        aliased = aliased_bound(
            self,
            name,
            bound,
            check=(
                None
                if method in ("wald", "lr")
                else lambda: check_refits(n_boot, random_state)
            ),
        )
        if aliased is not None:
            return aliased
        idx = names.index(name)
        edge = self._edge_value()
        if method == "wald":
            lower, upper = self._parameter_bounds()[idx]
            # (an estimate within 1e-6 of an end of its range is on it, as
            # covariance() has it)
            on_edge = idx == 0 and edge is not None
            return wald_bound_on_support(
                (
                    float(edge)
                    if on_edge and edge is not None
                    else float(self._mle[idx])
                ),
                float(self.covariance()[idx, idx]),
                lower,
                upper,
                alpha_ci,
                bound,
                name=name,
                advice=(
                    "a fit at a local maximum has no other interval for it"
                    if self.maximum == "local maximum"
                    else "method='lr' gives its profile-likelihood interval"
                ),
            )
        self._check_fitted()
        if method == "parametric_bootstrap":
            out = interval(
                self._simulation(),
                lambda model: np.asarray(model.params, dtype=float)[
                    idx : idx + 1
                ],
                self,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                False,
            )
            return np.atleast_1d(out[0])
        if method in ("bootstrap", "bca"):
            out = bootstrap_cb(
                self,
                lambda model: np.asarray(model.params, dtype=float)[
                    idx : idx + 1
                ],
                alpha_ci,
                bound,
                n_boot,
                random_state,
                method == "bca",
                refit=self._refit,
            )
            return np.atleast_1d(out[0])
        from surpyval._likelihood_ratio.profile import profile_bounds

        region = self._lr_region(slopes=True)
        if region.neg_ll_grad is not None:
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                ends = profile_bounds(region, name, alpha_ci, bound)
            if not said and self._stand(idx, ends, alpha_ci, bound):
                return ends
        return profile_bounds(self._lr_region(), name, alpha_ci, bound)

    def _bound_kind(self, name: str, method: Any) -> str:
        """The kind of bound asked of the bound method ``name``, refused
        where this fit's data do not give it."""
        from surpyval.recurrent.parametric._bounds import (
            ONE_SYSTEM,
            ONE_SYSTEM_BCA,
            ONE_SYSTEM_FIX,
            one_system,
        )
        from surpyval.utils.model_data import event_data

        one = event_data(self) is not None and one_system(self)
        simulated = self._parametric_bootstrap_refusal()
        refusals: dict[str, Any] = (
            {
                "bootstrap": (
                    ONE_SYSTEM[0],
                    ONE_SYSTEM_FIX if simulated is None else ONE_SYSTEM[1],
                ),
                "bca": ONE_SYSTEM_BCA,
            }
            if one
            else {}
        )
        if simulated is not None:
            refusals["parametric_bootstrap"] = simulated
        return check_bound_method(
            self,
            name,
            method,
            ("wald", "lr")
            + (() if one else ("bootstrap", "bca"))
            + (("parametric_bootstrap",) if simulated is None else ()),
            **refusals,
        )

    @wald_needs_a_maximum
    def next_failure_sf_cb(
        self,
        x: ArrayLike,
        age: "ArrayLike | None" = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_sf`, the chance that each
        unit runs a further ``x`` from now without a failure, given its
        history.

        The parameters are uncertain, and with them each unit's state (its
        virtual age, or the reduction of its intensity), which is worked
        out again from its failures at every value of them. The bound is on
        the log of the cumulative intensity ahead, so it stays between 0
        and 1:

        - ``"wald"`` (the default): the delta method, from
          :meth:`covariance`. A restoration parameter on the edge of its
          range has no variance, so a unit that has failed has no Wald
          bound then: ``nan``, with a warning.
        - ``"lr"``: the extremes of the chance over the parameters that the
          likelihood-ratio test does not reject (Meeker and Escobar 1998,
          section 8.3). A ``q`` that the data do not bound from above
          (Kijima's or the G1 process's) is taken to its limit.
        - ``"bootstrap"`` and ``"bca"`` (several units) and
          ``"parametric_bootstrap"``: as for :meth:`param_cb`. The refits'
          parameters are read at the histories given.

        Parameters
        ----------
        x : array_like
            Times ahead of now (at least 0).
        age : array_like, optional
            Units that have run this long since new without a failure, in
            place of the fitted data's items.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        method : str, optional
            As above.
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------
        numpy.ndarray
            The shape of :meth:`next_failure_sf`'s result, with a last axis
            of 2 for two-sided bounds.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> x = [1, 3, 6, 9, 10, 2, 5, 11, 4, 8, 12, 15]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
        >>> c = [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
        >>> model = GeneralizedOneRenewal.fit(x, i, c=c)
        >>> model.next_failure_sf(2.0).round(3)
        array([0.904, 0.098, 0.588])
        >>> model.next_failure_sf_cb(2.0).round(3)
        array([[0.387, 0.989],
               [0.   , 0.582],
               [0.093, 0.888]])
        """
        check_alpha_ci(alpha_ci)
        method = self._next_failure_kind(
            "next_failure_sf_cb", alpha_ci, bound, method
        )
        return self._sf_bounds(
            x, age, None, method, alpha_ci, bound, n_boot, random_state
        )

    def _sf_bounds(
        self, x: ArrayLike, age: "ArrayLike | None", Z: Any, *asked: Any
    ) -> np.ndarray:
        """:meth:`next_failure_sf_cb` once what is ``asked`` (the method,
        the level, the side, the refits and their seed) is checked, for
        units given by ``age`` with the covariates ``Z``, if the model has
        some."""
        from surpyval._function_bounds import FROM_HAZARD

        values = self._ahead(x)
        return self._next_failure_bounds(
            lambda model, states, ahead: model._next_failure_hazard(
                states, ahead
            ),
            values,
            [f"{v:g}" for v in np.ravel(values)],
            FROM_HAZARD["sf"],
            None,
            age,
            Z,
            *asked,
        )

    @wald_needs_a_maximum
    def next_failure_qf_cb(
        self,
        p: ArrayLike,
        age: "ArrayLike | None" = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_qf`, the time ahead of now
        by which each unit fails with probability ``p``, given its history
        (its median at ``p=0.5``). A time is a life: its lower bound is the
        cautious one.

        The Wald bound is on the log of the time. The time is infinite
        where the unit fails again with a chance below ``p`` (an ARI model
        on a falling baseline): it has no Wald bound there, ``nan`` with a
        warning, and the other methods can give a finite lower bound with
        an infinite upper one. The rest is as for
        :meth:`next_failure_sf_cb`; the bounds are ``nan`` at ``p`` of 0
        and 1, whose times are 0 and infinite.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedOneRenewal
        >>> x = [1, 3, 6, 9, 10, 2, 5, 11, 4, 8, 12, 15]
        >>> i = [1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
        >>> c = [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
        >>> model = GeneralizedOneRenewal.fit(x, i, c=c)
        >>> model.next_failure_qf(0.5).round(2)
        array([5.24, 0.7 , 2.41])
        >>> model.next_failure_qf_cb(0.5).round(2)
        array([[ 1.96, 14.02],
               [ 0.2 ,  2.42],
               [ 0.86,  6.78]])
        """
        check_alpha_ci(alpha_ci)
        method = self._next_failure_kind(
            "next_failure_qf_cb", alpha_ci, bound, method
        )
        return self._qf_bounds(
            p, age, None, method, alpha_ci, bound, n_boot, random_state
        )

    def _qf_bounds(
        self, p: ArrayLike, age: "ArrayLike | None", Z: Any, *asked: Any
    ) -> np.ndarray:
        """:meth:`next_failure_qf_cb`, as :meth:`_sf_bounds`."""
        from surpyval._function_bounds import time_scale

        values = np.asarray(p, dtype=float)
        outside = warn_outside_unit_interval(values, "next_failure_qf_cb")
        inside = ~outside & (values > 0) & (values < 1)
        values = np.where(inside, values, np.nan)
        now = self._units_after(
            self._histories(age), self._units_covariates(age, Z)
        )
        hat = np.ravel(self._next_gaps(now, np.ravel(values)[None, :]))

        def never(model: Any, states: Any, probs: np.ndarray) -> np.ndarray:
            # (how far the most that can build up is below what p takes: it
            # stops where the intensity falls to 0, however late that is)
            late = float(np.max(states.now)) * 4.0 ** np.arange(-9, 100)
            grown = model._next_failure_hazard(states, late)
            # (nan where the parameters are past what can be calculated)
            most = np.fmax.reduce(grown, axis=1, keepdims=True)
            return 1.0 + most / np.log1p(-probs[None, :])

        return self._next_failure_bounds(
            lambda model, states, probs: model._next_gaps(
                states, probs[None, :]
            ),
            values,
            [f"p = {v:g}" for v in np.ravel(values)],
            time_scale(asked[0], hat),
            never,
            age,
            Z,
            *asked,
        )

    def _next_failure_kind(
        self, name: str, alpha_ci: float, bound: str, method: Any
    ) -> str:
        """The checks of a bound method on the next failure, and its
        ``method``."""
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._bound_kind(name, method)
        self._check_inference()
        warn_past_tested(alpha_ci, method, depth=1)
        return method

    def _next_failure_bounds(
        self,
        ahead_of: Any,
        values: np.ndarray,
        names: list[str],
        scale: Any,
        past: Any,
        age: "ArrayLike | None",
        Z: Any,
        method: str,
        alpha_ci: float,
        bound: str,
        n_boot: int,
        random_state: Any,
    ) -> np.ndarray:
        """The bounds of ``ahead_of(model, states, values)``, a row a unit,
        with each unit's state worked out again from its failures at every
        value of the parameters (and ``past``, in the same way, of
        :func:`~surpyval._function_bounds.function_bounds`)."""
        from surpyval._function_bounds import Source, function_bounds
        from surpyval.recurrent.parametric._bounds import (
            bootstrap_cb,
            interval,
        )

        flat = np.ravel(values)
        histories = self._histories(age)
        covariates = self._units_covariates(age, Z)
        units = len(histories[2])

        def read(of: Any) -> Any:
            def value(params: np.ndarray, at: np.ndarray) -> np.ndarray:
                try:
                    model = self.with_params(params)
                except ValueError:
                    return np.full(at.size, np.nan)
                rows = of(
                    model, model._units_after(histories, covariates), flat
                )
                return np.ravel(rows)[at]

            return value

        def region() -> Any:
            self._check_fitted()
            return self._lr_region()

        def resampled(values: Any, estimate: np.ndarray, asked: Any) -> Any:
            self._check_fitted()

            def of(model: Any) -> np.ndarray:
                return values(np.asarray(model.params, dtype=float))

            level = asked.alpha_ci, asked.bound, asked.n_boot
            if asked.method != "parametric_bootstrap":
                return bootstrap_cb(
                    self,
                    of,
                    *level,
                    asked.random_state,
                    asked.method == "bca",
                    refit=self._refit,
                )
            return interval(
                self._simulation(),
                of,
                self,
                *level,
                asked.random_state,
                False,
                names=asked.names,
            )

        every = np.arange(units * flat.size)
        labels = [f"unit {u} at {v}" for u in range(units) for v in names]

        def bounds(source: Any, level: float, side: str, at: Any) -> Any:
            # (of the values at the positions ``at``)
            value, gone = read(ahead_of), None if past is None else read(past)
            return function_bounds(
                source,
                lambda params, k: value(params, at[k]),
                at.size,
                scale.of(at),
                method,
                level,
                side,
                n_boot,
                random_state,
                [labels[k] for k in at],
                (
                    None
                    if gone is None
                    else lambda params, k: gone(params, at[k])
                ),
            )

        out = bounds(
            Source(self.params, self.covariance, region, resampled),
            alpha_ci,
            bound,
            every,
        )
        if method == "lr":

            def reached(params: np.ndarray) -> bool:
                # (a state past the largest number predicts nothing)
                states = self.with_params(params)._units_after(
                    histories, covariates
                )
                return bool(np.isfinite([states.age, states.scale]).all())

            out = self._with_far_ends(out, bounds, reached, alpha_ci, bound)
        last = out.shape[1:]
        if values.ndim == 0:
            return out.reshape((units,) + last)
        return out.reshape((units, flat.size) + last)

    def _with_far_ends(
        self,
        out: np.ndarray,
        bounds: Any,
        reached: Any,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        """The likelihood-ratio ends ``out`` of a function, with those far
        out along a restoration parameter that the data hardly bound.

        A ``q`` without an upper end has a limit: with Kijima's repairs a
        constant rate before a unit's first failure and others after it, as
        the lifetime's shape goes to 1. Its likelihood is finite, but it is
        come to as ``1 / log(q)``, too slowly for a search, and an end can
        lie anywhere on the way. So the ends are found again with ``q`` held
        at values further and further out, at what each leaves of the
        critical value, and about the furthest of them by the tops of
        parabolas in ``log(q)``. Where that is the last value the end is
        carried on to the limit."""
        from surpyval._function_bounds import Source
        from surpyval._likelihood_ratio.search import critical_value
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        critical, fit = critical_value(alpha_ci, bound), self._neg_ll_at_fit()
        held = {0} | set(np.flatnonzero(~self._estimated()).tolist())
        # (both sides of the bound are of one region at each q)
        regions: dict[tuple, Any] = {}

        def region_at(q: float, at: Any) -> Any:
            key = (float(q), np.asarray(at, dtype=float).tobytes())
            if key not in regions:
                regions[key] = LikelihoodRegion(
                    lambda theta: float(self._neg_ll(theta)),
                    np.r_[q, at],
                    list(self.parameter_names),
                    self._parameter_bounds(),
                    held,
                    self._covariance_at(np.r_[q, at], held),
                )
            return regions[key]

        def ends(q: float, neg_ll: float, at: Any, side: str, k: Any) -> Any:
            """The ends of the values ``k`` on one ``side`` at ``q``, the
            other parameters' best there ``at``."""
            left = critical - 2.0 * (neg_ll - fit)
            if not left > 0.0:
                return np.full(k.size, np.nan)
            source = Source(
                np.r_[q, at], self.covariance, lambda: region_at(q, at)
            )
            return np.asarray(bounds(source, norm.sf(left**0.5), side, k))

        far, ended = [], True
        with ignoring_warnings(), np.errstate(all="ignore"):
            for q, neg_ll, params in self._far_repairs():
                at = np.nan_to_num(params)
                if critical <= 2.0 * (neg_ll - fit):
                    ended = False
                    break
                if not reached(np.r_[q, at]):
                    break
                far.append((q, neg_ll, at))
            # (of the values past 1e4 the last two, for the limit)
            if far and far[-1][0] > 1e4:
                far = [v for v in far[:-2] if v[0] <= 1e4] + far[-2:]
            if len(far) < 3:
                return out
            wide = out.reshape(len(out), -1).copy()
            sides = ("lower", "upper") if bound == "two-sided" else (bound,)
            every = np.arange(len(out))
            for column, side in enumerate(sides):
                sign = -1.0 if side == "lower" else 1.0
                found = sign * np.array([ends(*v, side, every) for v in far])
                for k in range(len(out)):

                    def at_q(q: float, near: Any, k: int = k) -> tuple:
                        neg_ll, at = self._restricted_maximum(q, [near])
                        at = np.nan_to_num(at)
                        one = ends(q, neg_ll, at, side, np.array([k]))
                        return (q, neg_ll, at), sign * float(one[0])

                    most = _furthest_along(far, found[:, k], ended, at_q)
                    wide[k, column] = sign * np.fmax(
                        sign * wide[k, column], most
                    )
        return wide.reshape(out.shape)

    def _covariance_at(self, params: np.ndarray, held: set) -> Any:
        """The inverse of the information at the best ``params`` with those
        at ``held`` kept as they are, ``nan`` in their rows, for the scale of
        a search about them (it took twice the likelihoods to find its way
        without); ``None`` where the information is not positive definite."""
        free = np.array([j for j in range(params.size) if j not in held])

        def neg_ll(others: np.ndarray) -> float:
            whole = params.copy()
            whole[free] = others
            return float(self._neg_ll(whole))

        out = np.full((params.size, params.size), np.nan)
        try:
            H = scale_free_hessian(neg_ll, params[free])
            np.linalg.cholesky(H)
            out[np.ix_(free, free)] = np.linalg.inv(H)
        except (np.linalg.LinAlgError, ValueError):
            return None
        return out

    def _far_repairs(self) -> list:
        """``(q, neg_ll, params)`` of the fits with the restoration
        parameter held ever further out, to where the likelihood can be
        had, each searched from the one before; none where its range has an
        upper end. Kept on the model by its parameters."""
        if self._restoration_bounds[1] is not None:
            return []
        point = np.asarray(self._mle, dtype=float).tobytes()
        kept = self.__dict__.get("_far_repairs_kept")
        if kept is not None and kept[0] == point:
            return kept[1]
        fit = self._neg_ll_at_fit()
        out: list = []
        start = self._mle_values()[1:]
        for q in _FAR_REPAIRS:
            if q <= 2.0 * abs(self.restoration):
                continue
            neg_ll, params = self._restricted_maximum(q, [start])
            # (further off than any level asked for)
            if not np.isfinite(neg_ll) or neg_ll - fit > 50.0:
                break
            out.append((q, neg_ll, params))
            start = np.nan_to_num(params)
        self.__dict__["_far_repairs_kept"] = (point, out)
        return out

    def _neg_ll_at_fit(self) -> float:
        return float(self._neg_ll(self._mle_values()))

    def _simulation(self) -> Any:
        """The parametric bootstrap's draw: the items' histories simulated
        from the fit, and the model refitted to them."""
        from surpyval._bootstrap import Simulation
        from surpyval.recurrent.diagnostics import renewal_resimulation

        return Simulation(
            renewal_resimulation(self),
            lambda d: self._fitter._refit(self, d),
        )

    def _parametric_bootstrap_refusal(self) -> Any:
        """Why ``method='parametric_bootstrap'`` is not offered, with what
        to use; ``None`` where it is (a maximum-likelihood fit to exact
        event times, each item watched from new)."""
        from surpyval.recurrent import diagnostics

        data = event_data(self)
        if data is None or getattr(self, "how", "MLE") != "MLE":
            return (
                "it simulates the fit's data again and refits it, and this "
                "model holds no data fitted by maximum likelihood",
                "method='wald'",
            )
        try:
            diagnostics.validate_diagnostic_data(data, "It")
        except ValueError as err:
            return (
                "it simulates the data again event by event, and "
                + str(err)[0].lower()
                + str(err)[1:].rstrip("."),
                "method='wald' or method='lr'",
            )
        tl = np.asarray(getattr(data, "tl", 0.0), dtype=float)
        if np.any(np.isfinite(tl) & (tl > 0)):
            return (
                "it simulates each item from new, and some items entered "
                "observation late (left truncation)",
                "method='wald' or method='lr'",
            )
        return None

    def _refit(self, data: Any) -> "RenewalModel":
        """The model refitted to ``data`` (an ``EventHistoryData``) by its
        family, with the same lifetime distribution (or ARI baseline),
        Kijima type and memory: a bootstrap refit."""
        import surpyval.recurrent as recurrent

        family = self._family()
        fitter = getattr(recurrent, family)
        options: dict[str, Any] = (
            {"baseline": self.model.dist}
            if family == "ARI"
            else {"dist": self.model.dist}
        )
        if family == "GeneralizedRenewal":
            options["kijima"] = self.kijima_type
        if family in ("ARA", "ARI"):
            options["m"] = self.m
        return fitter.fit(data, **options)

    def _neg_ll_slopes(self) -> "Callable[[np.ndarray], np.ndarray] | None":
        """The slopes of the negative log-likelihood where the fit's own
        search has them written by hand (``value_and_grad``), else
        ``None``."""
        neg_ll = self._neg_ll
        if isinstance(neg_ll, Rebuilt):
            neg_ll = neg_ll._function()
        both = getattr(neg_ll, "value_and_grad", None)
        if both is None:
            return None

        ends = np.array(
            [
                (-np.inf if lo is None else lo, np.inf if hi is None else hi)
                for lo, hi in self._parameter_bounds()
            ]
        ).T

        def slopes(theta: np.ndarray) -> np.ndarray:
            value, found = both(theta)
            if not np.isfinite(value):
                # (none where there is no likelihood)
                return np.full(len(theta), np.nan)
            # The likelihood is level along a parameter so near an end of its
            # range that all of the way there changes it by less than its
            # round-off: followed, a slope of that size sent the searches from
            # a q of 3e-16 down its log without end
            way = np.where(found > 0, theta - ends[0], ends[1] - theta)
            with np.errstate(invalid="ignore"):
                level = np.abs(found) * way < _LEVEL * max(1.0, abs(value))
            return np.where(level, 0.0, found)

        return slopes

    def _stand(
        self, idx: int, ends: np.ndarray, alpha_ci: float, bound: str
    ) -> bool:
        """Whether the ``ends`` of parameter ``idx``, found with the slopes,
        are finite and no amount of repair gives a higher likelihood at one.

        A profile can have two branches, of a repair that changes little and
        of one far out. The slopes keep a search on the one it is on, and it
        crossed the critical value there where the other was still below. So
        the profile is solved again at each end from other repairs."""
        from surpyval._likelihood_ratio.search import critical_value

        if not np.all(np.isfinite(ends)):
            return False
        most = self._neg_ll_at_fit() + critical_value(alpha_ci, bound) / 2.0
        limits = [
            (-np.inf if lo is None else lo, np.inf if hi is None else hi)
            for lo, hi in self._parameter_bounds()
        ]
        inside = [v for v in np.ravel(ends) if limits[idx][0] < v]
        inside = [v for v in inside if v < limits[idx][1]]
        both = self._neg_ll._function().value_and_grad
        fit = np.asarray(self._mle_values(), dtype=float)
        # The coordinates: logs of what is positive, the logit of a rho
        kinds = [
            "logit" if hi < np.inf else "log" if lo == 0 else "own"
            for lo, hi in limits
        ]

        def natural(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            theta, slope = np.array(u), np.ones(u.size)
            for j, kind in enumerate(kinds):
                if kind != "own":
                    theta[j] = np.exp(min(u[j], 700.0))
                    slope[j] = theta[j]
                if kind == "logit":
                    theta[j] = 1.0 / (1.0 + np.exp(-u[j]))
                    slope[j] = theta[j] * (1.0 - theta[j])
            return theta, slope

        def least(u: np.ndarray, free: list[int]) -> tuple[float, np.ndarray]:
            def at(v: np.ndarray) -> tuple[float, np.ndarray]:
                w = np.array(u)
                w[free] = v
                theta, slope = natural(w)
                value, found = both(theta)
                if not (np.isfinite(value) and np.all(np.isfinite(found))):
                    return 1e300, np.zeros(len(free))
                return float(value), (found * slope)[free]

            found = minimize(at, u[free], jac=True, method="L-BFGS-B")
            out = np.array(u)
            out[free] = found.x
            return float(found.fun), out

        repairs = np.log([1e-9, 0.1, 1.0, 10.0, 1e3, 1e6, 1e12])
        if kinds[0] == "logit":
            repairs = np.array([-20.0, -1.0, 1.0, 20.0])
        # (a q of the G1 process can be below 0: in its own units)
        if kinds[0] == "own":
            repairs = np.array([-0.5, 0.0, 0.5, 1.0, 5.0])
        held = set(np.flatnonzero(~self._estimated()).tolist())
        free = [j for j in range(fit.size) if j not in held and j != idx]
        with np.errstate(all="ignore"):
            for end in inside:
                theta = np.array(fit)
                theta[idx] = end
                u = np.array(
                    [
                        (
                            np.log(max(v, 1e-300))
                            if kind == "log"
                            else (
                                np.log(max(v, 1e-12) / max(1.0 - v, 1e-12))
                                if kind == "logit"
                                else v
                            )
                        )
                        for v, kind in zip(theta, kinds)
                    ]
                )
                for repair in repairs if 0 in free else [u[0]]:
                    start = np.array(u)
                    start[0] = repair
                    rest = [j for j in free if j != 0]
                    if rest:
                        _, start = least(start, rest)
                    value, _ = least(start, free) if free else (np.inf, u)
                    if value < most - 1e-6:
                        return False
        return True

    def _lr_region(self, slopes: bool = False) -> Any:
        """The likelihood-ratio searches over every parameter of the fit
        (``LikelihoodRegion``), kept on the model while its parameters
        are as they are. With ``slopes`` they take the likelihood's own
        where it has them, as a parameter's bounds do; a function's take
        differences of both (its own is most of the work, and with the
        likelihood's slopes alone some of its ends were 2e-7 short)."""
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        if self.maximum == "local maximum":
            raise ValueError(
                f"There is no likelihood-ratio bound here: {_NOT_THE_BEST}. "
                "Use method='wald' (the bounds about this peak) or a "
                "bootstrap."
            )
        point = np.asarray(self._mle, dtype=float).tobytes()
        regions = self.__dict__.setdefault("_lr_region_kept", {})
        kept = regions.get(slopes)
        if kept is not None and kept.point == point:
            return kept
        with ignoring_warnings():
            cov = self.covariance()
        neg_ll = self._neg_ll
        region = LikelihoodRegion(
            lambda theta: float(neg_ll(theta)),
            self._mle_values(),
            list(self.parameter_names),
            self._parameter_bounds(),
            # (an aliased coefficient, held at 0 as the fit holds it)
            set(np.flatnonzero(~self._estimated()).tolist()),
            cov,
            point=point,
            neg_ll_grad=self._neg_ll_slopes() if slopes else None,
        )
        regions[slopes] = region
        return region

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches,
        which are rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_region_kept", None)
        state.pop("_far_repairs_kept", None)
        return state

    def _profile_ll(self, value: float) -> float:
        """The profile log-likelihood at restoration parameter ``value``:
        the likelihood maximised over the other parameters with it held
        there (``-inf`` if that fails). Kept on the model by value."""
        cache = self.__dict__.setdefault("_profile_cache", {})
        if value in cache:
            return cache[value][0]
        starts = [self._mle_values()[1:]]
        if cache:
            # The nearest value's maximum is the best start.
            near = min(cache, key=lambda v: abs(v - value))
            if np.all(np.isfinite(cache[near][1])):
                starts.insert(0, cache[near][1])
        fun, params = self._restricted_maximum(value, starts)
        cache[value] = (-fun, params)
        return -fun

    def _edge_note(self, table: pd.DataFrame) -> str:
        """A note when the restoration parameter has no standard error:
        at the edge of its range (a ``q`` driven to 0), or where the
        likelihood has lost its curvature."""
        name = self._restoration_param_name
        est, se = table.loc[name, ["estimate", "se"]].to_numpy()
        if np.isfinite(se):
            return ""
        if self._restoration_at_edge() and self.maximum == "local maximum":
            note = (
                f"Note: {name} = {est:.4g} is at the edge of its range, so it "
                "has no standard error, and no interval at a local maximum; "
                f"the others' are Wald intervals with {name} held there."
            )
        elif self._restoration_at_edge():
            note = (
                f"Note: {name} = {est:.4g} is at the edge of its range, "
                "so it has no standard error. Its interval is the "
                "profile-likelihood one, from the edge; the others' are "
                f"Wald intervals with {name} held there."
            )
        else:
            note = (
                f"Note: {name} = {est:.4g} is where the likelihood's "
                "curvature is lost, so it has no standard error or "
                "interval."
            )
        return textwrap.fill(note, width=70, subsequent_indent="      ")

    def _repair_line(self) -> str:
        """The repair tests' conclusion as the printed model shows it,
        with the two p-values. Never raises: a test that cannot be run
        is reported as not available."""
        if self.maximum == "local maximum":
            return textwrap.fill(
                f"Repair test: not available ({_NOT_THE_BEST})",
                width=70,
                subsequent_indent="      ",
            )
        try:
            result = self.repair_test()
        except Exception as error:  # pragma: no cover - defensive
            text = f"Repair test: not available ({error})"
        else:
            p_values = "; ".join(
                f"{t.parameter} = {t.value:g}: p = {t.p_value:.3g}"
                for t in (result.perfect, result.minimal)
                if t is not None and t.available
            )
            text = "Repair test: " + result.conclusion
            if p_values:
                text += f" (LR tests, {p_values})"
        return textwrap.fill(text, width=70, subsequent_indent="      ")

    def repair_test(self, alpha_ci: float = 0.05) -> RepairTestResult:
        """
        The likelihood-ratio tests of the fitted repair quality against
        perfect repair ("as good as new") and minimal repair ("as bad as
        old").

        Each test refits the model with the restoration parameter held at
        that kind of repair and refers twice the difference in
        log-likelihood to a chi-squared distribution with one degree of
        freedom:

        - perfect repair: ``q = 0`` for the generalized (Kijima) and G1
          renewal processes, ``rho = 1`` for ARA -- an ordinary renewal
          process, the distribution fitted to the times between failures.
          ARI has no as-good-as-new repair; its ``rho = 1``, which removes
          all the intensity at each failure (the most an ARI repair can),
          is tested in its place and called maximal repair.
        - minimal repair: ``q = 1``, ``rho = 0`` -- the non-homogeneous
          Poisson process whose cumulative intensity is the lifetime
          distribution's cumulative hazard (the Crow-AMSAA power law for a
          Weibull), or ARI's baseline intensity. The G1 process has no
          minimal repair (its ``q`` scales the times between failures
          geometrically), so it has the perfect-repair test only.

        Where the value tested is on the edge of the parameter's range --
        the Kijima ``q = 0`` (``q >= 0``), and ``rho = 0`` and ``rho = 1``
        (``0 <= rho <= 1``) -- the statistic is a 50:50 mixture of
        chi-squared(0) and chi-squared(1) under the hypothesis, so the
        p-value is half the chi-squared(1) tail (Self and Liang, 1987),
        and 1 when the statistic is 0. The G1 ``q = 0`` and the Kijima
        ``q = 1`` are inside the range: the full chi-squared(1) tail.

        At level ``alpha_ci`` the conclusion is "not determined" when
        neither hypothesis is rejected (the data are consistent with
        both), "consistent with" the one not rejected when only the other
        is, and where the estimate lies (between perfect and minimal
        repair, or worse than minimal repair) when both are.

        The refits are made the first time the model is printed or this
        is called, and kept on the model. If a refit fails, its test is
        reported as not available (one warning) rather than raising.

        Parameters
        ----------
        alpha_ci : float, optional
            The significance level of the conclusion. Default 0.05.

        Returns
        -------
        RepairTestResult
            The two tests (``perfect`` and ``minimal``, each a
            :class:`RestrictedRepairFit` with the restricted fit, the
            statistic, its degrees of freedom and p-value) and the
            ``conclusion``.

        Raises
        ------
        ValueError
            For a model with no likelihood (built from parameters or
            restored from a dict).

        Notes
        -----
        At a fit whose ``maximum`` is ``"local maximum"`` neither test is
        available (``nan``, with one warning): the likelihood has no highest
        value to take the ratio from.

        Examples
        --------
        Eight systems simulated under minimal repair: the fitted ``q`` is
        far from 1, but the test finds no evidence against minimal
        repair, and rejects perfect repair:

        >>> import numpy as np
        >>> from surpyval.recurrent import GeneralizedRenewal
        >>> rng = np.random.default_rng(8)
        >>> rows = []
        >>> for k in range(8):
        ...     T = rng.uniform(6000, 12000)
        ...     N = rng.poisson(2e-4 * T**1.35)
        ...     ts = np.sort(T * rng.random(N) ** (1 / 1.35))
        ...     rows += [(h, k, 0) for h in ts] + [(T, k, 1)]
        >>> x, i, c = map(np.array, zip(*rows))
        >>> model = GeneralizedRenewal.fit(x, i, c)
        >>> round(float(model.q), 2)
        2.63
        >>> test = model.repair_test()
        >>> round(test.minimal.statistic, 3), round(test.minimal.p_value, 3)
        (0.398, 0.528)
        >>> test.perfect.p_value < 1e-8
        True
        >>> test.conclusion
        'consistent with minimal repair; perfect repair rejected'
        """
        self._check_fitted()
        values = _REPAIR_VALUES.get(self.kind)
        if values is None:
            raise ValueError(
                f"The {self.kind} model has no repair values to test."
            )
        perfect, minimal = self._repair_fits()
        estimate = float(self.restoration)
        return RepairTestResult(
            kind=self.kind,
            parameter=self._restoration_param_name,
            estimate=estimate,
            log_likelihood=self.log_likelihood,
            perfect=perfect,
            minimal=minimal,
            alpha_ci=alpha_ci,
            conclusion=_repair_conclusion(
                perfect,
                minimal,
                estimate,
                values["label"],
                alpha_ci,
            ),
        )

    def _repair_fits(
        self,
    ) -> "tuple[RestrictedRepairFit, RestrictedRepairFit | None]":
        """The restricted refits of :meth:`repair_test`, made once and kept
        on the model (they do not depend on ``alpha_ci``). One warning if
        any failed."""
        cached = getattr(self, "_repair_fit_cache", None)
        if cached is not None:
            return cached
        values = _REPAIR_VALUES[self.kind]
        perfect = self._restricted_fit(
            "perfect", values["perfect"], values["label"] + " repair"
        )
        minimal = (
            None
            if values["minimal"] is None
            else self._restricted_fit(
                "minimal", values["minimal"], "minimal repair"
            )
        )
        failed = [f for f in (perfect, minimal) if f is not None and f.message]
        if failed:
            from surpyval.utils.warnings import caller_stacklevel

            warnings.warn(
                "The repair test is not available: {}. The other "
                "results of the fit are unaffected.".format(
                    "; ".join(dict.fromkeys(f.message for f in failed))
                ),
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        self._repair_fit_cache = (perfect, minimal)
        return perfect, minimal

    def _restricted_starts(self, which: str) -> "list[np.ndarray]":
        """Starting values of the distribution's parameters for the fit
        with the restoration parameter held at ``which`` repair: the full
        fit's, and that restricted model's own fit where the family has
        one (the distribution fitted to the times between failures for a
        renewal process, the plain NHPP fit of an ARI baseline), or the
        fit to the times to first failure."""
        starts = [np.asarray(self._mle[1:], dtype=float)]
        fitter = getattr(self, "_fitter", None)
        data = event_data(self)
        dist = self.model.dist
        if fitter is None or data is None:
            return starts
        ari = self._dist_label == "Baseline Intensity"
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                if ari and which == "minimal":
                    extra = fitter._initial_baseline_params(data, dist)
                elif ari:
                    extra = None
                elif which == "perfect":
                    extra = fitter._renewal_dist_params(data, dist)
                else:
                    extra = fitter._initial_dist_params(data, dist)
        except Exception:
            extra = None
        if extra is not None:
            extra = np.asarray(extra, dtype=float)
            if extra.shape == starts[0].shape and np.all(np.isfinite(extra)):
                starts.append(extra)
        return starts

    def _restricted_maximum(
        self, value: float, starts: "list[np.ndarray]"
    ) -> "tuple[float, np.ndarray]":
        """The minimum of the negative log-likelihood with the restoration
        parameter held at ``value``, over the other parameters searched
        from each of ``starts``, and where it is; ``(inf, nan)`` if no
        search reached a finite value."""
        bounds = self._parameter_bounds()[1:]

        def to_free(p: np.ndarray) -> np.ndarray:
            out = np.array(p, dtype=float)
            for k, (lo, hi) in enumerate(bounds):
                if lo is not None and hi is not None:
                    u = (out[k] - lo) / (hi - lo)
                    out[k] = np.log(u / (1 - u))
                elif lo is not None:
                    out[k] = np.log(out[k] - lo)
                elif hi is not None:
                    out[k] = np.log(hi - out[k])
            return out

        def from_free(z: np.ndarray) -> np.ndarray:
            out = np.array(z, dtype=float)
            for k, (lo, hi) in enumerate(bounds):
                if lo is not None and hi is not None:
                    out[k] = lo + (hi - lo) / (1 + np.exp(-out[k]))
                elif lo is not None:
                    out[k] = lo + np.exp(out[k])
                elif hi is not None:
                    out[k] = hi - np.exp(out[k])
            return out

        def restricted(z: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                try:
                    v = float(self._neg_ll(np.r_[value, from_free(z)]))
                except (ValueError, ArithmeticError):
                    return np.inf
            return v if np.isfinite(v) else np.inf

        best = None
        # The searches' own warnings (an overflowing trial point, a line
        # search that stops short) are not the user's.
        with ignoring_warnings(), np.errstate(all="ignore"):
            for start in starts:
                z0 = to_free(start)
                if not np.isfinite(restricted(z0)):
                    continue
                res = minimize(restricted, z0, method="Nelder-Mead")
                polish = minimize(restricted, res.x, method="BFGS")
                if polish.fun < res.fun:
                    res = polish
                if np.isfinite(res.fun) and (
                    best is None or res.fun < best.fun
                ):
                    best = res
        if best is None:
            return np.inf, np.full(len(bounds), np.nan)
        return float(best.fun), from_free(best.x)

    def _restricted_fit(
        self, which: str, value: float, hypothesis: str
    ) -> RestrictedRepairFit:
        """Maximise the likelihood with the restoration parameter held at
        ``value`` and test the full fit against it (see
        :meth:`repair_test`)."""
        name = self._restoration_param_name
        mle = self._mle_values()
        lower, upper = self._restoration_bounds
        boundary = value == lower or value == upper
        why = (
            f"the likelihood with {name} = {value:g} "
            f"({hypothesis}) could not be maximised"
        )
        fun, best_params = np.inf, mle
        if self.maximum == "local maximum":
            why = _NOT_THE_BEST
        else:
            fun, best_params = self._restricted_maximum(
                value, self._restricted_starts(which)
            )
        ll_full = -float(self._neg_ll(mle))
        if not np.isfinite(fun):
            nan_params = np.full(mle.size, np.nan)
            nan_params[0] = value
            return RestrictedRepairFit(
                hypothesis,
                name,
                value,
                nan_params,
                np.nan,
                np.nan,
                1,
                np.nan,
                boundary,
                message=why,
            )
        ll_restricted = -float(fun)
        # The restricted model is nested: its maximum cannot exceed the
        # full one's except by the optimisers' tolerance, and a difference
        # within that tolerance either way is 0 (the restricted fit is the
        # full one). It matters at a boundary, where the p-value jumps from
        # 1 at a statistic of 0 to 0.5 just above it: a perfect-repair fit
        # (rho = 1 estimated) gave 1.1e-13 on some CPUs, so p = 0.5.
        stat = 2.0 * (ll_full - ll_restricted)
        if stat <= 1e-9 * max(1.0, abs(ll_full)):
            stat = 0.0
        p = float(chi2.sf(stat, 1))
        if boundary:
            # Self and Liang (1987): a 50:50 mixture of chi2(0) and chi2(1).
            p = 0.5 * p if stat > 0 else 1.0
        return RestrictedRepairFit(
            hypothesis,
            name,
            value,
            np.r_[value, best_params],
            ll_restricted,
            stat,
            1,
            p,
            boundary,
        )
