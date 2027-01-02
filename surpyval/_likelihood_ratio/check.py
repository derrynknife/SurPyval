"""The check of a likelihood-ratio bound after its search.

A side's search (``_PsiBoundSearch.solve_side``) returns the most extreme
point of the likelihood region it found. The check asks whether that is
the region's extreme near the point: probes step from the point along the
directions the constraints active there (the deviance at the critical
value, the model's support, the faces of the parameters' box) leave
open, take each step back into the region, and chain the steps that move
the function further out. A probe that ends at a point of the region
where the function is beyond the bound by more than the searches' own
tolerance (``_lr_hair``, the hair ``checks_out`` tests) is a witness that
the bound falls short: a function's search goes on from it
(``_PsiBoundSearch._gone_on``, #2470) and what it comes to is checked
again. Where the last answer is not confirmed the side is unsettled, and
its bound warns (``warn_unsettled``). (Up to 0.37 a witness changed
nothing but the warning: the maintainer, 19 Dec 2026, for 0.34.)

A bound is confirmed only where the check ran and found no witness
(``side_confirmed``). Where it cannot run -- no point of the region is
found at the bound, the function's gradient there is not finite, or the
model's likelihood fails in a way the check does not expect -- the bound
is not confirmed, and warns: every likelihood-ratio bound is checked or
warned (the maintainer, 19 Dec 2026). The check never raises into the
call it checks: a bound that is returned without it is returned with it.
Where the search left no point at its answer (an answer read off the
walk of the function's profile), the point is found as the least
deviance at which the function takes the bound's value (``_point_on``).

A parameter's profile bound (``param_cb``) is checked the same way
(``parameter_side_confirmed``), with the parameter as the function.

At a one-sided level of one half the critical value is 0 and the region
is the fit itself (#1698): nothing is probed, and the bound is compared
with the fit (``_beyond_the_fit``).

Only a point of the region counts: a probe that cannot take its step back
into the region finds nothing. The function's gradient alone is not
evidence: at an interior stationary point found to an optimiser's
tolerance (an Exponential[offset]'s ``df(13)`` upper bound) it is not 0,
but no point of the region beyond the hair exists. So a bound warns only
where a point that beats it is shown, or where the check cannot run.

The check runs on a copy of the search's state (``_side_state``), so that
the points it evaluates are not taken up by the other side's search, and
a bound that it confirms is as it was without it, bit for bit.

The warning names the bound as the caller asked for it and what to use
instead on the fit in hand. A bound method that asks for another
quantity's bound and maps it (a lower bound on an MTBF is the reciprocal
of an upper bound on the intensity) says so with ``bound_as_asked``, and a
model family names its own alternatives with it (``instead``), so a
warning never names a method the fit does not offer.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.optimize import minimize, nnls

from surpyval._likelihood_ratio.search import (
    _LR_FD_FINE,
    _LR_FD_STEP,
    _LR_NOISE,
    _LR_SHORT,
    _lr_hair,
    central_gradient,
    central_jacobian,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

# How much further out (relative to psi, beyond 1e-6) one probe's step
# must move the function for the probes to chain on from it.
_PROBE_GAIN = 1e-8
# A constraint of the model's support is active where it is within this
# distance of 0 in the search coordinates over their Wald standard errors
# (to first order: its value over the length of its gradient).
_ACTIVE = 1e-4
# The most probe steps chained from the bound's point.
_PROBE_CHAIN = 32
# The relative step lengths a probe tries along each direction.
_PROBE_STEPS = (1e-2, 1e-4, 1e-6)

# What a warning says to use where nothing names the fit's alternatives:
# no method by name, as not every bound method offers the same ones.
_INSTEAD = (
    "Check it with another of the methods this bound method offers (a "
    "method it does not offer is refused, naming those it does)"
)

# The bound as the caller asked for it, and what to use instead on the
# fit in hand, where a caller says (``bound_as_asked``).
_ASKED: ContextVar[dict[str, Any] | None] = ContextVar(
    "surpyval_lr_bound_asked", default=None
)


class Unchecked(Exception):
    """The check could not be run on a bound (``check_side``)."""


@contextmanager
def bound_as_asked(
    bound: str | None = None,
    instead: str | None = None,
    alpha_ci: float | None = None,
) -> Iterator[None]:
    """Within it, a likelihood-ratio warning names ``bound``, the side
    the user asked for, and says to use ``instead``. The outermost says
    what the user asked: a bound method that maps another's bound (a
    lower bound on an MTBF is an upper bound on the intensity, so it asks
    ``iif_cb`` for its upper bound) gives the side it was asked for, and
    the side it asks for inside does not replace it. ``instead`` is what
    runs on the fit in hand (``method='parametric_bootstrap'`` on one
    system's growth fit, where ``method='bootstrap'`` is refused), from
    the model family that knows it; ``alpha_ci`` the level asked for,
    for a warning whose caller does not have it (a parameter's side,
    ``parameter_side_confirmed``)."""
    outer = _ASKED.get()
    asked: dict[str, Any] = dict(outer or {})
    if bound is not None and "bound" not in asked:
        asked["bound"] = bound
    if instead is not None and "instead" not in asked:
        asked["instead"] = instead
    if alpha_ci is not None and "alpha_ci" not in asked:
        asked["alpha_ci"] = alpha_ci
    token = _ASKED.set(asked)
    try:
        yield
    finally:
        _ASKED.reset(token)


def asked_bound(bound: str | None) -> str | None:
    """``bound``, or the side the user asked for where a caller said
    (``bound_as_asked``)."""
    try:
        asked = _ASKED.get()
        return asked.get("bound", bound) if asked else bound
    except Exception:
        return bound


def instead_text(instead: str | None = None) -> str:
    """What a warning says to use: what the outermost caller said runs on
    the fit the user holds (``bound_as_asked``: a competing-risks model
    whose cause model computes the bound offers the bootstrap, not the
    cause model's ``coverage_check``), else ``instead``, the model
    searched's own, else no method by name."""
    try:
        asked = _ASKED.get()
        if asked and "instead" in asked:
            return str(asked["instead"])
    except Exception:
        pass
    if instead is not None:
        return instead
    return _INSTEAD


def side_text(alpha_ci: float | None, bound: str | None) -> str:
    """The level and the side of a warning, as the user asked for them:
    the outermost caller's (``bound_as_asked``), where one says, before
    ``alpha_ci`` and ``bound``, the searches' own (a cure model's
    two-sided upper end is infinite, and its lower end is searched as
    the one-sided bound at ``alpha_ci / 2``)."""
    bound = asked_bound(bound)
    try:
        asked_alpha = (_ASKED.get() or {}).get("alpha_ci")
    except Exception:
        asked_alpha = None
    if asked_alpha is not None:
        alpha_ci = asked_alpha
    at = "" if alpha_ci is None else f" at alpha_ci={alpha_ci:g}"
    if bound == "two-sided":
        at += " (one or both sides of the two-sided bound)"
    elif bound is not None:
        at += f" (the {bound} bound)"
    return at


#: The words by which a warning of ``warn_unsettled`` is known (a
#: discrete quantile's band gathers its counts' warnings into one).
UNSETTLED = "is the most extreme point its search found, but it is not"

#: What a side's search and check found, where it is not confirmed, in
#: the words of the warning (``warn_unsettled``).
FOUND = {
    "search": "its search did not converge there",
    "witness": (
        "the check after the search found a point further out at which "
        "the likelihood is within the region's critical value"
    ),
    "unchecked": (
        "the check after the search could not be run at the bound's point"
    ),
}

# What the sides of the current call found (``reports``), in order.
_FOUND: ContextVar[list[str] | None] = ContextVar(
    "surpyval_lr_found", default=None
)


def reports(fn: Callable) -> Callable:
    """``fn``, an entry point of the searches that warns of its sides
    (``warn_unsettled``), with what its sides find kept for its warning
    alone (``side_confirmed``, ``FOUND``)."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _FOUND.set([])
        try:
            return fn(*args, **kwargs)
        finally:
            _FOUND.reset(token)

    return wrapper


def found_so_far() -> list[str]:
    """What the current call's sides have found so far (``FOUND``'s
    keys, ``reports``)."""
    try:
        return list(_FOUND.get() or [])
    except Exception:
        return []


def said(found: list[str] | None) -> str:
    """What was found (``FOUND``'s keys), in a warning's words; where
    nothing says, the three possibilities."""
    reasons = [FOUND[r] for r in (found or []) if r in FOUND]
    if reasons:
        return "; and ".join(reasons)
    return (
        f"{FOUND['search']}, {FOUND['witness']}, or the check after "
        "the search could not be run at the bound's point"
    )


def warn_read_from(
    where: str,
    source: str,
    found: list[str] | None,
    alpha_ci: float | None = None,
    bound: str | None = None,
    instead: str | None = None,
) -> None:
    """Warn, once at the caller, that a likelihood-ratio bound ``where``
    is read from another bound, ``source``, whose side is not confirmed
    as the region's extreme, saying what was found there (``said``), at
    the level and side the user asked for (``side_text``)."""
    warnings.warn(
        f"The likelihood-ratio bound {where}{side_text(alpha_ci, bound)} "
        f"is read from {source}, which is not confirmed as the region's "
        f"extreme: {said(found)}. {instead_text(instead)}.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def note(reason: str) -> None:
    """Keep ``reason`` (a key of ``FOUND``) for the current call's
    warning, where a call keeps them (``reports``)."""
    found = _FOUND.get()
    if found is not None and reason not in found:
        found.append(reason)


def note_only(reasons: list[str]) -> None:
    """Keep ``reasons`` alone for the current call's warning: what was
    found of an answer that a further one has taken the place of is not
    said of that one."""
    found = _FOUND.get()
    if found is not None:
        found[:] = reasons


def warn_unsettled(
    where: str,
    alpha_ci: float | None = None,
    bound: str | None = None,
    instead: str | None = None,
    found: list[str] | None = None,
) -> None:
    """Warn, once at the caller, that a likelihood-ratio bound is the
    most extreme point its search found, but is not confirmed as the
    region's extreme (#601), saying what was found (``FOUND``): its
    search did not converge there, the check after it (``check_side``)
    found a point further out where the likelihood is within the region,
    or the check could not be run. The reasons are ``found``, or those
    the current call's sides kept (``reports``), or, where neither says,
    all three as the possibilities. No direction is claimed: a point
    further out where the likelihood is within the region is what the
    check found, and a bound can be past the region as well as short of
    it, where the likelihood is not computed reliably (the coordinator's
    ruling, 21 Dec 2026: a warning is true as worded). Names the level
    and the bound asked for where the caller gives them (the side as the
    user asked for it, ``bound_as_asked``: the searches' own side is of
    the function they search, which can run the other way, a survival
    function searched as its cumulative hazard), and what to use instead
    on the fit (``instead_text``)."""
    try:
        kept = found if found is not None else _FOUND.get()
        text = said(kept)
    except Exception:
        text = said(None)
    warnings.warn(
        f"The likelihood-ratio bound {where}{side_text(alpha_ci, bound)} "
        f"{UNSETTLED} "
        f"confirmed as the region's extreme: {text}. "
        f"{instead_text(instead)}.",
        RuntimeWarning,
        stacklevel=caller_stacklevel(),
    )


def side_confirmed(search: Any, direction: float, bound: float) -> bool:
    """Whether the check confirms ``bound``, the answer of ``search``'s
    side ``direction``: it ran and found no point of the region beyond
    it (``check_side``), and the search converged. What is found where it
    is not is kept for the call's warning (``note``). Never raises: a
    check that fails for any reason leaves the bound unconfirmed, and it
    warns."""
    try:
        if direction in search.unsettled_sides:
            note("search")
    except Exception:
        pass
    reason = side_reason(search, direction, bound)
    if reason is not None:
        note(reason)
    return reason is None


def side_reason(search: Any, direction: float, bound: float) -> str | None:
    """``None`` where the check confirms ``bound`` (``check_side`` found
    no witness), else what it found: ``"witness"`` or ``"unchecked"``
    (``FOUND``). The witness, a point of the region past ``bound``, is
    kept as the search's ``witness``. Never raises."""
    try:
        witness = check_side(search, direction, bound)
        search.witness = witness
    except Exception:
        return "unchecked"
    return None if witness is None else "witness"


def check_side(
    search: Any,
    direction: float,
    bound: float,
    x: npt.NDArray | None = None,
) -> npt.NDArray | None:
    """A point of the region beyond ``bound`` on ``direction`` (-1 lower,
    1 upper) by more than the searches' hair, found by the probes from
    ``x``, the point the bound was found at; ``None`` where they find
    none (the bound is confirmed to the probes' reach), or where the bound
    is not finite or is the end of the function's range (``search.ends``),
    which nothing passes. Where the critical value is 0 the only point is
    the fit (``_beyond_the_fit``). Raises ``Unchecked`` where the check
    cannot run: no point of the region at the bound is known or found, or
    the probes cannot step from it.

    ``search`` is the side's ``_PsiBoundSearch``. Without ``x`` the point
    is the one the search last settled at, or else a point it knows with
    psi equal to the bound, or else the point of least deviance with psi
    equal to it (``_point_on``). Any answer can be supplied, with its
    point, to test whether the check sees it fall short."""
    if not onp.isfinite(bound):
        return None
    end = search.ends[1] if direction > 0 else search.ends[0]
    if direction * (bound - end) >= 0:
        return None
    state = search._side_state()
    held = _hold(search.model)
    try:
        with onp.errstate(all="ignore"), ignoring_warnings():
            if search.crit <= 0:
                return _beyond_the_fit(search, direction, bound)
            x = _point_of(search, bound, x)
            if x is None:
                x = _point_on(search, direction, bound)
            if x is None:
                raise Unchecked("no point of the region at the bound")
            return _beyond(search, direction, bound, x)
    finally:
        _release(search.model, held)
        search._restore_side_state(state)


def _beyond_the_fit(
    search: Any, direction: float, bound: float
) -> npt.NDArray | None:
    """``check_side`` where the critical value is 0, a one-sided level of
    one half: the region ``{deviance <= 0}`` is the fit itself (#1698), so
    the fit is the one point there is to find beyond ``bound``. Probes
    would find the fit's own tolerance, not the region: a WeibullPH's
    coefficient had a point of the fit's likelihood (a deviance of
    -1.4e-13) 2.7e-6 beyond the estimate, which is its bound; and at a
    Weibull's fit, whose gradient is 0, there was no slope to step
    along."""
    psi_hat = search.psi_u(search.u_hat)
    if not onp.isfinite(psi_hat):
        raise Unchecked("the function not finite at the fit")
    if direction * (psi_hat - bound) > _lr_hair(bound):
        return onp.asarray(search.u_hat, dtype=float)
    return None


def _contents(value: Any) -> Any:
    """A copy of what a container in a region's state holds (a tuple's
    containers' contents), to put back in place (``_put_back``)."""
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, (set, list)):
        return type(value)(value)
    if isinstance(value, tuple):
        return tuple(_contents(v) for v in value)
    return None


def _put_back(value: Any, contents: Any) -> None:
    """``value``'s contents as ``_contents`` copied them, in place: a
    likelihood may hold the container itself (a joint model's warm
    starts, in its closure)."""
    if isinstance(value, dict):
        value.clear()
        value.update(contents)
    elif isinstance(value, set):
        value.clear()
        value.update(contents)
    elif isinstance(value, list):
        value[:] = contents
    elif isinstance(value, tuple):
        for v, c in zip(value, contents):
            _put_back(v, c)


def _hold(region: Any) -> tuple[dict, dict]:
    """The state of ``region`` (a search's model), to leave as the check
    found it (``_release``): every attribute, and the contents of each
    container among them (a dict, list, set or tuple), one level deep:
    an array changed in place, or the state of an object an attribute
    holds, is not restored (every bound of the joint models compared
    against the code without the check is bit-identical). A search can
    depend on it: the searches keep each likelihood computed
    (``_lr_nll_memo``), so a point the check evaluated changed the bounds
    searched after it (a WeibullJointPH's 80% lower bound on sf(300),
    0.82664849 after the check at 100 against 0.77294776, when its
    likelihood also depended on the last point evaluated: it no longer
    does, #1964)."""
    state = getattr(region, "__dict__", None)
    if state is None:
        return {}, {}
    return dict(state), {k: _contents(v) for k, v in state.items()}


def _release(region: Any, held: tuple[dict, dict]) -> None:
    """``region``'s state as ``_hold`` kept it: the attributes the check
    added removed, each kept one put back, its containers' contents in
    place."""
    before, contents = held
    state = getattr(region, "__dict__", None)
    if state is None:
        return
    for key in [k for k in state if k not in before]:
        del state[key]
    for key, value in before.items():
        state[key] = value
        _put_back(value, contents[key])


def parameter_side_confirmed(
    region: Any, idx: int, crit: float, direction: float, value: float
) -> bool:
    """``parameter_side_reason`` is ``None``: the side is confirmed."""
    return parameter_side_reason(region, idx, crit, direction, value) is None


def parameter_side_reason(
    region: Any, idx: int, crit: float, direction: float, value: float
) -> str | None:
    """Whether the check confirms ``value``, side ``direction`` of the
    likelihood-ratio interval on parameter ``idx`` of ``region`` at
    ``crit`` (``_lr_param_side``, the walk of its profile): the check of
    a function's bound (``check_side``) with the parameter as the
    function, from the point of least deviance where it is ``value``.
    A side that is not finite, or is the edge of the parameter's space,
    is not checked here: an open side warns of itself, and nothing passes
    the edge. ``None`` where the side is confirmed, else what the check
    found (``FOUND``). Never raises: a check that fails leaves the side
    unconfirmed (``"unchecked"``), and it warns."""
    try:
        if not onp.isfinite(value):
            return None
        coords, limits = region._lr_coords()
        free = _free_of(region)
        if idx not in free:
            return None
        w = float(coords[idx].to_u(value))
        lo, hi = coords[idx].ends
        if not (onp.isfinite(w) and lo < w < hi):
            return None
        box = region._lr_box(
            [coords[j] for j in free], [limits[j] for j in free]
        )
        b_lo, b_hi = box[free.index(idx)]
        if (direction < 0 and b_lo is not None and w <= b_lo) or (
            direction > 0 and b_hi is not None and w >= b_hi
        ):
            # (a data-derived limit of the parameter, its edge)
            return None
        held = _hold(region)
        try:
            search = region._psi_search_class(
                region,
                lambda theta: float(theta[idx]),
                free,
                crit,
                (-onp.inf, onp.inf),
                box,
            )
            with onp.errstate(all="ignore"), ignoring_warnings():
                x = _profile_point(region, search, idx, crit, direction, w)
            witness = check_side(search, direction, value, x)
            return None if witness is None else "witness"
        finally:
            _release(region, held)
    except Exception:
        return "unchecked"


def _profile_point(
    region: Any,
    search: Any,
    idx: int,
    crit: float,
    direction: float,
    w: float,
) -> npt.NDArray | None:
    """A point of the region where the parameter is at its bound, ``w``
    in its search coordinate, within the deviance the searches allow
    (``_LR_SHORT``) of the critical value or below: the walk's path
    carried on to the bound from the two points it kept inside the region
    nearest it (``_lr_keep_points``), else the nearest of them or the
    estimate with the parameter moved to the bound, else the deviance
    lowered from those over the other free parameters (Nelder-Mead);
    ``None`` where none is, and the check finds its point as for a
    function (``_point_on``). (From the estimate alone, a GeneralizedF
    fitted at its generalised gamma edge, P = 2e-7, found no point at
    sigma's 95% lower bound.) It needs only a point of the region, not
    the profile's minimum, so its tolerances are loose, and it costs a
    likelihood or two where the walk's path reaches the bound."""
    k = search.free.index(idx)
    kept = region.__dict__.get("_lr_points", {}).get(
        region._lr_key(idx, crit, direction), []
    )
    to_u = [search.coords[j].to_u for j in search.free]
    near = [
        onp.array([f(theta[j]) for f, j in zip(to_u, search.free)])
        for theta in sorted(
            kept,
            key=lambda theta: abs(search.coords[idx].to_u(theta[idx]) - w),
        )[:2]
    ]
    starts = []
    if len(near) == 2 and near[0][k] != near[1][k]:
        # (the walk's path carried on to the bound: its two points nearest
        # it, extrapolated, as the walk's own continuation does)
        a, b = near
        starts.append(a + (w - a[k]) / (b[k] - a[k]) * (b - a))
    starts += near[:1]
    starts.append(onp.asarray(search.u_hat, dtype=float))
    others = [j for j in range(len(search.free)) if j != k]

    def at(v: npt.NDArray, start: npt.NDArray) -> npt.NDArray:
        u = onp.array(start, dtype=float)
        u[k] = w
        u[others] = v
        return u

    for start in starts:
        if not onp.all(onp.isfinite(start)):
            continue
        u = at(onp.asarray(start, dtype=float)[others], start)
        if search.dev_u(u) <= crit + _LR_SHORT:
            return u
    for start in starts[-2:]:
        if not (others and onp.all(onp.isfinite(start))):
            continue
        res = minimize(
            lambda v, s=start: search.dev_u(at(v, s)),
            onp.asarray(start, dtype=float)[others],
            method="Nelder-Mead",
            options={
                "xatol": 1e-6,
                "fatol": 0.1 * _LR_SHORT,
                "maxiter": 100 * len(others),
            },
        )
        u = at(res.x, start)
        if search.dev_u(u) <= crit + _LR_SHORT:
            return u
    return None


def _free_of(region: Any) -> list[int]:
    """The free parameters of ``region``'s searches, by position."""
    free = getattr(type(region), "_free", None)
    if free is not None:
        return list(region._free())
    fixed = set(region._user_fixed_idx())
    return [j for j in range(len(region.params)) if j not in fixed]


def _point_of(
    search: Any, bound: float, x: npt.NDArray | None
) -> npt.NDArray | None:
    """``x``, or the point the search found ``bound`` at."""
    if x is not None:
        return onp.asarray(x, dtype=float)
    at = search.settled_at
    if at is not None and search.psi_u(at) == bound:
        return onp.asarray(at, dtype=float)
    for psi, u in reversed(search.known):
        if psi == bound:
            return onp.asarray(u, dtype=float)
    return None


def _point_on(
    search: Any, direction: float, bound: float
) -> npt.NDArray | None:
    """A point of the region where psi is ``bound`` (to the hair), for an
    answer the search left no point at (a root of the walk of psi's
    profile): the least deviance with psi equal to the bound, by SLSQP
    from the points the search knows nearest it in psi, then from the
    estimate; ``None`` where none is found inside the region (to the
    deviance the searches allow, ``_LR_SHORT``)."""
    hair = _lr_hair(bound)
    scale = max(1.0, abs(bound))
    starts = [
        onp.asarray(u, dtype=float)
        for _, u in sorted(search.known, key=lambda k: abs(k[0] - bound))[:3]
    ]
    if search.settled_at is not None:
        starts.append(onp.asarray(search.settled_at, dtype=float))
    starts.append(onp.asarray(search.u_hat, dtype=float))
    constraints: list[dict] = [
        {"type": "eq", "fun": lambda u: (search.psi_u(u) - bound) / scale}
    ]
    if search.support is not None:
        constraints += search.support_constraints(lambda u: u)
    for start in starts:
        try:
            res = minimize(
                search.dev_u,
                start,
                method="SLSQP",
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-12},
            )
        except Exception:
            continue
        y = onp.asarray(res.x, dtype=float)
        if (
            abs(search.psi_u(y) - bound) <= hair
            and search.dev_u(y) <= search.crit + _LR_SHORT
        ):
            return y
    return None


def _beyond(
    search: Any, direction: float, bound: float, x: npt.NDArray
) -> npt.NDArray | None:
    """The probes' steps chained from ``x`` while each moves psi further
    out, until one is beyond ``bound`` by more than the hair. The first
    probe, from the bound's point, raises ``Unchecked`` where it cannot
    step from it; a later one that cannot ends the chain."""
    hair = _lr_hair(bound)
    at = x
    for k in range(_PROBE_CHAIN):
        try:
            y = _probe(search, direction, at)
        except Unchecked:
            if k == 0:
                raise
            return None
        if y is None:
            return None
        if direction * (search.psi_u(y) - bound) > hair:
            return y
        at = y
    return None


def _cone(A: npt.NDArray, g: npt.NDArray) -> npt.NDArray | None:
    """The non-negative weights of the columns of ``A`` that come nearest
    ``g``, or ``None`` where the least squares stops at its cap."""
    try:
        return nnls(A, g)[0]
    except RuntimeError:
        return None


def _dev_gradient(search: Any, u: npt.NDArray) -> npt.NDArray:
    """The gradient of the deviance at ``u``: the model's exact one where
    it gives one; else, on a model with a support, by differences in
    steps that resolve the bend of the likelihood near the support's edge
    (``_resolved_gradient``), else central differences."""
    g = search.nll_grad_u(u)
    if g is not None:
        return 2.0 * onp.asarray(g, dtype=float)
    if search.support is not None:
        return _resolved_gradient(search.dev_u, u, _LR_FD_FINE)
    g = central_gradient(search.dev_u, u, _LR_FD_FINE)
    if not onp.all(onp.isfinite(g)):
        return _resolved_gradient(search.dev_u, u, _LR_FD_FINE)
    return onp.asarray(g, dtype=float)


def _resolved_gradient(f: Any, u: npt.NDArray, rel_step: float) -> npt.NDArray:
    """The gradient of ``f`` at ``u`` by differences in steps of
    ``rel_step``, then a hundredth of the step before, until two agree to
    1e-4, with one-sided differences where the central one is not finite.
    Near the edge of a model's support the likelihood bends so sharply
    that differences in steps of 1e-8 cross the edge or are off by their
    own size (a WeibullAH whose hazard at a failure is 4e-8 from 0)."""
    f0 = None
    previous: npt.NDArray | None = None
    h_rel = rel_step
    grad = onp.full(len(u), onp.nan)
    for _ in range(4):
        grad = onp.asarray(central_gradient(f, u, h_rel), dtype=float)
        for j in onp.flatnonzero(~onp.isfinite(grad)):
            h = h_rel * max(1.0, abs(u[j]))
            if f0 is None:
                f0 = f(onp.asarray(u, dtype=float))
            for sign in (1.0, -1.0):
                moved = onp.array(u, dtype=float)
                moved[j] += sign * h
                slope = (f(moved) - f0) / (sign * h)
                if onp.isfinite(slope):
                    grad[j] = slope
                    break
        if previous is not None and onp.all(onp.isfinite(grad)):
            size = float(onp.linalg.norm(grad))
            if float(onp.linalg.norm(grad - previous)) <= 1e-4 * size:
                return grad
        previous = grad
        h_rel = h_rel / 100.0
    return grad


def _support_rows(
    search: Any, x: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The model's support constraints at ``x``, their Jacobian in the
    search coordinates, and each one's distance from 0 to first order in
    the coordinates over their Wald standard errors."""
    support = search.support

    def edge(u: npt.NDArray) -> npt.NDArray:
        return onp.asarray(support(search.theta_of(u)), dtype=float)

    at = edge(x)
    rows = central_jacobian(edge, x, _LR_FD_FINE)
    scaled = rows
    if search.scale is not None:
        scaled = rows * onp.asarray(search.scale, dtype=float)
    reach = at / onp.sqrt(onp.sum(scaled * scaled, axis=1))
    return at, rows, reach


def _active_normals(search: Any, x: npt.NDArray) -> list | None:
    """The outward normals of the constraints active at ``x``, or
    ``None`` where one is not finite."""
    normals = []
    if search.dev_u(x) >= search.crit - _LR_SHORT:
        normals.append(onp.asarray(_dev_gradient(search, x), dtype=float))
    if search.support is not None:
        _, rows, reach = _support_rows(search, x)
        for i in onp.flatnonzero(~(reach > _ACTIVE)):
            normals.append(-onp.asarray(rows[i], dtype=float))
    for k, (lo, hi) in enumerate(search.box):
        if k >= len(x):
            break
        if lo is not None and x[k] <= lo + 1e-9 * max(1.0, abs(lo)):
            normals.append(-onp.eye(len(x))[k])
        if hi is not None and x[k] >= hi - 1e-9 * max(1.0, abs(hi)):
            normals.append(onp.eye(len(x))[k])
    if normals and not onp.all(onp.isfinite(onp.column_stack(normals))):
        return None
    return normals


def _in_region(search: Any, y: npt.NDArray) -> bool:
    """Whether ``y`` is a point of the region: its deviance at most the
    critical value and, where the model has one, on its support."""
    if not search.dev_u(y) <= search.crit:
        return False
    if search.support is not None:
        edge = onp.asarray(search.support(search.theta_of(y)), dtype=float)
        if not onp.all(edge >= 0):
            return False
    return True


def _restore(search: Any, y: npt.NDArray) -> npt.NDArray | None:
    """``y`` taken back into the region by Gauss-Newton steps on the
    constraints it breaks (the deviance above the critical value, each
    support constraint below 0) together, the support alone where the
    deviance is not defined off it; ``None`` where twelve steps do not. (From
    the edge of a support, where the deviance has no end, the eighth is the
    first to come within rounding of the critical value.)"""
    model, box, support = search.model, search.box, search.support
    y = model._lr_start(onp.asarray(y, dtype=float), box)
    for _ in range(12):
        if _in_region(search, y):
            return y
        rows, values = [], []
        if support is not None:

            def edge(u: npt.NDArray) -> npt.NDArray:
                return onp.asarray(support(search.theta_of(u)), dtype=float)

            at = edge(y)
            broken = onp.flatnonzero(~(at >= 0))
            if broken.size:
                jac = central_jacobian(edge, y, _LR_FD_FINE)
                for k in broken:
                    rows.append(-jac[k])
                    values.append(-at[k] + 1e-12)
        excess = search.dev_u(y) - search.crit
        if not onp.isfinite(excess):
            # (off the support the likelihood is not defined: the support
            # is taken back first, and the deviance after)
            if not rows:
                return None
        elif excess > 0:
            rows.append(onp.asarray(_dev_gradient(search, y), dtype=float))
            values.append(excess + 1e-13)
        if not rows:
            return None
        J = onp.vstack(rows)
        if not onp.all(onp.isfinite(J)):
            return None
        move = onp.linalg.lstsq(J, onp.asarray(values), rcond=None)[0]
        y = model._lr_start(y - 1.000001 * move, box)
    return y if _in_region(search, y) else None


def _directions(
    search: Any, direction: float, x: npt.NDArray, normals: list
) -> list[tuple[npt.NDArray, float]]:
    """The probes' steps from ``x``: along the part of psi's gradient the
    active constraints leave open, both ways along each direction they
    leave free, and onto each support constraint near its edge."""
    g = onp.asarray(
        direction * central_gradient(search.psi_u, x, _LR_FD_STEP), float
    )
    if not onp.all(onp.isfinite(g)):
        raise Unchecked("psi's gradient not finite")
    found = []
    t = g
    if normals:
        A = onp.column_stack(normals)
        weights = _cone(A, g)
        if weights is not None:
            t = g - A @ weights
        else:
            weights = onp.ones(A.shape[1])
        binding = A[:, weights > 1e-12 * max(float(weights.max()), 1e-300)]
        if binding.shape[1] == 0:
            binding = A
        _, sv, vt = onp.linalg.svd(binding.T)
        rank = int(onp.sum(sv > 1e-10 * max(1.0, float(sv[0]))))
        for v in vt[rank:]:
            lean = 1.0 if float(v @ g) >= 0 else -1.0
            found += [lean * v, -lean * v]
    size = float(onp.sqrt(t @ t))
    if onp.isfinite(size) and size > 0:
        found.insert(0, t / size)
    # psi's own gradient as well, from a point inside the region: by less
    # than the deviance the searches allow (``_LR_SHORT``) the deviance
    # counts as active and its normal is taken out of the gradient, which
    # leaves nothing where the two are parallel (an Exponential with an
    # offset's sf(12), its offset at the first failure: a bound planted
    # 10 hairs inside the region, by 1e-4 of deviance, was not found);
    # stepped along the gradient and taken onto the boundary, it moves
    # out as far as the region lets it. (On the boundary, to the noise
    # the searches allow, the open part of the gradient is the step.)
    size = float(onp.sqrt(g @ g))
    inside = search.dev_u(x) < search.crit - _LR_NOISE
    if inside and onp.isfinite(size) and size > 0:
        found.insert(1 if found else 0, g / size)
    scale = max(1.0, float(onp.max(onp.abs(x))))
    # (a direction found twice is stepped along once: in two parameters
    # the open part of psi's gradient is the one direction the boundary
    # leaves free)
    unique: list[npt.NDArray] = []
    for d in found:
        if all(float(d @ e) < 1.0 - 1e-9 for e in unique):
            unique.append(d)
    steps = [(d, s * scale) for d in unique for s in _PROBE_STEPS]
    if search.support is not None:
        at, rows, reach = _support_rows(search, x)
        on = search.dev_u(x) >= search.crit - _LR_SHORT
        gd = onp.asarray(_dev_gradient(search, x), dtype=float) if on else None
        lengths = onp.sqrt(onp.sum(rows * rows, axis=1))
        for k in onp.flatnonzero((reach > 0) & (reach <= _ACTIVE)):
            if not (onp.all(onp.isfinite(rows[k])) and lengths[k] > 0):
                continue
            # (the least move that takes constraint k to 0 and keeps the
            # deviance as it is, to first order)
            M = onp.vstack([rows[k]] + ([gd] if gd is not None else []))
            rhs = onp.array([-at[k]] + ([0.0] if gd is not None else []))
            if not onp.all(onp.isfinite(M)):
                continue
            move = onp.linalg.lstsq(M, rhs, rcond=None)[0]
            size = float(onp.sqrt(move @ move))
            if onp.isfinite(size) and size > 0:
                steps += [(move / size, f * size) for f in (1.0, 0.5)]
    return steps


def _probe(
    search: Any, direction: float, x: npt.NDArray
) -> npt.NDArray | None:
    """A point of the region near ``x`` where ``direction * psi`` is
    further out than at ``x`` by more than ``_PROBE_GAIN`` of psi, or
    ``None``. Raises ``Unchecked`` where no probe can be stepped from
    ``x``: psi, the active constraints' normals or the deviance's slope
    not finite there, or every step failing in the model's likelihood or
    function."""
    psi0 = search.psi_u(x)
    normals = _active_normals(search, x)
    if normals is None or not onp.isfinite(psi0):
        raise Unchecked("psi or the constraints' normals not finite")
    gain = _PROBE_GAIN * max(abs(psi0), 1e-6)
    on = search.dev_u(x) >= search.crit - _LR_SHORT
    gd, slope = None, 0.0
    if search.support is None and on:
        gd = onp.asarray(_dev_gradient(search, x), dtype=float)
        slope = float(onp.sqrt(gd @ gd))
        if not (onp.isfinite(slope) and slope > 0):
            raise Unchecked("the deviance's slope not finite")
    steps = _directions(search, direction, x, normals)
    failed = 0
    for d, length in steps:
        y: npt.NDArray | None
        try:
            if gd is not None:
                # (onto the boundary along its normal at x, from a step
                # kept in the box: a step across a face of it, which the
                # offset at the first failure makes the support's edge,
                # finds nothing there)
                y = search._onto_boundary_along(
                    search.model._lr_start(x + length * d, search.box),
                    gd / slope,
                    slope,
                )
            else:
                y = _restore(search, x + length * d)
            if (
                y is not None
                and _in_region(search, y)
                and direction * (search.psi_u(y) - psi0) > gain
            ):
                return y
        except Exception:
            # (a likelihood or function that fails at a step's point:
            # nothing found along that step)
            failed += 1
    if steps and failed == len(steps):
        raise Unchecked("every probe step failed")
    return None
