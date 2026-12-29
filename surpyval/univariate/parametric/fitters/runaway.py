"""Whether a likelihood has no finite maximum along a parameter (#392).

Newton's test, along each parameter's profile, of whether the point an
optimiser returned is on the way to a supremum the likelihood never
reaches, a parameter running off to infinity (or a limit of its range).
The regression fits apply it to their covariate coefficients
(``judge_search`` in ``univariate/regression/_fit_skeleton.py``), and the
univariate maximum-likelihood fit to every free parameter of a search
that stopped short of a verified maximum (``fitters/mle.py``, #584). The
reasoning below is written for a coefficient. Newton's test itself holds
for any parameter; the gate (``_cleared``) leans on ``exp`` keeping a
linear predictor finite, which another parameter need not obey (an
ExpoWeibull's ``mu``, searched linearly, ran to 8e19), and there it can
only let a runaway pass unseen, never call a maximum a runaway. The
univariate fit adds its own conditions (``_Judge.keep`` in ``mle.py``).
"""

from collections.abc import Callable
from typing import Any

import numpy.typing as npt
from autograd import grad, hessian, value_and_grad
from autograd.differential_operators import make_hvp
from scipy.optimize import minimize

import surpyval.utils.boxed_numpy as np
from surpyval.utils.linalg import finite_pinv
from surpyval.utils.warnings import ignoring_warnings

#: The largest linear predictor exp can take, log(largest float).
LOG_MAX = float(np.log(np.finfo(float).max))


# -- no finite maximum (#392) -------------------------------------------------
#
# A covariate that separates the events from the survivors -- one level of it
# with no events, say -- gives a likelihood that keeps increasing as its
# coefficient grows, towards a supremum it never reaches. The optimisers stop
# wherever the rise has become too small for their tolerances (a WeibullPH
# coefficient of -16, a PO one of +33), report success, and the fit used to
# be returned silently. CoxPH detects its own case from the collapse of the
# information (``cox_ph._warn_if_monotone``); its root-finder runs on until
# the collapse is complete, whereas these optimisers stop part-way, at a
# point set by their tolerances, so a fixed collapse ratio cannot tell.
#
# Newton's method can. Along a coefficient's profile the log-likelihood of
# such data approaches its supremum like C - A exp(-s t) (or with a Gaussian
# tail, for a LogNormal AFT), and at every point on the way the Newton step
# is as long as the distance over which the curvature itself falls away:
# the next step is the same length again, and Newton's method never
# converges. Kantorovich's theorem makes that the test. For the negative
# log-likelihood f along the profile, the Newton step from the fit is
# -f'/f'', and Newton's method is guaranteed to converge to a minimum within
# twice that distance if h = |f'''| |f'| / f''^2 <= 1/2 (the relative change
# of the curvature over one step, with |f'''| its local bound). At a fit that
# has reached a maximum the step is at the level of the optimiser's
# tolerance, and so is h (at most 2e-5 on the ordinary fits of the
# conformance registry, and 2e-4 over the 1360 refits of their calibration
# study); on the way to a supremum h is 1 (exactly, for an exponential
# tail) wherever the optimiser stopped, and the curvature falls in the
# direction the likelihood rises (f' f''' > 0). A curvature that is zero or
# negative there is no maximum either: the additive hazards likelihood rises
# linearly as a no-event level's coefficient falls, without bound.
#
# Reading a profile costs about three gradients, traced for Hessian-vector
# products at the polished point and a quarter of a Newton step either side
# (#501: it took a third derivative and two full Hessians, two to five times
# as long on a 100,000-row AFT), so a coefficient's is read only when
# Newton's method has not already shown the fit to be a maximum in it
# (``_cleared``, which costs one Hessian, needed for the covariance
# anyway). The coefficient's part of the
# Newton step -H^{-1} g is at the level of the optimiser's tolerance at a
# maximum. On the way to a supremum it is 1/s, however far the optimiser
# went: write the gradient as H d plus the tail's s A e^{-st} along the flat
# direction u, d the optimiser's leftover displacement of the other
# parameters; along u, H d is the curvature s^2 A e^{-st} times d's small
# component, so the step along u is 1/s plus that component, and the
# leftover error cannot hide the runaway (which it does on the profile line
# until polished, see ``_profile``). The coefficient itself is then about t,
# and s t is the linear predictor the runaway drives, which exp keeps within
# log(largest float) = 709.8 of 0: beyond it the rows it moves underflow and
# the likelihood no longer depends on the coefficient at all. So a runaway's
# step is at least 1/709.8 of its size (measured: 1/100 to 1/5 on every
# runaway in the conformance registry), and a coefficient with a smaller
# step has converged. A larger step (at most 1/5900 of the coefficient on
# the registry's ordinary fits, and on a few of the calibration refits
# more), or a Hessian that is not positive definite, has the profile read,
# which only costs time.


def search_derivatives(
    neg_ll: Callable, x: npt.ArrayLike
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """``(H, g)``, the Hessian and gradient of ``neg_ll`` at ``x`` by
    autograd, from one trace; ``None`` for an objective autograd cannot
    differentiate. The no-maximum check reads them, and the fitted model
    keeps the Hessian for its covariance (:func:`keep_information`)."""
    at = np.asarray(x, dtype=float)
    try:
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(message="Output seems independent"),
        ):
            hvp, g = make_hvp(neg_ll)(at)
            H = np.array([hvp(e) for e in np.eye(at.size)], dtype=float)
            return H, np.asarray(g, dtype=float)
    except (TypeError, ValueError, ArithmeticError):
        return None


def runaway_coefficients(
    neg_ll: Callable,
    x: npt.ArrayLike,
    coefs: "list[int]",
    start: "npt.ArrayLike | None" = None,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None" = None,
    floor: "float | npt.ArrayLike" = 0.0,
    keep: "Callable[[int, float], bool] | None" = None,
) -> "list[int]":
    """The positions in ``coefs`` of the parameters along which the
    likelihood has no finite maximum near ``x``.

    ``neg_ll`` is the negative log-likelihood the optimiser minimised,
    differentiable by autograd, ``x`` the point it returned (in its search
    space), ``coefs`` the positions in ``x`` of the parameters to check
    (the covariate coefficients) and ``start`` the point the search began
    from. Each is checked along its profile: the coefficient moves by 1 and
    the other parameters by the amounts that keep them at their best values
    for it (to first order), after the other parameters are first brought
    to their best values for the fitted coefficient (the optimiser stops
    them only as close as its tolerance, and on a flat profile that residue
    would swamp its derivatives). Where the profile cannot be formed -- the
    other parameters have no curvature either, in a fit that has run off in
    several directions at once -- the coefficient's own axis is used. It
    runs away when Newton's method cannot converge along that line, the
    Kantorovich test described above.

    There is no verdict (an empty list) for an objective autograd cannot
    differentiate, nor along a line on which the derivatives are not
    finite, or on which the likelihood does not change at all: at ``x``,
    or, with ``start``, at the start either (see
    :func:`_flat_at_start`), as it does not along a combination of
    collinear covariates, whose coefficients are not identified rather than
    infinite. ``derivatives`` are those of :func:`search_derivatives` at
    ``x``, if the caller has them, and ``floor`` the least size of each
    parameter for :func:`_cleared` (none by default). ``keep(j, slope)``,
    where given, must also hold of a parameter ``j`` that runs away, with
    ``slope`` the derivative of ``neg_ll`` along the line it was judged
    on: a caller whose answers are not all where an optimiser stopped on a
    flat rise says so there (``fitters.mle``).
    """
    at = np.asarray(x, dtype=float)
    if derivatives is None:
        derivatives = search_derivatives(neg_ll, at)
    if derivatives is None:
        return []
    H, g = derivatives
    cleared = _cleared(at, H, g, floor)
    out = []
    at_start: "tuple[Any] | None" = None  # derivatives at start, if needed
    for k, j in enumerate(coefs):
        if cleared[j]:
            continue
        axis = np.zeros(at.size)
        axis[j] = 1.0
        lines = [(at, axis)]
        runaway = None
        slope = 0.0  # along the line judged on
        with np.errstate(all="ignore"):
            # The profile's trial points can sit where the hazard is 0
            # (log 0): a non-finite value ends its polish, quietly.
            if np.all(np.isfinite(H)):
                lines.insert(0, _profile(neg_ll, at, H, j))
            for point, v in lines:
                d = _line_derivatives(neg_ll, point, v)
                if d is None:
                    continue
                slope = d[0]
                if d[0] != 0.0:
                    runaway = _no_convergence(neg_ll, point, v, d, j, H)
                if runaway is not None or d[0] == 0.0:
                    break
        if runaway and keep is not None and not keep(j, slope):
            continue
        if runaway:
            if start is None:
                out.append(k)
                continue
            if at_start is None:
                at_start = (_start_derivatives(neg_ll, start),)
            if not _flat_at_start(neg_ll, start, v, at_start[0]):
                out.append(k)
    return out


# -- the units the check is made in (#628) ------------------------------------
#
# Newton's test is unchanged by a linear change of units in exact arithmetic,
# but its parts are not in floating point: the pseudo-inverse of the other
# parameters' Hessian that forms a profile drops any parameter whose curvature
# is below 1e-15 of the largest. A regression's centred scale searched
# linearly far from 1 has a tiny curvature in those units, and #628's
# WeibullAFT (all six failures in one cell of a two-stress test) had its
# scale at 2.0e8 dropped that way (a curvature of 6e-16 beside 2.4 for the
# shape): the coefficients' profiles were formed without it, the test said
# nothing, and the fit, within 1e-5 of its supremum and so passing the
# gradient test, was returned as a verified maximum. Nor is the test
# unchanged by a nonlinear change of units: a scale searched linearly runs
# off exponentially along a separating direction (the log of the scale moves
# with the coefficients' linear predictor), a curve in the search space,
# which three WeibullPH run-offs in 300 of these tests escaped; and an
# accelerated life ``c`` searched linearly at 1e22, a fit merely stopped
# short of a finite maximum, read as running off (Newton's step along a line
# in ``c`` is not Newton's step along ``log c``). So the regressions make the
# test with each parameter that has one bound (searched linearly beyond a
# unit from it, see ``bounds_convert``) as the log of its distance from the
# bound, where a run-off is a straight line, and every parameter in units of
# its size there (at least its unit, ``floor``: a covariate coefficient's is
# its covariate's, ``coefficient_floor``), where the Hessian is conditioned.
#
# A fit can also run so far that the likelihood is flat to rounding along a
# coefficient's profile (the rows it moves no longer count, see above):
# Newton's test then reads rounding, and says nothing or clears it. A
# maximum's profile has the curvature of the estimate's precision; one with
# none to rounding where the likelihood depended on the coefficient at the
# start has run off (:func:`flat_profiles`).


def runaways_in_units(
    neg_ll: Callable,
    x: npt.ArrayLike,
    coefs: "list[int]",
    start: "npt.ArrayLike | None" = None,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None" = None,
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
) -> "list[int]":
    """The positions in ``coefs`` of the parameters along which the
    likelihood has no finite maximum near ``x``: Newton's method cannot
    converge along their profiles (:func:`runaway_coefficients`, else
    :func:`partial_profiles`), or else their profiles are flat to rounding
    (:func:`flat_profiles`), judged in the units described above. Where
    some run off, the others found by either of the later tests are named
    with them: every parameter running off (#710).

    ``neg_ll``, ``x``, ``coefs`` and ``start`` are as for
    :func:`runaway_coefficients`, in the search space; ``one_sided`` are the
    positions in ``x`` of the parameters searched as ``bounds_convert`` maps
    one with a single bound (``log`` within a unit of it, linear beyond),
    which are judged as the log of that distance; ``floor`` is each
    parameter's least unit (one for those); ``derivatives`` are those of
    :func:`search_derivatives` at ``x``, if the caller has them, which are
    carried to the new units by the chain rule rather than taken again."""
    at = np.asarray(x, dtype=float)
    log = np.zeros(at.size, dtype=bool)
    log[list(one_sided)] = True
    with np.errstate(all="ignore"):
        u = np.where(log & (at >= 0.0), np.log1p(np.abs(at)), at)
        unit = np.where(
            log, 1.0, np.broadcast_to(np.asarray(floor, dtype=float), at.shape)
        )
        size = np.maximum(np.abs(u), unit)
    if not np.all(np.isfinite(size) & (size > 0.0)):
        return []

    def from_units(v: Any) -> Any:
        w = size * v
        return np.where(log & (w >= 0.0), np.expm1(np.minimum(w, LOG_MAX)), w)

    def in_units(v: Any) -> Any:
        return neg_ll(from_units(v))

    v0 = u / size
    if derivatives is None:
        derivatives = search_derivatives(neg_ll, at)
    if derivatives is None:
        return []
    H, g = derivatives
    # The chain rule for x = from_units(v): dx/dv and d2x/dv2, one
    # coordinate at a time.
    linear = log & (at >= 0.0)
    d1 = size * np.where(linear, at + 1.0, 1.0)
    d2 = size**2 * np.where(linear, at + 1.0, 0.0)
    with np.errstate(all="ignore"):
        units_derivatives = (
            np.outer(d1, d1) * H + np.diag(g * d2),
            d1 * g,
        )
    v_start = None
    if start is not None:
        s = np.asarray(start, dtype=float)
        with np.errstate(all="ignore"):
            s = np.where(log & (s >= 0.0), np.log1p(np.abs(s)), s)
        v_start = s / size
    out = runaway_coefficients(in_units, v0, coefs, v_start, units_derivatives)
    partial = None
    if not out:
        out = partial = partial_profiles(
            in_units, v0, coefs, v_start, units_derivatives
        )
    if not out:
        out = flat_profiles(in_units, v0, coefs, v_start, units_derivatives)
    if out and len(out) < len(coefs):
        # Some run off: so may others with them, whose own profiles the
        # first test cannot read. All the failures in one cell: a
        # WeibullPO's alpha ran off on its profile while the coefficients,
        # gone so far that their profiles were flat to rounding, were not
        # named (#710). Every other parameter has its profile itself read
        # (``near=inf``), whatever its curvature: there a LogisticPO's
        # second coefficient, its profile curving 2e-5 through the
        # others' Hessian, singular to rounding, ran off with the first,
        # which alone was named (#746).
        if partial is None:
            partial = partial_profiles(
                in_units, v0, coefs, v_start, units_derivatives
            )
        out = sorted(
            {
                *out,
                *partial,
                *flat_profiles(
                    in_units,
                    v0,
                    coefs,
                    v_start,
                    units_derivatives,
                    near=np.inf,
                    skip=out,
                ),
                *far_profiles(
                    in_units, v0, coefs, units_derivatives, log, size
                ),
            }
        )
    return out


# -- whether the search had ended (#1602) -------------------------------------
#
# Newton's test reads the likelihood around the point a search returned, and
# takes that point for the end of its way: a likelihood whose rise a search
# could no longer follow. A search can also stop on its way up a likelihood
# that has a maximum (its steps ran out, its line search failed), and there
# the test says nothing of what is ahead: far below a maximum a profile is
# as likely to bend the way a run-off's does as not. Every search of the
# registry's regressions was stopped after one step and after three: a
# RoystonParmarPH, 160 below its maximum, had "no finite maximum", and so
# had a RoystonParmarPO, a GumbelDistributional and a WeibullFrailty, with
# the advice to drop the covariate.
#
# The two are far apart. On a run-off the search ends where the rise is too
# small to follow: a scaled gradient of 5e-5 an observation at most, over
# the 38 fits of the conformance suite that run off. In the searches that
# were stopped it was 0.17 or more. (An offset's run to its family's limit
# ends further from level, at 7e-4 in #599.) A likelihood without an upper
# limit is never level, and is followed out instead (:func:`rises_on`).

#: The largest scaled gradient, an observation, at a point where a search
#: can be taken to have come to rest (:func:`at_rest`): 20 times that of a
#: maximum (``OPTIMUM_GTOL``).
AT_REST = 2e-3


def at_rest(
    x: npt.ArrayLike,
    gradient: npt.ArrayLike,
    floor: "float | npt.ArrayLike" = 1.0,
    n_obs: float = 1.0,
) -> bool:
    """Whether a search that returned ``x``, where the negative
    log-likelihood of ``n_obs`` observations has ``gradient``, had come to
    rest: the likelihood is nearly level there, in units of ``max(|x|,
    floor)``. Not a maximum yet (``is_local_minimum``)."""
    size = np.maximum(np.abs(np.asarray(x, dtype=float)), floor)
    scaled = np.abs(size * np.asarray(gradient, dtype=float)) / n_obs
    return bool(np.all(np.isfinite(scaled)) and np.max(scaled) <= AT_REST)


def rises_on(
    neg_ll: Callable,
    x: npt.ArrayLike,
    j: int,
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    floor: "float | npt.ArrayLike" = 1.0,
) -> bool:
    """Whether the likelihood is seen to go on rising from ``x`` as
    parameter ``j`` runs off: along its profile's line at ``x``, or its own
    axis, it is higher at each doubling of the distance, out to 1000 times
    the parameter's size. With a finite maximum it falls long before that,
    whatever the other parameters; an additive hazards likelihood that rises
    in a straight line does not."""
    at = np.asarray(x, dtype=float)
    H, g = (np.asarray(d, dtype=float) for d in derivatives)
    size = np.maximum(np.abs(at), np.broadcast_to(floor, at.shape))
    axis = np.zeros(at.size)
    axis[j] = 1.0
    lines = [axis]
    others = [i for i in range(at.size) if i != j]
    if others and np.all(np.isfinite(H)):
        profile = axis.copy()
        profile[others] = -finite_pinv(H[np.ix_(others, others)]) @ (
            H[others, j]
        )
        lines.insert(0, profile)
    with np.errstate(all="ignore"), ignoring_warnings():
        begin = float(neg_ll(at))
        for line in lines:
            way = -np.sign(float(g @ line)) * size[j] * line
            last = begin
            for k in range(11):
                try:
                    value = float(neg_ll(at + 2.0**k * way))
                except (TypeError, ValueError, ArithmeticError):
                    break
                if not value < last:
                    break
                last = value
            else:
                return True
    return False


def rises_straight(
    neg_ll: Callable,
    x: npt.ArrayLike,
    j: int,
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    floor: "float | npt.ArrayLike" = 1.0,
    one_sided: "tuple[int, ...]" = (),
) -> bool:
    """Whether the profile of parameter ``j`` rises at ``x`` in a line so
    straight that it would bend only past where the exponential of the linear
    predictor can be represented (a Newton step of ``LOG_MAX`` units or
    more, or a curvature that is rounding), and by more than a nat on the
    way: a likelihood without an upper limit, whose search ends on a slope.
    The shape of a group whose units all fail at one time gains a nat an
    e-fold for each of them. A search stopped on its way to a maximum is a
    few units from it: 7 at most, over the registry's coefficients. A
    parameter with one bound (``one_sided``) is read on the log scale, in
    e-folds, as :func:`runaways_in_units` reads it."""
    at = np.asarray(x, dtype=float)
    H, g = (np.asarray(d, dtype=float) for d in derivatives)
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
        return False
    fun, unit = neg_ll, float(np.broadcast_to(floor, at.shape)[j])
    if j in one_sided:
        unit = 1.0
        if at[j] >= 0.0:
            on = np.arange(at.size) == j
            scale = np.where(on, at + 1.0, 1.0)
            with np.errstate(all="ignore"):
                H = np.outer(scale, scale) * H + np.diag(on * scale * g)
            at = np.where(on, np.log1p(np.abs(at)), at)

            def on_log(v: Any) -> Any:
                back = np.expm1(np.minimum(v, LOG_MAX))
                return neg_ll(np.where(on, back, v))

            fun = on_log

    if not np.all(np.isfinite(H)):
        # (a parameter near 1e200, squared: nothing can be read from it)
        return False
    with np.errstate(all="ignore"):
        d = _line_derivatives(fun, *_profile(fun, at, H, j))
    if d is None:
        return False
    far = LOG_MAX * unit
    rounding = at.size * float(np.finfo(float).eps) * np.linalg.norm(H, 2)
    return abs(d[0]) * far > 1.0 and abs(d[1]) <= max(
        abs(d[0]) / far, rounding
    )


def far_profiles(
    neg_ll: Callable,
    x: npt.ArrayLike,
    coefs: "list[int]",
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    log: npt.NDArray,
    size: npt.NDArray,
) -> "list[int]":
    """The positions in ``coefs`` of the parameters judged on the log scale
    of their distance from a bound (``log``, a mask over ``x``, in the
    units of :func:`runaways_in_units`: ``size`` e-folds a unit) whose
    profile at ``x`` rises with a curvature so small that its Newton step
    goes past where the parameter can be represented, more than
    ``LOG_MAX`` e-folds, and the likelihood would rise by more than a nat
    on the way: they run off with the others (#728).

    A Weibull PH baseline whose shape runs to infinity with a coefficient
    (two event times, each a point mass in the limit) has a profile in
    ``log beta`` that rises in a straight line, about one nat an e-fold
    for each event time: its curvature is 0, but formed from a Hessian
    whose entries are millions it is 1e-4 of either sign, and Kantorovich's
    test (:func:`_no_convergence`) named the shape or not with that sign.
    Asked only where some parameter is already found to run off, so it
    names, and never makes, a run-off."""
    H, g = derivatives
    at = np.asarray(x, dtype=float)
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
        return []
    out = []
    for k, j in enumerate(coefs):
        if not log[j]:
            continue
        with np.errstate(all="ignore"):
            point, v = _profile(neg_ll, at, H, j)
            d = _line_derivatives(neg_ll, point, v)
        if d is None or not d[1] > 0.0:
            continue
        slope = abs(d[0]) / size[j]  # nats an e-fold
        if abs(d[0] / d[1]) * size[j] > LOG_MAX and slope * LOG_MAX > 1.0:
            out.append(k)
    return out


def partial_profiles(
    neg_ll: Callable,
    x: npt.ArrayLike,
    coefs: "list[int]",
    start: "npt.ArrayLike | None",
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
) -> "list[int]":
    """The positions in ``coefs`` of the parameters that run off with
    others: Newton's test (:func:`runaway_coefficients`) along each one's
    profile with the other parameters that have not converged held where
    they are, rather than at their best values for it.

    Where two or more coefficients run off together (all the events in
    one corner cell of two covariates: any direction of the quadrant
    raises the likelihood), each one's best value for the other is at
    infinity too, so its profile is not a curve, and the Hessian is
    singular to rounding there, so the profile formed from it is whatever
    the rounding makes it: the test along it fired or not with the units
    the check was made in. Holding the others, the likelihood along each
    one is its own tail, ``C - A exp(-s t)``, and the test reads it, there
    and again a Newton step on. The
    parameters held are those ``_cleared`` does not show to be at a
    maximum, and only where there are two or more of them (one alone is
    :func:`runaway_coefficients`'s)."""
    H, g = derivatives
    at = np.asarray(x, dtype=float)
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
        return []
    cleared = _cleared(at, H, g)
    loose = [k for k, j in enumerate(coefs) if not cleared[j]]
    if len(loose) < 2:
        return []
    out = []
    for k in loose:
        held = {coefs[m] for m in loose if m != k}
        keep = np.array([i for i in range(at.size) if i not in held])
        # Where each parameter comes from: its place in ``y``, or held
        slot = {int(i): r for r, i in enumerate(keep)}

        def holding(y: Any, slot: dict = slot) -> Any:
            full = [y[slot[i]] if i in slot else at[i] for i in range(at.size)]
            return neg_ll(np.array(full))

        sub = np.ix_(keep, keep)
        j = int(np.flatnonzero(keep == coefs[k])[0])
        with np.errstate(all="ignore"):
            if not runaway_coefficients(
                holding,
                at[keep],
                [j],
                None if start is None else np.asarray(start)[keep],
                (H[sub], g[keep]),
            ):
                continue
            # And again one Newton step on along that line: a fit stopped
            # short of a finite maximum a Newton step away can fail
            # Kantorovich's test where it is (a WeibullPO whose scale was
            # 14 times short of its maximum, 0.006 below it in
            # log-likelihood), but not from the next point, where Newton's
            # method has all but converged; a run-off fails it at every
            # point of its tail. (A rise with no curvature, the additive
            # hazards', has no Newton step, and needs none.)
            ahead = _newton_point(holding, at[keep], j)
            if ahead is True or (
                ahead is not None and runaway_coefficients(holding, ahead, [j])
            ):
                out.append(k)
    return out


def _newton_point(
    neg_ll: Callable, x: npt.NDArray, j: int
) -> "npt.NDArray | bool | None":
    """The point one Newton step along parameter ``j``'s profile from
    ``x`` (:func:`_profile`); ``True`` where the profile has no curvature
    there (no step: a rise without bound), and ``None`` where the step
    cannot be taken or does not lower ``neg_ll``."""
    derivatives = search_derivatives(neg_ll, x)
    if derivatives is None or not np.all(np.isfinite(derivatives[0])):
        return None
    point, v = _profile(neg_ll, x, derivatives[0], j)
    d = _line_derivatives(neg_ll, point, v)
    if d is None:
        return None
    if not d[1] > 0.0:
        return True
    ahead = point - (d[0] / d[1]) * v
    if not float(neg_ll(ahead)) < float(neg_ll(point)):
        return None
    return ahead


def flat_profiles(
    neg_ll: Callable,
    x: npt.ArrayLike,
    coefs: "list[int]",
    start: "npt.ArrayLike | None",
    derivatives: "tuple[npt.NDArray, npt.NDArray]",
    near: "float | None" = None,
    skip: "list[int] | tuple[int, ...]" = (),
) -> "list[int]":
    """The positions in ``coefs`` of the parameters whose profile has no
    curvature at ``x`` to rounding, though the likelihood depends on them at
    ``start``: they have run so far that the rows they move no longer count
    (see above), where neither Newton's test nor any other made with
    derivatives can say more. A profile whose curvature is within
    ``near`` times the rounding (``NEAR_FLAT`` by default) has the
    likelihood itself read along it (:func:`_flat_outwards`); ``near=inf``
    reads every one, for the parameters that may run off with others
    already found (:func:`runaways_in_units`). The positions ``skip`` are
    not checked.

    A maximum's profile curves down: its curvature is the estimate's
    precision. Here the curvature, the Schur complement of the Hessian
    ``H`` in the parameter, is within the rounding of ``H`` itself (the
    tolerance of ``numpy.linalg.matrix_rank``, ``size * eps * ||H||``), as
    on a WeibullPO run along a separating direction to coefficients of
    1.6e6 and -668 (a profile curvature of 1e-13 beside a largest of 1e8).
    A parameter that does not enter the likelihood at all is flat at the
    start too, and is left out (:func:`_flat_at_start`).

    ``_cleared`` is no guide here: a Newton step computed from a Hessian
    singular to rounding is rounding itself, and it cleared an accelerated
    life ``a`` of 1.2e5 running off with ``log c`` at -266 (a profile
    curvature of 2e-9 beside a largest of 6e6)."""
    H, g = derivatives
    at = np.asarray(x, dtype=float)
    if start is None or not (
        np.all(np.isfinite(H)) and np.all(np.isfinite(g))
    ):
        return []
    tol = at.size * float(np.finfo(float).eps) * np.linalg.norm(H, 2)
    near = NEAR_FLAT if near is None else near
    out = []
    for k, j in enumerate(coefs):
        if k in skip:
            continue
        others = [i for i in range(at.size) if i != j]
        v = np.zeros(at.size)
        v[j] = 1.0
        if others:
            pinv = finite_pinv(H[np.ix_(others, others)])
            v[others] = -pinv @ H[others, j]
        curvature = float(v @ H @ v)
        flat = abs(curvature) <= tol
        if not flat and abs(curvature) <= near * tol:
            flat = _flat_outwards(neg_ll, at, j, v)
        if flat and not _flat_at_start(neg_ll, start, v):
            out.append(k)
    return out


#: A profile curvature within this many times the rounding of the Hessian
#: has the likelihood itself read along the parameter (``flat_profiles``).
NEAR_FLAT = 1e3


def _flat_outwards(
    neg_ll: Callable, x: npt.NDArray, j: int, v: npt.NDArray
) -> bool:
    """Whether the profile of ``neg_ll`` in parameter ``j`` runs off from
    ``x`` on its own: one unit further from 0, in the units of
    :func:`runaways_in_units` (its size doubled), it is no higher than at
    ``x`` to rounding (64 ulps), the rows the parameter moves no longer
    counting, and one unit nearer 0 it is higher. Each point is the
    profile's, the others brought to their best values from the line
    ``v`` (``v[j] = 1``) by BFGS.

    Its profile curvature, formed through the inverse of the others'
    Hessian, can be rounding a little above the Hessian's own (#728: all
    the events in one corner, a GumbelPH's coefficient at -76 had a
    profile curvature of 1e-11 beside a tolerance of 8e-12, and was called
    flat or not by the row order). A maximum's profile is higher both
    ways, by half its curvature; one flat both ways is that of a
    parameter another running off makes up for, not one running off."""
    others = [i for i in range(x.size) if i != j]
    outwards = 1.0 if x[j] >= 0.0 else -1.0

    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            f0 = float(neg_ll(x))
        except (TypeError, ValueError, ArithmeticError):
            return False
    if not np.isfinite(f0):
        return False
    no_higher = f0 + 64.0 * float(np.finfo(float).eps) * max(1.0, abs(f0))

    def comes_down(t: float) -> "bool | None":
        """Whether the profile ``t`` units along is ``no_higher``: the search
        ends at the first point that is. (``None``: it has no value.)"""
        start = x + t * v
        held = start[j]

        def holding(y: Any) -> Any:
            full = [
                y[others.index(i)] if i != j else held for i in range(x.size)
            ]
            return neg_ll(np.array(full))

        if not others:
            found = float(holding(np.zeros(0)))
            return found <= no_higher if np.isfinite(found) else None
        both = value_and_grad(holding)

        def look(y: npt.NDArray) -> tuple:
            value, slope = both(y)
            if np.isfinite(value) and value <= no_higher:
                raise _Reached
            return value, slope

        try:
            res = minimize(
                look,
                start[others],
                jac=True,
                method="BFGS",
                options={"gtol": 1e-12, "maxiter": 50},
            )
        except _Reached:
            return True
        return False if np.isfinite(res.fun) else None

    with np.errstate(all="ignore"), ignoring_warnings():
        try:
            return comes_down(outwards) is True and (
                comes_down(-outwards) is False
            )
        except (TypeError, ValueError, ArithmeticError):
            return False


class _Reached(Exception):
    """A search has come as low as was asked."""


def _cleared(
    x: npt.NDArray,
    H: npt.NDArray,
    g: npt.NDArray,
    floor: "float | npt.ArrayLike" = 0.0,
) -> npt.NDArray:
    """Which parameters Newton's method shows to be at a maximum at ``x``,
    ``H`` and ``g`` the Hessian and gradient there: those whose part of the
    Newton step ``-H^{-1} g`` is no more than ``1 / log(largest float)`` of
    their size, which no parameter running off to a supremum can be (see
    above).

    Parameters the likelihood does not depend on at ``x`` to second order
    (a zero gradient and Hessian row, as a frailty variance held at its
    limit of 0 has) are left out of the step. None is cleared where the
    Hessian of the others is not finite and positive definite: a maximum
    has one, and a runaway's may not (a linear rise has no curvature).

    A parameter's size is taken as at least ``floor`` (per parameter, or
    one for all), the unit the search measures it in: a caller that judges
    every answer, most of them maxima with parameters near 0 in their
    search units, then reads the profiles of no more of them than the
    curvature calls for. It can only clear more: a runaway that has not
    gone that far is not caught."""
    cleared = np.zeros(x.size, dtype=bool)
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(g))):
        return cleared
    used = np.flatnonzero(np.any(H != 0, axis=1) | (g != 0))
    H_u = H[np.ix_(used, used)]
    try:
        np.linalg.cholesky(H_u)
        step = np.linalg.solve(H_u, g[used])
    except np.linalg.LinAlgError:
        return cleared
    with np.errstate(all="ignore"):
        # A runaway's Newton step is at least 1 / LOG_MAX of its
        # coefficient's size (see above).
        size = np.maximum(np.abs(x), np.asarray(floor, dtype=float))
        cleared[used] = np.abs(step) * LOG_MAX <= size[used]
    return cleared


def _no_convergence(
    neg_ll: Callable,
    point: npt.NDArray,
    v: npt.NDArray,
    d: "tuple[float, ...]",
    j: int,
    H: npt.NDArray,
) -> "bool | None":
    """Whether Newton's method cannot be shown to converge along the
    profile of parameter ``j`` through ``point`` (direction ``v``, with
    ``v[j] = 1``), where the objective's first two derivatives are ``d``:
    it has no curvature, or Kantorovich's ``h = |f'''| |f'| / f''^2`` is
    above 1/2 with the curvature falling the way the likelihood rises (see
    above). ``H`` is the Hessian at the fit, near ``point``.

    ``f'''`` is the rate of change of the profile's curvature, the Schur
    complement of the Hessian in ``j``, from the curvature a quarter of a
    Newton step either side. Autograd's third derivative along the line
    was rounding noise at a stopped runaway, where the derivatives are
    near 1e-7: its sign changed with the build, so a WeibullAFT with a
    fixed coefficient warned on one Python and not on another. The
    curvature needs second derivatives only, which are well conditioned
    there. Where it cannot be formed, the line's own third derivative is
    used, and ``None`` (no verdict along this line) is returned where that
    is not finite either."""
    d1, d2 = d[:2]
    if not d2 > 0.0:
        return True
    half = 0.125 * abs(d1 / d2)
    d3 = None
    if half > 0.0:
        ahead = _profile_curvature(neg_ll, point + half * v, j, H, v)
        behind = _profile_curvature(neg_ll, point - half * v, j, H, v)
        if ahead is not None and behind is not None:
            d3 = (ahead - behind) / (2.0 * half)
    if d3 is None:
        line = _line_derivatives(neg_ll, point, v, order=3)
        if line is None:
            return None
        d3 = line[2]
    try:
        return d1 * d3 > 0.5 * d2**2
    except OverflowError:
        # A curvature past 1e154 (an ExpoWeibull's shape at 1e3) is no
        # flat profile: Newton's method converges there.
        return False


def _profile_curvature(
    neg_ll: Callable,
    point: npt.NDArray,
    j: int,
    H: "npt.NDArray | None" = None,
    v: "npt.NDArray | None" = None,
) -> "float | None":
    """The curvature of the profile of parameter ``j`` at ``point``: the
    Schur complement ``H_jj - H_jo H_oo^+ H_oj`` of its Hessian, over the
    other parameters the likelihood depends on there (a frailty variance
    held at its limit has a zero row). ``None`` where the Hessian is not
    finite or cannot be taken.

    With ``H``, the Hessian at a point near ``point`` (the fit), and ``v``
    the profile direction there, the complement is found without forming
    the Hessian at ``point`` (:func:`_schur_by_products`), which costs
    one or two Hessian-vector products instead of one per parameter; the
    Hessian is formed where that does not converge."""
    if H is not None and v is not None:
        S = _schur_by_products(neg_ll, point, j, H, v)
        if S is not None:
            return S
    derivatives = search_derivatives(neg_ll, point)
    if derivatives is None or not np.all(np.isfinite(derivatives[0])):
        return None
    H = derivatives[0]
    others = [i for i in range(H.shape[0]) if i != j and np.any(H[i] != 0.0)]
    if not others:
        return float(H[j, j])
    H_oo = H[np.ix_(others, others)]
    H_oj = H[others, j]
    return float(H[j, j] - H_oj @ finite_pinv(H_oo) @ H_oj)


#: The relative accuracy to which :func:`_schur_by_products` finds a
#: profile's curvature: far below the relative change of the curvature over
#: a quarter of a Newton step that the Kantorovich test reads (``h / 4``,
#: about 1/4 at a runaway, against a threshold of 1/8), and at the level of
#: the rounding of a full Hessian's Schur complement, which loses digits to
#: cancellation where the profile is flat (1e-8 of it on a runaway in
#: ``test_no_maximum.py``, where the products are exact).
_SCHUR_RTOL = 1e-12


def _schur_by_products(
    neg_ll: Callable,
    point: npt.NDArray,
    j: int,
    H: npt.NDArray,
    v: npt.NDArray,
) -> "float | None":
    """The Schur complement of :func:`_profile_curvature` at ``point``, by
    Hessian-vector products there. It is the minimum of ``w' H(point) w``
    over the ``w`` with ``w_j = 1`` (and 0 for a parameter whose row of
    ``H`` is zero), which conjugate gradients find from the fit's profile
    direction ``v``, preconditioned by ``H``'s block of the other
    parameters, the Hessian a short step away. Near a maximum ``v`` is the
    answer to rounding and one product is taken; on a runaway's plateau,
    a few. The error in the minimum is ``r' H_oo^{-1} r`` for the residual
    ``r``, which is run down to :data:`_SCHUR_RTOL` of it. ``None`` where
    ``H`` or a product is not finite, or it has not converged in as many
    steps as there are parameters, plus one."""
    if not np.all(np.isfinite(H)):
        # (LAPACK can fail to return from a matrix with an infinity in it)
        return None
    others = [i for i in range(H.shape[0]) if i != j and np.any(H[i] != 0.0)]
    try:
        with ignoring_warnings(message="Output seems independent"):
            hvp = make_hvp(neg_ll)(point)[0]
            w = np.zeros(point.size)
            w[j] = 1.0
            w[others] = v[others]
            Hw = np.asarray(hvp(w), dtype=float)
            if not others:
                return float(Hw[j]) if np.isfinite(Hw[j]) else None
            M = finite_pinv(H[np.ix_(others, others)])
            r = -Hw[others]
            z = M @ r
            rz = float(r @ z)
            p = z
            for _ in range(len(others) + 2):
                S = float(w @ Hw)
                if not (np.isfinite(S) and np.all(np.isfinite(Hw))):
                    return None
                if abs(rz) <= _SCHUR_RTOL * abs(S):
                    return S
                u = np.zeros(point.size)
                u[others] = p
                Hu = np.asarray(hvp(u), dtype=float)
                pAp = float(p @ Hu[others])
                if not (np.isfinite(pAp) and pAp > 0.0 and rz > 0.0):
                    return None
                alpha = rz / pAp
                w = w + alpha * u
                Hw = Hw + alpha * Hu
                r = r - alpha * Hu[others]
                z = M @ r
                rz, rz_old = float(r @ z), rz
                p = z + (rz / rz_old) * p
    except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None
    return None


def _start_derivatives(
    neg_ll: Callable, start: npt.ArrayLike
) -> "tuple[npt.NDArray, npt.NDArray] | None":
    """The gradient and Hessian of ``neg_ll`` at ``start``, for
    :func:`_flat_at_start`; ``None`` where they cannot be taken or are not
    finite."""
    x0 = np.asarray(start, dtype=float)
    try:
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(message="Output seems independent"),
        ):
            g0 = np.asarray(grad(neg_ll)(x0), dtype=float)
            H0 = np.asarray(hessian(neg_ll)(x0), dtype=float)
    except (TypeError, ValueError, ArithmeticError):
        return None
    if not (np.all(np.isfinite(g0)) and np.all(np.isfinite(H0))):
        return None
    return g0, H0


def _flat_at_start(
    neg_ll: Callable,
    start: npt.ArrayLike,
    v: npt.NDArray,
    derivatives: Any = False,
) -> bool:
    """Whether ``neg_ll`` has neither slope nor curvature along ``v`` at
    ``start``, to rounding: its derivatives along ``v`` within ``size *
    eps`` of the size of its gradient and Hessian there (the tolerance of
    ``numpy.linalg.matrix_rank``), so that ``v`` is a direction the
    likelihood does not depend on at all. A likelihood running off to a
    supremum does depend on it, most of all near the start; one whose
    covariates are collinear (each level of a factor coded, with no
    intercept) does not, anywhere, and is no concern of this check (CoxPH
    warns of it as collinear). ``derivatives`` are those of
    :func:`_start_derivatives` at ``start``, if the caller has them."""
    if derivatives is False:
        derivatives = _start_derivatives(neg_ll, start)
    if derivatives is None:
        return False
    g0, H0 = derivatives
    tol = g0.size * float(np.finfo(float).eps)
    size = float(np.dot(v, v))
    slope = abs(float(np.dot(g0, v)))
    curvature = abs(float(v @ H0 @ v))
    return bool(
        slope <= tol * np.linalg.norm(g0) * np.sqrt(size)
        and curvature <= tol * np.linalg.norm(H0, 2) * size
    )


def _profile(
    neg_ll: Callable, x: npt.NDArray, H: npt.NDArray, j: int
) -> "tuple[npt.NDArray, npt.NDArray]":
    """``(point, direction)``: parameter ``j``'s profile line (see
    :func:`runaway_coefficients`), with ``H`` the Hessian at ``x``. The
    direction is not finite where it cannot be found."""
    rest = [i for i in range(x.size) if i != j]
    v = np.zeros(x.size)
    v[j] = 1.0
    point = x.copy()
    if not rest:
        return point, v
    try:
        # The pseudo-inverse: a parameter with no curvature to rounding (a
        # frailty variance at its boundary of 0) is not moved.
        inv_rr = finite_pinv(H[np.ix_(rest, rest)])
        v[rest] = -inv_rr @ H[rest, j]
        # Newton steps on the other parameters, with the coefficient held
        # and their Hessian held at its value at x; a step that does not
        # lower the objective ends it (it has converged to rounding, or the
        # Hessian is no guide there).
        gradient = grad(neg_ll)
        f0 = float(neg_ll(point))
        for _ in range(_POLISH_STEPS):
            step = inv_rr @ gradient(point)[rest]
            trial = point.copy()
            trial[rest] = trial[rest] - step
            f1 = float(neg_ll(trial))
            if not (np.isfinite(f1) and f1 < f0):
                break
            point, f0 = trial, f1
    except (TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        v[rest] = np.nan
    return point, v


def _line_derivatives(
    neg_ll: Callable, point: npt.NDArray, v: npt.NDArray, order: int = 2
) -> "tuple[float, ...] | None":
    """The first ``order`` (2 or 3) derivatives of ``neg_ll`` at ``point``
    along ``v``, or ``None`` where they are not finite (or cannot be
    taken). The third is taken only where :func:`_no_convergence` cannot
    form the profile's curvature: it costs several times the first two
    (#501)."""
    if not np.all(np.isfinite(v)):
        return None
    moving = v != 0

    def line(t: Any) -> Any:
        return neg_ll(point + t * v)

    def moving_only(t: Any) -> Any:
        # The parameters that do not move held as constants, so that a
        # derivative that is not finite in one of them (a Gamma baseline's
        # shape near 0) cannot reach the line's.
        return neg_ll(
            np.array(
                [p + t * u if m else p for p, u, m in zip(point, v, moving)]
            )
        )

    out: "tuple[float, ...]"
    for along in (line,) if moving.all() else (line, moving_only):
        try:
            with ignoring_warnings(message="Output seems independent"):
                # autograd says so of a derivative that is constant (a
                # likelihood linear along the line); it is 0, not a fault
                if order == 2:
                    d1, d2 = value_and_grad(grad(along))(0.0)
                    out = float(d1), float(d2)
                else:
                    d1 = grad(along)(0.0)
                    d2, d3 = value_and_grad(grad(grad(along)))(0.0)
                    out = float(d1), float(d2), float(d3)
        except (TypeError, ValueError, ArithmeticError):
            return None
        if np.all(np.isfinite(out)):
            return out
    return None


#: The most Newton steps taken on the other parameters before a profile is
#: read (see ``_profile``); they start within the optimiser's
#: tolerance of their optimum, and two or three reach rounding.
_POLISH_STEPS = 10
