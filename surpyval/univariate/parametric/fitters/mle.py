from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from ..parametric import Parametric

import numpy.typing as npt
from autograd import hessian, jacobian
from autograd.numpy.linalg import inv
from scipy.optimize import OptimizeResult

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric._limits_touched import on_the_way
from surpyval.univariate.parametric._maximum_exists import read_data
from surpyval.univariate.parametric._weighted import searched_neg_ll
from surpyval.univariate.parametric.fitters import (
    OPTIMUM_GTOL,
    Gradient,
    _usable,
    is_local_minimum,
    minimize_with_gradient,
    preconditioned_bfgs,
    search_floor,
)
from surpyval.univariate.parametric.fitters._curve_ceiling import (
    ceiling_above,
    is_there_a_best,
)
from surpyval.univariate.parametric.fitters._logistic_peaks import (
    ages_of,
    top_beside,
)
from surpyval.univariate.parametric.fitters._offset_peaks import (
    held_minimum,
    higher_peak,
)
from surpyval.univariate.parametric.fitters._one_curve import (
    Top,
    peaks_of,
    the_highest,
)
from surpyval.univariate.parametric.fitters._share_law import (
    power_law_with_share,
)
from surpyval.univariate.parametric.fitters._truncated_limits import (
    another_peak,
    higher,
    past_the_family,
)
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    Limit,
    best_limit,
    likelihood_at,
    limits_bound,
    member_above,
    runs_off,
    truncated_rows,
)
from surpyval.univariate.parametric.fitters.concave import (
    Coordinates,
    flat_of,
    lost_proof_tells,
    prove_in,
)
from surpyval.univariate.parametric.fitters.direct_offset import (
    solve_offset,
)
from surpyval.univariate.parametric.fitters.direct_shape import (
    DIRECT,
    Solved,
    solve,
    solve_with_zeros,
)
from surpyval.univariate.parametric.fitters.hazard_ratio_proof import (
    coordinates_with_ratio,
)
from surpyval.univariate.parametric.fitters.no_ceiling import (
    offset_has_no_ceiling,
)
from surpyval.univariate.parametric.fitters.offset_formula import (
    higher_by_formula,
)
from surpyval.univariate.parametric.fitters.offset_higher_peak import (
    higher_offset_peak,
)
from surpyval.univariate.parametric.fitters.offset_proof import (
    prove_offset,
    seen_from,
)
from surpyval.univariate.parametric.fitters.offset_verdict import (
    offset_verdict,
)
from surpyval.univariate.parametric.fitters.offset_windows_best import (
    IN_A_FIT,
    best_in_windows,
    is_windowed,
)
from surpyval.univariate.parametric.fitters.one_peak import prove_one_peak
from surpyval.univariate.parametric.fitters.runaway import (
    runaway_coefficients,
    search_derivatives,
)
from surpyval.univariate.parametric.fitters.share_proof import prove_shares
from surpyval.univariate.parametric.fitters.windowed_generalized_gamma import (
    is_beside,
    runs_to_a_law,
)
from surpyval.utils.aliases import canonical_name, is_own
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import PASSED_CHECKS, estimates_only_active
from surpyval.utils.silent_rows import telling
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.weights import mean_weight

# The optimiser ladder: gradient methods first, then the derivative-free
# fallbacks. ``None`` stands for "no derivative"; "jac" and "hess" for the
# autograd ones.
_LADDER = (
    ("BFGS", "jac", None),
    ("TNC", "jac", None),
    ("Newton-CG", "jac", "hess"),
    ("Nelder-Mead", None, None),
    ("Powell", None, None),
)

MLE_FAILED = (
    "MLE Failed; returning the optimiser's starting point "
    "(a probability-plot fit, or a rougher initial guess where "
    "the distribution has none) instead. "
    "Try making the values of the data closer to "
    "1 by dividing or multiplying by some constant."
    "\n\nAlternately try setting the `init` keyword in"
    " the `fit()`"
    " method to a value you believe is closer. "
    "A good way to do this is to set any shape parameter to 1 "
    "and any scale parameter to the mean of the data "
    "(or its inverse)."
    "\n\nModel returned with the initial guesses."
)


#: How much less likely than the best law that a family tends to on truncated
#: data a search can stop, on its way there (``_Judge.nears_a_law``).
_NEAR_A_LAW = 1e-2


class _Search(NamedTuple):
    """What the optimiser ladder found."""

    res: Any
    optimizer: str
    verified: bool
    #: The positions in the search vector of the parameters along which
    #: the likelihood has no finite maximum (see ``_runaway``); empty
    #: where none was found.
    runaway: tuple[int, ...] = ()
    #: A start off the bound of a parameter whose likelihood rises off it
    #: (``_OnBounds.off``), or at a second peak (``another_peak``), for
    #: the caller to search from (#579).
    off_bound: "npt.NDArray | None" = None
    #: Whether the runaway was found by the family's limit fitting the
    #: data at least as well as the answer (see ``_search``, #616, and
    #: ``_beside_a_limit``), rather than by Newton's test. (With none named,
    #: the search stopped on its way to such a limit: ``nears_a_law``.)
    by_limit: bool = False
    #: The positions of the positive parameters falling to 0 at a verified
    #: answer (``_Judge.falling_to_0``): the likelihood has no maximum
    #: there. The answer is kept and compared as the verified one it is,
    #: and the caller says what it is worth. Or of those on their way to a
    #: limit of the family on truncated data (``past_the_family``).
    falling: tuple[int, ...] = ()
    #: Whether a verified answer looked like a runaway to Newton's test, and
    #: is none, as it is more likely than every limit of the family
    #: (``_Judge.beats_the_laws``): the likelihood is nearly level there, and
    #: its top can be some way on.
    level: bool = False


def _negative_log_likelihood(model: "Parametric") -> Callable[..., Any]:
    """The objective: the negative log-likelihood of the search vector.

    With ``transform`` the vector is in the unbounded search space and
    the fixed parameters are filled in (``const``) before it is mapped to
    the bounded parameters (``inv_trans``). The offset, zero-inflation and
    LFP parameters are then split off the ends.
    """
    # Function that adds in any fixed parameters
    const = model.fitting_info["const"]
    # Inverse transform function for parameters. i.e. from (None, None) to
    # correct bounded values
    inv_trans = model.fitting_info["inv_trans"]

    def fun(
        params: Any,
        offset: bool = False,
        lfp: bool = False,
        zi: bool = False,
        transform: bool = True,
        gamma: float = 0,
        f0: float = 0,
        p: float = 1,
    ) -> Any:
        # Transform parameters from (-Inf, Inf) range to parameter
        # to correct bounded values
        if transform:
            params = inv_trans(const(params))

        # Unpack offset, zi, lfp parameters
        if offset:
            gamma, *params = params

        if zi:
            *params, f0 = params

        if lfp:
            *params, p = params

        return model.dist._neg_ll_func(
            model.surv_data, *params, gamma, f0, p, hr=model.hr
        )

    return fun


def _kept_hessian(
    hess: Callable[..., Any],
) -> tuple[Callable[..., Any], dict]:
    """``hess`` (or any derivative) that keeps its last value, and the
    dict it keeps it in.

    The Hessian at the verified answer (see ``is_local_minimum``) is the
    one the covariance needs too, where no parameter is held: kept, not
    taken twice. On a large sample it is the dearest part of the check.
    """
    hess_at: dict = {}

    def hess_kept(x: npt.NDArray, *args: Any) -> Any:
        key = np.asarray(x, dtype=float).tobytes()
        if key not in hess_at:
            hess_at.clear()
            hess_at[key] = hess(x, *args)
        return hess_at[key]

    return hess_kept, hess_at


def _rung_starts(method: str, init: npt.NDArray, first_success: Any) -> list:
    """Where a rung starts its search.

    From the first rung's answer that reported success, or from the
    initial guess (Nelder-Mead from both, Powell from the guess).
    """
    if method == "Powell" or first_success is None:
        return [init]
    if method == "Nelder-Mead":
        return [init, first_success[0].x]
    return [first_success[0].x]


def _run_rung(
    fun: Callable[..., Any],
    method: str,
    x0: npt.NDArray,
    args: tuple,
    jac_i: Any,
    hess_i: Any,
    floor: Any,
    obj_scale: float,
    callback: "Callable[[npt.NDArray], None] | None" = None,
) -> Any:
    """One search of one rung of the ladder from ``x0``; ``callback``, for
    BFGS, watches its iterates (``_Judge.watch``)."""
    opts = {"maxfun": 1000} if method == "TNC" else {"maxiter": 1000}
    if method == "BFGS":
        # Scaled per parameter (see ``search_floor``) and per
        # observation: the negative log-likelihood itself
        # moves with the data's units, so ``|f(x0)|`` is not a
        # scale free normaliser for it (see
        # ``preconditioned_bfgs``).
        return preconditioned_bfgs(
            fun,
            x0,
            args,
            jac_i,
            opts,
            floor=floor,
            obj_scale=obj_scale,
            callback=callback,
        )
    return minimize_with_gradient(
        fun, x0, args, jac_i, method=method, hess=hess_i, options=opts
    )


#: How many BFGS iterations pass before ``_Judge.watch`` first checks one.
_WATCH_EVERY = 100

#: The relative tolerance of comparing a point's negative log-likelihood
#: with the offset family's limit's (``_Judge.toward_limit``, #627).
_LIMIT_RTOL = 1e-7

#: The most offsets the profile before a runaway by the limit is read at
#: (``_profile_offsets``), and the least ratio of their distances below
#: the data.
_PROFILE_POINTS = 8
_PROFILE_RATIO = 4.0

#: How far out it is read beyond the point that the search reached: this
#: many times the range of the data below them.
_PROFILE_FAR = 1000.0


def _profile_offsets(high: float, start: float, reached: float) -> list:
    """The offsets ``_Judge.interior_beats_limit`` reads the profile at:
    from the search's ``start`` towards the offset it ``reached`` (both
    below ``high``, the data's least value), spaced geometrically in
    their distance below ``high`` (a flat maximum is wide in it), at most
    ``_PROFILE_POINTS`` of them, ``reached`` itself left out (the search's
    own point is there); none where the search did not move down."""
    d_start, d_reached = high - start, high - reached
    if not (0 < d_start < d_reached and np.isfinite(d_reached)):
        return []
    span = np.log(d_reached / d_start)
    ratio = max(_PROFILE_RATIO, np.exp(span / _PROFILE_POINTS))
    count = int(np.ceil(span / np.log(ratio)))
    return [high - d_start * ratio**i for i in range(count)]


def _seed_data(surv_data: Any) -> Any:
    """The data as the distributions' starts read them (as
    ``_initial_guess`` imputes them): an interval at its midpoint, a
    left-censored value as observed, the truncation dropped; ``None``
    where no value is finite."""
    from surpyval.univariate.parametric._fit_inputs import (
        imputed_data,
        ranges_to_start_from,
    )

    x = np.asarray(surv_data.x, dtype=float)
    c = np.asarray(surv_data.c)
    n = np.asarray(surv_data.n)
    if x.ndim == 2:
        x, c = ranges_to_start_from(x, c)
        with np.errstate(all="ignore"):
            x = np.where(np.isfinite(x[:, 1]), x.mean(axis=1), x[:, 0])
    c = np.where(c == 1, 1, 0)
    finite = np.isfinite(x)
    if not np.any(finite & (c == 0)):
        return None
    return imputed_data(x[finite], c[finite], n[finite])


def _runaway(
    fun: Callable[..., Any],
    args: tuple,
    x: npt.NDArray,
    init: npt.NDArray,
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None" = None,
    floor: "float | npt.ArrayLike" = 0.0,
    keep: "Callable[[int, float], bool] | None" = None,
) -> tuple[int, ...]:
    """The positions of the parameters along which the likelihood has no
    finite maximum near ``x``, a point a rung stopped at, searched from
    ``init``: Newton's method cannot converge along their profiles
    (``runaway_coefficients``, the regression fits' check, #392), and
    ``keep`` holds (see ``_Judge.keep``). ``derivatives`` are the Hessian
    and gradient at ``x``, where the caller has them, and ``floor`` the
    parameters' least sizes for its gate (see ``_cleared``)."""
    with (
        np.errstate(all="ignore"),
        ignoring_warnings(message="Output seems independent"),
    ):
        runaway = tuple(
            runaway_coefficients(
                lambda u: fun(u, *args),
                x,
                list(range(len(x))),
                init,
                derivatives,
                floor,
                keep,
            )
        )
    if runaway and not _on_the_floor(
        fun, args, x, runaway, derivatives, floor
    ):
        return ()
    return runaway


def _on_the_floor(
    fun: Callable[..., Any],
    args: tuple,
    x: npt.NDArray,
    runaway: tuple[int, ...],
    derivatives: "tuple[npt.NDArray, npt.NDArray] | None",
    floor: "float | npt.ArrayLike",
) -> bool:
    """Whether the parameters other than ``runaway`` are at their best
    values at ``x``, as they are on a search following the likelihood's
    rise along the parameters running off: the likelihood curves down in
    each of their directions (to rounding), and Newton's step to their
    best values moves none by as much as its own size.

    A search stopped against a kink or a jump in the likelihood is not
    following a rise, whatever Newton's test says along a profile there:
    a custom spline whose cumulative hazard jumps at its knot stopped
    BFGS after eight iterations with the other parameters' Hessian
    indefinite and their Newton step 12 times their sizes, read as a
    runaway, and the search ended there, 9 below the maximum the ladder's
    later rungs reached. At each runaway in the tests the step was at most
    a tenth of the sizes. Where the derivatives cannot be taken, the
    runaway stands."""
    others = [i for i in range(len(x)) if i not in runaway]
    if not others:
        return True
    if derivatives is None:
        derivatives = search_derivatives(
            lambda u: fun(u, *args), np.asarray(x, dtype=float)
        )
    if derivatives is None:
        return True
    H, g = (np.asarray(d, dtype=float) for d in derivatives)
    H_o, g_o = H[np.ix_(others, others)], g[others]
    if not (np.all(np.isfinite(H_o)) and np.all(np.isfinite(g_o))):
        return True
    size = np.maximum(np.abs(np.asarray(x, dtype=float)), floor)[others]
    # (a parameter at 0 with no floor given is measured in its unit)
    size = np.where(size > 0, size, 1.0)
    # In units of the parameters' sizes, where the Hessian is conditioned
    H_o = H_o * np.outer(size, size)
    g_o = g_o * size
    eig = np.linalg.eigvalsh(H_o)
    if eig[0] < -1e-8 * max(np.max(np.abs(eig)), 1.0):
        return False
    step = finite_lstsq(H_o, g_o, rcond=None)[0]
    return bool(np.max(np.abs(step)) < 1.0)


class _OnBounds(NamedTuple):
    """The parameters of a search's point that are on a bound of their
    space (``_Judge.on_bounds``)."""

    #: Their positions in the search vector.
    held: tuple[int, ...] = ()
    #: The steepest rise of the likelihood off its bound among them, per
    #: observation and per unit of the parameter (0 where it falls off
    #: every bound).
    rise: float = 0.0
    #: The natural parameters with each one the likelihood rises off moved
    #: off its bound to the middle of its range, where its searched value
    #: moves it most (a start just inside the bound, ``p = 0.99``, is where
    #: the search's tolerance is met at once, the likelihood so flat in
    #: it): a start for another search (``optimised_fit``); ``None`` where
    #: it rises off none.
    off: "npt.NDArray | None" = None


class _Judge(NamedTuple):
    """How ``_search`` judges a rung's best point.

    A likelihood with no finite maximum keeps rising towards a supremum as
    a parameter runs off, and no rung can verify a point on the way: each
    runs until its own limit, and the ladder ran them all (an ExpoWeibull
    whose ``mu`` ran off took 23 s, every rung; #584). So after the first
    rung that stops short of a verified maximum, the point it reached is
    checked as the regression fits check theirs (``_runaway``), and a
    runaway ends the search. Otherwise the ladder goes on as before, and
    a later rung's point is checked too where it is on the way to the
    family's limit as the offset runs to -inf (``toward_limit``): the
    first rung can stop somewhere unrelated to the runaway a later one
    finds (#616).
    """

    fun: Callable[..., Any]
    jac: Callable[..., Any]
    hess_kept: Callable[..., Any]
    args: tuple
    init: npt.NDArray
    floor: Any
    obj_scale: float
    #: ``(natural, bounds, free, edge, corner)``: the map from the search
    #: vector to the full vector of natural parameters, their bounds, the
    #: position in it of each searched (free) parameter, and the positions
    #: of those at an edge where the likelihood is unbounded at a point of
    #: the search: a family's own edges, and an offset run onto the first
    #: failure (see ``_space``).
    space: tuple
    #: The runaways found while watching a search, by the point's bytes.
    found: dict
    #: The last few iterates of the search watched (``watch``).
    last: list
    #: The negative log-likelihood of the family's limit as an offset
    #: runs to -inf, fitted to the data, or ``None`` (``offset_limit``).
    limit: Callable[[], "float | None"]
    #: The model being fitted.
    model: Any = None
    #: Filled where a verified point is one of ``_Search.level``.
    level: "list | None" = None

    def watch(self) -> Callable[[npt.NDArray], None]:
        """A BFGS callback that checks its iterates for a runaway
        (``_runaway``) at iterations 100, 200, 400, ..., and ends the
        search on one. A search running off spends its iterations on the
        way out (1000 of them on the ExpoWeibull of #584, 98% of its fit)
        and an ordinary one converges in tens, before the first check;
        doubling the interval keeps the checks' cost below a fixed share
        of the iterations between them."""
        count = [0]

        def callback(x: npt.NDArray) -> None:
            self.last[:] = self.last[-2:] + [np.array(x, dtype=float)]
            count[0] += 1
            k, rest = divmod(count[0], _WATCH_EVERY)
            if rest or k & (k - 1):
                return
            runaway = _runaway(
                self.fun, self.args, x, self.init, keep=self.keep(x)
            )
            if runaway and not self.beats_the_laws(x):
                self.found[np.asarray(x, dtype=float).tobytes()] = runaway
                raise StopIteration

        return callback

    def last_iterate(self) -> "OptimizeResult | None":
        """The last of the last few iterates of the search watched
        (``watch``) whose likelihood is finite, as a result; ``None``
        where there is none. (BFGS can step onto a point where it is not:
        an offset LogLogistic's search vector from 5e5 to -3e10, #627.)"""
        for x in self.last[::-1]:
            with np.errstate(all="ignore"):
                f = float(self.fun(x, *self.args))
            if np.all(np.isfinite(x)) and np.isfinite(f):
                return OptimizeResult(x=x, fun=f, success=False, message="")
        return None

    def keep(self, x: npt.NDArray) -> Callable[[int, float], bool]:
        """What else a parameter ``j`` that Newton's method cannot
        converge along at ``x`` must show to be running off there, with
        ``slope`` the derivative along its profile:

        - The profile is flat, to the verification's own tolerance
          (``is_local_minimum``: per observation, in the parameter's
          search unit). A search on its way to a supremum stops only where
          the rise has become too small to follow; one that stopped
          anywhere else (its line search failed against a wall where the
          likelihood is not defined, its iterations ran out on a slope)
          says nothing about where the likelihood goes. Or, for an
          offset running to -inf, the family's limit there fits the data
          at least as well as the point reached, and as any offset on
          the way (``runs_to_limit``): the rise then goes on to that
          limit, though it may never look flat on the way (#599).
        - For an offset moved down, the point fits the data no better
          than that limit (``beats_limit``), flat or not: one that fits
          better is short of the limit, and so of a run to it (#627).
        - The likelihood rises towards an infinite end of the parameter's
          range. Towards a finite bound the rise ends at the bound, a
          maximum on the edge of the space (an Exponential's offset at
          the first failure), not a runaway; the families that can have
          no maximum there check it themselves (``_warn_if_at_limit``,
          ``_warn_if_offset_at_limit``).
        """
        natural, bounds, free = self.space[:3]
        size = np.maximum(np.abs(x), np.asarray(self.floor, dtype=float))

        def keep(j: int, slope: float) -> bool:
            flat = abs(slope) * size[j] / self.obj_scale < OPTIMUM_GTOL
            if self.beats_limit(x):
                return False
            if not flat and not self.runs_to_limit(x):
                return False
            ahead = np.array(x, dtype=float)
            # (each parameter's map is monotone and its own)
            ahead[j] -= np.sign(slope) * size[j]
            with np.errstate(all="ignore"):
                now = float(natural(x)[free[j]])
                then = float(natural(ahead)[free[j]])
            low, high = bounds[free[j]]
            if then > now:
                return high is None or not np.isfinite(high)
            if then < now:
                return low is None or not np.isfinite(low)
            return False

        return keep

    def toward_limit(self, x: npt.NDArray) -> bool:
        """Whether ``x`` is on the way to the family's limit as its offset
        runs to -inf (``offset_limit``): the search has moved the offset
        down from where it started, and the limit fits the data at least
        as well as ``x`` does. ``keep`` checks that the parameter running
        off rises towards an infinite end: the offset itself, or the
        shape that makes up for it.

        An offset LogNormal or Gamma fitted to data with a long left tail
        (an observation at -1 below the rest at 9 to 22) runs its offset
        down towards their limit, the Normal (the Gamma's shape up with
        it, the LogNormal's sigma down to 0); but the likelihood
        approaches the Normal's only as ``1 / |gamma|``, so a search
        stopped at gamma = -2765 was still 7 times the verification's
        tolerance from flat, every rung of the ladder ran, and the fits
        ended "unverified" after 4-17 s (#599).

        "At least as well" is to a relative tolerance (``_LIMIT_RTOL``):
        far out the family's likelihood is computed to rounding, and the
        limit's own fit is a maximum only to its verification's
        tolerance, so a point on the way can come out a hair better than
        the limit (a Weibull 1.8e-7 below the Gumbel's, #627)."""
        gap = self._limit_gap(x)
        return gap is not None and gap[0] >= -gap[1]

    def beats_limit(self, x: npt.NDArray) -> bool:
        """Whether ``x`` has its offset moved down from the start and
        fits the data better than the family's limit (beyond
        ``toward_limit``'s tolerance): the search is then not running off
        towards the limit, whose likelihood the family only approaches,
        however flat the profile looks there. An offset LogNormal stopped
        at gamma = -141, 0.012 better than the Normal, was called a
        runaway though its maximum is near -150 (#627)."""
        gap = self._limit_gap(x)
        return gap is not None and gap[0] < -gap[1]

    def runs_to_limit(self, x: npt.NDArray) -> bool:
        """Whether the search reaching ``x`` runs off towards the family's
        limit: ``toward_limit``, and no offset on its way there, before
        ``x`` or beyond it, fits the data better than the limit
        (``interior_beats_limit``). The likelihood can have a very flat
        maximum just below the limit's, past which the search ran (a
        LogNormal's 0.003 better than the Normal's, #627); this is the
        test before calling a runaway by the limit."""
        return self.toward_limit(x) and not self.interior_beats_limit(x)

    def _limit_gap(self, x: npt.NDArray) -> "tuple[float, float] | None":
        """``(here - limit, tolerance)``: how much worse ``x`` fits the
        data than the family's limit as the offset runs to -inf, and the
        tolerance of the comparison; ``None`` for a fit without an offset
        (or one whose limit is not known), and where the search has not
        moved the offset down from its start."""
        if not self.args[0]:
            return None
        natural = self.space[0]
        with np.errstate(all="ignore"):
            moved_down = float(natural(x)[0]) < float(natural(self.init)[0])
        if not moved_down:
            return None
        limit = self.limit()
        if limit is None:
            return None
        with np.errstate(all="ignore"):
            here = float(self.fun(x, *self.args))
        if not np.isfinite(here):
            return None
        return here - limit, _LIMIT_RTOL * max(abs(limit), 1.0)

    def interior_beats_limit(self, x: npt.NDArray) -> bool:
        """Whether an offset below the search's start fits the data
        better than the family's limit (beyond ``toward_limit``'s
        tolerance), its other parameters at their best for it: a profile
        of the likelihood over the offset, at points spaced geometrically
        in their distance below the data (``_profile_offsets``). Where
        one does, the likelihood has a maximum on the way, short of the
        limit, and the search ran past it, or stopped before it: an offset
        LogNormal at -19 had "no finite maximum", with one at -222.

        The search ran its offset down from the start, so a maximum it
        passed is between the two, and one it has not reached beyond
        ``x``. The profile is not read nearer the data than the start,
        where the likelihood rises towards the first failure without bound
        for a density infinite at its origin (``corner``), a different end
        of the search."""
        limit = self.limit()
        if limit is None:
            return False
        tol = _LIMIT_RTOL * max(abs(limit), 1.0)
        for value in self._offset_profile(x):
            if value < limit - tol:
                return True
        return False

    def _offset_profile(self, x: npt.NDArray) -> Any:
        """The profile negative log-likelihood at the offsets
        ``_profile_offsets`` gives between the start and ``x``, and from
        ``x`` on out to ``_PROFILE_FAR``, one at a time: at each, the
        distribution's own parameters searched with the offset held, from
        the distribution's start for the data shifted by it
        (``_offset_seed``). A point whose search fails is skipped."""
        natural, _, free = self.space[:3]
        model = self.model
        if model is None or not free or free[0] != 0:
            return
        with np.errstate(all="ignore"):
            values = np.array(natural(x), dtype=float)
            start = float(natural(self.init)[0])
        high = model.bounds[0][1]
        if high is None or not np.isfinite(high):
            return
        seed_data = _seed_data(model.surv_data)
        if seed_data is None:
            return
        transform = model.fitting_info["transform"]
        k = len(model.dist.parameter_names)
        reached = float(values[0])
        offsets = _profile_offsets(float(high), start, reached)
        below = float(high) - reached
        far = _PROFILE_FAR * float(np.ptp(np.asarray(seed_data.x)))
        while 0 < below <= far:
            offsets.append(float(high) - below)
            below *= _PROFILE_RATIO
        for gamma in offsets:
            point = values.copy()
            try:
                with np.errstate(all="ignore"):
                    seed = model.dist._offset_seed(seed_data, gamma)
                    point[: 1 + k] = seed
                    u = np.asarray(transform(point), dtype=float)[free]
            except (ValueError, ArithmeticError, TypeError, IndexError):
                continue
            if not np.all(np.isfinite(u)):
                continue
            value = self._held_offset_minimum(u)
            if value is not None:
                yield value

    def _held_offset_minimum(self, u: npt.NDArray) -> "float | None":
        """The least negative log-likelihood a BFGS search over the search
        vector's other parameters finds from ``u``, its offset (first)
        held; ``None`` where it is not finite."""
        found = held_minimum(self.fun, self.args, u)
        return None if found is None else found[0]

    def corner(self, x: npt.NDArray) -> "OptimizeResult | None":
        """Where a search that stopped short of a verified maximum at
        ``x`` is going, if that is onto the first failure with the offset
        (#622): the result to end the search with, else ``None``.

        That is ``x`` itself where its offset is already there and the
        density at its origin is not finite and positive
        (``_offset_corner``): the likelihood is unbounded there. And it is
        the point on the first failure with the other parameters as at
        ``x`` (within half the distance ``_offset_corner`` allows), where
        the search has moved the offset up from its start with a density
        infinite at its origin (a Weibull, Gamma or LogLogistic shape
        below 1) and the likelihood there is higher than at ``x``: the
        search was stopped on its way there by the steepening rise (BFGS's
        line search fails on it), and with such a density the likelihood
        of data without truncation keeps rising as the offset moves up
        however the other parameters are set (each density, survival and
        interval term rises as its point moves towards the origin), so
        the corner is where the search goes and the rest of the ladder
        took it there in 5,000 to 15,000 evaluations. (An interior maximum,
        where there is one, has a shape above 1, since below 1 the
        likelihood rises with the offset everywhere.)"""
        natural, _, free = self.space[:3]
        if not self.args[0] or 0 not in free:
            return None
        model = self.model
        if self.space[4](x):
            with np.errstate(all="ignore"):
                f = float(self.fun(x, *self.args))
            return OptimizeResult(x=x, fun=f, success=False, message="")
        gap = model.dist._first_failure_gap(model.surv_data, model.zi)
        if gap is None:
            return None
        x1, close = gap
        with np.errstate(all="ignore"):
            values = np.array(natural(x), dtype=float)
            start = float(natural(self.init)[0])
            core = values[1 : 1 + len(model.dist.parameter_names)]
            f0 = float(np.asarray(model.dist.df(np.array([0.0]), *core))[0])
        if not (np.isposinf(f0) and start < values[0] < x1):
            return None
        values[0] = x1 - 0.5 * close
        u = np.asarray(model.fitting_info["transform"](values), dtype=float)
        u = u[free]
        with np.errstate(all="ignore"):
            f_x = float(self.fun(x, *self.args))
            f_u = float(self.fun(u, *self.args))
        if not (np.all(np.isfinite(u)) and f_u < f_x):
            return None
        return OptimizeResult(x=u, fun=f_u, success=False, message="")

    def falling_to_0(self, x: npt.NDArray, f: float) -> tuple[int, ...]:
        """The positive parameters on their way to 0 at ``x``, a point
        that passed the verification and where the negative log-likelihood
        is ``f``: the data are fitted no worse, to rounding, at a tenth and
        at a thousandth of the parameter, the others as they are, and at 0
        itself there is no likelihood.

        The likelihood then has no maximum, as no member of the family has
        a 0 there. Truncated data can ask for it: an Exponential's rate on
        lives that are, on average, in the later half of their windows.
        Where the likelihood is defined at 0, that is a maximum on the
        edge of the space (a hazard term of a ``CustomDistribution`` that
        the data do without).

        The search follows such a rise until it is within the
        verification's tolerance, and the curvature where it stops can be
        rounding (a Gamma's in its shape, whose derivatives are
        differences), so the likelihood itself is asked (#2098)."""
        natural, bounds, free = self.space[:3]
        offset, lfp, zi = self.args[:3]
        with np.errstate(all="ignore"):
            values = natural(x)

        def at(i: int, value: float) -> float:
            trial = values.copy()
            trial[i] = value
            with np.errstate(all="ignore"):
                try:
                    return float(self.fun(trial, offset, lfp, zi, False))
                except (ArithmeticError, ValueError):
                    return np.nan

        found = []
        level = f + 1e-12 * max(abs(f), 1.0)
        for k, i in enumerate(free):
            if tuple(bounds[i]) != (0, None):
                continue
            if (
                at(i, values[i] / 10.0) <= level
                and at(i, values[i] / 1000.0) <= level
                and not np.isfinite(at(i, 0.0))
            ):
                found.append(k)
        return tuple(found)

    def on_bounds(self, x: npt.NDArray) -> _OnBounds:
        """The parameters at ``x`` on a bound of a range bounded at both
        ends (a limited-failure ``p`` of 1, a zero-inflation ``f0`` of 0),
        and whether the likelihood rises off it.

        Such a parameter is searched as a scaled arctanh, whose bounds are
        at infinity: on its way to a bound the parameter reaches it in
        floating point, the likelihood stops depending on its searched
        value, and its gradient and curvature there are zero or rounding.
        So a zero gradient says nothing about it, and the Hessian's
        positive rounding passed the verification: a Weibull with
        ``lfp=True`` on monthly return counts ran ``p`` to 1, where the
        likelihood rises as ``p`` moves off it, and reported a verified
        maximum 3.8 below the one at ``p = 0.059`` (#579). A parameter is
        on its bound where the likelihood is the same, to rounding, a
        millionth of the way closer to it (as ``verified_maximum`` tests
        it), and the likelihood rises off the bound where it is higher
        (beyond rounding) a millionth of the range into it, the other
        parameters as they are."""
        natural, bounds, free = self.space[:3]
        offset, lfp, zi = self.args[:3]
        if not any(None not in bounds[i] for i in free):
            # No parameter has a range bounded at both ends
            return _OnBounds()

        def at(values: npt.NDArray) -> float:
            # The likelihood of the natural parameters
            return float(self.fun(values, offset, lfp, zi, False))

        with np.errstate(all="ignore"):
            values = natural(x)
            f = at(values)
        if not np.isfinite(f):
            return _OnBounds()
        level = 1e-12 * max(abs(f), 1.0)
        held, rise, off = [], 0.0, None
        for k, i in enumerate(free):
            low, high = bounds[i]
            if low is None or high is None:
                continue
            width = float(high) - float(low)
            for bound, inward in ((low, 1.0), (high, -1.0)):
                toward, away = values.copy(), values.copy()
                toward[i] = bound + (values[i] - bound) * 1e-6
                away[i] = bound + inward * 1e-6 * width
                with np.errstate(all="ignore"):
                    f_toward, f_away = at(toward), at(away)
                if not abs(f_toward - f) <= level:
                    continue
                held.append(k)
                if f_away < f - level:
                    slope = (f - f_away) / (1e-6 * width) / self.obj_scale
                    rise = max(rise, slope)
                    off = np.array(values if off is None else off)
                    off[i] = bound + inward * 0.5 * width
                break
        return _OnBounds(tuple(held), rise, off)

    def offset_does_not_matter(self, x: npt.NDArray) -> bool:
        """Whether the likelihood is the same, to rounding, at the offsets
        about the one at ``x``: the data then say nothing about it there,
        and ``x`` is no maximum in it, though its gradient is zero.

        Only an Exponential has such offsets, those that no life spans
        (``_flat_offsets``); the likelihood itself is asked too, as with a
        limited-failure population it can depend on them."""
        natural, _, free = self.space[:3]
        offset, lfp, zi = self.args[:3]
        if not offset or 0 not in free or self.model is None:
            return False
        data = self.model.surv_data
        times = np.asarray(data.x, dtype=float)
        with np.errstate(all="ignore"):
            values = np.array(natural(x), dtype=float)
        flat = self.model.dist._flat_offsets(
            values[0], times, np.asarray(data.c), np.asarray(data.t)[:, 0]
        )
        if flat is None:
            return False
        below, above = flat
        if not np.isfinite(below):
            finite = times[np.isfinite(times)]
            below = values[0] - float(np.max(finite) - np.min(finite))

        def at(gamma: float) -> float:
            trial = values.copy()
            trial[0] = gamma
            with np.errstate(all="ignore"):
                return float(self.fun(trial, offset, lfp, zi, False))

        f = at(values[0])
        level = 1e-9 * max(abs(f), 1.0)
        return all(
            abs(at(values[0] + 0.9 * (end - values[0])) - f) <= level
            for end in (below, above)
            if np.isfinite(end)
        )

    def beats_the_laws(self, x: npt.NDArray) -> bool:
        """Whether ``x``, of a location-scale family's fit to truncated
        data, shows that the likelihood has a maximum: it is more likely
        than every law that the family tends to there
        (``_truncated_maximum``), or the rows prove that some member is. No
        parameter runs off then, however level the likelihood looks: 200,000
        lives seen from 1 on, of a power law, have a LogNormal of ``mu`` -178
        that is 0.17 above every law, and Newton's method did not converge
        along its profile."""
        limit, value = self._laws_at(x)
        return limit is not None and (limit.passed or limit.beaten_by(value))

    def nears_a_law(self, x: npt.NDArray) -> bool:
        """Whether ``x``, of a location-scale family's fit to truncated
        data, is on its way to the best of the laws that the family tends
        to there (``_truncated_maximum``): no more likely than it, by less
        than ``_NEAR_A_LAW``, with no member that is more likely found.

        A rung that stops there has a gradient too small to follow and no
        maximum ahead, and the others only took it further out, at up to a
        thousand evaluations each: 7.5 s for a ``Discretize(LogNormal)`` on
        eight units."""
        limit, value = self._laws_at(x)
        model = self.model
        return (
            limit is not None
            and not limit.beaten_by(value)
            and limit.log_likelihood - value < _NEAR_A_LAW
            and member_above(model.dist, model.surv_data, hr=model.hr) is None
        )

    def _laws_at(self, x: npt.NDArray) -> "tuple[Limit | None, float]":
        """The best of the laws that a location-scale family tends to on
        truncated data, and the log-likelihood of ``x``; ``None`` for a fit
        of anything else, and where those laws do not bound the likelihood
        (``limits_bound``)."""
        model = self.model
        if model is None or not _is_plain(model, any_hr=True):
            return None, np.nan
        dist, data = model.dist, model.surv_data
        limit = best_limit(dist, data)
        if limit is None or not limits_bound(dist, data):
            return None, np.nan
        with np.errstate(all="ignore"):
            params = self.space[0](x)
            return limit, likelihood_at(dist, data, params, model.hr)

    def short_of_a_law(self, x: npt.NDArray) -> bool:
        """Whether ``x``, on its way out, is below the best of the laws
        that the family tends to by more than ``_NEAR_A_LAW``: how near
        depended on the unit of time."""
        limit, value = self._laws_at(x)
        if limit is None or not np.isfinite(limit.log_likelihood):
            return False
        return bool(value < limit.log_likelihood - _NEAR_A_LAW)

    def worth(self, res: Any) -> float:
        """The negative log-likelihood to judge a search's end ``res`` by:
        its own, or, where that seems more likely than the laws that the
        family tends to and is not, the one that keeps its digits
        (``likelihood_at``). A Weibull with a shape of 2e-15 came out 1.06
        above a law that none can pass, being 0.21 below it, and was taken in
        place of the point that had reached the law."""
        own = float(res.fun)
        limit, value = self._laws_at(res.x)
        if limit is None or not np.isfinite(limit.log_likelihood):
            return own
        rounded = limit.beaten_by(-own) and not limit.beaten_by(value)
        return -value if rounded and np.isfinite(value) else own

    def _verified_without(self, x: npt.NDArray, held: tuple) -> bool:
        """Whether ``x`` is a verified maximum in its components other
        than ``held`` (``is_local_minimum`` on them)."""
        keep = [k for k in range(len(x)) if k not in held]
        if not keep:
            return True
        with np.errstate(all="ignore"):
            g = np.asarray(self.jac(x, *self.args), dtype=float)[keep]
            H = np.atleast_2d(
                np.asarray(self.hess_kept(x, *self.args), dtype=float)
            )[np.ix_(keep, keep)]
        floor = np.broadcast_to(
            np.asarray(self.floor, dtype=float), np.shape(x)
        )
        return is_local_minimum(
            lambda _: 0.0,  # (only the derivatives are read)
            lambda _: g,
            lambda _: H,
            np.asarray(x, dtype=float)[keep],
            floor=floor[keep],
            obj_scale=self.obj_scale,
        )

    def verdict(self, x: npt.NDArray, check: bool) -> tuple[bool, tuple]:
        """``(verified, runaway)`` at ``x``, a rung's best point: whether
        it is a verified maximum (``is_local_minimum``) and, if not and
        ``check``, the parameters running off there (``_runaway``).

        A verified point is checked too, through the gate alone where it
        is a maximum (the Hessian it was verified with, and its Newton
        step against the parameters' sizes): a likelihood that flattens
        towards a supremum can pass the verification far out on the way
        to it (a Normal at mu = -2.9e8, #594). Then it is a runaway, not
        a maximum.

        A parameter on a bound of its space (``on_bounds``) is held out
        of the test, and it is a maximum there where the likelihood does
        not rise off the bound by more than the verification's tolerance
        (``OPTIMUM_GTOL`` per observation, as ``at_boundary_maximum``).
        Where it rises at all, the fit also searches from off the bound
        (``optimised_fit``) and keeps the better answer.

        An offset that the likelihood does not depend on
        (``offset_does_not_matter``) is not a maximum."""
        if self.offset_does_not_matter(x):
            return False, ()
        fun, args = self.fun, self.args
        keep = self.keep(x)
        # The gradient the verification takes, kept for the check
        jac_kept, _ = _kept_hessian(self.jac)
        on = self.on_bounds(x)
        if on.held:
            if on.rise < OPTIMUM_GTOL and self._verified_without(x, on.held):
                return True, ()
        elif is_local_minimum(
            fun,
            jac_kept,
            self.hess_kept,
            x,
            args,
            floor=self.floor,
            obj_scale=self.obj_scale,
        ):
            with np.errstate(all="ignore"):
                H = np.asarray(self.hess_kept(x, *args), dtype=float)
                g = np.asarray(jac_kept(x, *args), dtype=float)
            runaway = _runaway(
                fun, args, x, self.init, (H, g), self.floor, keep
            )
            if runaway and self.beats_the_laws(x):
                runaway = ()
                if self.level is not None:
                    self.level.append(True)
            return not runaway, runaway
        if not check:
            return False, ()
        seen = self.found.get(np.asarray(x, dtype=float).tobytes())
        if seen:
            return False, seen
        # A search that ran onto an edge where the family's likelihood is
        # unbounded (``_at_unbounded_edge``) cannot be verified either.
        at_edge = self.space[3](x)
        if at_edge:
            return False, at_edge
        runaway = _runaway(fun, args, x, self.init, keep=keep)
        return False, () if runaway and self.beats_the_laws(x) else runaway


def _space(model: "Parametric") -> tuple:
    """``_Judge.space`` for ``model``'s fit."""
    const = model.fitting_info["const"]
    inv_trans = model.fitting_info["inv_trans"]
    fixed_idx = model.fitting_info["fixed_idx"]

    def natural(u: npt.NDArray) -> npt.NDArray:
        return np.asarray(inv_trans(const(u)), dtype=float)

    free = [i for i in range(len(model.bounds)) if i not in fixed_idx]
    names = sorted(model.param_map, key=model.param_map.__getitem__)

    def edge(u: npt.NDArray) -> tuple[int, ...]:
        with np.errstate(all="ignore"):
            values = dict(zip(names, natural(u)))
        at = model.dist._at_unbounded_edge(model.surv_data, values)
        return tuple(k for k, i in enumerate(free) if names[i] in at)

    def corner(u: npt.NDArray) -> tuple[int, ...]:
        # The offset's position in the search vector, where it has run
        # onto the first failure (``_offset_corner``)
        if not model.offset or 0 not in free:
            return ()
        with np.errstate(all="ignore"):
            values = natural(u)
        core = values[1 : 1 + len(model.dist.parameter_names)]
        at = model.dist._offset_corner(
            model.surv_data, values[0], core, model.zi
        )
        return (0,) if at is not None else ()

    return natural, model.bounds, free, edge, corner


def offset_limit_fit(
    model: "Parametric", any_state: bool = False
) -> Callable[[], "Parametric | None"]:
    """The family the model's distribution tends to as an offset runs to
    -inf (``_offset_limit_family``: the Normal for a LogNormal or a
    Gamma), fitted to the model's data by maximum likelihood when first
    asked for; ``None`` for a fit without an offset (or with a limited
    failure population or zero inflation, which the limit has not), for a
    family with no such limit, and where the limit's own fit did not pass
    the checks of a maximum (unless ``any_state``). The likelihood-ratio
    searches take the limit's own
    bounds as candidates (``LikelihoodRatioSearches._lr_widen``)."""
    kept: list = []

    def fit() -> "Parametric | None":
        if not kept:
            kept.append(None)
            family = getattr(model.dist, "_offset_limit_family", None)
            family = family() if family is not None else None
            if (
                not model.offset
                or model.lfp
                or model.zi
                or model.hr != 1
                or family is None
            ):
                return None
            from surpyval.utils.no_maximum import quiet_maximum_warnings

            with ignoring_warnings(), quiet_maximum_warnings():
                try:
                    limit = family._fit_from_surpyval_data(model.surv_data)
                except (ValueError, ArithmeticError):
                    return None
            if any_state or limit.maximum in PASSED_CHECKS:
                kept[0] = limit
        return kept[0]

    return fit


def offset_limit(model: "Parametric") -> Callable[[], "float | None"]:
    """The negative log-likelihood, on the model's data, of the family its
    distribution tends to as an offset runs to -inf, fitted when first
    asked for (``offset_limit_fit``); ``None`` where there is no such
    fit."""
    fit = offset_limit_fit(model)

    def neg_ll() -> "float | None":
        limit = fit()
        return None if limit is None else searched_neg_ll(limit)

    return neg_ll


def offset_limit_fits(model: "Parametric", neg_ll: float) -> bool:
    """Whether the family that the model's distribution tends to as its
    offset runs to -inf fits the data at least as well as the model does,
    with the negative log-likelihood ``neg_ll``. ``False`` where there is
    none to compare (``offset_limit``): on truncated data it can have no
    maximum of its own."""
    limit = offset_limit(model)()
    if limit is None:
        return False
    return bool(limit <= neg_ll + _LIMIT_RTOL * max(abs(limit), 1.0))


def better_offset_limit(
    model: "Parametric", neg_ll: float
) -> "Parametric | None":
    """The fit of the family that the model's distribution tends to as its
    offset runs to -inf, where that has a higher likelihood than the
    model's own fit, whose negative log-likelihood is ``neg_ll``: the
    peak found is then not the highest the family comes to. ``None`` where
    it has not, or there is none. (Every member of the limit is come as
    near to as one likes, so it counts wherever its search stopped.)"""
    limit = offset_limit_fit(model, any_state=True)()
    if limit is None or not np.isfinite(limit._neg_ll):
        return None
    reached = searched_neg_ll(limit)
    slack = _LIMIT_RTOL * max(abs(neg_ll), 1.0)
    return limit if reached < neg_ll - slack else None


def _at_corner(res: Any, judge: _Judge) -> bool:
    """Whether a rung's result stopped with its offset run onto the first
    failure (``_offset_corner``), its likelihood finite or, where a density
    infinite at its origin is evaluated there, infinite (a negative
    log-likelihood of ``-inf``)."""
    if not np.all(np.isfinite(res.x)):
        return False
    if not (np.isfinite(res.fun) or np.isneginf(res.fun)):
        return False
    return bool(judge.space[4](res.x))


#: How much more likely (in log-likelihood) than the first success another
#: point on the way to a limit of the family is for it to be the answer of a
#: ladder with no verified rung.
_WORTH_LEAVING = 1e-3


def _runs_to_a_limit(model: "Parametric", res: Any) -> bool:
    """Whether a limit that the family declares (``dist._lr_limit_nlls``, the
    GeneralizedF's) is as likely as ``res``, the best point that a ladder
    found: there is no maximum to be short of then. No other family has one,
    and theirs is not found out here: along the way from one point to a
    better one the likelihood of narrow censored Gammas, which have a maximum,
    can go on rising as that of a fit that runs off does.

    A fit with an option or a parameter held, which the limit does not
    follow, and a bootstrap's refit, of which only the estimates are used,
    count as on the way there: the search for the limit takes longer than
    such a fit."""
    find = getattr(model.dist, "_lr_limit_nlls", None)
    if find is None:
        return False
    if not _is_plain(model) or estimates_only_active():
        return True
    info, data = model.fitting_info, model.surv_data

    def neg_ll(theta: npt.NDArray) -> float:
        return float(model.dist._neg_ll_func(data, *theta, 0.0, 0.0, 1.0))

    with np.errstate(all="ignore"), ignoring_warnings():
        params = np.asarray(info["inv_trans"](info["const"](res.x)), float)
        limits = find(neg_ll, params, data).values()
    # (as the family's own warning compares the two)
    margin = 1e-9 * max(abs(float(res.fun)), 1.0)
    return bool(min(limits, default=np.inf) <= float(res.fun) + margin)


def _where_none_verified(
    model: "Parametric",
    fun: Callable[..., Any],
    derivatives: tuple[Callable[..., Any], Callable[..., Any]],
    best: tuple[Any, "str | None"],
    first_success: "tuple[Any, str] | None",
    args: tuple,
    floor: Any,
    obj_scale: float,
) -> tuple[Any, "str | None", bool]:
    """The answer of a ladder in which no rung was verified, its method, and
    whether it is verified after all: the ``best`` point found, as a search
    can stop at the top and not show it, and a later one report success
    short of it. On the way to a limit of the family (``_runs_to_a_limit``)
    the first success is kept where it is as likely to ``_WORTH_LEAVING``. The
    best point is the furthest out there, for a gain of no account, and the
    likelihood is level: a GeneralizedF's at P = 1e-12, 5e-6 above one at
    3e-5, from which its likelihood-ratio searches ended short, at a deviance
    of 3.50 for 3.84.

    Not where an end of the support is a parameter, a Uniform's: its best
    value is on the data, where the derivatives that its Wald bounds are
    made of end, and the first success is next to it. Nor on truncated data
    with a known hazard ratio: far out this likelihood is mostly rounding
    (1.5 too high for a LogLogistic with a shape of 3e-16), and the best of
    the points is the one that it raises most."""
    edge = np.isnan(np.asarray(model.dist.support, float)).any()
    far = np.any(model.hr != 1) and np.any(np.isfinite(model.surv_data.t))
    if (edge or far) and first_success is not None:
        return (*first_success, False)
    result, method = best
    top = _verified_beside(fun, derivatives, result, args, floor, obj_scale)
    if top is not None:
        result = top
    elif (
        first_success is not None
        and first_success[0].fun <= result.fun + _WORTH_LEAVING
        and _runs_to_a_limit(model, result)
    ):
        return (*first_success, False)
    # (no worse than a point that a search called a success)
    result.success = bool(result.success or first_success is not None)
    return result, method, top is not None


def _search(
    model: "Parametric",
    fun: Callable[..., Any],
    derivatives: tuple[Callable[..., Any], Callable[..., Any]],
    hess_kept: Callable[..., Any],
    init: npt.NDArray,
    args: tuple,
) -> _Search:
    """Run the optimiser ladder, stopping at the first verified rung.

    ``derivatives`` is ``(jac, hess)`` of ``fun``.

    Gradient methods go first and the derivative-free pair (Nelder-Mead,
    Powell) is the fallback for when they do not converge. Running every
    rung on every fit would mostly confirm what an earlier rung had
    already found: over 102 fits across eleven distributions the whole
    ladder agreed on the objective to 1e-10. Nelder-Mead and Powell pay
    for their robustness in function evaluations -- 50 and 22 of them
    against BFGS's 21, each O(n) -- which on a million observations is
    42% of the fit. The order and the early exit go together: stopping
    early with the derivative-free methods first would halt at
    Nelder-Mead, the most expensive rung and the one with the worst
    objective. The derivative-free methods start from the cold initial
    guess when they are reached, so the fits that need a second start
    still get one.

    "Converges" means the answer is verifiably a maximum -- its gradient
    ~0 and its Hessian positive definite (see ``is_local_minimum``) --
    not that the optimiser reported success: from a start far from the
    maximum a gradient method reports success where the likelihood first
    looks flat (a Weibull started at alpha = 1e7 stopped at beta = 0.099,
    40 below the maximum; #427). So a rung stops the ladder only when the
    best point so far is verified, which costs one gradient and one
    Hessian; a fit the first rung solves stops there. If no rung is
    verified, the answer is the best point found, after a few steps of
    Newton's method if those verify it; ``verified`` is otherwise False and
    the caller tries other starts and, failing those, warns.

    A likelihood with no finite maximum ends the search where it is found
    (see ``_Judge``): at the first rung that stops short of a verified
    maximum, inside BFGS (``_Judge.watch``), at a later rung's point on
    the way to an offset family's limit, or at a verified answer that is
    really on the way to a supremum. The answer is then the point
    checked, and ``runaway`` names the parameters running off. An offset
    fit whose rung ends unverified at a best point no better than the
    family's limit, with no offset on the way there better either
    (``_Judge.runs_to_limit``), has its offset running off too, and the
    search ends there (``by_limit``, #616, #627); so does a first BFGS
    search that overshot to a point where the likelihood is not finite,
    whose last finite iterate is such a point. And a rung that runs the
    offset onto the first failure, where the likelihood is unbounded, ends
    the search there, as does the first rung stopping on its way there
    (``_Judge.corner``, #622); the offset is then the parameter named.
    """
    there = _with_nothing_to_search(model, fun, init, args)
    if there is not None:
        return there

    jac, hess = derivatives
    by_name = {None: None, "jac": jac, "hess": hess}
    floor = search_floor(model)
    obj_scale = float(np.sum(model.data["n"]))
    best = np.inf
    best_result = None
    best_method = None
    verified = False
    first_success = None
    runaway: tuple[int, ...] = ()
    by_limit = False
    checked = False
    judge = _Judge(
        fun,
        jac,
        hess_kept,
        args,
        init,
        floor,
        obj_scale,
        _space(model),
        {},
        [],
        offset_limit(model),
        model,
        [],
    )
    below = False
    for method, jac_name, hess_name in _LADDER:
        # On its way to a law, the likelihood is nearly level in one
        # direction and Newton's method crawls along it: 12 s of the 13 s
        # that a Weibull on 35 units took, to end no nearer the law. The
        # rungs after it need no derivatives.
        if below and method == "Newton-CG":
            continue
        if method == "Newton-CG":
            near = _from_a_ridge(model, judge, derivatives, best)
            if near is not None:
                best_result, best_method, verified = near, "BFGS", True
                break
        jac_i, hess_i = by_name[jac_name], by_name[hess_name]
        for x0 in _rung_starts(method, init, first_success):
            res = _run_rung(
                fun,
                method,
                x0,
                args,
                jac_i,
                hess_i,
                floor,
                obj_scale,
                judge.watch() if not checked else None,
            )
            _count_calls(res)
            # A search that ran onto the first failure with the offset,
            # where the likelihood is unbounded (#622; see
            # ``_Judge.corner``), ends the ladder: no rung can verify a
            # maximum there, and the rest followed it into the corner in
            # thousands of evaluations
            if _at_corner(res, judge):
                best_result, best_method = res, method
                runaway = (0,)
                break
            if not _usable(res):
                continue
            if res.success and first_success is None:
                first_success = (res, method)
            worth = judge.worth(res)
            if worth < best:
                best_result, best_method, best = res, method, worth
        if runaway:
            break
        if best_result is None and not checked:
            # The first search ended where the likelihood is not finite
            # (BFGS overshot by 1e10 on its way to the family's limit):
            # its last iterate tells whether it was running off there,
            # rather than the next rung's 1,000 evaluations (#627)
            last = judge.last_iterate()
            if last is not None and judge.runs_to_limit(last.x):
                best_result, best_method = last, method
                runaway, by_limit = (0,), True
                break
        if best_result is None:
            continue
        # After the first rung that stops short of a verified maximum: is
        # the likelihood running off? Then no rung can verify it. A later
        # rung's point is checked where it is on the way to the family's
        # limit (#616).
        verified, runaway = judge.verdict(
            best_result.x, not checked or judge.toward_limit(best_result.x)
        )
        first, checked = not checked, True
        if runaway:
            best_result, verified, runaway = _unless_beside_the_top(
                judge, derivatives, best_result, runaway
            )
        if verified or runaway:
            break
        # Or onto the first failure with the offset (#622)
        corner = judge.corner(best_result.x) if first else None
        if corner is not None:
            best_result, runaway = corner, (0,)
            break
        # Or towards the family's limit as the offset runs to -inf: the
        # best point reached is no better than the limit, nor is any
        # offset on the way there (``_Judge.runs_to_limit``). No member
        # the search found fits the data better than the limit, which the
        # family only approaches, though Newton's test could not show the
        # rise there (its derivatives are rounding far out, #616). The
        # offset is the parameter that runs off. This was only asked at
        # the end of the ladder, whose rest took 1,000 to 3,000
        # evaluations to reach the same verdict (#627).
        # (Or towards one that a family with a shape besides tends to in
        # windows.)
        off = (0,) if judge.runs_to_limit(best_result.x) else ()
        runaway = off or _off_to_a_law(model, best_result)
        if runaway:
            by_limit = True
            break
        # Or towards a law that the family tends to on truncated data
        # (``_beside_a_limit`` then says so). Data that are refused but
        # for an ordinary peak are searched for that alone: the first search
        # ran past any, and those after it would crawl on towards the limit
        # (for 45 s on 5 units, to be refused)
        few = _held_to_a_count(model)
        if (
            judge.nears_a_law(best_result.x)
            or (first and len(init) == 2 and _only_a_peak_counts(model))
            or (few and _count_calls() > _MOST_CALLS)
        ):
            by_limit = True
            break
        limit, value = judge._laws_at(best_result.x)
        below = limit is not None and not limit.beaten_by(value)
        below = below or few or _crawls_with_a_share(model, best_result)

    if best_result is not None and not (verified or runaway or by_limit):
        best_result, best_method, verified = _where_none_verified(
            model,
            fun,
            derivatives,
            (best_result, best_method),
            first_success,
            args,
            floor,
            obj_scale,
        )
    off_bound = None
    falling: tuple[int, ...] = ()
    if best_result is not None:
        res = best_result
        # A verified answer stands whatever its rung reported: BFGS
        # often stops with "precision loss" at the maximum.
        res.success = res.success or verified
        if not runaway:
            on = judge.on_bounds(res.x)
            off_bound = on.off
            if verified and not on.held:
                falling = judge.falling_to_0(res.x, float(res.fun))
                if falling and judge.beats_the_laws(res.x):
                    falling = ()
    return _Search(
        res,
        best_method if best_method is not None else method,
        verified,
        runaway,
        off_bound,
        by_limit,
        falling,
        verified and bool(judge.level),
    )


def _unless_beside_the_top(
    judge: _Judge,
    derivatives: tuple[Callable[..., Any], Callable[..., Any]],
    res: Any,
    runaway: tuple[int, ...],
) -> tuple[Any, bool, tuple[int, ...]]:
    """``(res, verified, runaway)`` for the end ``res`` of a search at which
    the parameters ``runaway`` seem to run off: not where the top is within
    the rounding of the likelihood, and not short of a law of the family (the
    searches after it get there, and ``_beside_a_limit`` then names what runs
    off)."""
    top = _verified_beside(
        judge.fun, derivatives, res, judge.args, judge.floor, judge.obj_scale
    )
    if top is not None:
        return top, True, ()
    return res, False, () if judge.short_of_a_law(res.x) else runaway


def _from_a_ridge(
    model: "Parametric",
    judge: _Judge,
    derivatives: tuple[Callable[..., Any], Callable[..., Any]],
    best: float,
) -> Any:
    """The verified maximum that a search from the family's own place on a
    ridge (``dist._start_on_a_ridge``) ends at, or ``None``; no less likely,
    but for rounding, than the ``best`` of the searches so far (their least
    negative log-likelihood). In place of Newton's method, which crawls along
    the ridge."""
    fun, args = judge.fun, judge.args
    if not _is_plain(model) or not is_own(model.dist):
        return None
    start = model.dist._start_on_a_ridge(model.surv_data)
    if start is None:
        return None
    x0 = np.asarray(model.fitting_info["transform"](start), dtype=float)
    if not np.all(np.isfinite(x0)):
        return None
    res = _run_rung(
        fun,
        "BFGS",
        x0,
        args,
        derivatives[0],
        None,
        judge.floor,
        judge.obj_scale,
    )
    _count_calls(res)
    if not _usable(res):
        return None
    # (the likelihood is so level there that the search stops some way short)
    top = _verified_beside(
        fun, derivatives, res, args, judge.floor, judge.obj_scale
    )
    res = res if top is None else top
    # (one of the searches before can have stopped at the top, unverified)
    if not judge.worth(res) <= best + 1e-12 * max(abs(best), 1.0):
        return None
    return res if judge.verdict(res.x, False)[0] else None


#: How far, as a share of its scale, Newton's method may move a parameter
#: from where a search stopped for the search to have been at the top.
_AT_THE_TOP = 1e-3


def _off_to_a_law(model: "Parametric", res: Any) -> tuple[int, ...]:
    """The parameters running off where a search that stopped short, at
    ``res``, is on its way to a law that the family tends to in windows
    (``windowed_generalized_gamma``)."""
    if not _is_plain(model):
        return ()
    data, reached = model.surv_data, float(res.fun)
    return runs_to_a_law(model.dist, data, reached, _ONE_FIT.get())


def _with_nothing_to_search(
    model: "Parametric",
    fun: Callable[..., Any],
    init: npt.NDArray,
    args: tuple,
) -> _Search | None:
    """The end of a search that ends where it begins: with every parameter
    fixed, or beside a law that the family tends to in windows; ``None`` of
    any other."""
    if len(init) == 0:
        # Every parameter is fixed; there is nothing to optimise, and
        # the answer is exact
        res = OptimizeResult(
            x=init,
            success=True,
            fun=fun(init, *args),
            message="",
        )
        return _Search(res, "all parameters fixed", True)
    if not _is_plain(model):
        return None
    if not is_beside(_space(model)[0](init), _ONE_FIT.get()):
        return None
    at = np.asarray(init, dtype=float)
    res = OptimizeResult(
        x=at, success=True, fun=float(fun(at, *args)), message=""
    )
    return _Search(
        res, "beside a limit law", False, runaway=(2,), by_limit=True
    )


def _verified_beside(
    fun: Callable[..., Any],
    derivatives: tuple[Callable[..., Any], Callable[..., Any]],
    res: Any,
    args: tuple,
    floor: Any,
    obj_scale: float,
) -> Any:
    """The verified maximum next to ``res``, where a search stopped without
    one, or ``None``: up to three steps of Newton's method, none longer than
    ``_AT_THE_TOP``, that leave the value as it is to rounding.

    A search stops where the likelihood's last digits end, and its gradient
    can still be too large there: by 1e-3 where a Gamma's shape is 2e7, as
    the likelihood falls 1e7 times faster across ``alpha / beta`` than along
    it. The gradient itself shows where the top is. On the way to a limit of
    the family a step is as long as the parameter that runs off."""
    jac, hess = derivatives
    x = np.asarray(res.x, dtype=float)
    scale = np.maximum(np.abs(x), floor)
    most = float(res.fun) + 1e-10 * max(abs(float(res.fun)), 1.0)
    for _ in range(3):
        try:
            H = np.atleast_2d(np.asarray(hess(x, *args), dtype=float))
            np.linalg.cholesky(np.outer(scale, scale) * H)
            step = np.linalg.solve(H, np.asarray(jac(x, *args), dtype=float))
        except (ValueError, np.linalg.LinAlgError):
            return None
        if not np.max(np.abs(step) / scale) <= _AT_THE_TOP:
            return None
        x = x - step
        f = float(fun(x, *args))
        if not f <= most:
            return None
        if is_local_minimum(fun, jac, hess, x, args, floor, obj_scale):
            found = OptimizeResult(res)
            found.x, found.fun = x, f
            return found
    return None


#: How far, as a share of its scale, Newton's step may move a parameter from
#: a verified answer that is left where it is (:func:`_to_the_top`).
_ON_THE_TOP = 1e-5

#: The least gain in log-likelihood that a truncated fit is moved for.
_WORTH_A_MOVE = 1e-7

#: The most steps :func:`_to_the_top` takes. From where a search stops it
#: takes 2 to 10, the last ones each squaring what is left.
_TOP_STEPS = 25


def _only_a_peak_counts(model: "Parametric") -> bool:
    """Whether ``model`` is a plain truncated Gompertz whose data are refused
    unless the search ends at a peak: they prove that no member is the best
    (``gompertz_has_maximum``), or prove nothing and have too few distinct
    failures."""
    if canonical_name(model.dist) != "Gompertz" or not is_own(model.dist):
        return False
    if model.offset or model.lfp or model.zi or model.hr != 1:
        return False
    # (imported here: it imports this package)
    from surpyval.univariate.parametric._fit_inputs import too_few_distinct

    from .windowed_gompertz import gompertz_has_maximum

    data = model.surv_data
    if truncated_rows(model.dist, data) is None:
        return False
    known = gompertz_has_maximum(data)[0]
    few = too_few_distinct(data, model.dist.k) is not None
    return known is False or (known is None and few)


def _to_the_top(
    model: "Parametric",
    fun: Callable[..., Any],
    derivatives: tuple[Callable[..., Any], Callable[..., Any]],
    args: tuple,
    search: _Search,
) -> _Search:
    """``search`` with its verified answer taken by Newton's method to where
    the gradient is 0, for a family whose likelihood can be nearly level at
    its maximum (``dist._can_be_level``), or one of a place and a spread on
    truncated data.

    A search stops where the likelihood is within 1e-7 of the top. On a
    level stretch that is some way from it, and the curvature is not the
    top's: a GeneralizedGamma's standard error of ``Q`` was 75 where it is
    100 at the maximum, 0.5% further along in ``Q`` (#2043). The answer is
    kept where the steps do not settle, or end lower, or at no maximum; and
    where the first is below ``_ON_THE_TOP``, so that a fit the data
    determine does not move. A bootstrap's refits, of which only the
    estimates are used, are left as they are.

    On truncated data a place and a spread can run far out together, with the
    likelihood nearly level on the way: four of 2,000 random fits stopped 1e-6
    to 3e-5 short of the top, with a parameter up to 14% off. There the answer
    is only moved for a gain of ``_WORTH_A_MOVE`` or more."""
    level = getattr(model.dist, "_can_be_level", False)
    windowed = not level and not (model.offset or model.lfp or model.zi)
    windowed = windowed and best_limit(model.dist, model.surv_data) is not None
    if (
        not (level or windowed)
        or not search.verified
        or search.runaway
        or search.falling
        or estimates_only_active()
    ):
        return search
    jac, hess = derivatives
    x = np.asarray(search.res.x, dtype=float)
    if not len(x) or not np.all(np.isfinite(x)):
        return search
    floor = np.broadcast_to(search_floor(model), x.shape)
    before = float(search.res.fun)
    for taken in range(_TOP_STEPS):
        try:
            H = np.atleast_2d(np.asarray(hess(x, *args), dtype=float))
            step = np.linalg.solve(H, np.asarray(jac(x, *args), dtype=float))
        except (ValueError, np.linalg.LinAlgError):
            return search
        size = float(np.max(np.abs(step) / np.maximum(np.abs(x), floor)))
        if windowed and not taken:
            # (half the step along the slope is what a parabola gains)
            if not float(step @ H @ step) / 2.0 > _WORTH_A_MOVE:
                return search
        # (a step as long as the parameter is on its way to a limit)
        if not size < 0.5:
            return search
        if size <= _ON_THE_TOP:
            if not taken:
                return search
            break
        x = x - step
    else:
        return search
    # (one more: the last step squares what is left)
    x = x - step
    f = float(fun(x, *args))
    n = float(np.sum(model.data["n"]))
    most = before + 1e-12 * max(abs(before), 1.0)
    if windowed:
        most = before - _WORTH_A_MOVE / 2.0
    if not (f <= most and is_local_minimum(fun, jac, hess, x, args, floor, n)):
        return search
    res = OptimizeResult(search.res)
    res.x, res.fun = x, f
    return search._replace(res=res)


def _unverified_outcome(search: _Search) -> tuple[Any, Any, bool]:
    """``(warning, unverified_reason, use_initial)`` for the answer.

    The warning is the caller's to give (``results["_warning"]``, or
    ``warn_unverified`` with ``results["_unverified_reason"]``): it may
    try other starts, and only the answer it keeps speaks.
    """
    res = search.res
    if search.verified or search.runaway or search.by_limit:
        # (A runaway is said by the caller: "No finite maximum")
        return None, None, False
    if "Desired error not necessarily" in res.get("message", ""):
        return (
            None,
            (
                "the optimiser stopped on a loss of precision; data "
                "rescaled closer to 1 may help"
            ),
            False,
        )
    if (not res.success) or (np.isnan(res.x).any()):
        return MLE_FAILED, None, True
    return None, None, False


def _split_parameters(
    params: Any, offset: bool, zi: bool, lfp: bool
) -> tuple[Any, Any, Any, Any]:
    """``(gamma, f0, p, params)``: the extra parameters split off the ends."""
    if offset:
        gamma = params[0]
        params = params[1:]
    else:
        gamma = 0.0

    if zi:
        f0 = params[-1]
        params = params[0:-1]
    else:
        f0 = 0.0

    if lfp:
        p = params[-1]
        params = params[0:-1]
    else:
        p = 1.0
    return gamma, f0, p, params


def fitted_covariance(
    model: "Parametric",
    u_full: npt.NDArray,
    n_core: int,
    extras: tuple[Any, Any, Any],
    flags: tuple[bool, bool, bool],
    hess_at: dict,
    on_an_end: "tuple[int, ...]" = (),
) -> tuple[Any, Any]:
    """``(cov_matrix, hess_inv)`` of the fitted parameters.

    The covariance of the parameters is found from the Hessian in the
    transformed (unbounded) space used during optimisation, then mapped
    back to the bounded parameter space with the delta method. p and f0
    are estimated parameters and are included in the covariance.
    User-fixed parameters are known, not estimated, so they carry no
    variance and the free parameters get their conditional variance.
    gamma is also held at its estimate since the threshold parameter of
    an offset model is non-regular and a Wald variance for it would be
    misleading. A share on the end of its range (``on_an_end``) is held
    there too: it has no curvature on the search's scale, and beside the
    end its variance tends to 0 and the others' to what they are with it
    held. ``extras`` is ``(gamma, f0, p)`` and ``flags`` is
    ``(offset, zi, lfp)``.
    """
    from numdifftools import Hessian  # type: ignore

    gamma, f0, p = extras
    offset, zi, lfp = flags
    inv_trans = model.fitting_info["inv_trans"]
    fixed_idx = model.fitting_info["fixed_idx"]
    n_head = 1 if offset else 0
    n_total = len(u_full)
    var_idx = np.array(
        [
            i
            for i in range(n_head, n_total)
            if i not in fixed_idx and i not in on_an_end
        ],
        dtype=int,
    )

    # Embed the variance-carrying sub-vector into the full
    # transformed vector; the matrix form keeps the held entries
    # constant under autograd
    embed = np.zeros((n_total, len(var_idx)))
    embed[var_idx, np.arange(len(var_idx))] = 1.0
    u_held = np.where(embed.sum(axis=1) == 0, u_full, 0.0)

    def transformed_fun(u: npt.NDArray) -> Any:
        theta = inv_trans(embed @ u + u_held)[n_head:]
        if zi:
            *theta, f0_i = theta
        else:
            f0_i = f0
        if lfp:
            *theta, p_i = theta
        else:
            p_i = p
        return model.dist._neg_ll_func(
            model.surv_data, *theta, gamma, f0_i, p_i, hr=model.hr
        )

    def u_to_phi(u: npt.NDArray) -> Any:
        return inv_trans(embed @ u + u_held)[n_head:]

    def numeric_hessian(u: npt.NDArray) -> npt.NDArray:
        # (its warnings of steps that end in nan say nothing of the answer)
        with ignoring_warnings():
            return np.asarray(Hessian(transformed_fun)(u))

    try:
        if len(var_idx) == 0:
            cov_matrix = np.zeros((n_total - n_head, n_total - n_head))
        else:
            u_var = u_full[var_idx]
            kept = hess_at.get(np.asarray(u_var, dtype=float).tobytes())
            if n_head == 0 and len(var_idx) == n_total and kept is not None:
                hess_u = kept
            else:
                hess_u = hessian(transformed_fun)(u_var)
            # A corrupted autograd Hessian (e.g. a primitive whose
            # VJP silently drops second-order terms) shows up as
            # asymmetry; recompute numerically rather than invert
            # garbage (#270).
            asym = np.max(np.abs(hess_u - hess_u.T)) > 1e-4 * max(
                np.max(np.abs(hess_u)), 1.0
            )
            by_steps = bool(np.isnan(hess_u).any() or asym)
            if by_steps:
                hess_u = numeric_hessian(u_var)
            cov_u = inv(hess_u)
            if np.isnan(cov_u).any():
                by_steps = True
                cov_u = inv(numeric_hessian(u_var))
            model._covariance_by_steps = by_steps
            jac_u = jacobian(u_to_phi)(u_var)
            # Covariance of the extended vector (*params, p?, f0?);
            # fixed parameters have zero rows and columns
            cov_matrix = jac_u @ cov_u @ jac_u.T
        hess_inv = cov_matrix[:n_core, :n_core]
    except np.linalg.LinAlgError:
        cov_matrix = None
        hess_inv = None
    return cov_matrix, hess_inv


def _runaway_names(model: "Parametric", runaway: tuple[int, ...]) -> list:
    """The names of the parameters at ``runaway``, positions in the search
    vector (the free parameters: ``gamma``, the distribution's, ``p``,
    ``f0``)."""
    if not runaway:
        return []
    names = sorted(model.param_map, key=model.param_map.__getitem__)
    fixed_idx = model.fitting_info["fixed_idx"]
    free = [name for i, name in enumerate(names) if i not in fixed_idx]
    return [free[k] for k in runaway]


def _runaway_limits(
    model: "Parametric",
    x: npt.NDArray,
    runaway: tuple[int, ...],
) -> dict:
    """``{name: nan}`` of every parameter, where the search found any
    running off at ``x`` (``runaway``, positions in the search vector):
    a distribution's parameter is not a covariate coefficient, and no
    source defines the limit of a run-off along it, so the fit has no
    value of any parameter (#1684). One at an edge where the family's
    likelihood is unbounded at a data point (a Beta4's end on an
    observation, ``_at_unbounded_edge``), or an offset run onto the first
    failure, is not a run-off but a limit the fit reaches: with only
    those, nothing is marked."""
    if not runaway:
        return {}
    _, _, _, edge, corner = _space(model)
    with np.errstate(all="ignore"):
        at_data = set(edge(x)) | set(corner(x))
    if all(k in at_data for k in runaway):
        return {}
    return {name: float("nan") for name in model.param_map}


def _is_plain(model: "Parametric", any_hr: bool = False) -> bool:
    """Whether the fit is of the distribution's own parameters and no
    others, all of them free, without a known hazard ratio (or with one, for
    ``any_hr``)."""
    return not (
        model.offset
        or model.lfp
        or model.zi
        or (model.hr != 1 and not any_hr)
        or model.fitting_info["fixed_idx"]
    )


#: How far below 1 a limited share is put to search again from a member that
#: was found without one: where it is 1 a search cannot move it.
_OFF_ONE = 1e-3


def _beside_a_limit(
    model: "Parametric",
    search: _Search,
    params: Any,
    p: float,
    neg_ll: float,
    provable: bool = False,
) -> _Search:
    """``search``, which ended at ``params`` and a limited share ``p``, with
    ``neg_ll``, with what a limit of the family more likely than the fit says
    of it, on truncated data (``_truncated_limits``, #2043): the parameters on
    their way there (``falling``), or another peak to search from
    (``off_bound``). ``provable`` says that the likelihood is one whose
    maximum can be proven (``_prove``), which this answer was not.

    A fit with a limited share is looked at where the share is 1, to the last
    digit of a double. The likelihood is that of the fit without a share
    there, whatever the other parameters are, so where that has no maximum at
    ``params`` this one has none either. (A share that is only next to 1 says
    nothing of the kind: where 1e-15 of the units outlive their entry, one
    1e-15 below 1 makes half of those immune.) A LogNormal with a share, on
    lives with a power law's tail seen from an age on, passed the checks at a
    ``mu`` of -63057, on the way to that law."""
    if _is_plain(model, any_hr=True):
        return _held_to_a_law(model, search, params, neg_ll, provable)
    alone = not (model.offset or model.zi or model.fitting_info["fixed_idx"])
    if not (alone and model.lfp):
        return search
    if p == 1.0:
        held = _held_to_a_law(model, search, params, neg_ll, False)
        start = held.off_bound
        if start is not None and start is not search.off_bound:
            start = np.append(start, 1.0 - _OFF_ONE)
        search = held._replace(off_bound=start)
    if search.runaway or model.hr != 1 or not np.isfinite(neg_ll):
        return search
    # Units that all entered late have a law with a share, too
    law = power_law_with_share(model.dist, model.surv_data)
    if law is None or law.beaten_by(-neg_ll):
        return search
    return search._replace(
        verified=False,
        runaway=runs_off(model.dist, law),
        falling=(),
        by_limit=True,
    )


def _held_to_a_law(
    model: "Parametric",
    search: _Search,
    params: Any,
    neg_ll: float,
    provable: bool,
) -> _Search:
    """:func:`_beside_a_limit` for the family's own parameters alone."""
    dist, data = model.dist, model.surv_data
    limit = best_limit(dist, data)
    if limit is not None:
        return _held_to_the_limit(model, search, params, limit, provable)
    # (the others' laws and peaks are not known with a hazard ratio)
    if search.falling or not search.verified or model.hr != 1:
        return search
    past = past_the_family(dist, data, neg_ll)
    if past:
        return search._replace(falling=past, by_limit=True)
    running = on_the_way(dist, data, params, -neg_ll)
    if running:
        return search._replace(verified=False, runaway=running, by_limit=True)
    start = another_peak(dist, data, neg_ll, params)
    return search if start is None else search._replace(off_bound=start)


def _held_to_the_limit(
    model: "Parametric",
    search: _Search,
    params: Any,
    limit: Limit,
    provable: bool,
) -> _Search:
    """``_held_to_a_law`` for a location-scale family, whose likelihood
    has a maximum exactly where some member is more likely than the best of
    the laws that the family tends to, ``limit`` (``_truncated_maximum``).

    So the fit is held to it whatever the search made of it. One that is no
    more likely is not the maximum: the search goes on from a member that is,
    where a look for one finds it, and else the parameters run off. One that
    is more likely shows that there is a maximum, and where the search has
    not verified it, it goes on too.

    The rows alone can prove that some member is more likely
    (``Limit.passed``), by as little as 4e-8 with the failures 1e-5 of their
    spread later than the middle of the time watched. Then nothing runs off.
    A fit that is not ``provable`` stays where the search left it. The proof
    of another is tried from further out too, from any member more likely
    than it.

    A verified one can be the lower of two peaks, which windows make possible
    (a LogNormal on seven units was, at -3.199 where the other has -3.179):
    the search goes on from a member that is more likely than it, where a
    look finds one. (A short look, of 1 to 3 ms up to 1,000 rows, but where
    the likelihood is nearly level.)

    With a known hazard ratio the survival of ``z`` is one to a power: another
    fixed law with a density whose log is concave (the sum of ``hr`` times
    that of the family's own and ``1 - hr`` times that of its hazard, both
    concave; for a ratio above 1, of the density's and the survival's). So
    all of this holds, with the same three laws."""
    dist, data, hr = model.dist, model.surv_data, model.hr
    settled = limit.log_likelihood == -np.inf
    value = likelihood_at(dist, data, params, hr)
    if settled or limit.beaten_by(value):
        if not limits_bound(dist, data):
            return search
        if search.verified:
            if not np.isfinite(value):
                return search
            start = member_above(
                dist, data, value, limit, climb=search.level, hr=hr
            )
            return (
                search if start is None else search._replace(off_bound=start)
            )
        start = member_above(dist, data, hr=hr)
    else:
        ran_off = bool(search.runaway or search.falling)
        # (a search that stopped near the limit has looked already)
        looked = search.by_limit and not ran_off
        start = None if looked else member_above(dist, data, hr=hr)
        if start is None:
            if limit.passed:
                if provable:
                    level = limit._replace(log_likelihood=value)
                    start = member_above(
                        dist, data, value, level, climb=False, hr=hr
                    )
                return search._replace(
                    runaway=(), falling=(), by_limit=False, off_bound=start
                )
            if ran_off:
                return search
            return search._replace(
                verified=False, runaway=runs_off(dist, limit), by_limit=True
            )
    return search._replace(
        verified=False,
        runaway=(),
        falling=(),
        by_limit=False,
        off_bound=start,
    )


#: An offset that a search has left this close to the first failure, in
#: units of the data's spread, is tried on it (``_at_the_ends``). The
#: searches stop within about 1e-5.
_NEAR_THE_END = 1e-3
#: A share is tried at its end where the log-likelihood there, the other
#: parameters as they are, is at most this much lower: with them at their
#: best for it, the end can be the higher.
_WITHIN_REACH = 5.0


def _ends_to_try(
    model: "Parametric",
    at: Callable[[Any], float],
    values: npt.NDArray,
    free: "list[int]",
) -> "dict[int, float]":
    """``{position: end}`` of the free extra parameters whose best value
    may be the end of their range that says they are not needed, where
    ``at`` is the negative log-likelihood: a limited share of 1, a zero
    share of 0 and an offset at the first failure. A share the likelihood
    is level in is not one of them: no end of it is better than the
    other, and the share stays where the search left it."""
    names = model.param_map
    ends: "dict[int, float]" = {}
    if model.lfp:
        ends[names["lfp_p"]] = 1.0
    if model.zi:
        ends[names["f0"]] = 0.0
    shares = tuple(ends)
    if model.offset:
        gap = model.dist._first_failure_gap(model.surv_data, model.zi)
        if gap is not None:
            spread = gap[1] / float(np.sqrt(np.finfo(float).eps))
            if abs(values[names["gamma"]] - gap[0]) <= _NEAR_THE_END * spread:
                ends[names["gamma"]] = gap[0]
    if not ends:
        return {}
    f = at(values)
    level = 1e-6 * max(abs(f), 1.0)
    out = {}
    for i, end in ends.items():
        if i not in free:
            continue
        there, beside, half = values.copy(), values.copy(), values.copy()
        there[i] = end
        # What the likelihood tends to on the way there: a failure at age
        # 0 has a density with a zero share of 0, and a probability with
        # any other, and the two cannot be compared
        nearer = end + (values[i] - end) * 1e-9
        beside[i] = values[i] if nearer == end else nearer
        f_there = at(there)
        if i in shares:
            half[i] = 0.5
            if abs(f_there - at(half)) <= level:
                continue
        if f_there - f <= _WITHIN_REACH and abs(f_there - at(beside)) <= level:
            out[i] = end
    return out


def _at_the_ends(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> "tuple[_Search, tuple[int, ...]]":
    """``search`` with each share or offset whose best value is the end of
    its range set exactly there, the others at their best for it, and the
    positions of those set.

    Such a parameter is searched on a scale on which the end is at
    infinity, so a search stops short of it, where the likelihood has
    stopped rising by more than its tolerance: an offset Exponential on
    1,000 lives 5e-6 before the first of them, 5e-4 below the maximum in
    log-likelihood. The end is taken where the likelihood, with the others
    at a verified maximum beside it, is at least as high as where the
    search stopped."""
    x = np.asarray(search.res.x, dtype=float)
    if search.runaway or not np.all(np.isfinite(x)):
        return search, ()
    info = model.fitting_info
    fixed_idx = info["fixed_idx"]
    free = [i for i in range(len(model.bounds)) if i not in fixed_idx]
    flags = (model.offset, model.lfp, model.zi)

    def natural(u: Any) -> Any:
        return info["inv_trans"](info["const"](u))

    def at(values: Any) -> Any:
        return fun(values, *flags, False)

    with np.errstate(all="ignore"), ignoring_warnings():
        values = np.asarray(natural(x), dtype=float)
        ends = _ends_to_try(model, lambda v: float(at(v)), values, free)
        best, f = search, float(search.res.fun)
        set_there: "tuple[int, ...]" = ()
        # All of them together, then each by itself
        tries = [ends] if ends else []
        if len(ends) > 1:
            tries += [{i: end} for i, end in ends.items()]
        for some in tries:
            found = _held_at(model, at, natural, (x, free), some)
            if found is None:
                continue
            # (as good as the search's answer, and better than with more
            # of them on their ends)
            tie = 1e-12 * max(abs(f), 1.0)
            if found.fun <= f + (-tie if set_there else tie):
                best = search._replace(res=found, verified=True)
                f, set_there = float(found.fun), tuple(some)
    return best, set_there


def _held_at(
    model: "Parametric",
    at: Callable[[Any], Any],
    natural: Callable[[Any], Any],
    where: "tuple[npt.NDArray, list[int]]",
    ends: "dict[int, float]",
) -> "OptimizeResult | None":
    """The best fit with the parameters ``ends`` (``{position: end}``) on
    their ends, searched from ``where`` (a point of the search, and the
    positions of the parameters in it), as a result whose ``x`` is on them
    in floating point; ``None`` where the search for the others does not
    end at a verified maximum."""
    x, free = where
    on = np.array([i in ends for i in range(len(model.bounds))])
    end_values = np.array([ends.get(i, 0.0) for i in range(len(on))])
    rest = [k for k, i in enumerate(free) if i not in ends]
    embed = np.zeros((len(x), len(rest)))
    embed[rest, range(len(rest))] = 1.0
    held = np.where(embed.sum(axis=1) == 0, x, 0.0)

    def beside_the_ends(v: Any) -> Any:
        return at(np.where(on, end_values, natural(np.dot(embed, v) + held)))

    try:
        best = OptimizeResult(
            x=x[rest], fun=float(beside_the_ends(x[rest])), success=True
        )
        if rest:
            best = _polished(
                beside_the_ends,
                best,
                float(np.sum(model.data["n"])),
                np.broadcast_to(search_floor(model), x.shape)[rest],
            )
    except (ValueError, ArithmeticError, TypeError):
        return None
    if best is None or not np.isfinite(best.fun):
        return None
    u = np.dot(embed, best.x) + held
    sides = {
        model.param_map.get("lfp_p"): 1.0,
        model.param_map.get("f0"): -1.0,
    }
    for i, end in ends.items():
        k = free.index(i)
        for far in _FAR_OUT:
            if natural(u)[i] == end:
                break
            u[k] = np.copysign(far, sides.get(i, x[k]))
        else:
            return None
    return OptimizeResult(x=u, fun=float(best.fun), success=True, message="")


#: Where on the search's scale a parameter is on its end in floating point.
#: (Beyond 745 the distance from an end of 0 is 0.)
_FAR_OUT = (20.0, 40.0, 80.0, 400.0, 740.0, 800.0, 0.0)


def _polished(
    fun: Callable[[Any], Any], res: Any, n: float, floor: npt.NDArray
) -> Any:
    """``res``, taken to a verified minimum of ``fun`` from where it is, or
    ``None`` where that is not reached. A last step of Newton's method takes
    it there to rounding: the search stops within its tolerance, which is
    not the same place in other units."""
    jac = Gradient(fun)
    better = preconditioned_bfgs(fun, res.x, (), jac, floor=floor, obj_scale=n)
    if _usable(better) and better.fun <= res.fun:
        res = better
    H = np.atleast_2d(hessian(fun)(res.x))
    if not is_local_minimum(
        fun, jac, lambda x: H, res.x, floor=floor, obj_scale=n
    ):
        return None
    try:
        x = res.x - np.linalg.solve(H, np.asarray(jac(res.x), dtype=float))
    except np.linalg.LinAlgError:
        return res
    f = float(fun(x)) if np.all(np.isfinite(x)) else np.inf
    if f <= res.fun + 1e-12 * max(abs(res.fun), 1.0):
        res = OptimizeResult(res)
        res.x, res.fun = x, f
    return res


def _prove_with_shares(
    model: "Parametric",
    fun: Callable[..., Any],
    hess_at: dict,
    search: _Search,
    on_an_end: "tuple[int, ...]",
) -> "tuple[_Search, float | None, tuple[int, ...]]":
    """:func:`_prove` for a fit with a limited share, zeros or both
    (``fitters.share_proof``): ``search``, how far its answer can be below
    the maximum (``None`` where there is no proof) and the positions of the
    shares on an end of their range. Where the proof comes upon parameters
    that fit better, the search is to go on from them (``off_bound``)."""
    info = model.fitting_info
    x = np.asarray(search.res.x, dtype=float)
    seen = _known_offset(model)
    if (
        seen is None
        # (zeros have a place of their own beside an offset)
        or (model.offset and model.zi)
        or model.hr != 1
        or not np.all(np.isfinite(x))
        or (model.lfp and model.param_map["lfp_p"] in info["fixed_idx"])
    ):
        # (a share that can fail that is held ties the zeros' share to the
        # rest, and is not known to leave one peak)
        return search, None, on_an_end
    full = np.asarray(info["const"](x), dtype=float)
    values = np.asarray(info["inv_trans"](full), dtype=float)
    data, start = seen
    k, names = model.dist.k, model.param_map
    core = slice(start, start + k)
    free = [i for i in range(len(values)) if i not in info["fixed_idx"]]
    p = float(values[names["lfp_p"]]) if model.lfp else 1.0
    f0 = float(values[names["f0"]]) if model.zi else 0.0
    options = (bool(model.lfp), bool(model.zi))
    proof = prove_shares(
        model.dist,
        data,
        (values[core], p, f0),
        options,
        _covariance_at(model, hess_at, x, core),
        {
            i - start: v
            for i, v in held_values(model).items()
            if start <= i < start + k
        },
        bool(model.zi) and names["f0"] in info["fixed_idx"],
    )
    if proof.short_by is None and not proof.higher:
        return search, None, on_an_end
    found = values.copy()
    found[core] = proof.params
    if model.lfp:
        found[names["lfp_p"]] = proof.p
    if model.zi:
        found[names["f0"]] = proof.f0
    if proof.higher:
        # (a share on its end is where a search cannot leave it)
        for name, end in (("lfp_p", 1.0), ("f0", 0.0)):
            if name in names and found[names[name]] == end:
                found[names[name]] = abs(end - 1e-3)
        return search._replace(off_bound=found), None, on_an_end
    res = OptimizeResult(search.res)
    if proof.moved:
        with np.errstate(all="ignore"):
            u = np.asarray(info["transform"](found), dtype=float)[free]
        for name, end, side in (("lfp_p", 1.0, 1.0), ("f0", 0.0, -1.0)):
            i = names.get(name) if options[name == "f0"] else None
            if i is None or i not in free:
                continue
            on_an_end = tuple(j for j in on_an_end if j != i)
            if found[i] == end:
                for far in _FAR_OUT[:-1]:
                    u[free.index(i)] = np.copysign(far, side)
                    if info["inv_trans"](info["const"](u))[i] == end:
                        break
                on_an_end += (i,)
        if not np.all(np.isfinite(u)):
            return search, None, on_an_end
        res.x = u
        res.fun = float(fun(u, model.offset, model.lfp, model.zi, True))
        if not res.fun <= search.res.fun + 1e-12 * max(
            abs(search.res.fun), 1.0
        ):
            return search, None, on_an_end
    res.success = True
    return _Search(res, search.optimizer, True), proof.short_by, on_an_end


def _covariance_at(
    model: "Parametric", hess_at: dict, x: npt.NDArray, core: slice
) -> "npt.NDArray | None":
    """The covariance of the family's own parameters from the Hessian that
    the search was verified with at ``x``, where it was kept."""
    info = model.fitting_info
    H = hess_at.get(x.tobytes())
    if H is None or not np.all(np.isfinite(H)):
        return None

    def natural(u: Any) -> Any:
        return info["inv_trans"](info["const"](u))

    try:
        J = np.atleast_2d(jacobian(natural)(x))
        cov = J @ np.linalg.inv(np.atleast_2d(H)) @ J.T
    except np.linalg.LinAlgError:
        return None
    return cov[core, core]


def _concave_in(model: "Parametric") -> "Coordinates | None":
    """The coordinates in which the likelihood of ``model``'s fit is
    concave (``fitters.concave``), so that its maximum can be proven;
    ``None`` where none are known: for a family not listed there, on data
    it is not listed for, and for a fit with an offset, a limited share or
    zero inflation (:func:`_prove_with_shares`). An offset held at a value
    is not one: the data are as seen from it (:func:`_known_offset`)."""
    known = _known_offset(model)
    if known is None or model.lfp or model.zi:
        return None
    data, start = known
    held = held_values(model)
    held = {i - start: v for i, v in held.items() if i >= start}
    return coordinates_with_ratio(model.dist, data, held, model.hr)


def _known_offset(model: "Parametric") -> "tuple[Any, int] | None":
    """The data as a fit without an offset would have them
    (``fitters.offset_proof.seen_from``) and the position of the family's
    first parameter, where the offset is held at a value or there is none;
    ``None`` where it is estimated."""
    if not model.offset:
        return model.surv_data, 0
    gamma = held_values(model).get(0)
    data = None if gamma is None else seen_from(model.surv_data, gamma)
    return None if data is None else (data, 1)


def held_values(model: "Parametric") -> "dict[int, float]":
    """The parameters the user fixed: ``{position: value}``."""
    info = model.fitting_info
    held = info["fixed_idx"]
    if not held:
        return {}
    values = info["inv_trans"](info["const"](info["init"]))
    return {i: float(values[i]) for i in held}


def _prove(
    model: "Parametric",
    fun: Callable[..., Any],
    hess_at: dict,
    known: Coordinates,
    search: _Search,
) -> "tuple[_Search, float | None]":
    """``search`` with its answer proven to be the maximum, and how far
    below it the log-likelihood can be at most; or as it is, and ``None``,
    where there is no proof (``fitters.concave``).

    The answer stays where it is where it is proven there. Where it is
    more than ``PROVEN_WITHIN`` short, or the search gave up on a stretch
    so flat that it took it for a run-off, Newton's method takes it the
    rest of the way, and the proof is of where that ends."""
    info = model.fitting_info
    held = held_values(model)
    seen = _known_offset(model)
    if seen is None:
        return search, None
    data, start = seen
    core = slice(start, start + model.dist.k)

    def natural(u: Any) -> Any:
        return info["inv_trans"](info["const"](u))

    x = np.asarray(search.res.x, dtype=float)
    if not np.all(np.isfinite(x)):
        x = np.asarray(info["init"], dtype=float)
    # The covariance from the Hessian the search was verified with
    cov = None
    H = hess_at.get(x.tobytes())
    if H is not None and np.all(np.isfinite(H)):
        try:
            J = np.atleast_2d(jacobian(natural)(x))
            cov = (J @ np.linalg.inv(np.atleast_2d(H)) @ J.T)[core, core]
        except np.linalg.LinAlgError:
            cov = None
    params = np.array(natural(x), dtype=float)
    proven = prove_in(
        lambda p: model.dist._neg_ll_func(
            data, *p, 0.0, 0.0, 1.0, hr=model.hr
        ),
        (known.to, known.back, known.positive),
        flat_of(
            model.dist.k,
            [known.held[i - start](v) for i, v in held.items() if i >= start],
        ),
        params[core],
        cov,
    )
    if proven is None or not proven[0].holds:
        return search, None
    proof, values = proven[0], params
    values[core] = proven[1]
    res = search.res
    if proof.moved or not np.array_equal(x, res.x):
        free = [i for i in range(len(values)) if i not in held]
        x = np.asarray(info["transform"](values), dtype=float)[free]
        res = OptimizeResult(res)
        res.x, res.fun = x, float(fun(x, model.offset, False, False, True))
    res.success = True
    return (
        _Search(res, search.optimizer, True),
        proof.short_by,
    )


def _prove_the_offset(
    model: "Parametric",
    fun: Callable[..., Any],
    search: _Search,
    on_an_end: "tuple[int, ...]",
) -> "tuple[_Search, float | None, tuple[int, ...]]":
    """:func:`_prove` for an estimated offset, on a family whose likelihood
    has an upper limit with one (``fitters.offset_proof``), and the positions
    of the parameters on an end of their range: the offset, where the first
    failure is proven to be its best value."""
    info = model.fitting_info
    x = np.asarray(search.res.x, dtype=float)
    if (
        not model.offset
        or model.lfp
        or model.zi
        or model.hr != 1
        or info["fixed_idx"]
        or not np.all(np.isfinite(x))
    ):
        return search, None, on_an_end
    values = np.asarray(info["inv_trans"](x), dtype=float)
    proven = prove_offset(
        model.dist, model.surv_data, float(values[0]), values[1:]
    )
    if proven is None:
        return _to_the_formula(model, fun, search), None, on_an_end
    found = np.append(proven[0], proven[1])
    res = OptimizeResult(search.res)
    on_it = on_an_end
    if found.tolist() != values.tolist():
        u = np.asarray(info["transform"](found), dtype=float)
        if found[0] == values[0]:
            u[0] = x[0]
        elif found[0] == model.bounds[0][1]:
            for far in _FAR_OUT[:-1]:
                u[0] = np.copysign(far, x[0])
                if info["inv_trans"](u)[0] == found[0]:
                    break
            on_it = (*on_an_end, 0)
        f = float(fun(u, True, False, False, True))
        if not f <= search.res.fun + 1e-9 * max(abs(search.res.fun), 1.0):
            return search, None, on_an_end
        res.x, res.fun = u, f
    res.success = True
    return _Search(res, search.optimizer, True), proven[2], on_it


#: How far before the first failure, in ranges of the failures, an offset is
#: from where the likelihood is so level that a search can stop short.
_FAR_OFFSET = 2.0


def _peaks_of_none(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> "tuple[_Search, bool | None]":
    """``search``, of a fit with an offset that ended without a peak, and
    whether the likelihood is proven to have none (``True`` where it rises
    from far below the data, else ``False``), or ``None``. Where it is proven
    to have one after all, the search is taken there."""
    info = model.fitting_info
    if (
        not model.offset
        or model.lfp
        or model.zi
        or info["fixed_idx"]
        or (search.verified and not search.runaway)
        or not offset_has_no_ceiling(
            model.dist, model.surv_data, None, bool(model.zi)
        )
    ):
        return search, None
    kept = _ONE_FIT.get()
    kept = {} if kept is None else kept
    if "offset" not in kept:
        kept["offset"] = offset_verdict(
            model.dist, model.surv_data, float(model.hr)
        )
    known = kept["offset"]
    if known is None:
        return search, None
    if not known.peaks:
        # (one with a shape below 1 is not ruled out by a count above it)
        return search, None if known.least_shape else bool(known.rises)
    at = np.append(known.gamma, known.params)
    return _taken_to(model, fun, search, at), None


def _taken_to(
    model: "Parametric",
    fun: Callable[..., Any],
    search: _Search,
    values: npt.NDArray,
) -> _Search:
    """``search`` at a peak of a likelihood with an offset that was found
    another way: ``values`` are the offset and the parameters."""
    res = OptimizeResult(search.res)
    with np.errstate(all="ignore"):
        res.x = np.asarray(model.fitting_info["transform"](values), float)
        res.fun = float(fun(res.x, True, False, False, True))
    if not (np.all(np.isfinite(res.x)) and np.isfinite(res.fun)):
        return search
    res.success = True
    return _Search(res, search.optimizer, True)


def _best_in_windows(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> _Search:
    """``search``, of a Weibull with an offset on data in windows that ran
    off or ended without a peak, taken to the best with a shape above 1
    (``fitters.offset_windows_best``) where that is found, and is a peak."""
    info, data = model.fitting_info, model.surv_data
    if (
        model.lfp
        or model.zi
        or info["fixed_idx"]
        or (search.verified and not search.runaway)
        or not is_windowed(data)
    ):
        return search
    kept = _ONE_FIT.get()
    kept = {} if kept is None else kept
    if "windows" not in kept:
        kept["windows"] = best_in_windows(
            model.dist, data, float(model.hr), IN_A_FIT
        )
    best = kept["windows"]
    if best is None or not best.settled or best.params is None:
        return search
    if best.params[2] == 1.0:
        # (a slope is left there: a shape below 1 is more likely next to it)
        return search
    found = _taken_to(model, fun, search, best.params)
    if offset_has_no_ceiling(model.dist, data, None, False):
        return found
    return found if found.res.fun <= search.res.fun else search


def _to_a_higher_peak(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> _Search:
    """``search``, of a fit with an offset, or the highest peak that a look
    over every offset sees (``fitters.offset_higher_peak``) where that is
    above where it ended: it can have stopped at a lower one, and the highest
    can be a narrow one next to the first failure (#2564)."""
    info = model.fitting_info
    x = np.asarray(search.res.x, dtype=float)
    if (
        model.lfp
        or model.zi
        or info["fixed_idx"]
        or not np.all(np.isfinite(x))
        or not np.isfinite(search.res.fun)
    ):
        return search
    values = np.asarray(info["inv_trans"](x), dtype=float)
    data, hr = model.surv_data, float(model.hr)
    level = -float(
        model.dist._neg_ll_func(data, *values[1:], values[0], 0.0, 1.0, hr=hr)
    )
    if not np.isfinite(level):
        return search
    level += _HIGHER + 1e-9 * abs(level)
    peak = higher_offset_peak(model.dist, data, float(values[0]), level, hr)
    if peak is None:
        return search
    found = _taken_to(model, fun, search, np.append(peak.gamma, peak.params))
    return found if found.res.fun < search.res.fun else search


#: By how much more than rounding a peak is higher than a fit for the fit to be
#: taken there, in log-likelihood
_HIGHER = 1e-6


def _to_the_formula(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> _Search:
    """``search``, or the highest peak of a Gamma with an offset on complete
    data (``fitters.offset_formula``) where the search stopped short of it,
    as it does far out on the way to the Normal: asked where it is not
    verified, or far enough out (:data:`_FAR_OFFSET`)."""
    values = model.fitting_info["inv_trans"](np.asarray(search.res.x, float))
    x = np.asarray(model.surv_data.x_o, dtype=float)
    if search.verified and x.size:
        near = np.min(x) - values[0] <= _FAR_OFFSET * np.ptp(x)
        if near:
            return search
    found = higher_by_formula(
        model.dist, model.surv_data, float(search.res.fun)
    )
    if found is None:
        return search
    res = OptimizeResult(search.res)
    with np.errstate(all="ignore"):
        u = model.fitting_info["transform"](np.append(*found))
        res.x = np.asarray(u, dtype=float)
        res.fun = float(fun(res.x, True, False, False, True))
    if not (np.all(np.isfinite(res.x)) and np.isfinite(res.fun)):
        return search
    res.success = True
    return _Search(res, search.optimizer, True)


def _prove_by_one_peak(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> "tuple[_Search, float | None]":
    """:func:`_prove` for a likelihood that is not known to be concave and
    is known to have one peak at most (``fitters.one_peak``)."""
    if model.lfp or model.zi or model.hr != 1:
        return search, None
    info = model.fitting_info
    x = np.asarray(search.res.x, dtype=float)
    seen = _known_offset(model)
    if seen is None or not np.all(np.isfinite(x)):
        return search, None
    data, start = seen
    if len(x) != model.dist.k:
        # (a parameter of the family is held)
        return search, None
    values = np.array(info["inv_trans"](info["const"](x)), dtype=float)
    proven = prove_one_peak(model.dist, data, values[start:])
    if proven is None:
        return search, None
    res = OptimizeResult(search.res)
    if proven[0].tolist() != values[start:].tolist():
        values[start:] = proven[0]
        res.x = np.asarray(info["transform"](values), dtype=float)[start:]
        res.fun = float(fun(res.x, model.offset, False, False, True))
        if res.fun > search.res.fun + 1e-9 * max(abs(search.res.fun), 1.0):
            # (it is not of this likelihood)
            return search, None
    res.success = True
    return _Search(res, search.optimizer, True), proven[1]


#: What a family's proof (``_ceiling_above_fit``) keeps across the starts of
#: one fit, and no longer: a dict for the fit's duration (:func:`one_fit`),
#: in its own thread and context, on no object (so never pickled).
_ONE_FIT: ContextVar[dict | None] = ContextVar(
    "surpyval_one_fit", default=None
)


#: Whether the next fit is the one that a user asked for (:func:`asked_for`)
_ASKED: ContextVar[bool] = ContextVar("surpyval_asked", default=False)


@contextmanager
def asked_for() -> Iterator[None]:
    """A fit by the public ``fit``: it proves what it can and tells of other
    peaks. One that another model or fit makes on its way does neither."""
    token = _ASKED.set(True)
    try:
        yield
    finally:
        _ASKED.reset(token)


@contextmanager
def one_fit() -> Iterator[None]:
    """The span of one fit, across its starts (``optimised_fit``): a family's
    proof keeps there what it learnt of the data (where its ceiling ran out
    of work), for the fit's other starts."""
    token = _ONE_FIT.set({"asked": _ASKED.get()})
    inner = _ASKED.set(False)
    try:
        yield
    finally:
        _ASKED.reset(inner)
        _ONE_FIT.reset(token)


def kept_in_this_fit() -> dict | None:
    """What :func:`one_fit` keeps; ``None`` outside it."""
    return _ONE_FIT.get()


def asked_by_a_user() -> bool:
    """Whether the fit being made is one by the public ``fit``
    (:func:`asked_for`)."""
    return bool((_ONE_FIT.get() or {}).get("asked"))


def _family_ceiling(model: "Parametric", search: _Search) -> float | None:
    """How far below the maximum the answer of ``search`` is at most, by
    the family's own proof (``dist._ceiling_above_fit``: the
    GeneralizedGamma's on failures at known ages), where it is no more than
    ``PROVEN_WITHIN``; else ``None``. Only for a plain fit (a parameter held:
    ``dist._ceiling_with_held``) with the hazard ratio 1, and not in a
    bootstrap's or a jackknife's refits (``estimates_only``), whose label
    nobody reads."""
    info = model.fitting_info
    x = np.asarray(search.res.x, dtype=float)
    if (
        estimates_only_active()
        or model.offset
        or model.lfp
        or model.zi
        or search.runaway
        or getattr(model, "hr", 1.0) != 1.0
        or not len(x)
        or not np.all(np.isfinite(x))
    ):
        return None
    params = np.asarray(info["inv_trans"](info["const"](x)), dtype=float)
    held = [int(i) for i in info["fixed_idx"]]
    if held:
        gap = model.dist._ceiling_with_held(model.surv_data, params, held)
    else:
        gap = model.dist._ceiling_above_fit(
            model.surv_data, params, _ONE_FIT.get()
        )
    return gap if gap is not None and gap <= PROVEN_WITHIN else None


#: The most likelihood calls of a fit, over all of its starts, after which a
#: start gets the first search alone, on data that the count of failures
#: refuses unless it ends at a peak (:func:`_held_to_a_count`).
_MOST_CALLS = 5_000


def _count_calls(res: Any = None) -> int:
    """The likelihood calls of this fit so far, with those of the search
    ``res``."""
    memo = _ONE_FIT.get()
    if memo is None:
        return 0
    if res is not None:
        memo["calls"] = memo.get("calls", 0) + int(res.get("nfev", 0))
    return memo.get("calls", 0)


def _held_to_a_count(model: "Parametric") -> bool:
    """Whether ``model`` is a plain fit to so few different failures that it
    is given only where it ends at an ordinary peak (``Answer.few``). What the
    first search found no peak in, Newton's method crawls through: up to 23 s,
    of an ExpoWeibull that was then refused."""
    options = model.offset or model.lfp or model.zi or model.hr != 1
    if options or model.fitting_info["fixed_idx"]:
        return False
    # (imported here: it imports this package)
    from surpyval.univariate.parametric._fit_inputs import too_few_distinct

    if too_few_distinct(model.surv_data, model.dist.k) is None:
        return False
    answer = read_data(model.dist, model.surv_data)
    return answer is not None and answer.few


def _crawls_with_a_share(model: "Parametric", best: OptimizeResult) -> bool:
    """Whether Newton's method would crawl from ``best``, of a limited share
    whose rows name the law that the fit has to beat (``Answer.peak_stays``):
    where it is no better than that law, or its share is so near to 1 that
    the likelihood is level in it."""
    if not model.lfp or model.fitting_info["fixed_idx"]:
        return False
    options = bool(model.offset), True, bool(model.zi), None, model.hr
    answer = read_data(model.dist, model.surv_data, *options)
    if answer is None or answer.limit is None or not answer.peak_stays:
        return False
    at_1 = not model.zi and float(best.x[-1]) > 30.0
    return at_1 or not answer.limit.beaten_by(-float(best.fun))


def _over_the_valley(model: "Parametric") -> npt.NDArray | None:
    """The parameters of a more likely member that the family's own proof met
    on its way to another peak (a Gompertz's, found failed by some ages and
    running at others, can have two), to search again from; else ``None``.

    Only where there is a best member, by the rows or because this one is
    more likely than every simpler law that the family can run to: else it
    can be on the way to such a law, and an ordinary peak would be left for
    a search that runs off."""
    memo = _ONE_FIT.get()
    above = None if memo is None else memo.pop("higher", None)
    if above is None:
        return None
    data = model.surv_data
    answer = read_data(model.dist, data, False, False, False, None, 1.0)
    if answer is None or answer.refusal is not None:
        return None
    if answer.limit is not None:
        value = -float(model.dist._neg_ll_func(data, *above, 0.0, 0.0, 1.0))
        if not answer.limit.beaten_by(value / mean_weight(data.n, data.w)):
            return None
    return above


def _over_an_entry(
    model: "Parametric",
    search: _Search,
    fun: Any,
    args: tuple,
    u_full: npt.NDArray,
    neg_ll: float,
) -> npt.NDArray | None:
    """The parameters to search again from, for an offset fit whose search
    ended below a peak on the other side of an entry time
    (``_offset_peaks``, #2043); ``None`` for any other. Where the search ran
    off, that peak has to beat the family's limit as well: a verified
    maximum is kept over a runaway, whatever their likelihoods."""
    if not (model.offset and np.isfinite(neg_ll)):
        return None
    found = higher_peak(model, fun, args, u_full, neg_ll)
    if found is None:
        return None
    start, value = found
    limit = offset_limit(model)() if search.runaway else None
    return start if limit is None or higher(value, limit) else None


#: The most work, in strips times rows, that a fit does for the proof that its
#: answer is the best (``_curve_ceiling``): some 0.15 s, enough for 100
#: different rows, or 50 for a GumbelLEV or a Gompertz. More is for
#: ``maximum_check()``.
_WORK_AT_FIT = 9_000


def _at_a_known_peak(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> _Search:
    """``search`` at the highest of the peaks found on the one curve of the
    family (``_one_curve``), where it ended as high as that and took it for a
    parameter running off: a peak at which the data hardly tell the parameters
    looks like that to Newton's test. It has to be above every simpler law
    that the family tends to."""
    neg_ll = float(search.res.fun)
    if (
        not (search.runaway or search.falling)
        or not _is_plain(model)
        or not np.isfinite(neg_ll)
    ):
        return search
    top = the_highest(model.dist, model.surv_data, _ONE_FIT.get())
    if top is None:
        return search
    limit = best_limit(model.dist, model.surv_data)
    if limit is not None and not limit.beaten_by(top.log_likelihood):
        return search
    x = np.asarray(model.fitting_info["transform"](top.params), dtype=float)
    value = (
        float(fun(x, False, False, False, True))
        if np.all(np.isfinite(x))
        else np.inf
    )
    if not value <= neg_ll + 1e-9 * max(1.0, abs(neg_ll)):
        return search
    res = OptimizeResult(search.res)
    res.x, res.fun, res.success = x, value, True
    return _Search(res, search.optimizer, True)


def _ceiling_on_the_curve(
    model: "Parametric", search: _Search
) -> float | None:
    """:func:`_family_ceiling` for a family whose peaks are those of one curve
    (``_one_curve``), on truncated data, at the highest of those found."""
    x = np.asarray(search.res.x, dtype=float)
    neg_ll = float(search.res.fun)
    if (
        not asked_by_a_user()
        or estimates_only_active()
        or not _is_plain(model)
        or search.runaway
        or not np.all(np.isfinite(x))
        or not np.isfinite(neg_ll)
    ):
        return None
    peaks = peaks_of(model.dist, model.surv_data, _ONE_FIT.get())
    if peaks and higher(-peaks[0].log_likelihood, neg_ll):
        return None
    # (a Logistic's ceiling is for the whole likelihood: for one that is level
    # about its top, too, or has one peak at most, where none was looked for)
    if not peaks and ages_of(model.dist, model.surv_data) is None:
        return None
    info = model.fitting_info
    params = np.asarray(info["inv_trans"](info["const"](x)), dtype=float)
    # (a maximum far short of the checks can still be shown, and one that has
    # passed them be a lower peak)
    proof = ceiling_above(
        model.dist, model.surv_data, params, neg_ll, _WORK_AT_FIT
    )
    if proof.gap is None or proof.gap > PROVEN_WITHIN:
        return None
    # (nothing is higher, but the likelihood can be as high in a limit)
    if not is_there_a_best(model.dist, model.surv_data, params, proof):
        return None
    return proof.gap


def _to_the_top_beside(
    model: "Parametric", fun: Callable[..., Any], search: _Search
) -> _Search | None:
    """``search`` moved to the top of the peak that it ended beside, for a
    Logistic or a LogLogistic, or ``None`` where that is no higher: with 1e5
    units and more it can end 1e-3 short, which is next to nothing of the
    log-likelihood and too much for a proof."""
    neg_ll = float(search.res.fun)
    if (
        not asked_by_a_user()
        or estimates_only_active()
        or not _is_plain(model)
        or search.runaway
        or search.falling
        or not np.isfinite(neg_ll)
        or ages_of(model.dist, model.surv_data) is None
    ):
        return None
    params = model.fitting_info["inv_trans"](
        model.fitting_info["const"](search.res.x)
    )
    top = top_beside(model.dist, model.surv_data, params)
    if top is None:
        return None
    x = np.asarray(model.fitting_info["transform"](top), dtype=float)
    value = (
        float(fun(x, False, False, False, True))
        if np.all(np.isfinite(x))
        else np.inf
    )
    if not value < neg_ll:
        return None
    res = OptimizeResult(search.res)
    res.x, res.fun = x, value
    return search._replace(res=res)


def _higher_on_the_curve(
    model: "Parametric",
    search: _Search,
    neg_ll: float,
    peaks: "list[Top]",
) -> npt.NDArray | None:
    """The parameters to search again from, where the highest of ``peaks``,
    those of a family with one best second parameter at each value of the
    first (``_one_curve``), is above the answer of ``search``. Where the search
    ran off, that peak has to beat every simpler law that the family tends to
    as well."""
    if not peaks or not np.isfinite(neg_ll):
        return None
    top = peaks[0]
    if not higher(-top.log_likelihood, neg_ll):
        return None
    if search.runaway or search.falling:
        limit = best_limit(model.dist, model.surv_data)
        if limit is not None and not limit.beaten_by(top.log_likelihood):
            return None
    return top.params


def _off_a_level(
    model: "Parametric", u_full: npt.NDArray
) -> npt.NDArray | None:
    """The search vector ``u_full`` with the family's own parameters
    moved off a level part of its likelihood, next to a limit it tends to
    (``dist._off_level``), or ``None`` where they are not on one. There is
    no information on the parameter that runs to the limit there: the
    Hessian is singular, and a likelihood-ratio search does not leave
    (#2043)."""
    info = model.fitting_info
    values = np.array(info["inv_trans"](u_full), dtype=float)
    core = slice(int(model.offset), int(model.offset) + model.dist.k)
    held = [i - core.start for i in info["fixed_idx"]]
    moved = model.dist._off_level(values[core], model.surv_data.n.sum(), held)
    if moved is None:
        return None
    changed = np.zeros(len(values), dtype=bool)
    changed[core] = moved != values[core]
    values[core] = moved
    # (the others keep their bits)
    return np.where(changed, info["transform"](values), u_full)


def _without_a_search(model: "Parametric") -> "tuple[Solved, float] | None":
    """The answer of a plain fit whose likelihood has a direct solution
    (``fitters.direct_shape``), and its negative log-likelihood; ``None`` for
    any other fit with no parameter held, and where the likelihood there is
    not what the solution says: some function of the family was replaced."""
    if model.lfp or model.hr != 1 or (model.offset and model.zi):
        return None
    zi, offset = bool(model.zi), bool(model.offset)
    way = solve_offset if offset else solve_with_zeros if zi else solve
    found = way(model.dist, model.surv_data)
    if found is None:
        return None
    gamma = found.params[0] if offset else 0.0
    law = found.params[1:] if offset else found.params[:2]
    share = found.params[2] if zi else 0.0
    neg_ll = float(
        model.dist._neg_ll_func(
            model.surv_data, *law, gamma, share, 1.0, hr=1.0
        )
    )
    size = max(abs(neg_ll), float(np.sum(model.surv_data.n)), 1.0)
    if not abs(neg_ll + found.log_likelihood) <= 1e-8 * size:
        return None
    return found, neg_ll


def _for_a_search(model: "Parametric") -> "tuple[_Search, Solved] | None":
    """:func:`_without_a_search`, as the answer of a search on the scale that
    the fit's start sets, and as it was found; ``None`` too with a parameter
    held, and with an offset, whose likelihood can have more than one peak: a
    start is then where to look for one."""
    info = model.fitting_info
    searched = len(info["fixed_idx"]) or model.offset
    known = None if searched else _without_a_search(model)
    if known is None:
        return None
    found, neg_ll = known
    x = np.asarray(info["transform"](found.params), dtype=float)
    if not np.all(np.isfinite(x)):
        return None
    return _Search(_as_a_search(x, neg_ll, found), DIRECT, True), found


def _as_a_search(
    x: npt.NDArray,
    neg_ll: float,
    found: Solved,
    of_all: bool = True,
    said: "str | None" = None,
) -> OptimizeResult:
    """The direct solution ``found`` as the result of a search that ended
    at ``x``; not ``of_all`` where there can be others."""
    solution = (
        "The one solution of the likelihood equations"
        if of_all
        else "The highest peak seen of the likelihood"
    )
    return OptimizeResult(
        x=x,
        success=True,
        status=0,
        fun=neg_ll,
        message=said or f"{solution} was found.",
        nit=found.evaluations - 1,
        nfev=found.evaluations,
    )


#: The parameters for which a search's scale cannot be out of the range of a
#: double, whatever the start (:func:`mle_without_a_start`).
_ORDINARY = (1e-100, 1e100)


class LaterResult:
    """What a fit without a search would have had for one: the start, the
    scale that it sets (``fitting_info``), and the answer on that scale
    (``res``). Nothing in the fit reads them, so they are worked out when
    first asked for (``Parametric.fitting_info``)."""

    __slots__ = ("start", "neg_ll", "found", "said")

    def __init__(
        self,
        start: Callable[[], dict],
        neg_ll: float,
        found: Solved,
        *said: str,
    ) -> None:
        self.start, self.neg_ll, self.found = start, neg_ll, found
        self.said = said

    def __call__(self) -> "dict[str, Any]":
        info = self.start()
        with np.errstate(all="ignore"):
            x = np.asarray(info["transform"](self.found.params), dtype=float)
        # (an offset is the third number)
        of_all = len(self.found.params) == len(self.found.covariance)
        res = _as_a_search(x, self.neg_ll, self.found, of_all, *self.said)
        return {"fitting_info": info, "res": res}


def mle_without_a_start(
    model: "Parametric", start: Callable[[], dict]
) -> "dict | None":
    """What :func:`mle` gives for a plain fit that has a direct solution,
    without the start that a search would have needed: ``start`` gives that,
    with the scale it sets, when it is asked for (:class:`LaterResult`).
    ``None`` for any other fit."""
    if model.zi:
        return None
    with np.errstate(all="ignore"), _by_rows_that_tell(model):
        known = _without_a_search(model)
    if known is None:
        return None
    found, neg_ll = known
    offset = bool(model.offset)
    size = np.abs(found.params)
    # (an offset, and the mean log of the ages from it, can be 0)
    above = size[2:] if offset else size
    if not (np.all(above > _ORDINARY[0]) and np.all(size < _ORDINARY[1])):
        return None
    covariance = found.covariance
    model._covariance_by_steps = False
    model._later = LaterResult(start, neg_ll, found)
    return {
        "gamma": float(found.params[0]) if offset else 0.0,
        "f0": 0.0,
        "lfp_p": 1.0,
        "params": found.params[int(offset) :].copy(),
        "_covariance": covariance,
        "hess_inv": covariance[:2, :2].copy(),
        "_placed": False,
        "_neg_ll": neg_ll,
        "log_likelihood": -neg_ll,
        "_verified": True,
        # (with an offset it is of a peak, and not of the highest point)
        "maximum_gap": None if offset else found.gap,
        "_proven": not offset,
        "_unproven": False,
        "_higher_peak": None,
        "_peaks": [],
        "_warning": None,
        "_unverified_reason": None,
        "_runaway": [],
        "_runaway_limits": {},
        "_falling_to_0": [],
        "_runaway_by_limit": False,
        "_off_bound": None,
        "optimizer": DIRECT,
    }


@contextmanager
def _by_rows_that_tell(model: "Parametric") -> Iterator[None]:
    """Inside the block ``model`` has its data without the rows that say
    nothing about the life (``utils.silent_rows``)."""
    given = model.surv_data
    model.surv_data = telling(given, model.dist, model.offset, model.zi)
    try:
        yield
    finally:
        model.surv_data = given


def mle(model: "Parametric") -> Any:
    """
    Maximum Likelihood Estimation (MLE)

    The rows that say nothing about the life are left out of the likelihood,
    its derivatives and the proof of its maximum (``utils.silent_rows``).
    """
    with _by_rows_that_tell(model):
        return _mle(model)


def _mle(model: "Parametric") -> Any:
    const = model.fitting_info["const"]
    inv_trans = model.fitting_info["inv_trans"]
    # Initial guess
    init = model.fitting_info["init"]
    # Offset, Limited Failure Population, Zero Inflated logic.
    offset, lfp, zi = model.offset, model.lfp, model.zi

    results = {}

    fun = _negative_log_likelihood(model)
    # The value and the gradient from one pass (#593)
    jac = Gradient(fun)
    hess = hessian(fun)
    hess_kept, hess_at = _kept_hessian(hess)
    args = (offset, lfp, zi, True)

    with np.errstate(all="ignore"):
        direct = _for_a_search(model)
        search = (
            _search(model, fun, (jac, hess), hess_kept, init, args)
            if direct is None
            else direct[0]
        )
        # Where the likelihood is known to be concave, the answer is
        # proven to be the maximum, or it is not one
        # (not in a bootstrap's refits that pass the checks: only their
        # estimates are used, and those are within the checks' tolerance)
        known = None
        gap = None if direct is None else direct[1].gap
        if (
            direct is None
            and len(init)
            and not (search.verified and estimates_only_active())
        ):
            known = _concave_in(model)
            if known is not None:
                search, gap = _prove(model, fun, hess_at, known, search)
            else:
                search, gap = _prove_by_one_peak(model, fun, search)
        search, on_an_end = _at_the_ends(model, fun, search)
        if (
            # (a direct solution has the zeros in it, with its own gap)
            direct is None
            and (lfp or zi)
            and not (search.verified and estimates_only_active())
        ):
            search, gap, on_an_end = _prove_with_shares(
                model, fun, hess_at, search, on_an_end
            )
        if offset and gap is None and not estimates_only_active():
            search, gap, on_an_end = _prove_the_offset(
                model, fun, search, on_an_end
            )
        no_peak = None
        if offset and gap is None and not estimates_only_active():
            search, no_peak = _peaks_of_none(model, fun, search)
            search = _best_in_windows(model, fun, search)
        if offset and direct is None and gap is None and no_peak is None:
            # (in a bootstrap's refits too: they are to do what the fit does)
            search = _to_a_higher_peak(model, fun, search)
        proven = gap is not None
        if not proven and not on_an_end and no_peak is None:
            search = _at_a_known_peak(model, fun, search)
            search = _to_the_top(model, fun, (jac, hess_kept), args, search)
            ceiling = _family_ceiling(model, search)
            if ceiling is None:
                ceiling = _ceiling_on_the_curve(model, search)
            if ceiling is None:
                nearer = _to_the_top_beside(model, fun, search)
                if nearer is not None:
                    ceiling = _ceiling_on_the_curve(model, nearer)
                    search = search if ceiling is None else nearer
            if ceiling is not None:
                res = OptimizeResult(search.res)
                res.success = True
                search = search._replace(res=res, verified=True)
                gap, proven = ceiling, True
        res = search.res
        warning, unverified_reason, use_initial = _unverified_outcome(search)

        u_full = const(init) if use_initial else const(res.x)
        placed = None if use_initial else _off_a_level(model, u_full)
        if placed is not None:
            u_full = placed
        gamma, f0, p, params = _split_parameters(
            inv_trans(u_full), offset, zi, lfp
        )
        results["gamma"] = gamma
        results["f0"] = f0
        results["lfp_p"] = p
        results["params"] = params

        if direct is None:
            cov_matrix, hess_inv = fitted_covariance(
                model,
                u_full,
                len(params),
                (gamma, f0, p),
                (offset, zi, lfp),
                hess_at,
                on_an_end,
            )
        else:
            # (as they were found, and not by way of the search's scale)
            params = direct[1].params[:2].copy()
            results["params"] = params
            if zi:
                results["f0"] = float(direct[1].params[2])
            cov_matrix = direct[1].covariance
            hess_inv = cov_matrix[:2, :2].copy()
            model._covariance_by_steps = False
        results["_covariance"] = cov_matrix
        results["hess_inv"] = hess_inv
        # On the fallback path the returned parameters are the initial
        # guess, so the reported likelihood must be evaluated there — not
        # taken from the failed optimizer (#261).
        if use_initial:
            with np.errstate(all="ignore"):
                neg_ll_val = float(fun(init, offset, lfp, zi, True))
        else:
            neg_ll_val = float(res["fun"])
        if placed is not None:
            neg_ll_val = float(
                model.dist._neg_ll_func(
                    model.surv_data, *params, gamma, f0, p, hr=model.hr
                )
            )
        results["_placed"] = placed is not None
        results["_neg_ll"] = neg_ll_val
        results["log_likelihood"] = -neg_ll_val
        results["res"] = res
        # (an answer proven to be the maximum is above every limit)
        held = (
            search
            if proven
            else _beside_a_limit(
                model, search, params, p, neg_ll_val, known is not None
            )
        )
        # (of a search that failed, only where else to start from)
        search = (
            search._replace(off_bound=held.off_bound) if use_initial else held
        )
        results["_verified"] = bool(search.verified) and not use_initial
        # (nothing is estimated where every parameter is fixed)
        results["maximum_gap"] = 0.0 if len(init) == 0 else gap
        results["_proven"] = proven
        results["_no_peak"] = no_peak
        # (whether there would be a proof if this were a maximum)
        results["_unproven"] = (
            known is not None
            and not known.quiet
            and not proven
            and lost_proof_tells(model.dist)
        )
        above = _over_the_valley(model)
        if above is None and not proven:
            above = _over_an_entry(
                model, search, fun, args, u_full, neg_ll_val
            )
        # (a family whose peaks can all be found)
        # (looked for already where the proof is of the highest of them)
        results["_peaks"] = (_ONE_FIT.get() or {}).get("peaks", [])
        if not proven and _is_plain(model):
            peaks = peaks_of(model.dist, model.surv_data, _ONE_FIT.get())
            results["_peaks"] = peaks
            on_the_curve = _higher_on_the_curve(
                model, search, neg_ll_val, peaks
            )
            above = above if on_the_curve is None else on_the_curve
        results["_higher_peak"] = above
        results["_warning"] = warning
        results["_unverified_reason"] = unverified_reason
        results["_runaway"] = _runaway_names(model, search.runaway)
        results["_runaway_limits"] = _runaway_limits(
            model, res.x, search.runaway
        )
        # (With no limits of its own: the answer is at 0 to the search's
        # tolerance, and a bootstrap keeps such a refit's values)
        results["_falling_to_0"] = _runaway_names(model, search.falling)
        results["_runaway_by_limit"] = search.by_limit
        results["_off_bound"] = search.off_bound
        results["optimizer"] = search.optimizer

    return results


#: For ``fit(..., solve=True)`` (``_solve``)
without_a_search, by_rows_that_tell = _without_a_search, _by_rows_that_tell

# Temporary aliases for the names these helpers had before they became
# public. Remove them once the open branches that import the old names have
# landed.
_offset_limit = offset_limit
