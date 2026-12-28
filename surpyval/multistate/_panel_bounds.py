"""The likelihood-ratio and bootstrap bounds of the Markov panel models
(:class:`~surpyval.multistate.PanelMultiState` and its regression), on
the engines every model shares.

**Likelihood ratio.** The bound on a function of the parameters (an
intensity, a coefficient, a misclassification probability, a state
occupation probability or a mean stay) is the set of its values whose
profile deviance over every parameter is within the chi-squared critical
value with one degree of freedom (Cox & Hinkley 1974 §9.3; Meeker &
Escobar 1998 §8.3), through ``profile_bounds``. The likelihood is the
one the model was fitted by: that of the states seen at visits, each
gap's factor a transition probability of the Markov model (Kalbfleisch &
Lawless 1985; Jackson 2011 §2.3), over the model's search vector, with
its exact gradient. Each function is searched on the scale that keeps it
in range (the log of an intensity or of a mean stay, the logit of a
probability, a coefficient on its own); the interval itself does not
depend on the scale.

**Bootstrap.** The percentile interval (Efron & Tibshirani 1993 ch. 13;
Davison & Hinkley 1997 §5.2) over case-bootstrap refits, the unit being
the subject: each drawn subject comes with every visit it has (Davison &
Hinkley 1997 §3.8), through ``surpyval._bootstrap``. Each resample is
refitted as the model was (the same transitions, covariates, shared
effects, periods and misclassification), and the fit decides: a refit
short of a verified maximum is kept and counted. A covariate on a
misclassification or initial probability that is 0 at every reading that
informs it is absent from the refit in the same way. A state no drawn unit
can have started in has its estimated initial probability at its limit,
0 (the fit leaves it out of its parameters), and the refit is read so.
A covariate column that is all 0 over the resample's gaps (no unit at
the level a dummy marks) is absent from that refit's likelihood: the
refit is kept for every other parameter, that coefficient and any
prediction at a covariate row away from 0 in it are undefined by it,
each interval is from the refits that define it, and one warning gives
the count per covariate, naming method='lr'. A column constant but not
0 is aliased with the baseline intensities, so the refit is not the
model's: it is left out and counted as having no estimate. Every refit
is read
from the model's start and, without misclassification, from its shares
of the first states seen, which the bounds take as known, as the Wald
and likelihood-ratio bounds do.

**BCa.** ``method="bca"`` is Efron's bias-corrected and accelerated
interval of the same refits (Efron 1987; Davison & Hinkley 1997 §5.3),
its acceleration from the jackknife over the same units, each subject
left out once (``surpyval._bootstrap.jackknife_fits``).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.multistate._bounds import (
    logit_bounds,
    no_refits_alternative,
    refit_advice,
    warn_may_stop_short,
)
from surpyval.univariate.competing_risks.parametric._bounds import profile
from surpyval.utils.linalg import finite_svd
from surpyval.utils.warnings import ignoring_warnings


def at_theta(model: Any, theta: npt.NDArray) -> Any:
    """``model`` with its search vector at ``theta``."""
    out = copy.copy(model)
    out._theta = np.asarray(theta, dtype=float)
    return out


#: The rate a rate of 0 is evaluated at: small enough that every chance
#: is the one at 0 to the last digit, and large enough that the derivative
#: by the log rate, over it, is the exact derivative by the rate.
_ZERO = 1e-260


class _Closed:
    """The search vector of ``model`` over the closed space of its
    intensities and probabilities, where the fit found some at an end of
    their range (``zeros``, their places in it): each intensity at 0 is
    searched as the rate itself, from its maximum at 0, the edge of ``[0,
    inf)``, each probability at 0 as its odds against the one of its set
    without a logit, and every other parameter as in the search vector.
    At the end itself the likelihood is flat in the logarithm, so a search
    would not move it back, though the region holds such values. Where it is
    the probability without a logit that is 0, the largest of the others
    takes its place (``anchors``): its coordinate is the odds of the one at 0
    against it, and those of the others are their logits against it.
    ``zeros`` is empty (and the vector the model's own) on any other fit.

    Two true states whose moves and readings are allowed alike have a twin of
    every fit, just as likely, with the two exchanged: each read as the other
    more often than as itself. A search that crosses to it takes one state's
    rate for the other's, so the likelihood is that of the readings that are
    right at least as often as they are of the other state (``twins``).
    """

    def __init__(self, model: Any) -> None:
        from surpyval.multistate.panel import _RUNAWAY_LOG_Q, _pieces

        self.lik = lik = model._likelihood()
        # (the distinct rows that give the log rates of the gaps)
        owner, _, _, period = _pieces(lik.t0, lik.t1, lik.engine.cuts)
        D = lik.engine.layout.design(lik.U[owner], period)
        self.rows = np.unique(D.reshape(-1, D.shape[2]), axis=0)
        P = model._layout.P
        theta = model._theta
        self.hidden = model._hidden
        self.first = P
        self.twins = _twins(model)
        if self.crossed(theta):
            # (the search came to the twin itself)
            self.twins = []
        self.zeros = np.zeros(0, dtype=int)
        self.anchors: dict = {}
        self.start = theta.copy()
        if model._at_edge is not None:
            self.zeros = model._held_places()
            if model._hidden is not None:
                found = model._hidden.anchors(theta[P:])
                self.anchors = {P + a: P + of for a, of in found.items()}
        elif (
            model.maximum == "no finite maximum"
            and theta.size == model._layout.H
        ):
            # (beside a rate that runs to infinity)
            self.zeros = np.flatnonzero(theta < _RUNAWAY_LOG_Q)
        for a, of in self.anchors.items():
            self.start[of] -= theta[a]
        self.start[self.zeros] = 0.0

    def theta(self, phi: npt.NDArray) -> npt.NDArray:
        """The search vector at ``phi``."""
        phi = np.asarray(phi, dtype=float)
        if not self.zeros.size:
            return phi
        out = phi.copy()
        out[self.zeros] = np.log(np.maximum(phi[self.zeros], _ZERO))
        for a, of in self.anchors.items():
            shift = out[a]
            out[a] = 0.0
            out[of] -= shift
        return out

    def fun(self, phi: npt.NDArray) -> float:
        return self.lik.fun(self.theta(phi))

    def fun_within(self, phi: npt.NDArray) -> float:
        """:meth:`fun`, infinite where a rate is past ``_WALL``: every
        chance reached its limit long before, and the search's walks need
        not go on (an answer out there is read as open, ``_searched``)."""
        theta = self.theta(phi)
        if np.max(self.rows @ theta[: self.rows.shape[1]]) > _WALL:
            return np.inf
        return np.inf if self.crossed(theta) else self.lik.fun(theta)

    def crossed(self, theta: npt.NDArray) -> bool:
        """Whether ``theta`` is on the side of the twin with two states
        exchanged."""
        if not self.twins:
            return False
        eta, _ = self.hidden.split(theta[self.first :])
        E, _ = self.hidden.emission(eta)
        return any(
            E[r, o] + E[o, r] > E[r, r] + E[o, o] for r, o in self.twins
        )

    def both(self, phi: npt.NDArray) -> tuple:
        """The negative log-likelihood at ``phi`` and its gradient."""
        theta = self.theta(phi)
        f, g = self.lik.with_slope(theta)
        if self.crossed(theta):
            f = np.inf
        return f, self.by_phi(phi, g)

    def by_phi(self, phi: npt.NDArray, g: npt.NDArray) -> npt.NDArray:
        """A gradient ``g`` by the search vector, as one by ``phi``."""
        if self.zeros.size:
            g = np.array(g, dtype=float)
            for a, of in self.anchors.items():
                g[a] = -np.sum(g[of])
            g[self.zeros] /= np.maximum(phi[self.zeros], _ZERO)
        return g

    def jac(self, phi: npt.NDArray) -> npt.NDArray:
        return self.both(phi)[1]

    def bounds(self) -> list:
        out: list = [(None, None)] * self.start.size
        for h in self.zeros:
            out[h] = (0.0, None)
        return out


def _twins(model: Any) -> list[tuple[int, int]]:
    """The pairs of true states that can be exchanged: every move, every
    estimated reading and every start allowed to one is allowed to the other,
    and no row says which of them it is."""
    hd, tm = model._hidden, model.transitions
    if hd is None or hd.effects.n or hd.initial_effects.n:
        return []
    d = model._data
    known = d.obs[d.readings() < 0]
    moves = set(zip(tm.from_index().tolist(), tm.to_index().tolist()))
    held = dict(zip(hd.pairs, hd.held.tolist()))
    started = set(hd.initial_free.tolist())
    out = []
    for r, o in hd.free_pairs:
        if not (r < o and (o, r) in hd.free_pairs):
            continue
        swap = {r: o, o: r}
        turned = {(swap.get(a, a), swap.get(b, b)) for a, b in moves}
        # (the readings stay as they were made: a third one is as likely of
        # either only where it is estimated for both)
        others = {b for a, b in held if a == r} - {o}
        if (
            turned == moves
            and {b for a, b in held if a == o} - {r} == others
            and all(
                np.isnan(held[r, b]) and np.isnan(held[o, b]) for b in others
            )
            and {r, o} <= started
            and np.array_equal(known[:, r], known[:, o])
        ):
            out.append((r, o))
    return out


def off_the_ends(model: Any, value_of: Any, theta: Any = None) -> tuple:
    """Which of the probabilities ``value_of(model)`` are 0 or 1 only because
    a parameter is at an end of its range, and the probabilities with those
    as they are just off it (at ``theta``)."""
    est = np.array(value_of(model), dtype=float)
    ends = (est <= 0.0) | (est >= 1.0)
    if model._at_edge is None or not np.any(ends):
        return np.zeros(est.shape, dtype=bool), est
    if theta is None:
        closed = _Closed(model)
        closed.start[closed.zeros] = _JUST_OFF
        theta = closed.theta(closed.start)
    off = np.asarray(value_of(at_theta(model, theta)), dtype=float)
    ends &= (off > 0.0) & (off < 1.0)
    return ends, np.where(ends, off, est)


def slopes_off_the_ends(model: Any) -> npt.NDArray:
    """How fast the negative log-likelihood of ``model`` rises as each
    parameter at an end of its range (``model._at_edge``) comes off it: by the
    rate, or by the odds of the probability."""
    closed = _Closed(model)
    return closed.jac(closed.start)[closed.zeros]


def region(model: Any, closed: _Closed) -> Any:
    """The model's likelihood over its search vector (``closed``), with
    its exact gradient, as a ``LikelihoodRegion``."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    return LikelihoodRegion(
        closed.fun_within,
        closed.start,
        list(model.covariance_names),
        closed.bounds(),
        set(),
        None if closed.zeros.size else model._cov_theta,
        neg_ll_grad=closed.jac,
    )


def _scale(model: Any, k: int) -> tuple:
    """The search scale of parameter ``k`` and its inverse: the log of an
    intensity, the logit of a probability, a coefficient on its own."""
    from scipy.special import expit, logit

    if k < model._layout.H:
        return _log, np.exp
    if model._is_probability()[k]:
        return logit, expit
    return (lambda v: v), (lambda v: v)


def _log(v: Any) -> Any:
    """The logarithm, that of 0 in silence."""
    with np.errstate(divide="ignore"):
        return np.log(v)


def _side(values: npt.NDArray, bound: str) -> Any:
    values = np.asarray(values, dtype=float)
    return values if bound == "two-sided" else float(values[0])


#: How far (in log rate, or in a standardised coefficient) an open side
#: is followed at least, and at most: out there every probability is at its
#: limit to ``exp(-_FAR)``.
_FAR = 60.0
_FARTHEST = 200.0
#: How far a log rate is followed down for a start with the rate near 0.
_NEAR = 20.0
#: The log rate from which one estimated at 0 is followed up, and the rate
#: or the odds itself.
_FROM_0 = -30.0
_JUST_OFF = float(np.exp(_FROM_0))
#: How little the deviance changes over the last step where the profile has
#: reached its limit.
_LEVEL = 1e-7
#: The log rate (in units of the mean gap) the shared search is kept within.
_WALL = 150.0
#: How far inside the critical value the profile at a search's answer is
#: for the answer to be short of its region.
_SHORT = 1e-4


def _held_minimum(
    closed: _Closed, base: Any, N: Any, v0: Any, H0: Any = None
) -> tuple:
    """The least negative log-likelihood over ``base + N v``, searched
    from ``v0`` with the exact gradient: ``(value, v)``; ``H0`` is the
    inverse curvature to start from. (Where a rate is searched from 0,
    ``N`` is some of the axes.)"""
    from scipy.optimize import minimize

    def nll(v: npt.NDArray) -> tuple:
        f, g = closed.both(base + N @ v)
        if not (np.isfinite(f) and np.all(np.isfinite(g))):
            return np.inf, np.zeros(v.size)
        return f, N.T @ g

    if N.shape[1] == 0:
        return closed.fun(base), v0
    if not np.isfinite(nll(v0)[0]):
        return np.inf, v0
    how: dict = {"method": "BFGS", "options": {"gtol": 1e-6}}
    if closed.zeros.size:
        box = closed.bounds()
        how = {
            "method": "L-BFGS-B",
            "bounds": [box[int(np.argmax(axis))] for axis in N.T],
            "options": {"gtol": 1e-6, "ftol": 1e-14},
        }
    elif H0 is not None:
        how["options"]["hess_inv0"] = H0
    res = minimize(nll, v0, jac=True, **how)
    return float(res.fun), np.asarray(res.x, dtype=float)


class _Side:
    """One side of the profile of ``c @ theta`` (a log intensity, a
    coefficient), followed from the estimate towards ``direction`` with
    the exact gradient: whether the region is open there (``open``), and
    the crossing otherwise.

    The search for the extreme of a function (``profile``) has no answer
    on an open side: it ends at the furthest point it has tried (#1954).
    Here the side is open where the deviance stays within the critical
    value out to where it no longer changes, so no value however far is
    rejected (as where a fast exchange between two states explains the
    visits as well as the fit does, whatever its rate). Where the deviance
    passes the critical value, or is not level by ``_FARTHEST``, the
    search decides, and :meth:`beyond` checks its answer. Distances ``t``
    are of ``c @ theta`` over the length of ``c``."""

    def __init__(
        self,
        model: Any,
        c: npt.NDArray,
        direction: float,
        crit: float,
        least: float = _FAR,
        retry: bool = True,
    ) -> None:
        #: Whether a rejected point is searched again from ``moves``.
        self.retry = retry
        #: How far the side is followed at least.
        self.least = least
        c = np.asarray(c, dtype=float)
        self.crit = crit
        self.closed = closed = _Closed(model)
        on = np.flatnonzero(c)
        # (the one held is followed on its log)
        at_0 = np.intersect1d(closed.zeros, on)
        closed.zeros = np.setdiff1d(closed.zeros, on)
        self.hat = closed.start.copy()
        self.hat[at_0] = _FROM_0
        self.hat[closed.zeros] = 0.0
        # the directions that leave c @ theta as it is
        if on.size == 1:
            self.N = np.delete(np.eye(c.size), on[0], axis=1)
        else:
            self.N = finite_svd(c[None])[2][1:].T
        self.ahead = direction * c / float(np.linalg.norm(c))
        # From the estimate, and with another intensity, or every one,
        # taken out as far: the way back of a fast exchange, or a state
        # passed through at once
        H = model._layout.H
        self.moves = np.zeros((H + 1, c.size))
        self.moves[:H, :H] = np.eye(H)
        self.moves[H, :H] = 1.0
        self.moves[:, closed.zeros] = 0.0
        self.nll_hat = closed.fun(self.hat)
        self.H0 = self._curvature(model._cov_theta)
        self.lowest = np.full(self.N.shape[1], -np.inf)
        if closed.zeros.size:
            axes = np.argmax(self.N, axis=0)
            self.lowest[np.isin(axes, closed.zeros)] = 0.0
        #: The points followed, ``(t, v)``, and where it was first
        #: rejected.
        self.path = [(0.0, self.N.T @ self.hat)]
        self.rejected: float | None = None
        with np.errstate(all="ignore"), ignoring_warnings():
            self.open = self._follow()

    def _curvature(self, cov: Any) -> npt.NDArray | None:
        """The inverse curvature at the estimate along ``N``, the scale of
        the fits; ``None`` where the fit has no usable covariance."""
        if cov is None or not np.all(np.isfinite(cov)):
            return None
        try:
            H0 = np.linalg.inv(self.N.T @ np.linalg.inv(cov) @ self.N)
            H0 = 0.5 * (H0 + H0.T)
            np.linalg.cholesky(H0)
        except np.linalg.LinAlgError:
            return None
        return H0 if np.max(H0, initial=0.0) < 1e4 else None

    def point(self, t: float, v: npt.NDArray) -> npt.NDArray:
        """The point ``(t, v)`` in the coordinates of ``closed``."""
        base = self.hat - self.N @ self.path[0][1] + t * self.ahead
        return base + self.N @ v

    def deviance(self, t: float, starts: list, wide: bool = False) -> tuple:
        """The profile deviance at ``t`` and where it is, searched from
        ``starts``, and where that is rejected (or ``wide``) from
        ``moves`` too."""
        v_hat = self.path[0][1]
        base = self.hat - self.N @ v_hat + t * self.ahead
        best = (np.inf, v_hat)
        for start in starts:
            found = _held_minimum(self.closed, base, self.N, start, self.H0)
            best = min((best, found), key=lambda f: f[0])
        rejected = not 2.0 * (best[0] - self.nll_hat) <= self.crit
        if wide or (rejected and self.retry):
            for move in self.moves:
                out = max(t, 5.0) * move
                start = self.N.T @ (self.hat + out)
                found = _held_minimum(
                    self.closed, base, self.N, start, self.H0
                )
                best = min((best, found), key=lambda f: f[0])
        return 2.0 * (best[0] - self.nll_hat), best[1]

    def _follow(self) -> bool:
        slope = np.zeros(self.N.shape[1])
        step, before = 0.5, 0.0
        while self.path[-1][0] < _FARTHEST:
            t, v = self.path[-1]
            on_line = np.maximum(v + step * slope, self.lowest)
            dev, at = self.deviance(t + step, [on_line, v])
            if not dev <= self.crit:
                self.rejected = t + step
                return False
            self.path.append((t + step, at))
            if t + step > self.least and abs(dev - before) <= _LEVEL:
                return True
            slope, before = (at - v) / step, dev
            step = min(1.4 * step, 10.0)
        return False

    def beyond(self, t: float) -> float:
        """``t``, an answer of the search, or where it is short of the
        region (the profile at it is inside the critical value by more
        than ``_SHORT``) the crossing beyond it."""
        from scipy.optimize import brentq

        if self.open or self.rejected is None or not t < self.rejected:
            return t

        def excess(u: float, wide: bool = False) -> float:
            near = min(self.path, key=lambda at: abs(at[0] - u))[1]
            dev, at = self.deviance(u, [near], wide)
            if dev <= self.crit:
                self.path.append((u, at))
            return min(dev, 1e6) - self.crit

        with np.errstate(all="ignore"), ignoring_warnings():
            if excess(t, True) >= -_SHORT or excess(self.rejected) <= 0:
                return t
            return float(brentq(excess, t, self.rejected, xtol=1e-9))


def _searched(
    model: Any,
    psi: Any,
    rows: tuple,
    alpha_ci: float,
    bound: str,
    limits: tuple = (-np.inf, np.inf),
    far: tuple = (-np.inf, np.inf),
    distance: Any = None,
) -> npt.NDArray:
    """The likelihood-ratio bound on ``psi`` (``profile``), with a side
    where the region is open at its limit (``limits``). ``rows`` gives for
    each side (lower, upper) the ``(c, direction)`` of the parameters
    whose running off takes ``psi`` there: ``psi`` is unbounded where one
    of them is (:class:`_Side`); ``None`` for a side known to be at its
    limit, the estimate itself being there. ``far`` is where, on each
    side, every chance has long reached its limit (``_FAR`` out): a value
    in the region past it shows the side open too. ``distance``, where
    ``psi`` is a parameter, gives how to read a side's ``t`` from a value
    of ``psi`` and a value from ``t``: the answer is then checked against
    the profile followed (:meth:`_Side.beyond`)."""
    from surpyval._likelihood_ratio.check import bound_as_asked
    from surpyval._likelihood_ratio.search import (
        critical_value,
        signed_side,
    )
    from surpyval.utils.validation import BOUNDS, check_option

    check_option("bound", bound, BOUNDS)
    signed = signed_side(alpha_ci, bound)
    crit, side = critical_value(*signed), signed[1]
    sides = ("lower", "upper") if side == "two-sided" else (side,)
    ends = dict(zip(("lower", "upper"), limits))
    off = dict(zip(("lower", "upper"), rows))
    followed: dict = {}
    for s in sides:
        followed[s] = []
        for c, d in off[s] or ():
            followed[s].append(_Side(model, c, d, crit))
            if followed[s][-1].open:
                break
    is_open = [
        off[s] is None or any(f.open for f in followed[s]) for s in sides
    ]

    def search(alpha: float, which: str) -> npt.NDArray:
        closed = _Closed(model)
        return profile(
            lambda phi: at_theta(model, closed.theta(phi)),
            region(model, closed),
            psi,
            alpha,
            which,
        )

    out = np.array([ends[s] for s in sides], dtype=float)
    if not any(is_open):
        out = search(alpha_ci, bound)
    elif not all(is_open):
        # (one side of a two-sided bound, at the same critical value)
        k = is_open.index(False)
        with bound_as_asked(bound, alpha_ci=alpha_ci):
            out[k] = search(alpha_ci / 2.0, sides[k])[0]
    for k, s in enumerate(sides):
        if (s == "lower" and out[k] < far[0]) or (
            s == "upper" and out[k] > far[1]
        ):
            out[k] = ends[s]
        elif distance is not None and followed[s] and not is_open[k]:
            to_t, from_t = distance
            sign = -1.0 if s == "lower" else 1.0
            t = sign * to_t(out[k])
            if np.isfinite(t) and t >= 0:
                on = followed[s][0].beyond(t)
                if on != t:
                    out[k] = from_t(sign * on)
    return out


class _OffItsEnd:
    """The profile of the probability that is parameter ``k`` of ``model``,
    estimated at an end of its range, followed from there: at each distance
    ``v`` from the end the other parameters at their best, searched from
    their best at the distance before. (From the end's own logit, which is
    infinite, the shared search stopped short in 13 of 60 random fits.)

    ``w``, its odds against the probability of its set without a logit, is
    ``v S / (r - v)`` at a distance ``v`` from 0, with ``r`` what the held
    ones leave and ``S`` one and the odds of the others of the set. At a
    distance from 1, where it is the only one estimated of its set, it is the
    other's share that is at 0."""

    def __init__(self, model: Any, k: int) -> None:
        self.closed = closed = _Closed(model)
        self.k, self.rest = k, model._hidden.room(k - model._layout.P)
        self.set = np.setdiff1d(
            model._layout.P + model._hidden.beside(k - model._layout.P), [k]
        )
        self.from_1 = k in closed.anchors
        self.others = np.delete(np.arange(closed.start.size), k)
        self.y = closed.start[self.others]
        self.least = closed.fun(closed.start)
        self.bounds = [closed.bounds()[j] for j in self.others]

    def _elsewhere(self) -> list:
        """Other places to search from where a distance is rejected: each of
        the others up or down from the estimate. A value can be explained in
        a way that the path from the end does not come to."""
        out = [self.y]
        for j, (low, _) in enumerate(self.bounds):
            for move in (0.3,) if low == 0.0 else (-4.0, 1.5):
                out.append(self.y.copy())
                out[-1][j] += move
        return out

    def _at(self, v: float, y: npt.NDArray) -> tuple:
        """The point at ``v`` with the others at ``y``, and the derivatives
        of its own coordinate by the others."""
        phi = np.empty(self.others.size + 1)
        phi[self.others] = y
        slope = np.zeros(phi.size)
        if self.from_1:
            phi[self.k] = v / (self.rest - v)
            return phi, slope
        at_0 = np.isin(self.set, self.closed.zeros)
        odds = np.where(at_0, phi[self.set], np.exp(phi[self.set]))
        share = v / (self.rest - v)
        phi[self.k] = share * (1.0 + float(np.sum(odds)))
        slope[self.set] = share * np.where(at_0, 1.0, odds)
        return phi, slope

    def deviance(self, v: float, starts: list) -> tuple:
        """The profile deviance at ``v``, the best that searches from
        ``starts`` find, and where the others are there."""
        from scipy.optimize import minimize

        def nll(y: npt.NDArray) -> tuple:
            phi, slope = self._at(v, y)
            f, g = self.closed.both(phi)
            if not (np.isfinite(f) and np.all(np.isfinite(g))):
                return 1e300, np.zeros(y.size)
            return f, (g + g[self.k] * slope)[self.others]

        best = (np.inf, starts[0])
        for y in starts:
            if y.size:
                res = minimize(
                    nll,
                    y,
                    jac=True,
                    method="L-BFGS-B",
                    bounds=self.bounds,
                    options={"gtol": 1e-7, "ftol": 1e-14, "maxiter": 500},
                )
                y = np.asarray(res.x, dtype=float)
            best = min((best, (nll(y)[0], y)), key=lambda f: f[0])
        return 2.0 * (best[0] - self.least), best[1]

    def crossing(self, crit: float) -> float:
        """The distance at which the deviance passes ``crit``, ``rest`` where
        it does not."""
        from scipy.optimize import brentq

        last = self.rest * (1.0 - 1e-6)
        inside, step, y = 0.0, 0.01 * self.rest, self.y
        with np.errstate(all="ignore"), ignoring_warnings():
            while True:
                v = min(inside + step, last)
                dev, at = self.deviance(v, [y])
                if dev > crit:
                    dev, at = self.deviance(v, self._elsewhere())
                if dev > crit:
                    break
                if v == last:
                    return self.rest
                inside, step, y = v, 1.4 * step, at
            starts = [y, at]
            return float(
                brentq(
                    lambda u: self.deviance(u, starts)[0] - crit,
                    inside,
                    v,
                    xtol=1e-9 * self.rest,
                )
            )


def _off_its_end(model: Any, k: int, alpha_ci: float, bound: str) -> Any:
    """The likelihood-ratio bound on the probability that is parameter ``k``,
    estimated at an end of its range: from there (:class:`_OffItsEnd`)."""
    from surpyval._likelihood_ratio.search import (
        critical_value,
        signed_side,
    )

    est = float(model.params[k])
    signed = signed_side(alpha_ci, bound)
    crit, side = critical_value(*signed), signed[1]
    away = "upper" if est == 0.0 else "lower"
    found = {"lower": est, "upper": est}
    if side in ("two-sided", away):
        off = _OffItsEnd(model, k).crossing(crit)
        found[away] = off if est == 0.0 else est - off
    sides = ("lower", "upper") if bound == "two-sided" else (bound,)
    return _side(np.array([found[s] for s in sides]), bound)


def param_lr(model: Any, k: int, alpha_ci: float, bound: str) -> Any:
    """The likelihood-ratio bound on parameter ``k`` (``params[k]``)."""
    if model._is_probability()[k] and float(model.params[k]) in (0.0, 1.0):
        return _off_its_end(model, k, alpha_ci, bound)
    to, back = _scale(model, k)

    def psi(m: Any) -> float:
        return float(to(m.params[k]))

    rows: tuple = ((), ())
    far = (-np.inf, np.inf)
    if not model._is_probability()[k]:
        c = np.zeros(model._theta.size)
        if k < model._layout.P:
            c[: model._layout.P] = model._reported_map()[0][k]
        else:
            # (a coefficient on a probability's logit)
            c[k] = model._jacobian()[k, k]
        rows = (((c, -1.0),), ((c, 1.0),))
        size, at = float(np.linalg.norm(c)), psi(model)
        if not np.isfinite(at):
            theta = model._theta.copy()
            theta[k] = _FROM_0
            at = psi(at_theta(model, theta))
        far = (at - _FAR * size, at + _FAR * size)
    if rows[0] and k in _Closed(model).zeros:
        # (on the rate itself, from its maximum at 0)
        found = _searched(
            model,
            lambda m: float(m.params[k]),
            (None, rows[1]),
            alpha_ci,
            bound,
            (0.0, np.inf),
            (-np.inf, back(far[1])),
            (lambda q: (to(q) - at) / size, lambda t: back(at + t * size)),
        )
        return _side(found, bound)
    distance = None
    if rows[0]:
        distance = (lambda v: (v - at) / size, lambda t: at + t * size)
    found = _searched(
        model, psi, rows, alpha_ci, bound, far=far, distance=distance
    )
    return _side(back(found), bound)


def sojourn_lr(
    model: Any, state: Any, rows: npt.NDArray, alpha_ci: float, bound: str
) -> Any:
    """The likelihood-ratio bound on the mean stay in ``state``, searched
    on its log."""
    log_m, _ = model._sojourn(state, rows)  # (its refusals first)
    if not np.all(np.isfinite(rows)):
        return _side(np.full(2 if bound == "two-sided" else 1, np.nan), bound)

    def psi(m: Any) -> float:
        return float(m._sojourn(state, rows)[0])

    # (no mean stay is too short where a rate out of the state has no
    # upper bound)
    a = model.transitions.index(state)
    leaving = np.flatnonzero(model.transitions.from_index() == a)
    D = model._intensities(model._u(rows)[0], model.start)[1]
    off = tuple((model._pad(D[h]), 1.0) for h in leaving)
    if np.all(np.isin(leaving, _Closed(model).zeros)):
        # (every rate out of the state at 0: on their sum, from there)
        from surpyval._likelihood_ratio.check import bound_as_asked

        turned = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        with bound_as_asked(bound), np.errstate(divide="ignore"):
            total = _searched(
                model,
                lambda m: float(np.exp(-m._sojourn(state, rows)[0])),
                (None, off),
                alpha_ci,
                turned,
                (0.0, np.inf),
            )
        warn_may_stop_short(
            "the mean time in a state",
            (total > 0) & np.isfinite(total),
            alpha_ci,
            bound,
        )
        with np.errstate(divide="ignore"):
            return _side(1.0 / total[::-1], bound)
    found = _searched(
        model, psi, (off, ()), alpha_ci, bound, far=(log_m - _FAR, np.inf)
    )
    if model._layout.P > model._layout.H:
        found = _further_stay(
            model,
            found,
            lambda theta, b: at_theta(model, theta)._sojourn(
                model.transitions.states[b], rows
            ),
            alpha_ci,
            bound,
            a,
            rows.tobytes(),
        )
    # (a side at its limit is not a search's answer)
    warn_may_stop_short(
        "the mean time in a state", np.isfinite(found), alpha_ci, bound
    )
    return _side(np.exp(found), bound)


def occupancy_lr(
    model: Any,
    flat: npt.NDArray,
    rows: npt.NDArray,
    state: Any,
    s: float,
    from_state: Any,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The likelihood-ratio bound on the occupation probability at each
    time ``flat[j]`` (covariate row ``rows[j]``), searched on its logit;
    where it is not strictly inside (0, 1) both bounds are it."""
    closed = _Closed(model)
    if closed.zeros.size:
        closed.start[closed.zeros] = _JUST_OFF
    at_end, est = off_the_ends(
        model,
        lambda m: m._occ(flat, rows, state, s, from_state, se=False),
        closed.theta(closed.start),
    )

    def value_at(m: Any, j: int) -> float:
        return float(
            m._occ(
                flat[j : j + 1], rows[j : j + 1], state, s, from_state, False
            )[0]
        )

    inside = np.any((est > 0) & (est < 1))
    reg = region(model, closed) if inside else None
    out = logit_bounds(
        lambda phi: at_theta(model, closed.theta(phi)),
        reg,
        # (one at an end is searched below, from off it)
        np.where(at_end, np.round(est), est),
        np.ones(flat.size),
        value_at,
        alpha_ci,
        bound,
    )
    from surpyval._likelihood_ratio.search import (
        critical_value,
        signed_side,
    )

    signed = signed_side(alpha_ci, bound)
    crit = critical_value(*signed)
    if not inside or crit == 0:
        # (nothing is searched: at a one-sided 0.5 the region is the fit)
        return out
    warn_may_stop_short(
        "a state occupation probability", inside, alpha_ci, bound
    )

    def value_of(
        theta: npt.NDArray, j: int, b: int, t: float | None = None
    ) -> tuple:
        at = flat[j : j + 1] if t is None else np.array([t])
        p, G = at_theta(model, theta)._occ_gradient(
            model._u(rows[j : j + 1]), s, at, b, from_state, rows[j : j + 1]
        )
        return float(p[0]), G[0]

    def anchor(j: int) -> float | None:
        if not flat[j] > s:
            # (nothing has moved yet: the starting shares)
            return None
        # (of the time since s, in the mean gap between visits, so that it
        # is the same time in every unit)
        gap = model._scale
        step = round(np.log2((float(flat[j]) - s) / gap) / _APART)
        return s + gap * 2.0 ** (_APART * step)

    out = _further(
        model,
        closed,
        est,
        out,
        value_of,
        crit,
        signed[1],
        model.transitions.index(state),
        anchor,
        lambda j, t: (crit, s, from_state, t, rows[j].tobytes()),
    )
    # (the end itself, where the estimate is)
    for k, side in enumerate(
        ("lower", "upper") if bound == "two-sided" else (bound,)
    ):
        sides = out if out.ndim == 1 else out[:, k]
        end = 0.0 if side == "lower" else 1.0
        sides[at_end & (np.round(est) == end)] = end
    return out


def _further_stay(
    model: Any,
    found: npt.NDArray,
    value_of: Any,
    alpha_ci: float,
    bound: str,
    state: int,
    asked: bytes,
) -> npt.NDArray:
    """The bounds ``found`` on the log of the mean stay in ``state``
    (``value_of(theta, state)``, with its gradient) of a fit with
    covariates, each side that is a number taken further as a
    probability's is (``_further``): from the estimate, from each
    intensity near 0 at a corner of the covariates (``_corners``) and from
    the ends of every other state's stay (``_ends``)."""
    from surpyval._likelihood_ratio.search import (
        critical_value,
        signed_side,
    )

    signed = signed_side(alpha_ci, bound)
    crit = critical_value(*signed)
    if not crit > 0 or not np.any(np.isfinite(found)):
        return found
    signs = {"two-sided": (-1.0, 1.0), "lower": (-1.0,), "upper": (1.0,)}
    closed = _Closed(model)
    level = crit + 2.0 * closed.fun(closed.start)
    starts = [(closed, closed.start)]
    starts += [
        (closed, point) for dev, point in _corners(model) if dev <= crit
    ]
    left = np.unique(model.transitions.from_index())
    out = np.array(found, dtype=float)
    with np.errstate(all="ignore"), ignoring_warnings():
        ends = _ends(
            model, starts, value_of, level, (crit, asked), left, chance=False
        )
        for k, sign in enumerate(signs[signed[1]]):
            if np.isfinite(out[k]):
                far = _furthest(
                    closed, ends, value_of, sign, level, state, False
                )
                out[k] = sign * np.fmax(sign * out[k], sign * far)
    return out


def _furthest(
    closed: _Closed,
    ends: dict,
    value_of: Any,
    sign: float,
    level: float,
    state: int,
    chance: bool = True,
) -> float:
    """The furthest of ``state``'s own end on the side ``sign`` in
    ``ends`` (``_ends``) and those searched for from the other ends;
    ``nan`` where there is none."""
    far = ends[state, sign][0]
    for point in _places(ends, (state, sign)):
        end, _ = _extreme_from(
            closed,
            point,
            lambda theta: value_of(theta, state),
            sign,
            level,
            chance,
        )
        far = sign * np.fmax(sign * far, sign * end)
    return float(far)


def _further(
    model: Any,
    fitted: _Closed,
    est: npt.NDArray,
    out: npt.NDArray,
    value_of: Any,
    crit: float,
    side: str,
    state: int,
    anchor: Any,
    asked: Any,
) -> npt.NDArray:
    """The bounds ``out`` on the probabilities ``est`` of ``state``
    (``value_of(theta, j, state)``, each with its gradient) of the fit
    ``fitted``, taken further
    where a constrained search from one of a few more starts reaches
    further in the region.

    The shared search can stop at a nearer extreme than the region's: a
    probability of a chain that goes back and forth has several over the
    region. The starts are:

    - the estimate, whose own search can pass a nearer extreme that the
      parameters' profiles lead to;
    - with a parameter at an end of its range, one that it has come off
      (``_off_each_end``): just off it, a probability of 1 is 1;
    - each intensity near 0, where the region holds it (``_near_zero``):
      the region runs on there, long and flat, and nothing leads a search
      to it. The start is joined to the estimate by the points followed;
    - with covariates or periods, the ends found for every state from
      those and from each intensity near 0 at one corner of the covariates
      and as large as ever at another (``_corners``, #2029): the furthest
      place for one state is often one that only another state's search is
      led to. They are searched for at times a factor of 4 apart, once each
      (``_ends``), and a time asked starts from those at the nearest: a
      curve does not pay for them at every time, and a bound does not
      depend on what else is asked.

    A bound is only ever replaced by a point of the region beyond it.
    The region can reach out in more directions than these starts cover,
    so the caller warns (``warn_may_stop_short``)."""
    signs = {"two-sided": (-1.0, 1.0), "lower": (-1.0,), "upper": (1.0,)}
    starts = [(fitted, fitted.start), *_near_zero(model, crit)]
    starts += [(fitted, point) for point in _off_each_end(fitted, crit)]
    varied = model._layout.P > model._layout.H
    corners = [
        (fitted, point)
        for dev, point in (_corners(model) if varied else ())
        if dev <= crit
    ]
    found = np.array(out, dtype=float).reshape(est.size, -1)
    level = crit + 2.0 * fitted.fun(fitted.start)
    with np.errstate(all="ignore"), ignoring_warnings():
        for row in np.flatnonzero((est > 0) & (est < 1)):
            j = int(row)
            places: list = []
            t = anchor(j) if varied else None
            if t is not None:
                ends = _ends(
                    model,
                    starts + corners,
                    lambda theta, b, j=j, t=t: value_of(theta, j, b, t),
                    level,
                    asked(j, t),
                    range(len(model.transitions.states)),
                )
                places = [(fitted, point) for point in _places(ends)]
            for k, sign in enumerate(signs[side]):
                for closed, start in starts + places:
                    end, _ = _extreme_from(
                        closed,
                        start,
                        lambda theta, j=j: value_of(theta, j, state),
                        sign,
                        crit + 2.0 * closed.fun(closed.start),
                    )
                    # (nan, a side the search did not find, stays so)
                    if sign * (end - found[j, k]) > 0:
                        found[j, k] = end
    return found.reshape(np.shape(out))


def _off_each_end(closed: _Closed, crit: float) -> list:
    """The estimate with each parameter that is at an end of its range
    (``closed.zeros``) well off it, and still in the region at ``crit``."""
    out = []
    level = 0.5 * crit + 2.0 * closed.fun(closed.start)
    for j in closed.zeros:
        point = closed.start.copy()
        point[j] = 1.0
        while 2.0 * closed.fun(point) > level and point[j] > _JUST_OFF:
            point[j] *= 0.5
        out.append(point)
    return out


def _near_zero(model: Any, crit: float) -> list:
    """The far end of each intensity's profile towards 0 that stays in the
    region at ``crit`` (:class:`_Side`), ``(closed, point)``. Kept on the
    model: they do not depend on what is asked."""
    from surpyval._bootstrap import keep_last

    kept = model.__dict__.setdefault("_lr_near_zero", {})
    key = (model._theta.tobytes(), crit)
    out = kept.get(key)
    if out is None:
        # (without covariates or periods the retries of a rejected point
        # found no more starts, at most of the cost of a fit with several
        # states)
        retry = model._layout.P > model._layout.H
        out = []
        zeros = _Closed(model).zeros
        for h in np.setdiff1d(np.arange(model._layout.H), zeros):
            c = np.eye(model._theta.size)[h]
            down = _Side(model, c, -1.0, crit, _NEAR, retry)
            if down.open:
                out.append((down.closed, down.point(*down.path[-1])))
        keep_last(kept, key, out, _LEVELS_KEPT)
    return out


#: The log rate (in units of the mean gap) at which an intensity is near 0
#: at a corner of the covariates.
_ABSENT = -25.0
#: Two ends nearer than this in every parameter are one place to start.
_SAME = 1e-2
#: How many calls' ends are kept on a model.
_ENDS_KEPT = 256
#: How many levels' profiles towards 0 are kept on a model.
_LEVELS_KEPT = 8
#: The times at which every state's ends are searched for are this many
#: doublings apart.
_APART = 2.0


def _corners(model: Any) -> list:
    """For each intensity, at each corner of the covariates (and periods)
    its rows in the data span: the least deviance with the intensity near
    0 there, and where it is, searched from the estimate over every other
    direction. An intensity can be near 0 at one corner and ordinary at
    the others, its coefficients as large as that takes.

    A corner is the row furthest out in a direction that takes each
    column up or down: every such direction for up to two columns, and one
    column at a time for more. Kept on the model: they depend on the fit
    alone, not on the level or on what is asked."""
    from itertools import product

    from surpyval.multistate.panel import _pieces

    kept = model.__dict__.get("_lr_corners")
    if kept is not None and kept[0] == model._theta.tobytes():
        return kept[1]
    closed = _Closed(model)
    lik = closed.lik
    owner, _, _, period = _pieces(lik.t0, lik.t1, lik.engine.cuts)
    D = lik.engine.layout.design(lik.U[owner], period)
    hat = closed.start
    nll_hat = closed.fun(hat)
    cov = model._cov_theta
    usable = cov is not None and np.all(np.isfinite(cov))
    out: list = []
    with np.errstate(all="ignore"), ignoring_warnings():
        for h in range(D.shape[1]):
            rows = np.unique(D[:, h, :], axis=0)
            columns = np.flatnonzero(np.ptp(rows, axis=0) > 0)
            if columns.size <= 2:
                ways = np.array(
                    list(product((-1.0, 1.0), repeat=columns.size))
                )
            else:
                ways = np.vstack([np.eye(columns.size), -np.eye(columns.size)])
            picked = {int(np.argmax(rows[:, columns] @ way)) for way in ways}
            for row in rows[sorted(picked)]:
                c = np.zeros(hat.size)
                c[: row.size] = row
                size = float(np.linalg.norm(c))
                N = finite_svd(c[None])[2][1:].T
                v_hat = N.T @ hat
                base = c * (_ABSENT / size**2)
                H0 = None
                if usable:
                    try:
                        H0 = np.linalg.inv(N.T @ np.linalg.inv(cov) @ N)
                        H0 = 0.5 * (H0 + H0.T)
                        np.linalg.cholesky(H0)
                    except np.linalg.LinAlgError:
                        H0 = None
                nll, v = _held_minimum(closed, base, N, v_hat, H0)
                if np.isfinite(nll):
                    out.append((2.0 * (nll - nll_hat), base + N @ v))
    model.__dict__["_lr_corners"] = (model._theta.tobytes(), out)
    return out


def _ends(
    model: Any,
    starts: list,
    value: Any,
    level: float,
    asked: tuple,
    states: Any,
    chance: bool = True,
) -> dict:
    """The furthest end a constrained search finds from any of ``starts``
    for each of ``states`` and side, ``{(state, sign): (probability, point)}``.
    Kept on the model by what was ``asked``, for the next state asked
    for."""
    from surpyval._bootstrap import keep_last

    kept = model.__dict__.setdefault("_lr_ends", {})
    key = (model._theta.tobytes(), chance, *asked)
    out = kept.get(key)
    if out is None:
        out = {}
        for b in states:
            for sign in (-1.0, 1.0):
                best: tuple[float, npt.NDArray | None] = (np.nan, None)
                for closed, start in starts:
                    end, x = _extreme_from(
                        closed,
                        start,
                        lambda theta, b=b: value(theta, b),
                        sign,
                        level,
                        chance,
                    )
                    if np.isfinite(end) and not sign * (end - best[0]) <= 0:
                        best = (end, x)
                out[b, sign] = best
        keep_last(kept, key, out, _ENDS_KEPT)
    return out


def _places(ends: dict, but: Any = None) -> list:
    """The points of ``ends`` other than that of the ``(state, sign)``
    ``but``, each place once."""
    mine = None if but is None else ends[but][1]
    places = [] if mine is None else [mine]
    first = len(places)
    for _, point in ends.values():
        if point is not None and not any(
            np.max(np.abs(point - place)) < _SAME for place in places
        ):
            places.append(point)
    return places[first:]


def _extreme_from(
    closed: _Closed,
    start: Any,
    value_of: Any,
    sign: float,
    level: float,
    chance: bool = True,
) -> tuple[float, npt.NDArray | None]:
    """The probability ``value_of(theta)`` (another function where not
    ``chance``) at the furthest point towards ``sign`` that a constrained
    search (SLSQP, exact gradients, on a probability's logit) from
    ``start`` reaches with twice the negative log-likelihood at most
    ``level``, and the point; ``nan`` and ``None`` where it reaches
    none."""
    from scipy.optimize import minimize

    kept: dict = {}

    def scaled(phi: npt.NDArray) -> tuple:
        # (the search asks for the value and then for the gradient)
        key = phi.tobytes()
        if key not in kept:
            p, g = value_of(closed.theta(phi))
            g = closed.by_phi(phi, g)
            if chance:
                p, g = np.log(p) - np.log1p(-p), g / (p * (1.0 - p))
            kept.clear()
            kept[key] = (p, g)
        return kept[key]

    def room(phi: npt.NDArray) -> float:
        # (with its gradient, which the likelihood keeps)
        return max(level - 1e-8 - 2.0 * closed.both(phi)[0], -1e6)

    x = np.asarray(start, dtype=float)
    for _ in range(3):
        res = minimize(
            lambda phi: -sign * scaled(phi)[0],
            x,
            jac=lambda phi: -sign * scaled(phi)[1],
            method="SLSQP",
            bounds=closed.bounds(),
            constraints=[
                {
                    "type": "ineq",
                    "fun": room,
                    "jac": lambda phi: -2.0 * closed.jac(phi),
                }
            ],
            options={"ftol": 1e-10, "maxiter": 100},
        )
        if not np.all(np.isfinite(res.x)):
            return np.nan, None
        x = np.asarray(res.x, dtype=float)
        if res.status == 0:
            break
    # A point just outside is brought back along the line from the start
    inner, outer = 0.0, 1.0
    if 2.0 * closed.fun(x) > level:
        for _ in range(40):
            mid = 0.5 * (inner + outer)
            if 2.0 * closed.fun(start + mid * (x - start)) <= level:
                inner = mid
            else:
                outer = mid
        x = start + inner * (x - start)
    return float(value_of(closed.theta(x))[0]), x


# -- the bootstrap ----------------------------------------------------------
def refit(model: Any, drawn: npt.NDArray) -> Any:
    """``model`` fitted again, as it was, to the visits of the subjects
    ``drawn``; each refit is read from the model's shares of the first
    states seen."""
    from surpyval.multistate._bounds import panel_resample
    from surpyval.utils.no_maximum import (
        NoFiniteMaximumError,
        estimates_only,
        fit_anyway,
    )

    shared = [j for j, b in enumerate(model.shared) if b]
    # (a resample on which a coefficient runs off is kept at its limit)
    with fit_anyway(), estimates_only():
        out = type(model)._fit(
            panel_resample(model._data, drawn),
            list(model.covariate_names),
            shared,
            model._hidden,
            model._on_intensities,
        )

    # (the covariates the model estimates and the refit does not: absent
    # where the column is all 0 over the resample's gaps)
    absent = np.setdiff1d(model._kept, out._kept)
    if absent.size:
        d = out._data
        if np.any(d.Z[d.intervals() - 1][:, absent] != 0):
            raise NoFiniteMaximumError(
                "a covariate is constant but not 0 over the resample's "
                "gaps, aliased with the baseline intensities"
            )
    out._absent_effects = _absent_effects(model, out)
    # (a prediction from the initial probabilities depends on a covariate
    # that acts on them, as it does on one that acts on the intensities)
    names = list(model.covariate_names)
    initial = set() if model._hidden is None else {
        names.index(c)
        for name, c in out._absent_effects.items()
        if name in model._hidden.initial_effect_names()
    }  # fmt: skip
    out._absent = np.array(sorted({*absent.tolist(), *initial}), dtype=int)
    out._p0 = model._p0
    return out


def _absent_effects(model: Any, refit: Any) -> dict:
    """The coefficients on the misclassification and initial
    probabilities that ``model`` estimates and ``refit`` does not,
    ``{name: covariate}``: absent from its likelihood where the covariate
    is 0 at every reading that informs the pair, or first visit. One
    constant but not 0 there (or a combination of the others) is aliased
    with the probability, so the refit is not the model's and is left
    out; as is one whose units could not have started in every state the
    model's coefficients are of."""
    from surpyval.utils.no_maximum import NoFiniteMaximumError

    hd = model._hidden
    if hd is None or not (hd.effects.n or hd.initial_effects.n):
        return {}
    d = refit._data
    read, firsts = d.readings(), d.first_rows()
    if hd.initial_effects.n and not np.array_equal(
        hd.initial_free, refit._hidden.initial_free
    ):
        raise NoFiniteMaximumError(
            "no unit of the resample can have started in one of the "
            "states, whose initial probability a covariate acts on"
        )
    asked = [
        (name, hd.informs(read, hd.free_pairs[k][0]), j)
        for name, k, j in zip(hd.effect_names(), hd.effects.on, hd.effects.col)
    ]
    asked += [
        (name, firsts, j)
        for name, j in zip(hd.initial_effect_names(), hd.initial_effects.col)
    ]
    have = {
        *refit._hidden.effect_names(),
        *refit._hidden.initial_effect_names(),
    }
    out = {}
    for name, rows, j in asked:
        if name in have:
            continue
        if np.any(d.Z[rows, j] != 0):
            raise NoFiniteMaximumError(
                "a covariate is constant but not 0 over the rows of the "
                "resample that inform a misclassification or initial "
                "probability, aliased with it"
            )
        out[name] = model.covariate_names[j]
    return out


def _absent_names(model: Any, refit: Any) -> list:
    own = [model.covariate_names[j] for j in getattr(refit, "_absent", [])]
    effects = getattr(refit, "_absent_effects", {}).values()
    return own + sorted(set(effects) - set(own))


def param_of(model: Any, refit: Any, name: str) -> float:
    """The refit's parameter ``name``: an initial probability that is not
    one of its parameters is still its value for that state (0, its limit,
    where no drawn unit can have started there); a
    coefficient of a covariate absent from its resample is undefined."""
    names = refit.parameter_names
    if name in names:
        return float(refit.params[names.index(name)])
    hd = model._hidden
    if hd is not None and name in hd.initial_probability_names():
        # (0 where no drawn unit can have started in the state, and what
        # the others leave where it is the refit's own reference)
        k = hd.initial_probability_names().index(name)
        return float(refit.initial_probabilities[hd.initial_states[k]])
    if name in getattr(refit, "_absent_effects", {}):
        return np.nan
    for c in _absent_names(model, refit):
        if name == c or name.endswith(f": {c}"):
            return np.nan
    raise ValueError(f"the refit has no parameter {name!r}")


def at_rows(refit: Any, values: npt.NDArray, rows: npt.NDArray) -> Any:
    """``values`` of a refit at the covariate ``rows`` (one each), with
    those away from 0 in a covariate absent from its resample undefined."""
    absent = getattr(refit, "_absent", np.zeros(0, dtype=int))
    if absent.size:
        away = np.any(np.atleast_2d(rows)[:, absent] != 0, axis=1)
        values = np.where(away, np.nan, values)
    return values


def refits(model: Any, n_boot: Any, random_state: Any) -> Any:
    """The case-bootstrap refits of ``model``, the subjects drawn with
    replacement (``surpyval._bootstrap``). Kept on the model for an
    integer seed."""
    from surpyval._bootstrap import bootstrap_draws, check_n_boot

    n_boot = check_n_boot(n_boot)
    key = (
        (n_boot, int(random_state))
        if isinstance(random_state, (int, np.integer))
        and not isinstance(random_state, bool)
        else None
    )
    kept = model.__dict__.setdefault("_boot_refits", {})
    if key is not None and key in kept:
        return kept[key]
    found = bootstrap_draws(resampling(model), None, n_boot, random_state)
    if key is not None:
        kept[key] = found
    return found


def resampling(model: Any) -> Any:
    """What the case bootstrap of ``model`` draws (the subjects, each with
    every visit it has) and how it refits (:func:`refit`)."""
    from surpyval._bootstrap import Resampling

    data = model._data
    return Resampling(
        np.ones(data.size), lambda r: refit(model, r.drawn), units=data.unit
    )


def bootstrap(
    model: Any,
    est: npt.ArrayLike,
    value_of: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    method: str = "bootstrap",
) -> npt.NDArray:
    """The percentile bound over the refits of ``value_of(refit)``; with
    ``method="bca"``, Efron's BCa interval of the same refits, its
    acceleration from the jackknife over the subjects (each left out
    once, its refits kept on the model with the bootstrap's)."""
    from surpyval._bootstrap import percentile_interval

    found = refits(model, n_boot, random_state)
    found.warn(advice=refit_advice(model))
    from surpyval.univariate._refit_bounds import warn_absent

    est = np.atleast_1d(np.asarray(est, dtype=float))
    draws = np.empty((len(found.fits), est.size))
    counts = dict.fromkeys(model.covariate_names, 0)
    with np.errstate(all="ignore"):
        for b, fit in enumerate(found.fits):
            draws[b] = np.ravel(value_of(fit))
            for c in _absent_names(model, fit):
                counts[c] += 1
    absent = any(counts.values())
    alternative = no_refits_alternative(model)
    if absent:
        warn_absent(counts, len(found.fits), alternative)
    if method == "bootstrap":
        return np.asarray(
            percentile_interval(
                draws,
                alpha_ci,
                bound,
                est,
                nan_skip=absent,
                alternative=alternative,
            )
        )
    from surpyval._bootstrap import (
        jackknife_draws,
        kept_jackknife_fits,
        warn_jackknife,
    )
    from surpyval.univariate._refit_bounds import bca_bounds

    rs = resampling(model)
    kept = model.__dict__.setdefault("_boot_refits", {})
    if "jackknife" not in kept:
        kept["jackknife"] = kept_jackknife_fits(rs)
    warn_jackknife(kept["jackknife"])
    jack, weights = jackknife_draws(
        rs, lambda fit: np.ravel(value_of(fit)), kept["jackknife"]
    )
    return bca_bounds(
        draws, est, jack, weights, alpha_ci, bound, alternative=alternative
    )
