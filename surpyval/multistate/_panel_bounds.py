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
short of a verified maximum is kept and counted. A state no drawn unit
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

from surpyval.multistate._bounds import logit_bounds, refit_advice
from surpyval.univariate.competing_risks.parametric._bounds import profile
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
    intensities, where the fit found some running to 0 (``zeros``): each of
    those is searched as the rate itself, from its maximum at 0, the edge
    of ``[0, inf)``, and every other parameter as in the search vector.
    From the fit's own log rate near -20 the likelihood is flat in it, so
    a search would not move it back up, though the region holds such rates.
    ``zeros`` is empty (and the vector the model's own) on any other fit,
    and with covariates, periods or misclassification.
    """

    def __init__(self, model: Any) -> None:
        from surpyval.multistate.panel import _RUNAWAY_LOG_Q

        self.lik = model._likelihood()
        H = model._layout.H
        theta = model._theta
        self.zeros = np.zeros(0, dtype=int)
        if model.maximum == "no finite maximum" and theta.size == H:
            self.zeros = np.flatnonzero(theta < _RUNAWAY_LOG_Q)
        self.start = theta.copy()
        self.start[self.zeros] = 0.0

    def theta(self, phi: npt.NDArray) -> npt.NDArray:
        """The search vector at ``phi``."""
        phi = np.asarray(phi, dtype=float)
        if not self.zeros.size:
            return phi
        out = phi.copy()
        out[self.zeros] = np.log(np.maximum(phi[self.zeros], _ZERO))
        return out

    def fun(self, phi: npt.NDArray) -> float:
        return self.lik.fun(self.theta(phi))

    def both(self, phi: npt.NDArray) -> tuple:
        """The negative log-likelihood at ``phi`` and its gradient."""
        f, g = self.lik(self.theta(phi))
        if self.zeros.size:
            g = np.array(g, dtype=float)
            g[self.zeros] /= np.maximum(phi[self.zeros], _ZERO)
        return f, g

    def jac(self, phi: npt.NDArray) -> npt.NDArray:
        return self.both(phi)[1]

    def bounds(self) -> list:
        out: list = [(None, None)] * self.start.size
        for h in self.zeros:
            out[h] = (0.0, None)
        return out


def region(model: Any, closed: _Closed) -> Any:
    """The model's likelihood over its search vector (``closed``), with
    its exact gradient, as a ``LikelihoodRegion``."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    return LikelihoodRegion(
        closed.fun,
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
        return np.log, np.exp
    if k >= model._layout.P:
        return logit, expit
    return (lambda v: v), (lambda v: v)


def _side(values: npt.NDArray, bound: str) -> Any:
    values = np.asarray(values, dtype=float)
    return values if bound == "two-sided" else float(values[0])


#: How far (in log rate, or in a standardised coefficient) an open side
#: is followed at least, and at most: out there every probability is at its
#: limit to ``exp(-_FAR)``.
_FAR = 60.0
_FARTHEST = 200.0
#: How little the deviance changes over the last step where the profile has
#: reached its limit.
_LEVEL = 1e-7


def _held_minimum(closed: _Closed, base: Any, N: Any, v0: Any) -> tuple:
    """The least negative log-likelihood over ``base + N v``, searched
    from ``v0`` with the exact gradient: ``(value, v)``. (Where a rate is
    searched from 0, ``N`` is some of the axes.)"""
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
    res = minimize(nll, v0, jac=True, **how)
    return float(res.fun), np.asarray(res.x, dtype=float)


def open_side(
    model: Any, c: npt.NDArray, direction: float, alpha_ci: float, bound: str
) -> bool:
    """Whether the region of ``c @ theta`` (a log intensity, a
    coefficient) is open towards ``direction``: its profile deviance,
    followed from the estimate, stays within the critical value out to
    where it no longer changes, so no value however large is rejected (the
    interval runs to infinity, as where a fast exchange between two states
    explains the visits as well as the fit does, whatever its rate).

    The search for the extreme of a function (``profile``) has no such
    answer: it ends at the furthest point it has tried (#1954). ``False``
    where the deviance passes the critical value, or is not level by
    ``_FARTHEST``: the search then decides."""
    from surpyval._likelihood_ratio.search import (
        critical_value,
        signed_side,
    )

    crit = critical_value(*signed_side(alpha_ci, bound))
    c = np.asarray(c, dtype=float)
    closed = _Closed(model)
    on = np.flatnonzero(c)
    # (the one held is followed on its log)
    closed.zeros = np.setdiff1d(closed.zeros, on)
    hat = model._theta.copy()
    hat[closed.zeros] = 0.0
    # the directions that leave c @ theta as it is
    if on.size == 1:
        N = np.delete(np.eye(c.size), on[0], axis=1)
    else:
        N = np.linalg.svd(c[None])[2][1:].T
    ahead = direction * c / float(np.linalg.norm(c))
    # From the estimate, and with another intensity, or every one, taken
    # out as far: the way back of a fast exchange
    H = model._layout.H
    moves = np.zeros((H + 1, c.size))
    moves[:H, :H] = np.eye(H)
    moves[H, :H] = 1.0
    moves[:, closed.zeros] = 0.0
    nll_hat = closed.fun(hat)
    v, slope = N.T @ hat, np.zeros(N.shape[1])
    base0 = hat - N @ v
    lowest = np.full(v.size, -np.inf)
    if closed.zeros.size:
        lowest[np.isin(np.argmax(N, axis=0), closed.zeros)] = 0.0
    t, step, before = 0.0, 0.5, 0.0
    with np.errstate(all="ignore"), ignoring_warnings():
        while t < _FARTHEST:
            t += step
            base = base0 + t * ahead
            starts = [np.maximum(v + step * slope, lowest), v]
            nll, at = min(
                (_held_minimum(closed, base, N, s) for s in starts),
                key=lambda found: found[0],
            )
            if not 2.0 * (nll - nll_hat) <= crit:
                for move in moves:
                    start = N.T @ (hat + t * move)
                    found = _held_minimum(closed, base, N, start)
                    nll, at = min((nll, at), found, key=lambda f: f[0])
            dev = 2.0 * (nll - nll_hat)
            if not dev <= crit:
                return False
            if t > _FAR and abs(dev - before) <= _LEVEL:
                return True
            slope, v, before = (at - v) / step, at, dev
            step = min(1.4 * step, 10.0)
    return False


def _searched(
    model: Any,
    psi: Any,
    rows: tuple,
    alpha_ci: float,
    bound: str,
    limits: tuple = (-np.inf, np.inf),
    far: tuple = (-np.inf, np.inf),
) -> npt.NDArray:
    """The likelihood-ratio bound on ``psi`` (``profile``), with a side
    where the region is open at its limit (``limits``). ``rows`` gives for
    each side (lower, upper) the ``(c, direction)`` of the parameters
    whose running off takes ``psi`` there: ``psi`` is unbounded where one
    of them is (:func:`open_side`); ``None`` for a side known to be at its
    limit, the estimate itself being there. ``far`` is where, on each
    side, every chance has long reached its limit (``_FAR`` out): a value
    in the region past it shows the side open too."""
    from surpyval._likelihood_ratio.check import bound_as_asked
    from surpyval._likelihood_ratio.search import signed_side
    from surpyval.utils.validation import BOUNDS, check_option

    check_option("bound", bound, BOUNDS)
    _, side = signed_side(alpha_ci, bound)
    sides = ("lower", "upper") if side == "two-sided" else (side,)
    ends = dict(zip(("lower", "upper"), limits))
    off = dict(zip(("lower", "upper"), rows))
    is_open = [
        off[s] is None
        or any(open_side(model, c, d, alpha_ci, bound) for c, d in off[s])
        for s in sides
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
    return out


def param_lr(model: Any, k: int, alpha_ci: float, bound: str) -> Any:
    """The likelihood-ratio bound on parameter ``k`` (``params[k]``)."""
    to, back = _scale(model, k)

    def psi(m: Any) -> float:
        return float(to(m.params[k]))

    rows: tuple = ((), ())
    far = (-np.inf, np.inf)
    if k < model._layout.P:
        c = np.zeros(model._theta.size)
        c[: model._layout.P] = model._reported_map()[0][k]
        # (a log intensity's lower side, a rate of 0, is the search's)
        lower = () if k < model._layout.H else ((c, -1.0),)
        rows = (lower, ((c, 1.0),))
        reach = _FAR * float(np.linalg.norm(c))
        far = (psi(model) - reach if lower else -np.inf, psi(model) + reach)
    if k in _Closed(model).zeros:
        # (on the rate itself, from its maximum at 0)
        found = _searched(
            model,
            lambda m: float(m.params[k]),
            (None, rows[1]),
            alpha_ci,
            bound,
            (0.0, np.inf),
            (-np.inf, back(far[1])),
        )
        return _side(found, bound)
    found = _searched(model, psi, rows, alpha_ci, bound, far=far)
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
            return _side(1.0 / total[::-1], bound)
    found = _searched(
        model, psi, (off, ()), alpha_ci, bound, far=(log_m - _FAR, np.inf)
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
    est = model._occ(flat, rows, state, s, from_state, se=False)

    def value_at(m: Any, j: int) -> float:
        return float(
            m._occ(
                flat[j : j + 1], rows[j : j + 1], state, s, from_state, False
            )[0]
        )

    closed = _Closed(model)
    inside = np.any((est > 0) & (est < 1))
    reg = region(model, closed) if inside else None
    return logit_bounds(
        lambda phi: at_theta(model, closed.theta(phi)),
        reg,
        est,
        np.ones(flat.size),
        value_at,
        alpha_ci,
        bound,
    )


# -- the bootstrap ----------------------------------------------------------
def refit(model: Any, drawn: npt.NDArray) -> Any:
    """``model`` fitted again, as it was, to the visits of the subjects
    ``drawn``; each refit is read from the model's shares of the first
    states seen."""
    from surpyval.multistate._bounds import panel_resample

    shared = [j for j, b in enumerate(model.shared) if b]
    out = type(model)._fit(
        panel_resample(model._data, drawn),
        list(model.covariate_names),
        shared,
        model._hidden,
    )
    from surpyval.utils.no_maximum import NoFiniteMaximumError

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
    out._absent = absent
    out._p0 = model._p0
    return out


def _absent_names(model: Any, refit: Any) -> list:
    return [model.covariate_names[j] for j in getattr(refit, "_absent", [])]


def param_of(model: Any, refit: Any, name: str) -> float:
    """The refit's parameter ``name``: an initial probability it left out
    (no drawn unit can have started in that state) is at its limit, 0; a
    coefficient of a covariate absent from its resample is undefined."""
    names = refit.parameter_names
    if name in names:
        return float(refit.params[names.index(name)])
    if name.endswith(": initial probability"):
        return 0.0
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
    if absent:
        warn_absent(counts, len(found.fits))
    if method == "bootstrap":
        return np.asarray(
            percentile_interval(draws, alpha_ci, bound, est, nan_skip=absent)
        )
    from surpyval._bootstrap import jackknife_draws, jackknife_fits
    from surpyval.univariate._refit_bounds import bca_bounds

    rs = resampling(model)
    kept = model.__dict__.setdefault("_boot_refits", {})
    if "jackknife" not in kept:
        kept["jackknife"] = jackknife_fits(rs)
    jack, weights = jackknife_draws(
        rs, lambda fit: np.ravel(value_of(fit)), kept["jackknife"]
    )
    return bca_bounds(draws, est, jack, weights, alpha_ci, bound)
