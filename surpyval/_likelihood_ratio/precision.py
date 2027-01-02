"""The likelihood-ratio searches' check of a far root at 50 digits (#1690).

A walk's root (``_lr_walk``) is where the profile deviance, solved in
doubles, reaches the critical value. Far out along a valley the doubles
can lose the profile: an ExpoWeibull's ``beta`` lower side at 1e-10 runs
to the Frechet law, with ``alpha`` near ``exp(-1/beta)`` (``e^-1107`` at
``beta`` = 0.0052, below the doubles' 5e-324) and ``mu`` near
``exp(1.6 / beta)``; the profile there is 4.179 (it tends to the
Frechet's 4.2166), and the walk, its ``alpha`` stuck at 5e-324, read
40.47 and a crossing. Such a root is checked: the profile's minimum over
the nuisance parameters, started from the doubles' point at the root, is
polished by Newton's method at 50 digits in the family's likelihood
(``LikelihoodProblem.mp_neg_ll``), and the root is kept only where the
deviance at 50 digits is the critical value, to ``_LR_RESOLVED`` (the
maintainer's #1690 ruling, 11 Dec 2026). It is not otherwise, and the
walk's side is as it is short of a crossing (``"steps"`` at its last
point below the critical value): the edge where the side's limit is in
the region, else open, with a warning. A far root of a model that gives
no likelihood at 50 digits is not kept either: nothing shows it is a
crossing, so its side is open, with a warning naming the root and
``method='wald'`` or ``'bootstrap'`` (the default for every such model,
present and future).

mpmath is optional (``pip install surpyval[precision]``; the maintainer,
12 Dec 2026) and imported here only, when a check runs (``mpmath``, a
stand-in that imports it on first use). Without it a far root is not
kept, as for a model with no likelihood at 50 digits, and the side's
warning says to install it (``available``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

npt_like = Sequence[float] | np.ndarray


def available() -> bool:
    """Whether mpmath, which the check at 50 digits needs, imports (the
    optional ``surpyval[precision]``): an mpmath that is installed but
    fails to import is not available either, and the check is not run."""
    try:
        import mpmath  # noqa: F401
    except Exception:
        return False
    return True


class _Mpmath:
    """mpmath, imported on first use: ``mpmath.mpf`` and the rest, here
    and in the families' functions at 50 digits (``from
    surpyval._likelihood_ratio.precision import mpmath``), which run only
    where ``available``."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            # (introspection, doctest's collection among it, needs no mpmath)
            raise AttributeError(name)
        try:
            import mpmath
        except ImportError as error:
            raise ImportError(
                "The likelihood-ratio check of a far root at 50 digits "
                "needs mpmath, which could not be imported; install it "
                "with pip install surpyval[precision]."
            ) from error
        return getattr(mpmath, name)


mpmath: Any = _Mpmath()

#: The digits the check works to.
DIGITS = 50

#: A root is far where a parameter at it, the bound's or a nuisance one,
#: is more than this factor times its estimate's scale (``max(|estimate|,
#: 1)``), or at the bottom of the doubles (``LOWEST``). A double holds
#: 16 digits; at a factor of 1e8 a parameter's terms in the likelihood,
#: combined with the data and the other parameters at their own scales
#: (``1 - p`` of a NegativeBinomial as ``r`` grows), keep 8 digits at
#: most, and the deviance's differences of 1e-3 (``_LR_RESOLVED``) at a
#: likelihood of tens are at 1e-5 of it: half the digits are gone. A
#: parameter falling towards 0 is not far for that alone: the doubles
#: resolve it to near the smallest normal, down to ``LOWEST`` (a frailty
#: variance at its edge, 0, is the model without frailty), and where its
#: terms lose their digits it reaches the bottom first (an ExpoWeibull
#: ``alpha`` near ``exp(-1/beta)``, 5e-324 for ``e^-1107``; the parent, 12
#: Dec 2026). Roots nearer the estimate are those of a profile the doubles
#: hold, and are not checked (nor slowed: the check costs a second or more).
FAR = 1e8

#: A parameter nearer 0 than this, but not 0, is at the bottom of the doubles.
#: The smallest normal double is 2.2251e-308, and the searches' coordinates
#: end there (``_LN_TINY``); but a search held at that end stops a hair above
#: it, at 2.2300e-308 for one, where it had no smaller number to go to. So
#: there is a margin: 1e-300 is far below any value that data give a
#: parameter, and far enough above the end that a search stopped by it is not
#: taken for one that came to rest (a JointFrailty whose ``terminal_scale``
#: ended there had a lower end of 0.0098 for its ``terminal_shape``, with no
#: warning, where the profile is under the critical value all the way to 0).
#: A parameter whose best value is 0 (a repair's ``rho``, a frailty variance)
#: comes to the bottom too, and is at rest there: the likelihood at 0 itself
#: tells the two apart (``LikelihoodRatioSearches._lr_at_rest``).
LOWEST = 1e-300


def is_far(
    theta: npt_like,
    theta_hat: npt_like,
    at_rest: Callable[[int], bool] | None = None,
) -> bool:
    """Whether a root at ``theta`` (every parameter) is far from the
    estimate ``theta_hat`` (``FAR``). ``at_rest`` says of a parameter at the
    bottom of the doubles (``LOWEST``), by its place, whether it is there
    because its best value is 0: it is not far then."""
    pairs = zip(np.asarray(theta, float), np.asarray(theta_hat, float))
    for j, (t, h) in enumerate(pairs):
        if not np.isfinite(t):
            return True
        if t != 0.0 and abs(t) < LOWEST:
            if at_rest is None or not at_rest(j):
                return True
        scale = max(abs(h), 1.0)
        if abs(t) > FAR * scale:
            return True
    return False


def _from_u(kind: str, lo: float, hi: float, u: Any) -> Any:
    """``_LRCoord._from_u`` at 50 digits."""
    if kind == "log":
        return mpmath.mpf(lo) + mpmath.exp(u)
    if kind == "neglog":
        return mpmath.mpf(hi) - mpmath.exp(-u)
    if kind == "logit":
        return mpmath.mpf(lo) + (mpmath.mpf(hi) - mpmath.mpf(lo)) / (
            1 + mpmath.exp(-u)
        )
    return u


def _to_u(kind: str, lo: float, hi: float, theta: Any) -> Any:
    theta = mpmath.mpf(theta)
    if kind == "log":
        return mpmath.log(theta - lo)
    if kind == "neglog":
        return -mpmath.log(hi - theta)
    if kind == "logit":
        return mpmath.log(theta - lo) - mpmath.log(hi - theta)
    return theta


def deviance_at(
    neg_ll: Callable[[list], Any],
    theta: npt_like,
    theta_hat: npt_like,
    free: list[int],
    coords: Sequence[Any],
    max_steps: int = 200,
) -> float:
    """The profile deviance at 50 digits at the point ``theta``: twice the
    negative log-likelihood ``neg_ll`` (a function of every parameter, at
    50 digits) minimised over the parameters ``free`` from ``theta``, less
    its value at the estimate ``theta_hat``. The minimum is polished by
    Newton's method in the searches' coordinates (``coords``, each
    ``_LRCoord``), halving a step that does not lower it and taking the
    gradient's where the Hessian is not positive definite, to a gradient
    of 1e-20 relative to the likelihood; or it is what the likelihood tends to
    along a level ridge (``_along_a_ridge``). ``nan`` where the likelihood is
    not finite there, or where Newton stalls short of either."""
    with mpmath.workdps(DIGITS):
        base = [mpmath.mpf(float(t)) for t in theta]
        maps = [(coords[j].kind, coords[j]._lo, coords[j]._hi) for j in free]

        def at(u: Any) -> list:
            point = list(base)
            for k, j in enumerate(free):
                point[j] = _from_u(*maps[k], u[k])
            return point

        def f(*u: Any) -> Any:
            value = neg_ll(at(u))
            return value if mpmath.isfinite(value) else mpmath.inf

        f_hat = neg_ll([mpmath.mpf(float(t)) for t in theta_hat])
        u = [_to_u(*maps[k], base[j]) for k, j in enumerate(free)]
        value = f(*u)
        if not (mpmath.isfinite(value) and mpmath.isfinite(f_hat)):
            return float("nan")
        if not u:
            return float(2 * (value - f_hat))
        u, value, converged = _newton(f, u, value, max_steps)
        if not converged:
            kinds = [kind for kind, *_ in maps]
            level = _along_a_ridge(f, u, value, kinds)
            if level is None:
                # (slow, and not level: on to where it stalls)
                u, value, converged = _newton(f, u, value, max_steps, False)
            else:
                value, converged = level, True
        if not converged:
            # Newton stalled short of a minimum: the profile there is not
            # solved, and nothing shows the root
            return float("nan")
        return float(2 * (value - f_hat))


#: Newton's method has gone level where ``_LEVEL_STEPS`` of its steps lower
#: the negative log-likelihood by no more than ``_LEVEL`` in all: a thousandth
#: of ``_LR_RESOLVED``.
_LEVEL, _LEVEL_STEPS = 1e-6, 6

#: How far on a level ridge is looked along, one after the other, in the log
#: of the parameter that runs off the fastest
_RIDGE = (3.0, 6.0)


def _newton(
    f: Callable[..., Any],
    u: list,
    value: Any,
    max_steps: int,
    till_level: bool = True,
) -> tuple[list, Any, bool]:
    """Newton's method at 50 digits from ``u``, where ``f`` is ``value``: the
    last point, its value, and whether the gradient there is negligible
    against the value. It stops where its steps no longer lower ``f``, and
    (``till_level``) where they have gone level (``_LEVEL``)."""
    n, before = len(u), [value]
    for _ in range(max_steps):
        grad = mpmath.matrix(
            [
                mpmath.diff(f, u, tuple(int(i == k) for i in range(n)))
                for k in range(n)
            ]
        )
        if mpmath.norm(grad) <= mpmath.mpf(10) ** -20 * max(1, abs(value)):
            return u, value, True
        hess = mpmath.matrix(n, n)
        for a in range(n):
            for b in range(a, n):
                order = tuple(int(i == a) + int(i == b) for i in range(n))
                hess[a, b] = hess[b, a] = mpmath.diff(f, u, order)
        try:
            # (raises where the Hessian is not positive definite)
            step = mpmath.cholesky_solve(hess, grad)
        except (ZeroDivisionError, ValueError):
            scale = max(abs(hess[k, k]) for k in range(n)) or 1
            step = grad / scale
        t = mpmath.mpf(1)
        while t > mpmath.mpf(10) ** -20:
            trial = [u[k] - t * step[k] for k in range(n)]
            new = f(*trial)
            if new < value:
                u, value = trial, new
                break
            t /= 2
        else:
            break
        before.append(value)
        if (
            till_level
            and len(before) > _LEVEL_STEPS
            and before[-1 - _LEVEL_STEPS] - value < _LEVEL
        ):
            break
    return u, value, False


def _along_a_ridge(
    f: Callable[..., Any], u: list, value: Any, kinds: list[str]
) -> Any:
    """The value that ``f`` tends to along a level ridge that Newton's method
    came to at ``u`` and crept along, or ``None`` where it is not seen to be
    level.

    Where a family's best member at a bound is a limit, some of its
    parameters run off together, along a curve that Newton's straight steps
    follow by a thousandth at a time (a GeneralizedF's ``sigma`` to 0 as
    ``1 / Q`` and ``P`` to infinity as ``Q^2``: #2533). On the logs of the
    parameters that curve is a line, by how each goes as another does. So the
    line is followed, by ``_RIDGE``, and ``f`` made least beside it each time:
    level is where the whole of that way lowers it by no more than
    ``_LEVEL``."""

    def on_logs(at: list) -> list:
        # (a parameter on its own scale by its log where it is past 1)
        return [
            (
                mpmath.sign(v) * (1 + mpmath.log(abs(v)))
                if kind == "identity" and abs(v) > 1
                else v
            )
            for kind, v in zip(kinds, at)
        ]

    def back(at: list) -> list:
        return [
            (
                mpmath.sign(v) * mpmath.exp(abs(v) - 1)
                if kind == "identity" and abs(v) > 1
                else v
            )
            for kind, v in zip(kinds, at)
        ]

    start = on_logs(u)
    here, least, _ = _newton(f, u, value, _LEVEL_STEPS)
    for far in _RIDGE:
        now = on_logs(here)
        way = [b - a for a, b in zip(start, now)]
        fastest = max(abs(w) for w in way)
        if fastest == 0:
            return None
        ahead = back([b + w * far / fastest for b, w in zip(now, way)])
        at = f(*ahead)
        if not mpmath.isfinite(at):
            return None
        there, lower, _ = _newton(f, ahead, at, 3 * _LEVEL_STEPS)
        if abs(lower - least) > _LEVEL:
            return None
        start, here, least = now, there, min(lower, least)
    return least


def check_root(
    neg_ll: Callable[[list], Any] | None,
    theta: npt_like,
    theta_hat: npt_like,
    free: list[int],
    coords: Sequence[Any],
    crit: float,
    resolved: float,
    at_rest: Callable[[int], bool] | None = None,
) -> tuple[bool, float]:
    """Whether a walk's root at ``theta`` stands: ``(kept, deviance)``,
    the deviance at 50 digits (``deviance_at``; ``nan`` where not
    checked). A root that is not far (``is_far``, with its ``at_rest``) is
    kept unchecked. A
    far root of a family with no likelihood at 50 digits (``neg_ll``
    ``None``) is not kept: it lies beyond where the doubles resolve the
    parameters, and nothing shows it is a crossing (the maintainer's
    "only where proven"; the coordinator for the parent, 11 Dec 2026)."""
    if not is_far(theta, theta_hat, at_rest):
        return True, float("nan")
    if neg_ll is None:
        return False, float("nan")
    d = deviance_at(neg_ll, theta, theta_hat, free, coords)
    return bool(np.isfinite(d) and abs(d - crit) <= resolved), d


def parametric_neg_ll(family: Any, data: Any) -> Callable[..., Any] | None:
    """A distribution's negative log-likelihood of ``data`` at 50 digits,
    as a function of its parameters, from the family's own log density,
    survival and failure functions at 50 digits (``_mp_log_df``,
    ``_mp_log_sf``, ``_mp_log_ff``, each ``f(x, *params)`` of mpmath
    numbers); ``None`` for a family without them. Each row is weighted
    by its count (and its likelihood weight): an exact time by its
    density, a right- or left-censored one by its survival or failure
    probability, an interval by the probability between its ends, and a
    truncated row divided by the probability of its window. The family's
    support is taken to start at 0 (a window from 0 holds all of it below
    its upper end). The function takes the parameters and an offset,
    ``shift`` (0 by default), subtracted from every time: a time at or
    below it has no density, so its likelihood is 0."""
    log_df, log_sf, log_ff = (
        getattr(family, name, None) for name in _MP_FUNCTIONS
    )
    if log_df is None or log_sf is None or log_ff is None or data is None:
        return None
    x = np.asarray(data.x, dtype=float)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    c = np.asarray(data.c, dtype=int).reshape(-1)
    n = np.asarray(data.n, dtype=float).reshape(-1)
    w = getattr(data, "likelihood_weights", None)
    if w is not None:
        n = n * np.asarray(w, dtype=float).reshape(-1)
    tl = np.asarray(getattr(data, "tl", np.zeros(c.size)), float).reshape(-1)
    tr = np.asarray(
        getattr(data, "tr", np.full(c.size, np.inf)), float
    ).reshape(-1)
    rows = list(zip(x[:, 0], x[:, 1], c, n, tl, tr))

    def log_between(lo: Any, hi: Any, params: list) -> Any:
        # log P(lo < X <= hi): the support starts at 0 (S = 1, F = 0 at or
        # below it) and S = 0 at infinity. Taken as the difference of the
        # smaller tail, so that it keeps its digits at either end (in the
        # far lower tail S(lo) - S(hi) is 1 - 1 at any working precision)
        if mpmath.isinf(hi) and lo <= 0:
            return mpmath.mpf(0)
        if hi <= 0 or hi <= lo:
            return mpmath.ninf
        if lo <= 0:
            return log_ff(hi, *params)
        if mpmath.isinf(hi):
            return log_sf(lo, *params)
        log_f_hi = log_ff(hi, *params)
        if log_f_hi <= -mpmath.log(2):
            return log_f_hi + mpmath.log(
                -mpmath.expm1(log_ff(lo, *params) - log_f_hi)
            )
        log_s_lo = log_sf(lo, *params)
        return log_s_lo + mpmath.log(
            -mpmath.expm1(log_sf(hi, *params) - log_s_lo)
        )

    def neg_ll(params: list, shift: Any = 0) -> Any:
        total = mpmath.mpf(0)
        shift = mpmath.mpf(shift)
        for xl, xr, ci, ni, tli, tri in rows:
            lo, hi = mpmath.mpf(xl) - shift, mpmath.mpf(xr) - shift
            # the window the row was observed in (all of the support
            # where it was not truncated)
            a = mpmath.mpf(tli) - shift if np.isfinite(tli) else mpmath.ninf
            b = mpmath.mpf(tri) - shift if np.isfinite(tri) else mpmath.inf
            if ci == 0:
                if lo <= 0:
                    return mpmath.inf
                term = log_df(lo, *params)
            elif ci == 1:
                # failed after x, inside the window: P(x < X <= b)
                term = log_between(lo, b, params)
            elif ci == -1:
                # failed by x, inside the window: P(a < X <= x)
                term = log_between(a, lo, params)
            else:
                term = log_between(lo, hi, params)
            # the window, where it cuts the support (from 0 after the
            # shift): a finite left end above it, or a finite right end
            if a > 0 or mpmath.isfinite(b):
                term -= log_between(a, b, params)
            if not mpmath.isfinite(term):
                return mpmath.inf
            total += mpmath.mpf(ni) * term
        return -total

    return neg_ll


#: The family's functions at 50 digits ``parametric_neg_ll`` takes.
_MP_FUNCTIONS = ("_mp_log_df", "_mp_log_sf", "_mp_log_ff")
