r"""Newton's method for a regression on trials whose search by Fisher scoring
has not converged.

Fisher scoring steps by the *expected* information. Under the logit link
that is minus the second derivative of the log-likelihood; under the
complementary log-log and probit links it is not, and where one row with many
trials is far from its fitted chance the two can differ so much that the
steps go to and fro, or shrink too slowly. Minus the second derivative itself
(the *observed* information) is not negative under any of the links, the
log-likelihood being concave, and Newton's steps by it, halved where one does
not raise the likelihood, reach the maximum wherever there is one.

It is used where the scoring has failed alone, so that a fit that converged
keeps its digits.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_lstsq

__all__: list[str] = []

#: The most steps taken.
_STEPS = 200
#: The most that a step moves a row's linear predictor. (Far out the second
#: derivative of a failure's log chance is all but 0, and a whole step would
#: go out of all measure.)
_FAR = 3.0


def failed_cloglog(eta: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    r"""The first two derivatives, the second with its sign turned, of
    ``log(1 - exp(-s))``, a failure's log chance under the complementary
    log-log link, in ``eta = log s``: :math:`\phi = s / (e^s - 1)` and
    :math:`\phi A`, :math:`A = s + \phi - 1`."""
    s = np.exp(np.clip(eta, -700.0, 700.0))
    small = s < 1e-4
    with np.errstate(over="ignore"):
        phi = np.where(small, 1.0 - s / 2.0, s / np.expm1(s))
    # (s + phi - 1 loses its digits where s is small)
    A = np.where(small, s / 2.0 + s**2 / 12.0, s + phi - 1.0)
    return phi, phi * A


def mills(eta: npt.NDArray) -> npt.NDArray:
    """The Normal density over its distribution function at ``eta``."""
    from scipy import special

    log_phi = -0.5 * eta**2 - 0.5 * np.log(2.0 * np.pi)
    return np.exp(log_phi - special.log_ndtr(eta))


def trial_score(
    y: npt.NDArray, m: npt.NDArray, link: str, eta: npt.NDArray
) -> npt.NDArray:
    """The derivative, in ``eta``, of the log-likelihood of ``y`` failures
    in ``m`` trials, row by row: the failures' and the survivals' each on
    their own, so that a row of 100,000 failures in as many trials keeps
    its digits, where ``y - m p`` has lost them."""
    from scipy import special

    if link == "logit":
        return y * special.expit(-eta) - (m - y) * special.expit(eta)
    if link == "cloglog":
        s = np.exp(np.clip(eta, -700.0, 700.0))
        return y * failed_cloglog(eta)[0] - (m - y) * s
    return y * mills(eta) - (m - y) * mills(-eta)


def trial_curvature(
    y: npt.NDArray, m: npt.NDArray, link: str, eta: npt.NDArray
) -> npt.NDArray:
    """Minus the second derivative, in ``eta``, of the log-likelihood of
    ``y`` failures in ``m`` trials, row by row."""
    from scipy import special

    if link == "logit":
        return m * special.expit(eta) * special.expit(-eta)
    if link == "cloglog":
        s = np.exp(np.clip(eta, -700.0, 700.0))
        return y * failed_cloglog(eta)[1] + (m - y) * s
    up, down = mills(eta), mills(-eta)
    return y * up * (up + eta) + (m - y) * down * (down - eta)


def climb(
    value: Callable[[npt.NDArray], float],
    slopes: Callable[[npt.NDArray], tuple[npt.NDArray, npt.NDArray]],
    moves: Callable[[npt.NDArray], float],
    b: npt.NDArray,
    decrement: float,
) -> tuple[npt.NDArray, float, bool]:
    """The maximum of the concave function ``value`` from ``b``, by
    Newton's method: ``slopes`` gives its gradient and minus its second
    derivative, and ``moves(step)`` the most that a step moves a row's linear
    predictor. Returns ``(b, value, converged)``, converged where the
    squared Newton decrement is below ``decrement``.

    A step is halved until the function rises by a tenth of what its slope
    promises, to within its rounding. Once a whole step promises less than
    1e-9, whole steps are taken, which square the error left, until one
    promises no less than the last: the slope has its own rounding. (The
    function's can be more than its size says, where large terms cancel.)

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.trial_newton import climb
    >>> b, top, converged = climb(
    ...     lambda b: float(b[0] - np.exp(b[0])),
    ...     lambda b: (1 - np.exp(b), np.exp(b)[None]),
    ...     lambda step: float(np.max(np.abs(step))),
    ...     np.array([3.0]),
    ...     1e-20,
    ... )
    >>> converged, bool(abs(b[0]) < 1e-12), round(top, 6)
    (True, True, -1.0)
    """
    with np.errstate(all="ignore"):
        now, last = value(b), np.inf
        for _ in range(_STEPS):
            score, info = slopes(b)
            if not (np.all(np.isfinite(score)) and np.all(np.isfinite(info))):
                return b, now, False
            try:
                step = np.linalg.solve(info, score)
            except np.linalg.LinAlgError:
                step = finite_lstsq(info, score, rcond=None)[0]
            rise = float(score @ step)
            if not (np.isfinite(rise) and rise >= 0):
                return b, now, False
            if rise < decrement:
                b = b + step
                return b, value(b), True
            hidden = 64.0 * np.finfo(float).eps * max(1.0, abs(now))
            if rise < 1e-9:
                if rise >= last:
                    return b, now, True
                b, last = b + step, rise
                now = value(b)
                continue
            t = min(1.0, _FAR / moves(step))
            while t > 1e-12:
                there = value(b + t * step)
                if there >= now + 0.1 * t * rise - hidden:
                    break
                t *= 0.5
            else:
                return b, now, False
            b, now = b + t * step, there
    return b, now, False
