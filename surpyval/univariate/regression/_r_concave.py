r"""Shah and Samworth's (2013) r-concave bound on the false selections of
stability selection.

A covariate's selection frequency over ``B`` complementary pairs of halves
is a count over ``2B``, and the frequency with which *both* halves of a
pair select it a count over ``B``. A probability mass function :math:`f` on
:math:`\{0, 1/B, \dots, 1\}` is *r-concave*, for :math:`r < 0`, if
:math:`f^r` is convex where :math:`f > 0`; :math:`r \to 0` is log-concave
and :math:`r \to -\infty` unimodal, so it lies between the two. Shah and
Samworth found the noise covariates' frequencies to be about
:math:`-1/4`-concave and the pairs' :math:`-1/2`-concave, and with those
assumptions bound the chance of a noise covariate selected with
probability at most :math:`\theta = q / p` being stable at the cutoff
:math:`\pi` by (their equation 8)

.. math::
    \min\{ D(\theta^2, 2\pi - 1, B, -\tfrac12),\;
           D(\theta, \pi, 2B, -\tfrac14) \},

:math:`D(\theta, \eta, B, r)` the largest :math:`P(X \ge \eta)` of any
r-concave :math:`X` on :math:`\{0, 1/B, \dots, 1\}` with mean at most
:math:`\theta`. It has no closed form.

**The search for** :math:`D`. The largest is reached by a mass function
:math:`f(i) \propto (1 + u i)^{1/r}` on :math:`i = 0, \dots, k`, on which
:math:`f^r` is a straight line, with what is left at :math:`k + 1`, the
least that makes the mean :math:`\theta` (their appendix; R ``stabs``
searches the same family). For each :math:`k`, :math:`u` runs between the
two values at which there is nothing at :math:`k + 1` and at which it is on
the line too, and the tail is maximised over it. These fall from 0 on, and are
the largest for a tail from beyond twice the mean; nearer the mean a mass
function that rises first can have a larger tail (one with all but a little
at the tail's start), and :math:`D` is taken as 1 there. The tests compare the
result with a search over every convex :math:`f^r`.
"""

from __future__ import annotations

import functools

import numpy as np
from scipy.optimize import brentq, minimize_scalar

#: Points of the first look at each piece of the search.
_LOOK = 25


@functools.lru_cache(maxsize=4096)
def largest_tail(theta: float, t: int, B: int, r: float) -> float:
    r"""``D``: the largest :math:`P(X \ge t / B)` over the r-concave mass
    functions on :math:`\{0, 1/B, \dots, 1\}` with mean at most ``theta``
    (``r < 0``). 1, which bounds any probability, for ``t / B`` up to
    twice ``theta``, where the largest is not one of those searched.

    Examples
    --------
    >>> from surpyval.univariate.regression._r_concave import largest_tail
    >>> round(largest_tail(0.05, 38, 50, -0.5), 6)
    0.006131
    """
    mean = theta * B
    if t <= np.ceil(round(2 * mean, 9)) or 2 * mean >= B:
        return 1.0
    power = 1.0 / r
    i = np.arange(B + 1.0)

    def line(u: float, k: int) -> np.ndarray:
        return (1.0 + u * i[: k + 1]) ** power

    def excess(u: float, k: int) -> float:
        f = line(u, k)
        return float(i[: k + 1] @ f / f.sum()) - mean

    def slope(k: int) -> float:
        """The ``u`` at which the line on ``0..k`` has the mean."""
        if k <= 2 * mean:
            return 0.0
        top = 1.0
        while excess(top, k) > 0:
            top *= 4.0
        return float(brentq(excess, 0.0, top, args=(k,), rtol=1e-14))

    def tail(u: float, k: int) -> float:
        f = line(u, k)
        rest = float(mean * f.sum() - i[: k + 1] @ f) / (k + 1 - mean)
        above = float(f[t:].sum()) + (rest if k + 1 >= t else 0.0)
        return above / (float(f.sum()) + rest)

    best = 0.0
    high = slope(int(2 * mean))
    for k in range(int(2 * mean), B):
        low, high = high, slope(k + 1)
        if k + 1 < t:
            continue  # nothing of it reaches t
        look = np.linspace(low, high, _LOOK)
        values = [tail(u, k) for u in look]
        j = int(np.argmax(values))
        near = minimize_scalar(
            lambda u, k=k: -tail(u, k),
            bounds=(look[max(j - 1, 0)], look[min(j + 1, _LOOK - 1)]),
            method="bounded",
            options={"xatol": 1e-12 * max(high, 1.0)},
        )
        best = max(best, values[j], -float(near.fun))
    return min(best, 1.0)


def r_concave_pfer(q: float, p: int, cutoff: float, B: int) -> float:
    """The r-concave bound on the expected number of false selections of a
    stable set at ``cutoff``, each of ``B`` complementary pairs' halves
    selecting at most ``q`` of ``p`` covariates (R ``stabs``'
    ``assumption = "r-concave"``), or Meinshausen and Bühlmann's, which
    assumes nothing, where that is smaller (a cutoff near 1/2 and a ``q``
    of 0.4 ``p`` or more, where neither tail can be bounded by the
    search)."""
    theta = q / p
    # The least count over 2B at or above the cutoff; both halves of a
    # pair select it in at least that count less B of the B pairs
    count = int(np.ceil(round(2 * B * cutoff, 9)))
    return p * min(
        largest_tail(theta**2, count - B, B, -0.5),
        largest_tail(theta, count, 2 * B, -0.25),
        theta**2 / (2.0 * cutoff - 1.0),
    )
