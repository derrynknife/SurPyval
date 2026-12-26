r"""One lemma of the GeneralizedGamma and the Gamma: their log-likelihood is a
known function of the shape plus a jointly concave one, on rows of every kind.

On the log age ``y`` write a GeneralizedGamma with ``Q > 0`` as ``u = rho y -
a``, ``u = k log(G / k)``, ``G`` a Gamma(``k``) variable and ``k = 1 / Q^2``.

**Lemma.** For ``N`` units (counts and weights included), the log-likelihood
less ``N c(k)``, ``c(k) = k log k - k - log Gamma(k + 1)``, is jointly concave
in ``(k, rho, a)``.

*Proof.* The log density of ``u`` is ``c(k) + u - k (e^{u/k} - 1)``, and ``k
(e^{u/k} - 1)`` is the perspective of a convex function, so jointly convex in
``(k, u)``. A failure at ``y`` adds ``log rho``, ``c(k)`` and the rest at ``u =
rho y - a``, linear in the three. Another row adds ``c(k)`` and the log of the
integral over ``u`` of a log-concave function of ``(k, u)`` on the convex set
``rho s - a <= u <= rho e - a``, which is log-concave in what is left
[Prekopa1973]_. ∎ ``c`` is convex: ``c'' = 1/k - psi'(k + 1) > 0``.

**The Gamma** of shape ``k`` and rate ``L`` is the slice ``rho = k``, ``a = -k
log(L / k)``: there ``G = k e^{u/k}`` is ``L x``. A slice of a concave function
along a linear set is concave. So with ``v = k log(L / k)`` the log-likelihood
is ``N c(k) + N_e log k`` plus a jointly concave function of ``(k, v)``,
``N_e``
the failures at known ages (their ``log rho``): each of them has the known part
``h(k) = c(k) + log k``, each other row ``c(k)``.

*The count rule.* With ``N_e`` at least the number of the other rows, the
whole is jointly concave: ``h`` is concave and ``h'' + c'' = 2/k + 1/k^2 - 2
psi'(k)``, below 0 as ``psi'(k) > 1/k + 1/(2 k^2)``.

*Not for the GeneralizedGamma.* There ``log rho`` is no function of ``k``, and
no count makes the profile over ``rho`` and ``a`` concave in ``k``: at ``k``
without bound it tends to the Normal's log-likelihood, a finite number, and a
concave function that has a highest point falls without end past it. So where
the best ``Q`` is above 0 it is not concave, with failures alone too."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._generalized_gamma_maximum import _h


def known(k: npt.ArrayLike) -> npt.NDArray:
    """``c(k) = k log k - k - log Gamma(k + 1)``, a unit: it falls from 0 at
    ``k = 0`` and is convex."""
    k = np.asarray(k, dtype=float)
    return _h(k) - np.log(k)
