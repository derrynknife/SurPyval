r"""Firth's penalised likelihood for a regression on trials.

Where the covariates separate the rows with failures from those without, the
binomial likelihood of :mod:`~surpyval.univariate.binomial_regression` keeps
increasing as a coefficient runs off, and has no maximum. Firth's (1993)
penalty adds half the log determinant of the Fisher information, the log of
Jeffreys' prior,

.. math::
    \ell^*(\beta) = \ell(\beta) + \tfrac{1}{2} \log |X' W X|, \qquad
    W_i = m_i \frac{p'(\eta_i)^2}{p_i (1 - p_i)},

which falls to minus infinity as any coefficient runs off, so that the
maximum of :math:`\ell^*` is finite whatever the failures, for each of the
links here and any design of full rank (Kosmidis and Firth 2021). Its score is

.. math::
    \sum_i \Big( s_i + \tfrac{1}{2} h_i \frac{d \log W_i}{d \eta_i} \Big) x_i
    = 0,

:math:`s_i` the row's own score in :math:`\eta_i` and :math:`h_i` the
diagonal of the hat matrix :math:`W^{1/2} X (X'WX)^{-1} X' W^{1/2}`. Under
the logit link the term is :math:`h_i (1/2 - p_i)`: Heinze and Schemper's
(2002) modified score, R's ``logistf``. There it also removes the first-order
bias of the maximum-likelihood estimate; under the other links Firth's
bias-removing adjustment is a different one, and the penalty is Jeffreys'
prior alone: it keeps the estimates finite and shrinks them a little.

The penalised likelihood need not be concave, and can have several maxima,
some far out along the way that the covariates separate the failures. The
highest is searched for from several starts, and is not proven to be it: a
higher one can exist. A direct search from 0 (Nelder and Mead's) found none
on 4,500 samples drawn from models of up to 4 covariates, a fifth of them
with no maximum-likelihood fit, nor on 3,749 contrived ones, many of which no
such model fits.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.trial_newton import (
    climb,
    mills,
    trial_curvature,
    trial_score,
)
from surpyval.univariate.trials_maximum import PROVEN_WITHIN

__all__: list[str] = []

#: The search stops where the squared Newton decrement is below this.
_DECREMENT = 1e-20
#: The parts of half a count a coefficient that the starts add to the rows.
_SHARES = (1.0, 1e-2, 1e-4, 1e-6)
#: How far along each axis, in standard errors, a higher maximum is looked
#: for (by a fit, and at each point of a profile, which starts from the last
#: one's), and the most times that it is looked for from a new one.
_AXIS_STEPS = (-3.0, 3.0, -6.0, 6.0, -12.0, 12.0)
_PROFILE_STEPS = (-3.0, 3.0)
_AXIS_ROUNDS = 5


def log_weight_slopes(
    link: str, eta: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The first two derivatives, in the linear predictor ``eta``, of the
    log of a trial's Fisher information about it."""
    from scipy import special

    if link == "logit":
        # w = p (1 - p)
        p, q = special.expit(eta), special.expit(-eta)
        return q - p, -2.0 * p * q
    if link == "probit":
        # w = phi(eta)^2 / (Phi(eta) Phi(-eta))
        up, down = mills(eta), mills(-eta)
        return (
            -2.0 * eta - up + down,
            -2.0 + up * (eta + up) + down * (down - eta),
        )
    # cloglog, s = exp(eta): w = s^2 e^-s / (1 - e^-s)
    s = np.exp(np.clip(eta, -700.0, 700.0))
    with np.errstate(over="ignore"):
        small = s < 1e-8
        r = np.where(small, 1.0 - s / 2.0, s / np.expm1(s))
    # (r is the slope of log(1 - e^-s) in eta)
    return 2.0 - s - r, -s - r * (1.0 - s - r)


class FirthTrials(NamedTuple):
    """The penalised log-likelihood of ``y`` failures in ``m`` trials, row by
    row, under ``link``, with the design matrix ``X`` of full rank."""

    y: npt.NDArray
    m: npt.NDArray
    X: npt.NDArray
    link: str

    def information(self, b: npt.NDArray) -> npt.NDArray:
        """The Fisher information of the coefficients at ``b``."""
        return self._information(self._weights(self.X @ b))

    def _weights(self, eta: npt.NDArray) -> npt.NDArray:
        from surpyval.univariate.binomial_regression import link_pieces

        return self.m * link_pieces(self.link, eta)[3]

    def _information(self, W: npt.NDArray) -> npt.NDArray:
        return self.X.T @ (W[:, None] * self.X)

    def value(self, b: npt.NDArray) -> float:
        """The penalised log-likelihood at ``b``, without the binomial
        constant; ``-inf`` where the information is singular."""
        from surpyval.univariate.binomial_regression import _log_likelihood

        eta = self.X @ b
        sign, logdet = np.linalg.slogdet(self._information(self._weights(eta)))
        if not (sign > 0 and np.isfinite(logdet)):
            return -np.inf
        top = _log_likelihood(self.y, self.m, self.link, eta)
        return float(top + 0.5 * logdet)

    def slopes(
        self, b: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """The gradient of :meth:`value`, minus its second derivative, and
        the Fisher information, at ``b``."""
        X = self.X
        eta = X @ b
        W = self._weights(eta)
        info = self._information(W)
        try:
            inverse = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            # (so far out that every row's information is 0)
            inverse = np.full_like(info, np.nan)
        d1, d2 = log_weight_slopes(self.link, eta)
        h = W * np.einsum("ij,jk,ik->i", X, inverse, X)
        gradient = X.T @ (
            trial_score(self.y, self.m, self.link, eta) + 0.5 * h * d1
        )
        # half the second derivative of log|X'WX|: the trace of the second
        # derivatives' part, less that of the first derivatives' product
        third = np.einsum("i,ia,ib,ir->rab", W * d1, X, X, X, optimize=True)
        first = inverse @ third
        product = np.einsum("rab,sba->rs", first, first)
        curve = X.T @ ((h * (d2 + d1**2))[:, None] * X) - product
        V = trial_curvature(self.y, self.m, self.link, eta)
        minus = X.T @ (V[:, None] * X) - 0.5 * curve
        return gradient, 0.5 * (minus + minus.T), info

    def evened(
        self,
        at: npt.NDArray | None = None,
        along: npt.NDArray | None = None,
    ) -> list[npt.NDArray]:
        """Starts for :meth:`maximise`: the maxima of the likelihood, without
        the penalty, of the rows with a little added to their failures and to
        their survivals, which is concave with a finite maximum whatever the
        failures. First half a count a coefficient, shared evenly (what the
        penalty is worth under the logit link, in the shares ``h_i / 2``),
        then less and less of it (:data:`_SHARES`): where the covariates
        separate the failures these go out along the way that the likelihood
        rises, on which the maximum of the penalised one can be far."""
        from surpyval.univariate.binomial_regression import fit_glm

        n, k = self.X.shape
        X = self.X if along is None else self.X @ along
        offset = None if at is None else self.X @ at
        starts: list[npt.NDArray] = []
        for part in _SHARES:
            share = part * k / n
            b = fit_glm(
                self.y + share / 2.0,
                self.m + share,
                X,
                self.link,
                offset,
                start=starts[-1] if starts else None,
            )[0]
            if not np.all(np.isfinite(b)):
                break
            starts.append(b)
        return starts or [np.zeros(X.shape[1])]

    def maximise(
        self,
        start: npt.NDArray,
        at: npt.NDArray | None = None,
        along: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, float, bool]:
        """The maximum over ``u`` of the value at ``at + along @ u`` (at
        ``u`` itself by default) from ``u = start``: ``(u, value,
        converged)``. Newton's steps, by the Fisher information where the
        second derivative does not lead uphill."""
        k = self.X.shape[1]
        base = np.zeros(k) if at is None else at
        N = np.eye(k) if along is None else along
        if N.shape[1] == 0:
            return np.zeros(0), self.value(base), True

        def slopes(u: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
            gradient, minus, info = self.slopes(base + N @ u)
            down = N.T @ minus @ N
            if not _positive(down):
                down = N.T @ info @ N
            return N.T @ gradient, down

        return climb(
            lambda u: self.value(base + N @ u),
            slopes,
            lambda step: float(np.max(np.abs(self.X @ (N @ step)))),
            np.asarray(start, dtype=float),
            _DECREMENT,
        )

    def is_maximum(self, b: npt.NDArray) -> bool:
        """Whether ``b`` is a maximum: its next Newton step promises no more of
        a rise than :data:`~surpyval.univariate.trials_maximum.PROVEN_WITHIN`,
        as for a maximum-likelihood fit, and every direction from it leads
        down."""
        with np.errstate(all="ignore"):
            gradient, minus, _ = self.slopes(b)
            if not _positive(minus):
                return False
            rise = 0.5 * float(gradient @ np.linalg.solve(minus, gradient))
            return bool(rise <= PROVEN_WITHIN)

    def highest(
        self,
        starts: "tuple[npt.NDArray, ...]",
        at: npt.NDArray | None = None,
        along: npt.NDArray | None = None,
        steps: tuple[float, ...] = _AXIS_STEPS,
    ) -> tuple[npt.NDArray, float, bool]:
        """:meth:`maximise`, the highest of its answers from ``starts``, and
        from both ways along each principal axis of the information there,
        ``steps`` standard errors out; again from the new one
        where that is higher."""
        N = np.eye(self.X.shape[1]) if along is None else along

        def rank(found: tuple) -> tuple:
            return bool(found[2]), found[1]

        best = max((self.maximise(u, at, along) for u in starts), key=rank)
        for _ in range(_AXIS_ROUNDS):
            u, top, converged = best
            base = 0.0 if at is None else at
            info = N.T @ self.information(base + N @ u) @ N
            if not (u.size and _positive(info)):
                break
            size, axes = np.linalg.eigh(info)
            if not size[0] > 0:
                # (singular but for its rounding: there are no such axes)
                break
            out = axes / np.sqrt(size)
            found = max(
                (
                    self.maximise(u + step * out[:, j], at, along)
                    for j in range(u.size)
                    for step in steps
                ),
                key=rank,
            )
            if converged and not (
                found[2] and found[1] > top + 1e-9 * max(1.0, abs(top))
            ):
                break
            best = max(best, found, key=rank)
        return best

    def fit(
        self, *starts: npt.NDArray, wide: bool = True
    ) -> tuple[npt.NDArray, bool]:
        """The highest maximum found from :meth:`evened` and ``starts``, and
        whether the search for it converged. ``wide`` looks for others
        beside it too (:meth:`highest`)."""
        every = (*self.evened(), *starts)
        if wide:
            b, _, converged = self.highest(every)
        else:
            b, _, converged = max(
                (self.maximise(b) for b in every),
                key=lambda found: (bool(found[2]), found[1]),
            )
        return b, converged

    def held(
        self, at: npt.NDArray, along: npt.NDArray, start: npt.NDArray
    ) -> tuple[npt.NDArray, float]:
        """The highest value found over ``at + along @ u``, with its ``u``: a
        point of the profile."""
        u, top, _ = self.highest(
            (start, *self.evened(at, along)), at, along, _PROFILE_STEPS
        )
        return u, top


def _positive(matrix: npt.NDArray) -> bool:
    """Whether a symmetric ``matrix`` is positive definite."""
    if not np.all(np.isfinite(matrix)):
        return False
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return False
    return True
