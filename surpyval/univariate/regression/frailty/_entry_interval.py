"""The marginal likelihood of a parametric shared-frailty model whose rows
have delayed entry (``tl``) or are left- or interval-censored.

The groups are independent, and a group's rows are too, given its frailty
``u``. With ``H_i(t) = exp(beta'Z_i) H0(t)``, a row contributes ``u h_i(x)
exp(-u H_i(x))`` for an event at ``x``, ``exp(-u H_i(x))`` for right
censoring at ``x``, and ``exp(-u H_i(l)) - exp(-u H_i(r))`` for an event
known to lie in ``(l, r]``; a left-censored row is the interval from its
entry (or 0) to ``x``. The group's contribution is the mean of the product
over the frailty.

Delayed entry divides it by the group's probability of having been
observed. Every row of the group was still at risk at its own ``tl``, which
has the probability ``exp(-u A)`` given ``u``, with ``A = sum_i H_i(tl_i)``;
over the frailty that is its Laplace transform at ``A``, and

.. math::
    \\ell_g = \\log E\\big[\\textstyle\\prod_i L_i(u)\\big]
        - \\log E\\big[e^{-uA}\\big].

This is the likelihood of groups that are seen because all their rows were
alive at entry, whose frailties are therefore lower than the population's.
Taking only the time at risk, ``H_i(x) - H_i(tl_i)``, with the population's
frailty distribution (the counting-process form of a Cox model's risk set)
leaves that selection out: it credits the low hazard of those groups to the
baseline. Which is right depends on how the rows were sampled, which the
data cannot say; :meth:`FrailtyFitter.fit` states the assumption.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt

from ._interval_integral import DENSITY_FAMILIES, interval_log_integral


def check_interval_family(family: str) -> None:
    """Refuse left- and interval-censored rows for a frailty family whose
    integral over them cannot be computed."""
    if family not in DENSITY_FAMILIES:
        raise ValueError(
            "family={!r} takes exact and right-censored rows (with or "
            "without delayed entry 'tl'), not left- or interval-censored "
            "ones (c = -1 or 2): their likelihood is an integral over the "
            "frailty's density, which this family does not have in closed "
            "form. Use family='gamma', 'lognormal' or "
            "'inverse_gaussian'.".format(family)
        )


@dataclass
class EntryIntervalRows:
    """The rows of a fit with delayed entry, or with left- or
    interval-censored rows, laid out for its likelihood.

    ``x`` is ``N x 2``, the ends of each row's interval (the time twice for
    any other row); ``tl`` each row's entry, ``-inf`` for none; ``inv`` its
    group; ``support`` the baseline's. The rest is derived: each row's
    cumulative hazards are only evaluated at times inside the support,
    where they (and their derivatives) are finite; below it they are 0.
    """

    x: npt.NDArray
    c: npt.NDArray
    w: npt.NDArray
    tl: npt.NDArray
    inv: npt.NDArray
    support: tuple

    def __post_init__(self) -> None:
        low, high = self.support
        n_groups = int(self.inv.max()) + 1
        self.n_groups = n_groups
        self.event = np.flatnonzero(self.c == 0)
        self.D = np.bincount(
            self.inv, weights=self.w * (self.c == 0), minlength=n_groups
        )
        # A left-censored row's event is after its entry
        lower = np.where(self.c == -1, self.tl, self.x[:, 0])
        self.lower = np.flatnonzero((lower > low) & np.isfinite(lower))
        self.lower_x = lower[self.lower]
        self.entry = np.flatnonzero((self.tl > low) & np.isfinite(self.tl))
        self.entry_x = self.tl[self.entry]
        self.entered = np.unique(self.inv[self.entry])
        # An interval that reaches the end of the support is right
        # censoring at its lower end
        interval = np.isin(self.c, (-1, 2)) & (self.x[:, 1] < high)
        rows = np.flatnonzero(interval)
        self.interval = rows[np.argsort(self.inv[rows], kind="stable")]
        self.upper_x = self.x[self.interval, 1]
        self.with_interval, self.starts = np.unique(
            self.inv[self.interval], return_index=True
        )
        self.without = np.setdiff1d(np.arange(n_groups), self.with_interval)

    def cumulative(
        self, dist: Any, params: Any, eta: Any, ops: Any
    ) -> tuple[Any, Any, Any]:
        """``(H, A, d)``: each group's cumulative hazard to its rows' times
        (to the lower ends of its intervals) and to their entries, and the
        cumulative hazard within each interval (``self.interval``'s
        order)."""
        rows, n = self.lower, self.n_groups
        below = eta[rows] * dist.Hf(self.lower_x, *params)
        H = ops.group_sum(self.w[rows] * below, self.inv[rows], n)
        A = np.zeros(n)
        if self.entry.size:
            at = self.entry
            entered = eta[at] * dist.Hf(self.entry_x, *params)
            A = ops.group_sum(self.w[at] * entered, self.inv[at], n)
        d = np.zeros(0)
        if self.interval.size:
            # (each row's own lower end, 0 where it has none)
            start = ops.group_sum(below, rows, self.c.size)
            at = self.interval
            d = eta[at] * dist.Hf(self.upper_x, *params) - start[at]
        return H, A, d

    def log_integral(
        self, D: npt.NDArray, H: Any, d: Any, theta: Any, term: Any, fam: str
    ) -> list[Any]:
        """The log of the mean over the frailty of each group's terms,
        ``D`` powers of ``u`` among them: one array for the groups without
        intervals (``self.without``), whose closed form is ``term(D,
        H)``, then one for those with (``self.with_interval``)."""
        quiet, busy = self.without, self.with_interval
        parts = []
        if quiet.size:
            parts.append(term(D[quiet], H[quiet]))
        if busy.size:
            parts.append(
                interval_log_integral(
                    D[busy],
                    H[busy],
                    d,
                    self.w[self.interval],
                    self.starts,
                    theta,
                    fam,
                )
            )
        return parts

    def neg_ll(
        self,
        dist: Any,
        params: Any,
        eta: Any,
        theta: Any,
        family: str,
        term: Any,
        ops: Any,
    ) -> Any:
        """The marginal negative log-likelihood. ``term(D, H)`` is the
        family's log-integral of a group without intervals."""
        ev = self.event
        ll = 0.0
        if ev.size:
            h0 = dist.hf(self.x[ev, 0], *params)
            ll = anp.sum(self.w[ev] * (anp.log(h0) + anp.log(eta[ev])))
        H, A, d = self.cumulative(dist, params, eta, ops)
        for part in self.log_integral(self.D, H, d, theta, term, family):
            ll = ll + anp.sum(part)
        if self.entered.size:
            none = np.zeros(self.entered.size)
            ll = ll - anp.sum(term(none, A[self.entered]))
        return -ll

    def posterior_mean(
        self,
        dist: Any,
        params: Any,
        eta: npt.NDArray,
        theta: float,
        family: str,
        term: Any,
        ops: Any,
    ) -> npt.NDArray:
        """Each group's mean frailty given its rows, ``E[u prod_i L_i(u)] /
        E[prod_i L_i(u)]``. Its entries are part of those rows' data, so
        the division by the probability of entry cancels."""
        H, _, d = self.cumulative(dist, params, eta, ops)
        ends = [
            np.concatenate(
                self.log_integral(D, H, d, theta, term, family) or [[]]
            )
            for D in (self.D + 1.0, self.D)
        ]
        out = np.empty(self.n_groups)
        out[np.r_[self.without, self.with_interval]] = np.exp(
            ends[0] - ends[1]
        )
        return out
