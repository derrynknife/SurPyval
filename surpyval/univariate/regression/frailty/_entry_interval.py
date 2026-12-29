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

That is ``entry_selects="groups"``. With ``entry_selects="units"`` the
groups are in the data whatever became of their units, so their frailties
are the population's, and each row is a unit picked among those alive at
its own ``tl``, whose probability given ``u`` is divided by its own
survival to entry:

.. math::
    \\ell_g = \\log E\\big[\\textstyle\\prod_i L_i(u) e^{u H_i(tl_i)}\\big],

which counts only the time at risk, ``H_i(x) - H_i(tl_i)``, as a Cox
model's risk sets do.

Which is right depends on how the rows were sampled, which the data cannot
say, and the wrong one is far out (the baseline's scale by a third or
more in simulation); :meth:`FrailtyFitter.fit` states both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad
from autograd.tracer import getval
from scipy.optimize import minimize

import surpyval.utils.boxed_numpy as anp
from surpyval.utils.aliases import own_name
from surpyval.utils.no_maximum import warn_no_maximum

from ..proportional_hazards.proportional_hazards_fitter import log_baseline
from ._interval_integral import DENSITY_FAMILIES, interval_log_integral

#: The cumulative hazard at entry of a group's units, on average and for a
#: frailty of 1, past which a fit is asked whether it ran off. (Few would
#: have lived to it but in a group of a small frailty.)
ASKED_PAST = 10.0
#: How many times larger the hazards are where that is asked (its log)
_FAR = float(np.log(1e6))
#: How much lower the likelihood may be there and still be as high
_AS_HIGH = 1e-6
#: The hazard at entry of a unit past which a search has run off, where the
#: larger ones to ask at are of a scale that no float holds: a frailty of a
#: finite variance leaves no group alive there
_PAST_ALL = 1e100
#: The logs of the smallest and largest normal floats
_FLOATS = (
    float(np.log(np.finfo(float).tiny)),
    float(np.log(np.finfo(float).max)),
)
#: The parameter that takes the hazards of a baseline without end, whatever
#: the others are, and by how much its log moves for ``_FAR``: the rate or the
#: scale, or how steep the law of the log age is. (Of a Weibull's scale, for
#: a shape of 1.)
_TO_THE_END = {
    "Exponential": (0, 1.0),
    "Weibull": (0, -1.0),
    "Rayleigh": (0, -0.5),
    "ExpoWeibull": (0, -1.0),
    "Gompertz": (1, 1.0),
    "Gamma": (1, 1.0),
    "LogNormal": (1, -0.5),
    "LogLogistic": (1, 1.0),
}


def log_multiplier(eta: Any, line: Any, xp: Any) -> Any:
    """``log(eta)`` of ``eta = exp(line)``: ``line`` itself below the
    smallest normal float, where ``eta`` has few digits left or is 0. ``xp``
    is numpy or autograd's."""
    lost = np.asarray(eta < np.finfo(float).tiny)
    if not lost.any():
        return xp.log(eta)
    return xp.where(lost, line, xp.log(xp.where(lost, 1.0, eta)))


def log_hazard(dist: Any, x: npt.NDArray, params: Any, xp: Any) -> Any:
    """The log of the hazard of the law ``dist`` at the ages ``x``. ``xp`` is
    numpy or autograd's.

    A hazard can pass the largest float where it is finite, on the way to it:
    a Weibull's is ``shape / scale`` times a power of ``x / scale``, and the
    first is past it at a scale of 1e-311, where the hazard was 7e7. Taken as
    it came out, the likelihood was infinite, and the search ended there. The
    log is then found from the logs, where the law has them
    (``log_baseline``); where not it is nan, no value, so that no search ends
    there. An infinite hazard at the first age the law allows
    (a Weibull's of a shape below 1 at the age 0) is what it is, and stays.
    """
    h = dist.hf(x, *params)
    lost = np.isposinf(np.asarray(getval(h), dtype=float)) & (
        np.asarray(x) > dist.support[0]
    )
    if not lost.any():
        return xp.log(h)
    rest = ~lost
    # (the others from a call of their own: the slopes of an infinite hazard
    # would be nan in theirs)
    of_rest = xp.log(dist.hf(x[rest], *params)) if rest.any() else np.zeros(1)
    logs = log_baseline(dist, params, True)
    of_lost = np.full(1, np.nan) if logs is None else logs(x[lost])
    at = np.where(lost, np.cumsum(lost), np.cumsum(rest)) - 1
    at = np.maximum(at, 0)
    return xp.where(
        lost,
        of_lost[np.minimum(at, len(of_lost) - 1)],
        of_rest[np.minimum(at, len(of_rest) - 1)],
    )


#: What survival to entry selected (``fit``'s ``entry_selects``), and how a
#: model says so.
ENTRY_SELECTS = {
    "groups": "groups kept because all their units survived to entry",
    "units": "units picked among survivors, groups whatever became of them",
}


def check_entry_selects(entry_selects: Any, tl: Any) -> "str | None":
    """``fit``'s ``entry_selects``, checked: the default ``"groups"`` with
    ``tl``, and ``None`` without."""
    if entry_selects is None:
        return None if tl is None else "groups"
    if not isinstance(entry_selects, str) or (
        entry_selects not in ENTRY_SELECTS
    ):
        raise ValueError(
            "entry_selects must be 'groups' (the groups are in the data "
            "because all their units survived to entry) or 'units' (the "
            "groups are in the data whatever became of their units, each "
            f"row a unit picked among those alive); got {entry_selects!r}."
        )
    if tl is None:
        raise ValueError(
            "entry_selects says how rows with delayed entry were sampled, "
            "and there is no 'tl': give tl (tl_col in fit_from_df), or "
            "leave entry_selects out."
        )
    return entry_selects


def ran_off(
    neg_ll: Any,
    u: npt.NDArray,
    baselines: "list[tuple[Any, int]]",
    at_entry: npt.NDArray,
    units: npt.NDArray,
) -> bool:
    """Whether a search that ended at ``u`` was on its way to hazards without
    end (#2362): the likelihood is as high with the hazards far larger.

    With ``entry_selects="groups"`` a group's likelihood is divided by its
    chance of living to its entries. Where every group entered late it then
    tends to a limit, not to 0, as the hazards grow, the groups being those
    of ever smaller frailties, and it can rise all the way.

    ``neg_ll`` is the negative log-likelihood that was searched, a positive
    parameter by its log and that of the frailty last; ``baselines`` each
    distribution and where its parameters start in ``u``; ``at_entry`` each
    group's cumulative hazard at its units' entries, for a frailty of 1, and
    ``units`` how many of its units entered late. It is asked only where every
    group's is large, and of the baselines in ``_TO_THE_END``. Far out the
    other parameters of the baselines and the frailty's are searched again;
    the coefficients stay, so that it is at least as high as found."""
    with np.errstate(all="ignore"):
        if np.any(units == 0) or np.any(at_entry <= ASKED_PAST * units):
            return False
    if any(own_name(dist) not in _TO_THE_END for dist, _ in baselines):
        return False
    far = np.array(u, dtype=float)
    free = [far.size - 1]
    for dist, first in baselines:
        k, way = _TO_THE_END[own_name(dist)]
        if own_name(dist) in ("Weibull", "ExpoWeibull"):
            way /= min(float(np.exp(far[first + 1])), 1.0)
        far[first + k] += way * _FAR
        if not _FLOATS[0] < far[first + k] < _FLOATS[1]:
            return bool(np.all(at_entry > _PAST_ALL * units))
        size = len(dist.bounds)
        free += [first + i for i in range(size) if i != k]

    def lower(v: Any) -> Any:
        at = [far[i] for i in range(far.size)]
        for i, value in zip(free, v):
            at[i] = value
        return neg_ll(anp.array(at))

    # The frailty's variance is searched again as the likelihood may tend to
    # its limit only as that moves too. With H and A a group's hazards to its
    # exits and its entries, both raised alike: for a gamma the limit is at
    # any variance, (A / H)^nu for a group without a failure. An inverse
    # Gaussian has exp(-(sqrt(1 + 2 theta H) - sqrt(1 + 2 theta A)) / theta),
    # which goes to 0 but where theta grows with H; so do the positive
    # stable's exp(A^alpha - H^alpha) but where alpha falls to 0 (theta to
    # 1), and the lognormal's but where its variance grows.
    slope = grad(lower)
    limit = float(neg_ll(np.asarray(u, dtype=float))) + _AS_HIGH
    held = False
    with np.errstate(all="ignore"):
        for theta in (u[-1], u[-1] + _FAR, 0.0):
            start = np.r_[theta, far[free[1:]]]
            if not np.isfinite(lower(start)):
                continue
            held = True
            found = minimize(lower, start, jac=slope, method="BFGS")
            if min(float(found.fun), float(lower(start))) <= limit:
                return True
    # (where no float holds the hazards further out, as above)
    return not held and bool(np.all(at_entry > _PAST_ALL * units))


def warn_ran_off(at_entry: npt.NDArray) -> None:
    """The warning of a fit that :func:`ran_off`."""
    warn_no_maximum(
        "every group entered late (tl), and the search ran off to ever "
        "larger hazards, with the groups taken for those of ever smaller "
        "frailties: their cumulative hazards at entry are "
        f"{np.min(at_entry):.3g} or more for a frailty of 1, and the "
        "likelihood is as high far beyond",
        "The reported parameters, their standard errors and bounds are "
        "meaningless",
        "use entry_selects='units' if the units were picked among those "
        "alive at tl, or else a model without a frailty",
    )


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
    group; ``support`` the baseline's; ``by_unit`` whether each row is
    divided by its own survival to entry given the frailty
    (``entry_selects="units"``), not the group by its rows' together. The
    rest is derived: each row's
    cumulative hazards are only evaluated at times inside the support,
    where they (and their derivatives) are finite; below it they are 0.
    """

    x: npt.NDArray
    c: npt.NDArray
    w: npt.NDArray
    tl: npt.NDArray
    inv: npt.NDArray
    support: tuple
    by_unit: bool = False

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
        order). With ``by_unit``, ``H`` counts only what is after each
        row's entry, and ``A`` is 0."""
        rows, n = self.lower, self.n_groups
        below = eta[rows] * dist.Hf(self.lower_x, *params)
        A, before = np.zeros(n), 0.0
        at = self.entry
        if at.size:
            entered = eta[at] * dist.Hf(self.entry_x, *params)
        if at.size and self.by_unit:
            # (row by row, so that a row with nothing after its entry
            # leaves exactly 0; every entry is below its row's time)
            before = ops.group_sum(entered, at, self.c.size)[rows]
        H = ops.group_sum(self.w[rows] * (below - before), self.inv[rows], n)
        if at.size and not self.by_unit:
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
        line: Any = None,
    ) -> Any:
        """The marginal negative log-likelihood. ``term(D, H)`` is the
        family's log-integral of a group without intervals, and ``line`` the
        linear predictor whose exponential ``eta`` is."""
        ev = self.event
        ll = 0.0
        if ev.size:
            log_h0 = log_hazard(dist, self.x[ev, 0], params, anp)
            log_eta = anp.log(eta[ev])
            if line is not None:
                log_eta = log_multiplier(eta[ev], line[ev], anp)
            ll = anp.sum(self.w[ev] * (log_h0 + log_eta))
        H, A, d = self.cumulative(dist, params, eta, ops)
        for part in self.log_integral(self.D, H, d, theta, term, family):
            ll = ll + anp.sum(part)
        if self.entered.size and not self.by_unit:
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
        E[prod_i L_i(u)]``, each ``L_i`` divided by the row's survival to
        entry with ``by_unit``. (The division by the whole group's cancels:
        its entries are part of those rows' data.)"""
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
