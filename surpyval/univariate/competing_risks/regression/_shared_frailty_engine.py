r"""The likelihood and the frailty integrals of the competing-risks
regression with a shared gamma frailty (:mod:`.shared_frailty`).

A unit of group ``g`` with covariates ``Z`` has, given the group's frailty
``u``, the hazard :math:`u\,\lambda_k(t \mid Z)` of cause ``k``, with
:math:`\lambda_k(t \mid Z) = e^{\beta_k'Z} h_{0k}(t)`. The one ``u`` is on
every cause's hazard. With :math:`\Lambda_k` the cumulative hazards and
:math:`s = \sum_k \Lambda_k`, a group with ``D`` failures (from any cause)
contributes

.. math::
    \prod_{\text{failures}} \lambda_{k_i}(x_i \mid Z_i) \;
    E\Big[u^D \exp\Big(-u \sum_i s(x_i \mid Z_i)\Big)\Big],

whose mean is the closed form of the single-event shared frailty
(``frailty_fitter.group_frailty_ll``), with the causes' failures and
cumulative hazards added up. The causes' parameters no longer factorise:
they meet in that mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric import ExpoWeibull
from surpyval.univariate.regression._closed_form_qf import baseline_inverse
from surpyval.univariate.regression.frailty._entry_interval import (
    log_hazard,
)
from surpyval.univariate.regression.frailty.frailty_fitter import (
    NUMPY_OPS,
    group_frailty_ll,
)
from surpyval.utils.warnings import ignoring_warnings

from .._assembly import (
    FALL_BETWEEN,
    incidence_with_failures,
    narrow_falls,
)
from .._early_ages import Early, EarlyAges

#: Below this variance the frailty is taken as the constant 1 (as the
#: single-event model's predictions take it)
NO_FRAILTY = 1e-12


@dataclass
class CausePart:
    """One cause in the parameter vector: its baseline ``dist``, where its
    baseline parameters start (``start``), the columns of ``Z`` whose
    coefficients are estimated (``kept``), and its failures' rows."""

    dist: Any
    start: int
    kept: npt.NDArray
    failed: npt.NDArray

    @property
    def base(self) -> slice:
        return slice(self.start, self.start + len(self.dist.parameter_names))

    @property
    def coef(self) -> slice:
        return slice(self.base.stop, self.base.stop + self.kept.size)

    @property
    def stop(self) -> int:
        return self.coef.stop


@dataclass
class Likelihood:
    """The marginal likelihood of the rows of a fit, over the vector of
    every cause's baseline parameters and coefficients, cause by cause,
    then the frailty's variance ``theta``.

    ``cause`` is the number of each row's cause (-1 censored), ``n`` its
    count, ``tl`` its entry (``None`` where no row has one), ``inv`` its
    group. ``by_unit`` (``entry_selects="units"``) divides each row by its
    own survival to entry given the frailty; otherwise a group is divided
    by the probability that all its rows were at risk at entry."""

    x: npt.NDArray
    cause: npt.NDArray
    n: npt.NDArray
    Z: npt.NDArray
    inv: npt.NDArray
    tl: npt.NDArray | None
    by_unit: bool
    dists: list
    kept: list
    parts: list = field(init=False)

    def __post_init__(self) -> None:
        start, self.parts = 0, []
        for k, (dist, kept) in enumerate(zip(self.dists, self.kept)):
            part = CausePart(
                dist,
                start,
                np.asarray(kept, dtype=int),
                np.flatnonzero(self.cause == k),
            )
            self.parts.append(part)
            start = part.stop
        self.size = start + 1
        self.n_groups = int(self.inv.max()) + 1
        self.D = np.bincount(
            self.inv,
            weights=self.n * (self.cause >= 0),
            minlength=self.n_groups,
        )
        # Every baseline starts at 0, where the cumulative hazards are 0
        # and (a LogNormal's) their derivatives are not finite
        self.late = np.flatnonzero(self.x > 0)
        entry = np.zeros(0) if self.tl is None else self.tl
        self.entry = np.flatnonzero(entry > 0)

    def positive(self) -> npt.NDArray:
        """Which entries of the vector are positive (searched on the log
        scale)."""
        out = np.zeros(self.size, dtype=bool)
        for part in self.parts:
            out[part.base] = [low == 0 for low, _ in part.dist.bounds]
        out[-1] = True
        return out

    def _cumulative(
        self, v: Any, ops: Any, raised: float = 0.0
    ) -> tuple[Any, Any, Any]:
        """``(ll, H, A)``: the failures' log hazards, summed (without the
        frailty), and each group's summed all-cause cumulative hazard
        given ``u = 1``, to its rows' times and to their entries (with
        ``by_unit``, ``H`` counts only what is after them and ``A`` is
        0). ``raised`` is added to every log hazard."""
        xp = ops.np
        ll: Any = 0.0
        at_x: Any = np.zeros(self.late.size)
        at_tl: Any = np.zeros(self.entry.size)
        for part in self.parts:
            params = v[part.base]
            log_eta: Any = np.full(self.x.size, raised)
            if part.kept.size:
                log_eta = raised + xp.dot(self.Z[:, part.kept], v[part.coef])
            f = part.failed
            log_h0 = log_hazard(part.dist, self.x[f], params, xp)
            ll = ll + xp.sum(self.n[f] * (log_h0 + log_eta[f]))
            rows = self.late
            at_x = at_x + xp.exp(log_eta[rows]) * part.dist.Hf(
                self.x[rows], *params
            )
            if self.entry.size:
                rows, tl = self.entry, self.tl
                assert tl is not None
                at_tl = at_tl + xp.exp(log_eta[rows]) * part.dist.Hf(
                    tl[rows], *params
                )
        rows, groups = self.late, self.n_groups
        H = ops.group_sum(self.n[rows] * at_x, self.inv[rows], groups)
        A: Any = np.zeros(groups)
        if self.entry.size:
            rows = self.entry
            A = ops.group_sum(self.n[rows] * at_tl, self.inv[rows], groups)
            if self.by_unit:
                H, A = H - A, np.zeros(groups)
        return ll, H, A

    @property
    def levels_off(self) -> bool:
        """Whether the likelihood tends to a limit, not to 0, as every
        hazard grows without bound: where each group is divided by its
        survival to entry and every group has a row that entered late,
        ``(1 + theta A)^{1/theta}`` grows as fast as the rest falls."""
        late = np.unique(self.inv[self.entry]).size
        return not self.by_unit and late == self.n_groups

    def neg_ll(self, v: Any, ops: Any = NUMPY_OPS, raised: float = 0.0) -> Any:
        """The marginal negative log-likelihood at ``v``; ``ops`` the
        functions it is written in (numpy's, or autograd's), ``raised``
        an amount added to every log hazard."""
        ll, H, A = self._cumulative(v, ops, raised)
        theta = v[-1]
        ll = ll + ops.np.sum(group_frailty_ll(self.D, H, theta, ops))
        if self.entry.size and not self.by_unit:
            entered = np.unique(self.inv[self.entry])
            none = np.zeros(entered.size)
            ll = ll - ops.np.sum(
                group_frailty_ll(none, A[entered], theta, ops)
            )
        return -ll

    def posterior_means(self, v: npt.NDArray) -> npt.NDArray:
        """Each group's mean frailty given its rows, ``(D + 1/theta) / (H +
        1/theta)``, written to tend to 1 as ``theta`` goes to 0."""
        with np.errstate(all="ignore"):
            _, H, _ = self._cumulative(np.asarray(v, dtype=float), NUMPY_OPS)
        theta = float(v[-1])
        return (1.0 + self.D * theta) / (1.0 + H * theta)


# ---------------------------------------------------------------------------
# The frailty taken out of a unit's curves, or held
# ---------------------------------------------------------------------------


class Population:
    """A unit of a group not seen: the gamma frailty, of mean 1 and
    variance ``theta``, integrated out. ``s`` is the all-cause cumulative
    hazard at ``u = 1``."""

    def __init__(self, theta: float) -> None:
        self.theta = float(theta) if theta >= NO_FRAILTY else 0.0

    def cumulative(self, s: Any) -> Any:
        """``-log E[exp(-u s)]``."""
        if self.theta == 0:
            return np.asarray(s, dtype=float)
        return np.log1p(self.theta * s) / self.theta

    def mean(self, s: Any) -> Any:
        """The mean frailty of the units with no failure by then,
        ``E[u exp(-u s)] / E[exp(-u s)]``."""
        return 1.0 / (1.0 + self.theta * np.asarray(s, dtype=float))

    def log_target(self, h: npt.NDArray) -> npt.NDArray:
        """``log s`` where :meth:`cumulative` is ``h``."""
        if self.theta == 0:
            return np.log(h)
        v = self.theta * h
        big = v > 1
        if not big.any():
            return np.log(np.expm1(v)) - np.log(self.theta)
        log_expm1 = np.where(
            big,
            v + np.log1p(-np.exp(-np.where(big, v, 1.0))),
            np.log(np.expm1(np.where(big, 1.0, v))),
        )
        return log_expm1 - np.log(self.theta)

    def out_of_reach(self, p: npt.NDArray) -> npt.NDArray:
        """Which probabilities of one cause ``p`` need a cumulative hazard
        past the floats: with a large variance (above about 30) the units
        of the groups with next to no hazard have not failed by any time a
        float can hold, and the incidence at ``inf`` leaves them out."""
        if self.theta == 0:
            return np.zeros(np.shape(p), dtype=bool)
        left = np.exp(-700.0 / self.theta)
        return (1.0 - np.asarray(p) < left) & (left > 1e-10)

    def others_held(self, own: npt.NDArray, others: npt.NDArray) -> Any:
        """``E[u exp(-u (own + others))] / E[u exp(-u own)]``: the
        integrand of a cause's incidence on that cause's own probability
        scale (:meth:`Curves.incidence`)."""
        if self.theta == 0:
            return np.exp(-others)
        share = self.theta * others / (1.0 + self.theta * own)
        return np.exp(-(1.0 / self.theta + 1.0) * np.log1p(share))


class Given:
    """A unit of a group whose frailty is ``u``."""

    def __init__(self, u: float) -> None:
        self.u = float(u)

    def cumulative(self, s: Any) -> Any:
        s = np.asarray(s, dtype=float)
        # (no hazard at u = 0, at every time)
        return np.zeros(s.shape) if self.u == 0 else self.u * s

    def mean(self, s: Any) -> Any:
        return np.full(np.shape(s), self.u)

    def log_target(self, h: npt.NDArray) -> npt.NDArray:
        return np.log(h) - np.log(self.u)

    def out_of_reach(self, p: npt.NDArray) -> npt.NDArray:
        return np.zeros(np.shape(p), dtype=bool)

    def others_held(self, own: npt.NDArray, others: npt.NDArray) -> Any:
        return np.exp(-self.u * others)


class Curves:
    """The causes' hazards at given parameters: ``dists``, ``base`` (each
    cause's baseline parameters) and ``beta`` (its coefficients, an
    aliased one 0)."""

    def __init__(self, dists: list, base: list, beta: npt.NDArray) -> None:
        self.dists, self.base, self.beta = dists, base, beta

    def log_eta(self, rows: npt.NDArray) -> npt.NDArray:
        """``beta_k'Z``, one row per cause and one column per covariate
        row (each taken alone, so that it does not depend on the rows
        beside it)."""
        out = np.zeros((len(self.dists), rows.shape[0]))
        if rows.shape[1]:
            for j, row in enumerate(rows):
                out[:, j] = self.beta @ row
        return out

    def _at(
        self, what: str, k: int, t: npt.NDArray, log_eta: Any
    ) -> npt.NDArray:
        late = t > 0
        if what == "hf":
            late = t >= 0
        with np.errstate(all="ignore"):
            base = getattr(self.dists[k], what)(
                np.where(late | np.isnan(t), t, 1.0), *self.base[k]
            )
            return np.where(late | np.isnan(t), np.exp(log_eta) * base, 0.0)

    def cumulative(self, k: int, t: npt.NDArray, log_eta: Any) -> npt.NDArray:
        """Cause ``k``'s cumulative hazard at ``u = 1``."""
        return self._at("Hf", k, t, log_eta)

    def hazard(self, k: int, t: npt.NDArray, log_eta: Any) -> npt.NDArray:
        """Cause ``k``'s hazard at ``u = 1``."""
        return self._at("hf", k, t, log_eta)

    def _cumulatives(self, causes: list[int], log_eta: npt.NDArray) -> Any:
        """:meth:`cumulative` of each of ``causes`` at its ``log_eta``, as one
        function of the times, to be called where numpy's warnings are off:
        an integral asks it tens of times. Times that are all inside every
        support go straight to the laws' formulas
        (``parametric_fitter._array_inputs`` does no more with them); others
        take the usual way."""

        def usual(t: npt.NDArray) -> list:
            return [self.cumulative(k, t, log_eta[k]) for k in causes]

        low, high, laws = 0.0, np.inf, []
        for k in causes:
            dist = self.dists[k]
            inside = getattr(getattr(type(dist), "Hf", None), "_inside", None)
            if inside is None or dist.discrete or "Hf" in vars(dist):
                return usual
            params = tuple(np.float64(v) for v in self.base[k])
            first, last = dist._support_edges(*params)
            low, high = max(low, first), min(high, last)
            laws.append((np.exp(log_eta[k]), inside, dist, params))

        def direct(t: npt.NDArray) -> list:
            if (
                t.size
                and low < np.minimum.reduce(t)
                and np.maximum.reduce(t) <= high
            ):
                return [
                    ratio * inside(dist, t, *params)
                    for ratio, inside, dist, params in laws
                ]
            return usual(t)

        return direct

    def all_causes(self, t: npt.NDArray, log_eta: npt.NDArray) -> npt.NDArray:
        """The all-cause cumulative hazard at ``u = 1``."""
        out = np.zeros(t.shape)
        for k in range(len(self.dists)):
            out = out + self.cumulative(k, t, log_eta[k])
        return out

    def _quantile(self, k: int, log_eta: float, mix: Any) -> Any:
        """The time by which a probability ``p`` of cause ``k`` alone (the
        other causes' hazards 0) is reached."""
        inverse: Any = baseline_inverse(self.dists[k])

        def quantile(p: npt.NDArray) -> npt.NDArray:
            with np.errstate(all="ignore"):
                h = -np.log1p(-np.asarray(p, dtype=float))
                t = inverse(mix.log_target(h) - log_eta, *self.base[k])
            never = h == np.inf
            if never.any():
                t = np.where(never, np.inf, t)
            now = h == 0
            return np.where(now, 0.0, t) if now.any() else t

        return quantile

    def _from_start(self, k: int, log_eta: float) -> Early:
        """Cause ``k`` at ``u = 1``, for its failures next to an age of 0
        (:class:`~.._early_ages.EarlyAges`)."""

        def failure(t: npt.NDArray) -> npt.NDArray:
            return -np.expm1(-self.cumulative(k, t, log_eta))

        dist = self.dists[k]
        power = 1.0
        if type(dist) is type(ExpoWeibull):
            power = float(self.base[k][2])
        return Early(
            0.0,
            failure,
            lambda t: np.exp(-self.cumulative(k, t, log_eta)),
            lambda p: p,  # (not asked: the integrand is given)
            1.0,
            float(np.exp(log_eta)),
            power,
            lambda t: self.cumulative(k, t, log_eta),
        )

    def incidence(
        self, k: int, t: npt.NDArray, rows: npt.NDArray, mix: Any
    ) -> tuple[npt.NDArray, npt.NDArray]:
        r"""Cause ``k``'s cumulative incidence at the times ``t``, one for
        each covariate row of ``rows``, with the frailty as ``mix`` has
        it, and whether each integral stopped before its target.

        .. math::
            \mathrm{CIF}_k(t) = \int_0^t \lambda_k(v)\,
            E\big[u\,e^{-u s(v)}\big]\,dv
            = \int_0^{F_k(t)} \frac{E[u\,e^{-u s}]}{E[u\,e^{-u\Lambda_k}]}
            \,dp, \qquad p = F_k(v) = 1 - E\big[e^{-u\Lambda_k(v)}\big],

        the second form with an integrand in ``[0, 1]``, as the
        cause-specific regression's incidence is integrated."""
        out = np.full(t.shape, np.nan)
        failed = np.zeros(t.shape, dtype=bool)
        missing = np.isnan(t) | np.isnan(rows).any(axis=1)
        groups: dict[bytes, list[int]] = {}
        for i in np.flatnonzero(~missing):
            groups.setdefault(rows[i].tobytes(), []).append(int(i))
        others = [j for j in range(len(self.dists)) if j != k]
        for at in groups.values():
            log_eta = self.log_eta(rows[at[:1]])[:, 0]
            upper = -np.expm1(
                -mix.cumulative(self.cumulative(k, t[at], log_eta[k]))
            )
            out[at] = 0.0
            some = np.asarray(at)[upper > 0]
            if not some.size:
                continue
            upper = upper[upper > 0]
            if not others:
                out[some] = upper
                continue

            cumulatives = self._cumulatives([k, *others], log_eta)

            def held(
                v: npt.NDArray, cumulatives: Any = cumulatives
            ) -> npt.NDArray:
                own, *of_others = cumulatives(v)
                rest = np.zeros(v.shape)
                for one in of_others:
                    rest = rest + one
                return mix.others_held(own, rest)

            def failure(v: npt.NDArray, log_eta: Any = log_eta) -> Any:
                return -np.expm1(
                    -mix.cumulative(self.cumulative(k, v, log_eta[k]))
                )

            with np.errstate(all="ignore"), ignoring_warnings():
                falls = [
                    self._quantile(j, log_eta[j], mix)(FALL_BETWEEN)
                    for j in others
                ]
                quantile = self._quantile(k, log_eta[k], mix)
                out[some], failed[some] = incidence_with_failures(
                    upper,
                    quantile,
                    [held],
                    kinks=narrow_falls(
                        failure, [(f[0], f[1]) for f in falls], upper
                    ),
                    early=EarlyAges.of(
                        self._from_start(k, log_eta[k]),
                        lambda: [
                            self._from_start(j, log_eta[j]) for j in others
                        ],
                        upper,
                        mix,
                        lambda p: held(quantile(p)),
                    ),
                )
                failed[some] |= mix.out_of_reach(upper)
        return out, failed
