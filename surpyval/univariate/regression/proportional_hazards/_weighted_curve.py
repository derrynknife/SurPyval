r"""The variance of a predicted curve of a Cox fit with weights ``w``.

It is the sum of the squares of each unit's influence on the curve (or of each
cluster's), on the coefficients and on the baseline together, as the robust
covariance of the coefficients is that of their influences on them. So it does
not depend on the scale of the weights (#2508; ``docs/proofs/cox_weights.rst``
has the proofs). With :math:`e_i = w_i e^{\beta' Z_i}`, :math:`S_0` their sum
over the units at risk and :math:`d\Lambda = \sum_i w_i\, dN_i / S_0`, unit
``i`` moves the baseline by

.. math::
    a_i(t) = \frac{w_i\, dN_i}{S_0} \Big|_{x_i \le t} -
    e_i \{\Gamma(\min(t, x_i)) - \Gamma(\min(t, l_i))\} , \quad
    \Gamma(t) = \sum_{s \le t} \frac{d\Lambda(s)}{S_0(s)} ,

:math:`l_i` its entry, and the coefficients by its weighted dfbeta
:math:`D_i`. The variance of :math:`\hat H(t \mid z)` is then
:math:`e^{2 \beta' z} (V + 2 q' C + q' \Sigma q)`, with
:math:`V = \sum a_i^2` and :math:`C = \sum a_i D_i`
(``_curve_variance.cumulative_hazard_se`` puts them together).

While a unit is at risk :math:`a_i` is a line in :math:`\Gamma`, and after it
has left it is constant; a cluster's is a line between the times at which one
of its rows enters or leaves. So the sums are of the lines' coefficients, one
pass over the rows (:class:`BaselineInfluence`). :math:`\Gamma` is measured
from where a line begins, never as a difference of two larger sums: where
units of great weight enter late, that would be rounding.

A unit with most of the risk of all at risk leaves next to nothing in its own
residual when it fails, whatever the data are, and nothing if it is alone, as
at the last ages. The failure of such a unit has the variance of its count,
:math:`(w_i / S_0)^2`, and is left out of the residuals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.window_sums import tree_cover, tree_size

from ._curve_variance import curve_components
from ._weighted_cox import WeightedCox

#: The share of the risk of all at risk above which the failure of a unit is
#: given the variance of its count, and not that of its residual
_OWN_SAY = 0.5


def _by_rank(starts: npt.NDArray) -> list[npt.NDArray]:
    """The places of the first of each group, of the second, and so on, of
    groups that lie one after another and begin where ``starts`` is true."""
    place = np.flatnonzero(starts)
    size = np.diff(np.r_[place, starts.size])
    rank = np.arange(starts.size) - np.repeat(place, size)
    order = np.argsort(rank, kind="stable")
    cuts = np.searchsorted(rank[order], np.arange(1, size.max(initial=1)))
    return np.split(order, cuts)


class _Tree:
    """Lines over stretches of ``k`` event times, ``start .. stop - 1``, in
    the sum ``L`` of the losses from the start of each: cut into the nodes of
    a segment tree over the times (:func:`~surpyval.utils.window_sums.
    tree_cover`), in each of which ``L`` goes on from the node's own first
    time. All sums are of additions only, so that those of terms of one sign
    keep their digits."""

    def __init__(
        self, start: npt.NDArray, stop: npt.NDArray, loss: npt.NDArray
    ) -> None:
        self.k = loss.size
        self.size = tree_size(max(self.k, 1))
        self.levels = self.size.bit_length()
        self.loss = np.zeros(self.size)
        self.loss[: self.k] = loss
        rows = np.flatnonzero(stop > start)
        # (one that goes on to the last time covers all the leaves after it)
        end = np.where(stop[rows] == self.k, self.size, stop[rows])
        nodes, owners = tree_cover(start[rows], end - 1, self.size)
        # From node to node of each stretch, in the order of the times
        depth = np.frexp(nodes.astype(float))[1] - 1
        shift = self.levels - 1 - depth
        begins = (nodes << shift) - self.size
        order = np.lexsort((begins, owners))
        self.node, self.owner = nodes[order], rows[owners[order]]
        sums = np.zeros(2 * self.size)
        for level in range(self.levels):
            width = self.size >> level
            there = slice(1 << level, 2 << level)
            sums[there] = self.loss.reshape(-1, width).sum(axis=1)
        each = sums[self.node]
        new = np.ones(self.node.size, dtype=bool)
        new[1:] = self.owner[1:] != self.owner[:-1]
        #: The losses of each piece's stretch before the piece begins, and of
        #: each whole stretch
        self.before = np.zeros(self.node.size)
        for now in _by_rank(new)[1:]:
            self.before[now] = self.before[now - 1] + each[now - 1]
        self.whole = np.bincount(self.owner, each, minlength=start.size)

    def _within(self, values: npt.NDArray, level: int) -> npt.NDArray:
        """The running sums of ``values`` (one a leaf) in each node of a
        level, over its times."""
        width = self.size >> level
        return np.cumsum(values.reshape(-1, width), axis=1)

    def squares(
        self,
        K: npt.NDArray,
        R: npt.NDArray,
        n: npt.NDArray,
        D: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """At each time the sums over the lines there of ``n`` times their
        squares, and of ``n`` times each of the columns ``D``."""
        own, node = self.owner, self.node
        slope, many = R[own], n[own]
        at = K[own] - slope * self.before

        def by_node(values: npt.NDArray) -> npt.NDArray:
            return np.bincount(node, values, minlength=2 * self.size)

        KK, KR, RR = (
            by_node(many * v) for v in (at * at, at * slope, slope * slope)
        )
        V, C = np.zeros(self.size), np.zeros((self.size, D.shape[1]))
        columns = [
            (by_node(many * at * d), by_node(many * slope * d))
            for d in (D[own, j] for j in range(D.shape[1]))
        ]
        for level in range(self.levels):
            there = slice(1 << level, 2 << level)
            L = self._within(self.loss, level)

            def spread(values: npt.NDArray) -> npt.NDArray:
                return values[there][:, None]

            line = spread(KK) - 2.0 * L * spread(KR) + L * L * spread(RR)
            V += line.ravel()
            for j, (KD, RD) in enumerate(columns):
                C[:, j] += (spread(KD) - L * spread(RD)).ravel()
        return V[: self.k], C[: self.k]

    def totals(
        self, K: npt.NDArray, R: npt.NDArray, u: npt.NDArray
    ) -> npt.NDArray:
        """For each line the sum of ``u`` (one a time) times its values."""
        padded = np.zeros(self.size)
        padded[: self.k] = u
        U, UL = np.zeros(2 * self.size), np.zeros(2 * self.size)
        for level in range(self.levels):
            there = slice(1 << level, 2 << level)
            at = padded.reshape(-1, self.size >> level)
            U[there] = at.sum(axis=1)
            UL[there] = np.sum(at * self._within(self.loss, level), axis=1)
        slope = R[self.owner]
        first = K[self.owner] - slope * self.before
        pieces = first * U[self.node] - slope * UL[self.node]
        return np.bincount(self.owner, pieces, minlength=K.size)


def _set_aside(
    lik: WeightedCox, risk: npt.NDArray, S0: npt.NDArray, D0: npt.NDArray
) -> npt.NDArray:
    """The rows whose failure is given the variance of its count: one unit
    of the row has more than :data:`_OWN_SAY` of the risk, or all who are at
    risk fail together."""
    k = lik.times.size
    out = lik.died & (lik.event_index < k)
    at = lik.event_index[out]
    with np.errstate(invalid="ignore", divide="ignore"):
        # (two units alike have a half, to rounding)
        own = lik.w[out] * risk[out] > (_OWN_SAY + 1e-9) * S0[at]
        nobody = S0[at] - D0[at] <= 1e-9 * S0[at]
    out[out] = own | nobody
    return out


class BaselineInfluence:
    """Each unit's (or cluster's) influence on the baseline of a weighted Cox
    fit with the coefficients known, at each event time of ``lik``: on the
    scale of ``exp(beta'(Z - mean) - shift)``, whose risks are ``risk``.

    ``dfbeta`` is each row's influence on the coefficients, for one unit of
    it and times its weight. Without ``cluster`` a row of count ``n`` is ``n``
    units of their own."""

    def __init__(
        self,
        lik: WeightedCox,
        risk: npt.NDArray,
        dfbeta: npt.NDArray,
        cluster: "npt.ArrayLike | None" = None,
    ) -> None:
        k = lik.times.size
        r = lik.omega * risk
        S0, D0 = lik._risk_sums(r), lik._death_sums(r)
        aside = _set_aside(lik, risk, S0, D0)
        # For each event time, over the risk sums of its (tied) deaths: what
        # one death adds, what one at risk loses for a unit of its risk, and
        # the part of that a death there does not lose (Efron)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            gain = 1.0 / S0
            loss = lik.d_w / S0**2
            spared = np.zeros(k)
            if lik.efron:
                for j in np.flatnonzero(lik.m > 1):
                    f = lik._ladders(int(j))
                    den = S0[j] - f * D0[j]
                    gain[j] = np.sum(1.0 / den) / lik.m[j]
                    loss[j] = lik.wbar[j] * np.sum(1.0 / den**2)
                    spared[j] = lik.wbar[j] * np.sum(f / den**2)
        # (the deaths set aside are not of the residuals)
        if np.any(aside):
            gone = lik._death_sums(np.where(aside, lik.omega, 0.0))
            left = np.maximum(1.0 - gone / lik.d_w, 0.0)
            all_aside = lik._death_sums((lik.died & ~aside).astype(float)) == 0
            left[all_aside] = 0.0
            loss, spared = loss * left, spared * left
        self.times_count, self.loss = k, loss
        if cluster is None:
            unit = np.arange(lik.x.size)
            size, each = lik.w, lik.n
            D = dfbeta
        else:
            _, unit = np.unique(np.asarray(cluster), return_inverse=True)
            unit = unit.ravel()
            size, each = lik.omega, np.ones(int(unit.max(initial=-1)) + 1)
            D = np.zeros((each.size, dfbeta.shape[1]))
            np.add.at(D, unit, lik.n[:, None] * dfbeta)
        self.each, self.D = each, D
        # What a death adds by itself
        own = np.zeros(lik.x.size)
        died = lik.died & (lik.event_index < k)
        j = lik.event_index[died]
        own[died] = size[died] * (gain[j] + risk[died] * spared[j])
        # (of the units set aside, at these times)
        self.counted_at = lik.event_index[aside]
        self.counted = size[aside] * gain[self.counted_at]
        self.counted_n = lik.n[aside] if cluster is None else None
        own[aside] = (size * risk)[aside] * spared[lik.event_index[aside]]
        self._lines(lik, unit, size * risk, own)

    def _lines(
        self,
        lik: WeightedCox,
        unit: npt.NDArray,
        e: npt.NDArray,
        own: npt.NDArray,
    ) -> None:
        """The influence of each unit as lines, one for each stretch of event
        times ``start .. stop - 1``: at a time in it ``K - R L``, ``L`` the
        sum of the losses from ``start`` to it."""
        k = self.times_count
        there = np.flatnonzero(lik.last > lik.first)
        first, last, e = lik.first[there], lik.last[there], e[there]
        # A row enters at its first event time, has its own death, if any, at
        # its last, and is gone at the next
        nothing = np.zeros(e.size)
        who = np.tile(unit[there], 3)
        at = np.concatenate([first, last - 1, last])
        dK = np.concatenate([nothing, own[there], nothing])
        dR = np.concatenate([e, nothing, -e])
        more = np.concatenate([nothing + 1, nothing, nothing - 1])
        order = np.lexsort((at, who))
        who, at = who[order], at[order]
        new = np.ones(who.size, dtype=bool)
        new[1:] = (who[1:] != who[:-1]) | (at[1:] != at[:-1])
        begins = np.flatnonzero(new)
        who, at = who[begins], at[begins]
        if begins.size:
            dK, dR, more = (
                np.add.reduceat(v[order], begins) for v in (dK, dR, more)
            )
        starts = np.ones(who.size, dtype=bool)
        starts[1:] = who[1:] != who[:-1]
        stop = np.full(who.size, k)
        stop[:-1] = np.where(starts[1:], k, at[1:])
        # (a unit gone at the last event time has no stretch after it)
        stop = np.maximum(stop, at)
        self.tree = _Tree(at, stop, self.loss)
        # Unit by unit, each stretch from where the one before it ended
        K, R, held = dK.copy(), dR.copy(), more.copy()
        for now in _by_rank(starts)[1:]:
            R[now] += R[now - 1]
            held[now] += held[now - 1]
            R[now[held[now] == 0]] = 0.0
            K[now] += K[now - 1] - R[now - 1] * self.tree.whole[now - 1]
        self.who, self.K, self.R = who, K, R

    def sums(self) -> tuple[npt.NDArray, npt.NDArray]:
        """``(V, C)`` at each event time: the variance of the baseline and
        its covariance with the coefficients."""
        k = self.times_count
        V, C = self.tree.squares(
            self.K, self.R, self.each[self.who], self.D[self.who]
        )
        counted = self.counted**2
        if self.counted_n is not None:
            counted = counted * self.counted_n
        V = V + np.cumsum(np.bincount(self.counted_at, counted, minlength=k))
        return V, C

    def variance_of(self, u: npt.NDArray, c: npt.NDArray) -> float:
        """The variance of ``sum_j u_j W(t_j) + c'b``, ``W`` the baseline at
        the event times and ``b`` the coefficients."""
        lines = self.tree.totals(self.K, self.R, u)
        each = self.D @ c + np.bincount(
            self.who, lines, minlength=self.each.size
        )
        after = np.cumsum(u[::-1])[::-1]
        counted = (self.counted * after[self.counted_at]) ** 2
        if self.counted_n is not None:
            counted = counted * self.counted_n
        return float(np.sum(self.each * each**2) + np.sum(counted))


def weighted_curve_components(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    w: "npt.NDArray | None",
    tl: "npt.NDArray | None",
    Z: npt.NDArray,
    beta: npt.NDArray,
    mean: npt.NDArray,
    center: npt.NDArray,
    tie_method: str,
    dfbeta: npt.NDArray,
    cluster: "npt.ArrayLike | None" = None,
) -> dict[str, Any]:
    """:func:`~._curve_variance.curve_components` of a fit with weights
    ``w``: ``V`` is the sum of the squares of the units' (or the clusters')
    influences on the baseline, and ``C`` its covariance with the
    coefficients; ``"influence"`` has these influences themselves, and
    ``"scale"`` what takes them to ``center``. ``dfbeta`` is each row's
    influence on the coefficients (:class:`BaselineInfluence`)."""
    assert w is not None
    parts: dict[str, Any] = curve_components(
        x, c, n, w, tl, Z, beta, mean, center, tie_method
    )
    n = np.asarray(n, dtype=float)
    entry = np.full(n.shape, -np.inf) if tl is None else np.asarray(tl, float)
    lik = WeightedCox(x, c, n, w, entry, Z - mean, tie_method)
    _, risk, shift = lik._shifted_risks(beta)
    influence = BaselineInfluence(lik, risk, dfbeta, cluster)
    V, C = influence.sums()
    with np.errstate(over="ignore", invalid="ignore"):
        scale = float(np.exp(float((center - mean) @ beta) - shift))
        parts.update(V=V * scale**2, C=C * scale)
    parts.update(influence=influence, scale=scale)
    return parts
