r"""Mixture-cure fits proven from what is proven of a distribution with a
limited share (:mod:`surpyval.univariate.parametric.fitters.share_proof`) and
of the latency's own regression.

A share and a life that no covariate moves (:func:`share_alone`)
    The likelihood is that of the distribution with a limited share on the same
    rows, so its proof holds: for a Weibull, LogNormal, LogLogistic or
    Exponential latency with any censoring. That is so for the LogLogistic too,
    for which no coordinates are known in which it is concave. (For a Gamma
    with exact failures and units still running nothing is said here, as its
    laws with a share of 1 are not known to be concave: such a fit is proven by
    :mod:`._concave`.) That proof is over shares of
    up to 1 and 1 itself, which is no share of this model. So it has to be
    shown too that the fit is above every law with a share of 1, by the proof
    of the best of those: then the highest point is at a share below 1.

A share of 1 (:func:`best_at_one`)
    Where no covariate moves the share, a share of 1 is a value that the model
    can take (``fixed={'lfp_p': 1}``), though its search, on the logit, cannot
    reach it. The likelihood there is that of the life's own regression. Let
    ``t`` be the best fit of that one. It is the highest on the closed range in
    three cases.

    - Every unit failed: each row's likelihood rises with the share, whatever
      the life.
    - The follow-up is too short, as :mod:`._ways_out` proves, where every
      unit has the same life: at ``t`` the slopes of the likelihood are a
      positive number times those of the condition that the share is at most 1.
    - It is too short in every group of the life (:func:`_short_in_each`;
      Exponential, Gamma and LogNormal). A unit running at ``c`` adds ``h(v)
      = log(1 - e^v)``, ``v = log p + log F(c)``, which is concave in ``v``
      and so below its tangent at ``t``, with the slope ``-w``, ``w = F / S``
      there. So the log-likelihood is at most a constant plus ``(R - sum w)
      log p``, for ``R`` failures, plus

          ``U = sum log f(x) - sum w log F(c)``,

      and equal to it at ``t`` with ``p = 1``. In a law's natural parameters
      ``log f = s(x) l - A(l)`` and ``log F(c) = log(integral of exp(s l)) -
      A(l)``. So a group of the life, with ``R_g`` failures and the sum
      ``W_g`` of ``w``, adds ``-(R_g - W_g) A(l_g)``, a linear term and ``-w``
      times the log of each integral. ``A`` and those logs are convex, as logs
      of sums of exponentials: where ``W_g <= R_g`` in every group ``U`` is
      concave, and planes show how far its highest point is above ``t``. And
      ``log p <= 0`` with ``R >= sum w``. So nothing is above ``t`` by more.

    In the first two a proof of ``t`` (:func:`._concave.life_alone`) is the
    proof.

    A share with covariates cannot be 1: its coefficients would be infinite. So
    data that fit best with a share of 1 in some group leave such a model
    without a maximum, and that is no matter of words.

Open: a Weibull or LogLogistic whose follow-up is too short with several
lives, a group of the life in which ``W_g > R_g``, units found failed by an age
or within an interval, windows, and a coefficient or parameter of the life held
at a value. The best fit with a share of 1 is then given as ``"not proven"``
(``MixtureCureFitter._at_an_end``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric.fitters.concave import (
    coordinates,
    family_of,
    flat_of,
    kinds_of_data,
    prove_in,
)
from surpyval.univariate.parametric.fitters.share_proof import prove_shares
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

from . import _concave, _ways_out


def _no_covariates(bound: Any, held: dict) -> bool:
    """Whether every coefficient is held at 0, or there is none, and nothing
    else is held."""
    coefs = bound._coefficient_names(None)
    return all(held.get(name, 1.0) == 0 for name in coefs) and not (
        set(held) - set(coefs)
    )


class ShareAlone(NamedTuple):
    """The latency's parameters and the share at the maximum."""

    params: npt.NDArray
    #: The most that the log-likelihood there is below the maximum
    short_by: float
    #: Whether they are not those given
    moved: bool


def share_alone(
    bound: Any, data: Any, held: dict, at: npt.NDArray
) -> "ShareAlone | None":
    """The maximum of a mixture-cure fit of ``bound`` in which no covariate
    has a coefficient, from ``at``, the latency's parameters and the share;
    ``None`` where it is not proven, or is at a share of 1."""
    if not _no_covariates(bound, held):
        return None
    k = len(bound.parameter_names) - 1
    params, p = np.asarray(at[:k], dtype=float), float(at[k])
    if not (np.all(np.isfinite(params)) and 0 < p <= 1):
        return None
    proof = prove_shares(bound.latency, data, (params, p, 0.0), (True, False))
    if proof.short_by is None or proof.higher or not proof.p < 1.0 - 1e-9:
        return None
    if not _above_a_share_of_1(bound.latency, data, proof):
        return None
    return ShareAlone(
        np.append(proof.params, proof.p), float(proof.short_by), proof.moved
    )


def _above_a_share_of_1(latency: Any, data: Any, proof: Any) -> bool:
    """Whether the ``proof``'s fit is more likely than every law of the
    ``latency`` with a share of 1."""
    known = coordinates(latency, data, {})
    with np.errstate(all="ignore"):
        if known is None:
            # (a Gamma with units still running)
            return False

        def neg_ll(p: Any) -> Any:
            return latency._neg_ll_func(data, *p, 0.0, 0.0, 1.0)

        proven = prove_in(
            neg_ll,
            (known.to, known.back, known.positive),
            flat_of(len(proof.params), []),
            proof.params,
        )
        if proven is None or not proven[0].holds:
            return False
        at_1 = -float(neg_ll(proven[1])) + float(proven[0].short_by or 0.0)
        here = -float(
            latency._neg_ll_func(data, *proof.params, 0.0, 0.0, proof.p)
        )
    lost = 1e-11 * (float(np.sum(data._likelihood_counts())) + abs(at_1))
    return here > at_1 + lost


class AtOne(NamedTuple):
    """The best fit where that is at a share of 1."""

    #: The free parameters but the share: the latency's, then the life's
    #: coefficients
    params: npt.NDArray
    #: The most that any fit, of any share up to 1, is above it
    short_by: float


def best_at_one(
    bound: Any,
    data: Any,
    held: dict,
    params: npt.NDArray,
) -> "AtOne | None":
    """The best fit of the mixture-cure regression ``bound``, bound to its
    covariates, where it is proven to be at a share of 1; else ``None``.
    ``params`` are its free parameters where a search ended: only a start."""
    k = len(bound.parameter_names) - 1
    positions = bound._require_positions()
    coefs = bound._coefficient_names(None)
    n_share = int(np.size(positions[-1]))
    share_coefs = coefs[len(coefs) - n_share :]
    if bound.parameter_names[-1] in held or any(
        held.get(name, 1.0) != 0 for name in share_coefs
    ):
        return None
    if any(value != 0 for value in held.values()):
        # (of the life's parameters all, and its coefficients those left)
        return None
    if not kinds_of_data(data, bound.latency.support) <= {"exact", "right"}:
        return None
    life = _Life(bound, held)
    start = np.delete(np.asarray(params, dtype=float), k)
    try:
        _ways_out.refuse_all_failed(bound, data)
        _ways_out.refuse_short_follow_up(
            bound, data, held, params, np.asarray(data.Z, dtype=float)
        )
        short = False
    except NoFiniteMaximumError:
        short = True
    alone = _best_life(life, data, start)
    if alone is not None:
        return alone if short else _short_in_each(life, data, alone.params)
    # (a Gamma's own regression is not known to be concave with units still
    # running, but the bound is above it too, and its proof is of both)
    with np.errstate(all="ignore"):
        units = float(np.sum(data._likelihood_counts()))
        # (each parameter over where it starts, so that the unit of the ages
        # makes no odds)
        size = np.where(start != 0, np.abs(start), 1.0)
        best = _ways_out._newton(
            lambda p: life.neg_ll(data, size * p), start / size, units
        )
    return None if best is None else _short_in_each(life, data, size * best)


def _best_life(life: Any, data: Any, start: npt.NDArray) -> "AtOne | None":
    """The best fit of the life's own regression, proven."""
    where = _concave.life_alone(life, data, life.held)
    if where is None:
        return None
    return _proven(lambda p: life.neg_ll(data, p), where, start)


def _proven(neg_ll: Any, where: Any, start: npt.NDArray) -> "AtOne | None":
    proven = prove_in(
        neg_ll,
        (where.to, where.back, where.inside),
        flat_of(start.size, []),
        start,
    )
    if proven is None or not proven[0].holds:
        return None
    return AtOne(proven[1], float(proven[0].short_by or 0.0))


def _short_in_each(life: Any, data: Any, best: npt.NDArray) -> "AtOne | None":
    """The ``best`` fit of the life's own regression where the bound ``U`` of
    the module proves that no share below 1 is better, in any group."""
    where = _natural(life, data)
    if where is None:
        return None
    coords, of = where
    n = np.asarray(data._likelihood_counts(), dtype=float)
    failed = np.asarray(data.mask_o)
    with np.errstate(all="ignore"):
        rows = life.rows(data, best)
        x = np.asarray(data.x, dtype=float)
        odds = np.expm1(-np.asarray(life.dist.log_sf(x, *rows), dtype=float))
    w = np.where(failed, 0.0, n * odds)
    left = np.bincount(of, np.where(failed, n, -w))
    if not np.all(left > 1e-9 * np.bincount(of, n)):
        return None

    def upper(p: Any) -> Any:
        rows = life.rows(data, p)
        fell = n * life.dist.log_df(x, *rows)
        # (a unit of no weight, or a failure, adds nothing by this)
        return -anp.sum(
            anp.where(failed, fell, -w * life.dist.log_ff(x, *rows))
        )

    found = _proven(upper, coords, best)
    if found is None:
        return None
    # The two touch at ``best`` alone: that is what the proof has to be of
    beside = max(float(upper(best)) - float(upper(found.params)), 0.0)
    if not found.short_by + beside <= PROVEN_WITHIN:
        return None
    return AtOne(best, found.short_by + beside)


def _natural(life: Any, data: Any) -> "tuple[Any, npt.NDArray] | None":
    """The natural parameters of the life's law in each of its groups, one
    shape for all, and each unit's group; ``None`` for another law, or
    covariates that do more than name groups."""
    family = family_of(life.dist)
    at = {"Exponential_": 0, "Gamma_": 1, "LogNormal_": 0}.get(family)
    link = "identity" if family == "LogNormal_" else "log"
    if at is None or life.links[at] != link:
        return None
    Z = np.asarray(data.Z, dtype=float)
    columns = [np.ones(len(Z))]
    for name, (i, col) in zip(life._names, life._of):
        if name in life.held:
            continue
        if i != at:
            return None
        columns.append(life.signs[at] * Z[:, col])
    groups = _concave.groups_of(np.column_stack(columns))
    if groups is None:
        return None
    k = len(life.parameter_names)
    order = np.r_[at, k : k + len(columns) - 1].astype(int)
    shape = np.array([i for i in range(k) if i != at], dtype=int)
    place = np.argsort(np.r_[order, shape])
    rows, inverse = groups.rows, np.linalg.inv(groups.rows)

    def to(p: Any) -> Any:
        head, lead = p[order], p[shape]
        if family == "LogNormal_":
            over = lead**-2.0
            return anp.concatenate([anp.dot(rows, head) * over, 0.5 * over])
        rates = anp.concatenate([anp.log(head[:1]), head[1:]])
        return anp.concatenate([anp.exp(anp.dot(rows, rates)), lead])

    def back(t: Any) -> Any:
        first, lead = t[: len(rows)], t[len(rows) :]
        if family == "LogNormal_":
            head = anp.dot(inverse, first) * 0.5 / lead
            return anp.concatenate([head, (2.0 * lead) ** -0.5])[place]
        rates = anp.dot(inverse, anp.log(first))
        return anp.concatenate([anp.exp(rates[:1]), rates[1:], lead])[place]

    def inside(t: npt.NDArray) -> bool:
        above = t[len(rows) :] if family == "LogNormal_" else t
        return bool(np.all(above > 0))

    return _concave.Concave(to, back, inside), groups.of


class _Life:
    """The latency's own regression, as :func:`._concave.life_alone` reads
    one: a cure regression with the share left out."""

    def __init__(self, bound: Any, held: dict) -> None:
        self.dist = bound.latency
        self.parameter_names = list(bound.parameter_names)[:-1]
        self.links, self.bounds = bound.links[:-1], bound.bounds[:-1]
        self._positions = bound._require_positions()[:-1]
        self.signs = bound.signs[:-1]
        coefs = bound._coefficient_names(None)
        self._names = coefs[: sum(np.size(cols) for cols in self._positions)]
        self.held = {k: v for k, v in held.items() if k in self._names}
        #: Each coefficient's parameter and column
        self._of = [
            (i, int(col))
            for i, cols in enumerate(self._positions)
            for col in cols
        ]

    def _require_positions(self) -> tuple:
        return tuple(self._positions)

    def _coefficient_names(self, names: Any) -> list:
        return list(self._names)

    def rows(self, data: Any, p: Any) -> list:
        """The latency's parameters at each unit, for the free parameters
        ``p``."""
        k = len(self.parameter_names)
        Z = np.asarray(data.Z, dtype=float)
        rows: list = [p[i] * anp.ones(len(Z)) for i in range(k)]
        at = k
        for name, (i, col) in zip(self._names, self._of):
            if name in self.held:
                continue
            # (the life's own link: its log, or a location itself)
            moved = self.signs[i] * p[at] * Z[:, col]
            log = self.links[i] == "log"
            rows[i] = rows[i] * anp.exp(moved) if log else rows[i] + moved
            at += 1
        return rows

    def neg_ll(self, data: Any, p: Any) -> Any:
        """The negative log-likelihood of exact failures and units still
        running."""
        rows, dist = self.rows(data, p), self.dist
        x = np.asarray(data.x, dtype=float)
        n = np.asarray(data._likelihood_counts(), dtype=float)
        failed = np.asarray(data.mask_o)
        terms = anp.where(failed, dist.log_df(x, *rows), dist.log_sf(x, *rows))
        return -anp.sum(n * terms)
