"""A regression's negative log-likelihood at many parameter vectors, as one
array calculation, for the likelihood-ratio searches' slopes
(``_likelihood_ratio.ahead``).

The fitters' own functions take many ways round what a double can hold: a
baseline below 1e-50 on the log scale, a multiplier that overflows, a scaled
age far from 1. Written here is what they come to for exact and
right-censored rows where every number on the way is of an ordinary size, in
the same operations and order, and so the same to the bit
(``tests/univariate/regression/test_slopes_at_once_regression.py``). A
parameter vector with any number that is not is given as ``None``, to be
asked of the fitter alone.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric._likelihood_ratio import (
    _exponent_apart,
    _unguarded,
    gives_many_at_once,
)

from ._fit_skeleton import LogLinearPhi
from ._log_age import _FAR, OF_THE_LOG, _SCALE, name_of_ours
from .accelerated_failure_time.aft_fitter import AFTFitter
from .distributional import _links
from .distributional.fitter import DistributionalFitter
from .distributional.mixture_cure import CuredDistribution, MixtureCureFitter
from .proportional_hazards.proportional_hazards_fitter import (
    _LARGE_BASELINE,
    _SMALL_BASELINE,
    ProportionalHazardsFitter,
)

Many = Callable[[npt.NDArray], list[float | None]]

#: ``(values, known)`` of one kind of row, exact or not: for the times ``x``,
#: the covariates ``Z`` and the parameter vectors, the log-likelihood of each
#: time (a row for each vector), and which vectors kept to ordinary numbers.
_Terms = Callable[
    [npt.NDArray, npt.NDArray, npt.NDArray, bool],
    tuple[npt.NDArray, npt.NDArray],
]

_TINY = np.finfo(float).tiny


def neg_ll_many(fitter: Any, data: Any) -> Many | None:
    """The ``fitter``'s ``neg_ll`` of ``data`` at each row of an array of
    parameter vectors, ``None`` for one to be asked for alone; or ``None``
    where it has no such form: for another family, or for data with a
    window or a left-censored time, or a time at the end of the support."""
    if data.x_l.size or data.x_il.size or data.x_tl.size:
        return None
    x = np.concatenate([data.x_o, data.x_r]).astype(float)
    low, high = (float(v) for v in fitter.dist.support)
    if not (x.size and np.all((low < x) & (x < high)) and _finite(x)):
        return None
    terms = _terms_of(fitter, x)
    if terms is None:
        return None
    rows = [
        (np.asarray(x, dtype=float), np.asarray(Z, dtype=float), n, exact)
        for x, Z, n, exact in (
            (data.x_o, data.Z_o, data.n_o, True),
            (data.x_r, data.Z_r, data.n_r, False),
        )
        if x.size
    ]

    def many(thetas: npt.NDArray) -> list[float | None]:
        ll: Any = 0.0
        known = np.ones(len(thetas), dtype=bool)
        with np.errstate(all="ignore"):
            for x, Z, n, exact in rows:
                values, ordinary = terms(x, Z, thetas, exact)
                ll = ll + (n * values).sum(axis=-1)
                known &= ordinary
            out = -(ll - 0.0)
        return [
            float(v) if ok else None
            for v, ok in zip(out, known & np.isfinite(out))
        ]

    return many


def _terms_of(fitter: Any, x: npt.NDArray) -> _Terms | None:
    """The terms of ``fitter``'s likelihood, for the times ``x``."""
    kind, dist = type(fitter), fitter.dist
    if kind is MixtureCureFitter and type(dist) is CuredDistribution:
        if gives_many_at_once(dist.latency):
            return _distributional(fitter, _cured(dist.latency))
    if not gives_many_at_once(dist):
        return None
    if kind is DistributionalFitter:
        return _distributional(fitter, _own(dist))
    if kind is ProportionalHazardsFitter and fitter.phi is LogLinearPhi.phi:
        return _proportional(fitter)
    # (a time below 0 has no log, which an age far from 1 is taken by)
    if kind is AFTFitter and np.all((x > 1.0 / _FAR) & (x < _FAR)):
        return _accelerated(fitter)
    return None


def _finite(values: Any) -> bool:
    return bool(np.isfinite(values).all())


def _columns(thetas: npt.NDArray, k: int) -> tuple[npt.NDArray, ...]:
    """The first ``k`` parameters, a column each."""
    return tuple(thetas[:, [j]] for j in range(k))


def _multipliers(
    Z: npt.NDArray, thetas: npt.NDArray, k: int
) -> npt.NDArray:
    """``e^(beta'Z)`` at each row of ``Z``, a row for each of ``thetas``.
    Each product with ``Z`` is taken alone, as BLAS sums it."""
    return np.exp(np.array([np.dot(Z, np.array(t[k:])) for t in thetas]))


def _within(values: Any, low: float, high: float) -> npt.NDArray:
    """Which rows of ``values`` are inside ``(low, high)`` throughout."""
    return np.all((values > low) & (values < high), axis=-1)


def _proportional(fitter: Any) -> _Terms:
    """``ProportionalHazardsFitter``: ``log(phi h0) - phi H0``."""
    dist, k = fitter.dist, fitter.k_dist
    Hf, hf = _unguarded(dist, "Hf"), _unguarded(dist, "hf")

    def terms(
        x: npt.NDArray, Z: npt.NDArray, thetas: npt.NDArray, exact: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        own = _columns(thetas, k)
        phi = _multipliers(Z, thetas, k)
        base = Hf(dist, x, *own)
        H = phi * base
        known = _within(base, _SMALL_BASELINE, _LARGE_BASELINE)
        known &= _within(phi, _TINY, np.inf) & ~_exponent_apart(thetas[:, :k])
        if not exact:
            return -H, known
        base = hf(dist, x, *own)
        h = phi * base
        known &= _within(base, _SMALL_BASELINE, _LARGE_BASELINE)
        known &= _within(h, _TINY, np.inf)
        return np.log(h) - H, known

    return terms


def _accelerated(fitter: Any) -> _Terms:
    """``AFTFitter``: ``log(phi h0(phi x)) - H0(phi x)``."""
    dist, k = fitter.dist, fitter.k_dist
    Hf, hf = _unguarded(dist, "Hf"), _unguarded(dist, "hf")
    name = name_of_ours(dist)
    scale_of = _SCALE.get(name) if name in OF_THE_LOG else None
    low, high = (float(v) for v in dist.support)

    def terms(
        x: npt.NDArray, Z: npt.NDArray, thetas: npt.NDArray, exact: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        own = _columns(thetas, k)
        phi = _multipliers(Z, thetas, k)
        ages = phi * x
        known = _within(phi, 1.0 / _FAR, _FAR) & _within(ages, low, high)
        known &= ~_exponent_apart(thetas[:, :k])
        if scale_of is not None:
            known &= _within(scale_of(own), 1.0 / _FAR, _FAR)
        H = Hf(dist, ages, *own)
        if not exact:
            return -H, known
        return np.log(phi * hf(dist, ages, *own)) - H, known

    return terms


#: A law's log density and log survival at an array of each parameter
_Law = Callable[..., tuple[npt.NDArray, npt.NDArray]]


def _own(dist: Any) -> _Law:
    log_df, log_sf = _unguarded(dist, "log_df"), _unguarded(dist, "log_sf")

    def law(
        exact: bool, x: npt.NDArray, *params: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        values = (log_df if exact else log_sf)(dist, x, *params)
        return values, np.ones(len(values), dtype=bool)

    return law


def _cured(latency: Any) -> _Law:
    """``CuredDistribution``'s, for units that fail with probability ``p``;
    a ``p`` of 1 throughout has a form of its own there."""
    of_latency = _own(latency)

    def law(
        exact: bool, x: npt.NDArray, *params: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        *lat, p = params
        alone, _ = of_latency(exact, x, *lat)
        if exact:
            values = np.log(p) + alone
        else:
            values = np.logaddexp(np.log1p(-p), np.log(p) + alone)
        return values, _within(p, 0.0, 1.0)

    return law


def _distributional(fitter: Any, law: _Law) -> _Terms:
    """``DistributionalFitter``: the law at each row's own parameters."""
    positions = fitter._require_positions()
    k, links, signs = fitter.k_dist, fitter.links, fitter.signs

    def terms(
        x: npt.NDArray, Z: npt.NDArray, thetas: npt.NDArray, exact: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        own = []
        start = k
        for i, (cols, name) in enumerate(zip(positions, links)):
            base, m = thetas[:, [i]], cols.size
            if m == 0:
                own.append(base * np.ones(Z.shape[0]))
                continue
            coefs = thetas[:, None, start : start + m]
            start += m
            # (each row summed alone, as ``fixed_order_dot``)
            shift = (np.ascontiguousarray(Z[:, cols]) * coefs).sum(axis=-1)
            own.append(_links.move(name, base, signs[i] * shift))
        return law(exact, x, *own)

    return terms
