"""A regression's negative log-likelihood at many parameter vectors, as one
array calculation, for the likelihood-ratio searches' slopes
(``_likelihood_ratio.ahead``).

The fitters' own functions take many ways round what a double can hold: a
baseline below 1e-50 on the log scale, a multiplier that overflows, a scaled
age far from 1. Written here is what they come to for exact and
right-censored rows, entered late or not, where every number on the way is of an ordinary size, in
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

from surpyval.univariate.parametric._at_many import (
    at_many,
    gives_many_at_once,
)
from surpyval.univariate.parametric._since_entry import is_huge

from ._fit_skeleton import LogLinearPhi
from ._log_age import _FAR
from .accelerated_failure_time.aft_fitter import AFTFitter
from .distributional import _links
from .distributional.fitter import DistributionalFitter
from .distributional.mixture_cure import CuredDistribution, MixtureCureFitter
from .distributional.promotion_time import (
    PromotionTimeCureFitter,
    PromotionTimeDistribution,
)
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
    where it has no such form: for another family, for data with
    left-censored times, intervals or right truncation, or with a time at
    the end of the support."""
    if data.x_l.size or data.x_il.size or np.any(np.isfinite(data.x_tr)):
        return None
    low, high = (float(v) for v in fitter.dist.support)
    entered = np.isfinite(data.x_tl) & (data.x_tl > low)
    x = np.concatenate([data.x_o, data.x_r, data.x_tl[entered]]).astype(float)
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
            windows: Any = 0.0
            if entered.any():
                # (as ``truncation_log_mass``: a row that was not entered
                # has the first one's time, and none of its value)
                tl = np.where(entered, data.x_tl, data.x_tl[entered][0])
                values, ordinary = terms(tl, data.Z_t, thetas, False)
                inside = np.where(entered, values, 0.0)
                windows = (data.n_t * inside).sum(axis=-1)
                known &= ordinary & ~np.array([is_huge(w) for w in windows])
            out = -(ll - windows)
        return [
            float(v) if ok else None
            for v, ok in zip(out, known & np.isfinite(out))
        ]

    return many


def _terms_of(fitter: Any, x: npt.NDArray) -> _Terms | None:
    """The terms of ``fitter``'s likelihood, for the times ``x``."""
    kind, dist = type(fitter), fitter.dist
    law = _law_of(fitter)
    if law is not None:
        return _distributional(fitter, law)
    if not gives_many_at_once(dist):
        return None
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


def _multipliers(Z: npt.NDArray, thetas: npt.NDArray, k: int) -> npt.NDArray:
    """``e^(beta'Z)`` at each row of ``Z``, a row for each of ``thetas``.
    Each product with ``Z`` is taken alone, as BLAS sums it."""
    return np.exp(np.array([np.dot(Z, np.array(t[k:])) for t in thetas]))


def _within(values: Any, low: float, high: float) -> npt.NDArray:
    """Which rows of ``values`` are inside ``(low, high)`` throughout."""
    return np.all((values > low) & (values < high), axis=-1)


def _proportional(fitter: Any) -> _Terms:
    """``ProportionalHazardsFitter``: ``log(phi h0) - phi H0``."""
    dist, k = fitter.dist, fitter.k_dist

    def terms(
        x: npt.NDArray, Z: npt.NDArray, thetas: npt.NDArray, exact: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        names = ("Hf", "hf") if exact else ("Hf",)
        base, known = at_many(dist, names, x, _columns(thetas, k))
        phi = _multipliers(Z, thetas, k)
        known &= _within(phi, _TINY, np.inf)
        for values in base:
            known &= _within(values, _SMALL_BASELINE, _LARGE_BASELINE)
        H = phi * base[0]
        if not exact:
            return -H, known
        h = phi * base[1]
        return np.log(h) - H, known & _within(h, _TINY, np.inf)

    return terms


def _accelerated(fitter: Any) -> _Terms:
    """``AFTFitter``: ``log(phi h0(phi x)) - H0(phi x)``."""
    dist, k = fitter.dist, fitter.k_dist
    low, high = (float(v) for v in dist.support)

    def terms(
        x: npt.NDArray, Z: npt.NDArray, thetas: npt.NDArray, exact: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        # (a parameter that ``at_many`` takes is far inside ``_FAR``)
        phi = _multipliers(Z, thetas, k)
        ages = phi * x
        inside = _within(phi, 1.0 / _FAR, _FAR) & _within(ages, low, high)
        names = ("Hf", "hf") if exact else ("Hf",)
        found, known = at_many(dist, names, ages, _columns(thetas, k))
        if not exact:
            return -found[0], known & inside
        return np.log(phi * found[1]) - found[0], known & inside

    return terms


#: A law's functions at the times ``x`` with an array of each parameter, and
#: which rows are known: its log density (``"log_df"``), log survival
#: (``"log_sf"``), cumulative hazard and hazard (``"Hf"``, ``"hf"``)
_Law = Callable[..., tuple[npt.NDArray, npt.NDArray]]


def _own(dist: Any) -> _Law:
    def law(
        name: str, x: npt.NDArray, *params: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        (values,), known = at_many(dist, (name,), x, params)
        return values, known

    return law


def _cured(latency: Any) -> _Law:
    """``CuredDistribution``'s, for units that fail with probability ``p``;
    a ``p`` of 1 throughout has a form of its own there."""

    def law(
        name: str, x: npt.NDArray, *params: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        *lat, p = params
        names = {"log_df": ("log_df",), "hf": ("df", "sf")}
        found, known = at_many(
            latency, names.get(name, ("log_sf",)), x, tuple(lat)
        )
        if name == "log_df":
            values = np.log(p) + found[0]
        elif name == "hf":
            values = p * found[0] / (1.0 - p + p * found[1])
        else:
            values = np.logaddexp(np.log1p(-p), np.log(p) + found[0])
            values = -values if name == "Hf" else values
        return values, known & _within(p, 0.0, 1.0)

    return law


def _promoted(latency: Any) -> _Law:
    """``PromotionTimeDistribution``'s, whose cumulative hazard is ``theta``
    times the latency's distribution function."""

    def law(
        name: str, x: npt.NDArray, *params: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        *lat, theta = params
        names = {"log_df": ("ff", "log_df"), "hf": ("df",)}
        found, known = at_many(
            latency, names.get(name, ("ff",)), x, tuple(lat)
        )
        values = theta * found[0]
        if name == "log_sf":
            values = -values
        elif name == "log_df":
            values = np.log(theta) + found[1] - values
        return values, known

    return law


def _law_of(fitter: Any) -> _Law | None:
    """The law whose parameters ``fitter`` gives each row, where it is one
    of the distributional regressions."""
    kind, dist = type(fitter), fitter.dist
    if kind is DistributionalFitter:
        return _own(dist) if gives_many_at_once(dist) else None
    for fits, made, law in (
        (MixtureCureFitter, CuredDistribution, _cured),
        (PromotionTimeCureFitter, PromotionTimeDistribution, _promoted),
    ):
        if kind is fits and type(dist) is made:
            return (
                law(dist.latency) if gives_many_at_once(dist.latency) else None
            )
    return None


def _at_rows(
    fitter: Any, Z: npt.NDArray, thetas: npt.NDArray
) -> list[npt.NDArray]:
    """``DistributionalFitter._dist_params_at`` for each of ``thetas``: each
    of the law's parameters, a row for each vector, a column for each row of
    ``Z``."""
    own = []
    start = fitter.k_dist
    named = zip(fitter._require_positions(), fitter.links)
    for i, (cols, name) in enumerate(named):
        base, m = thetas[:, [i]], cols.size
        if m == 0:
            own.append(base * np.ones(Z.shape[0]))
            continue
        coefs = thetas[:, None, start : start + m]
        start += m
        # (each row summed alone, as ``fixed_order_dot``)
        shift = (np.ascontiguousarray(Z[:, cols]) * coefs).sum(axis=-1)
        own.append(_links.move(name, base, fitter.signs[i] * shift))
    return own


def _distributional(fitter: Any, law: _Law) -> _Terms:
    """``DistributionalFitter``: the law at each row's own parameters."""

    def terms(
        x: npt.NDArray, Z: npt.NDArray, thetas: npt.NDArray, exact: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        name = "log_df" if exact else "log_sf"
        return law(name, x, *_at_rows(fitter, Z, thetas))

    return terms


def hazards_many(fitter: Any) -> Callable[..., Any] | None:
    """The cumulative hazard and hazard of a distributional regression's
    ``fitter`` at one row of covariates for many parameter vectors:
    ``f(Z, thetas)(t, which)`` gives both for the vectors ``which``, at a
    time each (those that cannot be had together, one by one); or ``None``
    for any other fitter, and where the law has no such form."""
    law = _law_of(fitter)
    if law is None:
        return None
    low, high = (float(v) for v in fitter.support)

    def at_row(Z: npt.NDArray, thetas: npt.NDArray) -> Callable[..., Any]:
        with np.errstate(all="ignore"):
            own = _at_rows(fitter, np.asarray(Z, dtype=float), thetas)
        alone: dict[tuple[int, float], tuple[float, float]] = {}

        def at(t: npt.NDArray, which: npt.NDArray) -> tuple:
            inside = (low < t) & (t < high) & np.isfinite(t)
            x = np.where(inside, t, 1.0)[:, None]
            params = [p[which] for p in own]
            with np.errstate(all="ignore"):
                H, known = law("Hf", x, *params)
                h, also = law("hf", x, *params)
            H, h = H[:, 0], h[:, 0]
            for i in np.flatnonzero(~(inside & known & also)):
                # (kept: a step far too long down asks for the start of the
                # support again and again)
                key = int(which[i]), float(t[i])
                if key not in alone:
                    asked = t[i : i + 1], Z, *thetas[key[0]]
                    alone[key] = (
                        np.ravel(fitter.Hf(*asked))[0],
                        np.ravel(fitter.hf(*asked))[0],
                    )
                H[i], h[i] = alone[key]
            return H, h

        return at

    return at_row
