"""The likelihood of a promotion-time cure regression at 50 digits, for the
likelihood-ratio searches on data with late entry.

There a search over the other parameters runs far out along the level
stretch where theta grows as F0 moves to later ages. A walk to a bound stops
at a point that far for a model with no likelihood at 50 digits to check a
crossing with, and the bound is given as open (``PromotionTime`` has its own
for the same reason).
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from surpyval._likelihood_ratio.precision import mpmath, parametric_neg_ll
from surpyval.utils.aliases import canonical_name


class _Exponential:
    """An Exponential's functions at 50 digits: a Weibull's with a scale of 1
    over its rate and a shape of 1. (Its own fits do not have them.)"""

    def __init__(self, weibull: Any) -> None:
        self.weibull = weibull

    def _mp_log_df(self, x: Any, rate: Any) -> Any:
        return self.weibull._mp_log_df(x, 1 / rate, mpmath.mpf(1))

    def _mp_log_ff(self, x: Any, rate: Any) -> Any:
        return self.weibull._mp_log_ff(x, 1 / rate, mpmath.mpf(1))


def neg_ll_at_50_digits(fitter: Any, data: Any) -> Callable | None:
    """The negative log-likelihood of ``data``, a function of every parameter
    of the model as mpmath numbers; ``None`` without late entry, and for the
    F0s that ``PromotionTime`` does not use it for (an Exponential is a
    Weibull)."""
    import surpyval

    latency = fitter.dist.latency
    exponential = canonical_name(latency) == "Exponential"
    law: Any = surpyval.PromotionTime(
        surpyval.Weibull if exponential else latency
    )
    if not law._lr_at_50_digits(data):
        return None
    if exponential:
        law.latency = _Exponential(surpyval.Weibull)
    weights = getattr(data, "likelihood_weights", None)
    x, Z = np.asarray(data.x, dtype=float), np.asarray(data.Z, dtype=float)
    rows = []
    for i in range(len(data.c)):
        row = SimpleNamespace(
            x=x[i : i + 1],
            c=data.c[i : i + 1],
            n=data.n[i : i + 1],
            tl=data.tl[i : i + 1],
            tr=data.tr[i : i + 1],
            likelihood_weights=None if weights is None else weights[i : i + 1],
        )
        rows.append((cast(Callable, parametric_neg_ll(law, row)), Z[i]))
    k, links, signs = fitter.k_dist, fitter.links, fitter.signs
    positions = fitter._require_positions()

    def at_row(z: Any, params: list) -> list:
        # (the fitter's ``_dist_params_at``: a link here is log or identity)
        out, start = [], k
        for i, columns in enumerate(positions):
            shift = mpmath.mpf(0)
            for j in columns:
                shift += mpmath.mpf(float(z[j])) * params[start]
                start += 1
            shift *= signs[i]
            value = params[i]
            out.append(
                value * mpmath.exp(shift)
                if links[i] == "log"
                else value + shift
            )
        return out

    def total(params: list) -> Any:
        return mpmath.fsum(row(at_row(z, params)) for row, z in rows)

    return total
