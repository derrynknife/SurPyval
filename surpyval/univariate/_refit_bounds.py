"""The percentile and BCa bounds of a model whose case bootstrap is a
:class:`surpyval._bootstrap.Resampling`: the refits drawn once per
``n_boot`` and integer seed (and the jackknife once) and kept on the model
while its parameters are as they are, and the interval of any value of
them read from those refits (``surpyval._bootstrap``: Efron & Tibshirani
1993, ch. 13-14; Davison & Hinkley 1997, sections 5.2-5.3)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import (
    INSTEAD,
    NO_REFITS,
    Refits,
    Resampling,
    bca_interval,
    bootstrap_draws,
    check_n_boot,
    check_refits,
    jackknife_acceleration,
    jackknife_draws,
    kept_jackknife_fits,
    one_end_warning,
    past_half,
    percentile_interval,
    refuse_past_half,
    warn_jackknife,
)
from surpyval.utils.warnings import caller_stacklevel

#: The bootstrap intervals, by ``method``.
KINDS = ("bootstrap", "bca")


class RefitBounds:
    """The case bootstrap of one fitted model.

    ``resampling()`` builds the model's :class:`Resampling`; ``point`` is
    the fit's parameters (the refits kept are dropped when it changes);
    ``g(fit)`` is the value of a refit the bounds' draws are read from by
    ``value`` (by default the refit itself); ``alternative`` is the bound
    that needs no refits the model offers, which the warning of a value
    every refit is on one side of names (by default none in
    particular)."""

    def __init__(
        self,
        resampling: Callable[[], Resampling],
        point: npt.ArrayLike,
        g: Callable[[Any], Any] | None = None,
        alternative: str | None = None,
    ) -> None:
        self._resampling = resampling
        self.point = np.asarray(point, dtype=float).tobytes()
        self.g = g
        self.alternative = alternative
        self._kept: dict = {}
        self._rs: Resampling | None = None

    def resampling(self) -> Resampling:
        if self._rs is None:
            self._rs = self._resampling()
        return self._rs

    def refits(self, n_boot: Any, random_state: Any) -> Refits:
        """The refits for this ``n_boot`` and ``random_state``: drawn, or
        those kept for an integer seed (``None`` or a ``Generator`` draws
        afresh each time, from that stream)."""
        n_boot = check_n_boot(n_boot)
        key = None
        if isinstance(random_state, (int, np.integer)) and not isinstance(
            random_state, bool
        ):
            key = (n_boot, int(random_state))
            if key in self._kept:
                return self._kept[key]
        out = bootstrap_draws(self.resampling(), None, n_boot, random_state)
        if key is not None:
            self._kept[key] = out
        return out

    def check(self, n_boot: Any, random_state: Any) -> None:
        """Refuse what :meth:`refits` refuses, as it does, with no refit
        drawn."""
        check_n_boot(n_boot)
        self.resampling()
        check_refits(n_boot, random_state)

    def jackknife(self) -> list:
        """The model refitted with each unit left out, kept; a count of
        its failed refits is warned on every call."""
        if "jackknife" not in self._kept:
            self._kept["jackknife"] = kept_jackknife_fits(self.resampling())
        warn_jackknife(self._kept["jackknife"])
        return self._kept["jackknife"]

    def interval(
        self,
        kind: str,
        value: Callable[[Any], npt.ArrayLike],
        estimate: npt.ArrayLike,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        fits: Refits | None = None,
        names: Any = None,
        alternative: str | None = None,
    ) -> npt.NDArray:
        """The ``kind`` interval (``"bootstrap"``, the percentile one, or
        ``"bca"``) of ``value(g(refit))`` over the refits (``fits``, or
        those of ``n_boot`` and ``random_state``), about ``estimate``,
        the model's own value (one per query point). ``names`` (one per
        value) name a value whose bound the engine's past-half rule
        refuses (:func:`surpyval._bootstrap.refuse_past_half`).
        ``alternative`` stands in for the model's own, on a value whose
        bound that needs no refits is not the others'."""
        alternative = alternative or self.alternative
        if fits is None:
            fits = self.refits(n_boot, random_state)
        est = np.asarray(estimate, dtype=float)
        draws = np.empty((len(fits.fits),) + est.shape)
        with np.errstate(all="ignore"):
            for i, fit in enumerate(fits.fits):
                own = fit if self.g is None else self.g(fit)
                draws[i] = np.reshape(np.asarray(value(own), float), est.shape)
        # A value a refit does not define (a coefficient absent from its
        # resample) is nan there: each value is read from the refits that
        # define it.
        missing = bool(np.isnan(draws).any())
        if kind == "bootstrap":
            return percentile_interval(
                draws,
                alpha_ci,
                bound,
                est,
                nan_skip=missing,
                names=names,
                alternative=alternative,
            )

        def jack_value(fit: Any) -> Any:
            own = fit if self.g is None else self.g(fit)
            return np.ravel(value(own))

        jack, weights = jackknife_draws(
            self.resampling(), jack_value, self.jackknife()
        )
        return bca_bounds(
            draws,
            est,
            jack,
            weights,
            alpha_ci,
            bound,
            names,
            alternative=alternative,
        )


def bca_bounds(
    draws: npt.ArrayLike,
    estimate: npt.ArrayLike,
    jack: npt.ArrayLike,
    weights: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
    names: Any = None,
    instead: str = INSTEAD,
    alternative: str | None = None,
) -> npt.NDArray:
    """The BCa interval (:func:`surpyval._bootstrap.bca_interval`) of
    each value of ``draws`` (one refit a row, shaped as ``estimate``
    after it) about its ``estimate``, the acceleration from the jackknife
    values ``jack`` (one leave-one-unit-out refit a row, flattened, each
    standing for ``weights`` units: :func:`jackknife_draws`).

    A value a refit does not define is ``nan`` in its row: each value is
    read from the refits (and its acceleration from the jackknife refits)
    that define it, and its bound is refused past half
    (:func:`surpyval._bootstrap.refuse_past_half`, naming it by
    ``names`` and saying to use ``instead``). The warning of a value every
    refit is on one side of names ``alternative`` (the caller's bound that
    needs no refits; by default none in particular)."""
    draws = np.asarray(draws, dtype=float)
    est = np.asarray(estimate, dtype=float)
    jack = np.asarray(jack, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not (np.isnan(draws).any() or np.isnan(jack).any()):
        a = jackknife_acceleration(jack, weights)
        return bca_interval(
            draws, est, a.reshape(est.shape), alpha_ci, bound, alternative
        )
    flat, e = draws.reshape(draws.shape[0], -1), est.reshape(-1)
    refused = past_half(np.sum(np.isnan(flat), axis=0), flat.shape[0])
    refused &= ~np.isnan(e)
    out = []
    with one_end_warning():
        for j in range(e.size):
            if refused[j]:
                out.append(np.full(2 if bound == "two-sided" else (), np.nan))
                continue
            d, jk = ~np.isnan(flat[:, j]), ~np.isnan(jack[:, j])
            a = jackknife_acceleration(jack[jk, j : j + 1], weights[jk])
            out.append(
                bca_interval(
                    flat[d, j],
                    e[j],
                    a[0],
                    alpha_ci,
                    bound,
                    alternative,
                    left_out=int(np.sum(~d)),
                )
            )
    cb = np.array(out, dtype=float)
    cb = refuse_past_half(
        flat, cb, bound, instead=instead, estimate=e, names=names
    )
    return cb.reshape(est.shape + cb.shape[1:])


def warn_absent(
    counts: dict, n_refits: int, alternative: str | None = None
) -> None:
    """One warning naming each parameter some refits do not estimate (no
    unit at its level in their resample: its column is all 0, so it is
    absent from that likelihood, and the refit is kept for the others),
    with the count: its interval is from the other refits, conditional on
    its being estimable. It says to use ``alternative``, the bounds that
    need no refits which the caller offers on this fit; with none it names
    nothing in particular (:data:`surpyval._bootstrap.NO_REFITS`)."""
    absent = {k: v for k, v in counts.items() if v}
    if not absent:
        return
    which = ", ".join(f"{k!r} in {v}" for k, v in absent.items())
    if alternative is None:
        use = NO_REFITS
    else:
        need = "need" if " or " in alternative else "needs"
        use = f"{alternative}, which {need} no refits"
    warnings.warn(
        f"Of the {n_refits} bootstrap refits, the resample had no unit at "
        f"the level of {which}: that coefficient is absent from those "
        "refits' likelihood, which are kept for the other parameters. Its "
        "bootstrap bounds are from the refits that estimate it, "
        f"conditional on its being estimable; use {use}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )
