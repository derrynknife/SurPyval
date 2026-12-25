"""The case bootstrap of a Cox model's predicted curves
(``cb(method='bootstrap')``).

The units are drawn with replacement, each with its time, censoring,
entry, covariates and stratum (a row of count ``n`` is ``n`` units, or a
cluster with every row it has where the data are clustered), the model is
refitted to each resample by the same partial likelihood (ties, strata),
and the bound at each time is the percentile interval of the refits'
curve there (Efron 1981; Efron and Tibshirani 1993, ch. 13; Davison and
Hinkley 1997, sections 3.5, 5.3.1 and 7.3: the percentile method). The
engine is
``surpyval._bootstrap``.

A value a refit does not have is missing, and is left out of that time's
interval (``nan_skip``):

- the stratum asked for has no unit in the resample;
- a coefficient the resample cannot estimate (its column does not vary
  within the risk sets: aliased, ``nan``) where the curve uses it (a
  covariate of the query not 0); counted per coefficient in one warning;
- a time past the refit's own last observed time in the stratum: no unit
  is at risk there, so its curve is not estimated (a Breslow curve does
  not reach 0, so nothing settles it).

Past the model's own last time the curve holds its value, and so do the
bounds: the times are read at most at it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling, bootstrap_draws
from surpyval.utils.warnings import caller_stacklevel


def bootstrap_reason(model: Any) -> tuple[str, str] | None:
    """Why ``model``'s curves have no bootstrap here, with what to use,
    or ``None`` where they have one. (A weighted fit is refused before,
    with the package's weighted refusal.)"""
    if not getattr(model, "_fit_data", None):
        return (
            "the bootstrap refits the data the model was fitted to, which "
            "a model restored by from_dict does not keep",
            "a refit of the model to its data",
        )
    return None


def _refit(
    model: Any,
    x: npt.NDArray,
    Z: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    tl: npt.NDArray,
    strata: npt.NDArray | None,
    ident: npt.NDArray | None,
) -> Any:
    """``model``'s estimator on these rows, with the fit's own options:
    its ties, strata and ``tol``; a penalised fit's penalty
    (``penalizer``, ``l1_ratio``, standardisation: the same estimator,
    the tuning held); Firth's penalty. ``ident`` gives each row's subject
    where the rows are start-stop episodes (a fit to time-varying
    covariates), for the penalty's ``N`` and the strata's counts."""
    from contextlib import nullcontext

    from surpyval import CoxPH

    from .cox_ph import _subject_covariates, _subjects

    # (a model pickled before the fit kept its tol: the default)
    tol = getattr(model, "_fit_tol", 1e-10)
    penalty = getattr(model, "penalty", None)
    with nullcontext() if ident is None else _subjects(ident):
        if penalty is not None:
            from .._group_penalty import grouped_columns
            from .cox_penalised import fit_cox_penalised

            with grouped_columns(penalty.groups):
                return fit_cox_penalised(
                    CoxPH,
                    x,
                    Z,
                    c,
                    n,
                    tl,
                    penalty.penalizer,
                    penalty.l1_ratio,
                    penalty.standardise,
                    model.tie_method,
                    False,
                    tol,
                    strata=strata,
                    units=(
                        None
                        if ident is None
                        else _subject_covariates(x, tl, Z, n, ident)
                    ),
                )
        if getattr(model, "firth", None) is not None:
            from .cox_firth import fit_cox_firth

            # (its profile intervals are not the bootstrap's to read)
            return fit_cox_firth(
                CoxPH, x, Z, c, n, tl, strata, 0.05, False, False, tol
            )
        return CoxPH.fit(
            x,
            Z,
            c=c,
            n=n,
            tl=tl,
            tie_method=model.tie_method,
            tol=tol,
            strata=strata,
        )


def cox_resampling(
    model: Any, units: npt.ArrayLike | None = None
) -> Resampling:
    """The case bootstrap of a Cox ``model`` (its ``_fit_data``): the
    units drawn with replacement, and the model refitted to each resample
    as it was fitted (:func:`_refit`). ``units`` codes each row's
    cluster, drawn with every row it has. A fit to time-varying
    covariates draws its subjects, each with all its (start, stop] rows,
    a subject drawn twice being two subjects."""
    data = model._fit_data
    x = np.asarray(data["x"], dtype=float)
    c = np.asarray(data["c"])
    n = np.asarray(data["n"], dtype=float)
    Z = np.asarray(data["Z"], dtype=float)
    tl = np.asarray(data["tl"], dtype=float)
    labels = None
    if model.is_stratified:
        labels = np.empty(len(model.strata_labels), dtype=object)
        labels[:] = list(model.strata_labels)
        labels = labels[np.asarray(data["strata"])]

    if units is None and getattr(model, "is_tvc", False):
        # The units are the subjects, each with all its (start, stop]
        # rows; a subject of count k (the n of its last row) is k units,
        # each with its rows at n = 1.
        codes = np.unique(
            np.asarray(model.tvc_subject_ids), return_inverse=True
        )[1].ravel()
        subjects = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
        members: list = []
        for rows in subjects:
            copies = int(round(float(n[rows[np.argmax(x[rows])]])))
            members.extend([rows] * copies)

        def refit_subjects(resample: Resample) -> Any:
            rows = [members[int(k)] for k in resample.drawn]
            keep = np.concatenate(rows)
            ident = np.repeat(np.arange(len(rows)), [r.size for r in rows])
            return _refit(
                model,
                x[keep],
                Z[keep],
                c[keep],
                np.ones(keep.size),
                tl[keep],
                None if labels is None else labels[keep],
                ident,
            )

        return Resampling(
            np.ones(len(members)),
            refit_subjects,
            units=np.arange(len(members)),
        )

    def refit(resample: Resample) -> Any:
        keep = resample.counts > 0
        return _refit(
            model,
            x[keep],
            Z[keep],
            c[keep],
            resample.counts[keep].astype(float),
            tl[keep],
            None if labels is None else labels[keep],
            None,
        )

    return Resampling(n, refit, units=units)


def last_time(fit: Any, stratum: Any) -> float:
    """``fit``'s last observed time (an event or a censoring) in
    ``stratum``: past it no unit is at risk, and its curve is not
    estimated there."""
    data = fit._fit_data
    x = np.asarray(data["x"], dtype=float)
    if fit.is_stratified:
        code = list(fit.strata_labels).index(stratum)
        x = x[np.asarray(data["strata"]) == code]
    return float(np.max(x))


def first_entry(fit: Any, stratum: Any) -> float:
    """``fit``'s earliest entry (delayed entry ``tl``) in ``stratum``:
    before it no unit is at risk, so its curve is not estimated there
    (a curve held at 1 there is the convention, not an estimate)."""
    data = fit._fit_data
    tl = np.asarray(data["tl"], dtype=float)
    if fit.is_stratified:
        code = list(fit.strata_labels).index(stratum)
        tl = tl[np.asarray(data["strata"]) == code]
    return float(np.min(tl))


#: What a refused bootstrap bound points to on a recurrent-event model
#: with an aliased column, whose robust Wald bound is refused.
WITHOUT_ALIASED = (
    "a fit without the aliased column(s) of Z, whose default (robust) "
    "bound needs no refits"
)


def curve_draws(
    rs: Resampling,
    q: npt.NDArray,
    uses: npt.NDArray,
    on: str,
    n_boot: int,
    random_state: Any,
    curve: Callable[[Any], npt.NDArray],
    aliased: Callable[[Any], npt.NDArray],
    last: Callable[[Any], float],
    names: list | None = None,
    known: npt.NDArray | None = None,
    first: Callable[[Any], float] | None = None,
    alternative: str | None = "method='wald'",
) -> npt.NDArray:
    """The refits' ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``) at the times
    ``q``, one refit a row, a value a refit does not have ``nan`` (see the
    module). ``curve(fit)`` is a refit's cumulative hazard at ``q`` (its
    covariate rows paired with them), ``nan`` where the refit has none;
    ``aliased(fit)`` which coefficients it could not estimate, ``uses``
    (one row per time) which coefficients each time's covariates use,
    and ``last(fit)`` its last observed time. ``known`` marks the
    coefficients the model itself could not estimate: its own prediction
    takes them as 0, as each refit's does, so they are not missing, and
    not counted. ``first(fit)``, where given, is a refit's earliest entry
    (delayed entry): a time before it at which the model itself has units
    at risk (``q`` at or past ``first`` of the model, which the caller
    gives as ``first(None)``) is missing for that refit, and such refits
    are counted in one warning. ``alternative`` is the caller's bound that
    needs no refits, for the warnings (``None``: refused, for an aliased
    column, :data:`WITHOUT_ALIASED`)."""
    use = alternative or WITHOUT_ALIASED
    known = (
        np.zeros(uses.shape[1], dtype=bool)
        if known is None
        else np.asarray(known, dtype=bool)
    )
    uses = uses & ~known
    counts = np.zeros(uses.shape[1], dtype=int)
    own_first = -np.inf if first is None else first(None)
    late = np.zeros(q.size, dtype=int)

    def value(fit: Any) -> npt.NDArray:
        out = on_scale(np.asarray(curve(fit), dtype=float), on)
        off = np.asarray(aliased(fit), dtype=bool) & ~known
        counts[off] += 1
        out = np.where(np.any(uses[:, off], axis=1), np.nan, out)
        if first is not None:
            before = (q >= own_first) & (q < first(fit))
            late[before] += 1
            out = np.where(before, np.nan, out)
        return np.where(q > last(fit), np.nan, out)

    fits = bootstrap_draws(rs, value, n_boot, random_state)
    fits.warn(
        likelihood=False,
        advice=f"the resamples that fail are left out; if many are, use {use}",
    )
    kept = fits.values.shape[0]
    warn_unestimated(counts, kept, names, use)
    draws = fits.values.reshape(-1, q.size)
    if late.any():
        # (a time more than half the kept refits miss is refused by the
        # engine's rule, past_half, in the percentile interval)
        times = ", ".join(
            f"{t:g} ({k} of {kept})" for t, k in zip(q, late) if k
        )
        warnings.warn(
            "Some bootstrap refits have their earliest entry (delayed "
            "entry) after a time asked for, where no unit of theirs is at "
            "risk, so their curve is not estimated there and they are left "
            f"out of the bound there: by time, {times}. If many are, use "
            f"{use}.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return draws


def coefficient_draws(
    rs: Resampling,
    q: npt.NDArray,
    n_boot: int,
    random_state: Any,
    values: Callable[[Any], npt.NDArray],
    aliased: Callable[[Any], npt.NDArray],
    last: Callable[[Any], float],
    names: list,
    known: npt.NDArray,
) -> npt.NDArray:
    """The refits' cumulative regression functions at the times ``q``
    (an additive model's ``B`` or ``A``), ``(kept, len(q), terms)``, by
    the rules of :func:`curve_draws`: ``values(fit)`` is a refit's
    functions at ``q`` (``nan`` past where its fit stopped, and for a
    term it could not estimate, which ``aliased(fit)`` marks, one per
    term); a time past the refit's last observed time ``last(fit)`` is
    missing. A term the model itself could not estimate (``known``) is
    not counted; the others are, in one warning, by ``names``."""
    counts = np.zeros(len(names), dtype=int)
    known = np.asarray(known, dtype=bool)

    def value(fit: Any) -> npt.NDArray:
        counts[np.asarray(aliased(fit), dtype=bool) & ~known] += 1
        out = np.asarray(values(fit), dtype=float)
        return np.where((q > last(fit))[:, None], np.nan, out)

    fits = bootstrap_draws(rs, value, n_boot, random_state)
    fits.warn(
        likelihood=False,
        advice="the resamples that fail are left out; if many are, use "
        "method='wald'",
    )
    kept = fits.values.shape[0]
    warn_unestimated(counts, kept, names)
    return fits.values.reshape(kept, q.size, len(names))


def on_scale(H: npt.NDArray, on: str) -> npt.NDArray:
    """The cumulative hazard ``H`` as ``on``: ``"Hf"``, ``"sf"`` or
    ``"ff"``."""
    return {"Hf": H, "sf": np.exp(-H), "ff": -np.expm1(-H)}[on]


def warn_unestimated(
    counts: npt.NDArray,
    kept: int,
    names: list | None = None,
    use: str = "method='wald'",
) -> None:
    """One warning, where some refits could not estimate a coefficient:
    each such coefficient, with the count of the ``kept`` refits, and to
    ``use`` the caller's bound that needs no refits."""
    if not np.any(counts):
        return
    names = list(names or [])
    which = [
        f"{names[j] if j < len(names) else j} ({counts[j]})"
        for j in np.flatnonzero(counts)
    ]
    warnings.warn(
        f"Of the {kept} bootstrap refits, some could not estimate a "
        "coefficient the model estimates (in the resample its covariate "
        "does not vary, or repeats others): by "
        f"coefficient, with the count of such refits, {', '.join(which)}. "
        "Those refits are kept, and are missing (left out of the bounds) "
        "only for that coefficient and the curves at covariates that use "
        f"it. If many are, use {use}.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )
