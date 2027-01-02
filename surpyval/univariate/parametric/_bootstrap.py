"""The bootstrap bounds of a fitted univariate model (``method="bootstrap"``
and ``method="bca"`` on ``cb``, ``cs_cb``, ``quantile_cb``, ``mean_cb``,
``mrl_cb``, ``rmst_cb`` and ``param_cb``) and ``Parametric.bootstrap``.

The bootstrap is the case (unit) bootstrap, the textbook one (Efron 1979;
Efron 1981, "Censored data and the bootstrap", JASA 76; Efron &
Tibshirani 1993, ch. 13; Davison & Hinkley 1997, section 3.5): the units
are drawn with replacement, each with its time or interval, censoring,
truncation window and weight (a row of count ``n`` is ``n`` units), and
the model is refitted to each resample with its own options (offset,
``lfp``, ``zi``, fixed parameters, the estimation method and its
options). Nothing is simulated from the model, so left- and
interval-censored, truncated, weighted and discrete data are resampled
as they are (``surpyval._bootstrap``).

``method="bootstrap"`` is the percentile interval of the refits;
``method="bca"`` the BCa interval (Efron 1987; Efron & Tibshirani 1993,
ch. 14; Davison & Hinkley 1997, section 5.3), its acceleration from the
jackknife on the same units (the model refitted with each unit left
out). Neither is chosen by its coverage; both are offered.

The offset is a parameter like the others: the refits estimate it, so the
bounds include its uncertainty, which the Wald bounds (holding it at its
estimate) do not.

A limited-failure model's ``lfp_p`` and a zero-inflated model's ``f0``
have a closed edge (1, 0) where the data can put them; the fit stops a
hair short of it (``lfp_p`` at 1 - 1e-7). A refit's (and the model's)
value there is read as on the edge where moving it there, the other
parameters held, costs less than ``EDGE_DEVIANCE`` in deviance, the
threshold the likelihood-ratio bounds use for an estimate on the edge.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import (
    Refits,
    Resample,
    Resampling,
    bca_interval,
    bootstrap_draws,
    check_n_boot,
    jackknife_acceleration,
    jackknife_draws,
    kept_jackknife_fits,
    offered_alternative,
    past_half,
    percentile_interval,
    warn_jackknife,
    warn_past_half,
)
from surpyval.univariate.parametric.fitters.direct_shape import (
    DIRECT,
    rows_for,
    solve_many,
)
from surpyval.utils.no_maximum import (
    estimates_only,
    fit_anyway,
    quiet_maximum_warnings,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

#: What a refusal of ``Parametric.bootstrap`` says to use instead: the
#: draws from the covariance, which need no refits.
REFITS_INSTEAD = (
    "To carry the fit's uncertainty forward without refits, draw "
    "parameter vectors from covariance() and rebuild a model from each "
    "with with_params."
)

#: The fitting methods (``how=``) a refit repeats: a fit by one of them
#: has the bootstrap bounds (its refits by the same method), and a fit by
#: maximum likelihood has them too.
REFIT_METHODS = ("MPP", "MPS", "MSE", "MOM")

#: The bootstrap intervals, by ``method``.
KINDS = ("bootstrap", "bca")


def check_resamplable(model: Any, public: bool = False) -> None:
    """Refuse a model whose data a resample cannot be drawn from: one
    built from parameters, or restored without its data (``public``:
    worded for ``Parametric.bootstrap``)."""
    if getattr(model, "data", None) is None:
        raise ValueError(
            ("bootstrap() needs" if public else "Bootstrap bounds need")
            + " the data the model was fitted to; "
            "this model was built from parameters, or restored from a dict "
            "saved without its data (save it with to_dict(with_data=True) "
            "to keep them). "
            + (
                REFITS_INSTEAD
                if public
                else (
                    "Use method='wald'."
                    if getattr(model, "method", "MLE") == "MLE"
                    else "Refit to the data to bound it."
                )
            )
        )


def _point(model: Any) -> tuple:
    """``(gamma, *params)``, then ``lfp_p`` and ``f0`` where the model has
    them (the order of ``model.param_map`` after the offset)."""
    out = [float(model.gamma), *(float(p) for p in model.params)]
    if model.lfp:
        out.append(float(model.lfp_p))
    if model.zi:
        out.append(float(model.f0))
    return tuple(out)


#: A refit's ``lfp_p`` or ``f0`` is on its closed edge (1, 0) where moving
#: it there, the other parameters held, costs less than this in deviance.
EDGE_DEVIANCE = 1e-3


def _log_likelihood(m: Any, rows: dict) -> float:
    """The log-likelihood of the data ``rows`` (``x`` as ``(n, 2)``
    intervals, ``c``, ``n``, ``t``, and ``w``) under ``m``: each row the
    probability of what was seen within its truncation window ``(tl,
    tr]``, over that of the window -- the density at an exact time, ``F(tr)
    - F(x)`` right censored, ``F(x) - F(tl)`` left censored, ``F(xr) -
    F(xl)`` for an interval -- times its count and weight; the density of
    a failure at 0 under a zero-inflated model is its mass there, as the
    fit takes it."""
    xl, xr = rows["x"][:, 0], rows["x"][:, 1]
    c, t = rows["c"], rows["t"]
    with np.errstate(all="ignore"):
        lo = np.where(np.isfinite(t[:, 0]), m.ff(np.nan_to_num(t[:, 0])), 0.0)
        hi = np.where(np.isfinite(t[:, 1]), m.ff(np.nan_to_num(t[:, 1])), 1.0)
        ll = np.select(
            [c == 0, c == 1, c == -1],
            [
                np.log(m.df(xl)),
                np.log(hi - m.ff(xl)),
                np.log(m.ff(xr) - lo),
            ],
            np.log(m.ff(xr) - m.ff(xl)),
        )
        ll = ll - np.log(hi - lo)
        return float(np.sum(rows["n"] * rows["w"] * ll))


def _at_edges(refit: Any, rows: dict) -> tuple:
    """``refit``'s :func:`_point` with its ``lfp_p`` at 1 and its ``f0``
    at 0 where the data ``rows`` put them there (``EDGE_DEVIANCE``)."""
    out = list(_point(refit))
    k = 1 + len(refit.params)
    edges = []
    if refit.lfp:
        edges.append((k, "lfp_p", 1.0))
        k += 1
    if refit.zi:
        edges.append((k, "f0", 0.0))
    if not edges:
        return tuple(out)
    ll_hat = _log_likelihood(refit, rows)
    for idx, name, edge in edges:
        if out[idx] == edge:
            continue
        extras = dict(refit.extras)
        extras[name] = edge
        try:
            at_edge = refit.dist.from_params(list(refit.params), **extras)
        except ValueError:
            continue
        if 2.0 * (ll_hat - _log_likelihood(at_edge, rows)) < EDGE_DEVIANCE:
            out[idx] = edge
    return tuple(out)


def _at_limits(refit: Any, point: tuple) -> tuple:
    """``point``, ``refit``'s :func:`_point`, with each parameter its fit
    found running off (Newton's test along its profile, the one that
    makes its ``maximum`` "no finite maximum"; ``refit._runaway``) as
    ``nan``: where its fit found any parameter running off, every one
    (a distribution's parameter is not a covariate coefficient, and no
    source defines the limit of a run-off along it), so that refit has no
    value of any, rather than the point its search stopped at, which
    depends on the search's tolerance (#1684)."""
    limits = getattr(refit, "_runaway", None) or {}
    if not limits:
        return point
    out = list(point)
    for name, limit in limits.items():
        out[_point_index(refit, name)] = float(limit)
    return tuple(out)


def _point_index(model: Any, name: str) -> int:
    """The position of the parameter ``name`` in :func:`_point`."""
    if name == "gamma":
        return 0
    if name in model.dist.param_map:
        return 1 + model.dist.param_map[name]
    k = 1 + len(model.params)
    if name == "lfp_p":
        return k
    return k + int(bool(model.lfp))


def _fixed(model: Any) -> dict:
    """The parameters the user fixed at fit time, by name, at their
    values."""
    names = {i: name for name, i in model.param_map.items()}
    point = _point(model)
    return {
        names[i]: point[_point_index(model, names[i])]
        for i in sorted(model._user_fixed_idx())
    }


#: The same under a name that the proofs import
held_parameters = _fixed


def _method_options(model: Any) -> dict:
    """The estimation method a refit uses: the model's own, with its
    probability-plotting options for an MPP fit, and its known hazard
    ratio."""
    how = getattr(model, "method", "MLE")
    out: dict[str, Any] = {}
    if getattr(model, "hr", 1.0) != 1:
        out["hr"] = model.hr
    if how not in REFIT_METHODS:
        return out
    out["how"] = how
    if how == "MPP":
        info = getattr(model, "fitting_info", None) or {}
        # (a model that does not say, saved by an old version, was fitted to
        # the default of its time)
        out["heuristic"] = "Nelson-Aalen"
        for key in ("heuristic", "rr", "on_d_is_0", "turnbull_estimator"):
            if key in info:
                out[key] = info[key]
        # (Turnbull's, where the fit read it as the formula it comes to: a
        # resample that settles no such curve is then refused, as the data
        # would be)
        out["heuristic"] = info.get("heuristic_asked", out["heuristic"])
    return out


def _refit_options(model: Any) -> tuple:
    """``(fixed, init)`` of a refit of ``model``: its user-fixed
    parameters, and a start at its estimate in the fit's own order (the
    offset, the parameters, then ``lfp_p`` and ``f0``, each of those kept
    inside (0, 1) as the fit's default start is: on the edge the
    optimiser's transform of it is infinite)."""
    fixed = _fixed(model) or None
    extras = list(_point(model)[1 + len(model.params) :])
    init = np.array(
        ([model.gamma] if model.offset else [])
        + list(model.params)
        + [float(np.clip(v, 1e-3, 0.999)) for v in extras],
        dtype=float,
    )
    if fixed:
        free = [
            i
            for name, i in sorted(
                model.param_map.items(), key=lambda kv: kv[1]
            )
            if name not in fixed
        ]
        init = init[free]
    return fixed, init


def _rows(model: Any) -> dict:
    """The model's data as rows: ``x`` as ``(n, 2)`` intervals (an exact
    time ``[x, x]``), ``c``, ``n``, ``t`` as ``(n, 2)`` windows and ``w``
    (1 without weights; with weights, scaled to sum to the units, as the
    fit uses them, so that the refits do not depend on their scale)."""
    data = model.data
    x = np.asarray(data["x"], dtype=float)
    if x.ndim == 1:
        x = np.column_stack([x, x])
    n = np.asarray(data["n"], dtype=float)
    w = data.get("w") if getattr(model, "weighted", False) else None
    if w is None:
        w = np.ones(n.size)
    else:
        w = np.asarray(w, dtype=float)
        w = w * (n.sum() / np.sum(n * w))
    return {
        "x": x,
        "c": np.asarray(data["c"], dtype=int),
        "n": n,
        "t": np.asarray(data["t"], dtype=float).reshape(-1, 2),
        "w": w,
    }


@dataclass
class _Fit:
    """A refit and its :func:`_point`, an edge read on its resample."""

    model: Any
    point: tuple

    @property
    def maximum(self) -> Any:
        return self.model.maximum

    @property
    def law(self) -> Any:
        """A model with the refit's parameters, for a function of them."""
        return self.model


class _Solved:
    """A refit whose parameters are known without a fit
    (:func:`_solved_together`): the best there are. The whole model, with
    its data and its standard errors, is fitted when it is asked for."""

    maximum = "verified"

    def __init__(self, parent: Any, resample: Resample, params: Any) -> None:
        self._parent, self._resample = parent, resample
        self.point = (0.0, *(float(p) for p in params))
        self._model: Any = None

    @property
    def law(self) -> Any:
        return self._parent.with_params(self.point[1:])

    @property
    def model(self) -> Any:
        if self._model is None:
            with (
                ignoring_warnings(),
                np.errstate(all="ignore"),
                fit_anyway(),
            ):
                fit = resampling(self._parent).refit(self._resample).model
            # (the same but for the last digit, by the order of the sums)
            fit.params = np.array(self.point[1:])
            self._model = fit
        return self._model


#: The most rows of which the refits are worked out together, without a late
#: entry and with one: with more, one after another takes no longer
_MOST_ROWS = (100_000, 5_000)


def _solved_together(
    model: Any, rows: dict, refit: Callable[[Resample], Any]
) -> Callable[[list], list] | None:
    """The refits of a list of resamples of ``model``'s ``rows``, worked out
    at once (``fitters.direct_shape``), ``None`` for each that has to be
    fitted; or ``None`` where ``model`` itself was not solved that way, or
    its rows are not what that takes.

    Resamples with the same counts get the same numbers, and one that is the
    data themselves those of ``refit``, the fit's own: the BCa bounds count
    the refits that are exactly level with the fit, of which a small sample
    has many, and one that is a last digit off would count as above or below
    it."""
    if (
        getattr(model, "optimizer", None) != DIRECT
        # (it is the likelihood that is solved)
        or model.method != "MLE"
        or getattr(model, "weighted", False)
        # (some of these are solved for too, and not by ``solve_many``)
        or model.offset
        or model.lfp
        or model.zi
        or model.hr != 1
        or model._user_fixed_idx()
        or not np.array_equal(rows["x"][:, 0], rows["x"][:, 1])
    ):
        return None
    x, c, t = rows["x"][:, 0], rows["c"], rows["t"]
    read = rows_for(model.dist, x, c, t)
    if read is None:
        return None
    # (with a late entry each row has two ages, and there are more looks)
    late = bool(np.any(np.isfinite(read.long)))
    if len(x) > _MOST_ROWS[late]:
        return None
    own: list = []

    def solved(resamples: list) -> list:
        first: dict[bytes, int] = {}
        where = np.array(
            [
                first.setdefault(r.counts.tobytes(), len(first))
                for r in resamples
            ]
        )
        each = np.unique(where, return_index=True)[1]
        counts = np.array([resamples[int(i)].counts for i in each])
        found = solve_many(model.dist, x, c, counts, t)
        itself = np.all(counts == rows["n"], axis=1)
        for i in np.flatnonzero(itself & np.isfinite(found[:, 0])):
            if not own:
                own.append(refit(resamples[int(np.argmax(where == i))]).point)
            found[i] = own[0][1:]
        found = found[where]
        return [
            None if np.isnan(params[0]) else _Solved(model, each, params)
            for each, params in zip(resamples, found)
        ]

    return solved


def resampling(model: Any, public: bool = False) -> Resampling:
    """The case bootstrap of ``model``: its rows' units drawn with
    replacement and the model refitted to each resample."""
    check_resamplable(model, public)
    rows = _rows(model)
    weighted = getattr(model, "weighted", False)
    truncated = bool(np.isfinite(rows["t"]).any())
    fixed, init = _refit_options(model)
    if getattr(model, "_at_an_end", ""):
        # (no place to start a search from)
        init = None
    options = _method_options(model)

    def refit(resample: Resample) -> _Fit:
        keep = resample.counts > 0
        sample = {k: v[keep] for k, v in rows.items()}
        sample["n"] = resample.counts[keep].astype(float)
        kwargs: dict[str, Any] = {"c": sample["c"], "n": sample["n"]}
        if truncated:
            kwargs["tl"] = sample["t"][:, 0]
            kwargs["tr"] = sample["t"][:, 1]
        if weighted:
            kwargs["w"] = sample["w"]
        with quiet_maximum_warnings(), estimates_only():
            fit = model.dist.fit(
                sample["x"],
                offset=model.offset,
                lfp=model.lfp,
                zi=model.zi,
                fixed=fixed,
                # From the estimate: each resample's maximum is within
                # sampling error of it
                init=init,
                **options,
                **kwargs,
            )
        return _Fit(fit, _at_limits(fit, _at_edges(fit, sample)))

    return Resampling(
        rows["n"], refit, refit_many=_solved_together(model, rows, refit)
    )


def refits(
    model: Any, n_boot: Any, random_state: Any, public: bool = False
) -> Refits:
    """The bootstrap refits of ``model``: drawn, or those kept on the
    model for this ``n_boot`` and integer ``random_state`` while its
    parameters are as they are (``random_state=None`` or a ``Generator``
    draws afresh each time, from that stream). Each kept refit's value is
    its :func:`_point`, an edge read on its own resample."""
    n_boot = check_n_boot(n_boot)
    point = _point(model)
    key = None
    if isinstance(random_state, (int, np.integer)) and not isinstance(
        random_state, bool
    ):
        key = (n_boot, int(random_state))
        kept = getattr(model, "_bootstrap_refits", None)
        if kept is not None and key in kept and kept[key][0] == point:
            return kept[key][1]
    rs = resampling(model, public)
    # (at an end of the parameter's range ``_warn`` says that the bounds are
    # the estimate itself)
    end = bool(getattr(model, "_at_an_end", ""))
    out = bootstrap_draws(rs, lambda f: f.point, n_boot, random_state, end)
    if key is not None:
        if getattr(model, "_bootstrap_refits", None) is None:
            model._bootstrap_refits = {}
        model._bootstrap_refits[key] = (point, out)
    return out


def _jackknife(model: Any) -> list:
    """The jackknife refits of ``model`` (:func:`jackknife_fits`), kept on
    the model, beside its bootstrap refits, while its parameters are as
    they are; a count of its failed refits is warned on every use."""
    point = _point(model)
    kept = getattr(model, "_bootstrap_refits", None)
    if (
        kept is not None
        and "jackknife" in kept
        and kept["jackknife"][0] == point
    ):
        warn_jackknife(kept["jackknife"][1])
        return kept["jackknife"][1]
    fits = kept_jackknife_fits(resampling(model))
    if getattr(model, "_bootstrap_refits", None) is None:
        model._bootstrap_refits = {}
    model._bootstrap_refits["jackknife"] = (point, fits)
    fits.warn()
    return fits


#: What a bootstrap of a Uniform fit warns (the maintainer, 10 Dec 2026),
#: before the bound to use instead (:func:`_uniform_warning`).
UNIFORM_WARNING = (
    "The case bootstrap is inconsistent at a Uniform's ends (Bickel and "
    "Freedman, 1981): the estimates of a and b are the sample's minimum "
    "and maximum, a resample repeats each in about 63% of draws, so the "
    "refits never spread past them, and even the bounds of central "
    "quantities (the median, the restricted mean) cover less than their "
    "level at any sample size. "
)


#: The bound methods a Uniform's exact interval is built for (``cb`` on
#: ``sf``, ``ff`` and ``Hf`` alone).
_UNIFORM_EXACT = ("cb", "quantile_cb", "mean_cb", "param_cb")


def _uniform_warning(
    model: Any, name: str | None, alternative: str | None
) -> str:
    """:data:`UNIFORM_WARNING` with what to use on this fit: the exact
    bound of its bound method ``name`` (``None`` where none is built), on
    complete unweighted data fitted by maximum likelihood, and
    ``alternative`` (:func:`_alternative`'s); where it has neither, a fit
    by maximum likelihood, for data that one takes."""
    from . import _exact

    def complete(method: str) -> None:
        _exact._complete(model, "cb")

    def check(method: str) -> None:
        model._bound_kind(name, method, bootstrap=True)
        complete(method)

    exact = None
    if name in _UNIFORM_EXACT:
        exact = offered_alternative(check, ("exact",))
    if exact is not None:
        exact += " (complete data, fitted by maximum likelihood)"
    named = " or ".join(filter(None, [exact, alternative]))
    if named:
        return UNIFORM_WARNING + f"Use {named}."
    out = UNIFORM_WARNING + "This fit has no bound that needs no refits"
    if model.method != "MLE" and offered_alternative(complete, ("lr",)):
        # (a Uniform's maximum likelihood has no bound with a censored row)
        out += ": refit by maximum likelihood (how='MLE') for one"
    return out + "."


def _estimated_offset(model: Any) -> bool:
    return bool(getattr(model, "offset", False)) and not (
        model._is_fixed_param("gamma")
    )


def _offset_warning(
    model: Any, fits: Refits, alternative: str | None
) -> str | None:
    """What a bootstrap of a fit with an estimated offset warns (as a
    Uniform's, the maintainer, 11 Dec 2026, #1716): the case bootstrap is
    inconsistent at a threshold, whose estimate behaves as the sample's
    first failure (Bickel and Freedman, 1981, section 6); with how many
    refits put the offset beyond the data's first failure, and the bound
    to use instead (``alternative``, :func:`_alternative`'s). ``None`` for
    a model without an offset, or with it held fixed."""
    if not _estimated_offset(model):
        return None
    first = model.bounds[model.param_map["gamma"]][1]
    beyond = sum(
        1
        for fit in fits.fits
        if first is not None and float(fit.model.gamma) > float(first)
    )
    return (
        "The case bootstrap is inconsistent at an offset (Bickel and "
        "Freedman, 1981, section 6): the offset's estimate behaves as the "
        "sample's first failure, a resample leaves that failure out in "
        "about 37% of draws, and "
        f"{beyond} of the {len(fits.fits)} refits put the offset beyond "
        f"the data's first failure ({float(first):.6g}), where no offset "
        "is possible for these data; the bounds, the offset's above all, "
        "may cover less than their level. Fix the offset with "
        "fixed={'gamma': value}"
        + (f", or use {alternative}." if alternative else ".")
    )


def _instead(alternative: str | None) -> str:
    """What to use for a parameter the bootstrap has too few values of:
    ``alternative``, the bound that needs no refits which the fit offers,
    where it has one, or the parameter fixed."""
    if alternative is None:
        return (
            "a fit with the parameter fixed (fixed=), where the model allows"
        )
    return (
        f"{alternative}, or fix the parameter (fixed=) where the model allows"
    )


def _alternative(
    model: Any, name: str, parameter: str | None = None
) -> str | None:
    """The bounds that need no refits which ``model`` offers for its bound
    method ``name`` (of the parameter ``parameter``, for ``param_cb``),
    for the bootstrap's warnings (#1949, #2010): the likelihood-ratio bound
    (or, on a probability-plotting fit, the pivotal one), each where the
    model's own checks accept it; else the Wald bound, where they do (a
    weighted fit's, from the robust covariance); else none, as on a fit
    by MPS, MSE or MOM, which has the bootstrap's bounds alone. With an
    estimated offset the likelihood-ratio bound can be ``nan``, which only
    asking for it tells, so it is named with that said; and where such a
    fit has no finite maximum (the likelihood grows without bound as the
    offset nears the first failure) none is named: the likelihood ratio is
    refused there, and a Wald bound is about a meaningless estimate."""
    from . import _offset_wald

    if _estimated_offset(model) and model.maximum == "no finite maximum":
        return None

    def check(method: str) -> None:
        if method != "pivotal":
            # (the pivotal bound is a probability-plotting fit's own)
            model._refuse_unbounded_fit(method)
        model._refuse_weighted_method(method, bootstrap=True)
        model._refuse_hr_bound(name, method)
        model._bound_kind(name, method, bootstrap=True)
        if method == "wald":
            # The two refusals the Wald bound itself makes: no covariance
            # (a Uniform), and an offset whose Wald bound is not regular
            # or not built (a weighted fit's)
            if not model._has_core_covariance():
                raise model._no_covariance_error()
            why = _offset_wald.refusal(model) if parameter == "gamma" else None
            if why is not None:
                raise ValueError(why)

    found = offered_alternative(check, ("lr", "pivotal")) or (
        offered_alternative(check, ("wald",))
    )
    if found == "method='lr'" and _estimated_offset(model):
        return (
            "method='lr' (on some fits with an estimated offset it is nan, "
            "with a warning)"
        )
    return found


def missing_note(name: str, missing: int, alternative: str | None) -> str:
    """The part of the refits' one warning about the refits that have no
    value of the parameter ``name``: their run-off has no limit defined
    for it (#1684)."""
    return (
        f". In {missing} of the refits the run-off has no limit defined "
        f"for {name}, so they have no value of {name} and are left out of "
        f"its bound: for {name}, use {_instead(alternative)}"
    )


def refused_past_half(
    name: str, missing: int, kept: int, bound: str, alternative: str | None
) -> npt.NDArray | None:
    """The bound on the parameter ``name`` when the engine's rule refuses
    it (:func:`surpyval._bootstrap.past_half`: more than half of the
    ``kept`` refits have no value of it, ``missing``), ``nan`` with its
    warning, which says to use ``alternative`` (:func:`_instead`); else
    ``None``."""
    if not past_half([missing], kept)[0]:
        return None
    warn_past_half([missing], kept, 1, _instead(alternative), name)
    return np.full(2 if bound == "two-sided" else 1, np.nan)


def _warn(
    model: Any,
    fits: Refits,
    alternative: str | None,
    public: bool = False,
    note: str = "",
    name: str | None = "cb",
) -> None:
    """One warning about the refits: that the model itself has no finite
    maximum, so its refits gather about a meaningless estimate, or what
    happened to them (:meth:`Refits.warn`); and, for a Uniform or a fit
    with an estimated offset, that the case bootstrap is inconsistent at
    its ends (:func:`_uniform_warning`, :func:`_offset_warning`). The
    bound they say to use instead is ``alternative``
    (:func:`_alternative`'s), and ``name`` the bound method
    (:func:`_uniform_warning`'s).
    """
    if model.dist.name == "Uniform":
        warnings.warn(
            _uniform_warning(model, name, alternative),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    offset = _offset_warning(model, fits, alternative)
    if offset is not None:
        warnings.warn(offset, UserWarning, stacklevel=caller_stacklevel())
    if model.maximum == "no finite maximum":
        measure = (
            "product of spacings" if model.method == "MPS" else "likelihood"
        )
        warnings.warn(
            f"This model's {measure} has no finite maximum (as its fit "
            "warned), so the bootstrap "
            + (
                "refits are of a fit with no estimate: their spread is not "
                "the uncertainty of the fit."
                if public
                else "bounds are about a meaningless estimate. They are not "
                "a confidence bound" + note + "."
            ),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return
    end = getattr(model, "_at_an_end", "")
    if end:
        # (every row allows the first value, so every resample does)
        use = (
            f": use {alternative}, which needs no refits"
            if alternative
            else ""
        )
        warnings.warn(
            f"The maximum of this model's likelihood is at {end}, the end of "
            "its range, and so is that of every resample: the bootstrap "
            + (
                "refits do not spread, which says nothing of the uncertainty "
                "of the fit"
                if public
                else "bounds are the estimate itself, and not a confidence "
                "bound" + note
            )
            + use
            + ".",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
        return
    compare = (
        f", and compare them with {alternative}, which needs no refits"
        if alternative
        else ""
    )
    fits.warn(
        what="refits' spread" if public else "bounds",
        advice=(
            "their spread is a rough guide to its uncertainty"
            if public
            else "treat the bounds as rough" + compare
        )
        + note,
    )


def _bounds(
    model: Any,
    kind: str,
    value: Callable[[Any], npt.ArrayLike],
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    name: str,
    exact: bool = True,
) -> npt.NDArray:
    """The ``kind`` interval (``"bootstrap"``, the percentile interval, or
    ``"bca"``) of ``value(m)``, a function of a model with one value per
    query point, over the refits of ``model``, about its value at
    ``model``, for its bound method ``name`` (``exact`` false for a
    function ``name`` has no exact bound of)."""
    fits = refits(model, n_boot, random_state)
    alternative = _alternative(model, name)
    _warn(model, fits, alternative, name=name if exact else None)
    est = np.asarray(value(model), dtype=float)
    draws = np.empty((len(fits.fits),) + est.shape)
    with np.errstate(all="ignore"):
        for i, fit in enumerate(fits.fits):
            draws[i] = np.reshape(np.asarray(value(fit.law), float), est.shape)
    if kind == "bootstrap":
        return percentile_interval(
            draws, alpha_ci, bound, est, alternative=alternative
        )
    jack, weights = jackknife_draws(
        resampling(model),
        lambda f: np.ravel(value(f.law)),
        _jackknife(model),
    )
    a = jackknife_acceleration(jack, weights)
    return bca_interval(
        draws, est, a.reshape(-1), alpha_ci, bound, alternative
    )


def cb_bootstrap(
    model: Any,
    x: npt.NDArray,
    on: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``cb(method=kind)``: the bounds of ``on`` at each ``x`` over the
    refits. Those on ``sf``, ``ff`` and ``Hf`` are one interval, on the
    cumulative hazard (each is a decreasing or increasing function of
    it, which both intervals carry through)."""
    on = {"R": "sf", "F": "ff"}.get(on, on)
    t = np.asarray(x, dtype=float)
    fn = {"sf": "Hf", "ff": "Hf"}.get(on, on)
    side = bound
    if on == "sf" and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]
    cb = _bounds(
        model,
        kind,
        lambda m: getattr(m, fn)(t),
        alpha_ci,
        side,
        n_boot,
        random_state,
        "cb",
        exact=fn == "Hf",
    )
    if on == "sf":
        if bound == "two-sided":
            cb = cb[..., ::-1]
        with np.errstate(over="ignore"):
            return np.exp(-cb)
    if on == "ff":
        with np.errstate(over="ignore"):
            return -np.expm1(-cb)
    return cb


def quantile_cb_bootstrap(
    model: Any,
    p: npt.NDArray,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``quantile_cb(method=kind)``: the bounds of the refits' quantiles
    ``qf(p)``. A discrete model's refits' quantiles are whole numbers, and
    its bounds are read outward onto them (the lower down, the upper up),
    as its other quantile bounds are: the levels' interpolation between
    refits is not a value the quantile takes."""
    out = _bounds(
        model,
        kind,
        lambda m: m.qf(p),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        "quantile_cb",
    )
    if not model.dist.discrete:
        return out
    if bound == "two-sided":
        return np.stack([np.floor(out[..., 0]), np.ceil(out[..., 1])], -1)
    return np.floor(out) if bound == "lower" else np.ceil(out)


def mrl_cb_bootstrap(
    model: Any,
    x: npt.NDArray,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``mrl_cb(method=kind)``: the bounds of the refits' mean residual
    lives ``mrl(x)``."""
    return _bounds(
        model,
        kind,
        lambda m: m.mrl(x),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        "mrl_cb",
    )


def rmst_cb_bootstrap(
    model: Any,
    tau: npt.NDArray,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``rmst_cb(method=kind)``: the bounds of the refits' restricted
    means to each ``tau``."""
    return _bounds(
        model,
        kind,
        lambda m: m._rmst_values(tau),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        "rmst_cb",
    )


def cs_cb_bootstrap(
    model: Any,
    x: npt.NDArray,
    given: npt.NDArray,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``cs_cb(method=kind)``: the bounds of the refits' cumulative hazard
    over each window, ``Hf(given + x) - Hf(given)``, as ``(len(x), k)``
    rows (``k`` is 2 two-sided, else 1). The conditional survival and
    failure probability are monotone in it, so their intervals are its
    own carried through ``exp(-.)`` and ``1 - exp(-.)``, as
    :func:`cb_bootstrap` carries the cumulative hazard's."""
    ends = np.concatenate([given, given + x])

    def window(m: Any) -> npt.NDArray:
        H = np.asarray(m.Hf(ends), dtype=float)
        return H[x.size :] - H[: x.size]

    out = _bounds(
        model, kind, window, alpha_ci, bound, n_boot, random_state, "cs_cb"
    )
    return np.reshape(out, (x.size, -1))


def mean_cb_bootstrap(
    model: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> Any:
    """``mean_cb(method=kind)``: the bounds of the refits' means. A refit
    with a limited failure population (``lfp_p < 1``) has an infinite
    mean, its value in that resample, and enters at ``inf``."""
    out = _bounds(
        model,
        kind,
        lambda m: [m.mean()],
        alpha_ci,
        bound,
        n_boot,
        random_state,
        "mean_cb",
    )
    return out[0]


def param_cb_bootstrap(
    model: Any,
    name: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    kind: str = "bootstrap",
) -> npt.NDArray:
    """``param_cb(method=kind)``: the bounds of the refits' parameter
    ``name`` -- the offset ``gamma``, a limited-failure model's ``lfp_p``
    and a zero-inflated one's ``f0`` among them, each read on its edge
    where the data put it there. A parameter fixed at fit time is known:
    its interval is its value."""
    valid = (
        (["gamma"] if model.offset else [])
        + list(model.dist.parameter_names)
        + (["lfp_p"] if model.lfp else [])
        + (["f0"] if model.zi else [])
    )
    if name == "gamma" and not model.offset:
        raise ValueError("'gamma' is only estimated for offset models")
    if name not in valid:
        raise ValueError(
            f"Unknown parameter {name!r}; expected one of {valid}"
        )
    idx = _point_index(model, name)
    if model._is_fixed_param(name):
        value = _point(model)[idx]
        return np.array([value, value] if bound == "two-sided" else [value])
    fits = refits(model, n_boot, random_state)
    draws = fits.values.reshape(len(fits.fits), len(_point(model)))
    draws = draws[:, idx][:, None]
    # A refit with no value of this parameter (its fit ran off, #1684):
    # left out of its bound alone, counted, and refused past half
    missing = int(np.sum(np.isnan(draws[:, 0])))
    alternative = _alternative(model, "param_cb", name)
    # Past half the refusal says the count, once, after the refits' own
    # warning; below half that warning counts them.
    past = bool(past_half([missing], draws.shape[0])[0])
    _warn(
        model,
        fits,
        alternative,
        note=(
            missing_note(name, missing, alternative)
            if missing and not past
            else ""
        ),
        name="param_cb",
    )
    refused = refused_past_half(
        name, missing, draws.shape[0], bound, alternative
    )
    if refused is not None:
        return refused
    draws = draws[~np.isnan(draws[:, 0])]
    est = np.array([_at_edges(model, _rows(model))[idx]])
    if kind == "bootstrap":
        cb = percentile_interval(
            draws,
            alpha_ci,
            bound,
            est,
            alternative=alternative,
            left_out=missing,
        )
    else:
        jack, weights = jackknife_draws(
            resampling(model), lambda f: [f.point[idx]], _jackknife(model)
        )
        a = jackknife_acceleration(jack, weights)
        cb = bca_interval(draws, est, a, alpha_ci, bound, alternative, missing)
    return np.atleast_1d(cb[0])


@dataclass
class ParametricBootstrap:
    """
    The bootstrap refits of a fitted parametric model, from its
    ``bootstrap`` method (``Parametric.bootstrap``): the same model
    refitted to ``n_boot`` resamples of its data, the ones behind its
    ``method="bootstrap"`` bounds.

    Attributes
    ----------
    models : list of Parametric
        The refitted models, one per kept refit, each fitted with the
        model's own options (offset, ``lfp``, ``zi``, fixed parameters).
        Where ``params`` could be worked out without them (a Weibull, a
        Gumbel or a Gompertz on failures and running units, watched from the
        start or from a later age on) the list is made when it is first
        asked for.
    params : numpy array
        ``(n_kept, len(names))``: each kept refit's parameters in the
        order of ``names``, the model's ``covariance_names``, so
        ``model.with_params(params[i], gamma=gamma[i])`` rebuilds refit
        ``i``'s predictions.
    gamma : numpy array or None
        Each kept refit's offset, for a model fitted with
        ``offset=True`` (the offset is not in the covariance, so not in
        ``params``); ``None`` otherwise.
    names : list of str
        The names of the columns of ``params``.
    n_boot : int
        The number of refits asked for.
    failed : int
        The refits whose fit raised; they are left out, so
        ``len(models) == n_boot - failed``; but refits that are all of one
        and the same resample are one model, with a warning.
    no_estimate : int
        Of the ``failed``, the resamples whose likelihood has no maximum
        at all (no failures, or one failure time that explains every
        row, say), which the fit refuses; the bounds leave them out too,
        and say how many.
    no_maximum : int
        The kept refits whose likelihood had no finite maximum (kept with
        their own estimates here; ``param_cb`` reads the parameters
        their fits found running off as missing, #1684).
    unverified : int
        The kept refits whose search did not reach a verified maximum.

    Examples
    --------
    >>> import surpyval as surv
    >>> x = [12, 25, 31, 40, 48, 60, 66, 75, 90, 110]
    >>> boot = surv.Weibull.fit(x).bootstrap(50, random_state=1)
    >>> boot.names, boot.params.shape, boot.failed
    (['alpha', 'beta'], (50, 2), 0)
    >>> sorted(boot.to_dict())[:3]
    ['failed', 'gamma', 'n_boot']
    """

    models: list
    params: npt.NDArray
    gamma: npt.NDArray | None
    names: list
    n_boot: int
    failed: int
    no_maximum: int
    unverified: int
    no_estimate: int = 0

    def __getattr__(self, name: str) -> Any:
        # (asked only for what is not there: the ``models`` of refits that
        # :func:`bootstrap` has left to be fitted in full)
        if name == "models":
            held = self.__dict__
            fits = held.get("_fits")
            if fits is not None:
                # (the refits are let go of only when the list is there: a
                # look can be interrupted, and threads can look at once)
                held.setdefault("models", [fit.model for fit in fits])
                held.pop("_fits", None)
            if name in held:
                return held[name]
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __len__(self) -> int:
        return len(self.params)

    def __repr__(self) -> str:
        return (
            f"ParametricBootstrap(n_boot={self.n_boot}, "
            f"kept={len(self)}, failed={self.failed}, "
            f"names={self.names!r})"
        )

    def to_dict(self) -> dict:
        """The refits' parameters and counts as a dict of native Python
        values, strict JSON (an infinite or missing number is written as
        ``None`` and recorded under ``"non_finite"``). The refitted models
        are not included: ``model.with_params(row, gamma=g)`` rebuilds
        each one's predictions from its row.

        Examples
        --------
        >>> import json
        >>> import surpyval as surv
        >>> x = [12, 25, 31, 40, 48, 60, 66, 75, 90, 110]
        >>> d = surv.Weibull.fit(x).bootstrap(20, random_state=1).to_dict()
        >>> d["result"], d["names"], len(d["params"])
        ('ParametricBootstrap', ['alpha', 'beta'], 20)
        >>> isinstance(json.dumps(d, allow_nan=False), str)
        True
        """
        from surpyval.serialisation import encode_non_finite, to_native

        out: dict = {
            "result": type(self).__name__,
            "names": list(self.names),
            "params": to_native(np.asarray(self.params, dtype=float)),
            "gamma": (
                None
                if self.gamma is None
                else to_native(np.asarray(self.gamma, dtype=float))
            ),
            "n_boot": int(self.n_boot),
            "failed": int(self.failed),
            "no_maximum": int(self.no_maximum),
            "unverified": int(self.unverified),
            "no_estimate": int(self.no_estimate),
        }
        return encode_non_finite(out)


def bootstrap(model: Any, n_boot: Any, random_state: Any) -> Any:
    """``Parametric.bootstrap``: the refits :func:`refits` draws for the
    bounds (the same ones, for the same ``n_boot`` and integer
    ``random_state``), with each kept refit's own estimates in the order
    of ``covariance_names`` -- not moved onto an edge, as the bounds'
    values are, so that ``with_params`` of a row is that refit. Refused
    where the data are not independent draws (a sensitivity test's
    sequential design, ``_bootstrap_refusal``), and of a Uniform fitted to
    censored rows, which has no bound of any kind."""
    why = getattr(model, "_bootstrap_refusal", None)
    if why is not None:
        raise ValueError(
            f"bootstrap() is refused on this fit: {why}. {REFITS_INSTEAD}"
        )
    if model._is_solved_uniform():
        from .fitters.direct_uniform import NO_BOUND

        raise ValueError(f"bootstrap() is refused on this fit: {NO_BOUND}.")
    fits = refits(model, n_boot, random_state, public=True)
    _warn(model, fits, _alternative(model, "cb"), public=True)
    names = list(model.covariance_names)
    params = np.array(
        [
            (f.point[1:] if isinstance(f, _Solved) else f.model._estimates())
            for f in fits.fits
        ],
        dtype=float,
    ).reshape(len(fits.fits), len(names))
    gamma = (
        np.array([float(f.model.gamma) for f in fits.fits], dtype=float)
        if model.offset
        else None
    )
    out = ParametricBootstrap(
        models=[],
        params=params,
        gamma=gamma,
        names=names,
        n_boot=fits.n_boot,
        failed=fits.failed + fits.no_estimate,
        no_maximum=fits.no_maximum,
        unverified=fits.unverified,
        no_estimate=fits.no_estimate,
    )
    if any(isinstance(fit, _Solved) for fit in fits.fits):
        del out.models
        out.__dict__["_fits"] = fits.fits
    else:
        out.models = [fit.model for fit in fits.fits]
    return out
