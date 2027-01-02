"""The peaks of a mixture's likelihood: ``MixtureModel.fit(..., solve=True)``,
which looks for all of them, and what ``model.solution`` says of them.

They are found by :mod:`._mixture_search` for a family that is one place and
one spread. Another family is climbed by the mixture's own search, from the
groups at the peaks of a like family that has the quick one.

Which one is the fit
--------------------
A group that is narrow on two or three failures which happen to be close
together makes a peak, often the highest. So the fit is the highest *ordinary*
peak: one each of whose groups rests on as many failures as it has numbers of
its own, its parameters and its share (three for a Weibull). Failures at one
known age count once, as a group can close on them. The others are listed
beside it, and ``model.solution.pick`` gives a model at one of them."""

from __future__ import annotations

import copy
import warnings
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from surpyval.utils.no_maximum import estimates_only, quiet_maximum_warnings
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from . import _mixture_search as searching
from ._optima import ages_of, number_of
from .fitters.concave import family_of

if TYPE_CHECKING:
    import pandas as pd

    from surpyval.utils.surpyval_data import SurpyvalData

    from .mixture_model import MixtureModel

#: The cuts in blocks for a family that has to be climbed one start at a time
_CUTS = 9
#: Two ends of the search that are the same peak: how near their
#: log-likelihoods and their parameters are
_SAME, _NEAR = 1e-6, 1e-2


def _for_ages() -> tuple:
    from .distributions import LogNormal, Weibull

    return Weibull, LogNormal


def _for_any() -> tuple:
    from .distributions import Normal

    return (Normal,)


#: The families with the quick search that are like one for ages, or for
#: numbers of any sign
_LIKE = {"ages": _for_ages, "any": _for_any}


#: What a fitted mixture keeps of its own parameters once it is asked
FOUND_SINCE = (
    "_aic",
    "_aic_c",
    "_bic",
    "_theta_cov",
    "_lr_search",
    "_refit_bounds",
)


class MixturePeak(NamedTuple):
    """A peak of a mixture's likelihood: its weights, its parameters, how far
    its log-likelihood is ``below`` that of the fit, and the number of
    failures in the group with the ``fewest``.

    Examples
    --------
    >>> import surpyval as surv
    >>> x = [11, 12, 14, 15, 19, 70, 73, 96, 136, 166, 182, 187, 195]
    >>> model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2, solve=True)
    >>> peak = model._other_peaks[0]
    >>> peak.w.round(2), round(peak.below, 2), round(peak.fewest, 1)
    (array([0.3, 0.7]), 1.82, 3.9)
    """

    w: npt.NDArray
    params: npt.NDArray
    below: float
    fewest: float


def is_ordinary(model: MixtureModel, fewest: float) -> bool:
    """Whether every group rests on as many failures, to the nearest whole
    number, as it has parameters and a share."""
    return fewest >= model.dist.k + 0.5


def solve(model: MixtureModel, unverified: str | None) -> str | None:
    """Put ``model``, which its usual search has fitted, at the highest
    ordinary peak that is found, and keep the others. Returns why it is not at
    a peak, or ``None``, as the usual search does."""
    with quiet_maximum_warnings(), ignoring_warnings(), estimates_only():
        found = _by_one_climb(model)
        if found is None:
            found = _one_at_a_time(model, unverified is None)
    if not found:
        return unverified or "no peak was found"
    found.sort(key=lambda p: (not is_ordinary(model, p.fewest), p.below))
    _put_at(model, found[0], found[1:])
    return None


def _put_at(
    model: MixtureModel, peak: MixturePeak, others: list[MixturePeak]
) -> None:
    """Make ``peak`` the fit. The ``below`` of all are from one level."""
    model.w, model.params = np.array(peak.w), np.array(peak.params)
    with np.errstate(all="ignore"):
        model._neg_ll = float(model.neg_ll_of(model.w, model.params))
        log_r = np.asarray(model._log_resp(model.w, model.params), float)
        model._resp = np.exp(log_r - logsumexp(log_r, axis=0))
    model._other_peaks = tuple(
        p._replace(below=p.below - peak.below) for p in others
    )
    model._n_optima = 1 + len(others)
    model._fewest = peak.fewest


def _peak(model: MixtureModel, w: Any, params: Any) -> MixturePeak:
    """A peak at the package's own log-likelihood, its groups in the order of
    their medians."""
    w, params = np.asarray(w, float), np.asarray(params, float)
    with np.errstate(all="ignore"):
        middle = [number_of(lambda: model.dist.qf(0.5, *p)) for p in params]
        order = np.argsort(middle, kind="stable")
        w, params = w[order] / np.sum(w), params[order]
        height = float(model.neg_ll_of(w, params))
    return MixturePeak(w, params, height, _fewest(model, w, params))


def _fewest(model: MixtureModel, w: npt.NDArray, params: Any) -> float:
    """The failures in the group with the fewest: the sum of its shares in
    them, where those at one known age count once."""
    data = model.data
    with np.errstate(all="ignore"):
        log_r = np.asarray(model._log_resp(w, params), dtype=float)
        share = np.exp(log_r - logsumexp(log_r, axis=0))
    x = np.asarray(data.x, dtype=float)
    first = x if x.ndim == 1 else x[:, 0]
    known = (data.c == 0) & (data.n > 0)
    _, once = np.unique(first[known], return_index=True)
    counts = np.where((data.c == 1) | known, 0.0, data.n)
    counts[np.flatnonzero(known)[once]] = 1.0
    return float(np.min(np.nan_to_num(share) @ counts))


def _by_one_climb(model: MixtureModel) -> list[MixturePeak] | None:
    """The peaks by :mod:`._mixture_search`, or ``None`` where it does not
    serve the family or the data."""
    terms = searching.terms_of(model.dist, model.data)
    if terms is None:
        return None
    own = searching.place_of(model.dist, model.w, model.params)
    ends = searching.search(terms, model.m, [own] if own else []).peaks
    return [
        _peak(model, *searching.params_at(model.dist, log_w, c, b))
        for log_w, c, b in zip(*ends[:3])
    ]


def refitted(model: MixtureModel, data: SurpyvalData) -> MixtureModel | None:
    """The mixture at the peak that a climb from ``model``'s own place reaches
    on other ``data`` (a resample's); ``None`` where it reaches none."""
    terms = searching.terms_of(model.dist, data)
    own = searching.place_of(model.dist, model.w, model.params)
    if terms is None or own is None:
        return None
    end = searching.climb(terms, *own)
    if not end.peak[0]:
        return None
    out = type(model)(dist=model.dist, m=model.m)
    out.data = data
    w, params = searching.params_at(model.dist, *(v[0] for v in end[:3]))
    out.w, out.params = w / np.sum(w), params
    with np.errstate(all="ignore"):
        out._truncated = bool(np.isfinite(data.t).any())
        out._neg_ll = float(out.neg_ll_of(out.w, out.params))
    out.maximum = "not proven"
    return out


# -- a family that is climbed one start at a time -----------------------------


def _one_at_a_time(model: MixtureModel, at_a_peak: bool) -> list[MixturePeak]:
    """The peaks by the mixture's own climb, from the groups at the peaks of a
    like family and from the failures in blocks. (EM first finds fewer.)"""
    found = [_peak(model, model.w, model.params)] if at_a_peak else []
    for rows in _groups(model):
        start = _start(model, rows)
        if start is None:
            continue
        trial = _copied(model)
        trial.w, trial.params = start
        try:
            if not trial._polish() or trial._undetermined() is not None:
                continue
            if _alike(trial.params):
                continue  # (a mixture of fewer groups, whatever the shares)
            if trial._warn_if_point_mass() or trial._warn_if_lfp_limit():
                continue
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        new = _peak(model, trial.w, trial.params)
        if not any(_same(new, p) for p in found):
            found.append(new)
    return found


def _copied(model: MixtureModel) -> MixtureModel:
    """A copy, without what ``model`` keeps of its own parameters."""
    out = copy.copy(model)
    for name in FOUND_SINCE:
        out.__dict__.pop(name, None)
    return out


def _alike(params: npt.NDArray) -> bool:
    """Whether two groups have the same parameters."""
    return any(
        bool(np.all(np.abs(a - b) <= 1e-3 * np.maximum(np.abs(a), np.abs(b))))
        for a, b in searching.combinations(np.asarray(params, float), 2)
    )


def _same(one: MixturePeak, other: MixturePeak) -> bool:
    if abs(one.below - other.below) > _SAME * max(1.0, abs(one.below)):
        return False
    a = np.column_stack([one.w, one.params])
    b = np.column_stack([other.w, other.params])
    size = np.maximum(np.abs(a), np.abs(b))
    return bool(np.all(np.abs(a - b) <= _NEAR * size + 1e-300))


def _groups(model: MixtureModel) -> list[npt.NDArray]:
    """The group of each row, for every start: that with its largest share at
    each peak of a like family, then blocks of the failures in their order
    (the running units with the last)."""
    data, m, out = model.data, model.m, []
    x = np.asarray(data.x, dtype=float)
    at = x if x.ndim == 1 else np.mean(x, axis=1)
    low = np.min(np.atleast_1d(model.dist.support)[0])
    for dist in _LIKE["ages" if low >= 0 else "any"]():
        like = type(model)(dist=dist, m=m)
        like.data = data
        terms = searching.terms_of(dist, data)
        if terms is None:
            continue
        for log_w, c, b in zip(*searching.search(terms, m).peaks[:3]):
            share = like._log_resp(*searching.params_at(dist, log_w, c, b))
            out.append(np.argmax(np.nan_to_num(share, nan=-np.inf), axis=0))
    failed = np.flatnonzero((data.c != 1) & (data.n > 0))
    failed = failed[np.argsort(at[failed], kind="stable")]
    size = len(failed)
    grid = np.unique(np.linspace(0, size, _CUTS + 2).astype(int)[1:-1])
    for cut in searching.combinations(grid, m - 1):
        group = np.full(len(at), m - 1)
        group[failed] = np.searchsorted(cut, np.arange(size), side="right")
        out.append(group)
    return list({group.tobytes(): group for group in out}.values())


def _start(model: MixtureModel, group: npt.NDArray) -> tuple | None:
    """Weights and parameters from a fit of each group's rows."""
    data, params, w = model.data, [], []
    for i in range(model.m):
        rows = group == i
        if len(np.unique(data.x[rows & (data.c != 1)], axis=0)) < 2:
            return None
        try:
            one = model.dist.fit(
                x=data.x[rows], c=data.c[rows], n=data.n[rows]
            )
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None
        params.append(one.params)
        w.append(float(np.sum(data.n[rows])))
    if not np.all(np.isfinite(params)):
        return None
    return np.array(w) / np.sum(w), np.array(params, dtype=float)


# -- what is said of them -----------------------------------------------------


def settle(model: MixtureModel) -> None:
    """After the checks of a fit with ``solve=True``: its status beside the
    other peaks, and a warning where no peak is an ordinary one."""
    if model._n_optima is None or model.maximum == "no finite maximum":
        model._other_peaks, model._n_optima = (), None
        return
    # (a proof can have moved the parameters by rounding)
    model._optima_of = np.array(model.params, dtype=float)
    if any(p.below < 0 for p in model._other_peaks):
        model.maximum, model.maximum_gap = "local maximum", None
    if is_ordinary(model, model._fewest):
        return
    warnings.warn(
        "No peak was found whose groups all rest on "
        f"{model.dist.k + 1} failures or more: the smallest group rests on "
        f"{model._fewest:.1f} at this fit, the highest of the "
        f"{model._n_optima} found. Such a group says little of the units "
        "still to come. Fit "
        f"fewer than {model.m} groups, or a single {model.dist.name}, and "
        "compare their aic().",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def in_words(model: MixtureModel) -> str:
    """The number of peaks, for a print."""
    few = [p for p in model._other_peaks if not is_ordinary(model, p.fewest)]
    said = f"{model._n_optima} found"
    higher = sum(p.below < 0 for p in model._other_peaks)
    if higher:
        said += f", {higher} of them higher than the fit"
    if few:
        said += (
            f", {len(few)} of them with a group of fewer than "
            f"{model.dist.k + 1} failures"
        )
    return f"{said}, and there can be more"


def compared(model: MixtureModel, at: npt.ArrayLike | None) -> pd.DataFrame:
    """``model.solution.compare(at)``."""
    import pandas as pd

    ages, rows = ages_of(at), []
    try:
        top = -float(model.neg_ll())
    except ValueError:
        # (a model that was saved without its data, in another unit)
        top = np.nan
    fit = MixturePeak(model.w, model.params, 0.0, model._fewest)
    for peak in (fit, *model._other_peaks):
        one = model.with_params(peak.params, w=peak.w)
        row: dict[str, Any] = dict(
            zip(
                model.covariance_names,
                map(float, [*np.ravel(peak.params), *peak.w]),
            )
        )
        row["log_likelihood"] = top - peak.below
        with np.errstate(over="ignore"):
            row["relative_likelihood"] = float(np.exp(-peak.below))
        row["below_best"] = peak.below
        row["fewest_failures"] = peak.fewest
        row["ordinary"] = is_ordinary(model, peak.fewest)
        with np.errstate(all="ignore"):
            row["B10"] = number_of(lambda: one.qf(0.1))
            row["median"] = number_of(lambda: one.qf(0.5))
            row["mean"] = number_of(one.mean)
            for name, age in ages:
                row[name] = number_of(lambda: one.sf(age))
        rows.append(row)
    names = pd.Index(["fit", *range(2, len(rows) + 1)], name="optimum")
    table = pd.DataFrame(dict(zip(names, rows)), index=list(rows[0]))
    return table.set_axis(names, axis="columns")


def picked(model: MixtureModel, k: int) -> MixtureModel:
    """A copy of ``model`` at its peak number ``k`` of ``compare``, 0 for the
    fit itself."""
    out = _copied(model)
    if k == 0:
        return out
    fit = MixturePeak(model.w, model.params, 0.0, model._fewest)
    peaks = [fit, *model._other_peaks]
    new = peaks.pop(k)
    peaks.sort(key=lambda p: (not is_ordinary(model, p.fewest), p.below))
    out.w, out.params = np.array(new.w), np.array(new.params)
    out._other_peaks = tuple(
        p._replace(below=p.below - new.below) for p in peaks
    )
    out._fewest = new.fewest
    out._optima_of = np.array(new.params, dtype=float)
    if model._neg_ll is not None:
        out._neg_ll = float(model._neg_ll) + new.below
    out.maximum, out.maximum_gap = "local maximum", None
    return out
