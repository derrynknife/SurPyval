"""The optima of the likelihood that a one-sample fit maximised, for its
``model.solution`` (``surpyval.utils.solution``): how many there are, as far as
that is known, and what each says of the life.

A number is known in two ways, which are kept apart: a theorem says that there
is one peak at most; or a search found that many, which says nothing of
others, and is never called the number there are."""

import re
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.special import chdtri

from surpyval.utils.maximum_check import (
    asked,
    existence,
    measure_of,
    only_own_laws,
)
from surpyval.utils.no_maximum import (
    maximum_warnings_quiet,
    quiet_maximum_warnings,
)
from surpyval.utils.solution import HasOptima, OptimaCount
from surpyval.utils.theorems import is_read, theorems_in
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.weights import mean_weight

from . import _solved_offset
from ._other_measures import ages_seen, check_moments, moments_settled
from ._other_peaks import (
    LEVEL,
    OtherPeak,
    how_far_below,
    warn_of_a_near_one,
)
from .fitters import direct_uniform
from .fitters._curve_count import FAMILIES, count, is_at_none, missing, places
from .fitters._one_curve import curve_of, follow, member_at, params_at
from .fitters._truncated_maximum import rows_of, truncated_rows

if TYPE_CHECKING:
    import pandas as pd

#: The states of a fit that is at no peak, or not by its likelihood
_NO_PEAK = ("not applicable", "no finite maximum")

_FIRST = "Proofs That a Fit Has a Solution"
_TRUNCATED = "proofs/truncated"
_GAMMA = "proofs/gamma_beta_gompertz"
_COUNTING = "proofs/counting_peaks"

#: At most one best rate
_ONE_RATE = f"{_COUNTING}: Theorem 2"

#: The families that are a location and a scale with a strictly log-concave
#: density, on the age or on its log
_PLACE_AND_SPREAD = (
    "Weibull_",
    "LogNormal_",
    "LogLogistic_",
    "Normal_",
    "Logistic_",
    "Gumbel_",
    "GumbelLEV_",
)


def _is_plain(model: Any) -> bool:
    """Whether every parameter is free and there is no option."""
    options = model.offset or model.lfp or model.zi or model.hr != 1
    return not options and not model._user_fixed_idx()


def one_at_most(model: Any) -> str:
    """The theorem by which the likelihood that ``model`` was fitted by has one
    peak at most, whatever the numbers in the data; ``""`` where none is known
    for its family and the kinds of its rows.

    Examples
    --------
    Failures and units still running, some of them in the data only because
    they were alive at 3; and failures that are there only because they came
    by 20:

    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._optima import one_at_most
    >>> x, c = [4, 7, 9, 12, 15], [0, 0, 1, 0, 1]
    >>> one_at_most(surv.Weibull.fit(x, c=c, tl=[0, 3, 3, 0, 3]))
    'proofs/truncated: Theorem 7'
    >>> one_at_most(surv.Weibull.fit(x, tr=20))
    ''
    """
    if not _is_plain(model) or not only_own_laws(model) or model.data is None:
        return ""
    if measure_of(model) != "likelihood":
        # (the others are of its peaks)
        found = _of_spacings(model) or _of_moments(model)
        return found if is_read(found) else ""
    name = type(model.dist).__name__
    model._ensure_surv_data()
    data = model.surv_data
    if model._is_solved_uniform():
        return direct_uniform.one_peak_by(data)
    found = _by_the_rows(name, model.dist, data)
    return found if is_read(found) else ""


#: One best answer by spacings without a window, which is worked out directly
_SPACINGS = "proofs/direct_moments_and_spacings: Theorem 5"
_BY_SPACINGS = (
    *("Weibull_", "Gumbel_", "GumbelLEV_", "Logistic_", "LogLogistic_"),
    *("Normal_", "LogNormal_"),
)


def _of_spacings(model: Any) -> str:
    """:func:`one_at_most` for a fit by spacings that is proven the best."""
    if measure_of(model) != "MPS" or model.maximum != "verified":
        return ""
    low, high = model.dist.support
    t = np.asarray(model.data["t"], dtype=float)
    windows = np.any(t[:, 0] > low) or np.any(t[:, 1] < high)
    known = type(model.dist).__name__ in _BY_SPACINGS and not windows
    return _SPACINGS if known and _settled_by_failures(model.data) else ""


#: The theorem that just one member has the mean and variance of a sample
_BY_MOMENTS = {
    "Weibull_": "proofs/direct_moments_and_spacings: Theorem 1",
    "LogLogistic_": "proofs/direct_moments_and_spacings: Theorem 3",
}


def _of_moments(model: Any) -> str:
    """:func:`one_at_most` for a fit by moments that has those of the
    sample."""
    theorem = _BY_MOMENTS.get(type(model.dist).__name__, "")
    if not theorem or measure_of(model) != "MOM":
        return ""
    if not _is_plain(model) or model.data is None:
        return ""
    x = np.asarray(model.data["x"], dtype=float)
    if not (np.all(x > 0) and np.min(x) < np.max(x)):
        return ""
    seen = ages_seen(model)
    if seen is not None:
        settled = moments_settled(model, seen)
        if settled is None or not settled.one:
            return ""
        theorem = "proofs/other_measures: Theorem 37"
    return theorem if check_moments(model).status == "proven" else ""


def _settled_by_failures(data: Any) -> bool:
    """What that theorem asks of the data: failures at two ages, or two at one
    age and a unit found failed before it or still running after it. (Another
    fit can be proven the best too, by a ceiling.)"""
    x, c, n = (np.asarray(data[name], dtype=float) for name in "xcn")
    if x.ndim != 1:
        return False
    failed = c == 0
    ages = np.unique(x[failed])
    if len(ages) != 1:
        return len(ages) > 1
    beside = np.any(x[c == -1] < ages[0]) or np.any(x[c == 1] > ages[0])
    return bool(np.sum(n[failed]) >= 2 and beside)


def _by_the_rows(name: str, dist: Any, data: Any) -> str:
    """:func:`one_at_most` for a family by name, from the kinds of the rows."""
    rows = rows_of(data, dist.support, bool(dist.discrete))
    if not len(rows.n):
        return ""
    if name in ("Exponential_", "Rayleigh_"):
        # (its one parameter is the second of that theorem: it holds at every
        # value of a first one that there is not)
        return _ONE_RATE
    exact, n = rows.exact, np.asarray(rows.n, dtype=float)
    late, shut = np.isfinite(rows.tl), np.isfinite(rows.tr)
    if name in _PLACE_AND_SPREAD and truncated_rows(dist, data) is None:
        # (strictly concave with a known age, or two different ones)
        ages = np.concatenate([rows.start, rows.end])
        two = len(np.unique(ages[np.isfinite(ages)])) > 1
        return f"{_FIRST}: Theorem 1" if two or np.any(exact) else ""
    if not np.any(exact) or np.any(exact & ~(rows.start > rows.tl)):
        return ""
    if np.all(exact) and len(np.unique(rows.start)) > 1:
        if name in ("Normal_", "LogNormal_"):
            return f"{_TRUNCATED}: Theorem 8"
        if name == "Beta_" and not np.any(late | shut):
            return f"{_GAMMA}: Theorem 7"
    if np.any(shut):
        return ""
    if np.all(exact | np.isposinf(rows.end)):
        if name in _WITH_RUNNING:
            return _WITH_RUNNING[name]
        if name == "InverseGaussian_" and not np.any(late):
            return f"{_GAMMA}: Theorem 7"
    if name == "Gamma_" and not np.any(late):
        if np.sum(n[exact]) >= np.sum(n[~exact]):
            return f"{_GAMMA}: Theorem 7"
    return ""


#: For failures at known ages and units still running, seen late or not
_WITH_RUNNING = {
    "Weibull_": f"{_TRUNCATED}: Theorem 7",
    "Gumbel_": f"{_TRUNCATED}: Theorem 7",
    "Normal_": f"{_TRUNCATED}: Theorem 8a",
    "LogNormal_": f"{_TRUNCATED}: Theorem 8a",
    "Gompertz_": f"{_GAMMA}: Theorem 7",
}


def _at_a_peak(model: Any) -> bool:
    """Whether ``model`` is a fit by its likelihood, or by spacings, that ended
    at a peak of that, or the one with the moments of the sample."""
    if measure_of(model) == "MOM":
        return bool(_of_moments(model))
    measured = measure_of(model) in ("likelihood", "MPS")
    return measured and model.maximum not in _NO_PEAK


def known_of(model: Any) -> OptimaCount:
    """What is known at once of the number of optima, of a fit that ended at
    one."""
    if not _at_a_peak(model) and model._remembered() is None:
        # (what follows is about peaks)
        return OptimaCount(None, "not known", _not_known(model))
    theorem = one_at_most(model)
    if theorem:
        there = _that_there_is_one(model, theorem)
        if there:
            return OptimaCount(
                1,
                "exactly",
                "there is a best answer, and one peak at most",
                together(theorem, there),
            )
        return OptimaCount(
            1,
            "at most",
            "whether there is a best answer is not proven of these data",
            theorem,
        )
    remembered = model._remembered()
    if remembered is not None:
        return remembered
    if model._n_optima is None:
        return OptimaCount(None, "not known", _not_known(model))
    why = "a search found them, and it can miss one"
    return OptimaCount(model._n_optima, "at least", why)


#: The most work, in strips times rows, for a count: some 20 s
_WORK = 4_000_000
#: What a count on the one curve of a family rests on
_COUNT = (
    f"{_COUNTING}: Theorems 1, 2, 16, 17 and 18; "
    "proofs/turning_count: Theorems 2, 3, 4, 5, 6 and 7"
)


def _counted(model: Any, found: int) -> OptimaCount:
    """The count for a fit whose search ``found`` that many peaks."""
    known = OptimaCount(found, "at least", "a search can miss one")
    if not can_be_counted(model):
        return known
    if model.offset:
        return _solved_offset.counted(model, known)
    curve = curve_of(model.dist, model.surv_data)
    if curve is None:
        return known
    # (until it is done: the print does not send a user to it again)
    model._not_counted = True
    peaks = [model.params, *(peak.params for peak in model._other_peaks)]
    near = [member_at(curve, params)[0] for params in peaks]
    try:
        counted = count(curve, near, _WORK)
    except (ArithmeticError, ValueError):
        return known
    if counted.number is None:
        return known._replace(why=f"they could not be counted: {counted.why}")
    where = places(curve, counted, near)
    lost = where[0] is None and is_at_none(curve, near[0])
    if lost or _is_below(model, curve, near[0]):
        # (then it is none of the optima, and the others are all there are)
        model._fit_at_none = True
        where = where[1:]
    missed = missing(curve, counted, where)
    if missed and None in where:
        # (a place that is listed and was not found on the curve: one of them,
        # where it is as high)
        unplaced = [params for params, k in zip(peaks, where) if k is None]
        missed = [v for v in missed if not _is_one_of(model, v, unplaced)]
    if missed:
        _add_those_missed(model, missed)
    found = len(where) + len(missed)
    if model._fit_at_none:
        model._n_optima = found
    if found < counted.number:
        why = f"a count gives {counted.number}, and not all were reached"
        return OptimaCount(found, "at least", why)
    if None in where or found > counted.number:
        why = f"{found} are listed, and a count gives {counted.number}"
        if found == counted.number:
            why += ", which are not shown to be the same"
        return OptimaCount(None, "not known", why)
    if not is_read(_COUNT):
        return known._replace(
            why=f"a count gives {counted.number}, by an argument that nobody "
            f"else has read yet ({_COUNT})"
        )
    why = "every point at which the slopes are zero was counted"
    if model._fit_at_none:
        why += ", and the fit is at none of them"
    done = OptimaCount(found, "exactly", why, _COUNT)
    # (remembered, and saved)
    model._optima_proven, model._not_counted = done, False
    return done


def _is_one_of(model: Any, params: Any, others: "list[Any]") -> bool:
    """Whether the likelihood at ``params`` is that at one of the ``others``,
    to what a search leaves."""
    data, dist = model.surv_data, model.dist
    with np.errstate(all="ignore"):
        here, *there = (
            float(dist._neg_ll_func(data, *at, 0.0, 0.0, 1.0))
            for at in (params, *others)
        )
    return any(abs(v - here) <= 1e-6 * max(1.0, abs(here)) for v in there)


def _is_below(model: Any, curve: Any, b: float) -> bool:
    """Whether the fit is below the ``curve`` at its own ``b``, by more than a
    search leaves: every peak is on the curve."""
    data, dist = model.surv_data, model.dist
    best = params_at(curve, b, float(follow(curve, b).log_k[0]))
    with np.errstate(all="ignore"):
        here, there = (
            -float(dist._neg_ll_func(data, *at, 0.0, 0.0, 1.0))
            for at in (model.params, best)
        )
    return there - here > 1e-6 * max(1.0, abs(there))


def can_be_counted(model: Any) -> bool:
    """Whether there is an exact count for the family and the options of
    ``model``, and the data to make it on."""
    if model.data is None or not only_own_laws(model):
        return False
    if measure_of(model) != "likelihood":
        # (it would count the peaks of a likelihood)
        return False
    model._ensure_surv_data()
    if model.offset:
        return _solved_offset.can_be_counted(model)
    return _is_plain(model) and type(model.dist).__name__ in FAMILIES


def count_at_once(model: Any) -> None:
    """Count the optima of a fit that was asked for with ``solve=True``, as
    ``count_optima()`` does: those that the fit had not seen are listed with
    the others. The fit itself warns of the nearest of them all, after this;
    here only of one that is better than it."""
    with quiet_maximum_warnings():
        model._count_optima()
    if model._other_peaks and model._other_peaks[0].below < 0:
        _say_better(model, model._other_peaks[0])


def _add_those_missed(model: Any, missed: "list[npt.NDArray]") -> None:
    """List the peaks that a count found and the fit's search ``missed`` with
    the others of ``model``, and warn of one that the data do not rule out, as
    the fit does of those that it finds. How far each is below the fit is by
    the package's own log-likelihood, as for those."""
    data, dist = model.surv_data, model.dist
    top = -float(model.neg_ll())
    unit = mean_weight(data.n, data.w)
    new = []
    with np.errstate(all="ignore"):
        for params in missed:
            own = -float(dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0))
            own = own * unit
            below = how_far_below(top, own)
            # (below 0 for one that is better than the fit)
            below = top - own if below is None else below
            new.append(OtherPeak(params, below))
    new.sort(key=lambda one: one.below)
    found = sorted([*model._other_peaks, *new], key=lambda one: one.below)
    model._other_peaks, model._n_optima = tuple(found), 1 + len(found)
    if new and new[0].below < 0:
        # (a fit that was proven the best has none)
        at_none = model._fit_at_none
        model.maximum = "unverified" if at_none else "local maximum"
        model.maximum_gap = None
        _say_better(model, new[0])
        return
    warn_of_a_near_one(model, peaks=tuple(new))


def _say_better(model: Any, peak: OtherPeak) -> None:
    """Warn that the count found a better optimum than the fit's."""
    if maximum_warnings_quiet():
        return
    init = ", ".join(f"{float(v):.6g}" for v in peak.params)
    warnings.warn(
        "The fit is not at the best optimum: the count found one whose "
        f"log-likelihood is {-peak.below:.3g} higher. Fit again with "
        f"init=[{init}] to reach it.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def together(one: str, other: str) -> str:
    """The names of two theorems, or of several, as one: each page and kind
    once, with its numbers in order.

    Examples
    --------
    >>> from surpyval.univariate.parametric._optima import together
    >>> together("p/a: Theorem 10", "p/a: Theorems 2 and 4a")
    'p/a: Theorems 2, 4a and 10'
    >>> together("p/a: Corollary 13", "p/a: Theorem 8")
    'p/a: Corollary 13; p/a: Theorem 8'
    """
    of: dict[str, list[tuple[int, str]]] = {}
    for name in sorted(theorems_in(one) | theorems_in(other)):
        head, _, number = name.rpartition(" ")
        size = int(re.sub(r"\D", "", number) or 0)
        of.setdefault(head, []).append((size, number))
    both, said = f"{one}; {other}", []
    # (a page and a kind at a time, in the order named)
    for head in sorted(of, key=both.find):
        *most, last = [number for _, number in sorted(of[head])]
        if not most:
            said.append(f"{head} {last}")
        elif head.endswith("y"):
            said.extend(f"{head} {number}" for number in (*most, last))
        else:
            said.append(f"{head}s {', '.join(most)} and {last}")
    return "; ".join(said)


def _one_rate_has_a_best(model: Any) -> bool:
    """Whether an Exponential or a Rayleigh has a best answer
    (``proofs/counting_peaks``, Theorem 19): by the kinds of the rows, or by a
    sum that is above 0 by more than rounding."""
    data, dist = model.surv_data, model.dist
    rows = rows_of(data, dist.support)
    power = 1 if type(dist).__name__ == "Exponential_" else 2
    p, q, l, r = (
        np.maximum(v, 0.0) ** power
        for v in (rows.start, rows.end, rows.tl, rows.tr)
    )
    if not np.any(p > l):
        return False
    shut = np.isfinite(r)
    if np.any(np.isfinite(q) & ~shut):
        return True
    n = np.asarray(rows.n, dtype=float)
    terms = np.concatenate(
        [
            0.5 * n[shut] * ((l + r)[shut] - (p + q)[shut]),
            -n[~shut] * (p - l)[~shut],
        ]
    )
    ages = float(np.sum(n[shut] * r[shut]) + np.sum((n * p)[~shut]))
    return bool(np.sum(terms) > 1e-9 * ages)


def _late_entry_has_a_best(model: Any) -> bool:
    """Whether a Weibull or a Gumbel on failures at known ages and running
    units, seen late or not, has a best answer (``proofs/truncated``, Theorem
    7): not where one age explains every row, and else where some unit was
    watched from the start, or the mean age at failure is above the middle of
    the time watched, by more than rounding."""
    data, dist = model.surv_data, model.dist
    rows = rows_of(data, dist.support)
    start, tl = rows.start, rows.tl
    last = float(np.max(start))
    if np.all(start[rows.exact] == last):
        return False
    if np.any(np.isneginf(tl)):
        return True
    if type(dist).__name__ == "Weibull_":
        start, tl = np.log(start), np.log(tl)
    # (from an age among them, so that no digits are lost)
    start, tl = start - np.min(tl), tl - np.min(tl)
    n, d = rows.n, rows.n * rows.exact
    middle = np.sum(n * (start**2 - tl**2)) / (2.0 * np.sum(n * (start - tl)))
    mean = np.sum(d * start) / np.sum(d)
    return bool(mean - middle > 1e-9 * np.max(start))


def _that_there_is_one(model: Any, theorem: str) -> str:
    """The theorem by which the likelihood, which has one peak at most by
    ``theorem``, has a best value; ``""`` where none is known, or read."""
    if theorem == _SPACINGS or theorem in _BY_MOMENTS.values():
        # (it says that there is one, and how to work it out)
        return theorem
    if theorem == _WITH_RUNNING["Weibull_"] and _late_entry_has_a_best(model):
        return theorem
    if theorem == _ONE_RATE and _one_rate_has_a_best(model):
        there = f"{_COUNTING}: Theorem 19"
        return there if is_read(there) else ""
    known = existence(model)
    if known.exists is not True:
        return ""
    theorem = known.theorem or asked(model).theorem
    return theorem if is_read(theorem) else ""


def _not_known(model: Any) -> str:
    if measure_of(model) != "likelihood" or model.maximum == _NO_PEAK[0]:
        return (
            "others are looked for in a fit by maximum likelihood, and in one "
            "by spacings whose units were seen in windows (tl, tr)"
        )
    if model.data is None and model._read_back:
        return "the model was saved without its data"
    return "no search for others is made for this family and these data"


def compared(model: Any, at: "npt.ArrayLike | None") -> "pd.DataFrame":
    """``model.solution.compare(at)``."""
    import pandas as pd

    ages = ages_of(at)
    peaks = model.solution.optima
    # (what a product of spacings is short by is no likelihood ratio)
    by_likelihood = measure_of(model) == "likelihood"
    try:
        top = -float(model.neg_ll())
    except ValueError:
        # (a model that was saved without its data, in another unit)
        top = np.nan
    at_none = model._fit_at_none
    if at_none:
        # (the first is the best of the optima, and not the fit)
        top -= min(peak.below for peak in model._other_peaks)
    free = len(model.params) + bool(model.offset)
    region = float(chdtri(free, 1.0 - LEVEL))
    rows = []
    for k, peak in enumerate(peaks):
        own = k == 0 and not at_none
        extras = {"gamma": peak.gamma} if model.offset else {}
        one = (
            model
            if own
            else model.dist.from_params(list(peak.params), **extras)
        )
        row = dict(zip(model.parameter_names, map(float, peak.params)))
        row.update(model.extras if own else extras)
        if by_likelihood:
            row["log_likelihood"] = top - peak.below_best
            row["relative_likelihood"] = float(np.exp(-peak.below_best))
        row["below_best"] = peak.below_best
        if by_likelihood:
            # (with sampling weights the likelihood has no such region)
            # (nor has a Uniform on censored rows)
            unknown = model.weighted or model._is_solved_uniform()
            inside = None if unknown else 2.0 * peak.below_best < region
            row["in_95_region"] = pd.NA if inside is None else inside
        with np.errstate(all="ignore"):
            row["B10"] = number_of(lambda: one.qf(0.1))
            row["median"] = number_of(lambda: one.qf(0.5))
            row["mean"] = number_of(one.mean)
            for name, age in ages:
                row[name] = number_of(lambda: one.sf(age))
        rows.append(row)
    first = 1 if at_none else "fit"
    names = pd.Index([first, *range(2, len(rows) + 1)], name="optimum")
    table = pd.DataFrame(dict(zip(names, rows)), index=list(rows[0]))
    return table.set_axis(names, axis="columns")


def ages_of(at: "npt.ArrayLike | None") -> "list[tuple[str, float]]":
    """The names of the columns for the ages ``at``, and the ages."""
    if at is None:
        return []
    try:
        ages = np.atleast_1d(np.asarray(at, dtype=float))
    except (TypeError, ValueError):
        ages = np.array([np.nan])
    if ages.ndim != 1 or np.any(np.isnan(ages)):
        raise ValueError(
            "`at` is an age, or a list of ages, at which to compare the "
            f"survival of the optima, such as at=[50, 100]; got {at!r}."
        )
    return [(f"sf({age:.15g})", float(age)) for age in dict.fromkeys(ages)]


def number_of(value: Callable[[], Any]) -> float:
    """A number that a model gives, and ``nan`` where it has none."""
    try:
        return float(np.asarray(value(), dtype=float).reshape(-1)[0])
    except ValueError:
        return np.nan


class HasOptimaMixin(HasOptima):
    """What ``model.solution`` asks a one-sample fit of its optima."""

    def _one_optimum_by(self) -> str:
        return one_at_most(self) if _at_a_peak(self) else ""

    #: Whether a count was tried and did not end
    _not_counted: bool = False
    #: What a count gave that was not ended: it is not made again
    _tried: "OptimaCount | None" = None

    if TYPE_CHECKING:
        offset: bool

    def _known_optima(self) -> OptimaCount:
        return known_of(self)

    def _count_optima(self) -> OptimaCount:
        known = known_of(self)
        # (no fit with an offset looks for others)
        unseen = known.how == "not known" and self.offset and _at_a_peak(self)
        if known.how != "at least" and not unseen:
            return known
        if self._tried is None:
            self._tried = _counted(self, int(known.number or 1))
        return self._tried

    def _optima_in_words(self) -> str:
        said = super()._optima_in_words()
        more = said.endswith("there can be more")
        return said + self._how_to_count() if more else said

    def _how_to_count(self) -> str:
        """For a print of a number that a search found."""
        counts = can_be_counted(self) and not self._not_counted
        return ": count_optima() counts them" if counts else ""

    def _compare_optima(self, at: "npt.ArrayLike | None") -> "pd.DataFrame":
        return compared(self, at)

    def _bound_ranges(
        self, on: str, at: "npt.ArrayLike | None", alpha_ci: float
    ) -> "pd.DataFrame":
        from ._bound_ranges import bound_ranges

        return bound_ranges(self, on, at, alpha_ci)
