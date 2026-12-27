"""How many peaks the likelihood of a fit has, as far as that is known
(``Parametric.n_peaks`` and ``Parametric.peak_count``), and what each of them
says of the life (``Parametric.compare_peaks``).

A number of peaks is known in three ways, and :class:`PeakCount` keeps them
apart: a theorem says that there is one at most; the peaks of this likelihood
were counted, by a method that misses none; or a search found that many, which
says nothing of others. The last is never called the number there are."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import chdtri

from surpyval.utils.errors import NotAvailable
from surpyval.utils.maximum_check import (
    asked,
    existence,
    only_own_laws,
    same_parameters,
)
from surpyval.utils.theorems import is_read

from ._other_peaks import _LEVEL, OtherPeak
from .fitters._truncated_maximum import rows_of, truncated_rows

if TYPE_CHECKING:
    import pandas as pd

#: The states of a fit that is at no peak, or not by its likelihood
_NO_PEAK = ("not applicable", "no finite maximum")

_FIRST = "Proofs That a Fit Has a Solution"
_TRUNCATED = "proofs/truncated"
_GAMMA = "proofs/gamma_beta_gompertz"
_COUNTING = "proofs/counting_peaks"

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


class PeakCount(NamedTuple):
    """How many peaks a likelihood has, and how sure that is.

    ``number`` is the number, or ``None``. ``how`` is ``"exactly"`` or ``"at
    most"``, which are proven, by the ``theorem`` named; ``"at least"``, for
    the peaks that a search found; or ``"not known"``. ``why`` says it in
    words.

    Examples
    --------
    >>> import surpyval as surv
    >>> count = surv.Weibull.fit([4, 7, 9, 12, 15]).peak_count()
    >>> count.number, count.how
    (1, 'exactly')
    >>> print(count)
    exactly 1, proven (Proofs That a Fit Has a Solution: Theorems 1, 2 and 3)
    """

    number: "int | None"
    how: str
    why: str = ""
    theorem: str = ""

    def __str__(self) -> str:
        if self.number is None:
            return f"not known: {self.why}" if self.why else "not known"
        if self.how == "at least":
            return f"at least {self.number} found"
        return f"{self.how} {self.number}, proven ({self.theorem})"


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
    >>> from surpyval.univariate.parametric._peak_table import one_at_most
    >>> x, c = [4, 7, 9, 12, 15], [0, 0, 1, 0, 1]
    >>> one_at_most(surv.Weibull.fit(x, c=c, tl=[0, 3, 3, 0, 3]))
    'proofs/truncated: Theorem 7'
    >>> one_at_most(surv.Weibull.fit(x, tr=20))
    ''
    """
    if not _is_plain(model) or not only_own_laws(model) or model.data is None:
        return ""
    name = type(model.dist).__name__
    model._ensure_surv_data()
    data = model.surv_data
    found = _by_the_rows(name, model.dist, data)
    return found if is_read(found) else ""


def _by_the_rows(name: str, dist: Any, data: Any) -> str:
    """:func:`one_at_most` for a family by name, from the kinds of the rows."""
    rows = rows_of(data, dist.support, bool(dist.discrete))
    if not len(rows.n):
        return ""
    if name in ("Exponential_", "Rayleigh_"):
        # (its one parameter is the second of that theorem: it holds at every
        # value of a first one that there is not)
        return f"{_COUNTING}: Theorem 2"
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


def number_known(model: Any) -> "int | None":
    """``model.n_peaks``."""
    if model.maximum in _NO_PEAK or not _as_fitted(model):
        return None
    if one_at_most(model):
        return 1
    return model._n_peaks


def number_to_save(model: Any, with_data: bool) -> "int | None":
    """The number of peaks that a saved ``model`` needs: not where it can be
    read off the rows again."""
    if with_data and model.data is not None and model._n_peaks is None:
        return None
    return number_known(model)


def _as_fitted(model: Any) -> bool:
    """Whether the parameters are those of the fit, as far as is known."""
    kept = model._peaks_of
    return kept is None or same_parameters(kept, model.params)


def count_of(model: Any) -> PeakCount:
    """``model.peak_count()``."""
    if model.maximum == "not applicable":
        raise NotAvailable(
            "The peaks are those of the likelihood of a fit, and these "
            "parameters were not found by maximising one. Call peak_count() "
            "on a maximum-likelihood fit, such as Weibull.fit(x)."
        )
    if not _as_fitted(model):
        return PeakCount(None, "not known", "the parameters were changed")
    theorem = one_at_most(model)
    if theorem:
        there = _that_there_is_one(model, theorem)
        if there:
            return PeakCount(
                1,
                "exactly",
                "there is a best answer, and one peak at most",
                _together(theorem, there),
            )
        return PeakCount(
            1,
            "at most",
            "whether there is a best answer is not proven of these data",
            theorem,
        )
    found = number_known(model)
    if found is None:
        return PeakCount(None, "not known", _not_known(model))
    return PeakCount(
        found, "at least", "a search found them, and it can miss one"
    )


def _together(one: str, other: str) -> str:
    """The names of two theorems as one, the page named once if it is the
    same."""
    if one == other:
        return one
    (page, first), (again, second) = one.split(": "), other.split(": ")
    if page != again:
        return f"{one}; {other}"
    numbers = f"{first} {second}".replace("Theorems", "").replace(
        "Theorem", ""
    )
    every = numbers.replace(",", " ").replace(" and ", " ").split()
    return f"{page}: Theorems {', '.join(every[:-1])} and {every[-1]}"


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
    if theorem == _WITH_RUNNING["Weibull_"] and _late_entry_has_a_best(model):
        return theorem
    known = existence(model)
    if known.exists is not True:
        return ""
    theorem = known.theorem or asked(model).theorem
    return theorem if is_read(theorem) else ""


def _not_known(model: Any) -> str:
    if model.maximum == "no finite maximum":
        return "the fit ended at no peak, as its search ran off"
    if model.data is None and model._read_back:
        return "the model was saved without its data"
    return "no search for other peaks is made for this family and these data"


def compared(model: Any, at: "npt.ArrayLike | None") -> "pd.DataFrame":
    """``model.compare_peaks(at)``."""
    import pandas as pd

    if model.maximum in _NO_PEAK:
        why = (
            "these parameters were not found by maximising a likelihood"
            if model.maximum == "not applicable"
            else "this fit ended at none: its likelihood has no finite "
            "maximum that the search found"
        )
        raise NotAvailable(
            f"compare_peaks compares the peaks of a likelihood, and {why}. "
            "For what the parameters say ask the model itself: qf(0.1), "
            "mean(), sf(100)."
        )
    ages = _ages(at)
    peaks = [OtherPeak(np.asarray(model.params, dtype=float), 0.0)]
    peaks += model.other_peaks if _as_fitted(model) else []
    try:
        top = -float(model.neg_ll())
    except ValueError:
        # (a model that was saved without its data, in another unit)
        top = np.nan
    region = float(chdtri(len(model.params), 1.0 - _LEVEL))
    rows = []
    for k, peak in enumerate(peaks):
        one = model if k == 0 else model.dist.from_params(list(peak.params))
        row = dict(zip(model.parameter_names, map(float, peak.params)))
        row.update(model.extras if k == 0 else {})
        row["log_likelihood"] = top - peak.below
        row["below"] = peak.below
        row["relative_likelihood"] = float(np.exp(-peak.below))
        # (with sampling weights the likelihood has no such region)
        inside = None if model.weighted else 2.0 * peak.below < region
        row["in_95_region"] = pd.NA if inside is None else inside
        with np.errstate(all="ignore"):
            row["B10"] = _number(lambda: one.qf(0.1))
            row["median"] = _number(lambda: one.qf(0.5))
            row["mean"] = _number(one.mean)
            for name, age in ages:
                row[name] = _number(lambda: one.sf(age))
        rows.append(row)
    index = pd.Index(["fit", *range(2, len(rows) + 1)], name="peak")
    table = pd.DataFrame(rows, index=index)
    return table.astype({"in_95_region": "boolean"})


def _ages(at: "npt.ArrayLike | None") -> "list[tuple[str, float]]":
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
            f"survival of the peaks, such as at=[50, 100]; got {at!r}."
        )
    return [(f"sf({age:.15g})", float(age)) for age in dict.fromkeys(ages)]


def _number(value: Callable[[], Any]) -> float:
    """A number that a model gives, and ``nan`` where it has none."""
    try:
        return float(np.asarray(value(), dtype=float).reshape(-1)[0])
    except ValueError:
        return np.nan


class ComparesPeaksMixin:
    """The peaks of the likelihood that a model was fitted by."""

    #: How many peaks the fit's search found, its own included, and the
    #: parameters that this is about
    _n_peaks: "int | None" = None
    _peaks_of: "npt.NDArray | None" = None

    @property
    def n_peaks(self) -> "int | None":
        """How many peaks of the likelihood are known, the fit's own included.

        It is 1 where a theorem says that there is one peak at most, as for a
        Weibull on data that are not truncated. For a family whose other peaks
        a fit looks for, it is 1 and the number of its ``other_peaks``; there
        can then be more. It is ``None`` where nothing has looked, and for a
        fit that ended at no peak. :meth:`peak_count` says which it is.

        Examples
        --------
        >>> import surpyval as surv
        >>> surv.Weibull.fit([4, 7, 9, 12, 15]).n_peaks
        1
        >>> print(surv.LogLogistic.fit([4, 7, 9, 12, 15], tr=20).n_peaks)
        None
        """
        return number_known(self)

    def peak_count(self) -> PeakCount:
        """How many peaks the likelihood has, and how sure that is.

        The number of peaks that a search finds is not the number there are:
        it can miss one. So the answer says how it is known.

        Returns
        -------
        PeakCount
            Its ``number``, or ``None``, and ``how`` that is known:

            - ``"exactly"``: proven, by the ``theorem`` that it names;
            - ``"at most"``: proven too, but not that there is a best answer;
            - ``"at least"``: that many were found, and there can be more;
            - ``"not known"``: nothing has looked, and ``why`` says so.

        Raises
        ------
        NotAvailable
            For a model that was not fitted by maximum likelihood.

        Examples
        --------
        Failures at known ages, and one unit still running:

        >>> import surpyval as surv
        >>> model = surv.Weibull.fit([4, 7, 9, 12, 15], c=[0, 0, 0, 0, 1])
        >>> model.peak_count().how
        'exactly'

        The same ages of units that are only in the data because they failed
        by 20. A search found one peak, and no theorem says that it is alone:

        >>> print(surv.Weibull.fit([4, 7, 9, 12, 15], tr=20).peak_count())
        at least 1 found
        """
        return count_of(self)

    def compare_peaks(
        self, at: "npt.ArrayLike | None" = None
    ) -> "pd.DataFrame":
        """What each known peak of the likelihood says of the life, side by
        side.

        Where a likelihood has more than one peak the fit is at the highest
        that was found, and another can be nearly as likely. The table shows
        whether the choice between them matters for what you need.

        Parameters
        ----------
        at : float or array_like, optional
            Ages at which to compare the survival, a column for each.

        Returns
        -------
        pandas.DataFrame
            A row for each known peak: ``"fit"`` first, then 2, 3 and so on,
            the highest first. A fit with one known peak has one row. The
            columns are

            - each parameter;
            - ``log_likelihood``, and how far it is ``below`` the fit's;
            - ``relative_likelihood``, :math:`e^{-below}`: how likely the data
              are under that peak, for 1 under the fit;
            - ``in_95_region``: whether the peak is inside the 95 % likelihood
              region of all the parameters, so that the data do not rule it
              out (twice ``below`` is less than the 95 % point of a chi-square
              with as many degrees of freedom as parameters). ``<NA>`` for a
              fit with sampling weights ``w``, which has no such region;
            - ``B10`` and ``median``, the ages by which 10 % and 50 % have
              failed; and the ``mean``, which is ``inf`` where it is infinite;
            - ``sf(100)`` and so on, for the ages in ``at``.

        Raises
        ------
        NotAvailable
            For a model that is at no peak: one not fitted by maximum
            likelihood, or whose search ran off.

        Notes
        -----
        The relative likelihood is not the probability that a peak is the
        right one. It compares two sets of parameters, and says nothing of how
        many others about each are as good: a low, wide peak can hold more of
        them than a high, narrow one. Standard errors and bounds describe the
        fit's own peak alone, and none of the others.

        Examples
        --------
        >>> import warnings
        >>> import surpyval as surv
        >>> inf = float("inf")
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     model = surv.Weibull.fit(
        ...         x=[[5, 5], [10, 10], [10, 10], [150, 150], [5, 250],
        ...            [5, 250], [5, 5], [10, 10]],
        ...         c=[-1, -1, -1, -1, 2, 2, 1, 1],
        ...         n=[2, 20, 4, 60, 12, 7, 65, 30],
        ...         tl=[0, 0, 0, 0, 0, 2, 2, 2],
        ...         tr=[600, 30, 600, 600, 600, inf, inf, inf],
        ...     )
        >>> table = model.compare_peaks(at=100)
        >>> table[["alpha", "beta", "below", "in_95_region"]].round(2)
               alpha  beta  below  in_95_region
        peak
        fit    36.23  0.91   0.00          True
        2     679.47  0.13   0.69          True
        3      11.24  4.58   4.82         False
        >>> table[["relative_likelihood", "median", "sf(100)"]].round(3)
              relative_likelihood  median  sf(100)
        peak
        fit                 1.000  24.176    0.081
        2                   0.501  39.538    0.458
        3                   0.008  10.372    0.000
        """
        return compared(self, at)
