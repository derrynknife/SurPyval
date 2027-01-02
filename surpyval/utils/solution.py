"""The answer that a fit found, as one object: ``model.solution``.

A fitted model describes a life. :class:`Solution` describes the answer to the
fit that made it: what the search reached, whether a better one can exist, and
how many optima what was optimised has. It keeps nothing of its own. It is made
when it is asked for, and reads what the model holds.

A model whose fit looks for other optima, or that a theorem says has one at
most, derives from :class:`HasOptima`, which keeps what was found and saves
it."""

from inspect import signature
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.errors import NotAvailable
from surpyval.utils.maximum_check import (
    MEASURES,
    STATUSES,
    MaximumCheck,
    _grounds,
    changed,
    existence_in_words,
    measure_of,
    same_parameters,
)
from surpyval.utils.no_maximum import PASSED_CHECKS
from surpyval.utils.theorems import is_read
from surpyval.utils.validation import check_alpha_ci

if TYPE_CHECKING:
    import pandas as pd


class Optimum(NamedTuple):
    """An optimum of what a fit optimised: its ``params``, in the order of the
    model's own, how far its log-likelihood is ``below_best``, the fit's (0
    for the fit itself), its offset ``gamma``, for a fit with one, and for a
    mixture the weights ``w`` of its components. (Of a
    fit with an offset, a limited share or zeros the ``params`` are the
    family's own, as ``model.params`` is; ``compare()`` lists the others.)

    Examples
    --------
    >>> import surpyval as surv
    >>> (own,) = surv.Weibull.fit([4, 7, 9, 12, 15]).solution.optima
    >>> own.params.round(2), own.below_best
    (array([10.61,  2.72]), 0.0)
    """

    params: npt.NDArray
    below_best: float
    gamma: float = 0.0
    w: "npt.NDArray | None" = None


class OptimaCount(NamedTuple):
    """How many optima there are, and how sure that is.

    ``number`` is the number, or ``None``. ``how`` is ``"exactly"`` or ``"at
    most"``, which are proven, by the ``theorem`` named; ``"at least"``, for
    those that a search found; or ``"not known"``. ``why`` says it in words.
    ``of`` says which optima are counted, where that is not all.

    Examples
    --------
    >>> import surpyval as surv
    >>> count = surv.Weibull.fit([4, 7, 9, 12, 15]).solution.count_optima()
    >>> count.number, count.how
    (1, 'exactly')
    >>> print(count)
    exactly 1, proven (Proofs That a Fit Has a Solution: Theorems 1, 2 and 3)
    """

    number: "int | None"
    how: str
    why: str = ""
    theorem: str = ""
    of: str = ""

    def __str__(self) -> str:
        if self.number is None:
            return f"not known: {self.why}" if self.why else "not known"
        if self.how == "at least":
            more = ", not known whether more" if self.number == 1 else ""
            return f"at least {self.number} found{more}"
        return f"{self.how} {self._them}, proven ({self.theorem})"

    @property
    def _them(self) -> str:
        return f"{self.number} {self.of}".rstrip()


#: The states of a fit that ended at no optimum of its likelihood
_AT_NONE = "no finite maximum"
#: That of a fit by another measure
_NO_LIKELIHOOD = "not applicable"
_NOT_A_FIT = (
    "its parameters do not come from a fit that looks for a best value"
)
_CHANGED = "the parameters were changed after the fit"


def _is_proven(count: "OptimaCount | None") -> bool:
    """Whether ``count`` rests on a theorem that somebody has read."""
    return count is not None and (
        count.how in ("exactly", "at most") and is_read(count.theorem)
    )


def _as_read(count: OptimaCount) -> OptimaCount:
    """``count``, which is no proven number where nobody has read the proof
    yet: only that so many were found."""
    if count.how not in ("exactly", "at most") or is_read(count.theorem):
        return count
    why = f"the proof is written, and not read yet ({count.theorem})"
    if count.how == "at most":
        return OptimaCount(None, "not known", why)
    return OptimaCount(count.number, "at least", why, "", count.of)


#: What has the optima, in words, by the measure
_WHAT = {
    "partial likelihood": "partial likelihood",
    "MPS": "product of spacings",
}
_NO_SEARCH = "no search for others is made for this model"
#: Why a number is known of a model that was saved
_AS_FOUND = "as was found when it was fitted"


class HasOptima:
    """What a fitted model keeps of its optima, for its ``solution``. A class
    of models says by ``_one_optimum_by`` which theorem leaves one at most, by
    ``_known_optima`` how many are known, at once, and by ``_count_optima`` the
    same after whatever work it takes; and by ``_compare_optima`` gives the
    table."""

    #: How many the fit's search found, its own included, and the parameters
    #: that this is about
    _n_optima: "int | None" = None
    _optima_of: "npt.NDArray | None" = None
    #: A number that was proven, and is remembered
    _optima_proven: "OptimaCount | None" = None
    #: Whether a count showed that the fit is at none of its optima
    _fit_at_none: bool = False
    #: Whether a model is saved with the number that was worked out already,
    #: and no proof is made for it: where that is slow beside the rest
    _saves_what_it_knows: bool = False
    #: Whether the parameters were set by hand before the model was saved
    _was_changed: bool = False

    if TYPE_CHECKING:
        params: Any
        maximum: str
        _other_peaks: Any

        def _known_optima(self) -> OptimaCount: ...

    def _one_optimum_by(self) -> str:
        """The theorem by which there is one at most, or ``""``."""
        return ""

    def _is_as_fitted(self) -> bool:
        kept = self._optima_of
        same = kept is None or same_parameters(kept, self.params)
        return same and not self._was_changed

    def _count_optima(self) -> OptimaCount:
        return self._known_optima()

    def _weights_of_parts(self) -> "npt.NDArray | None":
        """The weights of a mixture's components."""
        return None

    def _remembered(self) -> "OptimaCount | None":
        return self._optima_proven if _is_proven(self._optima_proven) else None

    def _number_of_optima(self) -> "int | None":
        if self.maximum == _AT_NONE:
            return None
        if self._one_optimum_by():
            return 1
        known = self._remembered()
        if known is not None:
            return known.number
        return None if self.maximum == _NO_LIKELIHOOD else self._n_optima

    def _other_optima(self) -> "list[Optimum]":
        # (from the fit, or where that is at none from the best of them)
        best = 0.0
        if self._fit_at_none:
            best = min((p.below for p in self._other_peaks), default=0.0)
        return [
            Optimum(p.params, p.below - best, p.gamma)
            for p in self._other_peaks
        ]

    def _optima_in_words(self) -> str:
        """The number, for a print."""
        known = self._remembered()
        if self._fit_at_none and known is not None:
            return f"{known.how} {known._them}, proven; the fit is at none"
        if known is not None and known.of:
            return f"{known.how} {known._them}, proven"
        if self._one_optimum_by() or (known is not None and known.number == 1):
            return "1, and no more by a theorem"
        if known is not None:
            return f"{known.how} {known._them}, proven"
        return f"{self._n_optima} found, and there can be more"

    def _optima_to_save(self, again: bool = False) -> dict:
        """The entries of a saved model: the number that is known, with how,
        and the other optima. Of parameters that were changed just that they
        were. Nothing of a theorem that can be asked ``again``, as the data
        are saved too, nor where a proof fails: a good model is saved whatever
        a proof does."""
        if changed(self) or not self._is_as_fitted():
            return {"optima": {"number": None, "how": "changed"}}
        try:
            if self._saves_what_it_knows:
                known = self._remembered()
                if known is None:
                    known = OptimaCount(self._n_optima, "at least", "")
                number = known.number
            else:
                number, known = self._number_of_optima(), self._known_optima()
        except Exception:
            return self._others_to_save()
        entry = self._others_to_save()
        if number is None:
            return entry
        # (how close a fit by moments came is not saved)
        again = again and self.maximum != _NO_LIKELIHOOD
        asked_again = again and bool(self._one_optimum_by())
        if self._n_optima is not None or not asked_again:
            entry["optima"] = {"number": number, "how": known.how}
            if known.theorem:
                entry["optima"]["theorem"] = known.theorem
            if known.of:
                entry["optima"]["of"] = known.of
            if self._fit_at_none:
                entry["optima"]["fit_at_none"] = True
        return entry

    def _others_to_save(self) -> dict:
        """The other optima that are listed, also where no number is known."""
        if not self._other_peaks:
            return {}
        saved = [
            {
                "params": np.asarray(peak.params).tolist(),
                "below": float(peak.below),
                **({"gamma": float(peak.gamma)} if peak.gamma else {}),
            }
            for peak in self._other_peaks
        ]
        return {"other_peaks": saved}

    def _restore_optima(self, model_dict: dict) -> None:
        """Read the number back (the others are read by the model)."""
        self._optima_of = np.array(self.params, dtype=float)
        entry = model_dict.get("optima")
        if not entry:
            return
        if entry["number"] is None:
            self._was_changed = True
            return
        self._n_optima = int(entry["number"])
        self._fit_at_none = bool(entry.get("fit_at_none"))
        if entry.get("theorem"):
            self._optima_proven = OptimaCount(
                self._n_optima,
                str(entry["how"]),
                _AS_FOUND,
                str(entry["theorem"]),
                str(entry.get("of", "")),
            )


class Solution:
    """The answer that a fit found: what it reached, whether there can be a
    better one, and how many optima there are.

    ``model.solution`` gives it, for every fitted model. It speaks of the
    fit's answer and not of the life that the model describes: for that ask
    the model. What is not known is ``None``.

    An *optimum* is a set of parameters that is better than every other near
    it: a peak of the likelihood, or a low point of a sum of squares. Most
    fits have one. Truncated data can give a likelihood several, and then the
    data can leave two quite different answers nearly as likely:
    :meth:`compare` sets them side by side.

    Attributes
    ----------
    status : str
        What the search reached (``model.maximum`` is short for it):
        ``"verified"``, ``"not proven"``, ``"local maximum"``,
        ``"unverified"``, ``"no finite maximum"``, ``"not applicable"`` for a
        fit by another measure than a likelihood and for a model that no
        search for a best value has made, or ``"unknown"``, also once
        the parameters were changed by hand.
    gap : float or None
        The most that any other parameters can be better by, where that was
        worked out (``model.maximum_gap`` is short for it).
    exists : bool or None
        Whether there is a best answer at all: ``True`` or ``False`` where that
        is shown.
    best_of : str or None
        Where there is no best answer of all, or it is not known, the
        parameters that the fit is proven to be the best of. A Weibull fitted
        with ``offset=True, solve=True`` is the best of ``"all offset Weibulls
        with a shape (beta) of 1 or more"``.
    measure : str or None
        What the fit optimised: ``"likelihood"``, ``"partial likelihood"``,
        ``"MPS"``, ``"MSE"``, ``"MPP"``, ``"MOM"`` or ``"estimating
        equations"``. ``None`` where the parameters do not come from a fit.
    optima : list of Optimum or None
        The optima that are known, the fit's own first and then the others,
        the highest first: the ``params`` of each, and how far its
        log-likelihood is ``below_best``, the fit's. In an accelerated life
        model the place of the parameter that its covariates give holds a 1,
        as in ``model.params``. Empty
        where the fit ended at none, but for those that ``count_optima()`` has
        found since: ``below_best`` is then from the best of them.
    n_optima : int or None
        How many are known. It is 1 where a theorem says that there is one at
        most, and else as many as were found; there can then be more. Where
        nothing has looked for others it is 1, the fit's own. ``None`` where
        the fit is not known to be at one. :meth:`count_optima` says which it
        is.

    Examples
    --------
    200 units found failed or still running, some of them only in the data
    because they failed in a window:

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
    >>> print(model.solution)
    Solution of a fit by likelihood
      Status             : verified
      Best answer exists : yes, proven
      Within             : 1e-06 of the best log-likelihood
      Optima             : 3 found, and there can be more: count_optima() \
counts them
    The next has a relative likelihood of 0.50: compare() sets them side by \
side.
    >>> table = model.solution.compare(at=100)
    >>> table.loc[["below_best", "median", "sf(100)"]].astype(float).round(2)
    optimum       fit      2      3
    below_best   0.00   0.69   4.82
    median      24.18  39.52  10.37
    sf(100)      0.08   0.46   0.00
    """

    __slots__ = ("_model",)

    def __init__(self, model: Any) -> None:
        self._model = model

    @property
    def _changed(self) -> bool:
        """Whether the parameters are no longer those of the fit, as far as is
        known."""
        told = getattr(self._model, "_is_as_fitted", None)
        return changed(self._model) or (told is not None and not told())

    @property
    def status(self) -> str:
        """What the search reached (see the class's attributes)."""
        if self._changed:
            return "unknown"
        # (a curve, a tree or a posterior has none)
        return str(getattr(self._model, "maximum", _NO_LIKELIHOOD))

    @property
    def gap(self) -> "float | None":
        """The most that others can be better by (see the class's
        attributes)."""
        if self._changed:
            return None
        return getattr(self._model, "maximum_gap", None)

    @property
    def exists(self) -> "bool | None":
        """Whether there is a best answer (see the class's attributes)."""
        return self._model.maximum_exists

    @property
    def best_of(self) -> "str | None":
        """What the fit is proven to be the best of, where that is not of all
        parameter values (see the class's attributes)."""
        proof = getattr(self._model, "_proof", None)
        if self._changed or proof is None or proof.status != "proven":
            return None
        return proof.region or None

    @property
    def measure(self) -> "str | None":
        """What the fit optimised (see the class's attributes)."""
        return measure_of(self._model)

    @property
    def optima(self) -> "list[Optimum] | None":
        """The optima that are known (see the class's attributes)."""
        if self.measure is None or self._changed:
            return None
        if self.status == _AT_NONE:
            return []
        own = getattr(self._model, "params", None)
        if own is None:
            # (a model of several parts, or with no list of its parameters)
            return None
        others = getattr(self._model, "_other_optima", None)
        others = others() if others is not None else []
        if getattr(self._model, "_fit_at_none", False):
            return others
        gamma = getattr(self._model, "gamma", 0.0) or 0.0
        parts = getattr(self._model, "_weights_of_parts", None)
        w = None if parts is None else parts()
        return [
            Optimum(np.array(own, dtype=float), 0.0, float(gamma), w),
            *others,
        ]

    @property
    def n_optima(self) -> "int | None":
        """How many optima are known (see the class's attributes)."""
        return self._counted("_known_optima").number

    def _is_there_one(self) -> bool:
        count = self._counted("_known_optima")
        return bool(count.number) and count.how == "exactly"

    def _model_knows(self) -> bool:
        """Whether a search or a theorem has told the model a number."""
        told = getattr(self._model, "_number_of_optima", None)
        return told is not None and told() is not None

    def _counted(self, by: str) -> OptimaCount:
        """The number that the model's own method ``by`` gives. Where nothing
        has looked for others there is the fit's own, if it is at one."""
        if self.measure is None:
            return OptimaCount(None, "not known", _NOT_A_FIT)
        if self._changed:
            return OptimaCount(None, "not known", _CHANGED)
        if self.status == _AT_NONE:
            return OptimaCount(
                None,
                "not known",
                "the fit ended at none, as its search ran off",
            )
        counted = getattr(self._model, by, None)
        count = OptimaCount(None, "not known", _NO_SEARCH)
        if counted is not None:
            count = _as_read(counted())
        at_one = self.status in (*PASSED_CHECKS, "local maximum")
        looked = getattr(self._model, "_n_optima", None) is not None
        if count.number is None and at_one and not looked:
            return OptimaCount(1, "at least", f"the fit's own: {count.why}")
        return count

    def count_optima(self) -> OptimaCount:
        """How many optima there are, and how sure that is.

        The number that a search finds is not the number there are: it can miss
        one. So the answer says how it is known. For a Weibull, Gumbel or
        GumbelLEV on truncated data they are counted here, by a method that
        misses none and is too slow for every fit: a second or so for 1,000
        rows, and at most some 20 s, after which it gives up.
        One that the fit's search had missed is then listed in ``optima``, and
        is in :meth:`compare`; where the data do not rule it out a warning
        says so, once. The model remembers the count, also when it is saved.

        Returns
        -------
        OptimaCount
            Its ``number``, or ``None``, and ``how`` that is known:

            - ``"exactly"``: proven, by the ``theorem`` that it names;
            - ``"at most"``: proven too, but not that there is a best answer;
            - ``"at least"``: that many were found, and there can be more;
            - ``"not known"``: nothing has looked, and ``why`` says so.

        Examples
        --------
        Failures at known ages, and one unit still running:

        >>> import surpyval as surv
        >>> x = [4, 7, 9, 12, 15]
        >>> model = surv.Weibull.fit(x, c=[0, 0, 0, 0, 1])
        >>> model.solution.count_optima().how
        'exactly'

        Ranges, and units seen only from some age on. A search found one
        optimum, and no theorem says that it is alone:

        >>> late = [[4, 9], [7, 7], [9, 9], [12, 30], [15, 15]]
        >>> model = surv.LogNormal.fit(
        ...     late, c=[2, 1, 0, 2, 0], tl=[2, 3, 3, 0, 3]
        ... )
        >>> print(model.solution.count_optima())
        at least 1 found, not known whether more
        """
        return self._counted("_count_optima")

    def check(self) -> MaximumCheck:
        """Try to prove that the fit is the best there is, by an argument that
        is too slow to make at every fit, and say what came of it.

        Returns
        -------
        MaximumCheck
            The answer (``status``), with the grounds for it in words
            (``why``) and the written ``theorem`` where there is one.

        Raises
        ------
        NotAvailable
            If the parameters do not come from a fit that looks for a best
            value.

        Examples
        --------
        >>> import surpyval as surv
        >>> surv.Weibull.fit([4, 7, 9, 12, 15]).solution.check().status
        'proven'
        """
        return self._model.maximum_check()

    def compare(
        self, at: "npt.ArrayLike | None" = None, Z: Any = None
    ) -> "pd.DataFrame":
        """What each optimum that is known says of the life, side by side.

        Where a likelihood has more than one peak the fit is at the highest
        that was found, and another can be nearly as likely. The table shows
        whether the choice between them matters for what you need.

        Parameters
        ----------
        at : float or array_like, optional
            Ages at which to compare the survival, a row for each.
        Z : array_like or pandas.DataFrame, optional
            For a regression, the covariates to compare the lives at: one row.
            Without them the table has the parameters and the likelihoods
            alone.

        Returns
        -------
        pandas.DataFrame
            A column for each known optimum: ``"fit"`` first, then 2, 3 and so
            on, the highest first. A fit with one has one column. The rows are

            - each parameter (but for the one that an accelerated life model
              gives through its covariates, as ``alpha`` of a
              ``Weibull``, which has no value of its own);
            - ``log_likelihood``;
            - ``relative_likelihood``: how likely the data are there, as a
              share of that at the fit (1 for the fit, 0.5 for half as likely);
            - ``below_best``: how far the log-likelihood is below the fit's;
            - ``in_95_region``: whether it is inside the 95 % likelihood region
              of all the parameters, so that the data do not rule it out
              (twice ``below_best`` is less than the 95 % point of a
              chi-square with as many degrees of freedom as parameters).
              ``<NA>`` for a fit with sampling weights ``w``, which has no
              such region;
            - ``B10`` and ``median``, the ages by which 10 % and 50 % have
              failed; and the ``mean``, which is ``inf`` where it is infinite;
            - ``sf(100)`` and so on, for the ages in ``at``.

        Raises
        ------
        NotAvailable
            Where the fit is at no optimum of a likelihood, as one by another
            measure or whose search ran off; and for a model that has no such
            table yet. It is made for the fits of one distribution
            (``Parametric``) and for parametric regressions.

        Notes
        -----
        The relative likelihood is not the probability that an optimum is the
        right one. It compares two sets of parameters, and says nothing of how
        many others about each are as good: a low, wide peak can hold more of
        them than a high, narrow one. Standard errors and bounds describe the
        fit's own optimum alone, and none of the others.

        Examples
        --------
        >>> import surpyval as surv
        >>> model = surv.Weibull.fit([4, 7, 9, 12, 15])
        >>> table = model.solution.compare(at=5)
        >>> table.loc[["alpha", "mean", "sf(5)"]].astype(float).round(2)
        optimum    fit
        alpha    10.61
        mean      9.43
        sf(5)     0.88
        """
        why = self._why_no_optima()
        if why is None:
            table = getattr(self._model, "_compare_optima", None)
            if table is not None:
                return self._table(table, at, Z)
            raise NotAvailable(
                f"{type(self._model).__name__} has no table of its optima "
                "yet: solution.compare() is for the fits of one distribution, "
                "such as Weibull.fit(x), and for parametric regressions. "
                "solution.check() says what is proven "
                "of this fit."
            )
        raise NotAvailable(
            "solution.compare() compares the optima of a likelihood, or of a "
            "product of spacings where every one is looked for, and "
            f"{why}. For what the parameters say ask the model itself: "
            "qf(0.1), mean(), sf(100), of a regression with its Z."
        )

    def pick(self, optimum: "int | str") -> Any:
        """The model at another of its optima, for a mixture that was fitted
        with ``solve=True``.

        Parameters
        ----------
        optimum : int or str
            Which one, by its column in :meth:`compare`: 2, 3 and so on, or
            ``"fit"`` for the fit's own.

        Returns
        -------
        MixtureModel
            A copy of the model with the parameters and weights of that
            optimum, and the same data. Its covariance, bounds and criteria
            are worked out there, and its ``solution`` has the same optima,
            counted from it.

        Raises
        ------
        ValueError
            If there is no such optimum.
        NotAvailable
            For another model: fit it again with the optimum's parameters as
            ``init``.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [11, 12, 14, 15, 19, 70, 73, 96, 136, 166, 182, 187, 195]
        >>> mixture = surv.MixtureModel(surv.Weibull, m=2)
        >>> model = mixture.fit(x, solve=True)
        >>> other = model.solution.pick(2)
        >>> other.w.round(2), round(model.aic() - other.aic(), 2)
        (array([0.3, 0.7]), -3.64)
        """
        picks = getattr(self._model, "_pick_optimum", None)
        if picks is None:
            raise NotAvailable(
                "solution.pick() is for a MixtureModel fitted with "
                "solve=True. Fit this model again with the parameters of the "
                "optimum as init=, which solution.optima gives."
            )
        names = ["fit", *range(2, 1 + len(self.optima or [None]))]
        if isinstance(optimum, bool) or optimum not in names:
            raise ValueError(
                "`optimum` is the name of a column of solution.compare(), "
                f"one of {names}; got {optimum!r}."
            )
        return picks(names.index(optimum))

    def _why_no_optima(self) -> "str | None":
        """Why the fit has no optima to ask about, if so."""
        measure = self.measure
        if measure is None:
            return _NOT_A_FIT
        if self._changed:
            return _CHANGED
        if self.status == _AT_NONE:
            return (
                f"this fit ended at none: its {_WHAT.get(measure, measure)} "
                "has no finite maximum that the search found"
            )
        if self.optima == []:
            return "a count shows that these data give none"
        if measure != "likelihood" and not (
            measure == "MPS" and self._model_knows()
        ):
            return f"this fit was made by another measure ({measure})"
        return None

    def bounds(
        self,
        on: str = "sf",
        at: "npt.ArrayLike | None" = None,
        alpha_ci: float = 0.05,
    ) -> "pd.DataFrame":
        """Every range of values that the data do not rule out, by the
        likelihood-ratio test.

        A likelihood-ratio bound keeps each value that some parameters give
        which are nearly as likely as the fit's. Where a likelihood has more
        than one peak those values can be in several ranges, with values
        between them that the data do rule out. ``cb``, ``quantile_cb`` and
        ``param_cb`` give the range round the fit. This lists all of them, for
        a Weibull on truncated data. Its peaks are counted first, as
        :meth:`count_optima` does, unless it was fitted with ``solve=True``.

        Parameters
        ----------
        on : str
            What to bound: ``"sf"`` (or ``"R"``), ``"ff"`` (``"F"``) or
            ``"Hf"`` at an age; ``"qf"``, the age by which a share has failed;
            or a parameter, ``"alpha"`` or ``"beta"``.
        at : float or array_like
            The ages, or for ``"qf"`` the shares. Left out for a parameter.
        alpha_ci : float
            0.05 for 95 % ranges. For a one-sided bound, with ``alpha_ci`` on
            its one side, ask for twice that and take the furthest end.

        Returns
        -------
        pandas.DataFrame
            A row for each range, that of the fit first: ``at``, its ends
            ``lower`` and ``upper``, and

            - ``optima``: which optima have their value in it, by the names of
              :meth:`compare` (``"fit"``, 2, 3 and so on). Values in a range
              with ``"none"`` are given by parameters that get more likely all
              the way to a limit of the family, where there is no peak;
            - ``checked``: whether both ends were shown to be ends, and every
              value between them to be kept, with the rounding allowed for.

            A law that is a location and a scale has one range on data without
            truncation. The theorems are in ``docs/proofs/every_range.rst``.

        Raises
        ------
        NotAvailable
            Where the fit is at no optimum of a likelihood, and for a model
            whose ranges are not listed yet.

        Notes
        -----
        The chance that the ranges hold the true value is about
        ``1 - alpha_ci``, as for any likelihood-ratio bound; it gets nearer
        with more data, and is not exact. Two ranges do not say that one of
        them is right and the other wrong: the data cannot tell them apart.

        Warns
        -----
        UserWarning
            Where it is not shown that every range is listed, or an end was
            not checked.

        Examples
        --------
        Three groups of units, each seen from another age on:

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
        ...         solve=True,
        ...     )
        >>> model.solution.bounds("sf", at=100).round(3)
              at  lower  upper optima  checked
        0  100.0  0.014  0.178    fit     True
        1  100.0  0.292  0.648      2     True
        """
        check_alpha_ci(alpha_ci)
        why = self._why_no_optima()
        if why is not None:
            raise NotAvailable(
                "solution.bounds() lists the ranges of a likelihood-ratio "
                f"bound, and {why}."
            )
        ranges = getattr(self._model, "_bound_ranges", None)
        if ranges is None:
            raise NotAvailable(
                f"{type(self._model).__name__} has no list of its ranges yet: "
                "solution.bounds() is for the fits of one distribution, such "
                "as Weibull.fit(x). Ask the model itself for its bounds."
            )
        return ranges(on, at, alpha_ci)

    def range(self, at: "npt.ArrayLike | None" = None) -> "pd.DataFrame":
        """How far the best answers lie apart, where the data have many that
        are equally good: for a fit made with ``solve=True``.

        Truncated data can leave many Turnbull curves that are all the most
        likely. ``Turnbull.fit(..., solve=True)`` works out the lowest and the
        highest survival among them, at each age. And each of these curves
        has a line of its own on a probability plot:
        ``Weibull.fit(..., how="MPP", heuristic="Turnbull", solve=True)`` works
        out the lowest and the highest of each parameter of the line.

        Parameters
        ----------
        at : float or array_like, optional
            The ages wanted, for a ``Turnbull`` curve. Without them the table
            has the ages at which the curves can change. (Not for a line.)

        Returns
        -------
        pandas.DataFrame
            A row for each age, or for each parameter of a line, with the
            columns

            - ``lower`` and ``upper``: the two ends of the range. An end of a
              line's parameter can be infinite;
            - of a curve ``within``: how far beyond an end the true end can
              be. It is next to 0, and nan where it was not worked out. (The
              argument is written down in Theorems 44 to 46 of
              :doc:`/proofs/nonparametric`, and not checked by Lean.);
            - of a line ``at_least`` and ``at_most``: what no line's parameter
              is below, and above. They are next to the two ends, but where
              the search ran out of its allowance of work: then the true end
              is between the two. (Theorems 47 to 49 there, not checked by
              Lean either.);
            - ``lower_reached`` and ``upper_reached``: whether one of the best
              answers is at that end, or they only come as near to it as you
              like.

        Raises
        ------
        NotAvailable
            If the model was not fitted with ``solve=True``, or has no such
            range.

        Examples
        --------
        >>> import warnings
        >>> import surpyval as surv
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     model = surv.Turnbull.fit(
        ...         [2, 3, 5, 6, 7], c=[0, 1, 0, 0, 1], tl=[0, 0, 4, 4, 4],
        ...         solve=True,
        ...     )
        >>> model.solution.range(at=[2, 6]).round(3)
             lower  upper  within  lower_reached  upper_reached
        age
        2.0    0.5  0.500     0.0           True           True
        6.0    0.0  0.167     0.0          False           True
        """
        table = getattr(self._model, "_range_table", None)
        found = None if table is None else table(at)
        if found is None:
            raise NotAvailable(
                "solution.range() is of a fit made with solve=True that looks "
                "at every best answer: Turnbull.fit(..., solve=True), or a "
                "probability plot with how='MPP', heuristic='Turnbull', "
                "solve=True."
            )
        return found

    def _table(self, table: Any, at: Any, Z: Any) -> "pd.DataFrame":
        """``table`` of the model, with the covariates where it takes them."""
        if "Z" in signature(table).parameters:
            return table(at, Z)
        if Z is not None:
            raise ValueError(
                f"A {type(self._model).__name__} has no covariates: leave Z "
                "out of solution.compare()."
            )
        return table(at)

    def __repr__(self) -> str:
        measure = self.measure
        ranged = getattr(self._model, "_range_in_words", str)()
        if measure is None and ranged:
            return f"Range of the best answers: {ranged}"
        if measure is None:
            return f"No solution: {_NOT_A_FIT}"
        lines = [
            f"Solution of a fit by {measure}",
            f"  Status             : {self._status_in_words()}",
        ]
        if self.exists is not None or self.status != _NO_LIKELIHOOD:
            exists = existence_in_words(self._model)
            if exists == "yes, argued" and self._is_there_one():
                # (the theorem of the count says that too)
                exists = "yes, proven"
            lines.append(f"  Best answer exists : {exists}")
        if self.best_of is not None:
            by = _grounds(self._model._proof.theorem)
            lines.append(f"  The best of        : {self.best_of}, {by}")
        if self.gap is not None:
            # (what every proof is within, but for the weights of a fit)
            within = _rounded_up(max(self.gap, 1e-6))
            best = f"the best {MEASURES[measure]}"
            lines.append(f"  Within             : {within} of {best}")
        number, optima = self.n_optima, self.optima or []
        known = "not known"
        if number is not None:
            known = f"{number} found, not known whether more"
            known += getattr(self._model, "_how_to_count", str)()
            if self._model_knows():
                known = self._model._optima_in_words()
        elif self.status == _AT_NONE and not self._changed:
            known = "the fit ended at none"
        lines.append(f"  Optima             : {known}")
        if number is not None and len(optima) > 1:
            below = optima[1].below_best
            share = float(np.exp(-below))
            shown = f"{share:.2f}" if share >= 0.01 else f"{share:.1g}"
            next_one = f"a relative likelihood of {shown}"
            if measure == "MPS":
                next_one = f"a log product of spacings {below:.2g} lower"
            lines.append(
                f"The next has {next_one}: compare() sets them side by side."
            )
        if ranged:
            lines.append(f"  Range              : {ranged}")
        return "\n".join(lines)

    def _status_in_words(self) -> str:
        """The status, or for a fit by another measure than a likelihood how
        its answer was found."""
        if self.status != _NO_LIKELIHOOD:
            return self.status
        proof = getattr(self._model, "_proof", None)
        if proof is not None:
            return STATUSES[proof.status]
        how = getattr(self._model, "optimizer", None)
        if self.measure == "MPP" and getattr(self._model, "offset", False):
            return "a line worked out directly, its offset found by a search"
        if self.measure == "MPP" or how in ("closed-form", "direct"):
            return "worked out directly, no search"
        ended = getattr(getattr(self._model, "res", None), "success", None)
        if ended is None:
            saved = getattr(self._model, "_saved_how_found", None) or {}
            ended = saved.get("settled")
        if ended is None:
            return "no likelihood: check() says what is known"
        settled = "settled" if ended else "did not settle"
        return f"found by a search ({how}), which {settled}"


def _rounded_up(size: float) -> str:
    """``size`` to one digit, and never less than it is.

    Examples
    --------
    >>> from surpyval.utils.solution import _rounded_up
    >>> _rounded_up(1.379e-05), _rounded_up(1e-06)
    ('2e-05', '1e-06')
    """
    shown = f"{size:.0e}"
    if float(shown) < size:
        digit, power = shown.split("e")
        shown = f"{int(digit) + 1}e{power}"
    return f"{float(shown):.0e}"
