"""The answer that a fit found, as one object: ``model.solution``.

A fitted model describes a life. :class:`Solution` describes the answer to the
fit that made it: what the search reached, whether a better one can exist, and
how many optima what was optimised has. It keeps nothing of its own. It is made
when it is asked for, and reads what the model holds.

A family says more of its optima by three methods, which are looked for on the
model: ``_number_of_optima`` (an int or ``None``, at once),
``_other_optima`` (a list of :class:`Optimum`) and ``_count_optima`` (an
:class:`OptimaCount`, which may take its time); and by ``_compare_optima(at)``,
the table."""

from inspect import signature
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.errors import NotAvailable
from surpyval.utils.maximum_check import (
    MEASURES,
    STATUSES,
    MaximumCheck,
    changed,
    existence_in_words,
    measure_of,
)
from surpyval.utils.no_maximum import PASSED_CHECKS

if TYPE_CHECKING:
    import pandas as pd


class Optimum(NamedTuple):
    """An optimum of what a fit optimised: its ``params``, in the order of the
    model's own, and how far its log-likelihood is ``below_best``, the fit's
    (0 for the fit itself).

    Examples
    --------
    >>> import surpyval as surv
    >>> (own,) = surv.Weibull.fit([4, 7, 9, 12, 15]).solution.optima
    >>> own.params.round(2), own.below_best
    (array([10.61,  2.72]), 0.0)
    """

    params: npt.NDArray
    below_best: float


class OptimaCount(NamedTuple):
    """How many optima there are, and how sure that is.

    ``number`` is the number, or ``None``. ``how`` is ``"exactly"`` or ``"at
    most"``, which are proven, by the ``theorem`` named; ``"at least"``, for
    those that a search found; or ``"not known"``. ``why`` says it in words.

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

    def __str__(self) -> str:
        if self.number is None:
            return f"not known: {self.why}" if self.why else "not known"
        if self.how == "at least":
            more = ", not known whether more" if self.number == 1 else ""
            return f"at least {self.number} found{more}"
        return f"{self.how} {self.number}, proven ({self.theorem})"


#: The states of a fit that ended at no optimum of its likelihood
_AT_NONE = "no finite maximum"
#: That of a fit by another measure
_NO_LIKELIHOOD = "not applicable"
_NOT_A_FIT = (
    "its parameters do not come from a fit that looks for a best value"
)
_CHANGED = "the parameters were changed after the fit"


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
        fit by another measure than a likelihood, or ``"unknown"``, also once
        the parameters were changed by hand.
    gap : float or None
        The most that any other parameters can be better by, where that was
        worked out (``model.maximum_gap`` is short for it).
    exists : bool or None
        Whether there is a best answer at all: ``True`` or ``False`` where that
        is shown.
    measure : str or None
        What the fit optimised: ``"likelihood"``, ``"partial likelihood"``,
        ``"MPS"``, ``"MSE"``, ``"MPP"``, ``"MOM"`` or ``"estimating
        equations"``. ``None`` where the parameters do not come from a fit.
    optima : list of Optimum or None
        The optima that are known, the fit's own first and then the others,
        the highest first: the ``params`` of each, and how far its
        log-likelihood is ``below_best``, the fit's. Empty
        where the fit ended at none.
    n_optima : int or None
        How many are known. It is 1 where a theorem says that there is one at
        most, and else as many as were found; there can then be more.
        ``None`` where nothing has looked for others. :meth:`count_optima` says
        which it is.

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
      Best answer exists : yes, argued
      Within             : 1e-06 of the best log-likelihood
      Optima             : 3 found, and there can be more
    The next is 0.69 below the fit: compare() sets them side by side.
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
        return "unknown" if self._changed else str(self._model.maximum)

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
        first = Optimum(np.array(own, dtype=float), 0.0)
        return [first, *(others() if others is not None else [])]

    @property
    def n_optima(self) -> "int | None":
        """How many optima are known (see the class's attributes)."""
        known = getattr(self._model, "_number_of_optima", None)
        return None if known is None or self._changed else known()

    def count_optima(self) -> OptimaCount:
        """How many optima there are, and how sure that is.

        The number that a search finds is not the number there are: it can miss
        one. So the answer says how it is known.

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

        The same ages of units that are only in the data because they failed
        by 20. A search found one optimum, and no theorem says that it is
        alone:

        >>> print(surv.Weibull.fit(x, tr=20).solution.count_optima())
        at least 1 found, not known whether more
        """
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
        counted = getattr(self._model, "_count_optima", None)
        if counted is None:
            why = "no search for others is made for this model"
            if self.status not in (*PASSED_CHECKS, "local maximum"):
                return OptimaCount(None, "not known", why)
            return OptimaCount(1, "at least", f"the fit's own: {why}")
        return counted()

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

            - each parameter;
            - ``log_likelihood``, and how far it is ``below_best``, that of
              the fit;
            - ``relative_likelihood``, e to the power of minus that: how
              likely the data are there, for 1 at the fit;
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
        measure = self.measure
        if measure is None:
            why = _NOT_A_FIT
        elif self._changed:
            why = _CHANGED
        elif self.status == _AT_NONE:
            why = (
                "this fit ended at none: its likelihood has no finite maximum "
                "that the search found"
            )
        elif measure != "likelihood":
            why = f"this fit was made by its {MEASURES[measure]}"
        else:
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
            "solution.compare() compares the optima of a likelihood, and "
            f"{why}. For what the parameters say ask the model itself: "
            "qf(0.1), mean(), sf(100)."
        )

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
        if measure is None:
            return f"No solution: {_NOT_A_FIT}"
        lines = [
            f"Solution of a fit by {measure}",
            f"  Status             : {self._status_in_words()}",
        ]
        if self.exists is not None or self.status != _NO_LIKELIHOOD:
            exists = existence_in_words(self._model)
            lines.append(f"  Best answer exists : {exists}")
        if self.gap is not None:
            # (what every proof is within, but for the weights of a fit)
            within = max(self.gap, 1e-6)
            best = f"the best {MEASURES[measure]}"
            lines.append(f"  Within             : {within:.1g} of {best}")
        number, optima = self.n_optima, self.optima or []
        known = "not known"
        if number is not None:
            sure = self._one_at_most()
            known = f"{number} found, and there can be more"
            known = "1, and no more by a theorem" if sure else known
        elif self.status == _AT_NONE and not self._changed:
            known = "the fit ended at none"
        lines.append(f"  Optima             : {known}")
        if len(optima) > 1:
            lines.append(
                f"The next is {optima[1].below_best:.3g} below the fit: "
                "compare() sets them side by side."
            )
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
        if self.measure == "MPP" or how == "closed-form":
            return "worked out directly, no search"
        ended = getattr(getattr(self._model, "res", None), "success", None)
        if ended is None:
            return "no likelihood: check() says what is known"
        settled = "settled" if ended else "did not settle"
        return f"found by a search ({how}), which {settled}"

    def _one_at_most(self) -> bool:
        """Whether a theorem says that there is one optimum at most."""
        told = getattr(self._model, "_has_one_optimum_at_most", None)
        return told is not None and bool(told())
