"""Sure independence screening: rank the covariates one at a time and keep
the strongest, before a penalised fit, when there are more covariates than
units (:func:`sure_screening`).

Fan, Feng and Wu (2010) rank each covariate by its marginal utility, the
maximised partial log-likelihood of the Cox model with that covariate
alone, and keep the ``d`` largest. Each marginal fit has one coefficient,
so it exists however many covariates there are; the kept set is then small
enough for a penalised fit (:func:`~surpyval.penalty_path`) to choose
from. Under the conditions of their paper the kept set contains the
covariates that matter with probability tending to 1 ("sure screening").

**Iterated screening** (``iterate=True``; ISIS, Fan, Samworth and Wu 2009;
Fan, Feng and Wu 2010) is for what one pass gets wrong: a covariate that
matters only jointly with others (its marginal effect cancelled by a
correlated one) is missed, and one that is only correlated with an
important covariate is kept. With at most ``d`` to keep:

1. Keep the ``floor(2 d / 3)`` covariates of the largest marginal
   utility, and fit them together with a penalty that sets coefficients to
   0: those left are the set :math:`M`.
2. Give every other covariate its *conditional* utility, the maximised
   log-likelihood of the fit with it and all of :math:`M`; add the
   ``d - |M|`` largest to :math:`M`, and fit them all with the penalty
   again. The covariates left are the new :math:`M`, from which earlier
   ones may have gone.
3. Stop when :math:`M` has ``d`` covariates or is one it was before, or
   after ``max_iter`` rounds.

The papers, and R's ``SIS``, take SCAD for the penalised fits. SurPyval has
no such penalty: it uses the lasso or elastic net (``l1_ratio``), or the
adaptive lasso (``adaptive=True``), with the penalty chosen on the path by
BIC or AIC. The lasso shrinks what it keeps and tends to keep a few more
(the adaptive lasso fewer), so the set can differ from ``SIS``'s. The
papers' two variants that split the sample in halves are not offered.

R's ``SIS`` package (version 1.5) screens a Cox model differently: it
ranks the covariates by the absolute correlation of each with the observed
time, censored or not (its ``margcoef`` for ``family = "cox"``).
``utility="correlation"`` gives that ranking, to reproduce it; it ignores
the censoring, so the default is the paper's likelihood.

Screening is a step before a fit, not an estimate: it has no standard
errors or bounds, and a fit after it is a fit after a selection (refit the
unpenalised model on covariates chosen before seeing the data for
inference).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.warnings import caller_stacklevel, collecting_warnings

if TYPE_CHECKING:
    import pandas as pd

#: The marginal utilities :func:`sure_screening` ranks by.
UTILITIES = ("likelihood", "correlation")


class Screening:
    """
    What :func:`sure_screening` ranked and kept.

    Attributes
    ----------
    names : list of str
        The covariates, in the columns' order (``Z``'s column names, else
        ``coef_j``).
    utility : ndarray
        Each covariate's marginal utility: the maximised log-likelihood of
        the fit with that covariate alone (``utility="likelihood"``), or
        the absolute correlation of the covariate with the times
        (``"correlation"``).
    order : ndarray
        The columns' indices from the largest utility to the smallest
        (ties in the columns' order).
    d : int
        How many were kept.
    kept_index : ndarray
        The indices of the kept columns, largest utility first.
    kept : list of str
        Their names.
    method : str
        The utility ranked by.
    iterations : list of dict or None
        For an iterated screening, each round's ``"added"`` (the names
        that joined the penalised fit), ``"kept"`` (those it left) and
        ``"penalizer"`` (the penalty chosen); ``None`` for one pass. The
        ``utility`` and ``order`` are the first round's, the marginal ones,
        and ``d`` may be fewer than asked for.
    stopped : str or None
        Why the iteration stopped: ``"full"`` (``d`` covariates),
        ``"repeated"`` (a set it had before) or ``"max_iter"``.

    Examples
    --------
    >>> from surpyval import CoxPH, sure_screening
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> cols = ["fin", "age", "race", "wexp", "mar", "paro", "prio"]
    >>> s = sure_screening(
    ...     CoxPH.fit, df["week"], df[cols], c=1 - df["arrest"], d=3
    ... )
    >>> s.kept
    ['age', 'prio', 'wexp']
    """

    def __init__(
        self,
        names: list,
        utility: npt.NDArray,
        d: int,
        method: str,
        final: list[int] | None = None,
        iterations: list[dict] | None = None,
        stopped: str | None = None,
    ) -> None:
        self.names = list(names)
        self.utility = np.asarray(utility, dtype=float)
        self.method = method
        # Largest first; a stable sort keeps tied columns in their order.
        self.order = np.argsort(-self.utility, kind="stable")
        self.iterations = iterations
        self.stopped = stopped
        if final is None:
            self.kept_index = self.order[: int(d)]
        else:
            self.kept_index = self.order[np.isin(self.order, final)]
        self.d = int(self.kept_index.size)
        self.kept = [self.names[j] for j in self.kept_index]

    def __len__(self) -> int:
        return self.d

    def __repr__(self) -> str:
        return "{} screening by {}: kept {} of {} covariates ({})".format(
            (
                "Sure independence"
                if self.iterations is None
                else "Iterated sure independence"
            ),
            self.method,
            self.d,
            len(self.names),
            ", ".join(self.kept[:5])
            + (" and {} more".format(self.d - 5) if self.d > 5 else ""),
        ) + (
            ""
            if self.iterations is None
            else f" in {len(self.iterations)} round(s)"
        )

    def table(self) -> pd.DataFrame:
        """One row per covariate, largest utility first: its ``name``,
        ``utility``, ``rank`` (1 the largest) and whether it was
        ``kept``."""
        import pandas as pd

        return pd.DataFrame(
            {
                "name": [self.names[j] for j in self.order],
                "utility": self.utility[self.order],
                "rank": np.arange(1, len(self.names) + 1),
                "kept": np.isin(self.order, self.kept_index),
            }
        )


def default_d(n_units: int, p: int) -> int:
    """R ``SIS``'s number of covariates kept for a Cox model,
    ``floor(n / (4 log n))`` with ``n`` the number of units, at least 1
    and at most ``p``."""
    d = int(np.floor(n_units / (4.0 * np.log(n_units)))) if n_units > 1 else 1
    return int(min(max(d, 1), p))


def _columns(Z: Any) -> tuple[npt.NDArray, list]:
    """``Z`` as a 2-D float array and its column names."""
    names = list(getattr(Z, "columns", []))
    values = np.asarray(Z, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2:
        raise ValueError(
            "`Z` must be one row per unit and one column per covariate; "
            "got shape {}.".format(values.shape)
        )
    if not names:
        names = [f"coef_{j}" for j in range(values.shape[1])]
    return values, [str(v) for v in names]


def _check_iteration(
    utility: str, l1_ratio: float, criterion: str, max_iter: int
) -> None:
    """Refuse options with which :func:`sure_screening` cannot iterate."""
    from surpyval.utils.validation import check_option

    from .penalty_path import CRITERIA

    if utility != "likelihood":
        raise ValueError(
            "iterate=True ranks by what a covariate adds to the likelihood "
            f"of those kept, which utility={utility!r} does not have: use "
            "utility='likelihood'."
        )
    check_option("criterion", criterion, CRITERIA)
    if not 0 < l1_ratio <= 1:
        raise ValueError(
            "`l1_ratio` must be above 0 and at most 1 with iterate=True (a "
            f"ridge fit drops no covariate); got {l1_ratio!r}."
        )
    if not (int(max_iter) == max_iter and max_iter >= 1):
        raise ValueError(
            f"`max_iter` must be a whole number of at least 1; got "
            f"{max_iter!r}."
        )


def _iterated(
    marginal: npt.NDArray,
    d: int,
    gains: Callable[[list[int], npt.NDArray], npt.NDArray],
    penalised: Callable[[list[int]], tuple[list[int], float]],
    max_iter: int,
    names: list,
) -> tuple[list[int], list[dict], str]:
    """Iterated screening: ``(the columns kept, each round, why it
    stopped)``. ``gains(M, others)`` is each other column's utility given
    the set ``M``, and ``penalised(columns)`` the columns a penalised fit
    leaves with its penalty."""
    p = marginal.size
    ranked = np.argsort(-marginal, kind="stable")
    added = [int(j) for j in ranked[: max(2 * d // 3, 1)]]
    kept: list[int] = []
    seen: list[frozenset] = []
    rounds: list[dict] = []
    for _ in range(max_iter):
        kept, penalizer = penalised(sorted(kept + added))
        rounds.append(
            {
                "added": [names[j] for j in added],
                "kept": [names[j] for j in kept],
                "penalizer": penalizer,
            }
        )
        if len(kept) >= d:
            return kept, rounds, "full"
        if frozenset(kept) in seen:
            return kept, rounds, "repeated"
        seen.append(frozenset(kept))
        others = np.setdiff1d(np.arange(p), kept)
        if not others.size:
            return kept, rounds, "full"
        gain = gains(kept, others)
        best = np.argsort(-gain, kind="stable")[: d - len(kept)]
        added = [int(j) for j in others[best]]
    return kept, rounds, "max_iter"


def sure_screening(
    fit: Callable[..., Any],
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    d: int | None = None,
    utility: str = "likelihood",
    iterate: bool = False,
    l1_ratio: float = 1.0,
    adaptive: bool = False,
    criterion: str = "bic",
    max_iter: int = 10,
    **kwargs: Any,
) -> Screening:
    """
    Rank the covariates of a regression one at a time and keep the ``d``
    strongest: sure independence screening (Fan, Feng and Wu 2010).

    Each column of ``Z`` is fitted alone, ``fit(x, Z[:, [j]], **kwargs)``,
    and ranked by its marginal utility, the maximised log-likelihood of
    that fit (the partial likelihood for ``CoxPH.fit``, Fan, Feng and
    Wu's choice; any likelihood fit that takes ``x`` and ``Z`` first
    works). The ``d`` largest are kept. Use it when there are more
    covariates than units, or too many for a penalised fit, and then fit
    the kept columns, for example with :func:`~surpyval.penalty_path`.

    Parameters
    ----------
    fit : callable
        The regression's fit, such as ``CoxPH.fit``.
    x : array_like
        The times, as for ``fit``.
    Z : array_like
        The covariates, one column per covariate (a DataFrame's column
        names name them).
    d : int, optional
        How many to keep. Default ``floor(n / (4 log n))`` with ``n`` the
        number of units (the rows), at most the number of columns: R
        ``SIS``'s default for a Cox model.
    utility : str, optional
        ``"likelihood"`` (the default): the maximised log-likelihood of
        each marginal fit. ``"correlation"``: the absolute correlation of
        each column with ``x``, ignoring the censoring, which is what R
        ``SIS`` 1.5 ranks a Cox model's covariates by; offered to
        reproduce it, and fits nothing.
    iterate : bool, optional
        Iterated screening (ISIS; see
        :mod:`~surpyval.univariate.regression.screening`): alternate
        screening on what each covariate adds to those kept with a
        penalised fit that drops some, keeping at most ``d``. For
        covariates that matter only jointly. ``fit`` must take a
        ``penalizer``, as ``CoxPH.fit`` does. Default ``False``, one pass.
    l1_ratio, adaptive : float, bool, optional
        With ``iterate=True``: the penalised fits' ``l1_ratio``, above 0
        (1, the lasso, by default), and whether they are the adaptive
        lasso, as for :func:`~surpyval.penalty_path`.
    criterion : {"bic", "aic"}, optional
        With ``iterate=True``: what chooses their penalty.
    max_iter : int, optional
        With ``iterate=True``: the most rounds, 10 by default (R
        ``SIS``'s).
    **kwargs
        The other arguments of ``fit``, by name (``c``, ``n``, ``t``,
        ``tie_method``, ...).

    Returns
    -------
    Screening
        The utilities, the ranking and the kept columns (``kept``,
        ``kept_index``), with ``table()``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import CoxPH, sure_screening, penalty_path
    >>> rng = np.random.default_rng(1)
    >>> Z = rng.normal(size=(100, 200))   # 200 covariates, 100 units
    >>> x = rng.exponential(np.exp(-(Z[:, 3] - Z[:, 7])))
    >>> s = sure_screening(CoxPH.fit, x, Z)
    >>> s.d, s.kept_index.tolist()
    (5, [7, 3, 143, 59, 24])
    >>> path = penalty_path(CoxPH.fit, x, Z[:, s.kept_index], l1_ratio=1,
    ...                     n_penalties=5)

    A covariate that matters but looks as if it did not, because another
    hides it, is found by iterating:

    >>> Z = rng.normal(size=(100, 30))
    >>> Z[:, 9] = 0.8 * Z[:, 3] + 0.6 * Z[:, 9]    # (correlated with 3)
    >>> x = rng.exponential(np.exp(-(2 * Z[:, 3] - 2.5 * Z[:, 9])))
    >>> sure_screening(CoxPH.fit, x, Z).kept_index.tolist()
    [9, 6, 29, 1, 22]
    >>> sure_screening(
    ...     CoxPH.fit, x, Z, iterate=True, adaptive=True
    ... ).kept_index.tolist()
    [9, 3]
    """
    from surpyval.utils.validation import check_option

    check_option("utility", utility, UTILITIES)
    if iterate:
        _check_iteration(utility, l1_ratio, criterion, max_iter)
    values, names = _columns(Z)
    times = np.asarray(x, dtype=float)
    N, p = values.shape
    if times.shape[0] != N:
        raise ValueError(
            "`x` and `Z` must have one row per unit each; got {} times and "
            "{} rows of `Z`.".format(times.shape[0], N)
        )
    if "n" in kwargs and kwargs["n"] is not None:
        counts = np.asarray(kwargs["n"], dtype=float)
        n_units = int(round(float(np.sum(counts))))
    else:
        n_units = N
    if d is None:
        d = default_d(n_units, p)
    elif not (int(d) == d and 1 <= d <= p):
        raise ValueError(
            "`d`, the number of covariates kept, must be a whole number "
            "from 1 to the number of columns of `Z` ({}); got {!r}.".format(
                p, d
            )
        )
    constant = [names[j] for j in range(p) if np.ptp(values[:, j]) == 0]
    if constant:
        from surpyval.utils.warnings import named

        raise ValueError(
            "Columns of `Z` that do not vary carry no information and have "
            "no marginal fit: {}. Drop them before screening.".format(
                named(constant)
            )
        )
    if utility == "correlation":
        if times.ndim != 1:
            raise ValueError(
                "utility='correlation' takes one time per row (`x` of "
                "shape (N,)), as R SIS; for interval or other times use "
                "utility='likelihood'."
            )
        zc = values - values.mean(axis=0)
        xc = times - times.mean()
        denom = np.sqrt((zc**2).sum(axis=0) * (xc**2).sum())
        u = np.abs(xc @ zc) / denom
        return Screening(names, u, int(d), utility)
    warned: dict[str, str] = {}

    def gains(base: list[int], others: npt.NDArray) -> npt.NDArray:
        """The maximised log-likelihood of the fit with each of ``others``
        and all of ``base``."""
        out = np.empty(others.size)
        for k, j in enumerate(others):
            # (a covariate that separates the events has a likelihood to
            # rank by, though no estimate)
            with collecting_warnings() as caught, fit_anyway():
                model = fit(times, values[:, [*base, j]], **kwargs)
            if caught:
                warned.setdefault(names[j], str(caught[0].message))
            out[k] = -float(model.neg_ll())
        return out

    u = gains([], np.arange(p))
    result = Screening(names, u, int(d), utility)
    if iterate:

        def penalised(columns: list[int]) -> tuple[list[int], float]:
            from .penalty_path import penalty_path

            path = penalty_path(
                fit,
                times,
                values[:, columns],
                l1_ratio=l1_ratio,
                adaptive=True if adaptive else None,
                **kwargs,
            )
            best = path.best(criterion)
            left = np.flatnonzero(np.asarray(best.params, dtype=float) != 0)
            return [columns[k] for k in left], path.best_penalizer(criterion)

        final, rounds, why = _iterated(
            u, int(d), gains, penalised, int(max_iter), names
        )
        result = Screening(names, u, int(d), utility, final, rounds, why)
    if warned:
        import warnings

        from surpyval.utils.warnings import named

        warnings.warn(
            "{} of {} marginal fits warned ({}); the first said: {} Their "
            "utilities are those of the fits as returned; check those "
            "columns (for example one that separates the events, whose "
            "likelihood has no finite maximum, ranks near the top).".format(
                len(warned),
                p,
                named(list(warned)),
                next(iter(warned.values())),
            ),
            stacklevel=caller_stacklevel(),
        )
    return result
