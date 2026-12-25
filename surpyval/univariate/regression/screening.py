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
        self, names: list, utility: npt.NDArray, d: int, method: str
    ) -> None:
        self.names = list(names)
        self.utility = np.asarray(utility, dtype=float)
        self.method = method
        # Largest first; a stable sort keeps tied columns in their order.
        self.order = np.argsort(-self.utility, kind="stable")
        self.d = int(d)
        self.kept_index = self.order[: self.d]
        self.kept = [self.names[j] for j in self.kept_index]

    def __len__(self) -> int:
        return self.d

    def __repr__(self) -> str:
        return (
            "Sure independence screening by {}: kept {} of {} covariates "
            "({})".format(
                self.method,
                self.d,
                len(self.names),
                ", ".join(self.kept[:5])
                + (" and {} more".format(self.d - 5) if self.d > 5 else ""),
            )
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
                "kept": np.arange(len(self.names)) < self.d,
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


def sure_screening(
    fit: Callable[..., Any],
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    d: int | None = None,
    utility: str = "likelihood",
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
    """
    from surpyval.utils.validation import check_option

    check_option("utility", utility, UTILITIES)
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
    u = np.empty(p)
    warned: list[str] = []
    first = ""
    for j in range(p):
        # (a covariate that separates the events has a likelihood to rank by,
        # though no estimate)
        with collecting_warnings() as caught, fit_anyway():
            model = fit(times, values[:, [j]], **kwargs)
        if caught:
            warned.append(names[j])
            first = first or str(caught[0].message)
        u[j] = -float(model.neg_ll())
    if warned:
        import warnings

        from surpyval.utils.warnings import named

        warnings.warn(
            "{} of {} marginal fits warned ({}); the first said: {} Their "
            "utilities are those of the fits as returned; check those "
            "columns (for example one that separates the events, whose "
            "likelihood has no finite maximum, ranks near the top).".format(
                len(warned), p, named(warned), first
            ),
            stacklevel=caller_stacklevel(),
        )
    return Screening(names, u, int(d), utility)
