r"""Covariates that change over the counts of a discrete-time hazard
regression: the rows a fit takes, and the covariates in force on each
count of a path.

Lives are counted in whole units (landings, cycles, shots), so a
covariate acts on whole counts: a row ``(xl, xr]`` of a unit holds the
covariates of its counts ``xl + 1, ..., xr``, and a covariate that
changes at count ``a`` has its old value on count ``a`` and its new one
from count ``a + 1``, as in every ``fit_tvc`` of the package. A change
between two counts (at 4.5, say) acts from the next count, by the same
rule: the count ``k`` takes the row with ``xl < k <= xr``.

The likelihood of a unit is a product of Bernoulli trials, one per count
at risk, so the rows of a unit are its delayed-entry rows, and
:mod:`surpyval.univariate.discrete_time_regression` fits them as they are
(Allison 1982; Tutz and Schmid 2016). What the rows of one unit share is
the unit: the bootstrap and the jackknife draw units, not rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.serialisation import Codec
from surpyval.utils.data_json import label, label_back
from surpyval.utils.ids import id_array, plain_ids

if TYPE_CHECKING:
    import pandas as pd

    from .discrete_time_regression import DiscreteTimeRegressionModel

__all__: list[str] = []

# A time this close to a whole count is that count (a change-point worked
# out as 0.1 * 30, say).
_WHOLE = 1e-9

#: The unit of each row, as JSON keeps it (:func:`~surpyval.utils.data_json.
#: label`).
UNIT_IDS = Codec(
    lambda ids: [label(v) for v in ids],
    lambda ids: id_array([label_back(v) for v in ids]),
)


def _snapped(values: npt.NDArray) -> npt.NDArray:
    """``values``, those within ``_WHOLE`` of a whole number put on it."""
    near = np.round(values)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(values - near) <= _WHOLE, near, values)


def _plain(unit: Any) -> Any:
    """A unit's id as a message shows it, with no numpy scalar."""
    return plain_ids([unit])[0]


def _refuse_fraction(name: str, value: float, unit: Any, what: str) -> None:
    raise ValueError(
        f"{name} must be a whole count where a unit's follow-up starts or "
        f"ends, and unit {_plain(unit)!r} has {name} = {value:g}, {what}. "
        "Only a change of covariate from one row to the next may fall between "
        "two counts. Round the count, or group the counts first."
    )


def _shared_counts(ident: npt.NDArray, n: npt.NDArray) -> None:
    """Refuse counts ``n`` that are not whole, or that change within a
    unit (rows in unit order): ``n`` is the number of units that share the
    whole history."""
    if np.any(~np.isfinite(n)) or np.any(n < 0) or np.any(n != np.floor(n)):
        raise ValueError(
            "n must be whole numbers of 0 or more: the number of units "
            "that share each history."
        )
    same = ident[1:] == ident[:-1]
    moved = np.flatnonzero(same & (n[1:] != n[:-1]))
    if moved.size:
        r = int(moved[0])
        raise ValueError(
            f"n must be the same on every row of a unit, and unit "
            f"{_plain(ident[r])!r} has n = {n[r]:g} and then {n[r + 1]:g}: it "
            "is the number of units that share the whole history. Give units "
            "that leave at different counts ids of their own."
        )


def unit_rows(
    i: npt.ArrayLike,
    xl: npt.ArrayLike,
    xr: npt.ArrayLike,
    c: npt.ArrayLike,
    Z: npt.ArrayLike,
    n: npt.ArrayLike | None,
) -> tuple[
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
]:
    """The start-stop rows of ``fit_tvc`` as the rows of whole counts the
    discrete-time fit takes, ``(x, c, n, tl, Z, i)``, sorted by unit and
    entry: checked as every start-stop fit's (``handle_tvc``: no overlap,
    one failure at most, on the last row; a gap is a time not at risk),
    then in whole counts from 0, a change between two counts taken from
    the next one, and a row that covers no count left out."""
    from surpyval.univariate.regression.proportional_hazards.tvc import (
        handle_tvc,
    )

    x, c_, n_, tl, Z_, ident = handle_tvc(
        id_array(i), _snapped(_numbers(xl, "xl")), _numbers(xr, "xr"), c, Z, n
    )
    x = _snapped(x)
    if np.any(tl < 0):
        r = int(np.flatnonzero(tl < 0)[0])
        raise ValueError(
            f"xl must be 0 or more, and unit {_plain(ident[r])!r} has xl = "
            f"{tl[r]:g}: counts start at 1, and a unit followed from its "
            "first count has xl = 0."
        )
    _shared_counts(ident, n_)
    same = ident[1:] == ident[:-1]
    meets = same & (np.abs(tl[1:] - x[:-1]) <= _WHOLE)
    from_last, to_next = np.r_[False, meets], np.r_[meets, False]
    for name, edge, inner, what in (
        ("xl", tl, from_last, "where no row of the unit ends"),
        ("xr", x, to_next, "where no row of the unit starts"),
    ):
        bad = np.flatnonzero(~inner & (edge != np.floor(edge)))
        if bad.size:
            r = int(bad[0])
            _refuse_fraction(name, edge[r], ident[r], what)
    x, tl = np.floor(x), np.floor(tl)
    use = (x > tl) & (n_ > 0)
    return x[use], c_[use].astype(float), n_[use], tl[use], Z_[use], ident[use]


def _numbers(values: Any, name: str) -> npt.NDArray:
    from surpyval.utils.shapes import numeric_array

    return numeric_array(values, name)


def on_counts(path: Any, counts: npt.NDArray) -> npt.NDArray:
    """The covariates in force on the whole ``counts`` (1 or more,
    increasing), one row each, along ``path``: a ``StepSchedule``, whose
    change at ``a`` acts from the count after ``a``, or a
    ``CovariatePath``, read at each count (before a jump there)."""
    from surpyval.univariate.regression.tvc_path import CovariatePath
    from surpyval.univariate.regression.tvc_schedule import segments_from

    if counts.size == 0:
        return np.zeros((0, path.p))
    if isinstance(path, CovariatePath):
        return np.asarray(path(counts), dtype=float)
    lo = min(path.start, 0.0)
    starts, _, Z = segments_from(path, lo, float(counts[-1]))
    return Z[np.searchsorted(_snapped(starts), counts, side="left") - 1]


class DiscreteTVCFitMixin:
    """The other entry points of ``DiscreteTimeRegression.fit_tvc``: a
    covariate timeline, and DataFrames."""

    if TYPE_CHECKING:

        def fit_tvc(
            self, *args: Any, **kwargs: Any
        ) -> DiscreteTimeRegressionModel: ...

    def fit_tvc_timeline(
        self,
        i: npt.ArrayLike,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike,
        n: npt.ArrayLike | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        w: Any = None,
    ) -> DiscreteTimeRegressionModel:
        """Fit covariates that change over the counts from a *timeline*:
        each row of a unit gives the value ``Z`` in force after count
        ``x``, until the unit's next row, and its last row the count it
        failed on (``c = 0``) or was last seen to survive (``c = 1``). The
        timeline is put into start-stop rows and fitted by
        :meth:`fit_tvc`.

        Parameters
        ----------
        i : array like
            The unit of each row.
        x : array like
            The count after which each row's covariates act, increasing
            within a unit: the first is the unit's entry (0 for one
            followed from its first count), the last its failure or
            censoring.
        Z : array like
            The covariates from ``x`` on; the value on a unit's last row
            is not read.
        c : array like
            0 for a failure, 1 for a censored unit, read from each unit's
            last row.
        n : array like, optional
            The number of units that share the history, read from its last
            row.
        link, baseline, w
            As for :meth:`fit_tvc`.

        Returns
        -------
        DiscreteTimeRegressionModel

        Examples
        --------
        Unit 0 is loaded from count 3 and fails on count 5:

        >>> from surpyval import DiscreteTimeRegression
        >>> i = [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5]
        >>> x = [0, 2, 5, 0, 3, 0, 1, 4, 0, 6, 0, 2, 0, 5]
        >>> Z = [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]
        >>> c = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
        >>> model = DiscreteTimeRegression.fit_tvc_timeline(
        ...     i, x, Z, c, baseline="constant")
        >>> model.params.round(4)
        array([-2.4417,  1.1037])
        """
        from surpyval.univariate.regression.proportional_hazards.tvc import (
            handle_tvc_timeline,
        )

        i_, xl, xr, c_, Z_, n_ = handle_tvc_timeline(i, x, Z, c, n)
        return self.fit_tvc(
            i_, xl, xr, c_, Z_, n_, link=link, baseline=baseline, w=w
        )

    def fit_tvc_from_df(
        self,
        df: pd.DataFrame,
        i_col: str,
        xl_col: str,
        xr_col: str,
        c_col: str,
        Z_cols: str | list[str] | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        w_col: str | None = None,
    ) -> DiscreteTimeRegressionModel:
        """:meth:`fit_tvc` from a DataFrame (pandas, or a Polars or Arrow
        table) of start-stop rows: the columns by name, and the covariates
        by ``Z_cols`` or a ``formula``.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import DiscreteTimeRegression
        >>> df = pd.DataFrame({
        ...     "tyre": [0, 0, 1, 2, 2, 3, 4, 5],
        ...     "start": [0, 2, 0, 0, 1, 0, 0, 0],
        ...     "stop": [2, 5, 3, 1, 4, 6, 2, 5],
        ...     "c": [1, 0, 0, 1, 0, 1, 0, 1],
        ...     "runway": ["dry", "wet", "dry", "dry", "wet", "dry", "wet",
        ...                "wet"]})
        >>> model = DiscreteTimeRegression.fit_tvc_from_df(
        ...     df, "tyre", "start", "stop", "c", formula="runway",
        ...     baseline="constant")
        >>> model.parameter_names
        ['alpha', 'runway[T.wet]']
        """
        self._no_weights(w_col, "fit_tvc_from_df")
        columns = {"i": i_col, "xl": xl_col, "xr": xr_col, "c": c_col}
        return self._fit_frame(
            self.fit_tvc, df, columns, Z_cols, formula, n_col, link, baseline
        )

    def fit_tvc_timeline_from_df(
        self,
        df: pd.DataFrame,
        i_col: str,
        x_col: str,
        Z_cols: str | list[str] | None,
        c_col: str,
        n_col: str | None = None,
        formula: str | None = None,
        link: str = "cloglog",
        baseline: str = "free",
        w_col: str | None = None,
    ) -> DiscreteTimeRegressionModel:
        """:meth:`fit_tvc_timeline` from a DataFrame: the columns by name,
        and the covariates by ``Z_cols``, or (with ``Z_cols=None``) a
        ``formula``.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval import DiscreteTimeRegression
        >>> df = pd.DataFrame({
        ...     "tyre": [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5],
        ...     "landing": [0, 2, 5, 0, 3, 0, 1, 4, 0, 6, 0, 2, 0, 5],
        ...     "wet": [0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1],
        ...     "c": [1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1]})
        >>> model = DiscreteTimeRegression.fit_tvc_timeline_from_df(
        ...     df, "tyre", "landing", "wet", "c", baseline="constant")
        >>> model.params.round(4)
        array([-2.4417,  1.1037])
        """
        self._no_weights(w_col, "fit_tvc_timeline_from_df")
        columns = {"i": i_col, "x": x_col, "c": c_col}
        return self._fit_frame(
            self.fit_tvc_timeline,
            df,
            columns,
            Z_cols,
            formula,
            n_col,
            link,
            baseline,
        )

    def _no_weights(self, w: Any, method: str) -> None:
        """Refuse weights, naming ``method`` and its argument."""
        if w is not None:
            from surpyval.utils.weights import refuse_unsupported_weights

            name = "w_col" if method.endswith("_from_df") else "w"
            raise refuse_unsupported_weights(self, method, name)

    @staticmethod
    def _fit_frame(
        fit: Any,
        df: Any,
        columns: dict[str, str],
        Z_cols: Any,
        formula: str | None,
        n_col: str | None,
        link: str,
        baseline: str,
    ) -> DiscreteTimeRegressionModel:
        from surpyval.univariate.regression.tvc_fit import fit_tvc_df
        from surpyval.utils.dataframe import require_frame

        df = require_frame(df)
        for name, col in {**columns, "n": n_col}.items():
            if col is not None and col not in df.columns:
                raise ValueError(
                    f"{name}_col names the column {col!r}, which df does "
                    f"not have; its columns are {list(df.columns)}."
                )
        return fit_tvc_df(
            fit,
            df,
            columns,
            Z_cols,
            formula,
            n_col,
            link=link,
            baseline=baseline,
        )
