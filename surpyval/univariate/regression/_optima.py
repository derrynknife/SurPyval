"""The optima of the likelihood that a parametric regression maximised, for
its ``model.solution`` (``surpyval.utils.solution``): how many there are, as
far as that is known, and what each says of the life at some covariates.

That there is one peak at most is known from the kinds of the rows and the
rank of the covariates (``docs/proofs/truncated_regressions``, Theorem 10, and
``docs/proofs/regressions``, Theorems 6 and 7). Where it is not, the peaks are
those that the fit found along its one curve (:mod:`._every_peak`)."""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.special import chdtri

from surpyval.univariate.parametric._optima import (
    ages_of,
    number_of,
    together,
)
from surpyval.univariate.parametric._other_peaks import LEVEL
from surpyval.utils.aliases import canonical_name
from surpyval.utils.maximum_check import (
    asked,
    existence,
    measure_of,
    only_own_laws,
    options_of,
)
from surpyval.utils.solution import HasOptima, OptimaCount
from surpyval.utils.theorems import is_read

from ._covering import _bounded, _life, _log_linear, _Terms
from ._every_peak import _rows_of
from ._no_maximum import read_rows
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    ACCELERATED_LIFE,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)

if TYPE_CHECKING:
    import pandas as pd

Array = npt.NDArray

_TRUNCATED = "proofs/truncated_regressions"
_PLAIN = "proofs/regressions"
#: The regressions whose ``z`` is linear in the covariates
_LINEAR = (PROPORTIONAL_HAZARD, PROPORTIONAL_ODDS, ACCELERATED_FAILURE_TIME)
#: The states of a fit that is at no peak, or not by its likelihood
_NO_PEAK = ("not applicable", "no finite maximum")
#: The least that a singular value may be, as a share of the largest, for the
#: columns to have full rank whatever the rounding
_RANK = 1e-8


def _full_rank(*columns: Array) -> bool:
    """Whether no mix of the columns and a constant is 0 on every row, by more
    than rounding."""
    X = np.column_stack(columns)
    X = X - np.median(X, axis=0)
    size = np.max(np.abs(X), axis=0, initial=0.0)
    if not len(X) or not np.all(size > 0):
        # (a column that is constant)
        return X.shape[1] == 0 and len(X) > 0
    X = np.column_stack([np.ones(len(X)), X / size])
    values = np.linalg.svd(X, compute_uv=False)
    return bool(len(values) == X.shape[1] and values[-1] > _RANK * values[0])


def one_at_most(model: Any) -> str:
    """The theorem by which the likelihood that ``model`` was fitted by has one
    peak at most, from the kinds of its rows and the rank of its covariates;
    ``""`` where none is known.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.regression._optima import one_at_most
    >>> x, Z = [4, 7, 9, 12, 15, 19], [0, 1, 0, 1, 0, 1]
    >>> one_at_most(surv.WeibullPH.fit(x, Z, tl=[0, 3, 3, 0, 3, 5]))
    'proofs/truncated_regressions: Theorem 10'
    >>> one_at_most(surv.WeibullPH.fit(x, Z, tr=40))
    ''
    """
    if getattr(model, "data", None) is None or model.data.w is not None:
        return ""
    if measure_of(model) != "likelihood":
        # (the theorems are of its peaks)
        return ""
    if options_of(model) or not only_own_laws(model) or _bounded(model):
        return ""
    if model.is_tvc and model.kind != PROPORTIONAL_HAZARD:
        # (only a hazard adds up over the pieces of a unit's history: where a
        # piece starts on a time that runs faster or slower depends on the
        # coefficients, and the rows are not those of the theorems)
        return ""
    if model.kind == PROPORTIONAL_HAZARD and (
        canonical_name(model.distribution) == "Gompertz"
    ):
        found = _of_a_gompertz(model)
    elif model.kind in (*_LINEAR, ACCELERATED_LIFE):
        life = model.kind == ACCELERATED_LIFE
        terms = _life(model) if life else _log_linear(model)
        found = "" if terms is None else _of_a_linear(model, terms)
    else:
        found = ""
    return found if found and is_read(found) else ""


def _of_a_gompertz(model: Any) -> str:
    """:func:`one_at_most` for failures and running units, seen late or not."""
    keep = np.setdiff1d(np.arange(len(model.phi_params)), model.aliased)
    Z = np.asarray(model.data.Z, dtype=float)
    if len(model.phi_params) != Z.shape[1]:
        return ""
    rows = read_rows(model.data, Z[:, keep], model.distribution.support)
    known = rows.exact | ~rows.has_high
    if not np.all(known) or np.any(rows.closes < np.inf):
        return ""
    return f"{_PLAIN}: Theorem 7" if _full_rank(rows.Z) else ""


def _of_a_linear(model: Any, terms: _Terms) -> str:
    """:func:`one_at_most` for a ``z`` that is linear in every parameter."""
    rows, Z = _rows_of(model, terms)
    if not len(rows.n) or not _full_rank(Z):
        return ""
    exact = rows.exact
    free = np.all(np.isinf(rows.tl)) and np.all(np.isinf(rows.tr))
    running = ~exact & np.isposinf(rows.end)
    late = np.all(np.isinf(rows.tr)) and np.all(exact | running)
    if not terms.spread:
        if free:
            return f"{_PLAIN}: Theorem 6"
        return f"{_TRUNCATED}: Corollary 13" if late else ""
    ten = f"{_TRUNCATED}: Theorem 10"
    if free:
        if np.any(exact):
            return ten
        # (looked at at ages that the covariates and one law do not explain)
        ages = np.concatenate([rows.start, rows.end])
        known = np.isfinite(ages)
        ages = np.log(ages[known]) if terms.log else ages[known]
        return ten if _full_rank(np.r_[Z, Z][known], ages) else ""
    if terms.link == "probit":
        return ten if np.all(exact) else ""
    return ten if terms.link == "cloglog" and late else ""


def _that_there_is_one(model: Any) -> str:
    """The theorem by which there is a best answer, or ``""``."""
    known = existence(model)
    if known.exists is not True:
        return ""
    theorem = known.theorem or asked(model).theorem
    return theorem if is_read(theorem) else ""


def known_of(model: Any) -> OptimaCount:
    """What is known of the number of optima, of a fit that ended at one."""
    theorem = "" if model.maximum in _NO_PEAK else one_at_most(model)
    if theorem:
        there = _that_there_is_one(model)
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
    if model._n_optima is not None:
        why = "a search found them, and it can miss one"
        return OptimaCount(model._n_optima, "at least", why)
    why = "no search for others is made for this regression and these data"
    if getattr(model, "data", None) is None:
        why = "the model was saved without its data"
    return OptimaCount(None, "not known", why)


def compared(model: Any, at: "npt.ArrayLike | None", Z: Any) -> "pd.DataFrame":
    """``model.solution.compare(at, Z)``."""
    import pandas as pd

    ages = ages_of(at)
    row_of = _one_row(model, Z, bool(ages))
    try:
        top = -float(model.neg_ll())
    except ValueError:
        top = np.nan
    names = model.parameter_names
    estimated = [name for name in names if name not in model._held()]
    region = float(chdtri(len(estimated), 1.0 - LEVEL))
    rows = []
    for k, peak in enumerate(model.solution.optima):
        params = np.asarray(peak.params, dtype=float)
        row: dict[str, Any] = dict(zip(names, map(float, params)))
        # (its place holds a 1: the life is that of the covariates)
        row.pop(str(model.life_parameter), None)
        row["log_likelihood"] = top - peak.below_best
        row["relative_likelihood"] = float(np.exp(-peak.below_best))
        row["below_best"] = peak.below_best
        weighted = _weighted(model)
        inside = 2.0 * peak.below_best < region
        row["in_95_region"] = pd.NA if weighted else inside
        if row_of is not None:
            one = model if k == 0 else _at(model, params)
            row.update(_life_at(one, row_of, ages))
        rows.append(row)
    index = pd.Index(["fit", *range(2, len(rows) + 1)], name="optimum")
    table = pd.DataFrame(dict(zip(index, rows)), index=list(rows[0]))
    return table.set_axis(index, axis="columns")


def _weighted(model: Any) -> bool:
    data = getattr(model, "data", None)
    return getattr(data, "w", None) is not None


def _at(model: Any, params: Array) -> Any:
    """The regression at the ``params`` of another peak (a coefficient that the
    data cannot determine is 0, as in the fit)."""
    return model.with_params(np.where(np.isnan(params), 0.0, params))


def _life_at(one: Any, Z: Any, ages: "list[tuple[str, float]]") -> dict:
    """What a regression says of the life at the row ``Z``."""
    said: "dict[str, Callable[[], Any]]" = {
        "B10": lambda: one.qf([0.1], Z),
        "median": lambda: one.qf([0.5], Z),
        "mean": lambda: one.mean(Z),
    }
    with np.errstate(all="ignore"):
        out = {name: number_of(value) for name, value in said.items()}
        for name, age in ages:
            out[name] = number_of(partial(one.sf, [age], Z))
    return out


def _one_row(model: Any, Z: Any, needed: bool) -> Any:
    """``Z`` as the one row of covariates that the lives are compared at;
    ``None`` where it was not given."""
    if Z is None:
        if needed:
            raise ValueError(
                "The survival of a regression is at some covariates: give "
                "them too, one row, as compare(at=100, Z=[0, 1])."
            )
        return None
    if hasattr(Z, "columns"):
        rows = len(Z)
    else:
        Z = np.asarray(Z, dtype=float)
        Z = Z.reshape(1, -1) if Z.ndim < 2 else Z
        rows = len(Z)
    if rows != 1:
        raise ValueError(
            f"`Z` is one row of covariates to compare the lives at; got {rows}"
            " rows. Call compare once for each."
        )
    # (the model says what is wrong with a row that it cannot read)
    read = np.asarray(model._prepare_Z(Z), dtype=float)
    if len(read) != 1 or not np.all(np.isfinite(read)):
        raise ValueError(
            "`Z` has a value that is missing or not finite. The lives are "
            "compared at one known value of every covariate."
        )
    return Z


class HasOptimaMixin(HasOptima):
    """What ``model.solution`` asks a parametric regression of its optima."""

    _saves_what_it_knows = True

    def _one_optimum_by(self) -> str:
        return "" if self.maximum in _NO_PEAK else one_at_most(self)

    def _known_optima(self) -> OptimaCount:
        known = known_of(self)
        if known.theorem and self._is_as_fitted():
            # (remembered, and saved)
            self._optima_proven = known
        return known

    def _compare_optima(
        self, at: "npt.ArrayLike | None", Z: Any = None
    ) -> "pd.DataFrame":
        return compared(self, at, Z)
