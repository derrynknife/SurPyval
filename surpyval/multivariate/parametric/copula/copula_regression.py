"""A copula whose margins, or whose dependence, follow covariates."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as onp
import numpy.typing as npt

from surpyval.multivariate.parametric.data import series_columns
from surpyval.utils.covariates import (
    coefficient_names,
    finite_covariate_mask,
    numeric_columns,
)
from surpyval.utils.dataframe import (
    as_pandas,
    call_fit,
    frame_column,
    frame_columns,
    require_frame,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.linalg import finite_pinv
from surpyval.utils.no_bayes import refuses_fit_bayes
from surpyval.utils.no_maximum import (
    combined_gap,
    combined_maximum,
    reached,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._regression_engine import (
    _AS_GOOD,
    _NEAR_AN_END,
    Dependence,
    Found,
    RegressionLayout,
    Series,
    neg_ll_of,
    search,
    to_search,
)
from .copula import Copula, _perfect_dependence
from .copula_regression_model import (
    CopulaRegressionModel,
    _fitter,
    margin_at,
)

_HOW_Z = (
    "Z gives the covariates of each series, Z=[Z1, Z2]: covariates the two "
    "share are given twice, Z=[Z1, Z1] (each series has its own "
    "coefficients), and a series with none has None and a distribution as "
    "its margin (surpyval.Weibull)"
)
_MARGINS = (
    "a proportional hazards, accelerated failure time or proportional odds "
    "regression on a continuous distribution (surpyval.WeibullPH, "
    "surpyval.LogNormalAFT, surpyval.WeibullPO)"
)


@singleton_fitter
@refuses_fit_bayes(
    "CopulaRegression",
    (
        "no Bayesian target is written for a copula: its parameters are the "
        "dependence's and every margin's, and its censored likelihood is "
        "not one the Bayesian engines have been checked on"
    ),
    "Use fit and its bounds; each margin alone has a Bayesian fit "
    "(WeibullPH.fit_bayes).",
)
class CopulaRegression:
    r"""
    Two lives of one unit that depend on covariates, and on each other: a
    parametric regression for each series, joined by a copula for the
    dependence the covariates leave.

    Two components of one machine, a patient's two eyes, or two kinds of
    failure both observed on each unit: with :math:`F_d(x \mid Z_d)` the
    univariate regression of series :math:`d` and :math:`C_\theta` the
    copula,

    .. math::
        P(X_1 \le x_1, X_2 \le x_2 \mid Z) = C_{\theta}\left(F_1(x_1 \mid
        Z_1), F_2(x_2 \mid Z_2)\right).

    A margin's coefficients mean what they mean in its univariate
    regression, with its sign (a ``WeibullPH`` margin's are log hazard
    ratios, a ``WeibullPO`` margin's log odds ratios of survival), whatever
    the copula: the copula changes how the two lives go together, not
    either one's distribution. A shared frailty model
    (``surpyval.SharedFrailty``) is the other way to join them; its
    coefficients are for units with the same frailty.

    The dependence can follow covariates too (``Z_dependence``). Their
    linear predictor :math:`\eta = g_0 + g' z` gives the family's **own
    parameter** through a link that keeps it in its range:
    :math:`\theta = e^{\eta}` for the Clayton, :math:`1 + e^{\eta}` for
    the Gumbel and Joe, :math:`\rho = \tanh \eta` for the Gaussian,
    :math:`\theta = \tanh \eta` for the AMH and :math:`\theta = \eta`
    for the Frank. For the Clayton and the Gumbel this is also a logit
    link on Kendall's tau, as :math:`\tau / (1 - \tau)` is
    :math:`\theta / 2` and :math:`\theta - 1`.

    The fit is ``CopulaRegression.fit``. It takes two series and a family
    with one parameter.

    Examples
    --------
    Two parts of a machine with a common load, ``Z``, that the second
    feels more:

    >>> import numpy as np
    >>> from surpyval import WeibullPH
    >>> from surpyval.multivariate import Clayton, CopulaRegression
    >>> rng = np.random.default_rng(1)
    >>> Z = rng.normal(size=(200, 1))
    >>> shared = rng.gamma(1.0, 1.0, 200)
    >>> e = rng.exponential(size=(200, 2)) / shared[:, None]
    >>> u = (1 + e) ** -1.0
    >>> H = -np.log1p(-u) * np.exp(-Z * [0.3, 0.8])
    >>> x = [10, 20] * H ** 0.5
    >>> model = CopulaRegression.fit(
    ...     x, Z=[Z, Z], copula=Clayton, margins=[WeibullPH, WeibullPH]
    ... )
    >>> model
    Copula Regression SurPyval Model
    ================================
    Copula    : Clayton
    Dependence: theta=1.236
    Margin 0  : Weibull, Proportional Hazard
                alpha=9.387, beta=1.91, coef_0=0.333
    Margin 1  : Weibull, Proportional Hazard
                alpha=19.38, beta=1.837, coef_0=0.7614
    Fitted by : MLE
    """

    def __repr__(self) -> str:
        return "CopulaRegression copula regression fitter"

    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike | None = None,
        Z: Any = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        *,
        copula: Any = None,
        margins: Any = None,
        Z_dependence: Any = None,
        how: str = "MLE",
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        rotation: int = 0,
    ) -> CopulaRegressionModel:
        """Fit the two regressions and the copula to pairs of lives.

        Parameters
        ----------
        x, c, n, t, xl, xr
            The pairs, as for ``Clayton.fit``: ``x`` with a row per unit
            and a column per series (or a list of the two series), ``c``
            their censoring codes (each series exact, right, left or
            interval censored, in any combination), ``n`` the counts,
            ``t`` the truncation windows, ``xl`` and ``xr`` the interval
            ends. ``x`` can be a ``MultivariateSurpyvalData``. A series
            not observed for a unit is right censored at 0 (``x = 0``,
            ``c = 1``), which says nothing of it.
        Z : list of two
            The covariates of each series, ``[Z1, Z2]``, each with a row
            per unit (an array, or a DataFrame, whose columns then name
            the coefficients). The two can differ (the size of each part)
            or be the same (the load on both): each series has its own
            coefficients. ``None`` for a series with no covariates.
        copula : Copula
            The family: ``Clayton``, ``Gumbel``, ``Frank``, ``Joe``,
            ``AMH``, ``Gaussian`` or ``Independence``.
        margins : list of two
            The regression of each series: a proportional hazards,
            accelerated failure time or proportional odds one on a
            continuous distribution (``surpyval.WeibullPH``), or, for a
            series with no covariates, a distribution
            (``surpyval.Weibull``).
        Z_dependence : array like, optional
            Covariates the dependence follows, a row per unit (see the
            class for the link). None by default: one parameter for all.
        how : {'MLE', 'IFM'}, optional
            ``'MLE'`` (the default) fits every parameter together.
            ``'IFM'`` fits each regression alone and then the dependence;
            its standard errors account for the first stage (the Godambe
            covariance), and it has no likelihood-ratio bounds.
        init : array like, optional
            Where the search starts the dependence: the family's
            parameter, or with ``Z_dependence`` the intercept and
            coefficients. By default from the Kendall's tau left by the
            separate regressions.
        rotation : {0, 90, 180, 270}, optional
            Rotate the copula, as for ``Clayton.fit``.

        Returns
        -------
        CopulaRegressionModel
            The fitted model.

        Notes
        -----
        A row with a missing or infinite covariate, in either series or
        the dependence, is left out with a warning that counts them. A
        coefficient the data do not determine is ``nan``, as in the
        univariate regressions.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH, Weibull
        >>> from surpyval.multivariate import CopulaRegression, Independence
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(50, 1))
        >>> x = rng.weibull(2.0, (50, 2))
        >>> model = CopulaRegression.fit(
        ...     x,
        ...     Z=[Z, None],
        ...     copula=Independence,
        ...     margins=[WeibullPH, Weibull],
        ... )
        >>> alone = WeibullPH.fit(x[:, 0], Z)
        >>> bool(np.allclose(model.margins[0].params, alone.params))
        True
        """
        family = _checked_family(copula, rotation)
        data = _checked_data(x, c, n, t, xl, xr)
        check_option("how", how, ("MLE", "IFM"))
        specs = _checked_margins(margins)
        Zs, W, names, data = _checked_covariates(Z, Z_dependence, specs, data)
        if W is not None:
            _check_design(family, W, names)
        dependence = Dependence(family, W, names)
        fitted = _fit_margins(specs, data, Zs)
        rows = [None if Zd is None else _as_rows(Zd, data.N) for Zd in Zs]
        found = _Fit(dependence, fitted, data, rows, how).run(init)
        model = CopulaRegressionModel(
            dependence,
            found.entries,
            found.margins,
            data=data,
            Z=rows,
            how=how,
            k=int(onp.sum(onp.isfinite(found.params))),
        )
        model.maximum = found.maximum
        model.maximum_gap = found.maximum_gap
        model._specs = specs
        return model

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_cols: list[str],
        Z_cols: list | None = None,
        c_cols: list[str] | None = None,
        n_col: str | None = None,
        xl_cols: list[str] | None = None,
        xr_cols: list[str] | None = None,
        tl_cols: list[str] | None = None,
        tr_cols: list[str] | None = None,
        Z_dependence_cols: Any = None,
        **fit_options: Any,
    ) -> CopulaRegressionModel:
        """Fit to the columns of a :class:`pandas.DataFrame`; see
        :meth:`fit`.

        Parameters
        ----------
        df : pandas.DataFrame
            The data, one row per unit.
        x_cols, c_cols, xl_cols, xr_cols, tl_cols, tr_cols : list of str
            The column of each series' times, censoring codes, interval
            ends and truncation window.
        Z_cols : list of two
            Each series' covariate columns: ``[["load", "size_1"],
            ["load", "size_2"]]``; ``None`` for a series with none.
        n_col : str, optional
            The column of counts.
        Z_dependence_cols : str or list of str, optional
            The columns of the dependence's covariates.
        **fit_options
            Every other option of :meth:`fit`.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Independence
        >>> rng = np.random.default_rng(1)
        >>> df = pd.DataFrame(rng.weibull(2.0, (50, 2)), columns=["a", "b"])
        >>> df["load"] = rng.normal(size=50)
        >>> model = CopulaRegression.fit_from_df(
        ...     df,
        ...     x_cols=["a", "b"],
        ...     Z_cols=[["load"], ["load"]],
        ...     copula=Independence,
        ...     margins=[WeibullPH, WeibullPH],
        ... )
        >>> model.parameter_names[-1]
        'margin 1: load'
        """
        df = require_frame(df)
        arrays, shape = series_columns(df, x_cols, c_cols, xl_cols, xr_cols)
        if n_col is not None:
            arrays["n"] = frame_column(df, n_col, "n_col")
        if tl_cols is not None or tr_cols is not None:
            ends = []
            for cols, arg, none in (
                (tl_cols, "tl_cols", -onp.inf),
                (tr_cols, "tr_cols", onp.inf),
            ):
                ends.append(
                    onp.full(shape, none)
                    if cols is None
                    else frame_columns(df, cols, arg, time=True).astype(float)
                )
            arrays["t"] = onp.stack(ends, axis=-1)
        if Z_cols is not None:
            if not isinstance(Z_cols, (list, tuple)) or len(Z_cols) != 2:
                raise ValueError(
                    "Z_cols gives each series' covariate columns, "
                    "[['load'], ['load']], with None for a series with "
                    f"none; got {Z_cols!r}."
                )
            arrays["Z"] = [
                None if cols is None else _covariate_frame(df, cols, "Z_cols")
                for cols in Z_cols
            ]
        if Z_dependence_cols is not None:
            arrays["Z_dependence"] = _covariate_frame(
                df, Z_dependence_cols, "Z_dependence_cols"
            )
        names = {k: f"{k}_cols" for k in ("x", "c", "xl", "xr", "Z")}
        names["n"] = "n_col"
        names["t"] = "tl_cols` / `tr_cols"
        names["Z_dependence"] = "Z_dependence_cols"
        return call_fit(self, arrays, names, fit_options)


# -- checks ---------------------------------------------------------------
def _checked_family(copula: Any, rotation: int) -> Copula:
    """The copula family, refused by name where it is not one parameter
    for two series."""
    families = (
        "Clayton, Gumbel, Frank, Joe, AMH, Gaussian or Independence "
        "(surpyval.multivariate)"
    )
    if copula is None:
        raise ValueError(f"copula is the family that joins them: {families}.")
    name = getattr(copula, "name", None) or getattr(
        copula, "__name__", type(copula).__name__
    )
    if "Vine" in (name, type(copula).__name__):
        raise ValueError(
            "CopulaRegression does not take a Vine: it joins two series, "
            f"with {families}. Vine.fit takes more series, without "
            "covariates."
        )
    if not isinstance(copula, Copula):
        raise ValueError(f"copula must be {families}; got {copula!r}.")
    if copula.n_axes not in (None, 2):
        raise ValueError(
            f"CopulaRegression joins two series, and {copula!r} is of "
            f"{copula.n_axes}: fit the series two at a time."
        )
    if len(copula.parameter_names) > 1:
        raise ValueError(
            f"CopulaRegression takes a family with one parameter, and the "
            f"{copula.name} has {len(copula.parameter_names)} "
            f"({', '.join(copula.parameter_names)}): use {families}."
        )
    return copula.rotated(rotation) if rotation else copula


def _checked_data(x: Any, c: Any, n: Any, t: Any, xl: Any, xr: Any) -> Any:
    from surpyval.multivariate.parametric.data import MultivariateSurpyvalData

    if isinstance(x, MultivariateSurpyvalData):
        given = [
            k
            for k, v in zip(("c", "n", "t", "xl", "xr"), (c, n, t, xl, xr))
            if v is not None
        ]
        if given:
            raise ValueError(
                "x is a MultivariateSurpyvalData, which holds the data: "
                f"leave out {', '.join(given)} (they go in the data)."
            )
        data = x
    else:
        try:
            data = MultivariateSurpyvalData(x, c=c, n=n, t=t, xl=xl, xr=xr)
        except ValueError as error:
            if "NaN" not in str(error) and "missing" not in str(error):
                raise
            raise ValueError(
                f"{error} Where one series of a unit was not observed, "
                "give it as right censored at 0 (x = 0, c = 1), which says "
                "nothing of it."
            ) from error
    if data.D != 2:
        raise ValueError(
            f"CopulaRegression takes two series, and x has {data.D}: fit "
            "them two at a time, or without covariates with Clayton.fit "
            "(up to ten series) or Vine.fit."
        )
    return data


def _checked_margins(margins: Any) -> list:
    """The two margins' fitters, refused by name where a margin is not a
    regression (or distribution) this fit covers."""
    from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin
    from surpyval.univariate.regression._count_life import is_discrete
    from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
    from surpyval.univariate.regression._regression_fitter import (
        LogLinearRegressionFitter,
    )

    if not isinstance(margins, (list, tuple)) or len(margins) != 2:
        raise ValueError(
            f"margins gives the regression of each of the two series, "
            f"margins=[WeibullPH, WeibullPH]; got {margins!r}."
        )
    for d, m in enumerate(margins):
        where = f"margins[{d}]"
        if hasattr(m, "params") and not hasattr(type(m), "fit"):
            raise ValueError(
                f"{where} is already fitted. The margins are fitted here, "
                "with the copula: give the regression itself, such as "
                "surpyval.WeibullPH."
            )
        regression = isinstance(m, LogLinearRegressionFitter)
        if not regression and not isinstance(m, OptimisedFitMixin):
            raise ValueError(
                f"{where} must be {_MARGINS}, or for a series with no "
                f"covariates a distribution (surpyval.Weibull); got {m!r}. "
                "The semi-parametric, accelerated life, additive hazards "
                "and spline regressions are not covered here."
            )
        if regression and (
            getattr(m, "phi", LogLinearPhi.phi) is not LogLinearPhi.phi
        ):
            raise ValueError(
                f"{where} has a covariate function of its own (phi); only "
                "exp(coef'Z) is covered here: use surpyval.PH(distribution)."
            )
        dist = m.dist if regression else m
        if is_discrete(dist):
            raise ValueError(
                f"{where} is on the discrete distribution {dist.name}: a "
                "copula density needs a continuous life. Use a continuous "
                "one, such as Weibull."
            )
        if onp.isnan(onp.asarray(dist.support, dtype=float)).any():
            raise ValueError(
                f"{where} is on the {dist.name}, whose support moves with "
                "its parameters: its joint likelihood has no regular "
                "maximum. Use another distribution, such as Weibull."
            )
    return list(margins)


def _checked_covariates(
    Z: Any, Z_dependence: Any, specs: list, data: Any
) -> tuple[list, npt.NDArray | None, list[str] | None, Any]:
    """Each series' covariates, the dependence's design and its entries'
    names, and the data, without the rows with a missing covariate."""
    from surpyval.multivariate.parametric.data import MultivariateSurpyvalData
    from surpyval.univariate.regression._regression_fitter import (
        LogLinearRegressionFitter,
    )

    with_z = [isinstance(m, LogLinearRegressionFitter) for m in specs]
    if Z is None and not any(with_z):
        Z = [None, None]
    if not isinstance(Z, (list, tuple)) or len(Z) != 2:
        got = "nothing" if Z is None else f"a {type(Z).__name__}"
        if isinstance(Z, (list, tuple)):
            got += f" of {len(Z)}"
        raise ValueError(f"{_HOW_Z}. Got {got}.")
    for d, (Zd, takes) in enumerate(zip(Z, with_z)):
        if takes and Zd is None:
            raise ValueError(
                f"margins[{d}] is a regression and Z[{d}] is None: give "
                "its covariates, or a distribution (surpyval.Weibull) as "
                "the margin of a series with none."
            )
        if not takes and Zd is not None:
            raise ValueError(
                f"Z[{d}] has covariates and margins[{d}], "
                f"{specs[d].name}, is a distribution, which takes none: "
                f"give {_MARGINS}, or None for Z[{d}]."
            )
    parts: list = [None if Zd is None else as_pandas(Zd) for Zd in Z]
    dep = None if Z_dependence is None else as_pandas(Z_dependence)
    tables = [
        _as_rows(part, data.N, where)
        for part, where in (
            (parts[0], "Z[0]"),
            (parts[1], "Z[1]"),
            (dep, "Z_dependence"),
        )
        if part is not None
    ]
    if tables:
        keep = finite_covariate_mask(onp.column_stack(tables))
        if not keep.all():
            data = MultivariateSurpyvalData(
                data.x[keep],
                c=data.c[keep],
                n=data.n[keep],
                t=data.t[keep],
                xl=data.xl[keep],
                xr=data.xr[keep],
                names=data.names,
            )
            parts = [
                None if part is None else _kept(part, keep) for part in parts
            ]
            dep = None if dep is None else _kept(dep, keep)
    if dep is None:
        return parts, None, None, data
    rows = _as_rows(dep, data.N)
    columns = getattr(dep, "columns", None)
    names = coefficient_names(
        rows.shape[1],
        None if columns is None else list(columns),
        taken=["intercept"],
    )
    W = onp.column_stack([onp.ones(data.N), rows])
    return (
        parts,
        W,
        [f"dependence: {name}" for name in ["intercept", *names]],
        data,
    )


def _kept(part: Any, keep: npt.NDArray) -> Any:
    if hasattr(part, "columns"):
        return part.loc[keep]
    return onp.asarray(part, dtype=float)[keep]


def _as_rows(Z: Any, rows: int, where: str = "Z") -> npt.NDArray:
    """Covariates as a float table with a row per unit."""
    if hasattr(Z, "columns"):
        out = numeric_columns(Z, list(dict.fromkeys(Z.columns)))
    else:
        try:
            out = onp.asarray(Z, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                f"{where} must be numbers, a row per unit; encode a "
                "category as 0/1 columns."
            ) from None
    if out.ndim == 1:
        out = out.reshape(-1, 1)
    if out.ndim != 2 or out.shape[0] != rows or out.shape[1] == 0:
        raise ValueError(
            f"{where} must have one row of covariates per unit, {rows} "
            f"rows; got the shape {onp.shape(Z)}."
        )
    return out


def _covariate_frame(df: Any, cols: Any, arg: str) -> Any:
    cols = [cols] if isinstance(cols, str) else list(cols)
    unknown = [k for k in cols if k not in df.columns]
    if unknown:
        raise ValueError(f"{arg}: {unknown} not in dataframe columns")
    return df[cols]


def _check_design(
    family: Copula, W: npt.NDArray, names: list[str] | None
) -> None:
    """Refuse a dependence that cannot follow the covariates given."""
    assert names is not None
    if not family.parameter_names:
        raise ValueError(
            "Z_dependence is for a dependence to estimate, and the "
            "Independence copula has none: leave it out, or use another "
            "family."
        )
    size = onp.max(onp.abs(W - W.mean(axis=0) * (W != 1)), axis=0)
    scaled = W / onp.where(size > 0, onp.max(onp.abs(W), axis=0), 1.0)
    if onp.linalg.matrix_rank(scaled) < W.shape[1]:
        raise ValueError(
            "Z_dependence has a covariate that is constant or a "
            "combination of the others ("
            + ", ".join(n.removeprefix("dependence: ") for n in names[1:])
            + "), so its coefficient cannot be told from theirs or the "
            "intercept's: leave it out."
        )


# -- the fit --------------------------------------------------------------
def _fit_margins(specs: list, data: Any, Zs: list) -> list:
    """Each series' univariate fit, with its own censoring, truncation
    and the counts."""
    fitted = []
    for d, (margin, Zd) in enumerate(zip(specs, Zs)):
        x, c, xl, xr, tl, tr = data._as_given(d)
        interval = c == 2
        if interval.any():
            x = onp.column_stack(
                [onp.where(interval, xl, x), onp.where(interval, xr, x)]
            )
        options: dict = {"c": c, "n": data.n}
        if onp.isfinite(tl).any():
            options["tl"] = tl
        if onp.isfinite(tr).any():
            options["tr"] = tr
        if Zd is not None:
            options["Z"] = Zd
        fitted.append(margin.fit(x=x, **options))
    return fitted


class _Fit:
    """The joint fit from the separate ones, and what it reached."""

    def __init__(
        self,
        dependence: Dependence,
        fitted: list,
        data: Any,
        rows: list,
        how: str,
    ) -> None:
        self.dependence = dependence
        self.fitted = fitted
        self.margins = list(fitted)
        self.data = data
        self.how = how
        self.series = [Series(_fitter(m), Z) for m, Z in zip(fitted, rows)]
        self.values = [onp.asarray(m.params, dtype=float) for m in fitted]
        self.entries = onp.empty(0)
        self.maximum = "unverified"
        self.maximum_gap: float | None = None

    @property
    def params(self) -> npt.NDArray:
        return onp.concatenate(
            [self.entries, *(onp.asarray(m.params) for m in self.margins)]
        )

    def run(self, init: Any) -> _Fit:
        states = [m.maximum for m in self.fitted]
        self.margins_reached = combined_maximum(states)
        dims = [
            s.at(onp.nan_to_num(v)).prepare(*self.data.dimension(d))
            for d, (s, v) in enumerate(zip(self.series, self.values))
        ]
        start = self._start(init, dims)
        if not start.size:
            # At independence the likelihood is the regressions' product
            self.maximum = self.margins_reached
            if self.maximum == "verified":
                self.maximum_gap = combined_gap(self.fitted)
            return self
        layout = self._layout(start)
        cov = self._scale(layout)
        held = onp.zeros(layout.size, dtype=bool)
        if self.how == "IFM":
            held[layout.n_cop :] = True
            if self.dependence.W is None:
                # (a proof that the fit is the best takes too long here:
                # ``maximum_check``)
                self.dependence.family._refuse_rows_that_run_off(
                    dims, self.data.n
                )
        found = search(layout, self.data, layout.values, cov, held)
        found, at_end = self._at_an_end(layout, found, cov, held)
        found, at_end = self._at_a_higher(layout, found, cov, held, at_end)
        self.entries, values = layout.split(found.values)
        if self.how == "MLE" and not (
            at_end and self._independent(self.entries)
        ):
            self.margins = [
                margin_at(m, onp.nan_to_num(v))
                for m, v in zip(self.fitted, values)
            ]
        self._say(found, dims)
        return self

    def _layout(self, entries: npt.NDArray) -> RegressionLayout:
        return RegressionLayout(
            self.dependence, self.series, self.fitted, entries, self.values
        )

    def _start(self, init: Any, dims: list) -> npt.NDArray:
        """Where the search starts the dependence."""
        dep, family = self.dependence, self.dependence.family
        size = len(dep.parameter_names)
        if init is not None:
            if dep.W is None:
                return family._check_init(init)
            start = onp.atleast_1d(onp.asarray(init, dtype=float))
            if start.shape != (size,) or not onp.isfinite(start).all():
                raise ValueError(
                    f"init must have one finite value for each of "
                    f"{dep.parameter_names}, got {start.tolist()}."
                )
            return start
        if not size:
            return onp.empty(0)
        theta = onp.asarray(family._init_theta(dims), dtype=float)
        if dep.W is None:
            return theta
        eta = float(dep.eta(theta)[0])
        if family.bounds[0][0] is not None and family.bounds[0][1] is None:
            # (not from beside independence, where the slope vanishes)
            eta = max(eta, -2.0)
        return onp.concatenate([[eta], onp.zeros(size - 1)])

    def _scale(self, layout: RegressionLayout) -> npt.NDArray:
        """A rough covariance of every parameter for the search: the
        separate fits' own, and for the dependence that of a linear
        predictor known to about ``2 / sqrt(n)`` a unit."""
        cov = onp.full((layout.size, layout.size), 0.0)
        n = onp.asarray(self.data.n, dtype=float)
        W, k = self.dependence.W, layout.n_cop
        if W is not None:
            cov[:k, :k] = 4.0 * finite_pinv(W.T @ (n[:, None] * W))
        else:
            bound = layout.bounds[0]
            at = float(layout.values[0])
            h = 1e-6 * max(1.0, abs(at))
            with onp.errstate(all="ignore"):
                slope = float(to_search(at + h, bound) - to_search(at, bound))
            cov[0, 0] = 4.0 / n.sum() / (slope / h) ** 2
            if bound == (None, None):
                # (a Frank's parameter moves nine times as much as tau)
                cov[0, 0] *= 9.0
        for m, sl in zip(self.fitted, layout.slices):
            with ignoring_warnings():
                try:
                    cov[sl, sl] = m.covariance()
                except ValueError:
                    pass
        return cov

    def _independent(self, entries: npt.NDArray) -> bool:
        return self.dependence.W is None and bool(
            self.dependence.family._at_independence(entries).any()
        )

    def _at_an_end(
        self,
        layout: RegressionLayout,
        found: Found,
        cov: npt.NDArray,
        held: npt.NDArray,
    ) -> tuple[Found, bool]:
        """The fit at an end of the family's range that is itself a copula
        (independence, for a Clayton) where the search stopped near it and
        it is as good: the maximum on that bound."""
        tau = self.dependence.family.kendall_tau
        for end in self.dependence.ends():
            if not abs(tau(float(found.values[0])) - tau(end)) < _NEAR_AN_END:
                continue
            start = found.values.copy()
            fixed = held.copy()
            fixed[0] = True
            if self._independent(onp.array([end])):
                # The likelihood is the separate regressions' product, and
                # their estimates its maximum
                start = layout.values.copy()
                fixed[:] = True
            start[0] = end
            there = search(layout, self.data, start, cov, fixed)
            if there.neg_ll <= found.neg_ll + _AS_GOOD:
                return there, True
        return found, False

    def _at_a_higher(
        self,
        layout: RegressionLayout,
        found: Found,
        cov: npt.NDArray,
        held: npt.NDArray,
        at_end: bool,
    ) -> tuple[Found, bool]:
        """The fit at another peak along the family's whole range, or at an
        end that belongs to it, where that is likelier with these margins
        (``Copula._higher_elsewhere``, as in a fit without covariates)."""
        k, family = layout.n_cop, self.dependence.family
        if self.dependence.W is not None or not onp.isfinite(found.neg_ll):
            return found, at_end
        neg = neg_ll_of(layout, self.data)

        def natural(entries: npt.NDArray) -> float:
            return neg(onp.concatenate([entries, found.values[k:]]))

        higher = family._higher_elsewhere(found.values[:k], natural)
        if higher is None:
            return found, at_end
        start, fixed = found.values.copy(), held.copy()
        start[:k] = higher
        end = bool(family.closed_bounds) and higher[0] in family.bounds[0]
        if end and self._independent(higher):
            # (as in ``_at_an_end``)
            start, fixed[:] = layout.values.copy(), True
            start[:k] = higher
        elif end:
            fixed[0] = True
        there = search(layout, self.data, start, cov, fixed)
        if not there.neg_ll < found.neg_ll:
            return found, at_end
        return there, end

    def _say(self, found: Found, dims: list) -> None:
        """Set ``maximum``, with the one warning it calls for."""
        states = [self.margins_reached] if self.how == "IFM" else []
        if self.margins_reached == "no finite maximum":
            states = [self.margins_reached]
        states.append(self._dependence_reached(found, dims))
        self.maximum = combined_maximum(states)

    def _dependence_reached(self, found: Found, dims: list) -> str:
        dep, family = self.dependence, self.dependence.family
        theta = dep.theta(self.entries)
        gone = dep.run_off_rows(theta)
        if dep.W is not None and gone.any():
            tau = [family.kendall_tau(float(t)) for t in onp.unique(theta)]
            warn_no_maximum(
                f"the dependence runs to an end of the {family.name} "
                f"family's range at {int(gone.sum())} of {gone.size} rows "
                "of Z_dependence (a Kendall's tau from "
                f"{min(tau):.4g} to {max(tau):.4g}), which no finite "
                "coefficients give",
                "The dependence's coefficients have no standard errors, and "
                "their size is where the search stopped",
                "use a family whose range holds the dependence inside it "
                "(Frank or Gaussian take either sign and independence), or "
                "fewer covariates on it",
            )
            return "no finite maximum"
        if dep.W is None and self._perfect(dims, theta):
            return "no finite maximum"
        if not found.verified:
            warn_unverified(f"The CopulaRegression fit ({family.name})")
            return "unverified"
        if self._independent(self.entries):
            self._warn_independent()
        # (the checks at the answer: no proof that nothing fits better)
        return reached(True)

    def _perfect(self, dims: list, theta: npt.NDArray) -> bool:
        """Warn where the regressions leave the two series perfectly
        dependent, which the family reaches only in a limit."""
        family = self.dependence.family
        u = onp.column_stack([d["u"] for d in dims])
        sign, rows = _perfect_dependence(
            _Pairs(u, self.data.c, onp.asarray(self.data.n))
        )
        limit = family.dependence_limits.get(sign)
        tau = family.kendall_tau(float(theta[0]))
        if limit is None and abs(tau) <= 0.999:
            return False
        warn_no_maximum(
            f"given the covariates the two series are perfectly dependent, "
            f"or nearly (a Kendall's tau of {tau:.6g} at the estimate, "
            f"{rows} pairs with both failures observed), which the "
            f"{family.name} family reaches only in a limit",
            f"The reported {self.dependence.parameter_names[0]} and what is "
            "derived from it are meaningless",
            "model the relationship of the two series directly rather than "
            "with a copula",
        )
        return True

    def _warn_independent(self) -> None:
        family = self.dependence.family
        name = self.dependence.parameter_names[0]
        rotate = ""
        if getattr(family, "base", family).rotatable:
            rotate = ", or a rotation of this one"
        warnings.warn(
            f"The dependence ended at {name} = {self.entries[0]:.4g}, the "
            f"bound of the {family.name} family's range where it is the "
            "independence copula: given the covariates, the data's "
            "dependence is none or of the other sign, outside what the "
            "family can model. The regressions are the separate ones, and "
            f"{name} has no standard error or Wald bound; compare a family "
            f"that takes either sign (Frank or Gaussian{rotate}).",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


class _Pairs:
    """Pairs of values with their codes and counts, as
    ``_perfect_dependence`` reads them."""

    def __init__(self, x: npt.NDArray, c: npt.NDArray, n: npt.NDArray) -> None:
        self.x, self.c, self.n = x, c, n
