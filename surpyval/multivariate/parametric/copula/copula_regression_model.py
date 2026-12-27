"""The fitted joint model from ``CopulaRegression.fit``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as onp
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.serialisation import SerialisableMixin, stamp_schema
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.univariate.information_criteria import (
    corrected_aic,
    ic_sample_size,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.linalg import (
    param_name,
    sf_link_bound,
    wald_bound_on_support,
    warn_wald_undefined,
)
from surpyval.utils.no_maximum import (
    maximum_entry,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import covariate_rows, keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import ignoring_warnings, warn_no_covariance
from surpyval.utils.ways_out import names_its_missing_bounds

from ._inference import jacobian, joint_covariance
from ._regression_engine import (
    Dependence,
    RegressionLayout,
    Series,
    neg_ll_gradient_of,
    neg_ll_of,
)
from .copula import _U_CLIP

#: The bounds' methods: the delta method, the profile likelihood, and the
#: percentile and BCa intervals of the case bootstrap.
_METHODS = ("wald", "lr", "bootstrap", "bca")
#: The joint functions ``cb`` bounds, and their aliases.
_CB_ON = ("sf", "R", "ff", "F")
#: The largest finite float: the open ends of a likelihood-ratio search.
_FLOAT_MAX = float(onp.finfo(float).max)
_NO_REFITS = "treat the bounds as rough, and compare the other methods'"


class Query(NamedTuple):
    """Where a joint function is asked for: the points ``x`` (one row
    each), each series' covariate rows (``None`` for a margin with none)
    and the dependence's design rows (``None`` without covariates), all of
    one length."""

    x: npt.NDArray
    Z: list
    W: npt.NDArray | None


@names_its_missing_bounds
class CopulaRegressionModel(ParameterBoundsMixin, SerialisableMixin):
    """Two lives of one unit whose margins, or whose dependence, follow
    covariates: a univariate regression for each series, joined by a
    copula. ``CopulaRegression.fit`` returns one.

    Every prediction says which it is. The **joint** ones, :meth:`sf`
    (both lives outlast ``x``), :meth:`ff` (neither does) and :meth:`df`,
    are of the pair. The **marginal** ones, of one series whatever the
    other does, are those of ``model.margins[d]``, a univariate regression
    model at the joint fit's estimates: ``model.margins[0].sf(x, Z)``. The
    **conditional** ones are of one series given the other's life:
    :meth:`sf_given_failure` where it is known to have failed at a time,
    :meth:`sf_given_survival` where it is known only to have outlasted
    one.

    Attributes
    ----------
    copula : Copula
        The copula family.
    margins : list
        Each series' univariate model (a regression, or a distribution
        for a series with no covariates).
    params : numpy.ndarray
        Every parameter: the dependence's, then each margin's, in the
        order of ``parameter_names``. A coefficient the data do not
        determine (a constant or collinear covariate) is ``nan`` and
        counts as 0.
    k : int
        The number of parameters estimated.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullPH
    >>> from surpyval.multivariate import Clayton, CopulaRegression
    >>> rng = np.random.default_rng(1)
    >>> Z = rng.binomial(1, 0.5, (100, 1)).astype(float)
    >>> shared = rng.gamma(0.5, 1.0, (100, 1))
    >>> x = 10 * (rng.exponential(size=(100, 2)) / shared) ** 0.5
    >>> model = CopulaRegression.fit(
    ...     x, Z=[Z, Z], copula=Clayton, margins=[WeibullPH, WeibullPH]
    ... )
    >>> model.parameter_names  # doctest: +NORMALIZE_WHITESPACE
    ['theta', 'margin 0: alpha', 'margin 0: beta', 'margin 0: coef_0',
     'margin 1: alpha', 'margin 1: beta', 'margin 1: coef_0']
    """

    def __init__(
        self,
        dependence: Dependence,
        entries: npt.ArrayLike,
        margins: list,
        data: Any = None,
        Z: list | None = None,
        how: str = "given",
        k: int | None = None,
    ) -> None:
        self.copula = dependence.family
        self.margins = list(margins)
        self.data = data
        self.Z = Z
        self.method = how
        self.k = k
        self.maximum = "not applicable"
        self.maximum_gap: float | None = None
        self.unit: str | None = None
        self._dependence = dependence
        values = [onp.asarray(m.params, dtype=float) for m in margins]
        self.params = onp.concatenate(
            [onp.asarray(entries, dtype=float), *values]
        )
        # The specification a bootstrap refits with. Set by the fit.
        self._specs: list | None = None
        self._neg_ll: float | None = None
        self._n_obs: float | None = None
        self._covariance: npt.NDArray | None = None

    # -- the parameters ---------------------------------------------------
    def _parameter_layout(self) -> RegressionLayout:
        """The layout of ``params``, kept while they are as they are."""
        key = self.params.tobytes()
        kept = self.__dict__.get("_layout_kept")
        if kept is None or kept[0] != key:
            kept = self.__dict__["_layout_kept"] = (key, self._new_layout())
        return kept[1]

    def _new_layout(self) -> RegressionLayout:
        dep = self._dependence
        n = len(dep.parameter_names)
        Z = self.Z if self.Z is not None else self._no_rows()
        series = [
            Series(_fitter(m), None if Zd is None else Zd)
            for m, Zd in zip(self.margins, Z)
        ]
        return RegressionLayout(
            dep,
            series,
            self.margins,
            self.params[:n],
            [onp.asarray(m.params, dtype=float) for m in self.margins],
        )

    def _no_rows(self) -> list:
        """Covariates of no rows, for a model without data."""
        return [
            onp.empty((0, _width(m))) if _is_regression(m) else None
            for m in self.margins
        ]

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: ``"theta"`` (or
        ``"rho"``), or ``"dependence: intercept"`` and ``"dependence:
        <covariate>"`` where the dependence follows covariates, then
        ``"margin 0: alpha"``, ``"margin 0: coef_0"``, ..."""
        return self._parameter_layout().names

    @property
    def covariance_names(self) -> list[str]:
        """The names of the rows of :meth:`covariance`: every parameter's,
        ``parameter_names``."""
        return self.parameter_names

    def _parameter_bounds(self) -> list:
        return list(self._parameter_layout().bounds)

    @property
    def aliased(self) -> npt.NDArray:
        """The positions in ``params`` of the coefficients the data do not
        determine (``nan``)."""
        return onp.flatnonzero(onp.isnan(self.params))

    def with_params(self, params: npt.ArrayLike) -> CopulaRegressionModel:
        """
        The same model with other parameters (in the order of
        ``parameter_names``): a draw from :meth:`covariance`, say, or a
        known truth to simulate from. It has no data, so no likelihood or
        bounds. An aliased coefficient stays ``nan``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Frank
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.weibull(2.0, (40, 2))
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Frank, margins=[WeibullPH, WeibullPH]
        ... )
        >>> known = model.with_params([5, 10, 2, 0.5, 20, 3, -0.5])
        >>> round(float(known.kendall_tau()), 3)
        0.457
        """
        from surpyval.univariate.regression.life_at import checked_params

        layout = self._parameter_layout()
        values = checked_params(params, layout.names)
        values[layout.aliased] = 0.0
        for name, v, (low, high) in zip(layout.names, values, layout.bounds):
            entry = name in self._dependence.parameter_names
            ends = entry and self._dependence.W is None
            out = (
                not onp.isfinite(v)
                or (low is not None and (v < low if ends else v <= low))
                or (high is not None and (v > high if ends else v >= high))
            )
            if out:
                raise ValueError(
                    f"with_params: {name!r} must be a finite number "
                    f"inside {(low, high)}, got {v}."
                )
        entries = values[: layout.n_cop]
        if self._dependence.W is None and not self._dependence.inside(entries):
            raise ValueError(
                f"with_params: {layout.names[0]!r} = {float(entries[0])} is "
                f"an end of the {self.copula.name} family's range, "
                f"{self.copula.bounds[0]}, that is no copula: give a value "
                "strictly inside."
            )
        margins = [
            margin_at(m, values[sl])
            for m, sl in zip(self.margins, layout.slices)
        ]
        out_model = type(self)(
            _without_rows(self._dependence), entries, margins
        )
        out_model.unit = self.unit
        return out_model

    # -- reading a query --------------------------------------------------
    def _query(
        self, x: npt.ArrayLike, Z: Any, Z_dependence: Any = None
    ) -> Query:
        """The points and covariates of a joint prediction, one row each:
        a single point is asked at every covariate row given, and a single
        covariate row serves every point."""
        x = onp.atleast_2d(onp.asarray(x, dtype=float))
        if x.shape[1] != 2:
            raise ValueError(
                "x must have two columns, one per series: the points (x_1, "
                f"x_2); got {x.shape[1]}."
            )
        rows = [*self._margin_rows(Z), self._design(Z_dependence)]
        sizes = {len(r) for r in rows if r is not None} | {len(x)}
        size = max(sizes)
        if sizes - {1, size}:
            raise ValueError(
                f"x has {len(x)} points and the covariates "
                f"{[len(r) for r in rows if r is not None]} rows (series "
                "by series, then the dependence's): give one row for all "
                "the points, or one row per point."
            )
        full = [None if r is None else _repeated(r, size) for r in rows]
        return Query(_repeated(x, size), full[:2], full[2])

    def _margin_rows(self, Z: Any) -> list:
        """Each series' covariates ``Z = [Z1, Z2]`` as rows."""
        with_covariates = [_is_regression(m) for m in self.margins]
        if Z is None and not any(with_covariates):
            return [None, None]
        if not isinstance(Z, (list, tuple)) or len(Z) != 2:
            raise ValueError(
                "Z gives the covariates of each series, Z=[Z1, Z2]: for "
                "covariates the two share give them twice, Z=[Z1, Z1], and "
                "None for a series with none."
            )
        out: list = []
        for d, (m, Zd, takes) in enumerate(
            zip(self.margins, Z, with_covariates)
        ):
            if not takes:
                if Zd is not None:
                    raise ValueError(
                        f"Series {d} has no covariates in this model: give "
                        f"None for it in Z, not {Zd!r}."
                    )
                out.append(None)
                continue
            if Zd is None:
                raise ValueError(
                    f"Series {d} was fitted with covariates "
                    f"{_coefficients(m)}: give their values in Z."
                )
            out.append(covariate_rows(m._prepare_Z(Zd), _width(m)))
        return out

    def _design(self, Z_dependence: Any) -> npt.NDArray | None:
        """The design rows of the dependence's covariates: a 1, then the
        covariates."""
        names = self._dependence.parameter_names[1:]
        if self._dependence.W is None:
            if Z_dependence is not None:
                raise ValueError(
                    "Z_dependence is for a model whose dependence follows "
                    "covariates, and this one's does not: leave it out (or "
                    "fit with Z_dependence)."
                )
            return None
        if Z_dependence is None:
            raise ValueError(
                "This model's dependence follows covariates "
                f"{[n.removeprefix('dependence: ') for n in names]}: give "
                "their values in Z_dependence."
            )
        columns = getattr(Z_dependence, "columns", None)
        if columns is not None:
            wanted = [n.removeprefix("dependence: ") for n in names]
            missing = [n for n in wanted if n not in list(columns)]
            if missing:
                raise ValueError(
                    f"Z_dependence has no column(s) {missing}: the "
                    f"dependence was fitted with {wanted}."
                )
            Z_dependence = Z_dependence[wanted].to_numpy(dtype=float)
        rows = covariate_rows(Z_dependence, len(names))
        if rows.shape[1] != len(names):
            raise ValueError(
                f"Z_dependence has {rows.shape[1]} columns and the "
                f"dependence was fitted with {len(names)}."
            )
        return onp.column_stack([onp.ones(len(rows)), rows])

    # -- the joint functions ----------------------------------------------
    def _uv(
        self, query: Query, vector: npt.NDArray | None = None
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, list, npt.NDArray]:
        """``(theta, u, v, margins, sf)`` at the points of ``query`` for
        the parameters ``vector`` (the model's by default): the copula's
        parameter at each point, the margins' ``ff`` there, the margins at
        those parameters, and their ``sf``."""
        layout = self._parameter_layout()
        vector = layout.values if vector is None else vector
        margins = [
            Series(s.fitter, Zd).at(vector[sl])
            for s, Zd, sl in zip(layout.series, query.Z, layout.slices)
        ]
        at = [
            [
                onp.clip(
                    m.series.call(name, query.x[:, d], m.params, Zd, below),
                    _U_CLIP,
                    1 - _U_CLIP,
                )
                for d, (m, Zd) in enumerate(zip(margins, query.Z))
            ]
            for name, below in (("ff", 0.0), ("sf", 1.0))
        ]
        theta = self._dependence.theta(vector[: layout.n_cop], query.W)
        return theta, at[0][0], at[0][1], margins, onp.array(at[1])

    def _joint(
        self,
        query: Query,
        on: str,
        vector: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The joint ``sf`` or ``ff`` at ``query``, and one minus it,
        which is formed from the margins so that it is accurate where it
        is small."""
        theta, u, v, _, s = self._uv(query, vector)
        survival = self._of_copula("_survival", theta, u, v)
        cdf = self._of_copula("cdf", theta, u, v)
        if on == "sf":
            return survival, u + v - cdf
        return cdf, s[0] + s[1] - survival

    def _of_copula(
        self, name: str, theta: npt.NDArray, u: Any, v: Any
    ) -> npt.NDArray:
        """A function of the family at each point's own parameter; ``nan``
        where a coordinate or the parameter is missing."""
        out = onp.full(u.shape, onp.nan)
        ok = onp.isfinite(u) & onp.isfinite(v)
        fn = getattr(self.copula, name)
        with onp.errstate(all="ignore"):
            if self._dependence.W is None:
                if ok.any() and self._dependence.inside(theta):
                    out[ok] = fn(u[ok], v[ok], *theta)
                return out
            for value in onp.unique(theta[ok & onp.isfinite(theta)]):
                rows = ok & (theta == value)
                if self._dependence.inside(onp.array([value])):
                    out[rows] = fn(u[rows], v[rows], float(value))
        return out

    @keeps_query_shape(point_ndim=1)
    def sf(
        self, x: npt.ArrayLike, Z: Any = None, Z_dependence: Any = None
    ) -> npt.NDArray:
        """
        The joint survival :math:`P(X_1 > x_1, X_2 > x_2 \\mid Z)`: both
        lives outlast their times.

        One series alone, whatever the other does, is
        ``model.margins[d].sf(x, Z)``.

        Parameters
        ----------
        x : array like
            The points ``(x_1, x_2)``: a pair, or one pair per row.
        Z : list of two
            The covariates of each series, ``[Z1, Z2]``, as in the fit:
            one row for every point, or a row per point; ``None`` for a
            series with no covariates.
        Z_dependence : array like, optional
            The dependence's covariates, for a model fitted with them.

        Returns
        -------
        numpy array
            One value per point (or per covariate row, for one point).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Frank
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.weibull(2.0, (40, 2))
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Frank, margins=[WeibullPH, WeibullPH]
        ... ).with_params([5, 10, 2, 0.5, 20, 3, -0.5])
        >>> model.sf([[5, 15], [10, 20]], Z=[[1.0], [0.0]]).round(4)
        array([0.5422, 0.1481])
        """
        x = onp.asarray(x, dtype=float)
        if len(x) == 0:
            return onp.empty(0)
        return self._joint(self._query(x, Z, Z_dependence), "sf")[0]

    @keeps_query_shape(point_ndim=1)
    def cdf(
        self, x: npt.ArrayLike, Z: Any = None, Z_dependence: Any = None
    ) -> npt.NDArray:
        """
        The joint failure probability :math:`P(X_1 \\le x_1, X_2 \\le x_2
        \\mid Z)`: both series have failed by their times. (It is not one
        minus :meth:`sf`: one series can fail and the other not.) The
        arguments are those of :meth:`sf`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Frank
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.weibull(2.0, (40, 2))
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Frank, margins=[WeibullPH, WeibullPH]
        ... ).with_params([5, 10, 2, 0.5, 20, 3, -0.5])
        >>> round(float(model.cdf([10, 20], Z=[[1.0], [0.0]])), 4)
        0.5879
        """
        x = onp.asarray(x, dtype=float)
        if len(x) == 0:
            return onp.empty(0)
        return self._joint(self._query(x, Z, Z_dependence), "ff")[0]

    def ff(
        self, x: npt.ArrayLike, Z: Any = None, Z_dependence: Any = None
    ) -> npt.NDArray:
        """The joint failure probability: another name for :meth:`cdf`."""
        return self.cdf(x, Z, Z_dependence)

    @keeps_query_shape(point_ndim=1)
    def pdf(
        self, x: npt.ArrayLike, Z: Any = None, Z_dependence: Any = None
    ) -> npt.NDArray:
        """
        The joint density of the two lives at the points ``x``, given the
        covariates; the arguments are those of :meth:`sf`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Frank
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.weibull(2.0, (40, 2))
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Frank, margins=[WeibullPH, WeibullPH]
        ... ).with_params([5, 10, 2, 0.5, 20, 3, -0.5])
        >>> round(float(model.pdf([10, 20], Z=[[1.0], [0.0]])), 5)
        0.0047
        """
        x = onp.asarray(x, dtype=float)
        if len(x) == 0:
            return onp.empty(0)
        query = self._query(x, Z, Z_dependence)
        theta, u, v, margins, _ = self._uv(query)
        out = self._of_copula("pdf", theta, u, v)
        for d, (m, Zd) in enumerate(zip(margins, query.Z)):
            out = out * m.series.call("df", query.x[:, d], m.params, Zd)
        return out

    # -- one series given the other ---------------------------------------
    @keeps_query_shape(point_ndim=1)
    def sf_given_failure(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        given_dim: int = 0,
        Z_dependence: Any = None,
    ) -> npt.NDArray:
        """
        The survival of one series given that the other **failed at** its
        time: :math:`P(X_2 > x_2 \\mid X_1 = x_1, Z)` for ``given_dim=0``
        (the first series is the one known), :math:`P(X_1 > x_1 \\mid X_2
        = x_2, Z)` for ``given_dim=1``. The other arguments are those of
        :meth:`sf`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Frank
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.weibull(2.0, (40, 2))
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Frank, margins=[WeibullPH, WeibullPH]
        ... ).with_params([5, 10, 2, 0.5, 20, 3, -0.5])
        >>> model.sf_given_failure([[2, 15], [20, 15]], [[0.0], [0.0]]).round(4)
        array([0.2032, 0.966 ])
        """  # noqa: E501
        return self._conditional(x, Z, given_dim, Z_dependence, True)

    @keeps_query_shape(point_ndim=1)
    def sf_given_survival(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        given_dim: int = 0,
        Z_dependence: Any = None,
    ) -> npt.NDArray:
        """
        The survival of one series given that the other **outlasted** its
        time: :math:`P(X_2 > x_2 \\mid X_1 > x_1, Z)` for ``given_dim=0``
        (the first series is the one known), :math:`P(X_1 > x_1 \\mid X_2
        > x_2, Z)` for ``given_dim=1``. The other arguments are those of
        :meth:`sf`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Frank
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.weibull(2.0, (40, 2))
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Frank, margins=[WeibullPH, WeibullPH]
        ... ).with_params([5, 10, 2, 0.5, 20, 3, -0.5])
        >>> joint = model.sf([10, 15], [[0.0], [0.0]])
        >>> alone = model.margins[0].sf(10, [0.0])
        >>> given = model.sf_given_survival([10, 15], [[0.0], [0.0]])
        >>> bool(np.isclose(given, joint / alone))
        True
        """
        return self._conditional(x, Z, given_dim, Z_dependence, False)

    def _conditional(
        self,
        x: npt.ArrayLike,
        Z: Any,
        given_dim: Any,
        Z_dependence: Any,
        failed: bool,
    ) -> npt.NDArray:
        if isinstance(given_dim, bool) or given_dim not in (0, 1):
            raise ValueError(
                "given_dim must be 0 or 1 (the series whose life is "
                f"known), got {given_dim!r}."
            )
        x = onp.asarray(x, dtype=float)
        if len(x) == 0:
            return onp.empty(0)
        theta, u, v, _, s = self._uv(self._query(x, Z, Z_dependence))
        if failed:
            name = "_du_upper" if given_dim == 0 else "_dv_upper"
            return self._of_copula(name, theta, u, v)
        return self._of_copula("_survival", theta, u, v) / s[int(given_dim)]

    def random(
        self,
        size: int,
        Z: Any = None,
        Z_dependence: Any = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Draw ``size`` pairs of lives, an array of shape ``(size, 2)``, at
        the covariates ``Z`` and ``Z_dependence`` (as for :meth:`sf`): one
        row shared by every pair, or a row for each.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import CopulaRegression, Frank
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.weibull(2.0, (40, 2))
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Frank, margins=[WeibullPH, WeibullPH]
        ... ).with_params([5, 10, 2, 0.5, 20, 3, -0.5])
        >>> model.random(40, Z=[Z, Z], random_state=0).shape
        (40, 2)
        """
        if (
            isinstance(size, bool)
            or not isinstance(size, (int, onp.integer))
            or size < 0
        ):
            raise ValueError(
                f"size is the number of pairs to draw, got {size!r}."
            )
        rows = [*self._margin_rows(Z), self._design(Z_dependence)]
        for r in rows:
            if r is not None and len(r) not in (1, size):
                raise ValueError(
                    f"size is {size} and the covariates have {len(r)} rows: "
                    "give one row for every pair, or one row per pair."
                )
        full = [None if r is None else _repeated(r, size) for r in rows]
        rng: Any = as_generator(random_state)
        entries = self.params[: len(self._dependence.parameter_names)]
        uv = onp.full((size, 2), onp.nan)
        if full[2] is None:
            uv[:] = onp.column_stack(self.copula.sample_uv(size, entries, rng))
        else:
            theta = self._dependence.theta(entries, full[2])
            for value in onp.unique(theta[onp.isfinite(theta)]):
                at = theta == value
                uv[at] = onp.column_stack(
                    self.copula.sample_uv(int(at.sum()), [float(value)], rng)
                )
        out = onp.empty((size, 2))
        for d, (m, Zd) in enumerate(zip(self.margins, full[:2])):
            if size:
                q = m.qf(uv[:, d]) if Zd is None else m.qf(uv[:, d], Zd)
                out[:, d] = onp.ravel(q)
        return out

    # -- the dependence ---------------------------------------------------
    def dependence(self, Z_dependence: Any = None) -> Any:
        """
        The copula family's own parameter (``theta``, ``rho``): the fitted
        one, or its value at each row of ``Z_dependence`` for a model
        whose dependence follows covariates. ``nan`` for the independence
        copula, which has none.
        """
        return self._measure(lambda *theta: theta[0], Z_dependence)

    def kendall_tau(self, Z_dependence: Any = None) -> Any:
        """
        Kendall's tau of the two lives at the same covariates, what
        dependence the margins' covariates leave: one value, or one for
        each row of ``Z_dependence`` for a model whose dependence follows
        covariates.
        """
        return self._measure(self.copula.kendall_tau, Z_dependence)

    def spearman_rho(self, Z_dependence: Any = None) -> Any:
        """Spearman's rho of the two lives at the same covariates; see
        :meth:`kendall_tau`."""
        return self._measure(self.copula.spearman_rho, Z_dependence)

    def _measure(self, measure: Callable[..., float], Z: Any) -> Any:
        entries = self.params[: len(self._dependence.parameter_names)]
        W = self._design(Z)
        if W is None:
            if not entries.size:
                # (the independence copula: every measure of it is 0)
                known = measure in (
                    self.copula.kendall_tau,
                    self.copula.spearman_rho,
                )
                return 0.0 if known else onp.nan
            return float(measure(*entries))
        theta = self._dependence.theta(entries, W)
        out = onp.array(
            [
                float(measure(float(t))) if onp.isfinite(t) else onp.nan
                for t in theta
            ]
        )
        return float(out[0]) if onp.ndim(Z) < 2 and out.size == 1 else out

    # -- likelihood and information criteria ------------------------------
    def _fit_stats(self) -> tuple[float, float]:
        """``(neg_ll, n_obs)``: the negative log-likelihood and BIC's
        sample size, computed once."""
        if self.k is None or (self.data is None and self._neg_ll is None):
            raise ValueError(
                "The log-likelihood is only available for a model fitted to "
                "data with `fit`, not one built from parameters."
            )
        if self._neg_ll is None or self._n_obs is None:
            layout = self._parameter_layout()
            self._neg_ll = neg_ll_of(layout, self.data)(layout.values)
            self._n_obs = ic_sample_size(
                self.data.c, self.data.n, t=self.data.t
            )
        return float(self._neg_ll), float(self._n_obs)

    def neg_ll(self) -> float:
        """The negative log-likelihood of the pairs the model was fitted
        to, with each series' censoring, the truncation and the counts."""
        return self._fit_stats()[0]

    @property
    def log_likelihood(self) -> float:
        """The log-likelihood at the estimates, ``-neg_ll()``."""
        return -self.neg_ll()

    def aic(self) -> float:
        """Akaike's information criterion, :math:`2k - 2\\ln L`; lower is
        better."""
        neg_ll = self.neg_ll()
        assert self.k is not None  # (_fit_stats checked)
        return 2.0 * self.k + 2.0 * neg_ll

    def bic(self) -> float:
        """The Bayesian information criterion, :math:`k \\ln N - 2\\ln L`,
        with ``N`` the pairs in which at least one series failed (all of
        them, where none did); lower is better."""
        neg_ll, n_obs = self._fit_stats()
        assert self.k is not None
        return float(self.k * onp.log(n_obs) + 2.0 * neg_ll)

    def aic_c(self) -> float:
        """The small-sample corrected AIC, with the ``N`` of
        :meth:`bic`."""
        _, n_obs = self._fit_stats()
        assert self.k is not None
        return corrected_aic(self.aic(), self.k, n_obs)

    # -- uncertainty ------------------------------------------------------
    def _joint_covariance(self) -> npt.NDArray:
        if self._covariance is not None:
            return self._covariance
        if self.k is None:
            raise no_covariance_error(
                "it was built from its parameters, not fitted to data"
            )
        if self.data is None:
            raise no_covariance_error(
                "it was restored from a dictionary saved without one, and a "
                "restored model keeps no data to compute it from: refit the "
                "model for its standard errors and bounds"
            )
        layout = self._parameter_layout()
        cov, _ = joint_covariance(layout, self.data, self.method)
        cov[layout.aliased, :] = onp.nan
        cov[:, layout.aliased] = onp.nan
        self._covariance = cov
        return cov

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of ``params``, in its order. For ``how="MLE"`` the
        inverse of the Hessian of the joint negative log-likelihood in
        every parameter; for ``how="IFM"`` the Godambe (sandwich)
        covariance of the two stages, which carries the margins'
        uncertainty into the dependence (as ``CopulaModel.covariance``
        describes).

        A coefficient the data do not determine, a dependence at an end of
        its family's range (independence, for a Clayton) and one that ran
        off have no variance: ``nan`` row and column.
        """
        cov = self._joint_covariance()
        layout = self._parameter_layout()
        known = layout.on_bound() | layout.run_off | layout.aliased
        if onp.isnan(onp.diag(cov)[~known]).any():
            warn_no_covariance()
        return onp.array(cov)

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The standard error of each of ``params``: the square roots of
        the diagonal of :meth:`covariance`."""
        with onp.errstate(invalid="ignore"):
            return onp.sqrt(onp.diag(self.covariance()))

    def _lr_refusal(self) -> tuple[str, str] | None:
        """``(why, use)`` where the model has no likelihood-ratio bound."""
        if self.k is None:
            return (
                "a model built from its parameters has no data, so no "
                "likelihood to profile",
                "a fit to data, `fit`, for it",
            )
        if self.data is None:
            return (
                "a model restored from a dictionary keeps no data, so no "
                "likelihood to profile",
                "a fit to the data for it",
            )
        if self.method == "IFM" and self._dependence.parameter_names:
            return (
                "the two-stage (IFM) estimate does not maximise the joint "
                "likelihood, so the likelihood-ratio statistic about it is "
                "not chi-squared",
                "method='wald' (its Godambe covariance) or "
                "method='bootstrap', or refit with how='MLE'",
            )
        return None

    def _check_method(self, name: str, method: Any) -> str:
        no_lr = self._lr_refusal()
        if no_lr is None:
            return check_bound_method(self, name, method, _METHODS)
        offered = tuple(m for m in _METHODS if m != "lr")
        return check_bound_method(self, name, method, offered, lr=no_lr)

    def _no_wald_advice(self) -> str:
        boot = "the case bootstrap, `method='bootstrap'`"
        if self._lr_refusal():
            return f"use {boot}"
        return f"use the profile-likelihood bound, `method='lr'`, or {boot}"

    def _lr_region(self) -> Any:
        """The joint likelihood as the profile-likelihood bounds search
        it, built once."""
        kept = self.__dict__.get("_lr_region_kept")
        if kept is not None:
            return kept
        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        layout = self._parameter_layout()
        cov = onp.array(self._joint_covariance())
        gone = layout.run_off | layout.aliased
        if gone.any():
            # Only the searches' scale: its own size for one with no
            # variance
            cov[gone[:, None] | gone] = 0.0
            cov[gone, gone] = onp.maximum(layout.values[gone] ** 2, 1e-4)
        region = LikelihoodRegion(
            neg_ll_of(layout, self.data),
            layout.values,
            layout.names,
            layout.bounds,
            set(onp.flatnonzero(~layout.estimated).tolist()),
            cov,
            neg_ll_grad=neg_ll_gradient_of(layout, self.data, cov),
        )
        self.__dict__["_lr_region_kept"] = region
        return region

    def __getstate__(self) -> dict:
        """The state to pickle, without the searches' and the bootstrap's
        caches (closures), rebuilt when needed."""
        state = dict(vars(self))
        for key in ("_lr_region_kept", "_refit_bounds_kept", "_layout_kept"):
            state.pop(key, None)
        return state

    def _resampling(self) -> Resampling:
        """The case bootstrap: pairs drawn with their covariates, the
        whole fit done again on each resample."""
        from surpyval.multivariate.parametric.data import (
            MultivariateSurpyvalData,
        )

        from .copula_regression import CopulaRegression

        data, dep = self.data, self._dependence
        assert self._specs is not None and self.Z is not None
        specs, Z, how = self._specs, self.Z, self.method

        def refit(resample: Resample) -> Any:
            keep = resample.counts > 0
            sample = MultivariateSurpyvalData(
                data.x[keep],
                c=data.c[keep],
                n=resample.counts[keep],
                t=data.t[keep],
                xl=data.xl[keep],
                xr=data.xr[keep],
            )
            fit = CopulaRegression.fit(
                sample,
                Z=[None if Zd is None else Zd[keep] for Zd in Z],
                copula=self.copula,
                margins=specs,
                Z_dependence=None if dep.W is None else dep.W[keep, 1:],
                how=how,
            )
            if not onp.all(onp.isfinite(fit.params[onp.isfinite(at)])):
                raise ValueError(
                    "the resample does not determine every coefficient"
                )
            return fit

        at = self.params
        return Resampling(onp.asarray(data.n), refit, multinomial=True)

    def _refit_bounds(self, method: str) -> RefitBounds:
        if self.data is None or self._specs is None:
            why = (
                "was built from its parameters"
                if self.k is None
                else "was restored from a dictionary, which keeps none"
            )
            use = "fit it to its data"
            if self._covariance is not None:
                use += ", or use method='wald', from the saved covariance"
            raise ValueError(
                f"method={method!r} refits the model to resamples of its "
                f"data, and this model {why}: {use}."
            )
        kept = self.__dict__.get("_refit_bounds_kept")
        if kept is None:
            lr = None if self._lr_refusal() else "method='lr'"
            kept = RefitBounds(self._resampling, self.params, alternative=lr)
            self.__dict__["_refit_bounds_kept"] = kept
        return kept

    def _boot(
        self,
        method: str,
        value: Callable[[Any], npt.NDArray],
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The percentile or BCa interval of ``value(model)`` (an array)
        over the case bootstrap's refits, warned of once."""
        bounds = self._refit_bounds(method)
        fits = bounds.refits(n_boot, random_state)
        fits.warn(advice=_NO_REFITS)
        return onp.asarray(
            bounds.interval(
                method,
                value,
                value(self),
                alpha_ci,
                bound,
                n_boot,
                random_state,
                fits=fits,
            )
        )

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bound(s) on one of ``parameter_names``.

        Parameters
        ----------
        name : str
            The parameter: ``"theta"``, ``"margin 0: coef_0"``, ...
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : {'two-sided', 'upper', 'lower'}, optional
            Defaults to two-sided.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            ``'wald'`` (the default), from :meth:`covariance`, on a scale
            that keeps the bound in the parameter's range; ``'lr'``, the
            profile of the joint likelihood (``how="MLE"`` fits only);
            ``'bootstrap'`` and ``'bca'``, the percentile and BCa
            intervals over refits to resampled pairs.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Returns
        -------
        numpy array
            ``[lower, upper]``, or the one bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import Clayton, CopulaRegression
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.binomial(1, 0.5, (100, 1)).astype(float)
        >>> shared = rng.gamma(0.5, 1.0, (100, 1))
        >>> x = 10 * (rng.exponential(size=(100, 2)) / shared) ** 0.5
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Clayton, margins=[WeibullPH, WeibullPH]
        ... )
        >>> model.param_cb("margin 0: coef_0").shape
        (2,)
        """
        check_alpha_ci(alpha_ci)
        method = self._check_method("param_cb", method)
        check_option("bound", bound, BOUNDS)
        layout = self._parameter_layout()
        if name not in layout.names:
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of {layout.names}"
            )
        warn_past_tested(alpha_ci, method)
        i = layout.names.index(name)
        nothing = onp.full(2 if bound == "two-sided" else 1, onp.nan)
        if layout.aliased[i]:
            warn_wald_undefined(
                param_name(name),
                "the data do not determine it (its covariate is constant "
                "or a combination of others)",
                advice="leave that covariate out",
            )
            return nothing
        if method == "lr":
            return profile_bounds(self._lr_region(), name, alpha_ci, bound)
        if method in ("bootstrap", "bca"):
            return onp.atleast_1d(
                onp.squeeze(
                    self._boot(
                        method,
                        lambda m: m.params[i : i + 1],
                        alpha_ci,
                        bound,
                        n_boot,
                        random_state,
                    )
                )
            )
        var = float(self._joint_covariance()[i, i])
        advice = self._no_wald_advice()
        if layout.run_off[i]:
            warn_wald_undefined(
                param_name(name),
                "the dependence ran off to an end of its family's range",
                advice=advice,
            )
            return nothing
        value = float(layout.values[i])
        low, high = layout.bounds[i]
        if onp.isnan(var) and layout.on_bound()[i]:
            # Its place at an end is why there is no bound: the warning
            # says so
            var = 0.0
            ends = [end for end in (low, high) if end is not None]
            value = float(min(ends, key=lambda end: abs(end - value)))
        return wald_bound_on_support(
            value, var, low, high, alpha_ci, bound, name, advice=advice
        )

    @keeps_query_shape(point_ndim=1)
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: Any = None,
        Z_dependence: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on the joint survival :meth:`sf` or the joint
        failure probability :meth:`ff` at the points ``x`` and the
        covariates given, with every parameter's uncertainty, the margins'
        and the dependence's.

        One series alone is its joint survival with the other's time at
        the start of its life, ``cb([x_1, 0], Z)``: the other outlasts 0
        for sure.

        Parameters
        ----------
        x, Z, Z_dependence
            As for :meth:`sf`.
        on : {'sf', 'ff'}, optional
            The joint survival (the default, also ``'R'``) or the joint
            failure probability (also ``'F'``).
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : {'two-sided', 'upper', 'lower'}, optional
            Defaults to two-sided.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            The delta method on the logit scale (the default), the
            extremes over the likelihood region (``how="MLE"`` fits only),
            or the percentile or BCa interval of the case bootstrap.
        n_boot : int, optional
            The number of bootstrap resamples. Default 1000.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Returns
        -------
        numpy array
            One row per point, ``[lower, upper]``, or one bound per point.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import Clayton, CopulaRegression
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.binomial(1, 0.5, (100, 1)).astype(float)
        >>> shared = rng.gamma(0.5, 1.0, (100, 1))
        >>> x = 10 * (rng.exponential(size=(100, 2)) / shared) ** 0.5
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Clayton, margins=[WeibullPH, WeibullPH]
        ... )
        >>> low, high = model.cb([10, 10], Z=[[1.0], [1.0]])
        >>> bool(low < model.sf([10, 10], Z=[[1.0], [1.0]]) < high)
        True
        """
        check_alpha_ci(alpha_ci)
        check_option("on", on, _CB_ON)
        check_option("bound", bound, BOUNDS)
        method = self._check_method("cb", method)
        warn_past_tested(alpha_ci, method)
        x = onp.asarray(x, dtype=float)
        if len(x) == 0:
            return onp.empty((0, 2) if bound == "two-sided" else (0,))
        query = self._query(x, Z, Z_dependence)
        joint = "sf" if on in ("sf", "R") else "ff"
        if method in ("bootstrap", "bca"):
            return self._boot(
                method,
                lambda m: m._joint(query, joint)[0],
                alpha_ci,
                bound,
                n_boot,
                random_state,
            )
        if method == "lr":
            return self._cb_lr(query, joint, alpha_ci, bound)
        p_hat, complement = self._joint(query, joint)
        se = self._delta_se(query, joint, p_hat)
        if joint == "sf":
            return sf_link_bound(
                p_hat, se, alpha_ci, bound, "logit", complement, on="sf"
            )
        return sf_link_bound(
            complement, se, alpha_ci, bound, "logit", p_hat, on="ff"
        )

    def _delta_se(
        self, query: Query, joint: str, p_hat: npt.NDArray
    ) -> npt.NDArray:
        """The delta method's standard error of the joint probability at
        each point. A dependence at an end of its family (or run off) is
        held there."""
        cov, layout = self._joint_covariance(), self._parameter_layout()
        held = layout.on_bound() | layout.run_off | layout.aliased
        entries = onp.flatnonzero(~held)
        with onp.errstate(all="ignore"):
            J = jacobian(
                lambda vector: self._joint(query, joint, vector)[0],
                layout,
                entries,
                onp.sqrt(onp.abs(onp.diag(cov))),
            )
        sub = cov[onp.ix_(entries, entries)]
        var = onp.einsum("ij,jk,ik->i", J, sub, J)
        bad = ~(var >= 0) & onp.isfinite(p_hat)
        if bad.any():
            warn_wald_undefined(
                f"{joint} at x = {query.x[bad].tolist()}",
                "its delta-method variance is negative or not finite, so "
                "the parameter covariance is not positive definite",
                advice=self._no_wald_advice(),
            )
        with onp.errstate(invalid="ignore"):
            return onp.sqrt(onp.where(var >= 0, var, onp.nan))

    def _cb_lr(
        self, query: Query, joint: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The extremes of the joint probability over the likelihood
        region of every parameter, searched on its logit."""
        width = 2 if bound == "two-sided" else 1
        rows = []
        for i in range(len(query.x)):
            one = Query(
                query.x[i : i + 1],
                [None if Zd is None else Zd[i : i + 1] for Zd in query.Z],
                None if query.W is None else query.W[i : i + 1],
            )

            def psi(vector: npt.NDArray, one: Query = one) -> float:
                p, q = self._joint(one, joint, vector)
                with onp.errstate(all="ignore"):
                    return float(onp.log(p[0]) - onp.log(q[0]))

            if not onp.isfinite(psi(self._parameter_layout().values)):
                rows.append(onp.full(width, onp.nan))
                continue
            rows.append(
                profile_bounds(self._lr_region(), psi, alpha_ci, bound)
            )
        with onp.errstate(over="ignore"):
            out = 1.0 / (1.0 + onp.exp(-onp.array(rows, dtype=float)))
        return out if bound == "two-sided" else out[:, 0]

    @wald_needs_a_maximum
    def kendall_tau_cb(
        self,
        Z_dependence: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bound(s) on :meth:`kendall_tau`, one row for each row
        of ``Z_dependence`` for a model whose dependence follows
        covariates. Tau rises (or, for a copula rotated by 90 or 270
        degrees, falls) with the family's parameter, so the bound is the
        parameter's, carried through: :meth:`param_cb`'s, or with
        covariates that on the linear predictor. ``method`` and the other
        arguments are those of :meth:`param_cb`.

        Returns
        -------
        numpy array or float
            ``[lower, upper]`` for a two-sided bound, else the one bound;
            for several rows of ``Z_dependence``, one row (or value) each.
        """
        check_alpha_ci(alpha_ci)
        return self._measure_cb(
            "kendall_tau",
            Z_dependence,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    @wald_needs_a_maximum
    def spearman_rho_cb(
        self,
        Z_dependence: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bound(s) on :meth:`spearman_rho`, formed as
        :meth:`kendall_tau_cb` forms Kendall's tau's, with the same
        arguments and shape: rho too rises or falls with the family's
        parameter, one way.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> from surpyval.multivariate import Clayton, CopulaRegression
        >>> rng = np.random.default_rng(1)
        >>> Z = rng.binomial(1, 0.5, (100, 1)).astype(float)
        >>> shared = rng.gamma(0.5, 1.0, (100, 1))
        >>> x = 10 * (rng.exponential(size=(100, 2)) / shared) ** 0.5
        >>> model = CopulaRegression.fit(
        ...     x, Z=[Z, Z], copula=Clayton, margins=[WeibullPH, WeibullPH]
        ... )
        >>> model.spearman_rho_cb().shape
        (2,)
        """
        check_alpha_ci(alpha_ci)
        return self._measure_cb(
            "spearman_rho",
            Z_dependence,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
        )

    def _measure_cb(
        self,
        name: str,
        Z_dependence: Any,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> Any:
        """The bounds of the rank correlation ``name``, a monotone function
        of the family's one parameter."""
        check_option("bound", bound, BOUNDS)
        method = self._check_method(name + "_cb", method)
        W = self._design(Z_dependence)
        size = 1 if W is None else len(W)
        one = size == 1 and onp.ndim(Z_dependence) < 2
        width = 2 if bound == "two-sided" else 1
        if not self._dependence.parameter_names:
            # (the independence copula: known)
            return onp.zeros(2) if bound == "two-sided" else 0.0
        warn_past_tested(alpha_ci, method, depth=1)
        if method in ("bootstrap", "bca"):
            rows = None if W is None else W[:, 1:]
            out = self._boot(
                method,
                lambda m: onp.atleast_1d(getattr(m, name)(rows)),
                alpha_ci,
                bound,
                n_boot,
                random_state,
            ).reshape(size, width)
        else:
            ends = {"two-sided": bound, "upper": "lower", "lower": "upper"}
            measure = getattr(self.copula, name)
            falls = self.copula.rotation in (90, 270)
            side = ends[bound] if falls else bound
            theta = self._dependence_ends(W, alpha_ci, side, method)
            out = onp.array(
                [
                    [
                        float(measure(float(t))) if t == t else onp.nan
                        for t in row
                    ]
                    for row in theta
                ]
            )
            out = onp.sort(out, axis=1)
        if bound == "two-sided":
            return out[0] if one else out
        return float(out[0, 0]) if one else out[:, 0]

    def _dependence_ends(
        self, W: npt.NDArray | None, alpha_ci: float, bound: str, method: str
    ) -> npt.NDArray:
        """The bounds on the family's parameter (at each row of ``W``)."""
        dep = self._dependence
        if W is None:
            name = dep.parameter_names[0]
            return self.param_cb(name, alpha_ci, bound, method)[None, :]
        n = W.shape[1]
        rows = []
        for w in W:
            if method == "lr":
                rows.append(
                    profile_bounds(
                        self._lr_region(),
                        lambda vector, w=w: float(w @ vector[:n]),
                        alpha_ci,
                        bound,
                    )
                )
                continue
            var = float(w @ self._joint_covariance()[:n, :n] @ w)
            rows.append(
                wald_bound_on_support(
                    float(w @ self.params[:n]),
                    var,
                    None,
                    None,
                    alpha_ci,
                    bound,
                    "the dependence's linear predictor",
                    advice=self._no_wald_advice(),
                )
            )
        return dep.from_eta(onp.array(rows))

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> dict:
        """
        Serialise to a plain dictionary: the family, the dependence's
        parameters and covariates, each margin's own ``to_dict``, and the
        fit's likelihood, counts and covariance where it has them. The
        data is not stored. Restore with ``surpyval.from_dict``.
        """
        dep = self._dependence
        out: dict = {
            "parameterization": "copula-regression",
            "copula": self.copula.name,
            "dependence": self.params[: len(dep.parameter_names)].tolist(),
            "how": self.method,
            "margins": [m.to_dict() for m in self.margins],
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if self.copula.rotation:
            out["rotation"] = int(self.copula.rotation)
        if dep.W is not None:
            out["dependence_names"] = list(dep.parameter_names)
        if self.k is not None:
            out["_neg_ll"], out["ic_n"] = self._fit_stats()
            out["k"] = int(self.k)
            with ignoring_warnings():
                try:
                    out["covariance"] = self._joint_covariance().tolist()
                except ValueError:
                    pass
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CopulaRegressionModel:
        """Rebuild the model from a :meth:`to_dict` dictionary."""
        import surpyval

        from .archimedean import AMH, Clayton, Frank, Gumbel, Independence, Joe
        from .elliptical import Gaussian

        families: dict = {
            c.name: c
            for c in (Independence, Clayton, Gumbel, Frank, Gaussian, Joe, AMH)
        }
        name = model_dict["copula"]
        if name not in families:
            raise ValueError(
                f"Unknown copula family {name!r}; expected one of "
                f"{sorted(families)}. A custom copula cannot be rebuilt "
                "from its name alone."
            )
        family = families[name].rotated(model_dict.get("rotation", 0))
        names = model_dict.get("dependence_names")
        W = None if names is None else onp.empty((0, len(names)))
        model = cls(
            Dependence(family, W, names),
            onp.array(model_dict["dependence"], dtype=float),
            [surpyval.from_dict(m) for m in model_dict["margins"]],
            how=model_dict.get("how", "given"),
            k=model_dict.get("k"),
        )
        model.maximum = restored_maximum(model_dict)
        model.maximum_gap = restored_gap(model_dict)
        if "_neg_ll" in model_dict:
            model._neg_ll = float(model_dict["_neg_ll"])
            model._n_obs = float(model_dict["ic_n"])
        if "covariance" in model_dict:
            size = model.params.size
            model._covariance = onp.array(
                model_dict["covariance"], dtype=float
            ).reshape(size, size)
        return model

    def __repr__(self) -> str:
        family = self.copula.name
        if self.copula.rotation:
            family += f" (rotated {self.copula.rotation} degrees)"
        names = self.parameter_names
        n = len(self._dependence.parameter_names)
        dependence = ", ".join(
            f"{a.removeprefix('dependence: ')}={v:.4g}"
            for a, v in zip(names[:n], self.params[:n])
        )
        lines = [
            "Copula Regression SurPyval Model",
            "================================",
            f"Copula    : {family}",
            f"Dependence: {dependence or '(none)'}",
        ]
        for d, m in enumerate(self.margins):
            own = f"margin {d}: "
            values = ", ".join(
                f"{a.removeprefix(own)}={v:.4g}"
                for a, v in zip(names, self.params)
                if a.startswith(own)
            )
            lines += [f"Margin {d}  : {_label(m)}", " " * 12 + values]
        lines.append(f"Fitted by : {self.method}")
        return "\n".join(lines)


# -- the margins ----------------------------------------------------------
def _is_regression(margin: Any) -> bool:
    return hasattr(margin, "reg_model")


def _fitter(margin: Any) -> Any:
    """The object whose functions give a fitted margin's, of the times,
    the covariates and every parameter."""
    return margin.model if _is_regression(margin) else margin.dist


def _width(margin: Any) -> int:
    """The number of a regression margin's covariates."""
    return len(margin.params) - margin.k_dist


def _coefficients(margin: Any) -> list[str]:
    return list(margin.parameter_names[margin.k_dist :])


def _label(margin: Any) -> str:
    if not _is_regression(margin):
        return margin.dist.name
    return f"{margin.dist.name}, {getattr(margin, 'kind', 'regression')}"


def margin_at(margin: Any, values: npt.NDArray) -> Any:
    """A fitted margin's model with the parameters ``values``."""
    if _is_regression(margin):
        return margin.with_params(values)
    return margin.dist.from_params(values)


def _repeated(rows: npt.NDArray, size: int) -> npt.NDArray:
    """``rows``, a single one repeated ``size`` times."""
    if len(rows) == size:
        return rows
    return onp.repeat(rows, size, axis=0)


def _without_rows(dependence: Dependence) -> Dependence:
    """The dependence without the data's design rows."""
    W = dependence.W
    if W is None:
        return Dependence(dependence.family)
    return Dependence(
        dependence.family, W[:0], list(dependence.parameter_names)
    )
