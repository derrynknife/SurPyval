"""The Gaussian and Student-t copulas of three or more series.

``Gaussian.fit`` and ``StudentT.fit`` given data with more than two axes
(and their ``from_params`` given more than two margins) use the families
here: the copula of a multivariate normal, or t, vector with a
correlation matrix.

The correlation matrix is ``structure="unstructured"`` (a correlation per
pair of series, ``rho_i_j``) or ``"exchangeable"`` (one ``rho`` for every
pair). It is searched in coordinates that keep it positive definite: the
unstructured matrix through its canonical partial correlations (the
Cholesky factor's rows as successive partial correlations, Lewandowski,
Kurowicka and Joe 2009), each on Fisher's z scale, and the exchangeable
``rho`` on the logit scale of its range ``(-1 / (D - 1), 1)``.

A row's likelihood is the copula density of its observed coordinates
times the probability, given them, that the censored coordinates lie in
their rectangle (a conditional normal, or t, vector), from
``_rectangle.py``: closed forms for one or two censored coordinates, a
deterministic quadrature for three, and a fixed lattice rule for four or
more (whose integration order is read from the data, so that the
likelihood is smooth in the parameters). Truncation is refused.
"""

from __future__ import annotations

from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.special import ndtr, ndtri, poch, stdtr

from surpyval.utils.linalg import curvature_scales, numerical_hessian
from surpyval.utils.no_maximum import warn_no_maximum
from surpyval.utils.rng import as_generator
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option

from ._rectangle import MAX_AXES, rectangle
from ._rows_in_logs import log_factor, loglik
from ._scores import _log_diff_ndtr
from ._small_rectangle import log_normal_rectangle
from ._small_windows import scores_of
from .copula import (
    _LOG_FLOOR,
    _U_CLIP,
    Copula,
    _check_margins,
    _perfect_dependence,
)
from .elliptical import (
    _FAR_T,
    _GAUSSIAN_NU,
    _NU_RUN_OFF,
    StudentT,
    StudentTCopula,
    _normal_score,
)

#: The forms of the correlation matrix.
STRUCTURES = ("unstructured", "exchangeable")
# A start is kept this far inside the positive-definite matrices
_MIN_EIGENVALUE = 0.02
#: A correlation matrix whose smallest eigenvalue is below this is nearly
#: singular: a fit that reached it reports no finite maximum unless the
#: likelihood is shown to have one there (``_has_maximum``).
_NEARLY_SINGULAR = 1e-6
#: ... and below this it is at the edge of the positive-definite ones for
#: the fit's search (``_at_edge``), which stops there: the likelihood's
#: rounding (about ``1e-16 / eigenvalue`` of it) is then no longer small
#: beside the changes that matter.
_EDGE_EIGENVALUE = 1e-10
#: A t quantile of scipy's past this is taken from its log instead: some
#: versions of ``stdtrit`` stop at about 1e100, short of ``_FAR_T``
_STDTRIT_MOST = 1e90
#: How far below the maximum of its quadratic approximation the
#: log-likelihood of a verified maximum may be (``_has_maximum``).
_SHORT_OF_MAXIMUM = 1e-3
#: The steps of that check, in standard errors of each coordinate alone
_MAXIMUM_STEP = 0.1
#: The most searches made on from an answer near a singular matrix that is
#: not a maximum (``_search_theta``).
_SEARCHES = 10


def _pair_view(data: Any, i: int, j: int) -> Any:
    """The two series ``i`` and ``j`` of ``data`` (its values, censoring
    codes and counts), for the bivariate checks."""

    class _Pair:
        x = data.x[:, [i, j]]
        c = data.c[:, [i, j]]
        n = data.n

    return _Pair


class EllipticalCopulaND(Copula):
    """The Gaussian or Student-t copula of ``axes`` series (three or
    more), made by ``Gaussian.fit`` and ``StudentT.fit`` on data with that
    many axes, and by their ``from_params``.

    Its parameters are the correlations, ``rho_i_j`` for each pair of
    series ``i < j`` in the order ``(0, 1), (0, 2), ..., (1, 2), ...``
    (``structure="unstructured"``) or one ``rho`` shared by every pair
    (``"exchangeable"``), then the Student-t copula's degrees of freedom
    ``nu``.

    Examples
    --------
    >>> from surpyval import Weibull
    >>> from surpyval.multivariate import Gaussian
    >>> margins = [Weibull.from_params([10 * (d + 1), 2]) for d in range(3)]
    >>> model = Gaussian.from_params([0.5, 0.2, 0.4], margins)
    >>> model.copula
    Gaussian copula of 3 series (unstructured)
    >>> model.parameter_names
    ['rho_0_1', 'rho_0_2', 'rho_1_2']
    >>> model.correlation
    array([[1. , 0.5, 0.2],
           [0.5, 1. , 0.4],
           [0.2, 0.4, 1. ]])
    """

    student = False
    exchangeable = False
    # Nelder-Mead's default tolerances (1e-4 on the search's scale) left
    # the correlations up to 2e-5 from the maximum, inside what the
    # verification of a maximum accepts; a correlation matrix has many
    # coordinates, so the search goes on to tighter ones.
    #
    # The search also stops where it can make no more progress: at a
    # correlation matrix whose smallest eigenvalue is below
    # ``_EDGE_EIGENVALUE`` (``_at_edge``), or on a simplex collapsed to a
    # few units in the last place (``copula._StalledSearch``, #1919);
    # ``maxfev`` is a backstop (scipy sets none where ``maxiter`` is
    # given).
    _search_options = {
        "xatol": 1e-8,
        "fatol": 1e-10,
        "maxiter": 20000,
        "maxfev": 20000,
    }

    def __init__(self, name: str, axes: int, structure: str) -> None:
        self.name = name
        self.student = name == "StudentT"
        self.n_axes = int(axes)
        self.structure = structure
        self.pairs = [
            (i, j) for i in range(self.n_axes) for j in range(i + 1, axes)
        ]
        if structure == "unstructured":
            names = [f"rho_{i}_{j}" for i, j in self.pairs]
            bounds: list = [(-1, 1)] * len(names)
        else:
            names = ["rho"]
            bounds = [(-1.0 / (self.n_axes - 1), 1)]
        self.n_corr = len(names)
        if self.student:
            names.append("nu")
            bounds.append((0, None))
        self.parameter_names = names
        self.bounds = tuple(bounds)
        self.dependence_limits = {}

    def __repr__(self) -> str:
        return f"{self.name} copula of {self.n_axes} series ({self.structure})"

    def _model_cls(self) -> Any:
        from ._nd_model import MultivariateCopulaModel

        return MultivariateCopulaModel

    def _saved(self) -> dict:
        """What a model's dictionary records of the family."""
        return {
            "copula": f"Multivariate{self.name}",
            "axes": self.n_axes,
            "structure": self.structure,
        }

    # -- the parameters ----------------------------------------------------
    def correlation(self, *params: Any) -> npt.NDArray:
        """The correlation matrix of the parameters.

        Examples
        --------
        >>> from surpyval.multivariate import Gaussian
        >>> from surpyval import Weibull
        >>> margins = [Weibull.from_params([10, 2])] * 3
        >>> model = Gaussian.from_params(
        ...     [0.3], margins, structure="exchangeable"
        ... )
        >>> model.copula.correlation(0.3)
        array([[1. , 0.3, 0.3],
               [0.3, 1. , 0.3],
               [0.3, 0.3, 1. ]])
        """
        values = onp.asarray(params[: self.n_corr], dtype=float)
        R = onp.eye(self.n_axes)
        for k, (i, j) in enumerate(self.pairs):
            R[i, j] = R[j, i] = values[k if self.n_corr > 1 else 0]
        return R

    def _split(self, params: Any) -> tuple:
        """``(R, nu)``; ``nu`` is ``None`` for the Gaussian copula, and
        for the t copula where it is the Gaussian to the last digits
        (``_GAUSSIAN_NU``)."""
        params = onp.asarray(params, dtype=float)
        nu = float(params[-1]) if self.student else None
        if nu is not None and nu > _GAUSSIAN_NU:
            nu = None
        return self.correlation(*params), nu

    def _run_off(self, params: Any) -> npt.NDArray:
        out = super()._run_off(params)
        if self.student:
            out[-1] = float(params[-1]) > _NU_RUN_OFF
        return out

    def _at_edge(self, theta: npt.NDArray) -> bool:
        """Whether the correlation matrix of ``theta`` is at the edge of
        the positive-definite ones (its smallest eigenvalue below
        ``_EDGE_EIGENVALUE``), where the search stops (#1919): there a
        correlation's ``1 - rho`` holds only a few significant digits, so
        the likelihood, rising towards the singular matrix, cannot be
        resolved; the fit then reports no finite maximum
        (``_warn_if_no_maximum``)."""
        R = self.correlation(*onp.asarray(theta, dtype=float))
        if not onp.all(onp.isfinite(R)):
            return False
        return bool(onp.linalg.eigvalsh(R)[0] < _EDGE_EIGENVALUE)

    def _smallest_eigenvalue(self, theta: npt.NDArray) -> float:
        return float(onp.linalg.eigvalsh(self._split(theta)[0])[0])

    def _nearly_singular(self, theta: npt.NDArray) -> bool:
        return self._smallest_eigenvalue(theta) < _NEARLY_SINGULAR

    def _runs_to_singular(
        self, theta: npt.NDArray, margin_models: list, data: Any
    ) -> bool:
        """Whether a fit that reached ``theta`` ran to a singular
        correlation matrix: it is nearly one, and the search stopped at
        the edge or the likelihood has no maximum in the correlations
        there."""
        smallest = self._smallest_eigenvalue(theta)
        if smallest >= _NEARLY_SINGULAR:
            return False
        if smallest < _EDGE_EIGENVALUE:
            return True
        dims = [
            self._prepare_dim(margin_models[d], *data.dimension(d))
            for d in range(data.D)
        ]
        return not self._has_maximum(theta, dims, data.n, self.n_corr)

    def _has_maximum(
        self, theta: npt.NDArray, dims: list, weights: Any, entries: int
    ) -> bool:
        """Whether the likelihood has a maximum at ``theta`` in the first
        ``entries`` coordinates of the search, the others held.

        For a nearly singular correlation matrix, where the check of every
        fit (``verified_maximum``) cannot tell: its steps, a fixed part of
        each parameter, change the likelihood by less than its rounding.
        The steps here are a tenth (``_MAXIMUM_STEP``) of the change in a
        coordinate that lowers the log-likelihood by one half, so above
        the rounding, and short enough that the likelihood is quadratic
        over them. A
        likelihood that keeps rising towards a singular matrix has no such
        step; one with a maximum has a positive-definite Hessian, and its
        quadratic approximation's maximum is at most ``_SHORT_OF_MAXIMUM``
        above the point (#1931)."""
        to_unbounded, to_bounded = self._bounds_transforms()
        with onp.errstate(all="ignore"):
            phi = onp.asarray(to_unbounded(theta), dtype=float)
        if not onp.all(onp.isfinite(phi)):
            return False

        def f(step: npt.NDArray) -> float:
            at = phi.copy()
            at[:entries] += step
            return self.neg_ll(to_bounded(at), dims, weights)

        centre = onp.zeros(entries)
        with onp.errstate(all="ignore"):
            # (the change at which 100 f rises by one half: a tenth of f's)
            steps = curvature_scales(lambda e: f(e) / _MAXIMUM_STEP**2, centre)
            if not onp.all(onp.isfinite(steps)):
                return False
            H = numerical_hessian(f, centre, steps) * onp.outer(steps, steps)
            g = onp.array(
                [0.5 * (f(e) - f(-e)) for e in onp.diag(steps)], dtype=float
            )
            if not (onp.all(onp.isfinite(H)) and onp.all(onp.isfinite(g))):
                return False
            if onp.linalg.eigvalsh(H)[0] <= 0:
                return False
            short = 0.5 * g @ onp.linalg.solve(H, g)
        return bool(short <= _SHORT_OF_MAXIMUM)

    def _search_theta(
        self,
        margin_models: list,
        data: Any,
        init: npt.NDArray | None = None,
    ) -> tuple[npt.NDArray, bool]:
        """:meth:`Copula._search_theta`, with an answer it could not verify
        near a singular correlation matrix checked again
        (:meth:`_has_maximum`) and, where that is not a maximum, searched
        on from there. Nelder-Mead's simplex can flatten on its way to a
        nearly singular matrix and end, by its tolerances, far below the
        maximum (hundreds of log-likelihood units); a new simplex goes on
        (#1931)."""
        theta, verified = super()._search_theta(margin_models, data, init)
        dims: list = []
        for _ in range(_SEARCHES):
            if verified or not onp.all(onp.isfinite(theta)):
                break
            smallest = self._smallest_eigenvalue(theta)
            if not _EDGE_EIGENVALUE <= smallest < _MIN_EIGENVALUE:
                break
            dims = dims or [
                self._prepare_dim(margin_models[d], *data.dimension(d))
                for d in range(data.D)
            ]
            verified = self._has_maximum(theta, dims, data.n, len(theta))
            if verified:
                break
            further, ok = super()._search_theta(margin_models, data, theta)
            gain = self.neg_ll(theta, dims, data.n) - self.neg_ll(
                further, dims, data.n
            )
            if not gain > 0:
                break
            theta, verified = further, ok
            if gain < _SHORT_OF_MAXIMUM:
                break
        return theta, verified

    def _cholesky(self, params: Any) -> npt.NDArray | None:
        """The Cholesky factor of the correlation matrix, or ``None``
        where the parameters are not a copula's (a matrix that is not
        positive definite, or ``nu <= 0``)."""
        params = onp.asarray(params, dtype=float)
        if not onp.all(onp.isfinite(params)):
            return None
        if self.student and not params[-1] > 0:
            return None
        try:
            return onp.linalg.cholesky(self.correlation(*params))
        except onp.linalg.LinAlgError:
            return None

    def _check_params(self, params: npt.ArrayLike) -> npt.NDArray:
        params = self._flat(params)
        params = super()._check_params(params)
        if self._cholesky(params) is None:
            raise ValueError(
                f"{self.name} copula: the correlations "
                f"{params[: self.n_corr].tolist()} do not make a positive-"
                "definite correlation matrix (each pair's correlation is "
                "limited by the others'); give correlations that do."
            )
        return params

    def _check_init(self, init: npt.ArrayLike) -> npt.NDArray:
        init = super()._check_init(self._flat(init))
        if self._cholesky(init) is None:
            raise ValueError(
                f"init: the correlations {init[: self.n_corr].tolist()} do "
                "not make a positive-definite correlation matrix; give "
                "correlations that do."
            )
        return init

    def _flat(self, params: Any) -> Any:
        """``params`` with a correlation matrix written out as the
        pairs' correlations: a ``(D, D)`` matrix for the Gaussian copula,
        ``(matrix, nu)`` for the Student-t."""
        matrix, rest = params, []
        if (
            self.student
            and isinstance(params, (list, tuple))
            and len(params) == 2
            and onp.ndim(params[0]) == 2
        ):
            matrix, rest = params[0], [float(params[1])]
        if onp.ndim(matrix) != 2:
            return params
        matrix = onp.asarray(matrix, dtype=float)
        D = self.n_axes
        if (
            matrix.shape != (D, D)
            or not onp.allclose(matrix, matrix.T)
            or not onp.allclose(onp.diag(matrix), 1.0)
        ):
            raise ValueError(
                f"{self.name} copula: a correlation matrix must be "
                f"symmetric, {D} by {D}, with a diagonal of 1; got shape "
                f"{matrix.shape}."
            )
        values = [matrix[i, j] for i, j in self.pairs]
        if self.structure == "exchangeable":
            if not onp.allclose(values, values[0]):
                raise ValueError(
                    "An exchangeable copula has one correlation for "
                    "every pair; the matrix given has several. Use "
                    "structure='unstructured'."
                )
            values = values[:1]
        return onp.asarray(values + rest, dtype=float)

    def _bounds_transforms(self) -> tuple:
        D, n_corr, student = self.n_axes, self.n_corr, self.student
        low = -1.0 / (D - 1)
        rows = [(i, j) for i in range(1, D) for j in range(i)]

        def to_unbounded(params: npt.NDArray) -> npt.NDArray:
            params = onp.asarray(params, dtype=float)
            if self.structure == "exchangeable":
                rho = params[0]
                phi = [onp.log(rho - low) - onp.log1p(-rho)]
            else:
                L = self._cholesky(params)
                if L is None:
                    return onp.full(params.shape, onp.nan)
                phi = []
                for i in range(1, D):
                    rest = 1.0
                    for j in range(i):
                        z = L[i, j] / onp.sqrt(rest)
                        phi.append(onp.arctanh(z))
                        rest = rest * (1.0 - z) * (1.0 + z)
            if student:
                phi.append(onp.log(params[-1]))
            return onp.asarray(phi, dtype=float)

        def to_bounded(phi: npt.NDArray) -> npt.NDArray:
            phi = onp.asarray(phi, dtype=float)
            if self.structure == "exchangeable":
                rho = low + (1.0 - low) / (1.0 + onp.exp(-phi[0]))
                out = [rho]
            else:
                z = onp.tanh(phi[:n_corr])
                L = onp.zeros((D, D))
                L[0, 0] = 1.0
                rest = onp.ones(D)
                for k, (i, j) in enumerate(rows):
                    L[i, j] = z[k] * onp.sqrt(rest[i])
                    rest[i] = rest[i] * (1.0 - z[k]) * (1.0 + z[k])
                for i in range(1, D):
                    L[i, i] = onp.sqrt(rest[i])
                R = L @ L.T
                out = [R[i, j] for i, j in self.pairs]
            if student:
                out.append(onp.exp(phi[-1]))
            return onp.asarray(out, dtype=float)

        return to_unbounded, to_bounded

    def _just_inside(self, theta: npt.NDArray) -> npt.NDArray:
        """``theta`` with its correlation matrix shrunk towards the
        identity until it is well inside the positive-definite ones."""
        out = onp.array(theta, dtype=float)
        R = self.correlation(*out)
        off = R - onp.eye(self.n_axes)
        for _ in range(60):
            if onp.linalg.eigvalsh(onp.eye(self.n_axes) + off)[0] > (
                _MIN_EIGENVALUE
            ):
                break
            off = 0.9 * off
        R = onp.eye(self.n_axes) + off
        values = [R[i, j] for i, j in self.pairs]
        out[: self.n_corr] = (
            values if self.n_corr > 1 else float(onp.mean(values))
        )
        if self.n_corr == 1:
            low = self.bounds[0][0]
            out[0] = onp.clip(out[0], 0.98 * low, 0.98)
        return out

    def _init_theta(self, dims: list) -> npt.NDArray:
        taus = [self._emp_tau([dims[i], dims[j]]) for i, j in self.pairs]
        rhos = onp.clip(onp.sin(onp.pi / 2.0 * onp.asarray(taus)), -0.98, 0.98)
        if self.n_corr == 1:
            start = [float(onp.mean(rhos))]
        else:
            start = list(rhos)
        if self.student:
            start.append(4.0)
        theta = self._just_inside(onp.asarray(start, dtype=float))
        if self.student:
            weights = onp.ones(len(dims[0]["c"]))
            grid = StudentTCopula._NU_GRID
            nll = []
            for nu in grid:
                theta[-1] = nu
                nll.append(self.neg_ll(theta, dims, weights))
            theta[-1] = grid[int(onp.nanargmin(nll))]
        return theta

    # -- the likelihood ----------------------------------------------------
    def _z(self, u: Any, nu: float | None) -> Any:
        """The normal (or t) quantiles of the probabilities ``u``."""
        if nu is None:
            return ndtri(u)
        z = onp.asarray(StudentT._quantile(nu, u, 1.0 - u))
        past = onp.isfinite(z) & (onp.abs(z) > _STDTRIT_MOST)
        if past.any():
            from ._scores import _t_scores

            sign, size = _t_scores(_scores_of(onp.asarray(u)[past]), nu)
            z[past] = sign * onp.exp(onp.minimum(size, 700.0))
        return z

    def _log_density(self, z: Any, R: Any, nu: float | None) -> Any:
        """The log copula density of the quantiles ``z`` (one row per
        point) for the correlation matrix ``R``."""
        p = z.shape[1]
        if p < 2:
            return onp.zeros(z.shape[0])
        _, logdet = onp.linalg.slogdet(R)
        q = onp.einsum("ij,ij->i", z @ onp.linalg.inv(R), z)
        if nu is None:
            return -0.5 * logdet - 0.5 * (q - onp.sum(z * z, axis=1))
        constant = onp.log(poch(nu / 2.0, p / 2.0)) - p * onp.log(
            poch(nu / 2.0, 0.5)
        )
        return (
            constant
            - 0.5 * logdet
            - (nu + p) / 2.0 * onp.log1p(q / nu)
            + (nu + 1.0) / 2.0 * onp.sum(onp.log1p(z * z / nu), axis=1)
        )

    def _far_log_density(self, scores: Any, R: Any, nu: Any) -> Any:
        """:meth:`_log_density` at the normal ``scores`` for the t copula
        where a quantile's square overflows (a ``nu`` below about 0.07):
        from the quantiles' logs, each row over its largest."""
        from ._scores import _t_scores

        p = scores.shape[1]
        if p < 2:
            return onp.zeros(scores.shape[0])
        sign, size = _t_scores(scores, nu)
        most = size.max(axis=1)
        with onp.errstate(under="ignore", divide="ignore"):
            z = sign * onp.exp(size - most[:, None])
            q = onp.einsum("ij,ij->i", z @ onp.linalg.inv(R), z)
            joint = onp.logaddexp(0.0, 2.0 * most + onp.log(q / nu))
            each = onp.logaddexp(0.0, 2.0 * size - onp.log(nu))
        return (
            onp.log(poch(nu / 2.0, p / 2.0))
            - p * onp.log(poch(nu / 2.0, 0.5))
            - 0.5 * onp.linalg.slogdet(R)[1]
            - (nu + p) / 2.0 * joint
            + (nu + 1.0) / 2.0 * onp.sum(each, axis=1)
        )

    def _conditional(
        self, z: Any, R: Any, nu: float | None, O: Any, C: Any
    ) -> tuple:
        """The coordinates ``C`` given the coordinates ``O`` at ``z``:
        ``(mean, scale, corr, nu)``, each row's conditional mean and
        scale per coordinate, the correlation matrix and the degrees of
        freedom."""
        m = z.shape[0]
        if len(O) == 0:
            return (
                onp.zeros((m, len(C))),
                onp.ones((m, len(C))),
                R[onp.ix_(C, C)],
                nu,
            )
        inv = onp.linalg.inv(R[onp.ix_(O, O)])
        B = R[onp.ix_(C, O)] @ inv
        S = R[onp.ix_(C, C)] - B @ R[onp.ix_(O, C)]
        sd = onp.sqrt(onp.diag(S))
        scale = onp.broadcast_to(sd, (m, len(C)))
        if nu is not None:
            q = onp.einsum("ij,ij->i", z @ inv, z)
            scale = scale * onp.sqrt((nu + q) / (nu + len(O)))[:, None]
            nu = nu + len(O)
        return z @ B.T, scale, S / onp.outer(sd, sd), nu

    def _far_log_mass(
        self, z: Any, lo: Any, hi: Any, R: Any, nu: Any, O: Any, C: Any
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The log probability that the coordinates ``C`` lie between the
        normal scores ``lo`` and ``hi`` given the coordinates ``O`` at the
        scores ``z``, for the t copula where a quantile's square
        overflows: the limits less :meth:`_conditional`'s mean, over its
        scale, from the quantiles' logs. The limits are ratios, so each
        row's quantiles are taken over its largest observed one (or
        ``sqrt(nu)``, if larger): the scale is then near 1. With it, whether
        it is not known (:func:`_log_mass_of_far`)."""
        from ._scores import _t_scores

        most: Any = 0.0
        mean: Any = 0.0
        scale: Any = 1.0
        S = R[onp.ix_(C, C)]
        if len(O):
            sign, size = _t_scores(z, nu)
            most = onp.maximum(size.max(axis=1), 0.5 * onp.log(nu))[:, None]
            inv = onp.linalg.inv(R[onp.ix_(O, O)])
            B = R[onp.ix_(C, O)] @ inv
            S = S - B @ R[onp.ix_(O, C)]
            with onp.errstate(under="ignore"):
                z = sign * onp.exp(size - most)
                q = onp.einsum("ij,ij->i", z @ inv, z)[:, None]
                own = nu * onp.exp(-2.0 * most)
            mean = z @ B.T
            scale = onp.sqrt(onp.diag(S) * (own + q) / (nu + len(O)))
        sd = onp.sqrt(onp.diag(S))
        signs, logs, raw = [], [], []
        for end, none in ((lo, -onp.inf), (hi, onp.inf)):
            out = end == none
            sign, size = _t_scores(onp.where(out, 0.0, end), nu)
            size = size - most
            raw.append((sign, size, out))
            with onp.errstate(under="ignore", divide="ignore"):
                near = sign * onp.exp(onp.minimum(size, 700.0)) - mean
                past = size > 700.0
                sign = onp.where(past, sign, onp.sign(near))
                size = onp.where(past, size, onp.log(onp.abs(near)))
            signs.append(onp.where(out, onp.sign(none), sign))
            logs.append(onp.where(out, onp.inf, size - onp.log(scale)))
        # An interval that has lost its digits by now: its ends' logs next to
        # each other, or its width next to nothing beside what was taken from
        # both ends
        (s0, l0, n0), (s1, l1, n1) = raw
        with onp.errstate(all="ignore"):
            same = ~n0 & ~n1 & (s0 == s1)
            apart = onp.abs(l1 - l0)
            wide = onp.exp(onp.maximum(l0, l1)) * -onp.expm1(-apart)
            beside = onp.maximum(
                scale, onp.maximum(onp.abs(mean), onp.exp(onp.minimum(l0, l1)))
            )
            thin = same & ((apart < 1e-6) | (wide < 1e-9 * beside))
        mass, lost = _log_mass_of_far(
            signs, logs, S / onp.outer(sd, sd), nu + len(O)
        )
        return mass, lost | thin.any(axis=1)

    def _rows_loglik(self, params: Any, dims: list, known: Any = None) -> Any:
        """Each row's log-likelihood; ``known`` (a mask) is made False for a
        row whose own is not known."""
        if any("place" in d for d in dims):
            return self._past_the_ends(params, dims, known)
        return loglik(self, params, dims, known)

    def _in_logs(
        self, params: Any, ends: dict, windowed: bool
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The log of the copula's factor of each row, over its window's where
        ``windowed``, from the margins' scores and log chances
        (``_rows_in_logs``), and whether it is known."""
        R, nu = self._split(params)

        def given(z: Any, low: Any, high: Any, O: Any, C: Any) -> tuple:
            among = R[onp.ix_(O, O)]
            if nu is not None:
                out = self._far_log_density(z, among, nu)
                if not C.size:
                    return out, onp.isfinite(out)
                mass, lost = self._far_log_mass(z, low, high, R, nu, O, C)
                return out + mass, ~lost & onp.isfinite(out)
            out = self._log_density(z, among, None)
            if C.size:
                mean, scale, corr, _ = self._conditional(z, R, None, O, C)
                low, high = (low - mean) / scale, (high - mean) / scale
                out = out + log_normal_rectangle(low, high, corr)
            return out, onp.isfinite(out)

        seen, z = ends["seen"], ends["z"]
        sides = ends["low"], ends["high"], ends["chance"]
        out, sure = log_factor(given, seen, z, *sides)
        if windowed:
            none = onp.zeros(seen.shape, dtype=bool)
            window, whole = log_factor(given, none, z, *ends["window"])
            out, sure = out - window, sure & whole
        return out, sure

    def _by_probabilities(
        self, params: Any, dims: list, known: Any = None
    ) -> Any:
        """:meth:`_rows_loglik` from the margins' probabilities."""
        R, nu = self._split(params)
        codes = onp.column_stack([d["c"] for d in dims])
        U = onp.column_stack([d["u"] for d in dims])
        lower = onp.column_stack([d["ulo"] for d in dims])
        upper = onp.column_stack([d["uhi"] for d in dims])
        logf = onp.column_stack([d["logf"] for d in dims])
        observed = codes == 0
        ll = onp.zeros(codes.shape[0])
        patterns, which = onp.unique(observed, axis=0, return_inverse=True)
        which = onp.ravel(which)
        for p, pattern in enumerate(patterns):
            rows = onp.flatnonzero(which == p)
            O, C = onp.flatnonzero(pattern), onp.flatnonzero(~pattern)
            if C.size > _most_censored(self):
                raise ValueError(_too_censored(self, rows.size, C.size))
            z = self._z(U[onp.ix_(rows, O)], nu)
            far = onp.abs(z).max(axis=1, initial=0.0) > _FAR_T
            seen_far = far
            if C.size:
                c = codes[onp.ix_(rows, C)]
                u = U[onp.ix_(rows, C)]
                lo_u = onp.where(c == 2, lower[onp.ix_(rows, C)], u)
                hi_u = onp.where(c == 2, upper[onp.ix_(rows, C)], u)
                lo = onp.where(c == -1, -onp.inf, self._z(lo_u, nu))
                hi = onp.where(c == 1, onp.inf, self._z(hi_u, nu))
                for end in (lo, hi):
                    past = onp.isfinite(end) & (onp.abs(end) > _FAR_T)
                    far = far | past.any(axis=1)
            if seen_far.any():
                z = onp.where(seen_far[:, None], 0.0, z)
            out = self._log_density(z, R[onp.ix_(O, O)], nu)
            if far.any():
                # (a t quantile whose square overflows: in logs)
                out[far] = self._far_log_density(
                    _scores_of(U[onp.ix_(rows[far], O)]),
                    R[onp.ix_(O, O)],
                    nu,
                )
            out = out + onp.sum(logf[onp.ix_(rows, O)], axis=1)
            if C.size:
                mean, scale, corr, df = self._conditional(z, R, nu, O, C)
                with onp.errstate(invalid="ignore"):
                    width = (hi - lo) / scale
                    # (the scale beside a far observed series is past any
                    # number; beside a far end of a censored one it is not)
                    width = onp.where(
                        seen_far[:, None] & (onp.abs(hi - lo) < 1e100),
                        0.0,
                        width,
                    )
                ends = lo, hi
                lo, hi = (lo - mean) / scale, (hi - mean) / scale
                if nu is not None and O.size:
                    narrow = (c == 2) & onp.isfinite(width)
                    narrow &= width < _NARROW * onp.maximum(1.0, onp.abs(lo))
                    narrow &= ends[1] > ends[0]
                    thin = narrow.any(axis=1)
                else:
                    thin = onp.zeros(rows.size, dtype=bool)
                if nu is not None:
                    # (the origin's distance outside the rectangle)
                    away = onp.maximum(lo, -hi).max(axis=1)
                    far = far | (away > _FAR_AWAY)
                    # (worked out in logs below)
                    lo[far], hi[far] = -onp.inf, onp.inf
                chance = rectangle(lo, hi, corr, df)
                mass = onp.log(onp.clip(chance, _LOG_FLOOR, None))
                lost = ~(chance > _LOG_FLOOR) & ~far
                if lost.any() and nu is None and C.size == 1:
                    # (one censored series given the others: in logs)
                    logs = _log_diff_ndtr(lo[lost, 0], hi[lost, 0])
                    mass[lost] = onp.where(
                        onp.isfinite(logs), logs, mass[lost]
                    )
                    lost[lost] = ~onp.isfinite(logs)
                if far.any():
                    mass[far], lost[far] = self._far_log_mass(
                        _scores_of(U[onp.ix_(rows[far], O)]),
                        _scores_of(onp.where(c == -1, 0.0, lo_u)[far]),
                        _scores_of(onp.where(c == 1, 1.0, hi_u)[far]),
                        R,
                        nu,
                        O,
                        C,
                    )
                out = out + mass
                if thin.any():
                    out[thin], lost[thin] = self._thin_intervals_loglik(
                        params,
                        [{**d, "has_trunc": False} for d in dims],
                        rows[thin],
                        C,
                        narrow[thin],
                        ends[0][thin],
                        ends[1][thin],
                    )
                if known is not None:
                    known[rows[lost]] = False
            ll[rows] = out
        if any(d["has_trunc"] for d in dims):
            ll = ll - self._truncation_logmass(R, nu, dims, known)
        return ll

    def _thin_intervals_loglik(
        self,
        params: Any,
        dims: list,
        rows: Any,
        C: Any,
        narrow: Any,
        lo: Any,
        hi: Any,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The log-likelihood of each of ``rows``, and whether it is not
        known. Their series ``C[k]``, where
        ``narrow``, are censored to an interval from ``lo`` to ``hi`` (t
        quantiles) that is next to nothing beside their scale given the
        observed series, as beside a value far in a t's tail. The ends'
        difference is lost there once the conditional mean is taken from
        both. The density is level across the interval, so it is the
        density at the middle times the width."""
        _, nu = self._split(params)
        taken = [
            {
                k: v[rows] if isinstance(v, onp.ndarray) else v
                for k, v in d.items()
            }
            for d in dims
        ]
        for k, axis in enumerate(C):
            at = narrow[:, k]
            if not at.any():
                continue
            a, b = lo[at, k], hi[at, k]
            middle = a + 0.5 * (b - a)
            d = taken[axis]
            for name in ("c", "u", "logf"):
                d[name] = d[name].copy()
            d["c"][at] = 0
            d["u"][at] = stdtr(nu, middle)
            # (the density of the series itself, which the copula's is over)
            d["logf"][at] = (
                onp.log(b - a)
                - onp.log(poch(nu / 2.0, 0.5) ** -1 * onp.sqrt(nu * onp.pi))
                - (nu + 1.0) / 2.0 * onp.log1p(middle * (middle / nu))
            )
        known = onp.ones(len(rows), dtype=bool)
        return self._by_probabilities(params, taken, known), ~known

    def _truncation_logmass(
        self, R: Any, nu: float | None, dims: list, known: Any = None
    ) -> Any:
        """Each row's log copula mass over its truncation window: the
        probability that the series truncated in the row lie in their
        windows (the others are free, so their coordinates integrate
        out and the window is a rectangle of the truncated ones, with
        their correlations)."""
        ul = onp.column_stack([d["ul"] for d in dims])
        ur = onp.column_stack([d["ur"] for d in dims])
        cut = (ul > 0.0) | (ur < 1.0)
        out = onp.zeros(ul.shape[0])
        patterns, which = onp.unique(cut, axis=0, return_inverse=True)
        which = onp.ravel(which)
        for p, pattern in enumerate(patterns):
            T = onp.flatnonzero(pattern)
            if not T.size:
                continue
            if T.size > _most_censored(self):
                raise ValueError(_too_truncated(self, T.size))
            rows = onp.flatnonzero(which == p)
            a, b = ul[onp.ix_(rows, T)], ur[onp.ix_(rows, T)]
            with onp.errstate(divide="ignore"):
                lo = onp.where(
                    a > 0.0, self._z(onp.clip(a, _U_CLIP, 1.0), nu), -onp.inf
                )
                hi = onp.where(
                    b < 1.0,
                    self._z(onp.clip(b, 0.0, 1 - _U_CLIP), nu),
                    onp.inf,
                )
            mass = rectangle(lo, hi, R[onp.ix_(T, T)], nu)
            out[rows] = onp.log(onp.clip(mass, _LOG_FLOOR, None))
            lost = ~(mass > _LOG_FLOOR)
            far = onp.zeros(rows.size, dtype=bool)
            if nu is not None:
                for end in (lo, hi):
                    past = onp.isfinite(end) & (onp.abs(end) > _FAR_T)
                    far |= past.any(axis=1)
            if far.any():
                with onp.errstate(all="ignore"):
                    out[rows[far]], lost[far] = self._far_log_mass(
                        onp.zeros((int(far.sum()), 0)),
                        _scores_of(a[far]),
                        _scores_of(b[far]),
                        R,
                        nu,
                        onp.arange(0),
                        T,
                    )
            if known is not None:
                known[rows[lost]] = False
        return out

    def neg_ll(self, params: Any, dims: list, weights: npt.NDArray) -> float:
        """The negative log-likelihood; ``inf`` where the parameters are
        not a copula's (the correlation matrix is not positive
        definite)."""
        if self._cholesky(params) is None:
            return onp.inf
        try:
            ll = self._rows_loglik(params, dims)
        except onp.linalg.LinAlgError:
            # Far out the matrix rounds to a singular one. The Cholesky
            # factor can still exist there, its last pivot rounding, where
            # the inverse (or that of the observed series' part) does not.
            return onp.inf
        return -float(onp.sum(weights * ll))

    # -- the copula's functions --------------------------------------------
    def _quantiles(self, U: Any, nu: float | None) -> Any:
        U = onp.clip(onp.asarray(U, dtype=float), _U_CLIP, 1 - _U_CLIP)
        return self._z(U, nu)

    def _by_scores(self, U: Any, z: Any, nu: Any, f: Any, far: Any) -> Any:
        """``f(z)`` of the rows of quantiles ``z``, and ``far`` of their
        normal scores where a quantile's square is out of the range of a
        float (``nan`` for a row with a missing value)."""
        out = onp.full(z.shape[0], onp.nan)
        whole = ~onp.isnan(z).any(axis=1)
        past = whole & (onp.abs(z).max(axis=1, initial=0.0) > _FAR_T)
        past = past & (nu is not None)
        near = whole & ~past
        if near.any():
            out[near] = f(z[near])
        if past.any():
            U = onp.asarray(U, dtype=float)[past]
            with onp.errstate(all="ignore"):
                out[past] = far(_scores_of(U.clip(_U_CLIP, 1 - _U_CLIP)))
        return out

    def _orthant(self, U: Any, params: Any, below: bool) -> npt.NDArray:
        """The chance that every series is ``below`` (or above) its column of
        ``U``, for each row."""
        R, nu = self._split(params)
        none, every = onp.arange(0), onp.arange(self.n_axes)

        def ends(z: Any) -> tuple[Any, Any]:
            out = onp.full(z.shape, -onp.inf if below else onp.inf)
            return (out, z) if below else (z, out)

        def near(z: Any) -> Any:
            low, high = ends(z)
            return rectangle(low, high, R, nu)

        def far(z: Any) -> Any:
            low, high = ends(z)
            mass, lost = self._far_log_mass(z, low, high, R, nu, none, every)
            return onp.where(lost, 0.0, onp.exp(mass))

        return self._by_scores(U, self._quantiles(U, nu), nu, near, far)

    def cdf(self, U: Any, *params: Any) -> Any:
        """The copula at the points ``U`` (one row per point, a column
        per series)."""
        return self._orthant(U, params, True)

    def _survival(self, U: Any, *params: Any) -> Any:
        """:math:`P(U_1 > u_1, \\dots, U_D > u_D)`."""
        return self._orthant(U, params, False)

    def pdf(self, U: Any, *params: Any) -> Any:
        """The copula's density at the points ``U``."""
        R, nu = self._split(params)
        return onp.exp(
            self._by_scores(
                U,
                self._quantiles(U, nu),
                nu,
                lambda z: self._log_density(z, R, nu),
                lambda z: self._far_log_density(z, R, nu),
            )
        )

    def conditional_cdf(
        self, U: Any, of: int, given: Any, params: Any
    ) -> npt.NDArray:
        """:math:`P(U_{of} \\le u_{of} \\mid U_j = u_j, j \\in given)`."""
        R, nu = self._split(params)
        z = self._quantiles(U, nu)
        O, C = onp.asarray(list(given), dtype=int), onp.asarray([of])

        def near(z: Any) -> Any:
            mean, scale, _, df = self._conditional(z[:, O], R, nu, O, C)
            t = (z[:, of] - mean[:, 0]) / scale[:, 0]
            return ndtr(t) if df is None else stdtr(df, t)

        def far(z: Any) -> Any:
            low = onp.full((z.shape[0], 1), -onp.inf)
            mass, lost = self._far_log_mass(z[:, O], low, z[:, C], R, nu, O, C)
            return onp.where(lost, 0.0, onp.exp(mass))

        return self._by_scores(U, z, nu, near, far)

    def sample(
        self, size: int, params: Any, random_state: Any = None
    ) -> npt.NDArray:
        """``size`` draws from the copula: one row per draw."""
        R, nu = self._split(params)
        rng = as_generator(random_state)
        z = rng.standard_normal((size, self.n_axes)) @ onp.linalg.cholesky(R).T
        if nu is None:
            u = ndtr(z)
        else:
            w = rng.chisquare(nu, size=size) / nu
            t = z / onp.sqrt(w)[:, None]
            u = onp.where(t <= 0, stdtr(nu, t), 1.0 - stdtr(nu, -t))
        return onp.clip(u, _U_CLIP, 1 - _U_CLIP)

    # -- dependence measures (a matrix: an entry per pair) -------------------
    def _pairwise(self, value: Any, params: Any) -> npt.NDArray:
        R, nu = self._split(params)
        out = onp.eye(self.n_axes)
        for i, j in self.pairs:
            out[i, j] = out[j, i] = value(R[i, j], nu)
        return out

    def kendall_tau(self, *params: float) -> Any:
        """Kendall's tau of each pair of series, a matrix:
        :math:`\\frac{2}{\\pi}\\arcsin\\rho_{ij}`."""
        return self._pairwise(
            lambda r, nu: 2.0 / onp.pi * onp.arcsin(r), params
        )

    def spearman_rho(self, *params: float) -> Any:
        """Spearman's rho of each pair of series, a matrix (the
        bivariate copula's of each pair)."""

        def one(r: float, nu: float | None) -> float:
            if nu is None:
                return float(6.0 / onp.pi * onp.arcsin(r / 2.0))
            return float(StudentT.spearman_rho(r, nu))

        return self._pairwise(one, params)

    def tail_dependence(self, *params: float) -> tuple:
        """``(lambda_L, lambda_U)``, each a matrix with a coefficient per
        pair of series (zeros for the Gaussian copula; the diagonal is
        1)."""

        def one(r: float, nu: float | None) -> float:
            return 0.0 if nu is None else StudentT.tail_dependence(r, nu)[0]

        lam = self._pairwise(one, params)
        return lam, lam.copy()

    # -- fitting -------------------------------------------------------------
    @takes_unit
    def fit(
        self,
        x: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        margins: Any = None,
        how: str = "IFM",
        xl: npt.ArrayLike | None = None,
        xr: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        rotation: int = 0,
    ) -> Any:
        """Fit the copula and its margins; see ``Gaussian.fit`` and
        ``StudentT.fit``, which call it for data with more than two
        axes.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import Gaussian
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> truth = Gaussian.from_params([0.5, 0.2, 0.4], margins)
        >>> X = truth.random(300, random_state=0)
        >>> model = truth.copula.fit(X, margins=[Weibull] * 3)
        >>> model.params.round(2)
        array([0.52, 0.18, 0.39])
        """
        from surpyval.multivariate.parametric.data import (
            MultivariateSurpyvalData,
        )

        if rotation:
            raise ValueError(
                f"The {self.name} copula is not rotated (it is radially "
                "symmetric): leave out rotation."
            )
        data: Any = x
        if not isinstance(x, MultivariateSurpyvalData):
            data = MultivariateSurpyvalData(x, c=c, n=n, t=t, xl=xl, xr=xr)
            c = n = t = xl = xr = None
        _check_rows(self, data)
        return Copula.fit(
            self,
            data,
            c=c,
            n=n,
            t=t,
            margins=margins,
            how=how,
            xl=xl,
            xr=xr,
            init=init,
        )

    @takes_unit
    def from_params(self, params: Any, margins: Any, rotation: int = 0) -> Any:
        """The model of known parameters and margins; see
        ``Gaussian.from_params``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.multivariate import StudentT
        >>> margins = [
        ...     Weibull.from_params([10 * (d + 1), 2]) for d in range(3)
        ... ]
        >>> model = StudentT.from_params([0.5, 0.2, 0.4, 6.0], margins)
        >>> model.copula.from_params([0.1, 0.1, 0.1, 3.0], margins).params
        array([0.1, 0.1, 0.1, 3. ])
        """
        if rotation:
            raise ValueError(
                f"The {self.name} copula is not rotated (it is radially "
                "symmetric): leave out rotation."
            )
        params = self._check_params(params)
        margins = _check_margins(margins, self.n_axes, fitted_only=True)
        return self._model_cls()(self, params, margins, data=None, how="given")

    def _warn_if_perfectly_dependent(
        self,
        data: Any,
        theta: npt.NDArray,
        dims: list,
        margin_models: list,
        fitted: list,
        joint: bool,
    ) -> bool:
        """Warn when the likelihood grows without bound as the correlation of
        two of the series tends to +-1: as the bivariate families, for the
        rows that observe both. Two series in one order in those rows say
        nothing by themselves (#1931)."""
        from ._perfect import runs_off

        def off(sign: int, pair: tuple) -> bool:
            return runs_off(
                sign, self, dims, margin_models, fitted, joint, data, pair
            )

        if self.structure == "exchangeable":
            # (one correlation, which tends to 1 for every pair or none)
            found = [(p, 1) for p in self.pairs if off(1, p)]
            found = found if len(found) == len(self.pairs) else []
        else:
            found = [(p, s) for p in self.pairs for s in (1, -1) if off(s, p)]
        if not found:
            return False
        (i, j), sign = found[0]
        self._warn_of_a_perfect_pair(data, i, j, sign)
        return True

    def _perfect_pairs(self) -> list:
        if self.structure == "exchangeable":
            return super()._perfect_pairs()
        return [[(i, j, sign)] for i, j in self.pairs for sign in (1, -1)]

    def _warn_if_in_one_order(
        self,
        margin_models: list,
        data: Any,
        theta: npt.NDArray,
        fitted: list,
    ) -> None:
        """As the bivariate families, but for a fit that ran to a singular
        matrix, which has said so."""
        if not (
            self._nearly_singular(theta)
            and self._runs_to_singular(theta, margin_models, data)
        ):
            super()._warn_if_in_one_order(margin_models, data, theta, fitted)

    def _reported(self, theta: npt.NDArray, i: int, j: int) -> str:
        return f"correlation ({float(self.correlation(*theta)[i, j])!r})"

    def _warn_of_a_perfect_pair(
        self, data: Any, i: int, j: int, sign: int
    ) -> None:
        """Say that the likelihood runs off to a perfect dependence of the
        series ``i`` and ``j``: no correlation matrix with that pair's
        correlation short of +-1 has it."""
        rows = _perfect_dependence(_pair_view(data, i, j))[1]
        bound, word, relation = (
            ("1", "concordant", "increasing")
            if sign > 0
            else ("-1", "discordant", "decreasing")
        )
        warn_no_maximum(
            f"the {rows} row(s) observed in both series {i} and {j} are "
            f"perfectly {word} (Kendall's tau = {bound}), which the "
            f"{self.name} family reaches only as their correlation "
            f"tends to {bound}, and the likelihood keeps increasing "
            "towards it",
            "The reported correlations and the dependence measures "
            "derived from them are meaningless",
            f"if series {j} is an {relation} function of series {i}, "
            "model that relationship directly, and fit the copula to "
            "the other series",
        )

    def _proven(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> tuple[npt.NDArray, float | None]:
        """For the Gaussian copula and rows without truncation, observed in
        every series (``_proof.prove_correlation``) or all but a few of them
        (``_proof_gaussian.prove``)."""
        from . import _proof_gaussian
        from ._proof import prove_correlation

        if self.student or not onp.isfinite(theta).all():
            return theta, None
        dims = self._prepared(margin_models, data)
        if any(d["has_trunc"] for d in dims):
            return theta, None
        if (data.c != 0).any():
            return _proof_gaussian.prove(self, dims, data.n, theta)
        z = onp.column_stack([scores_of(d) for d in dims])
        exchangeable = self.structure == "exchangeable"
        R, gap = prove_correlation(
            z, data.n, self.correlation(*theta), exchangeable
        )
        if gap is None:
            return theta, None
        pairs = self.pairs[:1] if exchangeable else self.pairs
        return onp.array([R[i, j] for i, j in pairs]), gap

    def _warn_if_no_maximum(
        self, margin_models: list, data: Any, theta: npt.NDArray
    ) -> bool:
        """Warn when the correlation matrix ran to a singular one (it is
        nearly one, and the likelihood has no maximum in the correlations
        there), or (the Student-t copula) when the Gaussian copula, the
        limit as ``nu`` grows, is at least as likely as the fit
        reached."""
        if self._runs_to_singular(theta, margin_models, data):
            for i, j in self.pairs:
                sign = _perfect_dependence(_pair_view(data, i, j))[0]
                if sign:
                    self._warn_of_a_perfect_pair(data, i, j, sign)
                    return True
            smallest = self._smallest_eigenvalue(theta)
            reported = "correlations, nu" if self.student else "correlations"
            warn_no_maximum(
                "the correlation matrix runs to a singular one (its "
                f"smallest eigenvalue is {smallest:.3g}): the likelihood "
                "keeps increasing towards a combination of the series "
                "that is fixed by the others",
                f"The reported {reported} and the dependence measures "
                "derived from them are meaningless",
                "one series is (nearly) a function of the others: model "
                "that relationship directly, and fit the copula to the "
                "other series",
            )
            return True
        if not self.student:
            return False
        dims = [
            self._prepare_dim(margin_models[d], *data.dimension(d))
            for d in range(data.D)
        ]
        nll_t = self.neg_ll(theta, dims, data.n)
        gaussian = EllipticalCopulaND("Gaussian", self.n_axes, self.structure)
        start = gaussian._just_inside(onp.asarray(theta[:-1], dtype=float))
        rho = gaussian._fit_theta(margin_models, data, init=start)
        nll_gauss = gaussian.neg_ll(rho, dims, data.n)
        if not nll_gauss <= nll_t + 1e-4:
            return False
        warn_no_maximum(
            "nu grows without bound: the data show no more tail "
            "dependence than the Gaussian copula, the limit of the t "
            f"copula as nu grows (log-likelihood {-nll_gauss:.6g}, "
            f"against {-nll_t:.6g} for the t copula reached)",
            f"The reported nu = {theta[-1]:.4g} and the tail dependence "
            "derived from it are meaningless",
            "fit the Gaussian copula instead",
        )
        return True


#: An interval is next to nothing where it is this share of its scale (or of
#: its distance from the middle) given the observed series.
_NARROW = 1e-8

#: Where the origin is outside a rectangle by more than ``_AWAY``, the t
#: density over it is a power law of the distance to about 1e-10. From
#: ``_FAR_AWAY`` on, a rectangle's probability is taken by that law:
#: ``rectangle``'s sum loses the digits of one that holds the origin in
#: another series (all of them by 1e16).
_AWAY = 1e5
_FAR_AWAY = 1e7


def _scores_of(u: Any) -> npt.NDArray:
    """The normal scores of the probabilities ``u``: -inf at 0, inf at 1."""
    inside = (u > 0.0) & (u < 1.0)
    p = onp.where(inside, u, 0.5)
    ends = onp.where(u <= 0.0, -onp.inf, onp.inf)
    return onp.where(inside, _normal_score(p, 1.0 - p), ends)


def _log_mass_of_far(
    signs: list, logs: list, corr: Any, df: Any
) -> tuple[npt.NDArray, npt.NDArray]:
    """The log of the multivariate t's probability of each rectangle whose
    limits are ``signs * exp(logs)`` (the lower ones, then the upper, a
    row per rectangle; an infinite log is no limit), for limits too far
    out for their squares.

    Far from the origin the density is homogeneous: all the limits of a
    rectangle that leaves the origin out by a factor ``e^m`` too far are
    divided by it, which divides its probability by ``e^(m df)``. A limit
    still past ``_FAR_T`` then has the origin on its near side, and the
    rectangle is the one without that limit, less the part beyond it.

    With it, whether each is not known: nothing is left of it, or only the
    rounding of the parts that were taken from each other, and its log
    stands at a floor."""
    at = onp.arange(len(logs[0]))
    # (each rectangle: its row, what it counts for, and its log factor)
    parts = [(at, onp.ones(at.size), onp.zeros(at.size), *signs, *logs)]
    done = []
    while parts:
        row, count, factor, sl, sh, ll, lh = parts.pop()
        near = onp.where(sl > 0, ll, onp.where(sh < 0, lh, -onp.inf))
        m = onp.maximum(near.max(axis=1) - onp.log(_AWAY), 0.0)
        ll, lh = ll - m[:, None], lh - m[:, None]
        factor = factor - df * m
        far = onp.log(_FAR_T)
        past = onp.hstack(
            [
                (sl < 0) & onp.isfinite(ll) & (ll > far),
                (sh > 0) & onp.isfinite(lh) & (lh > far),
            ]
        )
        split = past.any(axis=1)
        done.append([v[~split] for v in (row, count, factor, sl, sh, ll, lh)])
        if not split.any():
            continue
        row, count, factor, sl, sh, ll, lh = (
            v[split] for v in (row, count, factor, sl, sh, ll, lh)
        )
        first = past[split].argmax(axis=1)
        i, D = onp.arange(row.size), sl.shape[1]
        k, upper = first % D, first >= D
        whole_l, whole_h = ll.copy(), lh.copy()
        whole_l[i[~upper], k[~upper]] = onp.inf
        whole_h[i[upper], k[upper]] = onp.inf
        parts.append((row, count, factor, sl, sh, whole_l, whole_h))
        # beyond an upper limit: from it to infinity; beyond a lower one:
        # from minus infinity to it
        size = onp.where(upper, lh[i, k], ll[i, k])
        sl, sh, ll, lh = sl.copy(), sh.copy(), ll.copy(), lh.copy()
        sl[i, k] = sh[i, k] = onp.where(upper, 1.0, -1.0)
        ll[i, k] = onp.where(upper, size, onp.inf)
        lh[i, k] = onp.where(upper, onp.inf, size)
        parts.append((row, -count, factor, sl, sh, ll, lh))
    row, count, factor, sl, sh, ll, lh = (
        onp.concatenate([d[v] for d in done]) for v in range(7)
    )
    with onp.errstate(under="ignore"):
        mass = rectangle(sl * onp.exp(ll), sh * onp.exp(lh), corr, df)
        most = onp.full(at.size, -onp.inf)
        onp.maximum.at(most, row, factor)
        total = onp.zeros(at.size)
        part = mass * onp.exp(factor - most[row])
        onp.add.at(total, row, count * part)
        size = onp.zeros(at.size)
        onp.add.at(size, row, part)
    lost = ~(total > onp.maximum(_LOG_FLOOR, 1e-12 * size))
    return most + onp.log(onp.clip(total, _LOG_FLOOR, None)), lost


def _most_censored(copula: Any) -> int:
    return MAX_AXES - copula.student


def _too_censored(copula: Any, rows: int, censored: int) -> str:
    most = _most_censored(copula)
    return (
        f"A {copula.name} copula of {copula.n_axes} series is fitted to "
        f"rows with up to {most} censored series; {rows} row(s) have "
        f"{censored}. Their likelihood is an integral over the censored "
        f"series that is not computed beyond {most}. Fit the copula to "
        f"{most} of the series at a time, or leave those rows out and "
        "say so with the result."
    )


def _too_truncated(copula: Any, series: int) -> str:
    most = _most_censored(copula)
    return (
        f"A {copula.name} copula's truncated likelihood divides each row "
        "by the copula's mass over the row's truncation window, which is "
        f"computed for up to {most} truncated series; a row has {series}. "
        f"Fit the copula to {most} of the series at a time."
    )


def _check_rows(copula: Any, data: Any) -> None:
    """Refuse what the fit of more than two series does not take: rows
    with more censored, or truncated, series than the rule computes."""
    truncated = onp.sum(onp.isfinite(data.t).any(axis=2), axis=1)
    if truncated.max(initial=0) > _most_censored(copula):
        raise ValueError(_too_truncated(copula, int(truncated.max())))
    censored = onp.sum(data.c != 0, axis=1)
    over = censored > _most_censored(copula)
    if over.any():
        raise ValueError(
            _too_censored(copula, int(over.sum()), int(censored.max()))
        )


def for_axes(name: str, axes: int, structure: str) -> EllipticalCopulaND:
    """The ``name`` (``"Gaussian"`` or ``"StudentT"``) copula of ``axes``
    series with the correlation ``structure``."""
    check_option("structure", structure, STRUCTURES)
    return EllipticalCopulaND(name, axes, structure)
