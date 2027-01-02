from __future__ import annotations

import copy
import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy.typing as npt
from scipy.optimize import OptimizeResult, minimize

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters import (
    EachParameter,
    bounds_convert,
    identity,
    verify_or_polish,
)
from surpyval.univariate.parametric.fitters.concave import (
    family_of,
    life_coordinates,
    life_terms,
)
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.univariate.parametric.fitters.gamma_proof import Lives
from surpyval.univariate.parametric.fitters.runaway import (
    search_derivatives,
)
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.utils.covariates import (
    coefficient_floor,
    coefficient_names,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    maximum_warnings_quiet,
    quiet_maximum_warnings,
    reached,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.weights import (
    SMALL_EFFECTIVE_SIZE,
    as_weighted,
    effective_sample_size,
    few_effective_said_later,
)

from .._aliasing import (
    Rows,
    aliased_columns,
    constant_columns,
    fit_columns,
    warn_aliased,
)
from .._fit_skeleton import (
    NO_WAY_DOWN,
    FixedWithAliased,
    HazardIdentitiesMixin,
    SearchVerdict,
    assemble_regression_model,
    canonical_order,
    check_baseline_support,
    check_fixed_and_init,
    covariate_center,
    drop_nonfinite_covariates,
    finish_by_slopes,
    finished,
    finite_start,
    free_baseline,
    free_coefficients,
    is_verified,
    judge_search,
    keep_information,
    make_objective,
    newton_finish,
    one_sided_positions,
    peaks_at,
    prove_verdict,
    require_finite_fit,
    say_and_keep_peaks,
    say_verdict,
    to_the_highest,
    uniform_draws,
    verdict_limits,
    with_the_answer,
)
from .._log_age import in_range
from .._no_maximum import (
    LIFE_MODELS_HERE,
    Answer,
    baseline_start,
    refusal_wanted,
    refuse_no_maximum_life,
)
from .._regression_fitter import RegressionFitter
from .._robust import note_source_rows
from ..parametric_regression_model import ParametricRegressionModel
from ..regression_data import truncation_window
from . import _linear_life
from .lifemodel import LifeModel


def _on_its_bounds(
    fitter: Any,
    data: Any,
    verdict: Any,
    search: tuple,
    params: npt.NDArray,
    bounds: Any,
    fixed: dict,
    phi_param_map: dict,
) -> list[str]:
    """The life model's parameters that a fit ended on a bound of
    (``phi_bounds``), as ``["b >= 0"]``, where that is the best of the values
    allowed: the likelihood is no lower on the bounds than at ``params``,
    falls as each parameter comes off its own, and has a zero gradient and
    curves down in all the others. Empty where it is not so, or for a fit
    that ``verdict`` finds at a maximum inside them.

    Searched as the log of its distance from the bound, such a parameter
    runs off to minus infinity, which read as an estimate that is infinite.
    ``search`` is the objective and the scales of the check
    (``is_verified``)."""
    if verdict.maximum in PASSED_CHECKS or verdict.baseline:
        return []
    fun, n_obs, floor, one_sided = search
    k_dist = len(fitter.param_map)
    names = sorted(phi_param_map, key=phi_param_map.__getitem__)
    said, held, numbers = [], [], []
    at = params.copy()
    inside = []
    for position, number in free_coefficients(fitter, fixed, phi_param_map):
        i = k_dist + number
        for side, bound, way in zip((">=", "<="), bounds[i], (1.0, -1.0)):
            if bound is None or not np.isfinite(bound):
                continue
            size = max(1.0, abs(bound))
            if abs(params[i] - bound) < 1e-6 * size:
                said.append(f"{names[number]} {side} {bound:g}")
                held.append(position)
                numbers.append(number)
                inside.append((i, way * 1e-4 * size))
                at[i] = bound
    if not said or not set(verdict.runaway) <= set(numbers):
        return []

    def neg_ll(p: npt.NDArray) -> float:
        with np.errstate(all="ignore"), ignoring_warnings():
            value = float(fitter.neg_ll(data, *p))
        return value if np.isfinite(value) else np.inf

    there = neg_ll(at)
    if not there <= neg_ll(params) + 1e-9 * max(1.0, abs(there)):
        return []
    for i, step in inside:
        off = at.copy()
        off[i] += step
        if neg_ll(off) <= there:
            return []
    x = verdict.res.x
    derivatives = verdict.derivatives or search_derivatives(fun, x)
    others = is_verified(x, derivatives, n_obs, tuple(held), floor, one_sided)
    return said if others else []


def _or_on_its_bounds(
    fitter: Any, data: Any, verdict: Any, *args: Any
) -> tuple[Any, bool]:
    """``verdict`` and False, or, for a fit that ended on bounds of its life
    model (:func:`_on_its_bounds`, whose arguments these are), a maximum
    there and True: the best of the values that the life model allows, with
    a warning."""
    on_bounds = _on_its_bounds(fitter, data, verdict, *args)
    if not on_bounds:
        return verdict, False
    _warn_on_its_bounds(on_bounds, fitter.life_model)
    at_a_bound = verdict._replace(maximum=reached(True), runaway=[], gap=None)
    return at_a_bound, True


def _warn_on_its_bounds(said: list[str], life_model: Any) -> None:
    """The warning of a fit that ended on bounds of its life model
    (:func:`_on_its_bounds`), which is one of the user's own: the bounds of
    the package's are where a life would be 0."""
    if maximum_warnings_quiet():
        return
    names = " and ".join(each.split(" ")[0] for each in said)
    one = len(said) == 1
    warnings.warn(
        "The accelerated life fit ends on {} you gave: {} (phi_bounds of the "
        "{} life model). The likelihood is higher outside {}, so {} {} the "
        "best of the values allowed and no estimate of {} own. The fit has "
        "no standard errors or Wald bounds: use method='lr', which gives the "
        "range that the data and the bound{} allow. Widen {} if a value "
        "outside can make sense; if none can, these data go against what the "
        "life model assumes.".format(
            "a bound" if one else "bounds",
            " and ".join(said),
            life_model.name,
            "it" if one else "them",
            names,
            "is" if one else "are",
            "its" if one else "their",
            "" if one else "s",
            "it" if one else "them",
        ),
        stacklevel=caller_stacklevel(),
    )


def _search(
    fun: Callable[[npt.NDArray], Any],
    x0: npt.NDArray,
    n_obs: float,
    floor: float | npt.ArrayLike = 1.0,
    one_sided: tuple[int, ...] = (),
) -> tuple[OptimizeResult, bool]:
    """Minimise ``fun`` from ``x0`` with Nelder-Mead then TNC, as the fit
    always searched, and whether the answer is verifiably a minimum (see
    ``verify_or_polish``, which polishes one that is not, each component
    in units of at least ``floor``).

    A verified answer is taken the rest of the way to the minimum by
    Newton's method (``newton_finish``, as the other parametric
    regressions are, #758; the parameters with one bound, ``one_sided``,
    on the log scale of their distance from it), all the way to the
    rounding of the log-likelihood (``fine=0``), not the other fits'
    1e-9 nats. The searches' tolerances stop them anywhere in a
    neighbourhood of the minimum that is wide along a flat direction (a
    constant factor ``c`` against the coefficients of stresses far from
    0), so the answer depended on the path: 1e-4 apart in the parameters
    for one fit with and without an aliased column, once ``c`` was
    searched on its log scale (#634); along such a ridge 1e-10 nats is
    1e-4 in the parameters. It is then held to the figure of the other
    regressions (``gain_tol``)."""
    res1 = minimize(fun, x0, method="Nelder-Mead", options={"maxiter": 1000})
    res2 = minimize(fun, res1.x, method="TNC")
    res, verified = verify_or_polish(
        fun, res2 if res2.success else res1, n_obs, floor=floor
    )
    if verified:
        with (
            np.errstate(all="ignore"),
            ignoring_warnings(message="Output seems independent"),
        ):
            derivatives = search_derivatives(fun, res.x)
        if derivatives is not None and np.all(np.isfinite(derivatives[0])):
            res, _, verified = finished(
                fun, res, derivatives, n_obs, (), floor, one_sided, fine=0.0
            )
        elif derivatives is not None:
            res, verified = _polish(fun, res, n_obs, floor, one_sided)
    return res, verified


#: The most Newton steps :func:`_polish` takes.
POLISH_STEPS = 20


def _polish(
    fun: Callable[[npt.NDArray], Any],
    res: OptimizeResult,
    n_obs: float,
    floor: float | npt.ArrayLike,
    one_sided: tuple[int, ...],
) -> tuple[OptimizeResult, bool]:
    """Newton's method on a verified answer ``res`` whose Hessian autograd
    gives as nan, so that :func:`newton_finish` could not take it on: the
    Hessian is then the central difference of the gradient (autograd's,
    finite there). A left truncation at the support's lower end (``tl``
    of 0 for a Weibull) is such a case: its ``log_sf(0)`` is 0 but its
    second derivatives are ``0 * log(0)**2``. TNC stopped there with a
    gradient of 2e-4 left, so fits that should reach one maximum (with
    unit weights and without) differed by 1e-5 in the parameters.

    Each step is kept only where it lowers ``fun`` (halved up to ten
    times), the steps stop when the gain Newton's method predicts is
    within the rounding of ``fun``, and the answer is kept only where it
    is still verified (``is_verified``, as for ``newton_finish``); so an
    answer already at the maximum is returned unchanged. With it, whether
    it is within ``gain_tol`` of the maximum, as ``finished`` says."""
    from autograd import grad as ag_grad

    from .._fit_skeleton import FINISH_FROM, gain_tol, is_verified, rounding_of

    gradient = ag_grad(fun)
    x = np.array(res.x, dtype=float)
    f = float(res.fun)
    steps = 0

    def verified(res: OptimizeResult, within: float) -> bool:
        x = np.asarray(res.x, dtype=float)
        at = (_difference_hessian(gradient, x), np.asarray(gradient(x)))
        return is_verified(x, at, n_obs, (), floor, one_sided, within)

    with (
        np.errstate(all="ignore"),
        ignoring_warnings(message="Output seems independent"),
    ):
        for _ in range(POLISH_STEPS):
            g = np.asarray(gradient(x), dtype=float)
            H = _difference_hessian(gradient, x)
            if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
                break
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            gain = -0.5 * float(g @ step)
            if not gain > rounding_of(f):
                break
            moved = None
            t = 1.0
            for _ in range(11):
                point = x + t * step
                f_point = float(fun(point))
                if np.all(np.isfinite(point)) and f_point < f:
                    moved = point, f_point
                    break
                t /= 2
            if moved is None:
                break
            x, f = moved
            steps += 1
        if steps:
            out = copy.copy(res)
            out.x, out.fun = x, f
            if verified(out, FINISH_FROM):
                res = out
        return res, verified(res, gain_tol(float(res.fun)))


def _difference_hessian(
    gradient: Callable[[npt.NDArray], Any], x: npt.NDArray
) -> npt.NDArray:
    """The Hessian at ``x`` as central differences of ``gradient``,
    symmetrised; a step of ``eps**(1/3)`` in each coordinate's scale."""
    k = x.size
    h = float(np.finfo(float).eps) ** (1.0 / 3.0) * np.maximum(1.0, abs(x))
    H = np.zeros((k, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = h[i]
        up = np.asarray(gradient(x + e), dtype=float)
        down = np.asarray(gradient(x - e), dtype=float)
        H[:, i] = (up - down) / (2.0 * h[i])
    return 0.5 * (H + H.T)


class _LevelFitUnusable(ValueError):
    """The distribution fitted at one stress level is no start."""


def _level_params(
    dist: Any, level_data: SurpyvalData, life_of: Callable[[Any], Any]
) -> npt.NDArray:
    """The parameters of ``dist`` fitted to the rows at one stress level,
    for the fit's default start, or an exception where that fit is no
    start (the caller then starts from the level's mean time).

    The fit is refused where it reaches no verified maximum, where numpy
    meets a floating-point error (an overflow, a division by zero, an
    invalid value) it would otherwise warn of, where its parameters are
    not finite or its life (``life_of`` its parameters) is infinite or 0,
    and where weights leave the level fewer effective units
    than :data:`~surpyval.utils.weights.SMALL_EFFECTIVE_SIZE`. These are
    the cases in which the fit used to warn, and every warning was turned
    into an error with ``warnings.filterwarnings("error")``. That filter
    is process-wide: while one thread fitted, a warning raised in any
    other thread became an exception there. Each check here is local to
    the fit: numpy's error state and the maximum warnings' switch are
    per thread (context variables), and the rest are read off the data
    and the model.
    """
    w = getattr(level_data, "w", None)
    if w is not None and (
        effective_sample_size(level_data.n, w) < SMALL_EFFECTIVE_SIZE
    ):
        raise _LevelFitUnusable("few effective units at the level")
    # numpy's settings with each "warn" made "raise"; "ignore" (an
    # underflow, by default) stays as it is.
    raising = {
        k: "raise" if v == "warn" else v for k, v in np.geterr().items()
    }
    with np.errstate(**raising), quiet_maximum_warnings(), by_a_search():
        model = dist._fit_from_surpyval_data(level_data)
    params = np.asarray(model.params, dtype=float)
    if getattr(model, "maximum", "verified") not in (
        *PASSED_CHECKS,
        "not applicable",
    ):
        raise _LevelFitUnusable(f"the level's fit is {model.maximum!r}")
    if not np.all(np.isfinite(params)):
        raise _LevelFitUnusable("the level's parameters are not finite")
    # The level's own law can be verified at a life past the largest double,
    # or below the smallest (a LogNormal's mu of 896, on lives seen only
    # between two ages): its parameters are finite, and no life model starts
    # from that life.
    with np.errstate(all="ignore"):
        life = life_of(params)
    if not np.isfinite(life) or life == 0:
        raise _LevelFitUnusable("the level's life overflows")
    return params


def _start_of_the_levels(
    fun: Callable[[npt.NDArray], float],
    transform: Callable[[npt.NDArray], npt.NDArray],
    not_fixed: Any,
    inits: "npt.NDArray | Callable[[], npt.NDArray]",
) -> npt.NDArray:
    """The first row of ``inits`` (an array, or a function that gives it), or
    the row that fits best where a search cannot begin at the first, in the
    numbers that the search runs on.

    The first has the mean of the shapes fitted at each stress level, and
    one level can carry that mean off: of a level with one failure at 1784.7
    and 19 units still running at 1785.7 the best Weibull has a shape of
    1819, and at the mean of that and three shapes near 2 the likelihood of
    the other levels is 0 in numbers. The shape of one of them, or of all
    the data together, then gives a start.
    """
    rows = inits() if callable(inits) else inits
    with np.errstate(all="ignore"):
        starts = [transform(row)[not_fixed] for row in rows]
        if len(starts) == 1 or fun(starts[0]) < NO_WAY_DOWN:
            return starts[0]
        heights = np.array([float(fun(start)) for start in starts])
    heights[np.isnan(heights)] = np.inf
    return starts[int(np.argmin(heights))]


class _LifeOfLogScale:
    """A life model's ``phi`` for the fit's objective, taking the
    parameters it searches on the log scale (``log_scale_parameters``) as
    their logs, the search's own values: the life is then one exponent of
    them (``LifeModel.log_life``), which neither underflows where ``c``
    alone would (1e-322, where the search could go no further and the fit
    could only say "unverified") nor overflows where ``e^(a / U)`` alone
    would (#634). A class, not a closure, so the model that keeps the
    objective pickles (#573)."""

    def __init__(self, life_model: LifeModel) -> None:
        self.life_model = life_model

    def __call__(self, Z: Any, *params: Any) -> Any:
        return np.exp(self.life_model.log_life(Z, *params))


def _coefficient_units(
    fitter: Any,
    fixed: dict,
    phi_param_map: dict,
    Z: npt.ArrayLike | None,
) -> npt.NDArray:
    """The search's ``floor``: each free life-model parameter that is a
    column's coefficient (``LifeModel.coefficient_columns``) in its
    covariate's units, as the other regressions search theirs (#577,
    #612); 1 for every other component."""
    columns = fitter.life_model.coefficient_columns()
    names = [
        *fitter.param_map,
        *sorted(phi_param_map, key=phi_param_map.__getitem__),
    ]
    free = [name for name in names if name not in fixed]
    coefs = [(k, columns[nm]) for k, nm in enumerate(free) if nm in columns]
    return coefficient_floor(len(free), coefs, Z)


class ParameterSubstitutionFitter(HazardIdentitiesMixin, RegressionFitter):
    """
    Accelerated life fitter: the life parameter of a distribution is
    replaced by a function of the stress, :math:`L(Z)`, given by a life
    model (``Power``, ``Eyring``, ...), while the other distribution
    parameters are shared by every stress level.

    Which parameter carries the life, and how, depends on the
    distribution: :math:`\\alpha = L(Z)` for Weibull, :math:`\\mu = L(Z)`
    for Normal, Gumbel and Logistic, :math:`\\mu = \\ln L(Z)` for LogNormal,
    and the rate is :math:`1 / L(Z)` for Exponential (``failure_rate``)
    and Gamma (``beta``). Create one with
    ``AcceleratedLife(distribution, life_model)`` rather than directly.
    """

    #: The ``repr`` (#614)
    fitter_kind = "accelerated life fitter"
    name_suffix = "AL"
    _baseline_functions = ("Hf", "hf", "sf", "ff", "df")

    def _repr_details(self) -> list[str]:
        return [*super()._repr_details(), self.life_model.name + " life model"]

    def __init__(
        self,
        kind: str,
        name: str,
        distribution: OptimisedFitMixin,
        life_model: LifeModel,
        life_parameter: str,
        baseline: list[str] | str | None = None,
        param_transform: Callable[[Boxable], Boxable] | None = None,
        inverse_param_transform: Callable[[Boxable], Boxable] | None = None,
        life_relation: str = "L(Z)",
    ) -> None:
        if baseline is None:
            baseline = []
        elif not isinstance(baseline, list):
            # Baseline used if using a function that deviates from some number,
            # e.g. np.exp(np.dot(Z, beta))
            baseline = [baseline]

        self.name = name
        self.kind = kind
        self._take_distribution(distribution)
        self.life_model = life_model
        self.phi = life_model.phi
        self.baseline = baseline
        self.life_parameter = life_parameter
        self.life_relation = life_relation
        self.fixed = {life_parameter: 1.0}

        self.param_transform: Callable[..., Any]
        self.inverse_param_transform: Callable[..., Any]
        if param_transform is None:
            # (Module-level, not lambdas, so a fitted model pickles, #573)
            self.param_transform = identity
            self.inverse_param_transform = identity
        else:
            # Supplied as a pair -- accelerated_life.py passes both or
            # neither -- so the inverse is not None here.
            assert inverse_param_transform is not None
            self.param_transform = param_transform
            self.inverse_param_transform = inverse_param_transform

    def _with_life_model(
        self, life_model: LifeModel
    ) -> ParameterSubstitutionFitter:
        """This fitter with ``life_model`` in place of its own (the
        resolved form of a life model with a parameter per stress
        column, see ``LifeModel.resolve``)."""
        out = copy.copy(self)
        out.life_model = life_model
        out.phi = life_model.phi
        return out

    def _stress_matrix(self, Z: Numeric) -> npt.NDArray:
        """``Z`` as a 2-D array with one row per stress vector.

        A scalar or 0-d stress is one stress (``AxisError`` from
        ``np.unique`` before); a 1-D array is one stress per entry for a
        single-stress life model (#261) but, for a two-stress model, a
        single row ``[T, V]`` of the right length -- which ``phi`` already
        accepted while ``sf``/``hf``/``cb``/``random`` raised
        ``IndexError``.
        """
        Z_arr = np.asarray(Z, dtype=float)
        n_stresses = getattr(self.life_model, "n_stresses", 1)
        if Z_arr.ndim == 0:
            return Z_arr.reshape(1, 1)
        if Z_arr.ndim == 1:
            if (
                n_stresses is not None
                and n_stresses > 1
                and Z_arr.shape[0] == n_stresses
            ):
                return Z_arr.reshape(1, -1)
            return Z_arr.reshape(-1, 1)
        return Z_arr

    def Hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return self._at_rows(self.Hf_dist, x, Z, params)

    def _ages_in_range(
        self, x: npt.NDArray, Z: npt.NDArray, *params: float
    ) -> npt.NDArray:
        """``RegressionFitter._ages_in_range``, with the life at each
        row's stress."""
        at = self._dist_params_by_row(self._stress_matrix(Z), params)
        return in_range(str(self.dist.name), x, [], at)

    def _at_rows(
        self, f: Callable[..., Boxable], x: Numeric, Z: Numeric, params: tuple
    ) -> Boxable:
        """The distribution's function ``f`` at ``x``, with the life
        parameter of each row of ``Z`` (``_dist_params_by_row``).

        Evaluated once over every row. It used to be evaluated over every
        row once per distinct stress and the rows at that stress kept, so
        a fit to a continuous stress cost the square of the rows: a
        ``GeneralLogLinear`` fit to 120 rows of distinct stresses made 157
        substitutions per likelihood evaluation and took 9 s (#592)."""
        x = np.array(x)
        Z_arr = self._stress_matrix(Z)
        if Z_arr.shape[0] == 0:
            return np.zeros_like(x)
        values = f(x, *self._dist_params_by_row(Z_arr, params))
        return self._nan_at_unknown_stress(values, Z_arr)

    def _dist_params_by_row(
        self, Z_arr: npt.NDArray, params: tuple
    ) -> list[Boxable]:
        """The distribution's parameters at every row of ``Z_arr`` at
        once: those in ``params``, with the life parameter's slot holding
        the (transformed) life at each row, an array that broadcasts
        against ``x`` row for row (a scalar for a single row, as
        ``_dist_params_at`` gives it).

        A life model whose ``phi`` takes the rows of a stress matrix
        (``LifeModel.phi_takes_rows``, the built-in ones) gives every
        row's life in one call. Another one -- a custom life model written
        for a single stress row -- is called once per distinct row, as it
        always was, and the lives taken to the rows. A row with a missing
        stress is given another row's, and ``_nan_at_unknown_stress`` makes
        its value nan: a nan life would poison the gradient of every
        parameter through the sum over rows.

        A list, not ``np.where`` over the slots (see ``_dist_params_at``,
        #555)."""
        known = np.isfinite(Z_arr).all(axis=1)
        if not known.all():
            stand_in = (
                Z_arr[known][0] if known.any() else np.ones(Z_arr.shape[1])
            )
            Z_arr = np.where(known[:, None], Z_arr, stand_in)
        phi_params = params[self.k_dist :]
        if getattr(self.life_model, "phi_takes_rows", False):
            life = np.reshape(self.phi(Z_arr, *phi_params), (-1,))
        else:
            stresses, inverse = np.unique(Z_arr, axis=0, return_inverse=True)
            lives = np.array(
                [np.reshape(self.phi(s, *phi_params), ()) for s in stresses]
            )
            life = lives[np.reshape(inverse, (-1,))]
        life = self.param_transform(life)
        if Z_arr.shape[0] == 1:
            life = np.reshape(life, ())
        life_idx = self.param_map[self.life_parameter]
        return [
            life if k == life_idx else params[k] for k in range(self.k_dist)
        ]

    def _dist_params_at(
        self, stress: npt.NDArray, params: tuple
    ) -> list[Boxable]:
        """The distribution's parameters at the stress row ``stress``:
        those in ``params``, with the life parameter's slot replaced by
        the (transformed) life the life model gives there.

        Built as a list, not by ``np.where`` over the slots: autograd's
        ``where`` does not reduce its gradient to the shape of a broadcast
        argument (the life, one value against a row of them), and its
        second derivative through one is wrong -- a LogNormal ``Power``
        model's exact information was 4e-5 off in ``n``, its ``Hf``'s
        second derivative 13% off (#555)."""
        life = self.param_transform(self.phi(stress, *params[self.k_dist :]))
        life_idx = self.param_map[self.life_parameter]
        return [
            np.reshape(life, ()) if k == life_idx else params[k]
            for k in range(self.k_dist)
        ]

    @staticmethod
    def _nan_at_unknown_stress(values: Boxable, Z_arr: npt.NDArray) -> Boxable:
        # A row with a missing stress matches no stress level, so it kept
        # the initial 0 (a survival of 1); its prediction is unknown.
        known = np.isfinite(Z_arr).all(axis=1)
        if known.all():
            return values
        return np.where(known, values, np.nan)

    def hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        return self._at_rows(self.hf_dist, x, Z, params)

    def _log_ff_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """``log F`` where ``F`` is below the smallest numbers, the
        distribution's own (``_likelihood.log_window``)."""
        return self._at_rows(self.dist.log_ff, x, Z, params)

    def _log_df_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """The log density there, the distribution's own."""
        return self._at_rows(self.dist.log_df, x, Z, params)

    # sf/ff/df and the log identities come from HazardIdentitiesMixin;
    # Hf and hf above already do the scalar/1-D stress coercion (#261),
    # so the identities need no preamble of their own.

    def mpp_inv_y_transform(self, y: Numeric, *params: Boxable) -> Numeric:
        return y

    def mpp_y_transform(self, y: Numeric, *params: Boxable) -> Numeric:
        return y

    def random(
        self,
        size: int,
        Z: Numeric,
        *params: Boxable,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` samples at each distinct stress in ``Z``.

        ``Z`` is a scalar stress, a 1-D array of stresses (one stress
        variable), or one row per stress for a multi-stress life model.
        Returns the draws and the stress row each was drawn at.
        ``random_state`` seeds the draw: ``None`` (the default) draws from
        numpy's global generator, so ``np.random.seed`` reproduces it; an
        int or a ``numpy.random.Generator`` gives a stream of its own.
        """
        x = []
        Z_out = []
        # A scalar or 1-D stress is one stress variable: make it a column,
        # as ``Hf``/``hf`` do. (A former ``(low, high)`` tuple option that
        # drew the stresses uniformly was unreachable through the fitted
        # model, whose ``random`` converts ``Z`` to an array first, and
        # returned ``size`` draws per random stress -- ``size**2`` in all.)
        Z_arr = self._stress_matrix(Z)
        # One stream for every stress (an int seed would otherwise restart
        # and give every stress the same uniforms).
        rng = None if random_state is None else as_generator(random_state)

        for stress in np.unique(Z_arr, axis=0):
            dist_params_i = self._dist_params_at(stress, params)
            U = uniform_draws(size, rng)
            x.append(self.dist.qf(U, *dist_params_i))
            if np.isscalar(stress):
                cols = 1
            else:
                cols = len(stress)
            Z_out.append(np.ones((size, cols)) * stress)
        return np.array(x).flatten(), np.concatenate(Z_out)

    def _check_stresses(self, Z_arr: npt.NDArray) -> None:
        """Refuse stresses the life model is not defined at.

        ``Power`` (``a Z**n``), ``InversePower``, ``DualPower`` and the
        power column of ``PowerExponential`` need strictly positive
        stresses. A non-positive one used to reach the log-linear starting
        fit and fail there with an SVD ``LinAlgError`` and LAPACK messages
        on stderr. The Arrhenius-type models (``Exponential``,
        ``InverseExponential``, the Eyring models, the temperature column
        of ``DualExponential`` and ``PowerExponential``) read a column as
        an absolute temperature: a value <= 0 there is refused naming
        kelvin, and a column below 200 K throughout warns, as a
        temperature typed in degrees Celsius (#654).
        """
        from .lifemodel import KELVIN_WARNING_BELOW

        life_model = self.life_model
        cols = getattr(life_model, "positive_stress_columns", ())
        kelvin = getattr(life_model, "kelvin_stress_columns", ())
        n_stresses = getattr(life_model, "n_stresses", None)
        if n_stresses is not None and Z_arr.shape[1] != n_stresses:
            raise ValueError(
                "The {} life model takes {} stress column(s); Z has "
                "{}.".format(life_model.name, n_stresses, Z_arr.shape[1])
            )
        for col in sorted({*cols, *kelvin}):
            values = np.asarray(Z_arr[:, col], dtype=float)
            if not values.size:
                continue
            lowest = float(np.min(values))
            if col in kelvin and lowest <= 0:
                raise ValueError(
                    "The {} life model reads column {} of Z as an absolute "
                    "temperature, in kelvin, which must be positive; its "
                    "lowest value is {:g}. Kelvin is degrees Celsius plus "
                    "273.15: for a Z in degrees Celsius pass Z + "
                    "273.15.".format(life_model.name, col, lowest)
                )
            if lowest <= 0:
                raise ValueError(
                    "The {} life model needs strictly positive stresses "
                    "(the lowest in column {} of Z is {:g}): it raises the "
                    "stress to a "
                    "power or takes its logarithm. Shift or rescale the "
                    "stress, or use a life model defined there (e.g. "
                    "life_models.Linear or life_models.GeneralLogLinear)."
                    "".format(life_model.name, col, lowest)
                )
            highest = float(np.max(values))
            if (
                col in kelvin
                and getattr(life_model, "warns_below_kelvin", True)
                and highest < KELVIN_WARNING_BELOW
            ):
                warnings.warn(
                    "Every stress in column {} of Z is below {:g} K (the "
                    "highest is {:g}): the {} life model reads it as an "
                    "absolute temperature, in kelvin. Did you pass degrees "
                    "Celsius? Add 273.15.".format(
                        col,
                        KELVIN_WARNING_BELOW,
                        highest,
                        life_model.name,
                    ),
                    UserWarning,
                    stacklevel=caller_stacklevel(),
                )

    def _aliased_stresses(
        self, Z: npt.NDArray, n: npt.NDArray, fixed: dict
    ) -> tuple[str, ...]:
        """The life-model parameters the data cannot determine (#503),
        with one warning naming their stress columns.

        A life model whose log-life is linear in terms of the stresses
        (``LifeModel._stress_terms``: ``log s`` for a power term, ``1 / s``
        for an exponential one) determines a term's parameter only where
        the term is not constant (the constant factor, ``c``, absorbs a
        constant one) or a linear combination of the others: with equal
        stress columns ``DualPower``'s ``c s1^m s2^n`` is ``c s^(m + n)``,
        and only ``m + n`` is determined. The check is that of the
        regressions (:mod:`.._aliasing`) on the centred terms, the later
        of two collinear columns aliased. A parameter the caller fixed is
        an offset, left out.
        """
        found = self.life_model._stress_terms(Z)
        if found is None:
            return ()
        terms, names, intercept = found
        form = self.life_model._linear_form()
        if form is not None and form.constant in fixed:
            # (a constant factor that is held takes nothing in)
            intercept = False
        terms = np.asarray(terms, dtype=float)
        free = np.array([k for k, nm in enumerate(names) if nm not in fixed])
        if free.size == 0 or not np.all(np.isfinite(terms)):
            return ()
        T = terms[:, free]
        if intercept:
            T = T - covariate_center(T, n)
            constant = constant_columns(terms[:, free])
        else:
            constant = np.all(T == 0, axis=0)
        gram = T.T @ (n[:, None] * T)
        aliased = free[
            aliased_columns(
                gram, Rows(terms[:, free], intercept=bool(intercept)), constant
            )
        ]
        if aliased.size == 0:
            return ()
        # A life model linear in the stresses themselves (GeneralLinear)
        # says so in its own words
        how = getattr(self.life_model, "aliasing_reason", None)
        if how is not None and intercept:
            pass
        elif intercept:
            how = (
                "the {} life model's log-life is linear in a term of each "
                "stress (log s for a power term, 1 / s for an exponential "
                "one), and their terms are constant (the constant factor "
                "absorbs them) or a linear combination of the other "
                "columns' terms"
            )
        else:
            how = (
                "the {} life model is linear in a term of each stress, and "
                "with its constant held their terms are all zero or a linear "
                "combination of the other columns' terms"
            )
        warn_aliased(aliased, how.format(self.life_model.name))
        return tuple(names[k] for k in aliased.tolist())

    def _coordinates(self, data: SurpyvalData) -> Callable:
        """What :func:`prove_verdict` asks for: the coordinates in which
        the likelihood is concave
        (:func:`~surpyval.univariate.parametric.fitters.concave.life_coordinates`),
        of one of the package's own life models."""  # noqa: E501
        life = self.life_model
        form = life._linear_form()
        if form is None or not type(life).__module__.startswith(
            LIFE_MODELS_HERE
        ):
            return lambda params, held: None
        names = sorted(life.phi_param_map, key=life.phi_param_map.__getitem__)
        place = self.param_map[self.life_parameter]
        rows = np.asarray(data.Z, dtype=float)
        return lambda params, held: life_coordinates(
            self.dist, place, form, names, rows, data, held
        )

    def _gamma_lives(self, data: SurpyvalData) -> "Callable | None":
        """What :func:`prove_verdict` asks for beside the coordinates: the
        lives of a Gamma whose log life is a sum, at the parameters of the
        search (its placeholder, and a factor of the life as its log);
        ``None`` for any other."""
        life = self.life_model
        form = life._linear_form()
        if (
            family_of(self.dist) != "Gamma_"
            or form is None
            or not form.of_log
            or not type(life).__module__.startswith(LIFE_MODELS_HERE)
        ):
            return None
        names = sorted(life.phi_param_map, key=life.phi_param_map.__getitem__)
        sums = life_terms(form, names, np.asarray(data.Z, dtype=float))
        constant = names.index(form.constant)
        at_shape = 1 - self.param_map[self.life_parameter]

        def lives(params: np.ndarray, held: dict) -> "Lives | None":
            if set(held) != {1 - at_shape}:
                return None
            shape = float(params[at_shape])
            c = -np.asarray(params[2:], dtype=float)
            c[constant] -= np.log(shape) / sums.design[0, constant]
            return Lives(shape, sums.design, c, -sums.known)

        return lives

    def _judge(
        self,
        fun: Callable,
        found: tuple,
        searcher: Any,
        data: SurpyvalData,
        fixed: dict,
        pmap: dict,
        maps: tuple[Callable, Callable],
        free: list[int],
        scales: tuple,
    ) -> SearchVerdict:
        """What the search ``found`` (its answer, whether that is verified,
        and its start), and the proof that it is the maximum, which can
        still take the answer there. ``searcher`` is the fitter whose
        parameters are the search's (a factor of the life as its log),
        ``maps`` those of :func:`prove_verdict` and ``free`` the positions
        searched; ``scales`` the rows' number, ``floor`` and ``one_sided``
        of :func:`judge_search`."""
        res, verified, start = found
        n_obs, floor, one_sided = scales
        verdict = judge_search(
            fun,
            res,
            free_coefficients(self, fixed, pmap),
            start,
            n_obs,
            verified=verified,
            floor=floor,
            one_sided=one_sided,
            baseline=free_baseline(self, fixed),
        )
        verdict = prove_verdict(
            fun,
            with_the_answer(fun, verdict, data, self, fixed),
            searcher,
            self._coordinates(data),
            data,
            maps,
            free,
            lives_of=self._gamma_lives(data),
        )
        if verdict.gap is None:
            verdict = verdict._replace(res=res)
            return self._judge_line(
                fun, verdict, data, fixed, (*maps, free), scales
            )
        if not verified and verdict.derivatives is not None:
            # An answer that the search did not verify, and so did not
            # take on to the rounding as it does one that it verified
            # (:func:`_search`), each parameter in units of no more than one
            # observation's standard error: that of a sensitivity to the
            # inverse of a stress in thousandths is far below 1. The answer
            # is no worse, so the proof holds of it.
            curvature = np.diag(verdict.derivatives[0])
            res, derivatives = newton_finish(
                fun,
                verdict.res,
                verdict.derivatives,
                n_obs,
                (),
                np.minimum(floor, np.sqrt(n_obs / np.abs(curvature))),
                one_sided,
                fine=0.0,
            )
            res, derivatives = finish_by_slopes(
                fun, res, derivatives, one_sided
            )
            return verdict._replace(res=res, derivatives=derivatives)
        return verdict

    def _judge_line(
        self,
        fun: Callable,
        verdict: SearchVerdict,
        data: SurpyvalData,
        fixed: dict,
        maps: tuple[Callable, Callable, list[int]],
        scales: tuple,
    ) -> SearchVerdict:
        """``verdict`` on a life that is a line in one stress, with the proof
        that the answer is the maximum where there is one (``_linear_life``).
        An answer at the lower of two peaks is searched again from a higher
        point that the proof met with. So is that of a bootstrap's refit
        (``estimates_only``): it is to be the same estimate."""
        if verdict.maximum not in PASSED_CHECKS:
            return verdict
        found = _linear_life.line_of(
            self.dist,
            self.life_model,
            data,
            any(name != self.life_parameter for name in fixed),
        )
        if found is None:
            return verdict
        line, own = found
        to_search, natural, free = maps
        life = self.param_map[self.life_parameter]
        k = len(self.param_map)
        for _ in range(3):
            seen = _linear_life.look(line, -float(verdict.res.fun))
            if seen.gap is not None:
                return verdict._replace(maximum="verified", gap=seen.gap)
            if seen.better is None:
                break
            b, *lives = seen.better
            low, high = line.stresses
            slope = (lives[1] - lives[0]) / (high - low)
            params = np.array(natural(verdict.res.x), dtype=float)
            if k == 2:
                params[1 - life] = b if own else 1.0 / b
            params[k:] = lives[0] - slope * low, slope
            start = np.asarray(to_search(params), dtype=float)[free]
            if not float(fun(start)) < float(verdict.res.fun):
                break
            with np.errstate(all="ignore"), ignoring_warnings():
                res, verified = _search(fun, start, *scales)
            if not (verified and res.fun < verdict.res.fun):
                break
            verdict = verdict._replace(
                res=res, derivatives=search_derivatives(fun, res.x)
            )
        return verdict

    def _one_level_message(self, Z: Any, free_phi: list) -> str:
        level = np.unique(Z, axis=0)[0]
        level_text = (
            str(float(level[0])) if level.size == 1 else str(level.tolist())
        )
        out = (
            "An accelerated life model needs at least two distinct stress "
            "levels to fit how life changes with stress; Z has one ({}), "
            "which fixes only the life at that stress. ".format(level_text)
        )
        if len(free_phi) > 1:
            return out + (
                "Test at more stress levels, fit the distribution alone, or "
                "fix all but one of the {} life model's parameters ({}) with "
                "`fixed` and give a start with `init`.".format(
                    self.life_model.name, ", ".join(free_phi)
                )
            )
        return out + (
            "With the other life-model parameters fixed, give a start with "
            "`init` (the distribution's parameters, then the life model's)."
        )

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
    ) -> ParametricRegressionModel:
        """
        Fit the accelerated life model by maximum likelihood.

        Parameters
        ----------

        x : array_like
            The observed event times.
        Z : array_like
            The stress of each observation: a 1-D array for a one-stress
            life model, or one column per stress (two for ``DualPower``,
            ``DualExponential``, ``PowerExponential``; any number for
            ``GeneralLogLinear``, one coefficient each). Designed for a few
            controlled stress levels: without ``init`` the starting point
            comes from fitting the distribution at each distinct stress
            level, so at least two levels are needed. ``Power``,
            ``InversePower``, ``DualPower`` and the second (power) stress
            of ``PowerExponential`` need strictly positive stresses; the
            Arrhenius-type models (``Exponential``, ``InverseExponential``,
            the Eyring models, the first stress of ``DualExponential`` and
            ``PowerExponential``) an absolute temperature, in kelvin (a
            value <= 0 is refused, and a stress below 200 K throughout
            warns, as degrees Celsius would be). Rows with a missing or
            infinite stress are dropped, with a warning.
        c : array_like, optional
            The censoring indicators (0 observed, 1 right, -1 left, 2
            interval). Defaults to all observed.
        n : array_like, optional
            The count of observations at each time. Defaults to 1.
        t : array_like, optional
            Truncation bounds: an (N, 2) array of the left and right
            truncation times of each observation.
        tl, tr : array_like or float, optional
            The left / right truncation times of each observation (or one
            for every observation), the columns of ``t``, which they
            replace (#662).
        init : array_like, optional
            Initial parameter values: the distribution parameters (with any
            value in the life parameter's slot) followed by the life-model
            parameters. Where the fit from them does not reach a verified
            maximum, the default start is tried too and the better kept.
        fixed : dict, optional
            Parameters to hold fixed, by name (a distribution parameter or
            a life-model parameter such as ``"n"``).

        w : array_like or float, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``). The fit maximises the weighted
            (pseudo) likelihood and ``covariance()``, behind every Wald
            bound, is the robust (sandwich) covariance, as R's
            ``survreg(..., weights = w, robust = TRUE)``; the
            likelihood-ratio bounds and the information criteria refuse,
            and the bootstrap bounds resample the units with their
            weights (see :doc:`/Weighted Data`).

        Returns
        -------

        ParametricRegressionModel
            The fitted model. The life parameter's slot in ``params`` and
            ``dist_params`` holds a placeholder value of 1 (it is replaced
            by the life model at each stress); the life-model parameters
            are in ``phi_params``. ``model.data`` holds the rows sorted by
            every column (time, censoring, count, truncation, stress), the
            order the fit runs in, so it is the same whatever order they
            are given in.

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, AcceleratedLife
        >>> from surpyval.life_models import Power
        >>> np.random.seed(1)
        >>> stress = np.repeat([20.0, 30.0, 40.0], 40)
        >>> x = Weibull.random(120, 10, 3) * (100.0 / stress)
        >>> model = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
        >>> model.params.round(3)
        array([  1.   ,   2.831, 558.686,  -0.828])
        """
        t = truncation_window(x, t, tl, tr)
        # ``x`` goes through the data handler before anything reads it as
        # an array: the documented ragged form ``[10, [11, 13], ...]`` is
        # not a rectangular array, and ``np.asarray(x)`` on it raised a raw
        # numpy error.
        data = SurpyvalData(x=x, c=c, n=n, t=t, group_and_sort=False, w=w)
        # A 1-D stress vector (one stress variable) becomes a single column
        # so the per-stress masking in the initialiser works (#261). As
        # floats, so a ``None`` is a missing value, dropped with the rest.
        Z_arr = np.asarray(Z, dtype=float)
        if Z_arr.ndim == 1:
            Z_arr = Z_arr.reshape(-1, 1)
        if Z_arr.ndim == 2:
            # A life model with a parameter per stress column
            # (GeneralLogLinear) is fitted, and carried by the model, in
            # its form for Z's columns.
            life_model = self.life_model.resolve(Z_arr.shape[1])
            # Its column coefficients named by the columns, or coef_j
            # (#614), unique among the other parameters' names
            columns = life_model.coefficient_columns()
            if columns:
                others = [
                    *self.param_map,
                    *(k for k in life_model.phi_param_map if k not in columns),
                ]
                life_model = life_model.named(
                    coefficient_names(len(columns), fit_columns(), others)
                )
            if life_model is not self.life_model:
                return self._with_life_model(life_model).fit(
                    x, Z_arr, c=c, n=n, t=t, init=init, fixed=fixed, w=w
                )
        rows_given, Z_given = len(data), Z_arr
        data, Z_arr = drop_nonfinite_covariates(data, Z_arr)
        self._check_stresses(Z_arr)
        # The rows in one order (every column sorted), as for the other
        # parametric regressions, so the fit is the same to the last digit
        # whatever order they are given in (#746): a Power model on
        # stresses far from 1, whose likelihood is flat along a ridge,
        # stopped 1e5 apart in its constant by the row order.
        order = canonical_order(data, Z_arr)
        if np.any(order != np.arange(order.size)):
            data, Z_arr = data[order], Z_arr[order]
        data.add_covariates(Z_arr)
        note_source_rows(data, rows_given, Z_given, order)
        check_baseline_support(self, data)
        # The per-stress fallback start uses each row's time (the midpoint
        # of an interval row).
        x_arr: npt.NDArray = (
            data.x if data.x.ndim == 1 else data.x.mean(axis=1)
        )
        life_parameter_idx = self.param_map[self.life_parameter]
        if fixed is None:
            fixed = {}

        def default_inits() -> npt.NDArray:
            # The distribution fitted at each distinct stress, with the life
            # model fitted through the per-stress life parameters. The first
            # row, the usual start, has the mean of the levels' other
            # parameters, and the rest (``_start_of_the_levels`` says when
            # they are needed) those of one level each, and of all the data
            # at one life.
            stress_data = []
            params_at_Z = []

            # The regression warns of few effective units itself, once, and
            # says what its own search reached: the start's fit does not
            # (principle 22).
            with few_effective_said_later(), quiet_maximum_warnings():
                base_line_dist_init = baseline_start(
                    self.dist, data, refuse, held, gathers=gathers
                ).params

            for s in np.unique(data.Z, axis=0):
                mask = (data.Z == s).all(axis=1)
                try:
                    params_at_Z.append(
                        _level_params(
                            self.dist,
                            data[mask],
                            lambda p: self.inverse_param_transform(
                                p[life_parameter_idx]
                            ),
                        )
                    )
                except Exception:
                    # The mean time at the level is a life: its life
                    # parameter is that life on the parameter's scale
                    # (a LogNormal's mu its log, a Gamma's beta its
                    # reciprocal). Taken as the parameter itself, a
                    # LogNormal on a continuous stress, with one row a
                    # level, had lives of exp(time) and a log-likelihood
                    # not finite at the start (#621).
                    params_at_s = np.copy(base_line_dist_init)
                    params_at_s[life_parameter_idx] = self.param_transform(
                        x_arr[mask].mean()
                    )
                    params_at_Z.append(params_at_s)
                finally:
                    stress_data.append(s)

            params_at_Z = np.array(params_at_Z)
            dist_init = params_at_Z.mean(axis=0)

            stress_data = np.array(stress_data)

            if len(params_at_Z) < 2:
                # One level identifies the life at that stress, not how it
                # changes with stress; no ``init`` changes that (#489).
                raise ValueError(self._one_level_message(data.Z, free_phi))

            parameter_data = params_at_Z[:, life_parameter_idx]

            parameter_data = self.inverse_param_transform(parameter_data)

            # Every life model's phi_init is (life, Z). There used to be
            # a branch here for a "(Z)"-only signature, chosen by
            # comparing str(inspect.signature(...)) == "(Z)", and another
            # for a non-callable phi_init. Neither could run: all ten
            # life models are callable with the two-argument signature.
            phi_init = self.life_model.phi_init(parameter_data, stress_data)
            shapes = np.array([dist_init, *params_at_Z, base_line_dist_init])
            return np.hstack([shapes, np.tile(phi_init, (len(shapes), 1))])

        if callable(self.life_model.phi_param_map):
            phi_param_map = self.life_model.phi_param_map(data.Z)
        else:
            phi_param_map = self.life_model.phi_param_map
        # A stress effect the data cannot determine is aliased (#503): held
        # at 0 in the fit, reported as nan.
        aliased = self._aliased_stresses(
            Z_arr, np.asarray(data.n, dtype=float), fixed
        )
        fixed = {**fixed, **dict.fromkeys(aliased, 0.0)}
        # The life-model parameters the fit estimates, and the distinct
        # stress levels that identify them: each level pins down one life.
        free_phi = [k for k in phi_param_map if k not in fixed]
        n_levels = len(np.unique(data.Z, axis=0))

        # Keep the merged map local: assigning it to ``self.param_map``
        # mutated the fitter, so a second ``fit()`` re-merged on top of the
        # already-merged map and produced out-of-range indices (#261).
        param_map = {
            **self.param_map,
            **{k: v + len(self.param_map) for k, v in phi_param_map.items()},
        }
        check_fixed_and_init(fixed, init, param_map, self.fixed)

        if self.baseline != []:
            with by_a_search():
                baseline_model = self.dist._fit_from_surpyval_data(data)
            baseline_fixed = {
                k: baseline_model.params[baseline_model.param_map[k]]
                for k in self.baseline
            }
            fixed = {**baseline_fixed, **fixed}

        if self.fixed != {}:
            fixed = {**self.fixed, **fixed}

        answer, refuse = Answer(), refusal_wanted()
        if refuse and n_levels >= len(free_phi):
            answer = refuse_no_maximum_life(self, data, fixed)
        data._answer = answer
        # The law can gather at one age if one life at every stress is one of
        # the life model's
        form = self.life_model._linear_form()
        gathers = (form is None or form.power == 0) and not any(
            value != 0
            for name, value in fixed.items()
            if name != self.life_parameter
        )
        held = {k: v for k, v in fixed.items() if k != self.life_parameter}
        user_init = init is not None and len(np.atleast_1d(init)) > 0
        inits = np.array([init]) if user_init else default_inits()

        # Dynamic or static bounds determination
        if callable(self.life_model.phi_bounds):
            bounds = (*self.bounds, *self.life_model.phi_bounds(data.Z))
        else:
            bounds = (*self.bounds, *self.life_model.phi_bounds)

        # A factor that multiplies the life (``c``) is searched on the log
        # scale over its whole range: linearly beyond 1, a fit stopped short
        # of its maximum at c = 1e22 (#634)
        log_scale = [
            len(self.param_map) + phi_param_map[name]
            for name in getattr(self.life_model, "log_scale_parameters", ())
            if name in phi_param_map
        ]
        units = [np.inf if i in log_scale else 1.0 for i in range(len(bounds))]
        transform, inv_trans, const, fixed_idx, not_fixed = bounds_convert(
            data.x, bounds, fixed, param_map, units
        )

        with np.errstate(all="ignore"):

            if log_scale:
                # The objective's life from the logs the search runs on
                # (``_LifeOfLogScale``); the model is built with the life
                # model's own ``phi`` and the natural parameters.
                searcher = copy.copy(self)
                searcher.phi = _LifeOfLogScale(self.life_model)
                natural, to_search = (
                    EachParameter(
                        [
                            identity if i in log_scale else f
                            for i, f in enumerate(each.funcs)
                        ]
                    )
                    for each in (inv_trans, transform)
                )
            else:
                searcher, natural, to_search = self, inv_trans, transform
            fun = make_objective(searcher, data, natural, const)
            start_of = functools.partial(
                _start_of_the_levels, fun, transform, not_fixed
            )
            usual_start = functools.partial(start_of, default_inits)
            init = finite_start(
                fun, start_of(inits), usual_start if user_init else None
            )

            n_obs = float(np.sum(data.n))
            floor = _coefficient_units(self, fixed, phi_param_map, data.Z)
            # The parameters with one bound, finished and judged on the log
            # scale of their distance from it (one searched on the log
            # scale already is judged there)
            one_sided = one_sided_positions(
                [
                    (None, None) if i in log_scale else b
                    for i, b in enumerate(bounds)
                ],
                not_fixed,
            )
            res, verified = _search(fun, init, n_obs, floor, one_sided)
            start = init
            # From a start far from the maximum the search can stop short
            # of it, silently: InversePower started with its first
            # parameter x1e6 ended 14.7 below the maximum (#428). The
            # default start is then tried too, and the better kept.
            if user_init and not verified:
                try:
                    default = finite_start(fun, usual_start(), None)
                except ValueError:
                    # No default start (a single stress level, say)
                    default = None
                if default is not None:
                    alt, alt_verified = _search(
                        fun, default, n_obs, floor, one_sided
                    )
                    if alt.fun < res.fun or not np.isfinite(res.fun):
                        res, verified = alt, alt_verified
                        start = default

        require_finite_fit(float(res.fun))
        verdict = None
        if n_levels >= len(free_phi):
            judged = functools.partial(
                self._judge,
                fun,
                searcher=searcher,
                data=data,
                fixed=fixed,
                pmap=phi_param_map,
                maps=(to_search, lambda u: natural(const(u))),
                free=not_fixed.tolist(),
                scales=(n_obs, floor, one_sided),
            )
            verdict = judged((res, verified, start))
            peaks = peaks_at(
                self.kind,
                self,
                data,
                fixed,
                phi_param_map,
                verdict,
                inv_trans(const(verdict.res.x)),
            )
            _, verdict = to_the_highest(
                verdict,
                peaks,
                lambda params: transform(params)[not_fixed],
                lambda there: judged(
                    (*_search(fun, there, n_obs, floor, one_sided), there)
                ),
            )
            res = verdict.res
        else:
            # Fewer levels than free life-model parameters: the likelihood
            # is flat along a ridge of them, wherever the search stopped.
            warnings.warn(
                "The life-stress relationship is not identifiable: {} "
                "distinct stress level(s) for the {} free parameters of the "
                "{} life model ({}). The likelihood is flat along a ridge "
                "of them, so their values, standard errors and bounds are "
                "meaningless (the predictions at the observed stresses are "
                "not); test at more stress levels, or fix all but {} of "
                "them with `fixed`.".format(
                    n_levels,
                    len(free_phi),
                    self.life_model.name,
                    ", ".join(free_phi),
                    n_levels,
                ),
                stacklevel=caller_stacklevel(),
            )
        # Store the full merged fixed dict (baseline-derived + fitter-level
        # + user-supplied), not just the fitter's own -- otherwise standard
        # errors are reported for parameters that were held fixed (#261).
        # It holds the life-parameter placeholder (its value is replaced by
        # the life model, so it is not a parameter at all), any baseline
        # parameters, the user's fixed values and the aliased ones, which
        # are reported as nan, R's NA (#503), and predict with 0.
        held = FixedWithAliased(fixed)
        held.aliased = tuple(aliased)
        model = assemble_regression_model(
            self,
            self.kind,
            self.life_model,
            data,
            res,
            inv_trans(const(res.x)),
            bounds,
            phi_param_map,
            held,
        )
        if verdict is not None:
            # One warning for what the search found, as for the other
            # regressions (#392, #555): a life-model parameter that runs
            # off (stress levels with no failures at one end, say), or
            # else a search that did not reach a verified maximum. (A
            # ridge of non-identifiable parameters was said above.)
            verdict, on_bounds = _or_on_its_bounds(
                self,
                data,
                verdict,
                (fun, n_obs, floor, one_sided),
                np.asarray(model.params, dtype=float),
                bounds,
                fixed,
                phi_param_map,
            )
            say_verdict(
                verdict,
                "The accelerated life fit",
                self.dist.name,
                dict(zip(self.param_map, model.params)),
                data=data,
            )
            model.maximum = verdict.maximum
            model.maximum_gap = as_weighted(verdict.gap, data.n, data.w)
            say_and_keep_peaks(
                model,
                peaks,
                np.asarray(inv_trans(const(res.x)), dtype=float),
                verdict,
                data,
            )
            # What ran off, for a bootstrap (#1684): a life model's
            # parameters are not covariate coefficients, so missing
            model._runaway = verdict_limits(
                verdict,
                model.params,
                self.param_map,
                is_coefficient=lambda i: False,
            )
            # The exact observed information for the covariance, which
            # was a numerical Hessian.
            keep_information(
                model,
                # (on a bound the information says nothing of a spread)
                verdict.no_maximum or on_bounds,
                verdict.derivatives,
                inv_trans,
                const,
                res.x,
                None,
            )
        else:
            # A ridge has no single maximum (said above, in its own words)
            model.maximum = "unverified"
        model.fun = fun
        return model
