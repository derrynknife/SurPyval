from __future__ import annotations

import functools
import inspect
import types
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import autograd.numpy as autograd_numpy
import numpy as onp
import numpy.typing as npt
from autograd.numpy.numpy_boxes import ArrayBox

import surpyval.utils.boxed_numpy as np
from surpyval.utils.aliases import (
    family_name,
    is_own,
    name_is_ours,
    name_of_the_family,
)
from surpyval.utils.dataframe import UnivariateDataFrameMixin
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.own_law import (
    ALaw,
    _ours,
    changes_law,
    drop_formulas,
    family_of,
    formula,
    functions_changed,
    own_law,
    taken_over,
)
from surpyval.utils.shapes import numeric_array
from surpyval.utils.share_window import (
    FEW_DIGITS,
    log_alive,
    log_share_of_window,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    _check_x_not_empty,
    all_in_unit_interval,
    warn_outside_unit_interval,
)
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import refuses_other_letters

# The estimation machinery lives in ``optimised_fit`` and ``_fit_inputs``;
# its public names are importable from here as they always were.
from ._fit_inputs import (  # noqa: F401
    PARA_METHODS,
    OutsideSupportError,
    normalise_how,
)
from ._moments import central_variance, shifted_moment
from ._residual_life import continuous_mrl, discrete_mrl
from ._since_entry import Life, is_huge, ll_given_windows, ways_of, without
from .optimised_fit import METHOD_FUNC_DICT, OptimisedFitMixin  # noqa: F401
from .parametric import Parametric, uniform_draws

# The two types a distribution function deals in. They are separate
# because only one of them can be an autograd box.
#
# ``Numeric`` is what the function is evaluated *at* -- an array of
# times, or of probabilities for ``qf``, or a single one. It is always
# real data.
#
# ``Boxable`` is a parameter, or a value computed from one. The third
# member is the point of it: maximum likelihood differentiates these
# functions, and autograd substitutes its own ``ArrayBox`` for the
# parameters to carry the derivative through, so a parameter really is
# one of three things and not two. The runtime types were established by
# instrumenting a real fit, which is the only place they are visible --
# a fit passes float64 while evaluating the likelihood and ArrayBox
# while differentiating it.
#
# Naming the box rather than writing ``Any`` is what makes the parameter
# positions checkable at all; under ``Any`` they accept anything, which
# ``disallow_untyped_defs`` would then certify. It also rules out the
# two narrowings that look right and are not:
#
#   alpha: npt.ArrayLike        25 errors on ``(x / alpha) ** beta``,
#                               because array-like covers str and bytes.
#                               The fix that clears them, np.asarray,
#                               wraps the box in an object array: the
#                               value stays right and the derivative
#                               does not. A plain product then returns a
#                               zero gradient with no exception, which
#                               an optimiser reads as "this parameter
#                               does not affect the likelihood", so the
#                               fit leaves it at its initial guess and
#                               reports success.
#
#   alpha: npt.NDArray | float  No errors at all, and false. Nothing in
#                               the toolchain would ever say so, and
#                               py.typed publishes it to every caller.
#
# Neither is a reason to reach for ``np.asarray`` here. That convention
# belongs to the non-parametric packages, where the values are real
# data; in this one it destroys the thing being computed.
Numeric = npt.NDArray | float
Boxable = npt.NDArray | float | ArrayBox


def reject_structural_params(
    dist_name: str,
    gamma: Any = None,
    lfp_p: Any = None,
    f0: Any = None,
    hr: Any = None,
) -> None:
    """Raise for structural arguments a closed-form distribution has no
    meaning for.

    ``ParametricFitter.from_params`` takes ``gamma`` (an offset),
    ``lfp_p`` (the proportion that ever fails) and ``f0`` (the proportion
    failing at time zero). ``Bernoulli``, ``Binomial`` and ``ExactEventTime``
    support none of them, but they accept the arguments anyway so their
    signatures match the base -- a subclass that silently dropped them
    could not be called through a ``ParametricFitter`` reference, which
    is what the earlier narrower signatures got wrong.
    """
    for name, value in (("gamma", gamma), ("lfp_p", lfp_p), ("f0", f0)):
        if value is not None:
            raise ValueError(
                f"{dist_name} does not support '{name}'; it has a "
                f"closed-form estimator with no offset, limited failure "
                f"population or zero inflation."
            )
    if hr is not None:
        raise ValueError(
            f"{dist_name} does not support 'hr': it is a probability of an "
            "event, not a life with a hazard to scale. Scale the "
            "probability itself: an event probability q becomes "
            "1 - (1 - q) ** hr."
        )


# What each distribution function is outside the support of a continuous
# distribution: (below its lower edge, above its upper edge). Nothing has
# failed before the support starts and everything has after it ends, so
# the density is 0 on both sides, the hazard 0 below and infinite above
# (its limit at a finite upper edge, where H is infinite too).
OUTSIDE_SUPPORT: dict[str, tuple[float, float]] = {
    "sf": (1.0, 0.0),
    "ff": (0.0, 1.0),
    "df": (0.0, 0.0),
    "hf": (0.0, np.inf),
    "Hf": (0.0, np.inf),
    "log_df": (-np.inf, -np.inf),
    "log_sf": (0.0, -np.inf),
    "log_ff": (-np.inf, 0.0),
}


#: The smallest normal float: a window probability below it has lost its
#: digits to underflow (see ``ll_interval_or_truncated``).
_TINY = float(np.finfo(float).tiny)


def unboxed(value: Any) -> Any:
    """``value`` with any autograd box removed (a plain float or array)."""
    while isinstance(value, ArrayBox):
        value = value._value
    return value


def _unwrapped(value: Any) -> Any:
    """The numpy or scipy function an autograd primitive wraps; anything
    else as it is."""
    if getattr(value, "_is_autograd_primitive", False):
        return value.fun
    return value


#: ``autograd.numpy`` with each primitive unwrapped. Its other functions
#: are autograd's own and are kept: its ``where``, for one, gives Python
#: types where numpy's gives arrays.
_UNTRACED_NP = types.ModuleType("autograd.numpy (untraced)")
_UNTRACED_NP.__dict__.update(
    {key: _unwrapped(value) for key, value in vars(np).items()}
)
# (autograd's takes a list apart for the boxes in it, each number an array)
_UNTRACED_NP.__dict__["array"] = onp.array


def _plain_numpy_clone(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``fn`` as it runs on inputs autograd is not tracing: the same code
    with autograd's primitives unwrapped, among its module's names and in
    ``autograd.numpy`` (``_UNTRACED_NP``). A primitive looks for a box in
    every argument before calling the function it wraps, about 0.8 us an
    operation (#799); given none it calls that function with the same
    arguments, so the values are the same to the bit. The module's names
    are read once, when the clone is made."""
    names = {}
    for key, value in fn.__globals__.items():
        ours = value is np or value is autograd_numpy
        names[key] = _UNTRACED_NP if ours else _unwrapped(value)
    clone = types.FunctionType(
        fn.__code__, names, fn.__name__, fn.__defaults__, fn.__closure__
    )
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone


def untraced(
    fn: Callable[..., Any], made: dict[int, Any] | None = None
) -> Callable[..., Any]:
    """The formula ``fn`` as it runs on inputs that autograd is not
    tracing (:func:`_plain_numpy_clone`), with the package's helpers it
    calls taken so too: each is the same code with autograd's primitives
    unwrapped, so the values are the same to the bit. ``made`` holds those
    done, by the function."""
    made = {} if made is None else made
    if id(fn) not in made:
        made[id(fn)] = clone = _plain_numpy_clone(fn)
        names = clone.__globals__
        for key in fn.__code__.co_names:
            helper = names.get(key)
            if (
                isinstance(helper, types.FunctionType)
                and helper.__module__.startswith("surpyval.")
                and helper.__closure__ is None
            ):
                names[key] = untraced(helper, made)
    return made[id(fn)]


def _untraced_plain(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a distribution formula ``fn(self, x, *params)`` so that it
    runs on plain numpy (:func:`untraced`) unless one of its
    arguments is an autograd box: a fit's parameters while it is being
    differentiated, or ``x`` for the derivatives in ``x``
    (CustomDistribution). Only surpyval's own formulas are wrapped; the
    clone is made at the first call, when the formula's module is
    complete."""
    plain: list[Callable[..., Any]] = []

    @functools.wraps(fn)
    def dispatch(self: ParametricFitter, x: Any, *params: Any) -> Any:
        if isinstance(x, ArrayBox) or any(
            isinstance(p, ArrayBox) for p in params
        ):
            return fn(self, x, *params)
        if not plain:
            plain.append(untraced(fn))
        return plain[0](self, x, *params)

    dispatch._untraced_plain = True  # type: ignore[attr-defined]
    return dispatch


#: What is known at the start of the support whatever the parameters: there
#: nothing has failed.
_KNOWN_AT_START = frozenset({"sf", "ff", "Hf", "log_sf"})


def _held_at_start(name: str, dist: Any, params: tuple) -> bool:
    """Whether the function ``name`` of ``dist`` is taken as its value at the
    start of the support, rather than evaluated there: while it is being
    differentiated. The value is a constant, but the formula's derivative
    need not be a number (``0 ** beta * log(0)`` in a Weibull's), and a unit
    still running at 0 so spoiled the gradient of a whole fit (#2346). Not
    where the start is itself a parameter, nor for a law of the user's
    own, whose formula is what is known of it."""
    return (
        name in _KNOWN_AT_START
        and any(isinstance(p, ArrayBox) for p in params)
        and bool(onp.isfinite(dist.support[0]))
        and is_own(dist)
    )


def _support_guarded(
    fn: Callable[..., Any], below: float, above: float
) -> Callable[..., Any]:
    """Wrap a continuous distribution's function so that it returns its
    limiting value outside the support rather than evaluating the formula
    there.

    The formulas do not know where their support is: a Weibull
    ``sf(-1)`` came back as 0.99, ``df(-1)`` complex, an Exponential
    ``sf(-1)`` above one and a Beta ``df(1.5)`` as 4.5. The points
    outside are evaluated at a point inside, then overwritten, so the
    discarded branch is finite and cannot put a nan into an autograd
    gradient. Data inside the support takes the unwrapped path untouched.
    """

    @functools.wraps(fn)
    def guarded(self: ParametricFitter, x: Any, *params: Any) -> Any:
        # A boxed x is autograd differentiating with respect to it
        # (CustomDistribution's hf and df); the outer call is guarded.
        if self.discrete or isinstance(x, ArrayBox):
            return fn(self, x, *params)
        lo, hi = self._support_edges(*params)
        # (plain numpy for the checks: x is not traced here, and autograd's
        # wrappers were half the cost of a model's sf on a small array,
        # #642)
        x_arr = onp.asarray(x, dtype=float)
        if _held_at_start(fn.__name__, self, params):
            is_below = x_arr <= lo
        else:
            is_below = x_arr < lo
        is_above = x_arr > hi
        if not (is_below.any() or is_above.any()):
            return fn(self, x, *params)
        if np.isfinite(lo) and np.isfinite(hi):
            inside = 0.5 * (lo + hi)
        elif np.isfinite(lo):
            inside = lo + 1.0
        else:
            inside = hi - 1.0
        out = fn(self, np.where(is_below | is_above, inside, x_arr), *params)
        out = np.where(is_below, below, np.where(is_above, above, out))
        return out[()] if isinstance(out, np.ndarray) else out

    guarded._support_guarded = True  # type: ignore[attr-defined]
    # The function inside the guard, for a caller that has found every
    # point inside the support itself (``_array_inputs``).
    guarded._inside = fn  # type: ignore[attr-defined]
    return guarded


# What a distribution on counts has between two of them: ``df``, ``hf`` and
# ``log_df`` are those of no failure, and the others hold (``None``) their
# value at the count below.
_BETWEEN_COUNTS: dict[str, float | None] = {
    "sf": None,
    "ff": None,
    "Hf": None,
    "log_sf": None,
    "log_ff": None,
    "df": 0.0,
    "hf": 0.0,
    "log_df": -np.inf,
}


def _held_between_counts(
    fn: Callable[..., Any], between: float | None
) -> Callable[..., Any]:
    """Wrap the function of a distribution on counts so that between two
    whole counts it is what it is there: nothing fails between them, so
    ``sf(2.5)`` is ``sf(2)`` and ``df(2.5)`` is 0 (``between``; ``None``
    for a function that holds its value at the count below).

    The formulas are those of a whole count, and most run on smoothly
    between two: a Geometric's ``sf(0.5)`` was 0.84 where every unit still
    runs, and a continuous cause competing with it had 17% too few
    failures. The count below is ``floor``'s, so ``2.9999999999999996`` is
    2, and an age below 0 is below the first count. Whole counts take the
    unwrapped path untouched."""

    @functools.wraps(fn)
    def held(self: ParametricFitter, x: Any, *params: Any) -> Any:
        # (a floor has no derivative: nothing differentiates a count)
        if isinstance(x, ArrayBox):
            return fn(self, x, *params)
        below = onp.floor(x)
        whole = below == x
        if onp.all(whole):
            return fn(self, x, *params)
        out = fn(self, below, *params)
        if between is not None:
            out = np.where(whole, out, between)
        return out[()] if isinstance(out, np.ndarray) else out

    held._held_between_counts = True  # type: ignore[attr-defined]
    return held


# Python's own numbers, as a query is given
_NUMBERS = (int, float)


def _as_array(value: Any) -> Any:
    """A list or tuple as a float array, and a Python float as numpy's;
    anything else (an array, an autograd box) as it is. The power of a
    Python float too large for a double is an ``OverflowError``, where
    numpy's is infinite: ``Weibull.sf(1000.0, 1.0, 110.0)``, which is 0,
    raised."""
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float)
    if type(value) is float:
        return onp.float64(value)
    return value


# The distribution functions of a time ``x`` (and ``qf`` of a probability)
# that ``_array_inputs`` wraps.
_QUERY_FUNCTIONS = tuple(OUTSIDE_SUPPORT) + ("qf", "isf")

# Each function's limit as x goes to infinity, where every distribution
# has the same one (its value past an upper support edge): all but the
# hazard, whose limit is the family's own.
_AT_INFINITY: dict[str, float] = {
    name: above for name, (_, above) in OUTSIDE_SUPPORT.items() if name != "hf"
}


def _array_inputs(
    fn: Callable[..., Any], of_ours: bool = False
) -> Callable[..., Any]:
    """Wrap a distribution function so that a list or tuple argument
    becomes an array, and a missing (NaN) query point gives NaN there.

    The formulas are written for arrays: given a Python list, ``list *
    int`` repeated the list before numpy saw it (``Gamma.sf([5, 10], 8,
    3)`` returned six values) and ``list / int`` raised (#424). And a
    missing query is answered as missing (principle 3): a constant
    hazard's ``hf(nan)`` was its rate, a Uniform's ``sf(nan)`` 1 and
    Bernoulli's ``sf(nan)`` raised (#382). The function is evaluated with
    the NaNs replaced by a point it accepts, then NaN is put back, so
    nothing else about the other points changes.

    An overflow or a division by zero inside a formula is the formula
    reaching the infinite limit it is evaluated toward, not something
    the caller needs to hear about (principle 22): far in a Weibull's tail
    ``(x / alpha) ** beta`` overflows to ``inf``, and ``exp(-inf)`` is the
    0 the survival function is, but numpy warned "overflow encountered in
    power" (#561). Those two are not warned about here; an invalid
    operation (``inf - inf``, ``0 * inf``, giving a NaN) still is, since
    its value is wrong.

    A discrete distribution on the integers up to infinity takes its
    limits at ``x = inf`` (``_AT_INFINITY``) rather than evaluating its
    formulas there, where the incomplete gamma and beta functions and
    ``q ** inf`` gave NaN: a Poisson's ``sf(inf)`` was NaN, not 0 (#561).
    The hazard's limit there is the family's own, and is computed.

    A probability outside [0, 1] given to ``qf`` gives NaN there with one
    warning, as the fitted models' ``qf`` do (#611): the formulas gave
    whatever they gave -- an Exponential's ``qf(-0.5)`` a negative time,
    a Uniform's ``qf(1.5)`` a point past its end, a Weibull's NaN with a
    raw numpy warning. Probabilities all in [0, 1], the usual case, go
    straight to the formula after two reductions (#769); the function
    without these checks is ``wrapped._unchecked[1]``, for a caller that
    has checked them itself (``Parametric.qf`` and ``random``).

    ``of_ours`` says that it is a function of a class of the package's.
    """
    at_infinity = _AT_INFINITY.get(fn.__name__)
    # ``isf`` takes a probability too, and is checked as ``qf`` is
    is_qf = fn.__name__ in ("qf", "isf")
    inside = getattr(fn, "_inside", None)
    # (the query's own name, for the refusal of one that is not numbers)
    query_name = list(inspect.signature(fn).parameters)[1]
    of_ours = of_ours and fn.__name__ in _LAW

    @functools.wraps(fn)
    def wrapped(self: ParametricFitter, x: Any, *params: Any) -> Any:
        if of_ours and self._family_behind is not None:
            # (asked for by ``super()`` in a law of the user's own: worked
            # out from the family's other functions, and not from theirs,
            # which can be made of this one)
            self = self._as_the_family()
        with np.errstate(over="ignore", divide="ignore"):
            out = evaluate(self, x, *params)
        if type(out) is onp.ndarray and not out.ndim and type(x) in _NUMBERS:
            return out[()]  # a number for a number
        return out

    def evaluate(self: ParametricFitter, x: Any, *params: Any) -> Any:
        # (a time that is a whole number too: the quotient of two is a float)
        x = onp.float64(x) if type(x) is int else _as_array(x)
        params = tuple(_as_array(p) for p in params)
        if isinstance(x, ArrayBox):
            return fn(self, x, *params)
        x_arr = numeric_array(x, query_name)
        if onp.asarray(x).dtype.kind in "OUS":
            # Text (strings of numbers) is evaluated as the numbers it was
            # read as; the text itself was a TypeError in the formula.
            x = x_arr
        if is_qf and all_in_unit_interval(x_arr):
            # none missing or out of range: what the checks below conclude
            return fn(self, x, *params)
        if inside is not None and x_arr.size and not self.discrete:
            # Every point inside a continuous distribution's support, none
            # missing (NaN fails both comparisons): the conclusion of the
            # NaN check here and of the support guard's, from two
            # reductions where they take six numpy calls (#799).
            lo, hi = self._support_edges(*params)
            least = onp.minimum.reduce(x_arr, axis=None)
            if lo <= least and onp.maximum.reduce(x_arr, axis=None) <= hi:
                if least == lo and _held_at_start(fn.__name__, self, params):
                    return fn(self, x, *params)
                return inside(self, x, *params)
        missing = onp.isnan(x_arr)
        if is_qf:
            missing = missing | warn_outside_unit_interval(x_arr)
        top = None
        replaced = missing
        if (
            at_infinity is not None
            and self.discrete
            and self.support[1] == np.inf
        ):
            top = onp.isposinf(x_arr)
            replaced = missing | top
        if not replaced.any():
            return fn(self, x, *params)
        # A point asked for alongside is one the function accepts; failing
        # that, the middle probability or the support's finite edge.
        known = x_arr[~replaced]
        if known.size:
            fill = float(known[0])
        elif is_qf:
            fill = 0.5
        else:
            lo, hi = self._support_edges(*params)
            fill = lo if np.isfinite(lo) else (hi if np.isfinite(hi) else 0.0)
        out = fn(self, np.where(replaced, fill, x_arr), *params)
        if top is not None and np.any(top):
            out = np.where(top, at_infinity, out)
        out = np.where(missing, np.nan, out)
        return out[()] if isinstance(out, np.ndarray) else out

    wrapped._array_inputs = True  # type: ignore[attr-defined]
    # The wrapper with the function it wraps: ``functools.wraps`` would
    # copy this to a decorator wrapped around it, which the pair's first
    # element then tells apart.
    wrapped._unchecked = (wrapped, fn)  # type: ignore[attr-defined]
    return wrapped


#: The functions of the parameters alone that ``_number_inputs`` wraps.
_SUMMARIES = ("mean", "moment", "entropy")


def _number_inputs(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a distribution's mean, moment or entropy so that no Python number
    among its parameters is too large for it (#2043). The power of one that
    is past the doubles raises, where numpy's is infinite, and the answer is
    then infinite or found another way: the formula is evaluated again with
    numpy's numbers. All other calls are the formula's own, to the type of
    the answer. An overflow or a division by zero in numpy is not warned
    about, as in ``_array_inputs``."""
    # (the arguments that are not parameters: self, and a moment's order)
    names = list(inspect.signature(fn).parameters)
    keep = 2 if fn.__name__ == "moment" else 1
    not_parameters = names[:keep]

    def number(value: Any) -> Any:
        return onp.float64(value) if type(value) in _NUMBERS else value

    def held(value: Any) -> Any:
        # (numpy has no logarithm of a whole number past its integers)
        large = type(value) is int and abs(value) > 2**53
        return float(value) if large else value

    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        def with_each(each: Callable[[Any], Any]) -> Any:
            return fn(
                *args[:keep],
                *map(each, args[keep:]),
                **{
                    k: v if k in not_parameters else each(v)
                    for k, v in kwargs.items()
                },
            )

        with np.errstate(over="ignore", divide="ignore"):
            try:
                return with_each(held)
            except (OverflowError, ZeroDivisionError):
                return with_each(number)

    wrapped._number_inputs = True  # type: ignore[attr-defined]
    return wrapped


def log1mexp(d: Any) -> Any:
    """``log(1 - exp(-d))`` for ``d >= 0``, exact at both ends: through
    ``expm1`` below ``log 2`` and ``log1p`` above it (Maechler, 2012). Each
    branch sees only arguments it is finite on, for autograd's sake; ``d =
    inf`` gives 0."""
    small = d < np.log(2.0)
    d_small = np.where(small, d, 1.0)
    d_large = np.where(small, 1.0, d)
    return np.where(
        small, np.log(-np.expm1(-d_small)), np.log1p(-np.exp(-d_large))
    )


# What each distribution's parameters do, in the order of its
# ``parameter_names`` (``ParametricFitter.parameter_roles``): one letter
# can mean different things, Gamma's ``beta`` is a rate where Weibull's
# is a shape.
_PARAMETER_ROLES: dict[str, tuple[str, ...]] = {
    "Bernoulli": ("probability",),
    "Beta": ("shape", "shape"),
    "Beta4": ("shape", "shape", "lower bound", "upper bound"),
    "BetaGeometric": ("shape", "shape"),
    "Binomial": ("number of trials", "probability"),
    "DiscreteWeibull": ("probability of surviving the first step", "shape"),
    "ExactEventTime": ("event time",),
    "ExpoWeibull": ("scale", "shape", "shape (exponent)"),
    "Exponential": ("rate",),
    "FixedEventProbability": ("probability",),
    "Gamma": ("shape", "rate"),
    "GeneralizedF": (
        "location of log(x)",
        "scale of log(x)",
        "shape",
        "shape",
    ),
    "GeneralizedGamma": ("location of log(x)", "scale of log(x)", "shape"),
    "Geometric": ("probability",),
    "BirnbaumSaunders": ("shape", "scale (median)"),
    "Gompertz": ("shape", "rate"),
    "InverseGaussian": ("mean", "shape"),
    "Gumbel": ("location", "scale"),
    "GumbelLEV": ("location", "scale"),
    "LogLogistic": ("scale", "shape"),
    "LogNormal": ("location of log(x)", "scale of log(x)"),
    "Logistic": ("location", "scale"),
    "NegativeBinomial": ("shape", "probability"),
    "Normal": ("location", "scale"),
    "Poisson": ("rate",),
    "Rayleigh": ("scale",),
    "Uniform": ("lower bound", "upper bound"),
    "Weibull": ("scale", "shape"),
}


def _isf_continuous(dist: Any, s: npt.NDArray, params: tuple) -> npt.NDArray:
    """The time at which a continuous distribution's survival is ``s``,
    for ``s`` in [0, 1], where the distribution has no closed form.

    At ``s >= 1/2`` it is ``qf(1 - s)``, whose argument is exact there.
    Below, it solves ``log_sf(x) = log(s)`` (so ``s`` keeps its digits
    down to the smallest double): a bracket from the median, widened by
    doubling, then Newton's steps with ``d log_sf / dx = -hf``, each kept
    inside the bracket (a bisection where it would leave it, geometric
    while the bracket spans more than a factor of 2). It stops where a
    step is within 2 eps of the point, or the bracket within 4 eps.
    """
    out = onp.full(s.shape, onp.nan)
    lo_edge, hi_edge = dist._support_edges(*params)
    upper = s >= 0.5
    if onp.any(upper):
        out[upper] = dist.qf(1.0 - s[upper], *params)
    out[s == 0.0] = hi_edge
    todo = (s > 0.0) & (s < 0.5)
    if not onp.any(todo):
        return out
    target = onp.log(s[todo])
    lo = onp.broadcast_to(
        onp.asarray(dist.qf(0.5, *params), dtype=float), target.shape
    ).copy()
    width = onp.asarray(dist.qf(0.75, *params), dtype=float) - lo
    width = onp.where(width > 0, width, onp.maximum(onp.abs(lo), 1.0))

    def g(x: npt.NDArray) -> npt.NDArray:
        return onp.asarray(dist.log_sf(x, *params), dtype=float) - target

    if onp.isfinite(hi_edge):
        hi = onp.full(target.shape, hi_edge)
    else:
        hi = lo + width
        big = float(onp.finfo(float).max)
        for _ in range(2100):
            more = g(hi) > 0
            if not onp.any(more):
                break
            lo = onp.where(more, hi, lo)
            width = onp.where(more, 2.0 * width, width)
            hi = onp.where(more, onp.minimum(lo + width, big), hi)
            if onp.all(~more | (lo >= big)):
                break
    beyond = g(hi) > 0  # past the largest double: the time is inf
    eps = float(onp.finfo(float).eps)
    x = hi.copy()
    for _ in range(200):
        gx = g(x)
        lo = onp.where(gx > 0, x, lo)
        hi = onp.where(gx > 0, hi, x)
        h = onp.asarray(dist.hf(x, *params), dtype=float)
        with onp.errstate(all="ignore"):
            step = gx / h
            newton = x + step
            mid = onp.where(
                (lo > 0) & (hi > 2.0 * lo),
                onp.sqrt(lo) * onp.sqrt(hi),
                lo + 0.5 * (hi - lo),
            )
        inside = onp.isfinite(newton) & (newton > lo) & (newton < hi)
        nxt = onp.where(inside, newton, mid)
        done = (
            (gx == 0)
            | (onp.abs(nxt - x) <= 2.0 * eps * onp.abs(x))
            | (hi - lo <= 4.0 * eps * onp.maximum(onp.abs(hi), onp.abs(lo)))
        )
        x = onp.where(done, x, nxt)
        if onp.all(done):
            break
    out[todo] = onp.where(beyond, onp.inf, x)
    return out


def _isf_discrete(dist: Any, s: npt.NDArray, params: tuple) -> npt.NDArray:
    """The smallest point ``k`` of a discrete distribution's support with
    ``sf(k) <= s``, compared as ``log_sf(k) <= log(s)`` so that a tiny
    ``s`` keeps its digits: a bracket from the support's start widened by
    doubling, then a bisection on the integers."""
    out = onp.full(s.shape, onp.nan)
    lo_edge, hi_edge = (float(v) for v in dist.support)
    out[s >= 1.0] = lo_edge
    # the last point of the support, as qf(1) (a Binomial's n)
    out[s == 0.0] = onp.asarray(dist.qf(1.0, *params), dtype=float)
    todo = (s > 0.0) & (s < 1.0)
    if not onp.any(todo):
        return out
    target = onp.log(s[todo])

    def reached(k: npt.NDArray) -> npt.NDArray:
        return onp.asarray(dist.log_sf(k, *params), dtype=float) <= target

    lo = onp.full(target.shape, lo_edge - 1.0)  # sf = 1 > s there
    hi = onp.full(target.shape, lo_edge)
    width = onp.ones(target.shape)
    for _ in range(1100):
        more = ~reached(hi)
        if onp.isfinite(hi_edge):
            more = more & (hi < hi_edge)
        if not onp.any(more):
            break
        lo = onp.where(more, hi, lo)
        hi = onp.where(more, hi + width, hi)
        width = onp.where(more, 2.0 * width, width)
        if onp.isfinite(hi_edge):
            hi = onp.minimum(hi, hi_edge)
    for _ in range(1100):
        wide = hi - lo > 1
        if not onp.any(wide):
            break
        mid = onp.floor(lo + 0.5 * (hi - lo))
        ok = reached(mid)
        hi = onp.where(wide & ok, mid, hi)
        lo = onp.where(wide & ~ok, mid, lo)
    out[todo] = hi
    return out


DEFAULT_Y_TICKS = [
    0.0001,
    0.0002,
    0.0003,
    0.001,
    0.002,
    0.003,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.99,
    0.999,
    0.9999,
]


#: What the name of one of ours is followed by, where a law changes it.
_CHANGED = " (changed)"

#: The functions that are a distribution's law, for ``drop_formulas``.
_LAW = ("hf", "Hf", "sf", "ff", "df", "log_hf", "log_sf", "log_ff", "log_df")

#: What a family works out for its own law, and a subclass of the user's that
#: changes the law does not take over (#2360): the family's name, estimates
#: and bounds in closed form, the likelihood at 50 digits, what an offset
#: that runs off tends to, and the memoryless and other closed forms of what
#: is left of a life.
_FORMULAS = (
    "canonical_name",
    "_closed_form_mle",
    "_closed_form_optimizer",
    "_var",
    "_mom",
    "_mom_offset",
    "_lr_closed_form",
    "_mp_log_df",
    "_mp_log_sf",
    "_mp_log_ff",
    "_offset_limit_family",
    "_offset_limit_sides",
    "_offset_unbounded",
    "_warn_if_at_limit",
    "_warn_if_below_a_limit",
    "_start_that_matters",
    "_flat_offsets",
    "cs",
    "_mrl_inside",
    "isf",
    "random",
)

#: And what the fits and the bounds ask a family whether it has: what is
#: proven of its best fit and of the laws it tends to; where its likelihood
#: is unbounded or level; its own likelihood, and solutions of it; how its
#: parameters change with the unit of time; and what the searches for its
#: likelihood-ratio bounds go by. (A start for a search is not among them: it
#: is judged by the law's own likelihood, whatever it was found by.)
_ASKED_FOR = (
    "_LR_FROM_THE_EDGE",
    "_LR_INSIDE_BUDGET",
    "_LR_INSIDE_THE_EDGE",
    "_LR_LEAST",
    "_RUNS_OFF_IN",
    "_WITHOUT_A_UNIT",
    "_at_unbounded_edge",
    "_better_fit",
    "_ceiling_above_fit",
    "_ceiling_with_held",
    "_central_moments",
    "_exact_mle",
    "_fit_numerically",
    "_from_each_start",
    "_gap_where_it_ran",
    "_has_the_uniform_law",
    "_law_at_end",
    "_limit_at_0",
    "_limit_takes_fixed",
    "_log_df_gradient",
    "_log_likelihood",
    "_lr_at_an_edge",
    "_lr_can_be_short",
    "_lr_endless",
    "_lr_far_members",
    "_lr_far_neg_ll",
    "_lr_function_can_be_short",
    "_lr_inside",
    "_lr_limit_fits",
    "_lr_limit_nlls",
    "_lr_limit_regions",
    "_lr_off_the_edge",
    "_lr_parameter_gap",
    "_lr_profile_starts",
    "_lr_ran_off",
    "_lr_rounding",
    "_lr_search_sd",
    "_lr_second_range",
    "_lr_splits",
    "_lr_unbounded",
    "_mom_start",
    "_neg_ll_func",
    "_no_maximum",
    "_no_maximum_without_data",
    "_off_level",
    "_probability_cb",
    "_runaway_advice",
    "_start_above_fit",
    "_start_on_a_ridge",
    "_time_roles",
    "_time_roles_refusal",
    "_warn_if_nearly_level",
    "_warn_of_level",
    "_warn_runaway",
)

#: And of a continuous law: what ``_from_the_law`` finds from its functions.
_FROM_THE_LAW = (
    "qf",
    "moment",
    "mean",
    "entropy",
    "_of_numbers",
    "_moment_of_numbers",
    "_scalar_fn",
    "_broadcast_Hf",
    "_invert_Hf_together",
    "_doubled",
    "_invert_Hf",
)


#: The same of a law of counts.
_FROM_THE_LAW_OF_COUNTS = ("qf", "moment", "mean", "_least")


class ParametricFitter(ALaw, FitterRepr, UnivariateDataFrameMixin):
    """
    Base class for all parametric distributions.

    A distribution needs only ``hf`` and ``Hf`` (or ``sf``, ``ff`` and
    ``df``) plus a ``_parameter_initialiser`` with the signature
    ``(self, data: SurpyvalData, offset: bool = False)`` for fitting to
    work; ``log_df``, ``log_sf``, ``log_ff`` and ``random`` have generic
    implementations here that subclasses can override with closed forms.
    Probability plotting (the MPP fit method and ``Parametric.plot``)
    additionally requires ``mpp_x_transform``, ``mpp_y_transform(y,
    *params)`` and ``mpp_inv_y_transform(y, *params)``.

    A subclass can take over an entire estimation method by defining
    ``mpp(x, c, n, heuristic, rr, on_d_is_0, offset)``, returning a
    results dict with at least a ``params`` numpy array.

    A subclass of a family that changes the law (any of ``hf``, ``Hf``,
    ``sf``, ``ff``, ``df`` and their logarithms, which are to agree with one
    another) does so in the body of its class. The family's own formulas are
    then left behind, unless the subclass brings its own: it is fitted by a
    search, and its quantiles, moments and entropy are found from its
    functions. The probability plot stays the family's, and a fit by it says
    so.

    A subclass with an exact analytic MLE may also define
    ``_closed_form_mle(data)``, returning the parameter vector, or
    ``None`` when the closed form does not apply to *that* data. It is
    consulted before any initial guess or optimisation, so an eligible
    fit skips both entirely; ``init`` has no effect on that path because
    the closed form is exact. Structural requests (an offset, limited
    failure population, zero inflation, or fixed parameters) bypass it.

    Implementations must do their math with ``surpyval.np``, which is
    ``autograd.numpy``: maximum likelihood estimation differentiates
    through these functions, and plain numpy silently breaks the
    gradients.

    Examples
    --------
    Every continuous distribution (``Weibull``, ``Gamma``, ``LogNormal``
    ...) is an instance of it. Its functions take the parameters
    explicitly; ``fit`` and ``from_params`` return a ``Parametric``
    model that holds them:

    >>> import numpy as np
    >>> from surpyval import Weibull
    >>> from surpyval.univariate.parametric import ParametricFitter
    >>> isinstance(Weibull, ParametricFitter)
    True
    >>> Weibull.sf(np.array([5, 10]), 10, 2).round(4)
    array([0.7788, 0.3679])
    >>> x = np.array([3.1, 4.7, 5.2, 6.8, 7.4, 8.9, 10.2, 12.5])
    >>> model = Weibull.fit(x)
    >>> model.params.round(4)
    array([8.2823, 2.779 ])
    """

    # Whether the distribution's mass sits on integers rather than a
    # continuum. ``DiscreteParametricFitter`` overrides this; fit-method
    # validation and callers branch on the trait.
    discrete: bool = False

    # Whether that mass is on the whole counts of a time, between which the
    # functions hold steady (``_held_between_counts``).
    _on_counts: bool = False

    #: The ``repr``: ``Weibull: parametric fitter`` (#614).
    fitter_kind = "parametric fitter"

    #: How each parameter moves when the model's time is rescaled
    #: (``Parametric.rescale_time``), one role per parameter: ``"time"``
    #: (divided by the factor), ``"rate"`` (multiplied by it),
    #: ``"log_time"`` (less its log) or ``"shape"`` (kept). None where the
    #: time cannot be rescaled, with the reason in ``_time_roles_refusal``.
    #: A new distribution of time declares it; the conformance suite
    #: (``test_rescale_time.py``) fails until it does or refuses.
    _time_roles: tuple[str, ...] | None = None
    _time_roles_refusal: str | None = None

    _functions_of_the_law = _LAW

    #: The family of the package that a class of the user's is built on,
    #: where it changes the law; ``None`` for every other.
    _family_behind: "type | None" = None

    def _as_the_family(self) -> Any:
        """This law as one of the family it is built on (``_family_behind``),
        with all that it holds."""
        law: Any = object.__new__(cast(type, self._family_behind))
        vars(law).update(vars(self))
        return law

    if TYPE_CHECKING:
        # The distribution functions every subclass supplies and this
        # base calls -- ``cs`` divides two ``sf``s, ``log_sf`` negates
        # ``Hf``, ``random`` inverts ``qf``, and the four ``ll_*``
        # methods are written in terms of ``hf``, ``Hf`` and the log
        # densities. The docstring above already states the contract
        # ("a distribution needs only hf and Hf, or sf, ff and df");
        # this is the same statement in a form the checker reads.
        #
        # Declared, not defined: a body here would give every
        # distribution a silently wrong inherited implementation
        # instead of the AttributeError that correctly reports a
        # distribution which forgot one. ``OptimisedFitMixin`` carries
        # the mirror image of this block for the estimation machinery.
        def sf(self, x: Any, *params: Any) -> Any: ...
        def ff(self, x: Any, *params: Any) -> Any: ...
        def df(self, x: Any, *params: Any) -> Any: ...
        def hf(self, x: Any, *params: Any) -> Any: ...
        def Hf(self, x: Any, *params: Any) -> Any: ...
        def qf(self, u: Any, *params: Any) -> Any: ...
        def moment(self, m: Any, *params: Any) -> Any: ...
        def mean(self, *params: Any) -> Any: ...
        def mpp_x_transform(self, x: Any) -> Any: ...
        def mpp_y_transform(self, y: Any, *params: Any) -> Any: ...
        def mpp_inv_y_transform(self, y: Any, *params: Any) -> Any: ...

        def _parameter_initialiser(
            self, data: SurpyvalData, offset: bool = False
        ) -> npt.NDArray: ...

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Every continuous distribution's own sf, ff, df, hf, Hf and log
        # functions are guarded outside its support (see
        # ``_support_guarded``). The discrete ones guard the ends of their
        # integer supports themselves, as their docstrings describe, and
        # hold steady between two counts (``_held_between_counts``).
        super().__init_subclass__(**kwargs)
        cls._settle_the_law()

    @classmethod
    def _finish_the_law(cls) -> None:
        # Innermost, surpyval's own formulas run on plain numpy where
        # nothing is being differentiated (``_untraced_plain``).
        if cls.__module__.startswith("surpyval."):
            for name in _QUERY_FUNCTIONS:
                fn = cls.__dict__.get(name)
                if isinstance(fn, types.FunctionType) and not hasattr(
                    fn, "__wrapped__"
                ):
                    setattr(cls, name, _untraced_plain(fn))
        if not cls.discrete:
            for name, (below, above) in OUTSIDE_SUPPORT.items():
                fn = cls.__dict__.get(name)
                if callable(fn) and not getattr(fn, "_support_guarded", False):
                    setattr(cls, name, _support_guarded(fn, below, above))
        elif cls._on_counts:
            for name, between in _BETWEEN_COUNTS.items():
                fn = cls.__dict__.get(name)
                if callable(fn) and not getattr(
                    fn, "_held_between_counts", False
                ):
                    setattr(cls, name, _held_between_counts(fn, between))
        # Then every distribution's functions take lists and NaNs (see
        # ``_array_inputs``), outermost, so the guard sees an array.
        for name in _QUERY_FUNCTIONS:
            fn = cls.__dict__.get(name)
            if callable(fn) and not getattr(fn, "_array_inputs", False):
                setattr(cls, name, _array_inputs(fn, _ours(cls)))
        for name in _SUMMARIES:
            fn = cls.__dict__.get(name)
            if isinstance(fn, types.FunctionType) and not hasattr(
                fn, "_number_inputs"
            ):
                setattr(cls, name, _number_inputs(fn))
        found = _FROM_THE_LAW_OF_COUNTS if cls.discrete else _FROM_THE_LAW
        formulas = _FORMULAS + found
        drop_formulas(cls, _LAW, formulas, cls._general_methods, _ASKED_FOR)
        if not _ours(cls):
            changed = changes_law(cls, _LAW)
            family = next((k for k in cls.__mro__ if _ours(k)), None)
            cls._family_behind = family if changed else None

    def _formula(self, name: str) -> Any:
        """The formula ``name`` where it holds for this law, else ``None``
        (#2360)."""
        return formula(self, _LAW, name)

    def _own_law(self) -> bool:
        """Whether the law is one of the user's own, whatever its name:
        nothing that is known of the package's laws is then said of it."""
        return own_law(self, _LAW)

    def _functions_changed(self) -> bool:
        """Whether a function of the law is one of the user's own."""
        return functions_changed(self, _LAW)

    @classmethod
    def _of_the_parent(cls, *names: str) -> bool:
        """Whether this is a law of the user's own that takes over one of
        ``names`` from the family it is built on (#2360)."""
        return bool(taken_over(cls, _LAW, names))

    @classmethod
    def _general_methods(cls) -> "tuple[type, ...]":
        """The classes with the methods that hold for any law."""
        return ParametricFitter._methods_of_any(cls)

    @staticmethod
    def _methods_of_any(cls: Any) -> "tuple[type, ...]":
        from ._from_the_law import FromTheLaw, FromTheLawOfCounts

        found = FromTheLawOfCounts if cls.discrete else FromTheLaw
        return (ParametricFitter, found)

    def _support_edges(self, *params: Any) -> tuple[float, float]:
        """The support ``(lower, upper)`` at ``params``: the declared one,
        with a data-dependent (NaN) edge read from the parameter that
        ``support_param_index`` nominates (``a``/``b`` of the Uniform and
        the 4-parameter Beta)."""
        lo, hi = (float(v) for v in self.support)
        if lo != lo:  # NaN
            lo = float(unboxed(params[self.support_param_index[0]]))
        if hi != hi:
            hi = float(unboxed(params[self.support_param_index[1]]))
        return lo, hi

    @property
    def canonical_name(self) -> str:
        """The distribution's canonical name: its :attr:`name`, except for
        an alias (``Gauss`` and ``Galton`` give ``"Normal"`` and
        ``"LogNormal"``). The package identifies a distribution by it, so
        a model fitted with an alias behaves as one fitted with the
        canonical name (see :mod:`surpyval.utils.aliases`). So does a
        subclass that changes nothing of the distribution but its name.

        Examples
        --------
        >>> import surpyval as sp
        >>> sp.Gauss.canonical_name, sp.Weibull.canonical_name
        ('Normal', 'Weibull')
        """
        return name_of_the_family(self) or self.name

    @property
    def parameter_roles(self) -> dict[str, str]:
        """
        What each parameter does, by name, in the order of
        ``parameter_names``: ``"shape"``, ``"scale"``, ``"rate"``,
        ``"location"``, ``"probability"``, ... The same letter can mean
        different things: Gamma's ``beta`` is a rate (its mean is
        ``alpha / beta``), Weibull's ``beta`` a shape. A distribution
        without a recorded role (a custom one) gives ``"parameter"``.

        Examples
        --------
        >>> import surpyval as sp
        >>> sp.Gamma.parameter_roles
        {'alpha': 'shape', 'beta': 'rate'}
        >>> sp.Weibull.parameter_roles
        {'alpha': 'scale', 'beta': 'shape'}
        """
        if self.canonical_name == "Hypoexponential":
            return {name: "rate" for name in self.parameter_names}
        roles = _PARAMETER_ROLES.get(self.canonical_name, ())
        return {
            name: roles[i] if i < len(roles) else "parameter"
            for i, name in enumerate(self.parameter_names)
        }

    def __init__(
        self,
        name: str,
        k: int,
        bounds: tuple[tuple[int | float | None, int | float | None], ...],
        support: tuple[int | float, int | float],
        parameter_names: list[str],
        param_map: dict[str, int],
        plot_x_scale: str,
        y_ticks: list[float] | None = None,
    ) -> None:
        self.name: str = name
        self.k: int = k
        self.bounds: tuple[
            tuple[int | float | None, int | float | None], ...
        ] = bounds
        self.support: tuple[int | float, int | float] = support
        self.parameter_names: list[str] = parameter_names
        self.param_map: dict[str, int] = param_map
        self.plot_x_scale = plot_x_scale
        self.y_ticks = DEFAULT_Y_TICKS if y_ticks is None else y_ticks
        self.supports_mpp: bool = True
        # For distributions whose support is data-dependent (declared as
        # NaN, e.g. the 4-parameter Beta), these give the indices of the
        # parameters that supply the left and right support bounds once
        # the model is fitted. The default ``(0, 1)`` matches the legacy
        # behaviour used by ``Uniform``.
        self.support_param_index: tuple[int, int] = (0, 1)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "name" and isinstance(value, str):
            value = self._name_of_its_own(value)
        super().__setattr__(name, value)
        if name == "__class__":
            # (a copy of one of ours that is made one of the user's)
            self._named_by_its_law()

    def _law_was_put(self) -> None:
        self._named_by_its_law()

    def _whole(self) -> None:
        super()._whole()
        self._named_by_its_law()

    def _named_by_its_law(self) -> None:
        """Give a law whose functions were changed after it was named another
        name, where it has that of one of the package's, and that one back
        where they are the family's again. (Not warned of, as where a law is
        given the name of ours.)"""
        held = vars(self).get("name")
        if not isinstance(held, str):
            return
        name = held.removesuffix(_CHANGED)
        if (_ours(type(self)) and name == held) or not name_is_ours(name):
            return
        changed = changes_law(type(self), _LAW)
        named = f"{name}{_CHANGED}" if changed else name
        if named != held:
            vars(self)["name"] = named

    def _name_of_its_own(self, name: str) -> str:
        """``name``, or another where it is that of a distribution of the
        package which this one is not, being of another family or changing
        the law: the package knows its own laws by their names."""
        if _ours(type(self)) or not name_is_ours(name):
            return name
        import surpyval

        if changes_law(type(self), _LAW):
            why, named = "this one has another law", f"{name}{_CHANGED}"
        elif type(getattr(surpyval, name)) is not family_of(self):
            family = family_name(self)
            why, named = f"this one is a {family}", f"{name} (a {family})"
        else:
            return name
        warnings.warn(
            f"{name!r} is the name of a distribution of SurPyval, and {why}: "
            f"it is named {named!r}. Give it a name of its own.",
            stacklevel=caller_stacklevel(),
        )
        return named

    def random(
        self,
        size: int | tuple[int, ...],
        *params: Any,
        random_state: Any = None,
    ) -> Any:
        r"""

        Draws random samples from the distribution in shape `size`, using
        the inverse transform method with the distribution's quantile
        function.

        Parameters
        ----------

        size : integer or tuple of positive integers
            Shape or size of the random draw
        params : numpy array or scalar
            The parameters of the distribution
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a reproducible draw of its own, which
            neither depends on nor advances numpy's global stream (an int
            is ``np.random.default_rng(seed)``). ``None`` (the default)
            draws from numpy's global stream, so ``np.random.seed``
            reproduces it.

        Returns
        -------

        random : scalar or numpy array
            Random values drawn from the distribution in shape `size`

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> Weibull.random(5, 3, 4)
        array([2.57122697, 3.18730986, 0.31024877, 2.32381059, 1.89352939])
        >>> Weibull.random(3, 3, 4, random_state=1).round(4)
        array([2.7607, 3.9499, 1.8844])
        """
        U = uniform_draws(size, random_state)
        return self.qf(U, *params)

    def isf(self, s: Numeric, *params: Any) -> Any:
        r"""The inverse survival function: the time at which the survival
        function is ``s`` (scipy's name), ``qf(1 - s)`` without rounding
        ``1 - s``.

        Far in the upper tail ``qf`` cannot be asked for the time: ``1 -
        s`` rounds to 1 once ``s`` is below 1.1e-16. ``isf`` takes ``s``
        itself, so ``isf(sf(t))`` gives back ``t`` deep in the tail. A
        distribution with a closed form has its own; the others solve
        ``log_sf(x) = log(s)`` (a discrete one: the smallest point of its
        support with ``sf(k) <= s``). ``isf(1)`` is the start of the
        support and ``isf(0)`` its end.

        Examples
        --------
        >>> from surpyval import Weibull, Gamma
        >>> Weibull.isf(1e-300, 10, 2).round(4)
        np.float64(262.8261)
        >>> t = Gamma.isf(1e-200, 2.5, 0.5)
        >>> float(Gamma.sf(t, 2.5, 0.5))
        1e-200
        """
        s = onp.asarray(s, dtype=float)
        out = (_isf_discrete if self.discrete else _isf_continuous)(
            self, onp.atleast_1d(s), params
        )
        return out.reshape(s.shape)[()]

    isf = _array_inputs(isf)

    def log_df(self, x: npt.NDArray, *params: Any) -> Any:
        r"""Log of the density, :math:`\ln f(x) = \ln h(x) - H(x)` (the
        log of the mass :math:`P(T = x)` for a discrete distribution).

        Used by the likelihood; many distributions override it with a
        closed form that stays finite where ``df`` itself underflows.

        Where the cumulative hazard is infinite (far in a tail whose
        hazard grows without bound) it is -inf, not ``inf - inf`` (#561).
        """
        H = self.Hf(x, *params)
        gone = H == np.inf
        if not np.any(gone):
            return np.log(self.hf(x, *params)) - H
        with np.errstate(invalid="ignore"):
            return np.where(gone, -np.inf, np.log(self.hf(x, *params)) - H)

    def log_sf(self, x: Numeric, *params: Any) -> Any:
        r"""Log of the survival function, :math:`\ln R(x) = -H(x)`."""
        return -self.Hf(x, *params)

    def log_ff(self, x: Numeric, *params: Any) -> Any:
        r"""Log of the CDF, :math:`\ln F(x) = \ln(1 - e^{-H(x)})`,
        computed with ``expm1`` so it stays accurate where :math:`F` is
        small."""
        return np.log(-np.expm1(-self.Hf(x, *params)))

    def mrl(self, x: Numeric, *params: Any) -> Any:
        r"""
        Mean residual life: the expected remaining life of a unit that
        has survived to ``x``,

        .. math::
            \mathrm{MRL}(x) = E[T - x \mid T > x]
            = \frac{1}{R(x)} \int_x^\infty R(u)\, du ,

        so ``mrl(0)`` of a lifetime is its mean, and below the support's
        start ``mrl(x) = mean - x``. It is in closed form for the
        Exponential (``1 / failure_rate``, memoryless), the Weibull (an
        upper incomplete gamma function) and the LogLogistic (an
        incomplete beta function); otherwise it is the
        integral of the conditional survival :meth:`cs`, finite far in
        the tail where ``R(x)`` underflows, or for a discrete
        distribution the sum over the integers. Infinite where the mean
        is; ``nan`` at or past a finite end of the support (no unit
        survives to it) and for a missing ``x``.

        Parameters
        ----------

        x : numpy array or scalar
            The ages survived to
        *params : numpy array like or scalar
            The parameters of the distribution, in the order given by
            its ``parameter_names``

        Returns
        -------

        mrl : scalar or numpy array
            The mean residual life at each ``x``, shaped as ``x``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> Weibull.mrl([0, 5, 10, 20], 10, 2).round(4)
        array([8.8623, 5.4564, 3.7894, 2.2634])
        >>> Weibull.mean(10, 2).round(4)
        np.float64(8.8623)
        """
        xa = np.asarray(x, dtype=float)
        flat = onp.atleast_1d(onp.asarray(xa, dtype=float)).ravel()
        params = tuple(float(p) for p in params)
        out = onp.full(flat.shape, onp.nan)
        mean = float(self.mean(*params))
        lo, hi = self._support_edges(*params)
        inside = ~onp.isnan(flat) & (flat < hi)
        if mean == onp.inf:
            out[inside] = onp.inf
        elif onp.isfinite(mean) and inside.any():
            if self.discrete:
                out[inside] = discrete_mrl(self, flat[inside], mean, *params)
            else:
                below = inside & (flat <= lo)
                out[below] = mean - flat[below]
                rest = inside & ~below
                if rest.any():
                    out[rest] = self._mrl_inside(flat[rest], *params)
        return out.reshape(xa.shape)[()]

    def _mrl_inside(self, x: Any, *params: Any) -> Any:
        """The mean residual life at the points ``x`` (an array), each
        strictly inside the support of a continuous distribution with a
        finite mean (see :meth:`mrl`): the integral, unless the
        distribution has a closed form."""
        return continuous_mrl(self, x, *params)

    def cs(self, x: Numeric, given: Numeric, *params: Any) -> Any:
        r"""

        Conditional survival function: the probability of surviving a
        further ``x`` given survival to ``given`` already.

        .. math::
            R(x, given) = \frac{R(x + given)}{R(given)}
            = e^{-(H(x + given) - H(given))}

        It is computed from the cumulative hazard, the second form, so it
        stays exact where :math:`R(given)` underflows to 0 far in the
        upper tail (the ratio was ``nan`` there); it is ``nan`` only
        where :math:`H(given)` is itself infinite. This is the definition
        for every distribution, so it lives here rather than being
        restated on each one. ``Exponential`` overrides it because the
        exponential is memoryless and :math:`R(x, given) = R(x)`, which is
        both cheaper and free of the cancellation the difference suffers
        in the far tail.

        .. versionchanged:: 0.24
           From the cumulative hazard, so finite where ``sf(given)``
           underflows (#660).

        .. versionchanged:: 0.22
           The time already survived is ``given`` (it was ``X``), the
           name the regression models' ``sf_tvc(..., given=)`` uses.

        .. versionchanged:: 0.23
           ``X`` is removed.

        Parameters
        ----------

        x : numpy array or scalar
            The additional time to survive, measured from ``given``
        given : numpy array or scalar
            The time already survived
        *params : numpy array like or scalar
            The parameters of the distribution, in the order given by
            its ``parameter_names``

        Returns
        -------

        cs : scalar or numpy array
            The value(s) of the conditional survival function.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Weibull.cs(x, 5, 3, 4)
        array([2.52537548e-04, 3.00394073e-10, 2.45288508e-19, 1.48999440e-32,
               5.42544000e-51])

        Far in the tail, where the survival to ``given`` underflows:

        >>> Weibull.sf(1000, 100, 3)
        np.float64(0.0)
        >>> round(float(Weibull.cs(1, 1000, 100, 3)), 6)
        0.049638
        """
        x = np.asarray(x, dtype=float)
        given = np.asarray(given, dtype=float)
        H_given = self.Hf(given, *params)
        with np.errstate(invalid="ignore"):
            out = np.exp(H_given - self.Hf(x + given, *params))
        return np.where(np.isinf(H_given), np.nan, out)[()]

    def _plot_x_bounds(self, x: npt.NDArray, params: Any) -> Any:
        """Return (x_scale_min, x_scale_max) for probability plots.

        Returns None to auto-compute the bounds from the data.
        """
        return None

    @_check_x_not_empty
    def ll_observed(self, x: npt.NDArray, n: npt.NDArray, *params: Any) -> Any:
        *dist_params, gamma, f0, p = params
        if f0 == 0:
            # Not zero-inflated; x == 0 is an ordinary observation.
            zero_weight = 0
            non_zero_mask = np.full(x.shape, True)
        else:
            # The zero-inflation mass sits at x == 0 in observed time,
            # so the mask must be taken before the offset shift
            n_zeros = np.sum(n[x == 0])
            zero_weight = n_zeros * np.log(f0) if n_zeros != 0 else 0
            non_zero_mask = x != 0
        x = x - gamma
        N = np.sum(n[non_zero_mask])
        return (
            (
                n[non_zero_mask] * self.log_df(x[non_zero_mask], *dist_params)
            ).sum()
            + zero_weight
            + N * np.log(p - f0)
        )

    def _shifted_censored(self, x: npt.NDArray, gamma: Any) -> Any:
        """A censored time ``x`` less the offset ``gamma``, held at the
        support's lower edge: a right-censored time (or, with zero
        inflation, a left-censoring time) below the offset does not cap it
        (``parametric._offset_upper``, #633), and there the survival
        function is 1 and the CDF 0 -- the edge's values, which a family's
        own functions give below it but a custom cumulative hazard need
        not (``(x / alpha) ** beta`` is NaN for a negative ``x``)."""
        x = x - gamma
        lo = float(self.support[0])
        if np.isfinite(lo):
            x = np.maximum(x, lo)
        return x

    @_check_x_not_empty
    def ll_right_censored(
        self, x: npt.NDArray, n: npt.NDArray, *params: Any
    ) -> Any:
        *dist_params, gamma, f0, p = params
        early = x < 0
        x = self._shifted_censored(x, gamma)
        if unboxed(f0) != 0 and np.any(early):
            # (the mass at 0 is still ahead of a unit seen before 0)
            F = self.ff(x, *dist_params)
            mass = np.where(early, 0.0, 1.0)
            dead = f0 * mass + (p - f0) * F
            few = unboxed(1.0 - dead) < FEW_DIGITS
            if not np.any(few):
                return np.sum(n * np.log1p(-dead))
            alive = 1.0 - dead
        elif p == 1:
            return np.sum(n * (np.log1p(-f0) + self.log_sf(x, *dist_params)))
        else:
            alive = 1 - f0 - (p - f0) * self.ff(x, *dist_params)
            few = unboxed(alive) < FEW_DIGITS
            if not np.any(few):
                return np.sum(n * np.log(alive))

        def log_sf(at: Any) -> Any:
            return self.log_sf(at, *dist_params)

        return np.sum(n * log_alive(alive, few, log_sf, x, early, f0, p))

    @_check_x_not_empty
    def ll_left_censored(
        self, x: npt.NDArray, n: npt.NDArray, *params: Any
    ) -> Any:
        *dist_params, gamma, f0, p = params
        mass = np.where(x < 0, 0.0, 1.0)
        x = self._shifted_censored(x, gamma)
        if f0 == 0:
            # No zero-inflation: F_mix = p * F, so the numerically stable
            # log_ff path applies (the branch was inverted as ``f0 == 1``,
            # which never occurs, #256).
            return np.sum(n * self.log_ff(x, *dist_params)) + n.sum() * np.log(
                p
            )
        else:
            # (before 0 the mass has not arrived)
            F = self.ff(x, *dist_params)
            return np.sum(n * np.log(f0 * mass + (p - f0) * F))

    @_check_x_not_empty
    def ll_interval_or_truncated(
        self,
        xl: npt.NDArray,
        xr: npt.NDArray,
        n: npt.NDArray,
        *params: Any,
    ) -> Any:
        """
        Log probability of falling inside each window ``(xl, xr]``.

        An infinite bound is replaced by its analytic limit rather than
        handed to the CDF. ``np.where`` selects the *value* correctly but
        evaluates both branches, so ``ff(inf)`` was still taped by
        autograd, and its nan derivative then propagated through the
        selection regardless of which side was chosen. The objective was
        right and the gradient was nan.

        The consequence was not subtle. Every singly-truncated fit lost
        all three gradient optimisers -- BFGS and Newton-CG each failed
        after a single evaluation and TNC burned its whole 1000
        evaluation budget -- leaving Nelder-Mead to finish derivative
        free. A Weibull that fits in 0.014s took 1.36s, and a ``tl`` of 0
        (a no-op, since ``F(0) = 0``) cost exactly the same as a real
        truncation, which is what gives the cause away. Windows with
        *both* bounds finite were always fast, because no infinity ever
        reached the tape.

        The infinity is substituted out of the *argument* before the CDF
        sees it, so a single vectorised call covers every row whatever
        its pattern of bounds. The outer ``np.where`` then selects
        between two values that are both already finite, which is safe.

        The stand-in cannot be an arbitrary constant. Zero looks natural
        and is wrong: a Weibull with ``beta < 1`` has an unbounded
        density derivative at the origin, so ``ff(0)`` would swap one nan
        gradient for another. Reusing a bound that is genuinely present
        keeps the stand-in inside the support and at the data's own
        magnitude. Its value never reaches the result -- ``np.where``
        discards it -- only its derivative has to be finite.

        Probabilities come from the mixture CDF
        ``F_mix(t) = f0 + (p - f0) * F0(t)``: with no right bound the
        window probability is the mixture survival ``1 - F_mix(tl)``,
        which includes the never-failing mass ``1 - p``. The old
        ``(p - f0) * (1 - F0(tl))`` form made the LFP plus
        left-truncation likelihood unbounded (#269). For finite-bound
        intervals the ``f0`` terms cancel, so plain fits are unchanged.

        The work is split in two: ``_window_inputs``, which depends on
        the data alone (and on the support), and
        ``_window_log_likelihood``, which evaluates the functions. The
        likelihood-ratio searches keep the first and call the second with
        the functions unwrapped (#602).
        """
        *dist_params, gamma, f0, p = params
        if len(n) == 0:
            return 0.0
        windows = self._window_inputs(xl, xr, gamma, dist_params)
        return self._window_log_likelihood(
            windows,
            n,
            dist_params,
            (gamma, f0, p),
            (self.ff, self.log_sf, self.log_ff),
        )

    def _window_inputs(
        self, xl: npt.NDArray, xr: npt.NDArray, gamma: Any, dist_params: Any
    ) -> tuple:
        """The data's part of :meth:`ll_interval_or_truncated` for the
        windows ``(xl, xr]``: ``(xl, xr, lo_finite, hi_finite,
        lo_evaluated, xl_safe, xr_safe)``, which bounds are finite, which
        lower bounds are evaluated (above the support's lower edge), and
        the bounds with a stand-in where they are not. They depend on the
        parameters only through the support's edges (the Uniform's)."""
        lo_finite = np.isfinite(xl)
        hi_finite = np.isfinite(xr)
        # A lower bound at or below the support's lower edge (a ``tl`` of
        # 0 for a lifetime distribution) is a CDF of exactly 0, so it is
        # taken as 0 rather than evaluated: its value is the same, but
        # the formula's second derivative there is nan (``0 * log 0`` in
        # a Weibull's), which sent the fit's covariance to the numerical
        # Hessian, 45% of a left-truncated Weibull fit at 1e5 rows.
        lo_evaluated = lo_finite
        stand_in = 1.0
        if not self.discrete:
            edge, top = self._support_edges(*dist_params)
            if np.isfinite(edge):
                lo_evaluated = lo_finite & (xl - unboxed(gamma) > edge)
                # Inside the support, should no bound be left to stand in
                stand_in = (
                    0.5 * (edge + top) if np.isfinite(top) else edge + 1.0
                ) + float(unboxed(gamma))

        # ``xl`` and ``xr`` are data, never traced, so this substitution
        # is invisible to autograd -- it only changes what the CDF is
        # asked to evaluate.
        present = np.concatenate([xl[lo_evaluated], xr[hi_finite]])
        if present.size:
            stand_in = float(present[0])
        xl_safe = np.where(lo_evaluated, xl, stand_in)
        xr_safe = np.where(hi_finite, xr, stand_in)
        return xl, xr, lo_finite, hi_finite, lo_evaluated, xl_safe, xr_safe

    def _window_log_likelihood(
        self,
        windows: tuple,
        n: npt.NDArray,
        dist_params: Any,
        extra: tuple,
        fns: tuple[Callable[..., Any], ...],
    ) -> Any:
        """The log-likelihood of :meth:`ll_interval_or_truncated`, from
        its windows' inputs (``_window_inputs``), the counts ``n``, the
        distribution's parameters, its ``(gamma, f0, p)`` and the
        functions ``(ff, log_sf, log_ff)`` it evaluates, each called as
        ``f(x, *dist_params)``: the counts times
        :meth:`_window_log_probs`."""
        return np.sum(
            n * self._window_log_probs(windows, dist_params, extra, fns)
        )

    def _window_log_probs(
        self,
        windows: tuple,
        dist_params: Any,
        extra: tuple,
        fns: tuple[Callable[..., Any], ...],
    ) -> Any:
        """Each window's log probability for
        :meth:`_window_log_likelihood`, row by row (``MixtureModel`` takes
        its components' windows from here too). A window with no mass at
        all is ``log 0``."""
        xl, xr, lo_finite, hi_finite, lo_evaluated, xl_safe, xr_safe = windows
        rows = len(xl)
        gamma, f0, p = extra
        ff, log_sf, log_ff = fns
        # The zero-inflation mass ``f0`` sits at 0 in observed time (see
        # ``ll_observed``), so ``F_mix`` includes it only from 0 on: below
        # 0 nothing has failed, and a window opening below 0 contains the
        # mass. Counting it at a ``tl`` of -1 made a no-op truncation
        # divide by ``1 - f0``, and f0 ran to 1 (#548). A window that
        # opens *at* 0 holds the mass too: an interval ``[0, t]`` says
        # "failed by t", perhaps at 0, the same as left censoring at
        # ``t`` (``f0 + (p - f0) F(t)``), and a ``tl`` of 0 is no
        # truncation, as in the zero-inflated regression (Moulton &
        # Halsey 1995; Braekers & Grouwels 2016). So the lower bound
        # counts the mass only when it is above 0. (With ``f0 = 0`` this
        # is the same arithmetic as before.)
        upper = np.where(
            hi_finite,
            f0 * (xr >= 0) + (p - f0) * ff(xr_safe - gamma, *dist_params),
            1.0,
        )
        lower = np.where(
            lo_finite,
            f0 * (xl > 0)
            + (p - f0)
            * np.where(lo_evaluated, ff(xl_safe - gamma, *dist_params), 0.0),
            0.0,
        )
        window = np.maximum(upper - lower, 0.0)

        # With a limited share or zero inflation, a window is that share of
        # units, ``p - f0``, times the window of the distribution alone,
        # plus the masses it holds (``log_share_of_window``). It is taken
        # so where the difference has lost some half of its digits: the
        # two ends next to 1, or both next to 0 or to ``f0``. A LogNormal's
        # with a share, truncated on both sides, had a deviance of 0.53
        # for 37 far from the data, and the searches took that for a
        # better fit; a window that is 0 makes the likelihood infinite.
        few = unboxed(window) < np.maximum(FEW_DIGITS * unboxed(upper), _TINY)
        if unboxed(f0) != 0 or unboxed(p) != 1:
            if not np.any(few):
                return np.log(window)
            # (one of these windows stands in for each of the others)
            at = np.where(few, np.arange(rows), np.flatnonzero(few)[0])
            alone = self._window_log_probs(
                tuple(part[at] for part in windows),
                dist_params,
                (gamma, 0.0, 1.0),
                fns,
            )
            shared = log_share_of_window(alone, xl[at], xr[at], f0, p)
            return np.where(few, shared, np.log(np.where(few, 1.0, window)))
        # In the upper tail ``F(l) - F(r)`` is a difference of two numbers
        # near 1, and once ``F(l)`` rounds to 1 it is 0: a left-truncated
        # LogNormal at mu = -5 had a log-likelihood of +inf, where it is
        # -23.73 (#412). Where ``F(l) > 1/2`` the window is taken from the
        # survival function in log space instead,
        # ``log S(l) + log(1 - S(r) / S(l))``, exact however small S is.
        # Each form is evaluated only where it is used (a stand-in
        # elsewhere), so the other cannot put a NaN into the gradient.
        # (A discrete distribution's only where digits are lost: it is the
        # slower of the two there, for a few rows as a rule.)
        upper_tail = lo_finite & (unboxed(lower) > 0.5)
        if self.discrete:
            upper_tail = upper_tail & few
        # In the lower tail the difference keeps its digits, but the CDFs
        # themselves underflow: a window below the smallest normal float
        # has lost them, and at 0 its log is -inf (a truncation window
        # whose log is then -inf - -inf, NaN). There it is taken in log
        # space from ``log_ff``, ``log F(r) + log(1 - F(l) / F(r))``
        # (#594). Only such windows: elsewhere nothing changes.
        lower_tail = hi_finite & ~upper_tail & (unboxed(window) < _TINY)
        if np.any(lower_tail):
            return self._log_windows(
                xl_safe - gamma,
                xr_safe - gamma,
                (lo_evaluated, hi_finite, upper_tail, lower_tail),
                window,
                dist_params,
                (log_sf, log_ff),
            )
        if not np.any(upper_tail):
            return np.log(window)
        in_tail = float(xl[upper_tail][0])
        log_sl = log_sf(
            np.where(upper_tail, xl_safe, in_tail) - gamma, *dist_params
        )
        log_sr = np.where(
            upper_tail & hi_finite,
            log_sf(
                np.where(upper_tail & hi_finite, xr_safe, in_tail) - gamma,
                *dist_params,
            ),
            -np.inf,
        )
        tail = log_sl + log1mexp(np.maximum(log_sl - log_sr, 0.0))
        body = np.log(np.where(upper_tail, 1.0, window))
        return np.where(upper_tail, tail, body)

    def _log_windows(
        self,
        xl: npt.NDArray,
        xr: npt.NDArray,
        masks: tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray],
        window: Any,
        dist_params: Any,
        fns: tuple[Callable[..., Any], Callable[..., Any]],
    ) -> Any:
        """The log of each window's probability for
        :meth:`ll_interval_or_truncated` where some are in the lower tail:
        ``xl`` and ``xr`` its bounds (stand-ins where absent, the offset
        taken off), ``masks`` its ``(lo_evaluated, hi_finite, upper_tail,
        lower_tail)``, ``window`` the plain differences and ``fns`` the
        ``(log_sf, log_ff)`` to evaluate. The upper tail is taken from
        ``log_sf`` as there, the lower from ``log_ff``, and a lower-tail
        window with no mass at all (``F(r) = 0``) stays ``log 0``."""
        lo_evaluated, hi_finite, upper_tail, lower_tail = masks
        log_sf, log_ff = fns
        # A stand-in for the rows outside the tail, taken off the traced
        # bounds: with an offset they carry ``gamma``, and ``float`` of
        # a traced value raised a TypeError mid-search (#622)
        in_low = float(unboxed(xr)[lower_tail][0])
        log_fr = log_ff(np.where(lower_tail, xr, in_low), *dist_params)
        with_l = lower_tail & lo_evaluated
        log_fl = np.where(
            with_l,
            log_ff(np.where(with_l, xl, in_low), *dist_params),
            -np.inf,
        )
        low = lower_tail & np.isfinite(unboxed(log_fr))
        d = np.where(low, log_fr - log_fl, 1.0)
        out = np.where(
            low,
            np.where(low, log_fr, 0.0) + log1mexp(np.maximum(d, 0.0)),
            np.log(np.where(upper_tail | low, 1.0, window)),
        )
        if not np.any(upper_tail):
            return out
        in_tail = float(unboxed(xl)[upper_tail][0])
        log_sl = log_sf(np.where(upper_tail, xl, in_tail), *dist_params)
        log_sr = np.where(
            upper_tail & hi_finite,
            log_sf(
                np.where(upper_tail & hi_finite, xr, in_tail), *dist_params
            ),
            -np.inf,
        )
        tail = log_sl + log1mexp(np.maximum(log_sl - log_sr, 0.0))
        return np.where(upper_tail, tail, out)

    def _log_likelihood(
        self, data: SurpyvalData, *params: Any, hr: float = 1.0
    ) -> Any:
        """The log-likelihood of ``data`` at ``(*dist_params, gamma, f0,
        p)``; with a known hazard ratio ``hr`` other than 1, that of the
        model whose survival is this one's raised to ``hr``
        (:meth:`_log_likelihood_hr`)."""
        if hr != 1:
            return self._log_likelihood_hr(data, params, hr)
        windows = self.ll_interval_or_truncated(
            data.tl_unique, data.tr_unique, data.n_t_unique, *params
        )
        if is_huge(windows):
            ways = self._steep_windows(data, params, hr)
            if ways is not None:
                return self._ll_given_windows(data, ways, params, hr)
        return (
            self.ll_observed(data.x_o, data.n_o, *params)
            + self.ll_right_censored(data.x_r, data.n_r, *params)
            + self.ll_left_censored(data.x_l, data.n_l, *params)
            + self.ll_interval_or_truncated(
                data.x_il, data.x_ir, data.n_i, *params
            )
            - windows
        )

    def _steep_windows(
        self, data: SurpyvalData, params: tuple, hr: float
    ) -> npt.NDArray | None:
        """How the rows of each window (of ``data.x_tl``) are taken where
        some have next to no chance (``_since_entry``), or ``None`` where
        none has. With a limited share a unit in a window that does not end is
        alive at its entry with at least the chance never to fail; one that
        fails by its window's end is of the share that does, in its row as in
        its window. (At a share of 1 to the last digit all can fail, and the
        search has no slope in the share.)"""
        *dist_params, gamma, f0, p = params
        if self.discrete:
            return None
        shift, zeros = float(unboxed(gamma)), float(unboxed(f0)) != 0
        own = [unboxed(v) for v in dist_params]

        def log_sf(x: npt.NDArray, of: npt.NDArray) -> Any:
            return hr * unboxed(self.log_sf(x - shift, *own))

        def log_ff(x: npt.NDArray, of: npt.NDArray) -> Any:
            return unboxed(self.log_ff(x - shift, *own))

        def ways(entry: npt.NDArray, end: npt.NDArray) -> npt.NDArray:
            entry, end = onp.asarray(entry), onp.asarray(end)
            # (a mass of zeros is behind one that entered after 0, and in a
            # window that begins before it)
            behind = (entry > 0) | (not zeros)
            # (the units that never fail are outside a window that ends)
            all_fail = (float(unboxed(p)) == 1) | onp.isfinite(end)
            alive = behind & (entry > shift) & all_fail
            return ways_of(entry, end, log_sf, log_ff, (alive, behind))

        if not ways(data.tl_unique, data.tr_unique).any():
            return None
        return ways(data.x_tl, data.x_tr)

    def _ll_given_windows(
        self, data: SurpyvalData, ways: npt.NDArray, params: tuple, hr: float
    ) -> Any:
        """:meth:`_log_likelihood` with the rows that their windows' ``ways``
        take given those windows."""
        from ._far_windows import ll_far_out
        from .fitters.concave import family_of

        *own, gamma, _, _ = params
        ll: Any = None
        counts = (data.n_o, data.n_r, data.n_l, data.n_i)
        if not any(isinstance(v, ArrayBox) for v in (*params, *counts)):
            # (no slope is asked for, in the counts neither)
            ll = ll_far_out(data, ways, family_of(self), tuple(own), gamma, hr)

        def log_sf(x: Any, of: npt.NDArray) -> Any:
            return hr * self.log_sf(x - gamma, *own)

        def log_ff(x: Any, of: npt.NDArray) -> Any:
            # (asked for where next to none have failed: with a hazard ratio
            # that is as many times the chance)
            return np.log(hr) + self.log_ff(x - gamma, *own)

        def log_df(x: Any, of: npt.NDArray) -> Any:
            power = (hr - 1.0) * self.log_sf(x - gamma, *own) if hr != 1 else 0
            return np.log(hr) + self.log_df(x - gamma, *own) + power

        def hf(x: Any, of: npt.NDArray) -> Any:
            return hr * self.hf(x - gamma, *own)

        start = float(self.support[0])
        start = (
            start + float(unboxed(gamma)) if np.isfinite(start) else -np.inf
        )
        if ll is None:
            life = Life(log_df, log_sf, log_ff, hf)
            ll = ll_given_windows(data, ways, life, start)
        rest: Any = without(data, ways)
        if not len(rest.truncated_mask):
            return ll
        # (not a family's own, which can ask for the rows as they were given)
        return ll + ParametricFitter._log_likelihood(
            self, rest, *params, hr=hr
        )

    def _neg_ll_func(
        self, data: SurpyvalData, *params: Any, hr: float = 1.0
    ) -> Any:
        return -self._log_likelihood(data, *params, hr=hr)

    def _log_sf_mix(
        self, y: Any, dist_params: Any, extra: tuple, mass: Any
    ) -> Any:
        """``log R(y)`` of the model at ``extra = (gamma, f0, p)`` without
        its hazard ratio: ``log(1 - f0 [mass] - (p - f0) F(y - gamma))``,
        with the zero-inflation mass ``f0`` counted where ``mass`` is
        true. From ``log_sf`` where ``p = 1``, precise in the upper
        tail, and where so few are alive that 1 less that has lost its
        digits (``log_alive``); a continuous distribution's time is held at
        its support's lower edge, where ``R`` is 1."""
        gamma, f0, p = extra
        y = y - gamma
        if not self.discrete:
            lo = float(self.support[0])
            if np.isfinite(lo):
                y = np.maximum(y, lo)
        if unboxed(p) == 1 and unboxed(f0) == 0:
            return self.log_sf(y, *dist_params)
        if unboxed(p) == 1:
            return np.where(
                mass,
                np.log1p(-f0) + self.log_sf(y, *dist_params),
                np.log1p(-(1 - f0) * self.ff(y, *dist_params)),
            )
        dead = f0 * mass + (p - f0) * self.ff(y, *dist_params)
        few = unboxed(1.0 - dead) < FEW_DIGITS
        if not np.any(few):
            return np.log1p(-dead)
        return log_alive(
            1.0 - dead,
            few,
            lambda at: self.log_sf(at, *dist_params),
            y,
            ~np.asarray(mass, dtype=bool),
            f0,
            p,
        )

    def _log_windows_hr(
        self,
        xl: npt.NDArray,
        xr: npt.NDArray,
        dist_params: Any,
        extra: tuple,
        hr: float,
    ) -> Any:
        """``log(R(l) ** hr - R(r) ** hr)`` for each window ``(l, r]``:
        ``hr log R(l) + log(1 - exp(-hr (log R(l) - log R(r))))``, exact
        however small either is. An infinite bound is its limit (``log R``
        0 below, ``-inf`` above), with a finite stand-in evaluated in its
        place so that autograd sees no infinity. The mass ``f0`` at 0 is
        inside a window opening below 0 or at it, as in
        :meth:`_window_log_likelihood`."""
        lo_finite = np.isfinite(xl)
        hi_finite = np.isfinite(xr)
        present = np.concatenate([xl[lo_finite], xr[hi_finite]])
        stand_in = float(present[0]) if present.size else 1.0
        xl_safe = np.where(lo_finite, xl, stand_in)
        xr_safe = np.where(hi_finite, xr, stand_in)
        log_l = np.where(
            lo_finite,
            self._log_sf_mix(xl_safe, dist_params, extra, xl > 0),
            0.0,
        )
        log_r = np.where(
            hi_finite,
            self._log_sf_mix(xr_safe, dist_params, extra, xr >= 0),
            -np.inf,
        )
        d = np.maximum(log_l - log_r, 0.0)
        # With a share or zeros ``R`` ends at the units that never fail, and
        # far out ``d`` is the difference of two logs that share their
        # digits. There it is taken from the window's own probability, the
        # share ``q`` of ``R(l)``: ``1 - (1 - q) ** hr`` is
        # ``hr q (1 - (hr - 1) q / 2)`` for so small a ``q``.
        few = unboxed(d) < FEW_DIGITS
        if np.any(few) and (unboxed(extra[1]) != 0 or unboxed(extra[2]) != 1):
            log_window = self._window_log_probs(
                self._window_inputs(xl, xr, extra[0], dist_params),
                dist_params,
                extra,
                (self.ff, self.log_sf, self.log_ff),
            )
            log_q = log_window - log_l
            near = hr * log_l + np.log(hr) + log_q
            near = near - 0.5 * (hr - 1.0) * np.exp(log_q)
            out = hr * log_l + log1mexp(hr * np.where(few, 1.0, d))
            return np.where(few, near, out)
        return hr * log_l + log1mexp(hr * d)

    def _log_likelihood_hr(
        self, data: SurpyvalData, params: tuple, hr: float
    ) -> Any:
        """The log-likelihood with a known hazard ratio ``hr``: the
        model's survival is ``R ** hr``, ``R`` this distribution's at
        ``params = (*dist_params, gamma, f0, p)``. An exact observation
        has the density ``hr f R ** (hr - 1)`` (the mass at 0 ``1 - (1 -
        f0) ** hr``, or its share of those alive at 0 where some fail
        before; a discrete point the window ``(k - 1, k]``), a
        right-censored one ``R ** hr``, a left-censored one ``1 - R **
        hr``, a window ``R(l) ** hr - R(r) ** hr``, and the truncation
        divides by its window's."""
        *dist_params, gamma, f0, p = params
        extra = (gamma, f0, p)
        ll = 0.0
        x, n = data.x_o, data.n_o
        if len(n):
            if self.discrete:
                ll = ll + np.sum(
                    n
                    * self._log_windows_hr(x - 1.0, x, dist_params, extra, hr)
                )
            else:
                at0 = (x == 0) if unboxed(f0) != 0 else np.zeros(len(x), bool)
                if np.any(at0):
                    alive = 1.0
                    if unboxed(gamma) < 0:
                        # (some have failed before the mass)
                        F = self.ff(np.array([0.0]) - gamma, *dist_params)[0]
                        alive = 1.0 - (p - f0) * F
                        ll = ll + np.sum(n[at0]) * hr * np.log(alive)
                    ll = ll + np.sum(n[at0]) * np.log(
                        -np.expm1(hr * np.log1p(-f0 / alive))
                    )
                xs, ns = x[~at0], n[~at0]
                if len(ns):
                    log_r = self._log_sf_mix(xs, dist_params, extra, xs > 0)
                    ll = ll + np.sum(
                        ns
                        * (
                            np.log(hr)
                            + self.log_df(xs - gamma, *dist_params)
                            + np.log(p - f0)
                            + (hr - 1.0) * log_r
                        )
                    )
        x, n = data.x_r, data.n_r
        if len(n):
            ll = ll + np.sum(
                n * hr * self._log_sf_mix(x, dist_params, extra, x >= 0)
            )
        x, n = data.x_l, data.n_l
        if len(n):
            log_r = self._log_sf_mix(x, dist_params, extra, x >= 0)
            ll = ll + np.sum(n * log1mexp(-hr * log_r))
        if len(data.n_i):
            ll = ll + np.sum(
                data.n_i
                * self._log_windows_hr(
                    data.x_il, data.x_ir, dist_params, extra, hr
                )
            )
        if len(data.n_t_unique):
            windows = np.sum(
                data.n_t_unique
                * self._log_windows_hr(
                    data.tl_unique, data.tr_unique, dist_params, extra, hr
                )
            )
            if is_huge(windows):
                ways = self._steep_windows(data, params, hr)
                if ways is not None:
                    return self._ll_given_windows(data, ways, params, hr)
            ll = ll - windows
        return ll

    def _moment(self, n: Any, *params: Any, offset: bool = False) -> Any:
        """The ``n``-th raw moment, used by the method-of-moments fit and
        by ``Parametric.var``.

        With an offset the moment of ``gamma + X`` is the binomial
        expansion of the un-offset raw moments,
        :math:`\\sum_k \\binom{n}{k} \\gamma^{n-k} E[X^k]` -- exactly as
        ``Parametric.moment`` computes it. This used to integrate
        ``x**n * df(x - gamma)`` from ``gamma`` to infinity by quadrature
        even for distributions with closed-form moments, which was both
        slower and, on some machines, tripped ``quad``'s roundoff warning
        (and with it the warnings-as-errors documentation build).
        """
        from scipy.integrate import quad

        if offset:
            gamma = params[0]
            params = params[1::]
            base = [1.0] + [
                float(self._moment(k, *params)) for k in range(1, n + 1)
            ]
            return shifted_moment(gamma, base)
        if hasattr(self, "moment"):
            return self.moment(n, *params)

        def fun(x: Numeric) -> Any:
            return x**n * self.df(x, *params)

        return quad(fun, *self.support)[0]

    def _var(self, *params: Any) -> Any:
        """The variance: a family's own closed form, or here
        :func:`._moments.central_variance`."""
        return central_variance(self, params)

    def _set_support(self, model: Any, offset: bool) -> Any:
        """Resolve and assign the fitted model's support interval.

        For an offset model the left edge is the fitted ``gamma``;
        otherwise each edge comes from the distribution's declared
        support, except a data-dependent (NaN) edge, which is read from
        the fitted parameter the distribution nominates via
        ``support_param_index`` (``a``/``b`` for the uniform and the
        4-parameter Beta).
        """
        if offset:
            left = model.gamma
        elif np.isfinite(self.support[0]):
            left = self.support[0]
        elif self.support[0] == -np.inf:
            left = -np.inf
        elif np.isnan(self.support[0]):
            left = model.params[self.support_param_index[0]]

        if np.isfinite(self.support[1]):
            right = self.support[1]
        elif self.support[1] == np.inf:
            right = np.inf
        elif np.isnan(self.support[1]):
            right = model.params[self.support_param_index[1]]

        model.support = np.array([left, right])

    def _for_params(self, params: Any) -> ParametricFitter:
        """The fitter instance that models ``params``.

        ``self`` for every distribution with a fixed number of
        parameters. A distribution whose parameter count is set by the
        parameters themselves (``Hypoexponential``: one rate per stage)
        overrides this to return an instance with the matching ``k``,
        ``parameter_names`` and ``bounds``, so a model built from a
        serialised dictionary reports the right parameter count.
        """
        return self

    def _given_params(self, params: Any) -> np.ndarray:
        """
        The parameters given to ``from_params`` as a 1-D float array.

        A plain number is taken for a one-parameter distribution
        (``Exponential.from_params(0.01)``); for more parameters it is
        refused, naming how many are needed, as is a list of the wrong
        length.
        """
        names = ", ".join(self.parameter_names)
        # The dtype given is kept (integers stay integers, as they always
        # have in ``params`` and ``to_dict``).
        arr = np.asarray(params)
        if arr.ndim == 0:
            if self.k == 1:
                return arr.reshape(1)
            raise ValueError(
                f"{self.name} takes {self.k} parameters ({names}); got 1 "
                f"number. Pass all {self.k} as a list, e.g. "
                f"{self.name}.from_params([{names}])."
            )
        arr = arr.ravel()
        if arr.size != self.k:
            raise ValueError(
                f"{self.name} takes {self.k} parameter"
                f"{'s' if self.k != 1 else ''} ({names}); got {arr.size}: "
                f"{arr.tolist()}. Pass exactly {self.k}, in that order."
            )
        return arr

    @takes_unit
    def from_params(
        self,
        params: Any,
        gamma: Any = None,
        lfp_p: Any = None,
        f0: Any = None,
        hr: Any = None,
    ) -> Any:
        r"""

        Creating a SurPyval Parametric class with provided parameters.

        Parameters
        ----------

        params : array like or number
            The parameters of the distribution, in the order of its
            ``parameter_names``. A distribution with one parameter
            (``Exponential``, ``Rayleigh``, ...) also takes a plain number.

        gamma : scalar, optional
            offset value for the distribution. If not provided will fit a
            regular, unshifted/not offset, distribution.

        lfp_p : scalar, optional
            The proportion of the population that is susceptible -- the
            proportion that will *ever* die or fail (a limited failure
            population); ``1 - lfp_p`` never fails. If used it must be a
            value between 0 and 1. If None will assume 1, i.e. every unit
            eventually fails. It was ``p`` before v0.23 (#608).

        f0 : scalar, optional
            The proportion of the population that will die or fail at time 0.
            If used it must be a value between 0 and 1. If None will assume 0,
            i.e. no proportion of the population will die or fail at time 0.

        hr : scalar, optional
            The hazard ratio, a finite number above 0: the model's hazard
            is ``hr`` times the hazard it would have without it, at every
            age, so its survival is that model's raised to the power
            ``hr``. It applies outermost, over ``gamma``, ``lfp_p`` and
            ``f0`` (a mass ``f0`` at 0 becomes ``1 - (1 - f0) ** hr``). If
            None, 1: the model as it is. See :doc:`/Hazard Ratio`.

        Returns
        -------

        Parametric
            A parametric model with the parameters provided.


        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 4])
        >>> print(model)
        Parametric SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : given parameters
        Parameters          :
             alpha: 10
              beta: 4
        >>> model = Weibull.from_params([10, 4], gamma=2)
        >>> print(model)
        Parametric SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : given parameters
        Offset (gamma)      : 2
        Parameters          :
             alpha: 10
              beta: 4
        """
        self._whole()
        params = self._given_params(params)

        # A proportion outside [0, 1], or a zero-inflation fraction at or
        # above the proportion that ever fails, is not a distribution:
        # p = 1.5 gave sf(100) = -0.5 and f0 = -0.1 gave ff(0) = -0.1.
        p = lfp_p
        if p is not None and not (0 < p <= 1):
            raise ValueError(
                f"lfp_p, the proportion that ever fails, must be in (0, 1]; "
                f"got {p}"
            )
        if f0 is not None:
            if not (0 <= f0 < 1):
                raise ValueError(
                    f"f0, the proportion failing at time 0, must be in "
                    f"[0, 1); got {f0}"
                )
            if f0 >= (1 if p is None else p):
                raise ValueError(
                    f"f0 ({f0}) must be less than lfp_p ({p}): the "
                    "proportion failing at time 0 is part of the proportion "
                    "that ever fails"
                )
            # The same condition fit(zi=True) applies: the mass f0 sits at
            # 0, which must be where the support starts.
            if self.support[0] != 0:
                raise ValueError(
                    "zero-inflated models can only work with models "
                    "starting at 0"
                )

        # Offsetting only makes sense for a half-line support; a fully
        # unbounded support (Normal) or a data-dependent one whose bounds
        # are themselves estimated (Uniform/Beta4, declared NaN) cannot be
        # offset. This mirrors the ``offsettable`` check in ``fit``.
        if gamma is not None and (
            np.isinf(self.support).all() or np.isnan(self.support).any()
        ):
            detail = f"{self.name} distribution cannot be offset"
            raise ValueError(detail)

        if gamma is not None:
            offset = True
        else:
            offset = False
            gamma = 0

        if p is not None:
            lfp = True
        else:
            lfp = False
            p = 1

        if f0 is not None:
            zi = True
        else:
            zi = False
            f0 = 0

        model = Parametric(self, "given parameters", None, offset, lfp, zi)
        model.gamma = gamma
        model.lfp_p = p
        model.f0 = f0
        if hr is not None:
            from ._hazard_ratio import checked_hr

            model.hr = checked_hr(hr)
        model.params = np.array(params)
        self._set_support(model, offset)

        for i, (low, upp) in enumerate(self.bounds):
            if low is None:
                lower_limit = -np.inf
            else:
                lower_limit = low
            if upp is None:
                upper_limit = np.inf
            else:
                upper_limit = upp

            # (an end is a law too where the family has one there: a fit can
            # return it)
            end = getattr(self, "_law_at_end", None)
            at_end = self.k == 1 and end is not None and params[i] == end
            if not (lower_limit < params[i] < upper_limit or at_end):
                names = ", ".join(self.parameter_names)
                detail = f"Params {names} must be in" f" bounds {self.bounds}"
                raise ValueError(detail)
        self._check_params(params)
        return model

    @takes_unit
    def from_moments(
        self,
        *,
        mean: Any,
        sd: Any = None,
        gamma: Any = None,
    ) -> Any:
        r"""

        The distribution with a given mean and standard deviation, where all
        that is known of the lives is these two numbers.

        It is the same kind of model as that of :meth:`from_params`: without
        data, and so without a likelihood or bounds.

        ``sd`` is the scatter of the lives themselves. It is not the standard
        error of the mean, which says how well the mean is known and is
        smaller by the root of the number of units.

        Two numbers do not say which family is right, and the families differ
        most where it matters, early in life. For a mean of 100 and a
        standard deviation of 40, a tenth have failed by 48.8 for a Weibull,
        53.4 for a Gamma, 56.7 for a LogNormal and 59.9 for a LogLogistic.
        With the lives at hand, fit them.

        Parameters
        ----------

        mean : scalar
            The mean life. Above 0 for a distribution of lives.

        sd : scalar, optional
            The standard deviation of the lives, above 0. A distribution with
            two parameters needs it. One with one parameter (Exponential,
            Rayleigh, Poisson, Geometric) has the standard deviation that its
            mean implies: leave it out.

        gamma : scalar, optional
            A known offset, before which nothing fails. ``mean`` is the mean
            life with it, and the distribution after it has ``mean - gamma``.

        Returns
        -------

        Parametric
            The model, with ``model.mean()`` and ``model.var()`` as given.

        Raises
        ------

        ValueError
            For a family whose parameters two numbers do not fix, or for which
            no formula is known; and where no member has these two, or none
            that a double can hold (a LogLogistic with a standard deviation
            ten million times its mean).

        See Also
        --------
        from_params : A model from the parameters themselves.
        fit : A model from data. ``how="MOM"`` matches the moments of a
            sample (of a LogNormal, those of the logs).

        Notes
        -----
        Weibull, LogLogistic, LogNormal, Gamma, InverseGaussian,
        BirnbaumSaunders (``sd / mean`` below 2.236), Beta (``sd ** 2`` below
        ``mean * (1 - mean)``), Normal, Logistic, Gumbel, GumbelLEV, Uniform,
        NegativeBinomial and BetaGeometric take both numbers. Each has one
        answer: a formula, or for the first two an equation that is solved to
        the last digit.

        Examples
        --------
        >>> from surpyval import Exponential, Weibull
        >>> model = Weibull.from_moments(mean=100, sd=40)
        >>> print(model)
        Parametric SurPyval Model
        =========================
        Distribution        : Weibull
        Fitted by           : given mean and standard deviation
        Parameters          :
             alpha: 112.45635006033727
              beta: 2.695621254807283
        >>> float(model.mean().round(9)), float(model.var().round(9))
        (100.0, 1600.0)
        >>> Exponential.from_moments(mean=50).params.tolist()
        [0.02]
        """
        from ._from_moments import GIVEN_MOMENTS, params_from_moments

        params = params_from_moments(self, mean, sd, gamma)
        model = self.from_params(params, gamma=gamma)
        model.method = GIVEN_MOMENTS
        return model

    @refuses_other_letters()
    def fit_bayes(
        self,
        x: Any = None,
        c: Any = None,
        n: Any = None,
        t: Any = None,
        *,
        priors: Any = None,
        offset: bool = False,
        zi: bool = False,
        lfp: bool = False,
        tl: Any = None,
        tr: Any = None,
        xl: Any = None,
        xr: Any = None,
        fixed: dict[str, float] | None = None,
        method: str = "auto",
        points: int | None = None,
        unit: Any = None,
        w: Any = None,
        importance: bool = False,
    ) -> Any:
        """
        Fit the distribution by Bayes' rule: the prior times the
        likelihood of the data, which is the likelihood ``fit`` uses for
        every kind of censoring and truncation.

        Returns a :class:`~surpyval.bayes.BayesianParametric`, used like
        any model: its ``sf``, ``qf``, ``mean`` and ``random`` are those of
        a new unit's life with the uncertainty in the parameters averaged
        in (the posterior predictive), and ``cri``, ``quantile_cri``,
        ``mean_cri`` and ``param_cri`` give credible intervals. ``fit`` is
        unchanged; all the work is in :mod:`surpyval.bayes`.

        Parameters
        ----------
        x, c, n, t, tl, tr, xl, xr
            The data, as for ``fit``; ``x`` may be a ``SurpyvalData``.
        priors : dict or prior, optional
            ``{parameter name: prior}`` (``surpyval.prior.around``,
            ``between``, ``uniform``, ``flat``, ``fixed`` or any SurPyval
            distribution), a joint prior (``prior.on_quantities``,
            ``prior.from_model``, ``prior.from_data``), or a list of
            these. A parameter given none is flat on its unconstrained
            scale (the log scale for a positive parameter), allowed only
            where the data alone determine it.
        offset, zi, lfp, fixed
            As for ``fit``; ``gamma``, ``f0`` and ``lfp_p`` then need a
            prior or are flat.
        method : {'auto', 'grid', 'conjugate', 'laplace'}, optional
            ``'auto'`` (the default) uses the closed form where one
            applies, else the self-checking grid (1 to 3 free
            parameters), else the Laplace approximation. ``'laplace'`` is
            a normal approximation at the posterior's peak, for any
            number of free parameters, labelled approximate and checked
            against the exact posterior (its Pareto k, in
            ``diagnostics``; a warning where it is poor).
        points : int, optional
            The grid's starting points per parameter.
        importance : bool, optional
            With ``method='laplace'`` (or ``'auto'`` past three free
            parameters), reweight the normal's draws towards the exact
            posterior by Pareto-smoothed importance sampling, where its
            check allows (Pareto k up to 0.7). False by default.
        unit : str, optional
            The unit of the times, as for ``fit``.
        w : None
            Weights are not taken: a ``w`` is refused with a
            ``ValueError`` that says what to use instead (``fit`` with
            ``w``, or counts ``n`` for identical units).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> x = np.r_[2100, 3400, 4050, np.linspace(1500, 6000, 37)]
        >>> c = np.r_[0, 0, 0, np.ones(37)]
        >>> model = sp.Weibull.fit_bayes(
        ...     x, c, priors={"beta": sp.prior.around(2, between=(1.5, 3))})
        >>> model.params.round(2)
        array([1.441299e+04, 2.090000e+00])
        """
        self._whole()
        if w is not None:
            raise self._bayes_weights_refusal("fit_bayes", "w")
        from surpyval.bayes.fitting import fit as _fit

        return _fit(
            self,
            x,
            c,
            n,
            t,
            priors=priors,
            offset=offset,
            zi=zi,
            lfp=lfp,
            tl=tl,
            tr=tr,
            xl=xl,
            xr=xr,
            fixed=fixed,
            method=method,
            points=points,
            unit=unit,
            importance=importance,
        )

    @refuses_other_letters()
    def fit_bayes_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        tl_col: Any = None,
        tr_col: Any = None,
        w_col: Any = None,
        **fit_options: Any,
    ) -> Any:
        """
        :meth:`fit_bayes` on the columns of a ``pandas.DataFrame``, named
        as ``fit_from_df`` names them (``x_col``, ``c_col``, ``n_col``,
        ``xl_col``, ``xr_col``, ``tl_col``, ``tr_col``); every other
        option goes to :meth:`fit_bayes`.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> df = pd.DataFrame({"hours": [100.0, 250, 400],
        ...                    "running": [0, 0, 1]})
        >>> model = sp.Exponential.fit_bayes_from_df(
        ...     df, x_col="hours", c_col="running",
        ...     priors={"failure_rate": sp.Gamma.from_params([2.0, 500.0])})
        >>> model.method
        'conjugate'
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        if w_col is not None:
            raise self._bayes_weights_refusal("fit_bayes_from_df", "w_col")
        from surpyval.bayes.fitting import fit_from_df as _fit_from_df

        return _fit_from_df(
            self,
            df,
            x_col=x_col,
            c_col=c_col,
            n_col=n_col,
            xl_col=xl_col,
            xr_col=xr_col,
            tl_col=tl_col,
            tr_col=tr_col,
            **fit_options,
        )

    def _bayes_weights_refusal(self, method: str, argument: str) -> Any:
        """The refusal of weights given to a Bayesian fit: a
        ``ValueError`` naming the method and the argument, why, and what
        to use instead (principle 2), in place of Python's ``TypeError``
        for an unexpected keyword."""
        import inspect

        from surpyval.utils.weights import BAYES_WHY, WeightedRefusal

        name = self.name
        without = (
            f"call {method} without {argument} (identical units can be "
            "given as counts, n)"
        )
        fit = getattr(self, "fit", None)
        if fit is not None and "w" in inspect.signature(fit).parameters:
            instead = (
                "Fit by maximum likelihood with the weights, "
                f"{name}.fit(x, c, w=w) or {name}.fit_from_df(df, ..., "
                "w_col=...), whose robust covariance gives valid Wald "
                f"intervals, or {without}."
            )
        else:
            instead = f"{name}.fit takes no weights either: {without}."
        return WeightedRefusal(
            f"{name}.{method} does not take weights ({argument}): "
            f"{BAYES_WHY}. {instead}"
        )

    def _check_params(self, params: Any) -> None:
        """Raise for a parameter vector that is within every parameter's
        own bounds but still not a distribution (``a < b`` for the
        Uniform and the 4-parameter Beta). Nothing to check by default."""
        return None


# The generic log functions above are inherited by the distributions that
# have no closed form of their own, so they are guarded here, once.
for _name in ("log_df", "log_sf", "log_ff"):
    setattr(
        ParametricFitter,
        _name,
        _array_inputs(
            _support_guarded(
                _untraced_plain(ParametricFitter.__dict__[_name]),
                *OUTSIDE_SUPPORT[_name],
            )
        ),
    )
