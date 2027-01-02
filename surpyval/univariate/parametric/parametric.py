from __future__ import annotations

import warnings
from collections import namedtuple
from collections.abc import Callable
from copy import copy, deepcopy
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as onp
import numpy.typing as npt
from autograd import grad, jacobian
from autograd.differential_operators import make_jvp
from autograd.numpy.numpy_boxes import ArrayBox
from scipy.special import expit
from scipy.special import ndtri as z

import surpyval as surv
import surpyval.utils.boxed_numpy as np
from surpyval import ParametricDistribution
from surpyval._likelihood_ratio.search import LN_MAX as _LN_MAX
from surpyval._likelihood_ratio.search import LN_TINY as _LN_TINY
from surpyval._likelihood_ratio.search import (
    central_gradient,
    central_jacobian,
)
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    WEIGHTED_MODEL_SCHEMA,
    SerialisableMixin,
    check_schema,
    dict_numbers,
    stamp_schema,
    to_native,
)
from surpyval.univariate._quantile_at_share import (
    Share,
    warn_quantile_at_share,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.utils import fsli_to_xcnt, refuse_time_values
from surpyval.utils.aliases import canonical_name
from surpyval.utils.data_summary import data_summary
from surpyval.utils.deprecation import positional_option
from surpyval.utils.errors import NotAvailable
from surpyval.utils.linalg import (
    bound_signs,
    cb_link,
    param_name,
    sf_link_bound,
    standard_errors_of,
    wald_undefined,
    warn_wald_undefined,
)
from surpyval.utils.no_maximum import (  # noqa: F401 (re-exported)
    MAXIMUM_STATES,
    gap_entry,
    maximum_line,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.record_predict import PredictsRecordsMixin
from surpyval.utils.rng import as_generator
from surpyval.utils.rows_as_read import rows_as_read
from surpyval.utils.shapes import keeps_query_shape, numeric_array
from surpyval.utils.silent_rows import says_nothing
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.units import axis_label, normalise_unit
from surpyval.utils.validation import (
    BOUNDS,
    CB_ON,
    PARAMETRIC_NOT_BUILT,
    alpha_ci_error,
    canonical_bound_method,
    check_alpha_ci,
    check_bound_method,
    check_option,
    no_covariance_error,
    option_error,
    unit_interval_range,
    warn_outside_unit_interval,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import (
    caller_stacklevel,
    collecting_warnings,
    ignoring_warnings,
)
from surpyval.utils.weights import ENOUGH_UNITS, TooFew

from . import _hazard_ratio as _hr
from . import _other_peaks as _peaks
from ._likelihood_ratio import LikelihoodRatioMixin
from ._lr_constant_chance import infinite_ends
from ._moments import shifted_moment
from ._optima import HasOptimaMixin
from ._residual_means import horizons, refuse_discrete
from .probability_plotting import (
    adjust_heuristic,
    check_heuristic,
    curve_plot_data,
    draw_probability_plot,
    probability_plot_data,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._bound_check import BoundCheck
    from ._coverage_check import CoverageCheck
    from .fitters.line_range import LineRange

# Shared inputs for the confidence-bound computations: the fitted parameter
# vector ``phi_hat`` (core params plus any LFP/ZI parameters), its covariance
# ``cov``, and ``n_core`` (the number of leading core parameters). These three
# always travel together, so they are bundled to keep the bound helpers'
# signatures small.
# Why a fitted model has no parameter covariance.
_NO_COVARIANCE_WHY = (
    "the Hessian was singular at the optimum, or the model was not fit by MLE"
)

_CBContext = namedtuple("_CBContext", ["phi_hat", "cov", "n_core"])


def _lfp_key(dist: Any, name: str) -> str:
    """``name``, a fixed parameter's name in a saved dict, as a key of a
    model's ``param_map``: ``p``, the limited-failure proportion's key in
    a dict (#608), is ``lfp_p`` where the distribution has no ``p`` of its
    own."""
    if name == "p" and "p" not in dist.param_map:
        return "lfp_p"
    return name


def _no_p_error(dist_name: str) -> AttributeError:
    """``model.p`` on a distribution without a parameter ``p``: the
    limited-failure proportion's name before v0.23 is ``lfp_p`` (#608)."""
    return AttributeError(
        f"'Parametric' object has no attribute 'p': the {dist_name} "
        "distribution has no parameter 'p', and the limited-failure "
        "proportion is 'lfp_p'."
    )


def draw_state(random_state: Any = None) -> Any:
    """The ``random_state`` to give a numpy or scipy draw.

    ``None`` stays ``None``, numpy's global stream, so ``np.random.seed``
    reproduces a draw exactly as it did before ``random_state`` was an
    argument. Anything else is ``as_generator(random_state)``: a stream
    of its own, with an int seed meaning ``np.random.default_rng(seed)``
    (scipy's ``rvs`` would otherwise read an int as a legacy
    ``RandomState`` seed).
    """
    return None if random_state is None else as_generator(random_state)


def uniform_draws(
    size: int | tuple[int, ...], random_state: Any = None
) -> npt.NDArray:
    """Uniform draws on (0, 1) of shape ``size``: see :func:`draw_state`.

    They are scipy's ``uniform.rvs(size=size, random_state=...)``, drawn
    as it draws them, from the global stream or ``uniform.random_state``
    by default, without the fixed cost of its argument handling: the
    same numbers, and the stream left in the same state (#769)."""
    from scipy.stats import uniform

    state = draw_state(random_state)
    if _is_shape(size):
        if state is None:
            state = uniform.random_state
        # scipy's ``uniform._rvs``; its ``* scale + loc`` is ``* 1.0 +
        # 0.0``, which changes no draw
        return state.uniform(0.0, 1.0, size)
    return uniform.rvs(size=size, random_state=state)


def _is_shape(size: Any) -> bool:
    """Whether ``size`` is a count or a tuple of counts, at least one
    dimension long, which ``uniform_draws`` passes to the generator."""
    if isinstance(size, tuple):
        return len(size) > 0 and all(_is_count(n) for n in size)
    return _is_count(size)


def _is_count(n: Any) -> bool:
    return (
        isinstance(n, (int, onp.integer))
        and not isinstance(n, bool)
        and bool(n >= 0)
    )


def is_custom_distribution(dist: Any) -> bool:
    """Whether ``dist`` is, or discretizes, a ``CustomDistribution``."""
    # Imported here since the distributions import this module
    from .distributions.custom_distribution import CustomDistribution
    from .distributions.discretize import DiscretizedFitter

    if isinstance(dist, DiscretizedFitter):
        return is_custom_distribution(dist.dist)
    return isinstance(dist, CustomDistribution)


def resolve_distribution(name: str, custom: bool = False) -> Any:
    """The distribution a serialised model names, for ``from_dict``.

    - SurPyval's own distributions are looked up by name among the
      package's exports, and only there, so an untrusted dictionary cannot
      resolve arbitrary attributes.
    - ``"Discretize(<name>)"`` is rebuilt as ``Discretize`` of the
      distribution ``<name>`` resolves to, and ``"PromotionTime(<name>)"``
      likewise.
    - A ``CustomDistribution`` holds user functions, which a dictionary
      cannot carry. Constructing one registers it under its name, so a
      model of it is read back in any session that has constructed the
      same distribution again (``custom`` says the dictionary came from
      one, and makes the registry take precedence over a built-in of the
      same name). Otherwise a ``ValueError`` says what to do.
    """
    from .distributions.custom_distribution import registered_custom
    from .distributions.discretize import Discretize
    from .distributions.promotion_time import PromotionTime
    from .parametric_fitter import ParametricFitter

    if name.startswith("Discretize(") and name.endswith(")"):
        return Discretize(resolve_distribution(name[11:-1], custom))
    if name.startswith("PromotionTime(") and name.endswith(")"):
        return PromotionTime(resolve_distribution(name[14:-1], custom))
    if custom:
        dist = registered_custom(name)
        if dist is not None:
            return dist
        raise ValueError(
            f"'{name}' is a CustomDistribution, whose cumulative hazard "
            "cannot be stored in a dictionary. Construct it again with "
            f"CustomDistribution('{name}', ...) in this session, then "
            "read the dictionary back."
        )
    dist = getattr(surv, name, None)
    if isinstance(dist, ParametricFitter):
        return dist
    # A dictionary written before custom models were flagged
    dist = registered_custom(name)
    if dist is not None:
        return dist
    raise ValueError(f"Unknown distribution '{name}'")


# The most counts the discrete ``quantile_cb`` asks of a vectorised band at
# once: the bisection's next 10 levels (see ``_first_reaching``).
_QUANTILE_BLOCK = 2**10 - 1
#: The bound methods that take ``method="pivotal"`` on a fit that has
#: it (:meth:`Parametric._offers_pivotal`), and ``method="guaranteed"``
#: (``_guaranteed.refusal``).
_PIVOTAL_BOUNDS = ("param_cb", "cb", "quantile_cb")
# How a model without its data came to be, in a refusal.
_WITHOUT_DATA = (
    "was built from parameters, or restored from a dict saved without its "
    "data"
)
# Why a probability-plotting fit has no Wald bound.
_MPP_NO_COVARIANCE = (
    "a probability-plotting fit (how='MPP') carries no parameter covariance"
)


def _use_methods(offered: tuple[str, ...]) -> str:
    """``method='a'``, ``method='a' or 'b'``, ``method='a', 'b' or 'c'``:
    the methods a refusal names.

    >>> _use_methods(("bootstrap", "bca", "pivotal"))
    "method='bootstrap', 'bca' or 'pivotal'"
    """
    names = [repr(m) for m in offered]
    if len(names) > 1:
        names = [", ".join(names[:-1]) + " or " + names[-1]]
    return "method=" + names[0]


def _offset_upper(data: dict, zi: bool) -> float:
    """The upper bound of an offset fit's ``gamma``: the smallest value
    that constrains it, where the likelihood needs the distribution's
    support to have started -- an exact failure, a left-censoring time or
    an interval's upper end. A right-censored time, an interval's lower
    end and a truncation time below ``gamma`` only meet the survival
    function at 1 (the CDF at 0), as the likelihood already computes
    them; capping the offset there pinned it below its maximum on
    interval inspection data and reported the bound as a verified
    maximum (#633). With ``zi`` exact zeros belong to the zero-inflation
    mass, and a left-censoring time at or above 0 is met by it, so neither
    caps the continuous part's offset; one below 0 is before the mass, and
    does. Data with no
    such value (all right censored) keep the smallest value of all."""
    x = np.asarray(data["x"], dtype=float)
    # (a unit still running that is known to fail by its right truncation
    # caps the offset there, as the interval that it is)
    _, upper, c = rows_as_read(x, data["c"], data.get("t"))
    constrains = c != 1
    if zi:
        # (with zero inflation a left-censoring time from 0 on is met by the
        # mass at 0 whatever the offset)
        found = onp.asarray(data["c"]) == -1
        constrains &= ~((c == 0) & (upper == 0)) & (~found | (upper < 0))
    if np.any(constrains):
        return float(np.min(upper[constrains]))
    everything = x[x != 0] if zi else x
    return float(np.min(everything))


#: The start of the warning on an offset model's Wald bound (#645).
_OFFSET_WALD_START = "The Wald bounds of an offset model hold the offset"
_OFFSET_WALD_WARNING = (
    _OFFSET_WALD_START + " gamma at its estimate: it is a threshold, "
    "whose likelihood is regular only for some shapes, so the fit's "
    "covariance leaves it out, and these {what} bounds leave its "
    "uncertainty out. "
    "They are too narrow near gamma (a 90% bound on a 3-parameter "
    "Weibull's B1 life from 30 failures covered 40% of the time). "
    "method='bootstrap' includes it."
)


def _rmst_weibull(y: float, alpha: float, beta: float) -> float:
    """``int_0^y exp(-(u / alpha)^beta) du``, by the lower incomplete
    gamma function."""
    from scipy.special import gamma as gamma_fn
    from scipy.special import gammainc

    a = 1.0 / beta
    with onp.errstate(all="ignore"):
        u = onp.power(onp.float64(y) / alpha, beta)
        return float(alpha * gamma_fn(1.0 + a) * gammainc(a, u))


def _rmst_exponential(y: float, rate: float) -> float:
    """``int_0^y exp(-rate u) du``."""
    return float(-onp.expm1(-rate * y) / rate)


def _rmst_gamma(y: float, shape: float, rate: float) -> float:
    """``E[min(T, y)]`` of a Gamma with that shape and rate:
    ``(shape / rate) P(shape + 1, rate y) + y Q(shape, rate y)``."""
    from scipy.special import gammainc, gammaincc

    u = rate * y
    return float(
        shape / rate * gammainc(shape + 1.0, u) + y * gammaincc(shape, u)
    )


def _rmst_lognormal(y: float, mu: float, sigma: float) -> float:
    """``E[min(T, y)]`` of a LogNormal: ``exp(mu + sigma^2 / 2)
    Phi((log y - mu - sigma^2) / sigma) + y Phi(-(log y - mu) / sigma)``."""
    from scipy.special import ndtr

    if y <= 0:
        return 0.0
    w = (onp.log(y) - mu) / sigma
    with onp.errstate(all="ignore"):
        return float(
            onp.exp(mu + sigma**2 / 2.0) * ndtr(w - sigma) + y * ndtr(-w)
        )


def _rmst_expo_weibull(
    y: float, alpha: float, beta: float, mu: float
) -> float:
    """``int_0^y S(u) du`` of an ExpoWeibull, by a fixed rule."""
    from .distributions.expo_weibull import restricted_mean

    return restricted_mean(y, alpha, beta, mu) if y > 0 else 0.0


def _rmst_beta4(
    y: float, alpha: float, beta: float, a: float, b: float
) -> float:
    """``E[min(T, y)]`` of a four-parameter Beta: ``y S(y) + a F(y) + (b -
    a) alpha / (alpha + beta) I_z(alpha + 1, beta)``, ``z`` being ``y`` on
    the unit scale. Every term is from ``log_sf``, which holds ``b - y``:
    near the end of the support ``z`` has rounded it away, and the terms
    would no longer fit together."""
    from .distributions.beta4 import Beta4

    params = (alpha, beta, a, b)
    with onp.errstate(all="ignore"):
        log_sf = Beta4.log_sf(y, *params)
        below = -onp.expm1(Beta4.log_sf(y, alpha + 1.0, beta, a, b))
        return float(
            y * onp.exp(log_sf)
            - a * onp.expm1(log_sf)
            + (b - a) * alpha / (alpha + beta) * below
        )


#: The restricted means ``int_0^y S(u) du`` in closed form (or by a rule
#: as exact), by distribution name; every other distribution's is a
#: quadrature of ``sf``.
_RMST_CLOSED_FORM: dict[str, Callable[..., float]] = {
    "Exponential": _rmst_exponential,
    "Weibull": _rmst_weibull,
    "Gamma": _rmst_gamma,
    "LogNormal": _rmst_lognormal,
    "ExpoWeibull": _rmst_expo_weibull,
    "Beta4": _rmst_beta4,
}


def _sf_area(
    dist: Any,
    a: float,
    b: float,
    core: Any,
    closed: Callable[..., float] | None,
) -> float:
    """``int_a^b S(u) du`` of the distribution ``dist`` at the parameters
    ``core``, with ``S = 1`` below its support and 0 above it: by the
    closed form ``closed`` (``int_0^y S``) for a distribution whose
    support starts at 0 (or at a parameter not before ``a``, where it is
    ``E[min(T, y)]``), otherwise by adaptive quadrature."""
    from scipy.integrate import quad

    if not b > a:
        return 0.0
    s0, s1 = (float(v) for v in getattr(dist, "support", (-onp.inf, onp.inf)))
    area = 0.0
    if a < s0:
        # Nothing has failed before the support starts: S = 1 there.
        area += min(b, s0) - a
        a = s0
    b = min(b, s1)
    if not b > a:
        return area
    core = [float(v) for v in core]
    # (from inside the support a Beta4's is a small difference of two)
    if onp.isnan(s0) and closed is not None:
        s0 = 0.0 if a <= core[dist.support_param_index[0]] else s0
    if closed is not None and s0 == 0.0:
        return area + closed(b, *core) - closed(a, *core)

    def sf(u: float) -> float:
        return float(onp.ravel(dist.sf(onp.array([u]), *core))[0])

    with ignoring_warnings():
        value, _ = quad(sf, a, b, epsabs=0.0, epsrel=1e-11, limit=200)
    return area + float(value)


def _query_array(x: Any) -> Any:
    """A model function's query ``x`` as an array (a plain numpy one: the
    query is not traced, and autograd's wrapper was a fixed cost on every
    call, #642); an autograd box differentiating with respect to it as it
    is."""
    if isinstance(x, ArrayBox):
        return x
    out = onp.asarray(x)
    if out.dtype.kind in "US" or (
        out.dtype.kind == "O" and any(isinstance(v, str) for v in out.flat)
    ):
        # Strings of numbers are read as the numbers, as ``fit`` reads
        # them, and None among them as NaN (NaN in, NaN out); other text
        # is refused naming the argument (#663, principle 2).
        return numeric_array(out, "x")
    if out.dtype.kind == "f" and out.dtype.itemsize < 8:
        # A float32 (or float16) query is evaluated in double precision,
        # as the same numbers in float64 are; NumPy would otherwise keep
        # the arithmetic in single precision. Integer queries are kept as
        # they are, for the discrete distributions.
        return out.astype(float)
    return out


def _unchecked_qf(dist: Any) -> Callable[..., Any] | None:
    """The quantile formula of ``dist`` without the checks of its ``qf``
    wrapper (``parametric_fitter._array_inputs``), called as ``f(dist, u,
    *params)`` with probabilities already known to be in [0, 1], none NaN
    (#769). None where ``dist.qf`` is not that wrapper (set on the
    instance, or decorated again): it is then called as it is."""
    if "qf" in getattr(dist, "__dict__", ()):
        return None
    qf = getattr(type(dist), "qf", None)
    pair = getattr(qf, "_unchecked", None)
    if pair is None or pair[0] is not qf:
        return None
    return pair[1]


def _fresh(q: Any, u: Any) -> bool:
    """Whether ``q``, computed from the probabilities ``u``, is a float
    array of its own, which ``qf`` may change in place: not ``u``, nor a
    view of anything, nor an autograd box (#769)."""
    return (
        type(q) is onp.ndarray
        and q.dtype == onp.float64
        and q.base is None
        and q.flags.writeable
        and q is not u
    )


def _plus(gamma: Any, q: Any, u: Any) -> Any:
    """``gamma + q``: the quantile ``q`` of the distribution shifted by
    the offset (with ``gamma = 0``, a -0.0 made 0.0, as the shift always
    made it). Added into ``q`` itself where it is :func:`_fresh`, which
    saves a pass and an array as large as the query (#769)."""
    if _fresh(q, u) and not isinstance(gamma, ArrayBox):
        return onp.add(gamma, q, out=q)
    return gamma + q


def _put(q: Any, where: Any, value: float, u: Any) -> Any:
    """``np.where(where, value, q)``, into ``q`` itself where it is
    :func:`_fresh` (#769)."""
    if _fresh(q, u):
        onp.putmask(q, where, value)
        return q
    return np.where(where, value, q)


def _scalar(out: Any) -> Any:
    """A 0-d array as its scalar, as the models' functions give for a
    scalar query; anything else as it is."""
    if isinstance(out, onp.ndarray) and out.ndim == 0:
        return out[()]
    return out


def _first_reaching(
    values: Callable[[npt.NDArray], npt.NDArray],
    start: float,
    level: float,
    block: int,
) -> float:
    """The count found by doubling from ``start`` (``start``, then
    ``start + 2**j``, ``j <= 40``) until ``values`` reaches ``level``, and
    then by bisection over the integers: ``inf`` if it never does.

    ``values`` maps counts to the band's end there, at most ``block`` of
    them per call. The doubling's counts are asked for that many at a
    time, and each round of the bisection asks for every midpoint of its
    next ``log2(block + 1)`` levels, so the counts compared, and the count
    returned, are the bisection's own whatever ``block`` is; ``block = 1``
    asks for one count at a time, in the bisection's order.
    """
    doubling = np.r_[start, start + 2.0 ** np.arange(41)]
    for i in range(0, doubling.size, block):
        hit = np.flatnonzero(values(doubling[i : i + block]) >= level)
        if hit.size:
            j = i + int(hit[0])
            break
    else:
        return np.inf
    if j == 0:
        return start
    lo, hi = doubling[j - 1], doubling[j]
    depth = max(int(np.log2(block + 1)), 1)
    while hi - lo > 1:
        # The midpoints the next ``depth`` levels can reach, whichever way
        # each goes
        mids = []
        spans = [(lo, hi)]
        for _ in range(depth):
            wider = [(a, b) for a, b in spans if b - a > 1]
            middle = [np.floor((a + b) / 2) for a, b in wider]
            mids += middle
            spans = [
                half
                for (a, b), m in zip(wider, middle)
                for half in ((a, m), (m, b))
            ]
        reached = dict(zip(mids, values(np.array(mids)) >= level))
        for _ in range(depth):
            if hi - lo <= 1:
                break
            mid = np.floor((lo + hi) / 2)
            if reached[mid]:
                hi = mid
            else:
                lo = mid
    return float(hi)


def _counts(ks: list[float]) -> list:
    """Counts, sorted, as whole numbers where they are."""
    return [int(k) if float(k).is_integer() else k for k in sorted(ks)]


class _BandWarnings:
    """The warnings of a discrete quantile's likelihood-ratio band
    (``_quantile_cb_discrete``), given once, not once per count searched:
    a side of the band not confirmed (``warn_unsettled``) as one warning
    on the quantile, naming its ``p`` and the counts, and any other
    warning once each, as raised."""

    def __init__(self) -> None:
        self.caught: list[Any] = []
        self.p = np.nan
        self.k = np.nan
        self._read = 0
        self.ps: list[float] = []
        self.ks: list[float] = []
        self.reasons: list[str] = []
        self.unsure = False
        self.lost_ps: list[float] = []
        self.lost_ks: list[float] = []
        self.others: dict[tuple[type, str], None] = {}

    @staticmethod
    def _keep(values: list[float], value: float) -> None:
        if value not in values:
            values.append(value)

    def take(self) -> None:
        """Read the warnings raised since the last read, at count ``k``
        of the search for ``p``."""
        from surpyval._likelihood_ratio.check import FOUND, UNSETTLED
        from surpyval._likelihood_ratio.engine import NOT_FOUND

        for w in self.caught[self._read :]:
            text = str(w.message)
            if text.startswith(NOT_FOUND):
                # (the band's end not found at this count: nan, which the
                # quantile's search reads as not reaching p)
                self._keep(self.lost_ps, self.p)
                self._keep(self.lost_ks, self.k)
                continue
            if UNSETTLED not in text:
                self.others.setdefault((w.category, text), None)
                continue
            self._keep(self.ps, self.p)
            self._keep(self.ks, self.k)
            said = [r for r, words in FOUND.items() if words in text]
            if len(said) == len(FOUND):
                # (a warning that says only what may have happened)
                self.unsure = True
            else:
                self.reasons += [r for r in said if r not in self.reasons]
        self._read = len(self.caught)

    def give(self, alpha_ci: float, bound: str, instead: str) -> None:
        """Give the warnings read, each once."""
        from surpyval._likelihood_ratio.check import (
            FOUND,
            instead_text,
            side_text,
        )

        self.take()
        for (category, text), _ in self.others.items():
            warnings.warn(text, category, stacklevel=caller_stacklevel())
        if self.lost_ps:
            warnings.warn(
                "The likelihood-ratio bound on qf at p = "
                f"{sorted(self.lost_ps)}{side_text(alpha_ci, bound)} is "
                "read from the band on ff, which could not be found at the "
                f"counts {_counts(self.lost_ks)} (the constrained optimiser "
                "failed from every start); the quantile's search reads "
                "those counts as not reaching p, so where the band does "
                "reach p at one of them, the bound returned is beyond the "
                f"band's. {instead_text(instead)}.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
        if not self.ps:
            return
        if self.reasons and not self.unsure:
            said = "; and ".join(FOUND[r] for r in self.reasons)
        else:
            said = (
                f"{FOUND['search']}, {FOUND['witness']}, or the check "
                "after the search could not be run at the bound's point"
            )
        ps = sorted(self.ps)
        ks = _counts(self.ks)
        warnings.warn(
            f"The likelihood-ratio bound on qf at p = {ps}"
            f"{side_text(alpha_ci, bound)} is read from the band on ff, "
            f"whose bound at the counts {ks} is not confirmed as the "
            f"region's extreme: {said}. {instead_text(instead)}.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )


# (family, function) pairs whose Jacobian needs reverse mode: a primitive
# they use has no forward rule (the incomplete gamma and beta functions).
# Remembered, so the forward attempt is made once, not once per band.
_REVERSE_ONLY: set = set()


def _parameter_jacobian(
    func: Callable[..., Any], phi: npt.NDArray, key: Any = None
) -> Any:
    """The Jacobian of ``func`` (one value or a vector of them) in the
    parameters ``phi``, ``(n_values, n_params)``.

    Forward mode: one pass per parameter, whatever the number of values.
    ``jacobian`` takes one reverse pass per value, so a band at 200 times
    was 200 passes; the parameters are at most a handful. Both are exact,
    and they agree to rounding. A value's derivatives stay its own in
    forward mode, so a point whose gradient overflows does not spread its
    ``nan`` (#652). Where a primitive in ``func`` has no forward rule
    (autograd defines only the reverse one for some special functions),
    the reverse-mode ``jacobian`` is used, as before, and for ``key``
    from then on.
    """
    if key is not None and key in _REVERSE_ONLY:
        return np.atleast_2d(jacobian(func)(phi))
    try:
        jvp = make_jvp(func)(phi)
        cols = []
        for i in range(len(phi)):
            direction = onp.zeros(len(phi))
            direction[i] = 1.0
            cols.append(
                onp.atleast_1d(onp.asarray(jvp(direction)[1], dtype=float))
            )
        return onp.stack(cols, axis=-1)
    except NotImplementedError:
        if key is not None:
            _REVERSE_ONLY.add(key)
        return np.atleast_2d(jacobian(func)(phi))


#: The printout's warning line for a fit whose answer is not a verified
#: maximum of the likelihood (0.24 review): the warning raised at the fit
#: is easy to miss, or filtered, and the printout otherwise reads as an
#: ordinary fit.
_MAXIMUM_NOTES = {
    "local maximum": (
        "local -- a simpler model that the family tends to fits these data "
        "better (see the warning raised by fit)"
    ),
    "no highest point": (
        "local. With an offset the likelihood has no"
        "\n                      highest point. These are the sensible "
        "estimates,"
        "\n                      and nothing is wrong with your data."
    ),
    "no highest support": (
        "local. With the ends of the support estimated the"
        "\n                      likelihood has no highest point. These are "
        "the sensible"
        "\n                      estimates, and nothing is wrong with your "
        "data."
    ),
}

#: Added where maximum product of spacings, whose objective has a highest
#: point with an offset, can be fitted instead (Cheng & Amin 1983).
_MPS_HAS_ONE = (
    ' how="MPS"'
    "\n                      has a highest point, where the data allow it."
)

# A fitted limited-failure proportion this close to 1 is at its bound: the
# printout says so, and what to do (principle 22).
_LFP_BOUND_TOL = 1e-5
_LFP_AT_BOUND_NOTE = (
    "lfp_p is at its bound of 1: the data show no sign of units that "
    "never fail; fit without lfp=True"
)


def _check_drawn_extras(extras: dict) -> None:
    """Refuse, saying what to do, an ``lfp_p`` or ``f0`` that
    ``with_params`` was given outside its range: a draw from the
    covariance near an edge can fall there."""
    fix = (
        "A draw from covariance() can fall outside its range where the "
        "estimate is near an edge: leave such draws out, draw that "
        "parameter on the logit scale, or use bootstrap(), whose refits "
        "stay inside."
    )
    lfp_p = extras.get("lfp_p")
    f0 = extras.get("f0")
    if lfp_p is not None and not 0 < lfp_p <= 1:
        raise ValueError(
            "lfp_p, the proportion that ever fails, must be in (0, 1]; "
            f"got {lfp_p}. {fix}"
        )
    if f0 is not None:
        if not 0 <= f0 < 1:
            raise ValueError(
                "f0, the proportion failing at time 0, must be in [0, 1); "
                f"got {f0}. {fix}"
            )
        if f0 >= (1.0 if lfp_p is None else lfp_p):
            raise ValueError(
                f"f0 ({f0}) must be less than lfp_p ({lfp_p}): the "
                f"proportion failing at time 0 is part of the proportion "
                f"that ever fails. {fix}"
            )


def _crossing_out(
    past: Callable[[float], float], middle: float, up: bool
) -> tuple[float, bool]:
    """``(t, met)``: the time on one side of 0 (above it with ``up``) at
    which ``past``, which rises on the way out, reaches 0, searched on
    ``log |t|`` from ``middle``; 0 where it is not below 0 beside 0, and
    infinite where it never gets there. ``met`` is whether ``past`` is 0
    at the answer: a band can have a jump, and the side of it that is still
    in the region is then given."""
    from scipy.optimize import brentq

    if not past(0.0 if up else float(onp.nextafter(0.0, -1.0))) < 0:
        return 0.0, True
    way = 1.0 if up else -1.0

    def at(y: float) -> float:
        return past(way * float(np.exp(y)))

    low = high = middle
    step = 1.0
    if at(middle) < 0:
        while at(high) < 0:
            low, high, step = high, high + step, 2 * step
            if high > _LN_MAX:
                return way * np.inf, True
    else:
        while not at(low) < 0:
            low, high, step = low - step, low, 2 * step
            if low < _LN_TINY:
                return 0.0, False
    y = brentq(at, low, high, xtol=1e-8)
    met = abs(at(y)) < 1e-6
    if not met and not at(y) < 0:
        y -= 1e-7
    return way * float(np.exp(y)), met


class _WorkedOutLater:
    """An attribute of a :class:`Parametric` that a fit may leave until it
    is first asked for (``Parametric._later``); one with none of these does
    not have it."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, model: Any, owner: Any = None) -> Any:
        if model is None:
            return self
        model._work_out_the_rest()
        try:
            return model.__dict__[self.name]
        except KeyError:
            raise AttributeError(
                f"{type(model).__name__!r} object has no attribute "
                f"{self.name!r}",
                name=self.name,
                obj=model,
            ) from None


class Parametric(
    ParameterBoundsMixin,
    LikelihoodRatioMixin,
    HasOptimaMixin,
    InformationCriteriaMixin,
    DiagnoseMixin,
    SerialisableMixin,
    ParametricDistribution,
    PredictsRecordsMixin,
):
    """
    Result of ``.fit()`` or ``.from_params()`` method for every parametric
    surpyval distribution.

    Instances of this class are very useful when a user needs the other
    functions of a distribution for plotting, optimizations, monte carlo
    analysis and numeric integration.

    Attributes
    ----------
    maximum : str
        Whether the fit's answer is a maximum of the likelihood, and so
        whether its log-likelihood, ``aic``, ``bic`` and ``aic_c`` and its
        standard errors mean what they say (principles 12 and 13):

        - ``"verified"``: a maximum-likelihood fit proven to be the
          maximum over every parameter value (``maximum_gap`` is the most
          it can be short by), or exact (a closed form); or a fit by
          ``how="MPS"`` proven to have the highest product of spacings,
          which is not the likelihood's maximum;
        - ``"not proven"``: a maximum-likelihood fit that passes every
          check made at it (a zero gradient and a positive-definite
          Hessian), as any peak does. SurPyval has no proof, for this
          model and these data, that no other parameter values fit
          better. Nothing is wrong with the fit, and it warns of nothing;
        - ``"local maximum"``: such an answer where the likelihood is
          known to be higher elsewhere: a limit of the family fits better
          than an ExpoWeibull, or than a BirnbaumSaunders on truncated
          data, and the fit warned so; or the likelihood has no highest
          point, as with an offset on most families, for a mixture, for
          most Beta4 fits and for some additive hazards regressions,
          where the peak found is the usual estimate and the printout
          says so;
        - ``"unverified"``: a maximum-likelihood fit whose search did not
          end at a point that passes those checks; the parameters are the
          best point it found, and the fit warned so;
        - ``"no finite maximum"``: a maximum-likelihood fit to data on
          which the likelihood has no finite maximum (a parameter runs
          off to a limit of its range); the fit warned "No finite
          maximum", and the parameters are where the search stopped;
        - ``"not applicable"``: the parameters do not come from
          maximising the likelihood -- a fit by ``how="MPS"`` (but for
          those above), ``"MSE"``, ``"MPP"`` or ``"MOM"``,
          ``fit_from_ecdf``, or a model built with ``from_params``;
        - ``"unknown"``: a maximum-likelihood fit restored from a
          dictionary saved before the attribute existed.

        :func:`~surpyval.fit_best.fit_best` ranks a candidate by its criterion
        only when this is ``"verified"`` or ``"not proven"``, or is
        ``"local maximum"`` for want of a highest point, unless nothing
        else fitted.
    maximum_gap : float or None
        The most that the log-likelihood of any other parameter values can
        be above the fit's, where that is proven: at most 1e-6, which puts
        each estimate within 0.0014 standard errors of the best one, and 0
        for an exact answer. For a fit with weights ``w`` it is of the
        log-likelihood with the weights as given, as ``neg_ll()`` is, and
        at most 1e-6 times their mean: the proof takes them scaled to a
        mean of 1. ``None`` where there is no proof: for a family or
        data whose log-likelihood is not known to be concave or to have one
        peak at most, for data with no maximum, and for a fit by another
        method. For a ``"verified"`` fit by ``how="MPS"`` it is of the log of
        the product of spacings. "Proof of the maximum" in the user guide's
        chapter on parametric estimation says which fits are proven, and how.
    hess_inv : ndarray
        The inverse Hessian of the negative log-likelihood at the fitted
        parameters, the distribution's parameters' block (the curvature
        of the likelihood, not a variance in general). For a fit with
        weights ``w`` it is that of the weighted log-likelihood with the
        weights as given (R's ``naive.var``), which is not the variance
        of the estimate: the bounds use the robust covariance,
        :meth:`covariance`. Without weights the two are the same matrix.
        Use :meth:`covariance` (or :meth:`standard_errors`) for a
        variance. Not set on a model built with ``from_params``, or on a
        weighted model saved by v0.26, which stored the robust covariance
        in its place. It covers the distribution's parameters only
        (``parameter_names``), never ``lfp_p`` or ``f0``; the covariance
        of every estimated parameter, named row by row, is
        :meth:`covariance` with :attr:`covariance_names`.

    Examples
    --------
    >>> import surpyval as surv
    >>> model = surv.Weibull.fit([10, 12, 15, 17, 20, 25, 31])
    >>> type(model).__name__
    'Parametric'
    >>> model.params.round(3)
    array([20.881,  2.931])
    >>> model.sf([10, 20]).round(4)
    array([0.8909, 0.4143])
    >>> model.maximum, model.maximum_gap < 1e-6
    ('verified', True)

    A model built from parameters has the same functions. With a limited
    failure population, one unit in ten never fails, so the mean life is
    infinite:

    >>> lfp = surv.Weibull.from_params([20, 3], lfp_p=0.9)
    >>> float(lfp.sf(1000.0).round(4)), lfp.mean(), lfp.extras
    (0.1, inf, {'lfp_p': 0.9})
    >>> lfp.maximum
    'not applicable'
    """

    # Attributes populated after construction (by ``fit``, ``from_dict``
    # or ``from_params``). Declared here so static type checkers know
    # their types; the bare annotations do not create the attributes, so
    # the ``hasattr``/``getattr`` guards throughout still behave.
    params: npt.NDArray
    # The most the log-likelihood can be below its maximum, where that is
    # proven (documented under Attributes above)
    maximum_gap: "float | None" = None
    #: Whether ``maximum`` is ``"local maximum"`` because the likelihood has
    #: no upper limit, whatever the data (``fitters.no_ceiling``)
    _no_highest_point: bool = False
    #: How far the lines of a probability plot reach over all the most likely
    #: Turnbull curves, of a fit with ``solve=True``
    _line_range: "LineRange | None" = None
    # Whether the fit was asked for with ``solve=True``
    _solve: bool = False
    #: What :attr:`other_peaks` lists
    _other_peaks: tuple[_peaks.OtherPeak, ...] = ()
    gamma: float
    #: The limited-failure proportion, the proportion that ever fails
    #: (1 without ``lfp=True``). It was ``p`` before v0.23 (#608).
    lfp_p: float
    f0: float
    #: The hazard ratio: the model's hazard is ``hr`` times the hazard it
    #: would have without it, at every age (1: none). It is known, never
    #: estimated (see :mod:`._hazard_ratio`). A class attribute, so a
    #: model pickled before it existed has 1.
    hr: float = 1.0
    support: tuple[float, float]
    # The inverse Hessian of the (weighted) negative log-likelihood, the
    # distribution's block (documented under Attributes above). Never the
    # robust covariance: bounds use ``covariance()``.
    hess_inv: npt.NDArray | None
    #: The covariance of every estimated parameter, ``covariance()``.
    _covariance: npt.NDArray | None = None
    #: Whether that came of a Hessian by finite differences, the exact one
    #: being ``nan`` or not symmetric (not kept in a dict).
    _covariance_by_steps: bool = False
    #: Whether the model was fitted with weights ``w``: its covariance is
    #: then the robust (sandwich) one, its bootstrap bounds the case
    #: bootstrap, and the likelihood-ratio bounds and the information
    #: criteria refuse.
    weighted: bool = False
    #: The effective sample size of the weights of a weighted fit.
    effective_n: float | None = None
    #: What is said of a weighted fit whose units are too few for a
    #: covariance (``utils.weights.units_too_few``), else None.
    _too_few_units: TooFew | None = None
    #: What a fit without a search leaves until it is asked for: the two
    #: below, for a fit that has them (``fitters.mle.LaterResult``).
    _later: Callable[[], dict[str, Any]] | None = None
    #: The scale of the search, and its start on that scale.
    fitting_info = _WorkedOutLater()
    #: The result of the search.
    res = _WorkedOutLater()
    optimizer: str
    #: What a dictionary that the model was read from says of how the fit was
    #: found (:meth:`_how_found`); ``None`` of one that does not, saved by
    #: 0.36 or earlier.
    _saved_how_found: dict[str, Any] | None = None
    #: Whether a fitter of the user's own class made the model
    #: (``utils.maximum_check.by_a_users_fitter``).
    _users_fitter: bool
    maximum: str
    tl: Any
    # The printout's "Data" line of a model restored without its
    # data (#508)
    _data_summary: str | None = None
    # ``(events, trials)`` of a Bernoulli, FixedEventProbability or
    # Binomial fit: what its bounds on ``p`` are computed from (#580).
    _event_counts: tuple[float, float] | None = None
    # The trials of each row of a Binomial fitted to rows of different
    # sizes (#608), which leave it no single ``n``.
    _n_trials: npt.NDArray | None = None
    tr: Any
    lfp_name: str
    _neg_ll: float
    _mean: float
    _bic: float
    _aic: float
    _aic_c: float

    def __init__(
        self,
        dist: Any,
        method: str,
        data: Any,
        offset: bool,
        lfp: bool,
        zi: bool,
    ) -> None:
        self.dist = dist
        self.k = copy(dist.k)
        self.method = method
        self.data = data
        self.offset = offset
        self.lfp = lfp
        self.zi = zi
        # Only a maximum-likelihood fit has a maximum to report; it sets
        # the status it reached (see ``MAXIMUM_STATES``).
        self.maximum = "unknown" if method == "MLE" else "not applicable"

        bounds = deepcopy(dist.bounds)
        param_map = dist.param_map.copy()

        if offset:
            if data is not None:
                bounds = ((None, _offset_upper(data, zi)), *bounds)
            else:
                bounds = ((None, None), *bounds)

            param_map = {k: v + 1 for k, v in param_map.items()}
            param_map.update({"gamma": 0})
            self.k += 1
        else:
            self.gamma = 0

        # The limited-failure proportion is ``lfp_p`` (the attribute,
        # ``fixed``, ``param_cb``, ``from_params`` and the repr; #608). It
        # was ``p`` -- which is also the parameter of several
        # distributions (Bernoulli, Binomial, Geometric, ...), whose
        # ``model.p`` read 1, the proportion, not their fitted ``p``.
        self.lfp_name = "lfp_p"
        if lfp:
            bounds = (*bounds, (0, 1))
            param_map.update({self.lfp_name: len(param_map)})
            self.k += 1
        else:
            self.lfp_p = 1

        if zi:
            bounds = (*bounds, (0, 1))
            param_map.update({"f0": len(param_map)})
            self.k += 1
        else:
            self.f0 = 0

        self.bounds = bounds
        self.param_map = param_map

    def _work_out_the_rest(self) -> None:
        """Set the attributes that the fit left until they are asked for
        (``_later``), but for those set by hand since."""
        later = self._later
        if later is not None:
            # (kept until they are there, for another thread that asks; and
            # nothing else is written, which another may just have set)
            for name, value in later().items():
                self.__dict__.setdefault(name, value)
            self.__dict__.pop("_later", None)

    @classmethod
    def from_dict(cls, model_dict: dict) -> Parametric:
        """
        Rebuild a model from the dictionary written by :meth:`to_dict`.

        Parameters
        ----------
        model_dict : dict
            A dictionary produced by :meth:`to_dict` (for example read
            back from JSON or a document store).

        Returns
        -------
        Parametric
            The restored model. Methods that need the original data
            (``plot``, likelihood-ratio bounds) work only if the
            dictionary was written with ``with_data=True``; ``aic``,
            ``bic`` and ``aic_c`` work from the stored likelihood and
            sample size either way.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> from surpyval.univariate.parametric.parametric import Parametric
        >>> model = Weibull.from_params([10, 2])
        >>> Parametric.from_dict(model.to_dict()).params
        array([10,  2])
        """
        if model_dict["parameterization"] != "parametric":
            raise ValueError(
                "Must create parametric model from parametric model dict"
            )

        dist = resolve_distribution(
            model_dict["distribution"], bool(model_dict.get("custom", False))
        )
        # A variable-arity distribution supplies the instance sized to
        # these parameters; every other distribution returns itself.
        dist = dist._for_params(model_dict["params"])
        if len(model_dict["params"]) != dist.k:
            raise ValueError(
                f"The dictionary holds {len(model_dict['params'])} "
                f"parameter(s) but the distribution '{dist.name}' has "
                f"{dist.k}."
            )
        how = model_dict["how"]
        if "data" in model_dict:
            # Coerce the JSON lists back to arrays so downstream users
            # (``bic``, ``aic_c``, re-serialisation with data) work on a
            # restored model just as on a fitted one (#261).
            data = {k: np.asarray(v) for k, v in model_dict["data"].items()}
        else:
            data = None
        offset = model_dict["offset"]
        lfp = model_dict["lfp"]
        zi = model_dict["zi"]
        out = cls(dist, how, data, offset, lfp, zi)

        if offset:
            out.gamma = model_dict["gamma"]
            # (not in a dict saved by 0.34 or earlier)
            if data is None and model_dict.get("offset_bound") is not None:
                out._set_offset_bound(float(model_dict["offset_bound"]))

        if lfp:
            # Saved as "p", the proportion's name before v0.23.
            out.lfp_p = model_dict["p"]

        if zi:
            out.f0 = model_dict["f0"]

        # Saved only where it is not 1, under schema 5, which SurPyval
        # 0.28 refuses rather than read the model without it.
        if model_dict.get("hr") is not None:
            out.hr = _hr.checked_hr(model_dict["hr"])

        # Numbers, a k x k matrix: a hand-edited dict's strings or ragged
        # rows are named here, not in a numpy error later (#663).
        # "hess_inv" is the inverse Hessian, except in a weighted model
        # saved before schema 4: v0.26 stored the robust covariance there
        # and not the inverse Hessian, which cannot be rebuilt without the
        # data, so such a model has no hess_inv; its bounds use its
        # "covariance", as they did. A weighted dict written by the v0.27
        # development versions before schema 4 kept the inverse Hessian
        # under "inverse_hessian".
        if "inverse_hessian" in model_dict:
            out.hess_inv = dict_numbers(model_dict, "inverse_hessian", True)
        elif "hess_inv" in model_dict and (
            model_dict.get("weighted") is not True
            or check_schema(model_dict) >= WEIGHTED_MODEL_SCHEMA
        ):
            out.hess_inv = dict_numbers(model_dict, "hess_inv", True)
        else:
            # as a fit without one has it (a Uniform's)
            out.hess_inv = None

        # "cov_matrix" is the key of a dict written before v0.23.
        for key in ("covariance", "cov_matrix"):
            if key in model_dict:
                out._covariance = dict_numbers(model_dict, key, True)
                break

        if "_neg_ll" in model_dict:
            out._neg_ll = model_dict["_neg_ll"]
        if model_dict.get("weighted") is True:
            out.weighted = True
            out.effective_n = model_dict.get("effective_n")
            few = model_dict.get("too_few_units")
            out._too_few_units = None if few is None else TooFew(*few)

        # The sample size of bic() and aic_c(), so they work -- and agree
        # with the fitted model -- without the data. Dicts written before
        # this key existed need the data for them.
        out._ic_n = cls._restored_ic_n(model_dict)

        # The parameters fixed at fit time are not estimated, so they do
        # not count towards the k of aic() and bic(); restoring them keeps
        # a round-tripped model's criteria equal to the fitted one's.
        # Dicts written before this key existed have none.
        fixed_names = model_dict.get("fixed") or []
        found = model_dict.get("found")
        if isinstance(found, dict) and "optimizer" in found:
            # (anything else says nothing, as an older version did)
            out._saved_how_found = dict(found)
            out.optimizer = str(found["optimizer"])
            if found.get("users_class"):
                # (read back as SurPyval's law of that name, whose proofs
                # were not asked of the fit)
                out._users_fitter = True
        # (a dict that says how the fit was found names all that was fixed)
        if fixed_names or out._saved_how_found:
            out.fitting_info = {
                "fixed_idx": [
                    out.param_map[_lfp_key(dist, name)] for name in fixed_names
                ]
            }

        mpp_options = model_dict.get("mpp_options")
        if mpp_options:
            info = dict(getattr(out, "fitting_info", None) or {})
            info.update(
                heuristic=str(mpp_options["heuristic"]),
                rr=str(mpp_options["rr"]),
                on_d_is_0=bool(mpp_options["on_d_is_0"]),
            )
            out.fitting_info = info
        if model_dict.get("bias_adjustment") is not None:
            out.bias_adjustment = str(model_dict["bias_adjustment"])
        if model_dict.get("bootstrap_refusal") is not None:
            out._bootstrap_refusal = str(model_dict["bootstrap_refusal"])

        out.params = dict_numbers(model_dict, "params")
        out._name_params()

        # Dicts written before ``"maximum"`` existed keep the constructor's
        # value: "unknown" for a maximum-likelihood fit, "not applicable"
        # for any other.
        out.maximum = restored_maximum(model_dict, out.maximum)
        out.maximum_gap = restored_gap(model_dict)
        out._other_peaks = _peaks.from_entry(model_dict)
        out._restore_optima(model_dict)
        if model_dict.get("line_range") is not None:
            from .fitters.line_range import LineRange

            out._line_range = LineRange.from_dict(model_dict["line_range"])
        out._no_highest_point = bool(model_dict.get("no_highest_point"))
        # Whether the fit had no maximum, so that the bounds of a model
        # restored without its data refuse (#1862); a dict written before
        # "no_maximum" existed says so only through "maximum"
        out._saved_no_maximum = bool(
            model_dict.get("no_maximum", out.maximum == "no finite maximum")
        )
        out._data_summary = model_dict.get("data_summary")
        if model_dict.get("event_counts") is not None:
            events, trials = model_dict["event_counts"]
            out._event_counts = (float(events), float(trials))
        if model_dict.get("n_trials") is not None:
            out._n_trials = np.asarray(model_dict["n_trials"], dtype=int)

        # Restore the support interval, which fit-time construction sets via
        # the fitter (#261).
        dist._set_support(out, offset)

        return out

    def _name_params(self) -> None:
        """Set each parameter by its name (``model.alpha``), as a fit
        does. A name the model uses for something of its own (the offset
        ``gamma``, the proportions) is left to it."""
        for name, value in zip(self.dist.parameter_names, self.params):
            if name not in ("gamma", "p", "lfp_p", "f0"):
                setattr(self, name, value)

    def _set_offset_bound(self, upper: float) -> None:
        """Set the largest offset ``gamma`` the data allow, in
        ``bounds``."""
        bounds = list(self.bounds)
        bounds[self.param_map["gamma"]] = (None, upper)
        self.bounds = tuple(bounds)

    def to_dict(self, with_data: bool = False) -> dict:
        """
        Serialise the model to a dictionary of plain Python types.

        The dictionary holds the distribution name, the parameters, the
        offset / LFP / ZI settings, the names of any parameters fixed at fit
        time (``"fixed"``), whether the fit reached a maximum of the
        likelihood (``"maximum"``, see :class:`Parametric`) and, if
        available, the parameter covariance,
        fitted negative log-likelihood and the sample size of BIC and
        AIC_c (``"ic_n"``), so a restored model can compute confidence
        bounds, ``aic``, ``bic`` and ``aic_c``. Restore it with
        :meth:`from_dict` or ``surpyval.from_dict``.

        Parameters
        ----------
        with_data : bool, optional
            If :code:`True`, also store the ``x``, ``c``, ``n``, ``t`` data
            the model was fitted to, which ``plot`` and likelihood-ratio
            bounds need. Defaults to :code:`False`.
            ``to_json(path, with_data=True)`` writes this to a file.

        Returns
        -------
        dict
            A strict-JSON dictionary: non-finite values (such as the
            untruncated ``-inf``/``inf`` bounds in the data) are ``None``,
            recorded under ``"non_finite"`` and restored by
            :meth:`from_dict` (see :doc:`/surpyval.serialisation`).

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 2])
        >>> d = model.to_dict()
        >>> d["distribution"], d["params"]
        ('Weibull', [10, 2])
        """
        out: dict[str, Any] = {}
        out["parameterization"] = "parametric"
        out["distribution"] = self.dist.name
        if is_custom_distribution(self.dist):
            # Read back from the CustomDistribution registry rather than
            # from SurPyval's own distributions (see resolve_distribution).
            out["custom"] = True
        out["how"] = self.method
        out["param_names"] = self.dist.parameter_names

        data_dict: dict[str, Any] = {}
        if with_data:
            if self.data is not None:
                for ch in ["x", "c", "n", "t"]:
                    if self.data[ch] is None:
                        data_dict[ch] = []
                    else:
                        data_dict[ch] = self.data[ch].tolist()
                if self.data.get("w") is not None:
                    data_dict["w"] = np.asarray(self.data["w"]).tolist()
                out["data"] = data_dict

        out["params"] = np.array(self.params).tolist()
        out["lfp"] = bool(self.lfp)

        # The proportion is stored as "p", its name before v0.23 (#608),
        # so that every reader of the format reads it.
        if self.lfp:
            out["p"] = to_native(self.lfp_p)
        else:
            out["p"] = 1.0

        out["zi"] = bool(self.zi)
        if self.zi:
            out["f0"] = to_native(self.f0)
        else:
            out["f0"] = 0.0

        out["offset"] = bool(self.offset)
        if self.offset:
            out["gamma"] = to_native(self.gamma)
            # The largest offset the data allow, which a model restored
            # without them cannot find.
            upper = self.bounds[self.param_map["gamma"]][1]
            if upper is not None:
                out["offset_bound"] = float(upper)
        else:
            out["gamma"] = 0.0
        if self.hr != 1:
            # Schema 5 (``serialisation``): an older reader would load the
            # model without its hazard ratio.
            out["hr"] = to_native(self.hr)

        if getattr(self, "hess_inv", None) is not None:
            # The inverse Hessian, as the attribute; with weights it is not
            # the covariance, which is under its own key (schema 4).
            out["hess_inv"] = np.asarray(self.hess_inv).tolist()
        if self._covariance is not None:
            # The key every model's dict stores it under (#605): with
            # weights, the robust covariance.
            out["covariance"] = np.asarray(self._covariance).tolist()
        if hasattr(self, "_neg_ll"):
            out["_neg_ll"] = to_native(self._neg_ll)
        if self.weighted:
            # Schema 4: a reader without weights would offer the
            # likelihood-ratio bounds and the information criteria, and
            # v0.26 would read "hess_inv" as the robust covariance.
            out["weighted"] = True
            out["effective_n"] = self.effective_n
            few = self._too_few_units
            out |= {} if few is None else {"too_few_units": list(few)}
        # Informational: a reader that predates it ignores it and restores
        # the same model, so it needs no newer schema.
        out["maximum"] = self.maximum
        out.update(gap_entry(self.maximum_gap))
        out.update(self._optima_to_save(with_data and self.data is not None))
        out.update(self._range_to_save())
        out.update(
            {"no_highest_point": True} if self._no_highest_point else {}
        )
        # Informational too: how the fit was found, by which the proofs of it
        # know what they are about.
        found = self._how_found()
        out.update({"found": found} if found else {})
        # The plotting options of a probability-plotting fit, which its
        # pivotal bounds refit simulated samples with (with the data).
        plotted = self.method == "MPP"
        info = (getattr(self, "fitting_info", None) if plotted else {}) or {}
        if "rr" in info:
            out["mpp_options"] = {
                "heuristic": str(info["heuristic"]),
                "rr": str(info["rr"]),
                "on_d_is_0": bool(info["on_d_is_0"]),
            }
        if self.bias_adjustment is not None:
            out["bias_adjustment"] = self.bias_adjustment
        if getattr(self.dist, "_no_maximum", None) is not None:
            # Whether the fit has no maximum (a Beta4 end run onto an
            # observation), which a model restored without its data cannot
            # check, so that its bounds refuse too (#1862).
            out["no_maximum"] = self._no_maximum() is not None
        if self._bootstrap_refusal is not None:
            # Why the case bootstrap is refused on the data (a sensitivity
            # test's sequential design), so a restored model refuses it
            # too.
            out["bootstrap_refusal"] = self._bootstrap_refusal
        # The printout's "Data" line (#508), informational like "maximum",
        # so a model restored without its data prints the same.
        if self._data_repr():
            out["data_summary"] = self._data_repr()
        ic_n = self._ic_sample_size_or_none()
        if ic_n is not None:
            out["ic_n"] = ic_n
        # Informational too: the counts the bounds on a Bernoulli,
        # FixedEventProbability or Binomial p come from (#580).
        if self._event_counts is not None:
            out["event_counts"] = [float(v) for v in self._event_counts]
        # A Binomial's trials per row, where they differ (#608).
        if self._n_trials is not None:
            out["n_trials"] = [int(v) for v in self._n_trials]

        fixed_idx = sorted(self._user_fixed_idx())
        if fixed_idx:
            # Named, not indexed, so the entry reads on its own; from_dict
            # maps the names back through the rebuilt param_map.
            names = {i: name for name, i in self.param_map.items()}
            # The proportion as "p" where that is unambiguous, as before.
            out["fixed"] = [
                (
                    "p"
                    if names[i] == "lfp_p" and "p" not in self.dist.param_map
                    else names[i]
                )
                for i in fixed_idx
            ]

        return stamp_schema(out)

    @property
    def parameter_names(self) -> list[str]:
        """
        The names of ``params``, entry by entry: the distribution's
        ``parameter_names``; :attr:`parameter_roles` says what each does
        (Gamma's ``beta`` is a rate, Weibull's a shape). An offset
        ``gamma``, limited-failure
        proportion ``lfp_p`` and zero-inflation fraction ``f0`` are not in
        ``params`` and not named here (see :attr:`extras`). The rows of
        :meth:`covariance` are named by :attr:`covariance_names`, which
        starts with these.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> Weibull.from_params([100, 2]).parameter_names
        ['alpha', 'beta']
        """
        return list(self.dist.parameter_names)

    @property
    def parameter_roles(self) -> dict[str, str]:
        """
        What each of ``params`` does, by name: ``"shape"``, ``"scale"``,
        ``"rate"``, ``"location"``, ... (the distribution's
        ``parameter_roles``). The same letter can mean different things:
        Gamma's ``beta`` is a rate, Weibull's ``beta`` a shape.

        Examples
        --------
        >>> from surpyval import Gamma
        >>> Gamma.from_params([2, 0.5]).parameter_roles
        {'alpha': 'shape', 'beta': 'rate'}
        """
        return {
            name: self.dist.parameter_roles.get(name, "parameter")
            for name in self.parameter_names
        }

    @property
    def distribution(self) -> str:
        """
        The name of the fitted distribution (``"Weibull"``, ``"Gamma"``,
        ...), for code that branches on it: every fitted model is a
        ``Parametric``, whatever its distribution. The distribution
        object itself is ``dist``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> Weibull.from_params([100, 2]).distribution
        'Weibull'
        """
        return self.dist.name

    @property
    def covariance_names(self) -> list[str]:
        """
        The names of the rows (and columns) of :meth:`covariance`, in its
        order: the distribution's parameters (``parameter_names``), then
        the limited-failure proportion ``lfp_p`` for a model fitted with
        ``lfp=True``, then the zero-inflation fraction ``f0`` for one
        fitted with ``zi=True``.

        A parameter fixed at fit time keeps its row, a row and column of
        zeros, since it is known. The offset ``gamma`` of a model fitted
        with ``offset=True`` is never a row: it is a threshold parameter,
        whose likelihood is not regular, so the covariance holds it at its
        estimate (the other parameters' variances are conditional on it)
        and ``param_cb("gamma", method="lr")`` or ``method="bootstrap"``
        bounds it instead. Every model has the names, including one whose
        :meth:`covariance` raises (a fit by ``how="MPS"``, ``"MSE"`` or
        ``"MPP"``, or one built with ``from_params``).

        Examples
        --------
        >>> from surpyval import Weibull
        >>> x = [10, 12, 15, 17, 20, 25, 31, 40, 52, 60]
        >>> model = Weibull.fit(x, c=[0] * 8 + [1, 1], lfp=True)
        >>> model.covariance_names
        ['alpha', 'beta', 'lfp_p']
        >>> model.covariance().shape
        (3, 3)
        """
        names = list(self.dist.parameter_names)
        if self.lfp:
            names.append("lfp_p")
        if self.zi:
            names.append("f0")
        return names

    @property
    def extras(self) -> dict[str, float]:
        """
        The offset, limited-failure proportion, zero-inflation fraction
        and hazard ratio the model carries, as the keywords of
        ``from_params``.

        Only the ones the model has are included: ``"gamma"`` for an offset
        model, ``"lfp_p"`` for a limited-failure-population model (it was
        ``"p"`` before v0.23, #608), ``"f0"`` for a zero-inflated one and
        ``"hr"`` for one with a hazard ratio other than 1; a plain model
        gives an empty dict. So
        ``dist.from_params(params, **model.extras)`` rebuilds the model with
        other parameters, which :meth:`with_params` does. The dict is a
        copy; changing it does not change the model.

        Returns
        -------
        dict
            ``{name: value}`` for each of ``gamma``, ``lfp_p`` and ``f0``
            the model has.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> Weibull.from_params([100, 2], gamma=5.0, lfp_p=0.9, f0=0.1).extras
        {'gamma': 5.0, 'lfp_p': 0.9, 'f0': 0.1}
        >>> Weibull.from_params([100, 2]).extras
        {}
        """
        out: dict[str, float] = {}
        # Keyed on the model's structure, as to_dict is, not on the values:
        # a model fitted with lfp=True keeps its p even where it came out
        # at 1.
        if self.offset:
            out["gamma"] = float(self.gamma)
        if self.lfp:
            out["lfp_p"] = float(self.lfp_p)
        if self.zi:
            out["f0"] = float(self.f0)
        if self.hr != 1:
            out["hr"] = float(self.hr)
        return out

    @property
    def p(self) -> Any:
        """
        The distribution's parameter ``p`` where it has one (``Bernoulli``,
        ``Binomial``, ``FixedEventProbability``, ``Geometric``,
        ``NegativeBinomial``): the fitted probability, as ``model.alpha``
        is a Weibull's scale. A distribution without one has no ``p``: the
        limited-failure proportion, ``p`` before v0.23, is ``lfp_p``
        (#608).

        Examples
        --------
        >>> from surpyval import Bernoulli
        >>> Bernoulli.fit([0, 1, 1, 0, 1]).p
        np.float64(0.6)
        """
        index = self.dist.param_map.get("p")
        if index is not None:
            return self.params[index]
        raise _no_p_error(self.dist.name)

    @p.setter
    def p(self, value: Any) -> None:
        if "p" in self.dist.param_map:
            raise AttributeError(
                f"'p' is a parameter of the {self.dist.name} distribution; "
                "its value is in 'params'."
            )
        raise _no_p_error(self.dist.name)

    #: The ``alpha_ci`` of a model built by ``weibayes``, whose scale is
    #: itself a lower confidence bound; None for any other model.
    _weibayes_alpha_ci: float | None = None
    #: Why the case bootstrap's bounds are refused on this fit's data,
    #: where they are (a sensitivity test's sequential design,
    #: ``test_planning.sensitivity_fit``); ``None`` where they are not.
    _bootstrap_refusal: str | None = None
    #: Whether a model restored without its data was fitted with no
    #: maximum (:meth:`_no_maximum`), as its dict recorded it
    #: (``"no_maximum"``), so that its bounds refuse too (#1862).
    _saved_no_maximum: bool = False

    #: The bootstrap refits drawn for ``method="bootstrap"`` and
    #: ``method="bca"`` (``_bootstrap.refits``), by ``(n_boot,
    #: random_state)``; not pickled.
    _bootstrap_refits: dict | None = None
    #: The parameters a maximum-likelihood fit with no finite maximum
    #: found running off: every parameter, by name, ``nan`` (no limit is
    #: defined for a run-off along a distribution's parameters), which a
    #: bootstrap's ``param_cb`` reads as missing (#1684); empty otherwise.
    _runaway: dict = {}
    #: What the warning of a fit with no finite maximum advised, for the
    #: warnings of its bounds (``utils.wald_maximum``).
    _no_maximum_said: str | None = None

    #: The simulated fits drawn for ``method="pivotal"``
    #: (``_pivotal.pivots``), by ``(n_sim, random_state)``; not pickled.
    _pivotal_draws: dict | None = None

    #: What the deals of ``method="guaranteed"`` came to
    #: (``_guaranteed._kept_evidence``), by seed; pickled, so that the bounds
    #: stay those of one region
    _guaranteed_draws: "dict | None" = None

    #: The small-sample adjustment applied by :meth:`rba` (``None`` for
    #: any other model).
    bias_adjustment: str | None = None

    def __getstate__(self) -> dict:
        # The bootstrap refits are a cache, rebuilt on demand (#645), as
        # are the likelihood-ratio bounds' (the mixin's own). What the fit
        # left until it is asked for is kept as any other does.
        self._work_out_the_rest()
        state = super().__getstate__()
        state.pop("_bootstrap_refits", None)
        state.pop("_pivotal_draws", None)
        return state

    def __setstate__(self, state: dict) -> None:
        # A model pickled before v0.23 holds the proportion as "p" (#608).
        if "p" in state and "lfp_p" not in state:
            state["lfp_p"] = state.pop("p")
        self.__dict__.update(state)

    def _declared_bounds(self) -> list:
        """The range of each entry of :meth:`_estimates`: the
        distribution's, then ``(0, 1)`` for ``lfp_p`` and ``f0``."""
        bounds = list(self.dist.bounds)
        if self.lfp:
            bounds.append((0, 1))
        if self.zi:
            bounds.append((0, 1))
        return bounds

    def _estimates(self) -> npt.NDArray:
        """The model's parameters in the order of :attr:`covariance_names`:
        the distribution's, then ``lfp_p`` and ``f0`` where the model has
        them (fixed ones included); the offset ``gamma`` is not among
        them. ``with_params(model._estimates())`` is the model."""
        values = [float(v) for v in onp.asarray(self.params).ravel()]
        if self.lfp:
            values.append(float(self.lfp_p))
        if self.zi:
            values.append(float(self.f0))
        return onp.asarray(values, dtype=float)

    def with_params(
        self,
        params: npt.ArrayLike,
        gamma: float | None = None,
        *,
        lfp_p: float | None = None,
        f0: float | None = None,
        hr: float | None = None,
    ) -> Parametric:
        """
        The same model with other parameters.

        The distribution, its unit, and which of the offset ``gamma``,
        limited-failure proportion ``lfp_p`` and zero-inflation fraction
        ``f0`` it has are kept; their values are kept too (see
        :attr:`extras`) unless given. Use it to perturb or redraw a fitted
        model's parameters: a parameter vector drawn from
        :meth:`covariance` (in the order of :attr:`covariance_names`) maps
        straight back to a model, so the fit's uncertainty can be carried
        into anything built from it. ``from_params(model.params)`` alone
        silently drops the offset, ``lfp_p`` and ``f0``.

        Parameters
        ----------
        params : array like
            Either the distribution's parameters (in the order of
            ``model.dist.parameter_names``), or every parameter of
            :meth:`covariance` in the order of :attr:`covariance_names`:
            the distribution's, then ``lfp_p`` and ``f0`` where the model
            has them, fixed ones included -- the vector a draw from the
            covariance gives (``model._estimates()`` is the fit's). They
            are checked as ``from_params`` checks them.
        gamma : float, optional
            The offset, for a model with one (it is not in the
            covariance, so not in ``params``). Without it the model's own
            is kept. A model without an offset refuses it: build one with
            ``model.dist.from_params(params, gamma=...)``.
        lfp_p : float, optional
            The limited-failure proportion, with the distribution's
            parameters alone (as ``MixtureModel.with_params`` takes
            ``w``); with the full vector it is the vector's.
        f0 : float, optional
            The zero-inflation fraction, likewise.
        hr : float, optional
            The hazard ratio, which any model may be given (it is known,
            not estimated, so it is never in ``params``). Without it the
            model's own is kept.

        Returns
        -------
        Parametric
            A model built from parameters, as ``from_params`` builds it:
            it has no data, covariance or fitted likelihood, since those
            belong to the fit of the original parameters, so data-based
            methods (``plot``, confidence bounds, ``aic``) are not
            available on it. A model fitted with weights ``w`` gives just
            the distribution at the new parameters (no data, so no
            weights).

        Raises
        ------
        ValueError
            Where ``params`` has neither length, where a keyword names a
            parameter the model does not have or one ``params`` already
            holds, or where a value is outside its range (an ``lfp_p``
            above 1 or an ``f0`` below 0, as a draw near an edge can be):
            the message says what to do.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([100, 2], gamma=5.0, lfp_p=0.9, f0=0.1)
        >>> other = model.with_params([120, 2])
        >>> other.params, other.gamma, other.lfp_p, other.f0
        (array([120,   2]), 5.0, 0.9, 0.1)

        The full vector, in the order of ``covariance_names``, and a new
        offset:

        >>> model.covariance_names
        ['alpha', 'beta', 'lfp_p', 'f0']
        >>> other = model.with_params([120, 2, 0.8, 0.05], gamma=4.0)
        >>> other.gamma, other.lfp_p, other.f0
        (4.0, 0.8, 0.05)

        A fit's uncertainty carried forward, by draws from its covariance:

        >>> import numpy as np
        >>> x = [10, 12, 15, 17, 20, 25, 31, 40, 52, 60]
        >>> fit = Weibull.fit(x)
        >>> rng = np.random.default_rng(1)
        >>> draws = rng.multivariate_normal(fit.params, fit.covariance(), 500)
        >>> sf20 = [fit.with_params(d).sf(20.0) for d in draws]
        >>> round(float(np.std(sf20)), 2)
        0.12
        """
        names = self.covariance_names
        n_core = len(self.dist.parameter_names)
        n_full = len(names)
        size = onp.size(params)
        if onp.ndim(params) != 1 or size not in (n_core, n_full):
            if n_full == n_core:
                expected = f"{n_core} entries, {names}"
            else:
                expected = (
                    f"{n_core} entries (the distribution's parameters, "
                    f"{names[:n_core]}) or {n_full} (every row of "
                    f"covariance(), in the order of covariance_names: "
                    f"{names})"
                )
            raise ValueError(
                f"'params' must be a flat vector of {expected}; got shape "
                f"{onp.shape(params)}"
            )
        extras = self.extras
        if hr is not None:
            extras["hr"] = _hr.checked_hr(hr)
        given = {"gamma": gamma, "lfp_p": lfp_p, "f0": f0}
        full = n_full > n_core and size == n_full
        for key, value in given.items():
            if value is None:
                continue
            if key not in extras:
                raise ValueError(
                    f"'{key}' is given, but this model has no {key}: "
                    "with_params keeps the model's structure. To build a "
                    f"model with one, use model.dist.from_params(params, "
                    f"{key}=..., **model.extras)."
                )
            if full and key != "gamma":
                raise ValueError(
                    f"'params' has {n_full} entries, in the order of "
                    f"covariance_names {names}, so it already holds "
                    f"'{key}'; give '{key}' only with the {n_core} "
                    "distribution parameters"
                )
            extras[key] = float(value)
        core: Any = params
        if full:
            values = onp.asarray(params, dtype=float)
            core = values[:n_core]
            for key, value in zip(names[n_core:], values[n_core:]):
                extras[key] = float(value)
        _check_drawn_extras(extras)
        # The data's unit is the model's whatever its parameters (#845)
        return self.dist.from_params(core, **extras, unit=self.unit)

    def rescale_time(self, factor: float, *, unit: Any = None) -> Parametric:
        r"""
        The model on another clock: the same life with its time divided by
        ``factor``, whose survival function is :math:`R(\text{factor}\,t)`.

        Use it to put a life in operating time on the calendar (a unit that
        operates a quarter of the time ages a quarter of an hour in each
        hour: ``factor=0.25``), or to change the unit of time (a life in
        hours, in days: ``factor=24``). The model is the one a fit to the
        data in the new unit gives (principle 6), found without refitting:
        each parameter that is a time is divided by ``factor`` (a scale, a
        location, an end of the support, the offset ``gamma``), a rate is
        multiplied by it, the log of a time (the LogNormal's ``mu``) less
        ``log(factor)``, and a shape, ``lfp_p`` and ``f0`` are kept.

        Everything a fit has comes across: its covariance and inverse
        Hessian by the delta method (exact, as each parameter moves by an
        affine map of itself), so the standard errors of the shapes are
        unchanged and those of the times divided by ``factor``; its data
        in the new unit, so the likelihood-ratio, bootstrap and pivotal
        bounds are a refit's; its ``maximum``, how it was fitted and its
        log-likelihood, which rises by ``log(factor)`` for each exact
        observation (a density per unit of time) and is otherwise a
        probability, unchanged.

        Parameters
        ----------
        factor : float
            The time on the model's clock for each unit of time on the new
            one, a finite number above 0: the fraction of the time a unit
            operates, or the number of the model's units in the new unit
            (24 hours in a day). ``1`` gives the same model.
        unit : str, optional
            The unit label of the new model. Without it the model's own is
            kept, which is right on another clock in the same unit (a duty
            cycle); give it when ``factor`` changes the unit. It is a label:
            nothing is checked against ``factor``.

        Returns
        -------
        Parametric
            A model of the same distribution, with the same offset,
            limited-failure proportion and zero inflation.

        Raises
        ------
        ValueError
            Where ``factor`` is not a finite number above 0; and for a
            distribution whose time cannot be rescaled within it, with
            what to do instead: a discrete distribution (a count has no
            unit of time), the Beta (whose support (0, 1) would move:
            use the ``Beta4``) and a ``CustomDistribution`` (which does
            not say which of its parameters are times).

        Notes
        -----
        A model rescaled from one that holds no data (built from
        parameters, or restored from a dict saved without its data) has
        the Wald bounds of its covariance but no log-likelihood, since
        moving it needs the count of exact observations: its ``neg_ll``,
        ``aic`` and ``bic`` refuse and say so.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as surv
        >>> model = surv.Weibull.from_params([1000, 2], unit="hours")

        A unit that operates a quarter of the time lasts four times as long
        on the calendar:

        >>> calendar = model.rescale_time(0.25)
        >>> calendar.params, calendar.unit
        (array([4000.,    2.]), 'hours')
        >>> bool(np.isclose(calendar.sf(2000.0), model.sf(500.0)))
        True

        The same life in days, with a fit's standard errors carried over:

        >>> x = [10, 12, 15, 17, 20, 25, 31]
        >>> fit = surv.Weibull.fit(x, unit="hours")
        >>> days = fit.rescale_time(24, unit="days")
        >>> days.unit, days.params.round(4)
        ('days', array([0.87  , 2.9314]))
        >>> (days.standard_errors() / fit.standard_errors()).round(6)
        array([0.041667, 1.      ])
        """
        from . import _rescale_time as rescale

        d = rescale.checked_factor(factor)
        roles = rescale.time_roles(self.dist)
        new_unit = self.unit if unit is None else normalise_unit(unit)
        # The model as saved, rebuilt (what a model is, without the
        # fit's working state), and moved to the new clock.
        out = type(self).from_dict(self.to_dict())
        params, slope = rescale.moved(self.params, roles, d)
        out.params = params
        out._name_params()
        out._other_peaks = tuple(
            peak._replace(params=rescale.moved(peak.params, roles, d)[0])
            for peak in self._other_peaks
        )
        out._optima_of = np.array(params, dtype=float)
        if self.offset:
            out.gamma = float(self.gamma) / d
            upper = out.bounds[out.param_map["gamma"]][1]
            if upper is not None:
                out._set_offset_bound(float(upper) / d)
        out.dist._set_support(out, out.offset)
        if out._covariance is not None:
            out._covariance = rescale.carried(out._covariance, slope)
        if getattr(out, "hess_inv", None) is not None:
            out.hess_inv = rescale.carried(out.hess_inv, slope)
        out._weibayes_alpha_ci = self._weibayes_alpha_ci
        out._bootstrap_refusal = self._bootstrap_refusal
        out._saved_no_maximum = self._saved_no_maximum
        out.unit = new_unit
        if self.data is not None:
            self._rescale_data_into(out, d)
        elif getattr(out, "_neg_ll", None) is not None:
            del out._neg_ll
            out._no_likelihood_reason = rescale.NO_LIKELIHOOD
        # (the same fit in another unit: what is proven of it holds)
        out._keep_proven(anew=True)
        return out

    @property
    def other_peaks(self) -> list[_peaks.OtherPeak]:
        """The other peaks of the likelihood that are known, the highest
        first: the ``params`` of each, and how far its log-likelihood is
        ``below`` the fit's.

        They are looked for in a maximum-likelihood fit of a Weibull, Gumbel,
        GumbelLEV, Gompertz, Normal, LogNormal, Logistic or LogLogistic to
        truncated data for which one peak is not proven, with every parameter
        free and no option. An empty list says that none is known, not that
        there is none. The fit warns of a peak that the data cannot tell from
        its own. To compare what they say of the life, call
        ``model.solution.compare()``; for anything else ask a model of the
        other's parameters, as below. For a fit by ``how="MPS"`` to units
        seen in windows (``tl``, ``tr``) they are those of the product of
        spacings.

        Examples
        --------
        Units found failed or still running, some of them only in the data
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
        >>> model.params.round(2)
        array([36.23,  0.91])
        >>> for peak in model.other_peaks:
        ...     print(peak.params.round(2), round(peak.below, 2))
        [679.47   0.13] 0.69
        [11.24  4.58] 4.82

        What the two say of the share that is alive at 100:

        >>> other = surv.Weibull.from_params(model.other_peaks[0].params)
        >>> float(model.sf(100).round(3)), float(other.sf(100).round(3))
        (0.081, 0.458)
        """
        return list(self._other_peaks)

    def _rescale_data_into(self, out: Parametric, d: float) -> None:
        """Give ``out``, this model on a clock ``d`` times slower, this
        model's data in its unit, the bounds of its search that the data
        set (an offset's upper end) and its log-likelihood."""
        from ._rescale_time import density_count

        data = dict(self.data)
        data["x"] = onp.asarray(self.data["x"], dtype=float) / d
        if self.data.get("t") is not None:
            data["t"] = onp.asarray(self.data["t"], dtype=float) / d
        out.data = data
        out.bounds = type(self)(
            out.dist, out.method, data, out.offset, out.lfp, out.zi
        ).bounds
        out.surv_data = SurpyvalData(
            x=data["x"],
            c=data["c"],
            n=data["n"],
            t=data.get("t"),
            w=data.get("w"),
        )
        if getattr(out, "_neg_ll", None) is not None:
            count = density_count(
                self.data["x"],
                self.data["c"],
                self.data["n"],
                self.data.get("w"),
                zero_mass=bool(self.zi and self.f0 != 0),
            )
            out._neg_ll = float(out._neg_ll) - count * float(onp.log(d))

    def rba(self, basis: str = "median") -> Parametric:
        r"""
        The fit with Abernethy's reduced bias adjustment (RBA): a
        small-sample correction of the Weibull shape, or of the LogNormal
        or Normal ``sigma``, of a maximum-likelihood fit. Opt-in; the fit
        itself is never changed.

        In plain words: with few failures, the maximum-likelihood Weibull
        shape comes out too large more often than too small (with 5
        failures, a true shape of 2 is estimated above 2 about two times
        in three), and the (log)normal ``sigma`` comes out too small. The
        adjustment shrinks the shape (or stretches ``sigma``) by a factor
        that depends only on the number of failures ``r`` and tends to 1
        as ``r`` grows, so that on a complete sample (every unit failed,
        at a known age) the estimate is about as often above the truth as
        below it (``basis="median"``, the RBA), or about right on average
        (``basis="mean"``). It moves the point estimate only; it is not a
        bound, and it removes a bias of the estimate, not its spread.

        The factors are derived for complete samples. Where many units
        are still running the adjustment removes most of the bias, not
        all. With 10 failures the Weibull shape is, in the median, 1.11
        times the truth if 10 units were tested and 1.15 times if 100
        were; after the adjustment it is 1.00 and 1.04 times (simulated,
        tests stopped at the last of those failures). Units found failed
        (``c=-1``) or failed in an interval (``c=2``) have no known age,
        so data with any are refused.

        It adjusts the shape, not the lives. An early life read from the
        adjusted model, such as the B10, is not nearer the truth: in the
        same simulation the typical (root mean square) error of its log
        went from 0.74 to 0.78 with 10 units, and from 0.33 to 0.42 with
        100. Read lives, and their bounds, from the fit itself.

        With :math:`C_4(r) = \sqrt{2 / (r - 1)}\,\Gamma(r / 2) /
        \Gamma((r - 1) / 2)`, the Weibull shape is multiplied by
        :math:`C_4^{3.5}` (median basis) or :math:`C_4^{6}` (mean basis),
        and the (log)normal ``sigma`` by :math:`\sqrt{r / (r - 1)} / C_4`
        (which makes a complete sample's ``sigma`` the mean-unbiased
        :math:`s / C_4`); the other parameter is kept. ``r`` counts the
        failures. These are R ``WeibullR``'s
        ``rba`` factors and its ``"mle-rba"`` fit, which applies them to
        maximum-likelihood fits only, as here (Abernethy, *The New
        Weibull Handbook*, 5th ed., chapter 5); the factors are exact
        for any ``r`` (``WeibullR`` returns 1 above 343 failures).

        Parameters
        ----------
        basis : {'median', 'mean'}, optional
            For the Weibull shape: ``"median"`` (the default, Abernethy's
            RBA) or ``"mean"``. The (log)normal ``sigma`` has one
            adjustment.

        Returns
        -------
        Parametric
            The distribution at the adjusted parameters, built as
            :meth:`with_params` builds a model (no data or covariance,
            so no bounds of its own: bound the fit itself), with
            ``bias_adjustment`` saying what was applied.

        Raises
        ------
        ValueError
            For a fit that is not a plain two-parameter maximum-likelihood
            fit of the Weibull, LogNormal or Normal (an offset, ``lfp``,
            ``zi``, weights, truncation, a fixed shape), for data with
            units found failed (``c=-1``) or failed in an interval
            (``c=2``), or with fewer than 3 failures: the message says
            what to use instead.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> x = [43, 61, 79, 92, 107, 120, 141, 163]
        >>> model = Weibull.fit(x)
        >>> model.params.round(4)
        array([113.2223,   2.9674])
        >>> adjusted = model.rba()
        >>> adjusted.params.round(4)
        array([113.2223,   2.6198])
        >>> adjusted.bias_adjustment
        'rba (median, 8 failures)'
        """
        from . import _rba

        return _rba.rba(self, basis)

    def bootstrap(self, n_boot: int = 1000, random_state: Any = None) -> Any:
        """
        The model refitted to ``n_boot`` bootstrap resamples of its data:
        the other way, beside draws from :meth:`covariance` through
        :meth:`with_params`, to carry the fit's uncertainty into anything
        built from it. It is the sound one for an offset fit (whose
        ``gamma`` has no row in the covariance) and for small samples,
        where the normal approximation behind the covariance is poor.

        These are the refits behind the ``method="bootstrap"`` and
        ``method="bca"`` bounds (``cb``, ``quantile_cb``, ``param_cb``,
        ``mrl_cb``, ``rmst_cb``): the same ``n_boot`` and integer
        ``random_state`` give the same refits, which are kept on the model
        and reused. Each resample is a case (unit) bootstrap (Efron 1981,
        "Censored data and the bootstrap", JASA 76; Davison & Hinkley
        1997, section 3.5): the units are drawn with replacement, each
        with its own time or interval, censoring, truncation window and
        weight (a row of count ``n`` is ``n`` units). Nothing is simulated
        from the model, so left- and interval-censored, truncated,
        weighted and discrete data are resampled as they are. Each refit
        has the model's own options: offset, ``lfp``, ``zi``, fixed
        parameters and the estimation method.

        Parameters
        ----------
        n_boot : int, optional
            The number of refits. Defaults to 1000, the bounds' default.
        random_state : int or numpy Generator, optional
            The seed of the resamples.

        Returns
        -------
        ParametricBootstrap
            The kept refits (``models``), their parameters in the order of
            :attr:`covariance_names` (``params``; ``gamma`` beside it for
            an offset fit), and the counts of refits that failed (left
            out), had no finite maximum or an unverified one (kept, as
            the bounds keep them). A warning says so where more than a
            few did not reach a verified maximum.

        Raises
        ------
        ValueError
            For a model without its data (built from parameters, or
            restored from a dict saved without them), which has nothing
            to resample; the message says to draw from the covariance
            instead.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> model = Weibull.fit(Weibull.random(30, 10, 3))
        >>> boot = model.bootstrap(100, random_state=1)
        >>> boot.params.shape, boot.failed
        ((100, 2), 0)
        >>> sf = [m.sf(8.0) for m in boot.models]
        >>> float(np.round(np.std(sf), 2))
        0.09
        """
        from . import _bootstrap

        return _bootstrap.bootstrap(self, n_boot, random_state)

    def _lr_instead(self) -> str:
        """What a likelihood-ratio bound's warning says to use on this
        fit: the bootstrap, which every likelihood-ratio bound method of
        a ``Parametric`` model offers, and ``coverage_check`` for the
        bounds it checks, where it can simulate this fit's data again."""
        from ._coverage_check import refusal

        text = "Use method='bootstrap'"
        if refusal(self) is None:
            text += (
                ", or check the method's coverage on this fit with "
                "coverage_check (for cb, quantile_cb, param_cb and mean_cb)"
            )
        return text

    def coverage_check(
        self,
        x: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_sim: int = 1000,
        design: Any = None,
        n_boot: int = 200,
        bound_options: dict | None = None,
        random_state: Any = None,
    ) -> CoverageCheck:
        r"""
        Check the coverage of one of this model's bounds by simulation,
        with this model as the truth.

        ``n_sim`` data sets are drawn from the fitted model with the
        data's design -- the same number of units and the same censoring
        (``design``, below) -- the model is refitted to each with its own
        options (offset, fixed parameters, estimation method), the bound
        asked for is computed on each refit, and the share of those bounds
        that hold the fitted model's value is the coverage, reported with
        its Monte Carlo standard error ``sqrt(c (1 - c) / n_sim)``.

        This measures the coverage **at the fitted parameters**, not at
        the unknown true ones. Where the coverage changes slowly with the
        parameters, and the fit is good, the two are close; where a
        bound's coverage depends strongly on a parameter (near the edge
        of its space, or with very few failures) they may not be. It
        checks one bound at one design; it does not replace the
        package's own correctness tests, and its result is a Monte Carlo
        estimate: a coverage within two or three standard errors of the
        nominal level is what a bound that holds its level gives.

        Parameters
        ----------
        x : array like, str or None
            What is bounded, by ``on``: the times (``on`` a function), the
            parameter's name (``on="param"``), the probabilities
            (``on="quantile"``), or nothing (``on="mean"``). A vector of
            times or probabilities gives the pointwise coverage at each.
        on : str, optional
            The bound checked: ``"sf"``, ``"ff"``, ``"Hf"``, ``"hf"`` or
            ``"df"`` (:meth:`cb` with that ``on``), ``"param"``
            (:meth:`param_cb`), ``"quantile"`` (:meth:`quantile_cb`) or
            ``"mean"`` (:meth:`mean_cb`). Defaults to ``"sf"``.
        alpha_ci : float, optional
            The bound's significance level; its nominal coverage is
            ``1 - alpha_ci``. Defaults to 0.05.
        bound : ('two-sided', 'lower', 'upper'), optional
            The bound's side. A one-sided bound covers when the value is
            on its covered side. Defaults to two-sided.
        method : str, optional
            The bound's method, any the bound itself takes (``"wald"``,
            ``"lr"``, ``"bootstrap"``, ``"bca"``, ``"exact"``, ...).
            ``None``, the default, uses the bound's own default.
        n_sim : int, optional
            The simulated data sets (replicates). Defaults to 1000, a
            standard error of about 0.007 at a coverage of 0.95.
        design : str, float or array like, optional
            The censoring to simulate. ``None`` (the default) reads it
            from the data: complete data are simulated complete; one
            censoring time above every failure is type I censoring
            there (``"type1"``); every censored unit at the last failure
            is a test stopped at that failure (``"type2"``); anything
            else is random censoring (``"random"``), each unit's
            censoring time drawn from the Kaplan-Meier estimate of the
            censoring distribution (the reverse Kaplan-Meier), whose
            probability past the largest observation (where that is a
            failure) is put at the largest observation, the end of
            follow-up. Name one of these to override what is read, or
            give a censoring time (type I there) or one censoring time
            per unit (``"fixed"``). The result says which was simulated.
        n_boot : int, optional
            The bootstrap refits of each replicate's bound, for
            ``method="bootstrap"`` or ``"bca"``. Defaults to 200, to keep
            the check's ``n_sim * n_boot`` refits affordable; a bound
            itself defaults to 1000, so give that to check it as it is.
        bound_options : dict, optional
            Further keywords for the bound, such as ``{"n_sim": 999}``
            for a pivotal bound's simulations.
        random_state : int or numpy.random.Generator, optional
            The seed. ``None`` draws from numpy's global generator, so
            ``np.random.seed`` reproduces the check; an int or a
            ``Generator`` gives a stream of its own. Each replicate has its
            own seed, derived from this one.

        Returns
        -------
        CoverageCheck
            The coverage and its standard error at each point, the counts
            of the misses below and above and of ``nan`` bounds, the
            replicates whose refit or bound failed, the refits that did
            not reach a verified maximum, the truth (the fitted model's
            value), the design simulated and the cost. A replicate whose
            refit or bound fails, or whose bound is ``nan``, is counted
            as a miss -- a bound the method did not produce did not cover
            -- and a warning at the end gives the counts.

        Warns
        -----
        UserWarning
            After the second replicate (the first carries the warm-up),
            where the bound is nested (a bootstrap, BCa or pivotal bound,
            with fits of its own in each replicate) or the check is
            estimated to take over a minute: the number of fits and the
            estimated time, from the second replicate's. When the design
            is read as type II: every censored unit at the last failure
            could also be a test stopped at that time with a failure on
            it (``design=`` that time). At the end, where replicates
            failed, gave a ``nan`` bound, did not reach a verified maximum
            or warned.

        Raises
        ------
        ValueError
            For a design the check cannot reproduce yet -- left- or
            interval-censored or truncated data, a weighted fit, a
            limited-failure or zero-inflated model, a discrete or custom
            distribution, a model without its data -- saying why and
            what to do instead (simulate by hand with :meth:`random`, or
            use a bootstrap bound); for an argument it does not take (a
            censoring time outside the model's support, a fixed
            parameter, a key of ``bound_options`` the bound does not
            take); before simulating anything, whatever the bound itself
            refuses on this model (its own message: the bound is not
            offered for this fit); and when no replicate produced a bound
            (every one raised or gave ``nan``).
        TypeError, AttributeError, NameError
            Raised on a replicate (by the simulation, the refit or the
            bound): an error in code, not in the data, propagated rather
            than counted as a miss.

        Notes
        -----
        Which failures are misses: the bound is called once on this
        model, with the same arguments, before anything is simulated, and
        what it raises there refuses the check. After that, a replicate
        whose simulation or refit raises (``failed``), whose bound raises
        on the refit (``bound_failed``), or whose bound is ``nan``
        (``nan_bounds``) is a miss in the denominator: the method did not
        produce a bound on that data set. Any exception counts so except a
        ``TypeError``, ``AttributeError`` or ``NameError``, which is an
        error in code, not in the data, and propagates; a ``ValueError``,
        ``NoFiniteMaximumError`` or ``LinAlgError`` alike is a miss (the
        package's bounds refuse data and fail numerically with the same
        ``ValueError``). Each kind is counted, and a warning at the end
        gives the counts, and the bound failures by exception type with
        the first message of each type. A check in which no replicate
        produced a bound (every one raised, or gave ``nan`` at every
        point) refuses.

        Examples
        --------
        An Exponential's exact interval on its rate covers exactly 95% of
        the time on complete data; 200 replicates measure it to within a
        Monte Carlo standard error of about 0.015:

        >>> import surpyval as surv
        >>> x = [3.1, 0.4, 2.2, 5.0, 1.7, 0.9, 2.6, 4.4, 1.2, 0.3]
        >>> model = surv.Exponential.fit(x)
        >>> check = model.coverage_check("failure_rate", on="param",
        ...                              method="exact", n_sim=200,
        ...                              random_state=1)
        >>> check.design, check.n
        ('complete', 10)
        >>> float(check.coverage[0]), round(float(check.standard_error[0]), 3)
        (0.97, 0.012)

        The Wald bound on a Weibull's survival at two times, the data
        censored at 25 (type I):

        >>> c = [0, 0, 0, 0, 0, 0, 1, 1]
        >>> model = surv.Weibull.fit([4, 7, 9, 12, 15, 21, 25, 25], c=c)
        >>> check = model.coverage_check([10, 20], n_sim=100,
        ...                              random_state=2)
        >>> check.design, check.censor_time
        ('type1', 25.0)
        >>> check.coverage
        array([0.95, 0.9 ])
        """
        check_alpha_ci(alpha_ci)
        from . import _coverage_check

        return _coverage_check.coverage_check(
            self,
            x,
            on,
            alpha_ci,
            bound,
            method,
            n_sim,
            design,
            n_boot,
            bound_options,
            random_state,
        )

    def bound_check(
        self,
        x: Any = None,
        on: str = "param",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = "lr",
        values: Any = None,
        bound_options: dict | None = None,
    ) -> BoundCheck:
        r"""
        Check one bound, on a parameter or on a function of them: hold it
        at the bound, refit everything else, and see how much worse the fit
        gets.

        The refit is the distribution's ``fit`` on the model's own data with
        the parameter added to ``fixed=``, so it uses none of the code that
        computed the bound. A function (``on=``) is held by a refit of its
        own, over every parameter with the function kept at the bound,
        which uses none of that code either. Twice the fall in the
        log-likelihood, ``2 * (neg_ll(held) - neg_ll(fit))``, is the
        bound's *drop*. The
        likelihood-ratio region is the values whose drop is within the
        chi-squared critical value (one degree of freedom), so at a
        likelihood-ratio bound the drop is that critical value: 3.8415 at
        a two-sided 95% bound. A smaller drop means the region goes on
        past the bound; a larger one that the bound is past the region,
        or that the held refit stopped short of its maximum.

        **What it does not show.** A matching drop shows that the bound is
        on the region's edge, not that no other piece of the region lies
        further out. ``values=`` is how to look: hold it at values past
        the bound, and one that is inside the region is said so. Nor does
        it say how often such a bound holds the truth, which
        :meth:`coverage_check` measures.

        Parameters
        ----------
        x : str or float, optional
            What to check. With ``on="param"``, the parameter, by name, as
            :meth:`param_cb` takes it: one that was estimated
            (``"gamma"``, ``"lfp_p"`` and ``"f0"`` too, where the model has
            them). With a function, one time; with ``on="quantile"``, one
            probability; with ``on="mean"``, leave it out.
        on : str, optional
            What is bounded: ``"param"`` (:meth:`param_cb`, the default),
            ``"sf"``, ``"ff"``, ``"Hf"``, ``"hf"`` or ``"df"``
            (:meth:`cb`), ``"quantile"`` (:meth:`quantile_cb`) or
            ``"mean"`` (:meth:`mean_cb`). ``"R"`` and ``"F"`` are other
            names of ``"sf"`` and ``"ff"``, as in :meth:`cb`.
        alpha_ci : float, optional
            The bound's significance level. Defaults to 0.05.
        bound : ('two-sided', 'lower', 'upper'), optional
            The bound's side. Defaults to two-sided, each side checked. A
            one-sided bound expects the critical value of its own tail
            (2.7055 at 0.05, and 0 at 0.5, where it is the estimate).
        method : str, optional
            The bound's method, any that bound takes. ``"lr"`` (the
            default) has an expected drop and a verdict. Another
            (``"wald"``, ``"bootstrap"``, ``"bca"``, ``"exact"``) has neither:
            its p-value says what level the likelihood gives that bound.
            ``None`` is the bound's own default.
        values : float or array like, optional
            Further values to hold it at: past a bound, or
            inside one that is open or that warned.
        bound_options : dict, optional
            Further keywords for the bound, such as ``{"n_boot": 999,
            "random_state": 1}``.

        Returns
        -------
        BoundCheck
            For each side of the bound and each of ``values``: the value
            held, the drop, its p-value and the verdict (``status``, and
            in words ``verdicts``), with ``agrees`` for the whole.
            ``print`` shows them as a table and ``plot`` draws them.

        Raises
        ------
        ValueError
            For a model without its data, a fit not by maximum
            likelihood, a fit with weights, a parameter that was fixed or
            that ``fixed=`` cannot hold, more than one time or
            probability, a quantile of a discrete distribution, a value
            outside the range of what is held, and whatever the bound
            itself refuses, with its message.

        Notes
        -----
        The refit with a parameter held is started from the model's
        estimate as well as from the fit's own start, and the better kept;
        where neither reaches a verified maximum it is followed from the
        estimate to the bound in steps. The refit with a function held is
        followed there in steps and started from points around the
        estimate too, and is a verified maximum where no step along the
        parameters that keep the function at its value finds a better fit.
        With something held the likelihood can have two maxima, so a refit
        whose drop is too large is made again, followed there or started
        further out, and the better kept. On truncated data and with two
        parameters to fit, one whose drop agrees is questioned too, and
        everywhere else that the likelihood is as high is looked at.

        A drop agrees within 1e-4 of the one expected (and 1e-6 beyond
        it). A bound short of its region, or past it, by 1% of its
        distance from the estimate does not agree on an ordinary fit. On
        a side so flat that this changes the drop by less (an ExpoWeibull
        whose bound is 1e13 times its estimate) the check cannot tell the
        two apart.

        The verdicts of a likelihood-ratio bound (``status``):
        ``"agrees"``, ``"short"`` and ``"past"`` as above; ``"open"``, the
        edge of its space (0, ``inf``, an end the data set, or the most
        or the least a function can be: an Exponential's density at a
        time has a highest value over its rate), which is not judged;
        ``"not held"``, an upper bound of 0, or a lower one with all of
        its space below it, or a quantile of 0 on the mass there of a
        zero-inflated model with an offset: it cannot be held itself, so
        hold ``values`` past it, where one inside the region shows that it
        is short;
        ``"better fit"``, the held refit fits better than the model, so
        the model is not at its maximum;
        ``"not confirmed"``, the held refit reached no verified maximum.
        A refit that stops short gives too large a drop, never too small,
        so ``"short"`` holds whatever the refit reached.

        The p-value is the chi-squared one, so a one-sided likelihood-ratio
        bound at ``alpha_ci`` has the p-value ``2 * alpha_ci``.

        Examples
        --------
        >>> import surpyval as surv
        >>> x = [2.9, 4.4, 5.8, 6.7, 8.1, 9.0, 10.4, 11.9, 13.6, 17.2]
        >>> model = surv.Weibull.fit(x)
        >>> check = model.bound_check("beta")
        >>> check.held.round(3), check.drop.round(4)
        (array([1.34 , 3.602]), array([3.8415, 3.8415]))
        >>> check.agrees
        True

        A bound on a function, the life that 10% fail before:

        >>> check = model.bound_check(0.1, on="quantile")
        >>> check.held.round(3), check.drop.round(4)
        (array([1.604, 6.265]), array([3.8415, 3.8415]))

        A Wald bound has no expected drop; the likelihood gives its two
        ends different p-values, where the method means 0.05 for both:

        >>> check = model.bound_check("beta", method="wald")
        >>> check.p_value.round(3)
        array([0.08 , 0.028])

        Values held past a bound:

        >>> model.bound_check("beta", values=[4, 6]).status
        ['agrees', 'agrees', 'outside', 'outside']
        """
        check_alpha_ci(alpha_ci)
        from . import _bound_check

        return _bound_check.bound_check(
            self, x, on, alpha_ci, bound, method, values, bound_options
        )

    def __repr__(self) -> str:
        if hasattr(self, "params"):
            param_string = "\n".join(
                [
                    f"{name:>10}: {p}"
                    for p, name in zip(self.params, self.dist.parameter_names)
                ]
            )
            out = (
                "Parametric SurPyval Model"
                "\n========================="
                f"\nDistribution        : {self.dist.name}"
                f"\nFitted by           : {self.method}"
            )
            maximum = getattr(self, "maximum", None)
            if self._no_highest_point:
                of = "point" if self.offset else "support"
                maximum = f"no highest {of}"
            if maximum in _MAXIMUM_NOTES:
                out += f"\nMaximum             : {_MAXIMUM_NOTES[maximum]}"
            else:
                out += maximum_line(self)
            if self._no_highest_point and not (self.lfp or self.zi):
                out += _MPS_HAS_ONE
            if self._line_range is not None:
                out += f"\nRange               : {self._range_in_words()}"
            data_line = self._data_repr()
            if data_line:
                out += f"\nData                : {data_line}"
            if self.offset:
                out += f"\nOffset (gamma)      : {self.gamma}"

            if self.lfp:
                label = "Max Proportion (lfp_p)"
                out += f"\n{label:<20}: {self.lfp_p}"
                if self._lfp_at_bound():
                    out += f"\n{'Note':<20}: {_LFP_AT_BOUND_NOTE}"

            if self.zi:
                out += f"\nZero-Inflation (f0) : {self.f0}"
            if self.hr != 1:
                out += f"\nHazard ratio (hr)   : {self.hr}"
            if self.weighted:
                out += (
                    "\nWeights             : effective sample size "
                    f"{self.effective_n:.4g}; "
                    + (
                        "too few units for standard errors"
                        if self._too_few_units is not None
                        else (
                            "no covariance"
                            if self.dist.name == "Uniform"
                            else "robust covariance"
                        )
                    )
                )

            out = out + "\nParameters          :\n" + param_string

            return out
        else:
            return "Unable to fit values"

    def _range_table(self, at: "npt.ArrayLike | None" = None) -> Any:
        """The table of ``solution.range()``; ``None`` without one."""
        found = self._line_range
        return None if found is None else found.table(at)

    def _range_to_save(self) -> dict:
        """The entry of a saved model (informational)."""
        found = self._line_range
        return {} if found is None else {"line_range": found.to_dict()}

    def _range_in_words(self) -> str:
        found = self._line_range
        return "" if found is None else found.in_words()

    def _lfp_at_bound(self) -> bool:
        """Whether a fitted limited-failure proportion is at its upper
        bound of 1 (within ``_LFP_BOUND_TOL``): the plain model, with
        every unit failing eventually, fits as well. The search stops just
        short of the bound, so the test is not ``== 1``. False for a model
        built from parameters."""
        if not self.lfp or self.method == "given parameters":
            return False
        return bool(1 - float(self.lfp_p) < _LFP_BOUND_TOL)

    def _data_repr(self) -> str:
        """The data the model was fitted to, in one line, for the printout
        (#508): units weighted by ``n``, by kind of censoring and
        truncation. Empty for a model built from parameters; a model
        restored without its data gives the line it was saved with."""
        data = getattr(self, "data", None)
        if not isinstance(data, dict) or "c" not in data:
            return getattr(self, "_data_summary", None) or ""
        t = np.asarray(data.get("t", np.empty((0, 2))), dtype=float)
        lower, upper = np.asarray(self.support, dtype=float)
        x = data.get("x")
        if t.size == 0:
            return data_summary(data["c"], data.get("n"), x=x)
        return data_summary(
            data["c"], data.get("n"), t[:, 0], t[:, 1], lower, upper, x=x
        )

    def covariance(self, offset: bool = False) -> npt.NDArray:
        """
        The covariance of the fitted parameters: the distribution's, in
        the order of ``parameter_names``, then the limited-failure
        proportion ``lfp_p`` and the zero-inflation fraction ``f0`` where
        the model has them (a held parameter has a zero row and column);
        :attr:`covariance_names` names the rows. An offset ``gamma`` is
        held at its estimate and has no row (see
        :attr:`covariance_names`). The
        inverse of the observed information at the maximum, carried to
        the parameters through their transforms; what Wald bounds use.
        For a fit with weights ``w`` it is the robust (sandwich)
        covariance, while ``hess_inv`` stays the inverse Hessian. Use
        this, not ``hess_inv``, wherever a variance is wanted.

        Parameters
        ----------
        offset : bool, optional
            For a model with an offset, whether to estimate it with the
            others instead of holding it: the covariance over every fitted
            parameter, with ``gamma``'s row and column last, from the
            information the Wald bound on ``gamma`` uses. The others'
            variances are then larger, as they allow for its uncertainty.
            Refused where the offset is not a regular parameter (a
            Weibull, Gamma or LogLogistic of shape 2 or less, an
            Exponential; Smith, 1985). Default ``False``.

        Returns
        -------
        numpy.ndarray
            The covariance matrix. The variance of a ``Bernoulli``,
            ``FixedEventProbability`` or ``Binomial`` probability is
            ``nan`` where every outcome is the same: ``param_cb("p")``
            has its exact bounds.

        Raises
        ------
        ValueError
            Where the model has none: one built with ``from_params``, one
            whose information was singular or whose inverse is not finite
            and positive definite, a closed-form fit with no Wald
            covariance (``Uniform``), or a fit with weights ``w`` whose
            units are too few: the robust covariance comes from how they
            differ, and needs at least one more that differs than there are
            parameters.

        Warns
        -----
        UserWarning
            Where the fit is not at a maximum of its likelihood
            (``maximum`` is ``"no finite maximum"`` or ``"unverified"``):
            the curvature there is not the estimates' spread. And where
            the curvature had to be taken by finite differences.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> model = Weibull.fit(Weibull.random(100, 10, 3))
        >>> np.sqrt(np.diag(model.covariance())).round(4)
        array([0.3589, 0.2286])
        """
        from . import _covariance as checks

        if offset:
            cov = checks.with_offset(self)
        elif self._covariance is None:
            raise self._no_covariance_error()
        else:
            cov = self._covariance
        # (a probability's comes from its counts, and is nan on purpose
        # where every outcome is the same, as it is for a parameter at the
        # end of its range)
        if self._event_counts is None and not self._at_an_end:
            checks.refuse_unusable(cov)
            checks.warn_of_the_fit(self)
        return cov

    def log_likelihood_at(
        self,
        params: npt.ArrayLike,
        gamma: npt.ArrayLike | None = None,
        relative: bool = False,
    ) -> float | npt.NDArray:
        """
        The log-likelihood of the model's data at any parameter values.

        It is the one the fit maximised, so at the estimates it is
        :attr:`log_likelihood`: a density for each exact failure, a
        probability for each censored one, each times its count ``n``;
        less, for truncated data, the log of the probability of being
        seen at all (its window's); with weights ``w``, each row times
        its weight, the weights scaled to average 1 over the units,
        which makes it a pseudo-likelihood (its differences are not
        likelihood ratios). An offset, limited-failure
        proportion, zero-inflation fraction and hazard ratio of the model
        are in it. No constant is left out or added.

        Parameters
        ----------
        params : array like
            The distribution's parameters (in the order of
            ``parameter_names``), the model's own ``lfp_p`` and ``f0``
            kept, or every parameter in the order of
            :attr:`covariance_names`; or an array with one such set a
            row, a grid for a contour, say.
        gamma : float or array like, optional
            The offset, for a model with one: one for all, or one a row.
            Without it the model's own is kept.
        relative : bool, optional
            Whether to take the fit's own log-likelihood from it, so that
            the estimates are at 0. Default ``False``.

        Returns
        -------
        float or numpy.ndarray
            One value, or one a row; ``-inf`` where the data are
            impossible.

        Raises
        ------
        ValueError
            For a model without its data, or a value outside its range.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.fit([10, 12, 15, 17, 20, 25, 31, 40, 52, 60])
        >>> model.log_likelihood_at(model.params) == model.log_likelihood
        True
        >>> model.log_likelihood_at([30, 1], relative=True).__round__(3)
        -2.406
        >>> model.log_likelihood_at([[30, 1], [30, 2]]).round(3)
        array([-43.412, -41.212])
        """
        from ._likelihood_at import log_likelihood_at

        return log_likelihood_at(self, params, gamma, relative)

    def _core_covariance(self) -> npt.NDArray:
        """The covariance of the distribution's parameters, the block of
        :meth:`covariance` that every Wald bound, band and plot uses: the
        robust one for a fit with weights. A model restored from a dict
        that stored only ``hess_inv`` (no ``"covariance"``) and was not
        weighted uses it, as it is then the same matrix. Raises the
        error of :meth:`covariance` where there is none."""
        cov = self._covariance
        if cov is not None:
            n_core = len(self.params)
            return np.asarray(cov)[:n_core, :n_core]
        hess_inv = getattr(self, "hess_inv", None)
        if hess_inv is None or self.weighted:
            raise self._no_covariance_error()
        return hess_inv

    def _has_core_covariance(self) -> bool:
        """Whether :meth:`_core_covariance` has a covariance to give."""
        return self._covariance is not None or (
            getattr(self, "hess_inv", None) is not None and not self.weighted
        )

    def standard_errors(self) -> npt.NDArray:
        """
        The standard errors of the fitted parameters, the square roots of
        the diagonal of :meth:`covariance`, in its order (the
        distribution's parameters, then ``lfp_p`` and ``f0`` where the
        model has them, as :attr:`covariance_names` names them); ``nan``
        where a variance is not positive. Raises the ``ValueError`` of
        :meth:`covariance` where the model has none.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> model = Weibull.fit(Weibull.random(100, 10, 3))
        >>> model.standard_errors().round(4)
        array([0.3589, 0.2286])
        """
        return standard_errors_of(self.covariance())

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_boot: int = 1000,
        random_state: Any = None,
        n_sim: int = 9999,
    ) -> npt.NDArray:
        """
        Method to calculate the confidence bound on a parameter.

        Two interval methods are available via ``method``, and ``"wald"``
        is the default (``method=None``):

        - ``"wald"`` (default) -- a symmetric bound from the parameter's
          standard error, computed on a scale chosen from the parameter's
          support (log for a positive parameter, logit for a probability) so
          the interval stays valid.
        - ``"lr"`` -- a profile-likelihood (likelihood-ratio) bound. The
          interval is the set of values whose profile deviance
          :math:`2[\\ell(\\hat\\theta) - \\ell_p(\\theta)]` stays below the
          :math:`\\chi^2_1` critical value, with the remaining parameters
          re-optimised at each candidate. It is transformation-invariant,
          respects the parameter's boundary, and need not be symmetric about
          the estimate -- usually better small-sample coverage than Wald, and
          the reliability-engineering default. Aliases: ``"likelihood"``,
          ``"likelihood-ratio"``, ``"profile"``. The interval is the
          stretch around the estimate where the deviance stays below the
          critical value (the first crossing on each side, as R's
          ``confint`` has it); a profile with several minima can have
          values outside this interval that the test does not reject.
          Where it stays below it out to the edge of the
          parameter's space (levelling off there, as a NegativeBinomial's
          ``r`` does as the model tends to a Poisson), the bound is that
          edge: 0, 1 or ``inf``. A side whose bound cannot be found is
          ``nan``, with a warning. For an offset, limited-failure or
          zero-inflated model the profile is over every fitted parameter,
          ``gamma``, ``lfp_p`` and ``f0`` included, and each of those is
          bounded too. ``lfp_p`` and ``f0`` have a closed edge (1 and 0,
          the plain model): a side towards it is the edge itself where the
          profile deviance there is within the critical value, so a
          two-sided interval covers a truth on the edge with probability
          ``1 - alpha_ci / 2`` and the one-sided bound towards it with
          ``1 - alpha_ci``, asymptotically (Self and Liang, 1987; a
          little more in small samples). The offset's interval runs up to the
          first failure where its profile stays below the critical value
          there (the likelihood is unbounded at that corner for a shape
          below 1, and the region reaches it). The region then holds
          every point with a shape below 1, so a side of another
          parameter towards values that have such points (a Gamma
          ``alpha`` below 1; either side of its ``beta``) is the edge of
          that parameter's space. The :math:`\\chi^2_1` value is Wilks'
          limit, which needs a regular parameter (Casella and Berger,
          2002, §10.3.1). An end of a ``Uniform``'s support is not one:
          its deviance is ``n / (n - 1)`` times a :math:`\\chi^2_2`, so a
          nominal 95%, 90% or 99% interval on ``a`` or ``b`` covers 85%,
          74% or 96%. This is a property of the method; on complete
          data ``"exact"`` holds its level (below).
        - ``"bootstrap"`` -- the case bootstrap, as for ``cb``: the
          percentile interval of the parameter over ``n_boot`` refits to
          resamples of the units, drawn with replacement (Efron 1981;
          Davison & Hinkley 1997, sections 3.5 and 5.2.2).
          ``"bca"`` is the BCa interval of the same refits (Efron 1987;
          Davison & Hinkley 1997, section 5.3), its acceleration from
          the jackknife (the model refitted without each unit in turn).
          A refit whose fit found a parameter running off is kept, but
          has no value of any parameter (no source defines the limit of
          a run-off along a distribution's parameters): it is left out
          of each parameter's bound, and counted in the refits' warning;
          past half the refits the bound is refused, ``nan`` with a
          warning (#1752). (A Beta4 end
          on an observation and an offset on the first failure are not
          run-offs.)
          Neither is chosen over the other by its coverage; both are
          offered. They are the one bound on an offset's ``gamma``, and
          the one on another parameter of an offset model that includes
          the offset's uncertainty (the Wald bound holds it at its
          estimate, with a warning; #645). A limited-failure or
          zero-inflated model's refits are fitted the same way
          (``lfp=``, ``zi=``), so ``lfp_p`` and ``f0`` have bootstrap
          bounds too; a refit whose ``lfp_p`` or ``f0`` costs less than
          1e-3 in deviance to move onto its edge (1, 0) counts there, so
          the interval reaches the edge when enough refits do. The
          refits are by the model's own method: an MPP, MPS, MSE or MOM
          fit is refitted the same way. The bootstrap (percentile or
          BCa) of an extreme order statistic is inconsistent (Bickel and
          Freedman, 1981, §6), so on a ``Uniform``'s ends, whose refits
          all fall inside the estimate's, the interval never holds the
          truth. This is a property of the method: use ``"lr"`` there,
          which covers about 85% at a nominal 95% (see the ``"lr"``
          item), or ``"exact"`` on complete data. Either warns that it
          is inconsistent there.
        - ``"pivotal"`` -- for a probability-plotting fit
          (``how="MPP"``) of the Weibull, LogNormal, LogLogistic,
          Normal, Logistic, Gumbel, GumbelLEV or Exponential: the Monte
          Carlo pivotal bound, from the fits of ``n_sim`` standard
          samples of the same size and rank pattern by the same
          regression. Exact for complete and type II censored samples,
          up to Monte Carlo error (after a fit with ``on_d_is_0=True``,
          if the suspensions carry the age of the last failure);
          approximate with other censoring.
        - ``"exact"`` -- a closed-form interval that holds its level at
          every sample size, where the data give a pivot with a known law
          (#1639). For an ``Exponential``, a ``Rayleigh`` and a
          ``Weibull`` fitted with its shape fixed (``fixed={"beta":
          b}``), with ``sf(x) = exp(-(x / theta)^k)`` (``k`` 1, 2 and
          ``b``): :math:`2 \\sum x^k / \\theta^k \\sim \\chi^2_{2r}` over
          every unit, for complete data and type II censored data (every
          censored unit at the ``r``-th and last failure); Epstein and
          Sobel (1953), Lawless (2003, §3.5), Meeker and Escobar (1998,
          §7.6). Type I censored data (every censored unit at one time
          after the last failure) have no exact interval, and other
          censoring, truncation and weights none built: ``"exact"``
          raises, naming ``"lr"`` (and, for type I,
          ``test_planning.demonstrated_mtbf``). For a ``Poisson``,
          complete counts only: Garwood's (1936) interval of the mean,
          from the total count, which holds at least its level. For a
          ``Uniform``, complete data: the order-statistic pivots of its
          quantiles, Beta(1, ``n - 1``) at its ends (see ``Uniform``).
          For a ``Normal``, complete data: Student's t for ``mu``,
          chi-square on ``n - 1`` for ``sigma`` (from the sample standard
          deviation), the noncentral t for a quantile (the one-sided
          tolerance bound) and its inverse for ``sf`` and ``ff`` (Owen
          1968; Meeker, Hahn and Escobar 2017, ch. 4); a ``LogNormal``
          the same on ``log x``. Their mean is their median's interval,
          but a LogNormal's mean, which has no closed-form exact interval
          (Land 1971), refuses; ``mrl_cb``, ``rmst_cb``, ``cs_cb`` and
          ``cb`` on ``hf`` and ``df`` refuse too. For a ``Weibull`` with
          both parameters estimated and a ``Gumbel``, complete or type
          II censored data: Lawless's conditional intervals (Lawless
          1978; Lawless 2003, §5.1.2-5.2), exact given the ancillaries
          ``(y_i - u_hat) / b_hat`` of the extreme value distribution
          (of ``log x`` for the Weibull), each a one-dimensional
          quadrature; on ``param_cb``, ``quantile_cb`` and ``cb`` on
          ``sf``, ``ff`` and ``Hf``. Type I censored data refuse (the
          conditional interval is approximate there). The data cannot
          say how a test stopped: survivors censored at a time a unit
          also failed (a type I test whose last failure was logged at
          its end) are read as type II, for every exact interval here.
          Each
          one-parameter family is ordered in its parameter, so ``cb`` (but on
          ``"df"``), ``quantile_cb``, ``mean_cb``, ``mrl_cb``,
          ``rmst_cb`` and ``cs_cb`` take ``"exact"`` too: the function
          at the ends of the parameter's interval. A maximum-likelihood
          fit with no offset, limited failure population, zero inflation
          or hazard ratio only.
        - ``"guaranteed"`` -- for a ``Weibull``: a bound that holds the
          true value with a chance of **at least** ``1 - alpha_ci``, with
          any number of units, where ``"lr"`` holds it with about that
          chance, and with few units less. About twice as wide as
          ``"lr"`` with 20 units or more, and wider than that for the
          quantiles of fewer. Failures at known ages, units still
          running, found failed or failed between two ages; not with
          truncation, an offset, a fixed parameter or weights yet. Also
          on ``cb`` (``sf``, ``ff`` and ``Hf``) and ``quantile_cb``, and the
          bounds of all of them hold together, with the same whole number as
          ``random_state`` or with none. The units are dealt into parts at
          random, once for a model and such a ``random_state``, which moves the
          bound a little. It is for units that are watched until ages that have
          nothing to do with when they or others fail: for a test that is
          stopped at a failure use ``"exact"``. See
          :doc:`/proofs/guaranteed_bounds`.

        The probability ``p`` of a ``Bernoulli``,
        ``FixedEventProbability`` or ``Binomial`` fit is bounded from its
        event and trial counts instead, and there the default is
        ``"exact"``, the Clopper-Pearson interval (as R's ``binom.test``
        and scipy's ``binomtest``), which holds its level at any sample
        size and gives the zero-failure (success-run) bound; ``"wald"``
        (on the logit scale) and ``"lr"`` are the options (see
        ``Bernoulli.fit``).

        A parameter fixed at fit time is known, so both methods give the
        degenerate interval at its value. A Wald bound does not exist
        where the parameter's variance (from the inverse observed
        information) is negative -- the information is not positive
        definite, typically because the estimate is at or near a boundary
        of the parameter space -- or where the estimate is on the edge of
        its support: it is ``nan`` there, with a warning saying why.
        Nor does it where the fit has no finite maximum
        (``model.maximum``): the curvature where the search stopped says
        nothing of the data, so the Wald bounds of :meth:`param_cb`,
        :meth:`cb` and the others are ``nan``, with a warning that names
        what to use instead. A parameter fixed at the fit keeps its bound,
        and so does ``f0`` where the zeros say nothing of the rest.

        Parameters
        ----------
        name : str
            The parameter, by name (e.g. ``"alpha"``; ``"lfp_p"`` for a
            limited-failure model, ``"f0"`` for a zero-inflated one). A
            distribution parameter named ``p`` (``Geometric``,
            ``NegativeBinomial``) is that parameter; the proportion,
            ``"p"`` before v0.23, is ``"lfp_p"`` (#608). The offset
            ``"gamma"`` has the likelihood-ratio and bootstrap bounds, and
            a Wald one where its likelihood is regular (Smith 1985): a
            Weibull, Gamma or LogLogistic with shape above 2 at the
            estimate, and a LogNormal. Its Wald bound is
            ``gamma -+ z se``, ``se`` from the inverse observed
            information over every fitted parameter, the offset's among
            them; an upper end past the smallest observation is reported
            as computed, with a warning. Elsewhere ``method="wald"`` on
            ``"gamma"`` is refused, saying why.
        alpha_ci : float, optional
            The significance level: 0.05 (the default) gives a 95% bound.
        bound : str, optional
            ``"two-sided"`` (the default), ``"upper"`` or ``"lower"``.
        method : str, optional
            ``"wald"`` (the default), ``"lr"``, ``"bootstrap"``, ``"bca"``,
            ``"pivotal"``, ``"exact"`` or ``"guaranteed"``, as above;
            ``"exact"`` (the
            default), ``"wald"``, ``"lr"``, ``"jeffreys"``, ``"bootstrap"``
            or ``"bca"`` for the probability models (the bootstrap
            resamples their trials).
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``
            or ``"bca"``. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples, the pivotal bound's
            simulations or the guaranteed bound's deals.
        n_sim : int, optional
            The number of simulated fits, with ``method="pivotal"``.
            Defaults to 9999, for which ``(n_sim + 1) a`` is a whole number
            at every tail probability ``a`` that is a multiple of 1e-4.

        Returns
        -------
        numpy array
            ``[lower, upper]`` for a two-sided bound, else the one bound.

        See Also
        --------
        bound_check : Check one such bound: the model is fitted again with the
            parameter held at it.
        coverage_check : Simulate how often such bounds hold the truth.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> model = Weibull.fit(Weibull.random(30, 10, 3))
        >>> model.param_cb("alpha")
        array([ 7.83345374, 10.56940099])
        >>> model.param_cb("beta", method="lr")
        array([1.82826755, 3.27740643])
        """
        check_alpha_ci(alpha_ci)
        probability_cb = getattr(self.dist, "_probability_cb", None)
        if probability_cb is not None:
            check_option("bound", bound, BOUNDS)
            if name in list(self.param_map):  # (any other is refused there)
                warn_past_tested(alpha_ci, method)
            return probability_cb(
                self, name, alpha_ci, bound, method, n_boot, random_state
            )
        asked = method
        if method is None:
            method = "wald"
        if asked is None and self.method == "MPP" and self.data is not None:
            # (the default, method='wald', is the bound refused)
            use = _use_methods(self._mpp_offered("param_cb"))
            raise ValueError(
                f"{self.dist.name}.param_cb has no default bound here: "
                "the default, method='wald', is refused, as "
                f"{_MPP_NO_COVARIANCE}. Use {use}."
            )
        if self._is_pivotal(method):
            check_option("bound", bound, BOUNDS)
            from . import _pivotal

            return _pivotal.param_cb_pivotal(
                self, name, alpha_ci, bound, n_sim, random_state
            )
        if self._is_guaranteed(method):
            check_option("bound", bound, BOUNDS)
            from . import _guaranteed

            return _guaranteed.param_cb(
                self, name, alpha_ci, bound, random_state
            )
        if self._is_exact("param_cb", method, bootstrap=True):
            check_option("bound", bound, BOUNDS)
            from . import _exact

            self._resolve_param_name(name)  # (an unknown name is refused)
            return _exact.param_cb(self, name, alpha_ci, bound)
        self._refuse_weighted_method(method, bootstrap=True)
        if self._is_lr("param_cb", method, bootstrap=True):
            from ._bound_check import advice

            check_option("bound", bound, BOUNDS)
            if name != "gamma" or not self.offset:
                self._resolve_param_name(name)  # (an unknown one is refused)
            warn_past_tested(
                alpha_ci, "lr", lambda: advice(self, name, alpha_ci, bound)
            )
            found = self._param_cb_lr(name, alpha_ci, bound)
            if self._other_peaks:
                i = list(self.dist.parameter_names).index(name)
                _peaks.warn_if_left_out(
                    self,
                    found,
                    lambda m: m.params[i],
                    name,
                    alpha_ci,
                    bound,
                )
            return found
        kind = self._boot_kind(method)
        if kind:
            check_option("bound", bound, BOUNDS)
            if not 0 < alpha_ci < 1:
                raise alpha_ci_error(alpha_ci)
            from . import _bootstrap

            return _bootstrap.param_cb_bootstrap(
                self, name, alpha_ci, bound, n_boot, random_state, kind
            )

        if name == "gamma" and self.offset:
            check_option("bound", bound, BOUNDS)
            self._refuse_unbounded_fit(method)
            if self.data is None:
                raise ValueError(
                    "param_cb('gamma') needs the data the model was fitted "
                    "to: this model was built from parameters, or restored "
                    "from a dict saved without its data (save it with "
                    "to_dict(with_data=True) to keep them)."
                )
            if self._is_fixed_param("gamma"):
                g = float(self.gamma)
                return np.array([g, g] if bound == "two-sided" else [g])
            from . import _offset_wald

            return _offset_wald.param_cb(self, alpha_ci, bound)
        is_core, idx = self._resolve_param_name(name)
        if is_core:
            self._warn_offset_wald("param_cb")
        if not is_core:
            with ignoring_warnings(message="This .* fit is not at a max"):
                # (its bound says so, where that matters to it)
                cov = self.covariance()
            p_hat = self.f0 if name == "f0" else self.lfp_p
            var = cov[idx, idx]
            param_bounds: tuple[float | None, float | None] = (0, 1)
        else:
            p_hat = self.params[idx]
            var = self._core_covariance()[idx, idx]
            param_bounds = self.dist.bounds[idx]

        check_option("bound", bound, BOUNDS)
        if bound == "two-sided":
            alpha = alpha_ci / 2
            bounds = np.array([-1, 1])
        elif bound == "lower":
            alpha = alpha_ci
            bounds = np.array([-1])
        else:
            alpha = alpha_ci
            bounds = np.array([1])

        # The edge only matters to the log and logit scales used below.
        edges = param_bounds if param_bounds in ((0, None), (0, 1)) else ()
        reason = wald_undefined(p_hat, var, *edges)
        if reason is not None:
            # Was nan with numpy's raw sqrt warning alone (#411).
            warn_wald_undefined(param_name(name), reason)
            return np.full(bounds.shape, np.nan)

        if param_bounds == (0, None):
            exponent = z(alpha) * np.sqrt(var) / p_hat
            bounds = -bounds * exponent
            return p_hat * np.exp(bounds)
        elif param_bounds == (0, 1):
            # Bounds on the logit keep the result within (0, 1)
            u_hat = np.log(p_hat / (1 - p_hat))
            diff = -bounds * z(alpha) * np.sqrt(var) / (p_hat * (1 - p_hat))
            # (expit: a proportion a hair from 1 overflowed numpy's exp)
            return expit(u_hat + diff)
        else:
            factor = z(alpha) * np.sqrt(var)
            bounds = -bounds * factor
            return p_hat + bounds

    def likelihood_contour(
        self, alpha_ci: float = 0.05, n_points: int = 100
    ) -> Any:
        r"""
        The joint likelihood-ratio confidence region of the model's two
        parameters: the contour around the estimate inside which every
        pair of values is one a likelihood-ratio test at level
        ``alpha_ci`` does not reject.

        ``param_cb(name, method="lr")`` bounds one parameter at a time;
        this region bounds the two together, and shows how they trade
        off (a Weibull's scale and shape are correlated, so the region
        is a tilted oval, not a rectangle). It covers the true pair with
        probability ``1 - alpha_ci`` in large samples. The contour is
        where the log-likelihood has fallen from its maximum by half the
        chi-squared critical value with two degrees of freedom:

        .. math::

            \log L(\theta) = \log L(\hat\theta) - \chi^2_{2, 1 - \alpha}/2,
            \qquad \chi^2_{2, 1 - \alpha} = -2 \log \alpha.

        It is found by root finding along ``n_points`` rays from the
        estimate (in each parameter's log, or logit, for a bounded one),
        at angles evenly spaced in the Wald metric, plus the four points
        where it is tangent to the axes, which are each parameter's
        profile-likelihood bounds at the same critical value.
        :func:`surpyval.plot_likelihood_contour` draws it, for one or
        more fits.

        Parameters
        ----------
        alpha_ci : float, optional
            The significance level; 0.05 (the default) gives the 95%
            joint region.
        n_points : int, optional
            The number of rays from the estimate. Defaults to 100.

        Returns
        -------
        LikelihoodContour
            The ``points`` of the contour (one column per parameter),
            the extremes of each parameter over the region (``bounds``),
            the estimate and the log-likelihood there and on the contour;
            ``to_dict()`` gives it as strict JSON.

        Raises
        ------
        ValueError
            For a model with other than two fitted parameters (one
            parameter's region is its interval, ``param_cb(name,
            method="lr")``; fix all but two at fit time for the contour
            of those two), an offset, limited-failure or zero-inflated
            model, a fit other than MLE, or a fit with weights ``w``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> x = [61.9, 74.2, 82.2, 106.3, 76.2, 40.7, 83.2, 42.3, 50.4]
        >>> model = Weibull.fit(x, c=[1, 0, 0, 0, 0, 0, 0, 1, 0])
        >>> contour = model.likelihood_contour(alpha_ci=0.1, n_points=40)
        >>> contour.params, contour.points.shape
        (['alpha', 'beta'], (44, 2))
        >>> bool(abs(contour.critical_value - 4.60517) < 1e-5)
        True
        """
        check_alpha_ci(alpha_ci)
        from .likelihood_contour import likelihood_contour

        return likelihood_contour(self, alpha_ci, n_points)

    def _resolve_param_name(self, name: str) -> tuple[bool, int]:
        """Locate the parameter ``name`` for a confidence bound.

        Returns ``(True, i)`` for the distribution's own ``i``-th
        parameter and ``(False, j)`` for the limited-failure proportion or
        the zero-inflation fraction, ``j`` being its index in the extended
        covariance, ``covariance()`` (core parameters, then ``p``, then
        ``f0``). The distribution's parameters are looked up first, so a
        ``Geometric`` ``p`` is never mistaken for the LFP proportion (which
        is then ``lfp_p``, see ``__init__``). Anything else -- the offset,
        or a name the model does not have -- raises a ``ValueError``
        naming the valid choices rather than a bare ``KeyError``.
        """
        if name in self.dist.param_map:
            return True, self.dist.param_map[name]
        if name == self.lfp_name:
            if not self.lfp:
                raise ValueError(f"'{name}' is only estimated for lfp models")
            return False, len(self.params)
        if name == "f0":
            if not self.zi:
                raise ValueError("'f0' is only estimated for zi models")
            return False, len(self.params) + int(self.lfp)
        if name == "gamma":
            if not self.offset:
                raise ValueError("'gamma' is only estimated for offset models")
            # The offset is out of the covariance (its Wald bound is
            # param_cb's own, ``_offset_wald``)
            raise ValueError(
                "The offset 'gamma' is not in the model's covariance: "
                "bound it with param_cb('gamma')."
            )
        valid = list(self.dist.parameter_names)
        if self.lfp:
            valid.append(self.lfp_name)
        if self.zi:
            valid.append("f0")
        raise ValueError(
            f"Unknown parameter {name!r}; expected one of {valid}"
        )

    @cached_property
    def surv_data(self) -> SurpyvalData:  # type: ignore[override]
        """The data of the fit, which gives them. A model restored from a
        dictionary written with ``to_dict(with_data=True)`` holds the same
        as its ``x``, ``c``, ``n`` and ``t`` arrays, and they are rebuilt from
        those when first asked for, by whichever method. A model without its
        data has no such attribute."""
        data = getattr(self, "data", None)
        if data is None:
            raise AttributeError("this model does not have its data")
        return SurpyvalData(
            x=data["x"],
            c=data["c"],
            n=data["n"],
            t=data["t"],
            w=data.get("w"),
        )

    def _ensure_surv_data(self) -> None:
        """Refuse a likelihood-ratio bound of a model without its data
        (``surv_data``): there is nothing to profile."""
        if not hasattr(self, "surv_data"):
            raise ValueError(
                "Likelihood-ratio bounds need the original data, which this "
                "model does not have (it was built from parameters, or "
                "restored from a dict saved without its data -- save it "
                "with to_dict(with_data=True) to keep them); use "
                "method='wald' (which uses the stored covariance)."
            )

    def _no_maximum(self) -> tuple[str, str] | None:
        """Why this fit has no bounds of any kind because it is not a
        maximum of its likelihood, which is unbounded where the search
        stopped, and what to use instead, as ``(why, use)``; ``None``
        otherwise. The family says (``_no_maximum``: a Beta4 end run onto
        its extreme observation, #1862); an offset run onto the first
        failure is refused by the offset's searches (#1689)."""
        family = getattr(self.dist, "_no_maximum", None)
        if family is None or self.method != "MLE" or self.offset:
            return None
        if self.data is None:
            # restored without its data: as the dict recorded it
            if not self._saved_no_maximum:
                return None
            return self.dist._no_maximum_without_data()
        self._ensure_surv_data()
        names = list(self.dist.parameter_names)
        fixed = {
            name
            for name, i in self.param_map.items()
            if i in self._user_fixed_idx()
        }
        with np.errstate(all="ignore"):
            return family(self.surv_data, self.params[: len(names)], fixed)

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """Which Wald bounds of a fit with no finite maximum are right all
        the same (``utils.wald_maximum``). The distribution runs to a
        simpler law, or on without end, and every function of it depends on
        where the search stopped. What stays is a parameter fixed at the
        fit, and the share ``f0`` that failed at 0 where the likelihood is
        a product of one factor in ``f0`` alone, the binomial of the zeros,
        and one in the distribution's parameters."""
        if name != "param_cb":
            return False
        return self._is_fixed_param(given["name"]) or (
            given["name"] == "f0" and self._zeros_apart()
        )

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound, where this fit has it: it is measured
        from the highest likelihood, not from its curvature. (Not the
        bootstrap, which warns on such a fit that it is no confidence
        bound.)"""
        if self.data is None:
            return ""
        try:
            with ignoring_warnings():
                self._refuse_weighted_method("lr", bootstrap=True)
                self._bound_kind(name, "lr", bootstrap=True)
                self._lr_extended()
        except ValueError:
            return ""
        return "method='lr'"

    @property
    def _at_an_end(self) -> str:
        """The parameter whose best value is the end of its range, with that
        (``"p = 1"``), of a family that has a law there
        (``_law_at_end``); ``""`` for any other fit."""
        if (
            self.maximum != "verified"
            or getattr(self.dist, "_law_at_end", None) is None
        ):
            return ""
        for name, value, ends in zip(
            self.dist.parameter_names, self.params, self.dist.bounds
        ):
            if value in ends and value == self.dist._law_at_end:
                return f"{name} = {value:g}"
        return ""

    def _zeros_apart(self) -> bool:
        """Whether the likelihood of a zero-inflated fit is
        ``f0 ** zeros * (1 - f0) ** others`` times a factor without ``f0``:
        a distribution above 0 only, with no offset or limited share, and
        every other row seen at, or known only to end past, an age above 0
        by a unit watched from the start."""
        plain = self.zi and not (self.offset or self.lfp or self.hr != 1)
        if not plain or self.data is None:
            return False
        if self.dist.discrete or not self.dist.support[0] == 0:
            return False
        self._ensure_surv_data()
        data = self.surv_data
        c = np.asarray(data.c)
        lower = np.asarray(data.x, dtype=float)
        lower = lower[:, 0] if lower.ndim == 2 else lower
        t = np.asarray(data.t, dtype=float)
        return bool(
            not np.any(c == -1)
            and not np.any((c == 2) & ~(lower > 0))
            and np.all(t[:, 0] <= 0)
            and np.all(np.isposinf(t[:, 1]))
        )

    def _refuse_no_maximum(self, name: str) -> None:
        """Refuse the bound method ``name`` of a fit with no maximum
        (:meth:`_no_maximum`), whatever its ``method=``: Wald, likelihood
        ratio and bootstrap alike, as the maintainer decided (#1862).
        Every bound method calls it before anything else is computed."""
        if self._is_solved_uniform():
            from .fitters.direct_uniform import NO_BOUND

            raise ValueError(
                f"{self.dist.name}.{name} has no bound on this fit, of any "
                "kind (method='wald', the default, 'lr', 'bootstrap', 'bca' "
                f"or 'exact'): {NO_BOUND}."
            )
        no_maximum = self._no_maximum()
        if no_maximum is None:
            return
        why, use = no_maximum
        raise ValueError(
            f"{self.dist.name}.{name} has no bound on this fit, of any "
            "kind (method='wald', the default, 'lr', 'bootstrap' or 'bca'): "
            f"{why}. Use {use}."
        )

    #: What was found for a Uniform on censored data (``direct_uniform``)
    _solved_uniform: Any = None

    def _is_solved_uniform(self) -> bool:
        """Whether this is a Uniform solved for on data with censored rows,
        which has no bound of any kind."""
        from .fitters.direct_shape import DIRECT

        return (
            self.dist.name == "Uniform"
            and self.method == "MLE"
            and getattr(self, "optimizer", None) == DIRECT
        )

    def _is_fixed_param(self, name: str) -> bool:
        """Whether ``name`` was fixed at fit time."""
        # fixed_idx indexes param_map (which leads with gamma for an
        # offset model and ends with p / f0), so look the name up there.
        return self.param_map.get(name) in self._user_fixed_idx()

    def _how_found(self) -> dict[str, Any]:
        """How the fit was found, for a saved model: its ``optimizer``, and by
        another measure than a likelihood whether the search ``settled`` and,
        by moments, the ``mismatch`` that it left. Empty for a model that was
        not fitted, or was read from a dictionary that did not say."""
        if self._saved_how_found is not None:
            return self._saved_how_found
        optimizer = getattr(self, "optimizer", None)
        if optimizer is None:
            return {}
        found: dict[str, Any] = {"optimizer": str(optimizer)}
        if getattr(self, "_users_fitter", False):
            found["users_class"] = True
        if self.method == "MLE":
            return found
        res = getattr(self, "res", None)
        ended = getattr(res, "success", None)
        if ended is not None:
            found["settled"] = bool(ended)
        if self.method == "MOM":
            # (a closed form leaves none)
            found["mismatch"] = 0.0 if res is None else float(res.fun)
        return found

    def _user_fixed_idx(self) -> set:
        """``param_map`` indices of the parameters the user fixed at fit
        time (empty set for models without fitting info, e.g.
        ``from_params``). Without an offset these are the core-parameter
        indices; the likelihood-ratio bounds that read them as such reject
        offset models."""
        if self._later is not None and "fitting_info" not in self.__dict__:
            # (a fit that left its start for later has every one free)
            return set()
        info = getattr(self, "fitting_info", None) or {}
        return set(info.get("fixed_idx", []) or [])

    def _plain(self) -> bool:
        """Whether the model has no offset, limited-failure or
        zero-inflation part (``gamma = 0``, ``lfp_p = 1``, ``f0 = 0``):
        then ``sf``, ``ff`` and ``df`` are the distribution's own, whose
        support guard holds them at their edge values below 0 as the
        model's transforms do, and the transforms -- identities here, but
        five passes over the query on a large array -- are skipped
        (#642)."""
        return bool(
            self.gamma == 0
            and self.lfp_p == 1
            and self.f0 == 0
            and self.hr == 1
        )

    def _fails_early(self) -> bool:
        """Whether some units fail before 0 beside a mass ``f0`` at 0: a
        zero-inflated model with a negative offset. For any other the
        failure probability before 0 is 0."""
        return bool(self.f0 != 0 and self.gamma < 0)

    def _early_share(
        self, core: Any = None, p: Any = None, f0: Any = 0
    ) -> Any:
        """The probability of failing before 0 of a model that
        :meth:`_fails_early`, ``(p - f0) F_b(-gamma)`` (to the count before
        for a discrete distribution), and 0 for any other: at the model's
        parameters, or at ``(core, p, f0)``."""
        if not self._fails_early():
            return 0.0
        if core is None:
            core, p, f0 = self.params, self.lfp_p, self.f0
        y = -float(self.gamma)
        if self.dist.discrete:
            y = float(onp.ceil(y)) - 1.0
        if y < float(self.dist.support[0]):
            return 0.0
        return (p - f0) * self.dist.ff(onp.array([y]), *core)[0]

    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""

        Survival (or Reliability) function for a distribution using the
        parameters found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the survival
            function will be calculated.

        Returns
        -------

        sf : scalar or numpy array
            The scalar value of the survival function of the distribution if
            a scalar was passed. If an array like object was passed then a
            numpy array is returned with the value of the survival function at
            each corresponding value in the input array.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.sf(2)
        np.float64(0.9920319148370607)
        >>> model.sf([1, 2, 3, 4, 5])
        array([0.9990005 , 0.99203191, 0.97336124, 0.938005  , 0.8824969 ])
        """
        refuse_time_values(x, "x")
        x = _query_array(x)
        if self.hr != 1:
            return _hr.sf(self, x)
        if self._plain():
            # (+ 0.0: a -0.0 is 0.0, as the transforms made it)
            return _scalar(self.dist.sf(x, *self.params) + 0.0)
        xg = x - self.gamma  # type: ignore[operator]
        base_sf = self.dist.sf(xg, *self.params)
        # Below the (possibly offset) support the base distribution has not
        # started: clamp to R0 = 1 rather than evaluating the base function
        # at a negative argument (#256).
        s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
        base_sf = np.where(xg < s0, 1.0, base_sf)
        out = 1 - self.lfp_p + (self.lfp_p - self.f0) * base_sf
        if self.f0 != 0:
            # The zero-inflation mass sits at 0, so before 0 only the
            # continuous part has failed, if its offset is below 0.
            before = 1.0
            if self._fails_early():
                before = 1 - (self.lfp_p - self.f0) * np.where(
                    xg < s0, 0.0, self.dist.ff(xg, *self.params)
                )
            out = np.where(np.asarray(x) < 0, before, out)[()]
        return out

    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""

        The cumulative distribution function, or failure function, for a
        distribution using the parameters found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the failure function
            (CDF) will be calculated.

        Returns
        -------

        ff : scalar or numpy array
            The scalar value of the CDF of the distribution if a scalar was
            passed. If an array like object was passed then a numpy array is
            returned with the value of the CDF at each corresponding value in
            the input array.

        Examples
        --------

        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.ff(2)
        np.float64(0.007968085162939372)
        >>> model.ff([1, 2, 3, 4, 5])
        array([0.0009995 , 0.00796809, 0.02663876, 0.061995  , 0.1175031 ])
        """
        refuse_time_values(x, "x")
        x = _query_array(x)
        if self.hr != 1:
            return _hr.ff(self, x)
        if self._plain():
            return _scalar(self.dist.ff(x, *self.params) + 0.0)
        xg = x - self.gamma  # type: ignore[operator]
        base_ff = self.dist.ff(xg, *self.params)
        # Below the (possibly offset) support the base CDF is 0; evaluating
        # the base function at a negative argument gave F < 0 (#256).
        s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
        base_ff = np.where(xg < s0, 0.0, base_ff)
        out = self.f0 + (self.lfp_p - self.f0) * base_ff
        if self.f0 != 0:
            # The zero-inflation mass f0 arrives at 0, not before it.
            before = 0.0
            if self._fails_early():
                before = (self.lfp_p - self.f0) * base_ff
            out = np.where(np.asarray(x) < 0, before, out)[()]
        return out

    def df(self, x: npt.ArrayLike, continuous: bool = False) -> npt.NDArray:
        r"""

        The density function for a distribution using the parameters found
        in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the density function
            will be calculated.
        continuous : bool, optional
            Only matters for a zero-inflated model. If :code:`True`, return
            the density of the continuous part alone, ``p - f0`` times
            the base density at ``x - gamma``, with no point mass at 0:
            it integrates to
            ``p - f0``, so it is the one to integrate numerically (a
            convolution, the trapezoidal rule). Defaults to
            :code:`False`, which returns the point mass ``f0`` at
            exactly 0, as the likelihood uses it.

        Returns
        -------

        df : scalar or numpy array
            The scalar value of the density function of the distribution if
            a scalar was passed. If an array like object was passed then a
            numpy array is returned with the value of the density function at
            each corresponding value in the input array.

        Examples
        --------

        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.df(2)
        np.float64(0.01190438297804473)
        >>> model.df([1, 2, 3, 4, 5])
        array([0.002997  , 0.01190438, 0.02628075, 0.04502424, 0.06618727])

        For a zero-inflated model, ``df(0)`` is the point mass ``f0`` (a
        probability, not a density); ``continuous=True`` leaves it out:

        >>> zi = Weibull.from_params([100, 2], f0=0.1)
        >>> zi.df(0.0), zi.df(0.0, continuous=True)
        (np.float64(0.1), np.float64(0.0))

        Notes
        -----
        A zero-inflated model is a mixture of a point mass ``f0`` at 0 and
        a continuous part of mass ``p - f0``. By default ``df`` returns the
        point mass itself at exactly ``x == 0``, since that is the
        probability an observation at 0 gets in the likelihood. A density
        integrated over a grid that starts at 0 then counts a spurious
        ``f0 * dx / 2`` (trapezoidal rule); use ``continuous=True`` for
        that, and add the mass ``f0`` at 0 separately if it is wanted.
        """
        refuse_time_values(x, "x")
        x = _query_array(x)
        if self.hr != 1:
            return _hr.df(self, x, continuous)
        if self._plain():
            return _scalar(self.dist.df(x, *self.params))
        xg = x - self.gamma  # type: ignore[operator]
        base_df = self.dist.df(xg, *self.params)
        # Below the (possibly offset) support the density is 0 (#256).
        s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
        base_df = np.where(xg < s0, 0.0, base_df)
        if self.f0 == 0 or continuous:
            # (p - f0) is p itself without zero inflation
            df = (self.lfp_p - self.f0) * base_df
        else:
            # The continuous part carries mass (p - f0) — the same constant
            # as sf/ff and the likelihood; (1 - f0) * p was inconsistent
            # with them for combined LFP + ZI models (#256). [()] makes a
            # scalar argument give a scalar, not a 0-d array.
            at_0 = self.f0
            if self.dist.discrete and self._fails_early():
                # (counts of the distribution's own at 0 beside the mass)
                at_0 = at_0 + (self.lfp_p - self.f0) * base_df
            df = np.where(x == 0, at_0, (self.lfp_p - self.f0) * base_df)[()]
        return df

    def hf(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""
        The instantaneous hazard function for a distribution using the
        parameters found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the instantaneous
            hazard function will be calculated.

        Returns
        -------

        hf : scalar or numpy array
            The scalar value of the instantaneous hazard function of the
            distribution if a scalar was passed. If an array like object was
            passed then a numpy array is returned with the value of the
            instantaneous hazard function at each corresponding value in
            the input array.

        Examples
        --------

        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.hf(2)
        np.float64(0.012000000000000002)
        >>> model.hf([1, 2, 3, 4, 5])
        array([0.003, 0.012, 0.027, 0.048, 0.075])

        A zero-inflated model's hazard at 0 is the point mass's discrete
        hazard, ``f0``:

        >>> zi = Weibull.from_params([10, 3], f0=0.2)
        >>> zi.hf([0.0, 2.0])
        array([0.2  , 0.012])

        Notes
        -----
        It is ``df(x) / sf(x)`` (for a discrete distribution ``df(k) /
        sf(k - 1)``, the probability of failing at ``k`` given survival to
        it). A zero-inflated model's point mass at 0 is a discrete hazard
        too: ``hf(0) = df(0) / sf(0-) = f0``, the probability of failing at
        0 given survival to it; ``Hf`` jumps there by ``-log(1 - f0)``. (With a
        negative offset ``sf(0-)`` is below 1, and the hazard above ``f0``.)
        """
        refuse_time_values(x, "x")
        x = _query_array(x)
        if self.hr != 1:
            return _hr.hf(self, x)
        if (self.lfp_p == 1) and (self.f0 == 0):
            xg = x - self.gamma  # type: ignore[operator]
            s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
            out = np.where(xg < s0, 0.0, self.dist.hf(xg, *self.params))
            # ``np.where`` hands back a 0-d array for scalar input, so a
            # scalar argument used to come out as ``array(0.012)`` while
            # every sibling method returned a numpy scalar. ``[()]`` is a
            # no-op on a real array and unwraps the 0-d case.
            return out[()]
        elif self.dist.discrete:
            # A discrete hazard is conditioned on survival to the step
            # before, h(k) = P(T = k) / R(k - 1), as the distributions'
            # own hf; df / sf(k) disagreed with it for an LFP or ZI model.
            return self.df(x) / self.sf(np.asarray(x, dtype=float) - 1.0)
        else:
            sf = self.sf(x)
            gone = sf == 0
            if not np.any(gone):
                out = self.df(x) / sf
            else:
                # Only a zero-inflated model's survival reaches 0 (an
                # LFP's stays at 1 - p), and past 0 its 1 - f0 cancels:
                # the hazard is the base's, where df / sf was 0 / 0 (#561).
                xg = np.asarray(x, dtype=float) - self.gamma
                base = self.dist.hf(xg, *self.params)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = np.where(gone, base, self.df(x) / sf)
            if self.f0 != 0:
                # The point mass at 0 is a discrete hazard there, conditioned
                # on survival to just before 0 (which is 1), as a discrete
                # distribution's: f0 / sf(0-) = f0. df / sf(0) was the odds
                # f0 / (1 - f0) (#728).
                at_0 = self.f0 / (1.0 - self._early_share())
                out = np.where(np.asarray(x) == 0, at_0, out)
            return np.asarray(out)[()]

    def Hf(self, x: npt.ArrayLike) -> npt.NDArray:
        """
        The cumulative hazard function for a distribution using the
        parameters found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the cumulative
            hazard function will be calculated

        Returns
        -------

        Hf : scalar or numpy array
            The scalar value of the cumulative hazard function of the
            distribution if a scalar was passed. If an array like object was
            passed then a numpy array is returned with the value of the
            cumulative hazard function at each corresponding value in the
            input array.

        Notes
        -----
        It is ``-log sf(x)``. A zero-inflated model's is ``-log(1 - f0) +
        H(x)`` from 0 on (its survival is ``(1 - f0) R(x)``; before 0, which
        only a negative offset reaches, the mass has not arrived), so it stays
        finite far in the tail, where ``sf`` underflows to 0 (#710). A
        limited failure population's is ``-log(1 - ff(x))`` where ``ff`` is
        below 1/2, accurate where ``ff`` is tiny and ``sf`` rounds to 1
        (#728); its survival stays above ``1 - p`` in the upper tail.

        Examples
        --------

        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.Hf(2)
        np.float64(0.008000000000000002)
        >>> model.Hf([1, 2, 3, 4, 5])
        array([0.001, 0.008, 0.027, 0.064, 0.125])
        >>> zi = Weibull.from_params([10, 3], f0=0.1)
        >>> zi.Hf([0.0, 1000.0]).round(4)
        array([1.0536e-01, 1.0000e+06])
        """
        refuse_time_values(x, "x")
        x = _query_array(x)
        if self.hr != 1:
            return _hr.Hf(self, x)

        if (self.lfp_p == 1) and (self.f0 == 0):
            xg = x - self.gamma  # type: ignore[operator]
            s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
            out = np.where(xg < s0, 0.0, self.dist.Hf(xg, *self.params))
            return out[()]
        elif self.lfp_p == 1:
            # Zero inflation alone: sf = (1 - f0) R(x - gamma) from 0 on,
            # so Hf = -log(1 - f0) + H(x - gamma), finite far past where
            # sf underflows (-log sf was inf there, #710).
            xg = np.asarray(x, dtype=float) - self.gamma
            s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
            below = xg < s0
            with np.errstate(invalid="ignore"):
                H = self.dist.Hf(np.where(below, s0 + 1e-10, xg), *self.params)
            H = np.where(below, 0.0, H)
            before = 0.0
            if self._fails_early():
                # (only the continuous part has failed)
                F = self.dist.ff(np.where(below, s0 + 1e-10, xg), *self.params)
                F = np.where(below, 0.0, F)
                before = 0.0 - np.log1p(-(1 - self.f0) * F)
            out = np.where(np.asarray(x) < 0, before, -np.log1p(-self.f0) + H)
            return out[()]
        else:
            # A limited failure population: -log(1 - ff) from the failure
            # probability where it is below 1/2, f0 + (p - f0) F, which
            # keeps its digits where it is tiny (1 - ff rounds to 1 there,
            # and -log sf was 0, #728); -log sf elsewhere, which stays above
            # 1 - p, so neither underflows. 0.0 - log(...) rather than
            # -log(...): where sf is exactly 1 (before 0, or before the
            # offset) the latter gave -0.0.
            ff = np.asarray(self.ff(x))
            with np.errstate(divide="ignore", invalid="ignore"):
                H = np.where(
                    ff < 0.5, 0.0 - np.log1p(-ff), 0.0 - np.log(self.sf(x))
                )
            return H[()]

    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        r"""

        The quantile function for a distribution using the parameters found
        in the ``.params`` attribute.

        Parameters
        ----------
        p : array like or scalar
            The values, which must be between 0 and 1, at which the the
            quantile will be calculated

        Returns
        -------
        qf : scalar or numpy array
            The scalar value of the quantile of the distribution if a
            scalar was passed. If an array like object was passed then a
            numpy array is returned with the value of the quantile at each
            corresponding value in the input array.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.qf(0.2)
        np.float64(6.06542793124108)
        >>> model.qf([.1, .2, .3, .4, .5])
        array([4.72308719, 6.06542793, 7.09181722, 7.99387877, 8.84997045])

        Notes
        -----
        For a model with a limited-failure (cure) fraction the failure
        function only reaches ``lfp_p`` in the limit, so any quantile at or
        above ``lfp_p`` is infinite (that proportion of the population never
        fails). For a zero-inflated model the mass ``f0`` sits at 0 (not at
        the offset),
        so quantiles at or below ``f0`` return 0. With a negative offset
        some fail before 0, the share ``ff(0-) = (lfp_p - f0) F(-gamma)``:
        their quantiles are below 0, and those from there to ``ff(0-) +
        f0`` are 0. A probability outside
        [0, 1] gives NaN, as scipy's ``ppf`` does, with a warning (it is
        most often a percentage given for a probability: ``qf(10)`` for
        the B10 life, which is ``qf(0.1)``); NaN gives NaN.

        Each of the steps for ``f0``, ``lfp_p`` and ``gamma`` is taken only
        where it changes something, and the probabilities are checked
        once, here: a model without them gives its distribution's own
        ``qf`` at no further cost (with a -0.0 as 0.0) (#769).
        """
        if self.hr != 1:
            return _hr.qf(self, p)
        if isinstance(p, ArrayBox):
            return self._qf_checked(p)
        if isinstance(p, list):
            p = onp.array(p)
        u = numeric_array(p, "p")
        scalar = u.ndim == 0
        u = onp.atleast_1d(u)
        formula = _unchecked_qf(self.dist)
        f0, lfp_p = self.f0, self.lfp_p
        if formula is None or self._fails_early():
            return self._qf_checked(p)
        span = unit_interval_range(u)
        if span is None or not f0 < lfp_p:
            # NaN, or a probability outside [0, 1], to be checked for and
            # warned of: the full path.
            return self._qf_checked(p)
        # The steps of ``_qf_checked`` that set a quantile outright, where
        # they change anything: the zero-inflation mass at 0, and the
        # cure fraction's infinite quantiles.
        lo, hi = span
        at_zero = None
        if (f0 > 0 or getattr(self.dist, "discrete", False)) and lo <= f0:
            at_zero = u <= f0
        never = u >= lfp_p if lfp_p < 1 and hi >= lfp_p else None
        # Under the floating-point settings of ``_qf_checked``: the
        # distribution's (``_array_inputs``) inside the model's.
        if f0 == 0 and lfp_p == 1:
            base = u
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                base = onp.subtract(u, f0)
                onp.divide(base, lfp_p - f0, out=base)
            # No clip to [0, 1] (#798): rounding keeps the quotient of
            # any probability between f0 and lfp_p in [0, 1], so a clip
            # changes only those whose quantiles are set outright below.
            # It sent them to 0 and 1, where the formula takes the log of
            # 0, a path slow enough to take half again the formula's time
            # on 1e6 values; they are given 0.5 instead, in one pass.
            if at_zero is not None and never is not None:
                onp.putmask(base, at_zero | never, 0.5)
            elif at_zero is not None:
                onp.putmask(base, at_zero, 0.5)
            elif never is not None:
                onp.putmask(base, never, 0.5)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            q = formula(self.dist, base, *self.params)
        if self.gamma == 0:
            # 0 + q raises no floating-point error
            q = _plus(self.gamma, q, u)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                q = _plus(self.gamma, q, u)
        if onp.shape(q) != u.shape:
            # A formula that gives other than one value per probability:
            # the full path broadcasts it.
            return self._qf_checked(p)
        if at_zero is not None:
            q = _put(q, at_zero, 0.0, u)
        if never is not None:
            q = _put(q, never, np.inf, u)
        q = (np if isinstance(q, ArrayBox) else onp).asarray(q, dtype=float)
        return q[0] if scalar else q

    def _qf_checked(self, p: Any) -> Any:
        """``qf`` with every step taken, and the probabilities checked for
        NaN and [0, 1] here and again in the distribution's ``qf``: for
        such probabilities, an autograd box, or a distribution ``qf`` of
        its own. ``qf`` gives the same values, faster, for the rest."""
        if isinstance(p, list):
            p = np.array(p)
        u = np.asarray(p, dtype=float)
        scalar = u.ndim == 0
        u = np.atleast_1d(u)

        # Invert the mixture failure function
        #   F(x) = f0 + (p - f0) F0(x - gamma):
        #   u <= f0    -> the zero-inflation mass, which sits at 0
        #   f0 < u < p -> gamma + F0^{-1}((u - f0) / (p - f0))
        #   u >= p     -> beyond the attainable proportion (cure), so infinite
        with np.errstate(divide="ignore", invalid="ignore"):
            early = self._early_share()
            # (before the mass at 0 for a model that fails before it)
            behind = np.where(u < early, 0.0, self.f0)
            base = (u - behind) / (self.lfp_p - self.f0)
            base = np.clip(base, 0.0, 1.0)
            # base == 1 (the u >= p region) makes the base quantile diverge;
            # it is overwritten with inf just below, so silence it here.
            q = self.gamma + self.dist.qf(base, *self.params)
        # The zero-inflation mass sits at 0 — consistent with df (mass at
        # x == 0), ff(0) = f0 and the likelihood — not at the offset (#256).
        # Only where there is such a mass: with none, a continuous
        # distribution's qf(0) is the start of its support (a Normal's
        # -inf; it was 0). A discrete one keeps 0 (Poisson's own qf(0) is
        # scipy's -1).
        at_zero = (self.f0 > 0) or getattr(self.dist, "discrete", False)
        q = np.where(at_zero & (u >= early) & (u <= early + self.f0), 0.0, q)
        # Only with a cure fraction: otherwise qf(1) is the end of the
        # support (a Uniform's upper bound; it was inf).
        q = np.where((self.lfp_p < 1) & (u >= self.lfp_p), np.inf, q)
        # A probability outside [0, 1] has no quantile: NaN, as scipy's
        # ``ppf`` and ``CustomDistribution.qf`` (#437) give. It was inf
        # above 1 and 0 below 0, even for a Normal (#485). It is a
        # mistake, not a missing value, so it is warned of (#576).
        q = np.where(warn_outside_unit_interval(u), np.nan, q)
        q = np.asarray(q, dtype=float)
        return q[0] if scalar else q

    def isf(self, s: npt.ArrayLike) -> npt.NDArray:
        r"""
        The inverse survival function: the time at which the survival
        function is ``s`` (scipy's name), ``qf(1 - s)`` without rounding
        ``1 - s``.

        Parameters
        ----------

        s : array like or scalar
            The survival probabilities, between 0 and 1.

        Returns
        -------

        isf : scalar or numpy array
            The times at which the model's survival function is ``s``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.isf(0.5)
        np.float64(8.849970445005177)
        >>> t = model.isf(1e-300)
        >>> float(model.sf(t))
        1e-300

        Notes
        -----
        ``qf`` cannot reach far into the upper tail: ``1 - s`` rounds to 1
        once ``s`` is below 1.1e-16, where ``qf`` gives the end of the
        support. ``isf`` takes ``s`` itself, so ``isf(sf(t))`` gives back
        ``t`` there. A limited failure population's survival never falls
        below ``1 - p``: ``isf`` is ``inf`` at or below it. A
        zero-inflated model's ``isf`` is 0 at or above ``1 - f0`` (wherever
        its ``qf`` is 0). A probability outside [0, 1] gives NaN, with a
        warning.
        """
        if self.hr != 1:
            return _hr.isf(self, s)
        if isinstance(s, (list, tuple)):
            s = np.array(s, dtype=float)
        if self._plain() and not self.dist.discrete:
            # (+ 0.0: a -0.0 is 0.0, as qf makes it)
            return _scalar(self.dist.isf(s, *self.params) + 0.0)
        u = np.asarray(s, dtype=float)
        scalar = u.ndim == 0
        u = np.atleast_1d(u)
        bad = warn_outside_unit_interval(u)
        never = 1.0 - self.lfp_p
        # sf = 1 - p + (p - f0) R(x - gamma) from 0 on
        early = self._early_share()
        ahead = never + np.where(u > 1.0 - early, self.f0, 0.0)
        base = (u - ahead) / (self.lfp_p - self.f0)
        inside = ~bad & (base > 0) & (base < 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = self.gamma + self.dist.isf(
                np.where(inside, base, 0.5), *self.params
            )
        q = np.where(~bad & (base <= 0), np.inf, q)
        at_zero = (self.f0 > 0) or getattr(self.dist, "discrete", False)
        if at_zero:
            at_0 = (u >= 1.0 - self.f0 - early) & (u <= 1.0 - early)
            q = np.where(~bad & at_0, 0.0, q)
            if early > 0:
                start = self.gamma + float(self.dist.support[0])
                q = np.where(~bad & (u >= 1.0), start, q)
        else:
            q = np.where(
                ~bad & (base >= 1),
                self.gamma + self.dist.isf(1.0, *self.params),
                q,
            )
        q = np.asarray(np.where(bad, np.nan, q), dtype=float) + 0.0
        return q[0] if scalar else q

    def cs(self, x: npt.ArrayLike, given: npt.ArrayLike) -> npt.NDArray:
        r"""

        The conditional survival of the model; that is, the probability
        that an item that has survived to ``given`` survives a further ``x``:

        .. math::
            R(x, given) = \frac{R(x + given)}{R(given)}
            = e^{-(H(x + given) - H(given))}

        .. versionchanged:: 0.22
           The time already survived is ``given`` (it was ``X``), the
           name the regression models' ``sf_tvc(..., given=)`` uses.

        .. versionchanged:: 0.23
           ``X`` is removed.

        .. versionchanged:: 0.24
           From the cumulative hazard, so finite where ``sf(given)``
           underflows (#660).

        Parameters
        ----------

        x : array like or scalar
            The further durations at which conditional survival is to be
            calculated.
        given : array like or scalar
            The value(s) at which it is known the item has survived

        Returns
        -------

        cs : array
            The conditional survival probability.

        Examples
        --------

        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.cs(11, 10)
        np.float64(0.00025840046151723767)

        Far in the tail, where the survival to ``given`` underflows to 0:

        >>> model = Weibull.from_params([100, 3])
        >>> model.sf(1000)
        np.float64(0.0)
        >>> round(float(model.cs(1, 1000)), 6)
        0.049638

        Notes
        -----
        It is computed from the model's own cumulative hazard, the second
        form above, so it stays exact where :math:`R(given)` underflows to
        0 far in the upper tail. A limited-failure proportion ``lfp_p``, a
        zero-inflation fraction ``f0`` and an offset ``gamma`` all enter
        it: the never-failing units still count among the survivors at
        ``given``, and survival to a ``given`` before the offset is
        certain. Where :math:`H(given)` is infinite (the model says no unit
        survives to ``given``) the conditional survival is undefined and
        ``nan`` is returned.
        """
        x_arr = np.asarray(x, dtype=float)
        given_arr = np.asarray(given, dtype=float)
        given_g = given_arr - self.gamma
        s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
        with np.errstate(all="ignore"):
            # From the model's own cumulative hazard. Handing the shifted
            # given to ``dist.cs`` ignored p and f0 entirely (0.29 instead
            # of 0.67 for p = 0.7) and, for a given before the offset,
            # evaluated the base sf at a negative time (1.0 or nan instead
            # of 0.96). The hazards rather than the ratio of sf, so it
            # stays finite where sf(given) underflows (#660).
            H_given = np.asarray(self.Hf(given_arr), dtype=float)
            H_end = np.asarray(self.Hf(x_arr + given_arr), dtype=float)
            cs = np.where(np.isinf(H_given), np.nan, np.exp(H_given - H_end))
            if (self.lfp_p == 1) and (self.f0 == 0) and (self.hr == 1):
                # A plain model inside its support keeps the
                # distribution's own form, which is exact where the ratio
                # cancels in the far tail (the memoryless Exponential).
                inside = np.broadcast_to(given_g >= s0, cs.shape)
                if inside.any():
                    given_g_safe = np.where(given_g >= s0, given_g, s0)
                    own = np.asarray(
                        self.dist.cs(x_arr, given_g_safe, *self.params),
                        dtype=float,
                    )
                    cs = np.where(inside, own, cs)
        cs = np.where(cs > 1.0, 1.0, cs)
        return cs[()]

    @wald_needs_a_maximum
    def cs_cb(
        self,
        x: npt.ArrayLike,
        given: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        on: str = "sf",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the conditional survival :meth:`cs`, or on
        the chance of failing in the next window: for an item that has
        survived to ``given``, the chance it survives (``on="sf"``) or
        fails (``on="ff"``) within a further ``x``.

        In words: an item aged ``given`` has come through the risk it met
        so far; what is left is the risk between ``given`` and
        ``given + x``. That risk is the cumulative hazard over the window,

        .. math::
            \Delta H = H(given + x) - H(given), \qquad
            R(x \mid given) = e^{-\Delta H}, \qquad
            F(x \mid given) = 1 - e^{-\Delta H},

        and the bounds are bounds on :math:`\Delta H`, carried through
        those maps. At ``given = 0`` they are :meth:`cb`'s at ``x``.

        Parameters
        ----------

        x : array like or scalar
            The window lengths, at or above 0.
        given : array like or scalar
            The ages already survived, broadcast against ``x``.
        alpha_ci : scalar, optional
            The level of significance. Defaults to 0.05.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis.
        on : ('sf', 'ff', 'Hf'), str, optional
            ``'sf'`` (the default) bounds the conditional survival,
            ``'ff'`` the conditional failure probability ``1 - cs``,
            ``'Hf'`` the cumulative hazard over the window.
        method : ('wald', 'lr', 'bootstrap', 'bca', 'exact'), str, optional
            ``"wald"`` (default) is the delta method on the log of
            :math:`\Delta H`, from its gradient in the parameters (with a
            limited failure population's and zero inflation's) and their
            covariance, as :meth:`cb`'s on the log of the cumulative
            hazard; an offset is held at its estimate, with a warning, as
            there. ``"lr"`` is the likelihood-ratio bound: the extreme of
            :math:`\Delta H` over the parameters' likelihood region (an
            offset's included). ``"bootstrap"`` and ``"bca"`` are the case
            bootstrap's percentile and BCa intervals of the refits'
            :math:`\Delta H` (the refits of :meth:`cb`'s bootstrap, the
            offset's included), carried through the same maps.
            ``"exact"``, for the families and data of
            :meth:`param_cb`'s ``"exact"``: the conditional survival at
            the ends of the parameter's exact interval.
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``
            or ``"bca"``. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------

        cb : scalar or numpy array
            The bound(s), shaped as the broadcast of ``x`` and ``given``.
            Where nothing can happen in the window (it is empty, or ends
            before the support starts) the bound is the value itself;
            where :meth:`cs` is ``nan`` (the model says no item survives
            to ``given``), so is the bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> model = Weibull.fit(Weibull.random(30, 10, 3))

        The chance an item aged 8 fails in the next 2, and its bounds:

        >>> round(1 - float(model.cs(2, 8)), 4)
        0.4177
        >>> model.cs_cb(2, 8, on="ff").round(4)
        array([0.3043, 0.5533])
        """
        check_alpha_ci(alpha_ci)
        self._check_summary_cb(alpha_ci, bound, "cs_cb", method)
        check_option("on", on, ("sf", "ff", "Hf"))
        self._refuse_hr_bound("cs_cb", method)
        self._refuse_weighted_method(method, bootstrap=True)
        # (the name is checked whether or not any bound is searched for)
        self._is_lr("cs_cb", method, bootstrap=True)
        xs, gs = np.broadcast_arrays(
            np.asarray(x, dtype=float), np.asarray(given, dtype=float)
        )
        shape = xs.shape
        xs, gs = xs.reshape(-1), gs.reshape(-1)
        if np.any(xs < 0):
            raise ValueError(
                "cs_cb: a window x must be at or above 0 (the time after "
                f"given); got {xs[xs < 0].tolist()}."
            )
        warn_past_tested(alpha_ci, method)
        if self._is_exact("cs_cb", method, bootstrap=True):
            from . import _exact

            def window(m: Parametric) -> Any:
                cs = np.asarray(m.cs(xs, gs), dtype=float).reshape(shape)
                if on == "sf":
                    return cs
                return -np.expm1(np.log(cs)) if on == "ff" else -np.log(cs)

            return _exact.bound(
                self, window, alpha_ci, bound, "cs_cb", rising=on == "sf"
            )[()]
        with np.errstate(all="ignore"):
            H_end = np.asarray(self.Hf(xs + gs), dtype=float).reshape(-1)
            H_start = np.asarray(self.Hf(gs), dtype=float).reshape(-1)
        H_hat = np.where(np.isinf(H_start), np.nan, H_end - H_start)
        inside = np.isfinite(H_hat) & (H_hat > 0)
        if self._boot_kind(method):
            # A window of no hazard at the estimate (before an offset's
            # gamma) can have some at a refit's: only an empty one is
            # empty at every refit.
            inside = np.isfinite(H_hat) & (xs > 0)
        n_out = 2 if bound == "two-sided" else 1
        Hd = np.repeat(H_hat[:, None], n_out, axis=1)
        # sf falls as the hazard rises: its one-sided bound is the
        # hazard's other side
        side = bound
        if on == "sf" and bound != "two-sided":
            side = "upper" if bound == "lower" else "lower"
        if inside.any():
            xi, gi = xs[inside], gs[inside]
            if self._is_lr("cs_cb", method, bootstrap=True):
                from surpyval._likelihood_ratio.check import bound_as_asked

                with bound_as_asked(bound):
                    found = self._cs_cb_lr(xi, gi, alpha_ci, side)
            elif kind := self._boot_kind(method):
                from . import _bootstrap

                found = _bootstrap.cs_cb_bootstrap(
                    self, xi, gi, alpha_ci, side, n_boot, random_state, kind
                )
            else:
                found = self._cs_cb_wald(xi, gi, alpha_ci, side)
            Hd[inside] = np.reshape(found, (-1, n_out))
        with np.errstate(over="ignore", invalid="ignore"):
            if on == "Hf":
                out = Hd
            elif on == "ff":
                out = -np.expm1(-Hd)
            else:
                out = np.exp(-Hd)
                if bound == "two-sided":
                    out = out[:, ::-1]
        if self._other_peaks and self._is_lr("cs_cb", method, bootstrap=True):

            def of(m: Any) -> npt.NDArray:
                H = m.Hf(xs[inside] + gs[inside]) - m.Hf(gs[inside])
                return {"Hf": H, "ff": -np.expm1(-H), "sf": np.exp(-H)}[on]

            _peaks.warn_if_left_out(
                self, out[inside], of, f"{on} over the window", alpha_ci, bound
            )
        if bound != "two-sided":
            return out[:, 0].reshape(shape)[()]
        return out.reshape(shape + (2,))

    def _cs_cb_wald(
        self, xs: npt.NDArray, gs: npt.NDArray, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The delta-method bound on the cumulative hazard over each
        window (all inside the support, with a positive hazard), on its
        log: ``[lower, upper]`` rows, or one column."""
        self._warn_offset_wald("cs_cb")
        ctx = self._cb_context()

        def dH(phi: npt.NDArray) -> Any:
            return self._cb_full_Hf(xs + gs, phi, ctx) - self._cb_full_Hf(
                gs, phi, ctx
            )

        with np.errstate(all="ignore"):
            value = np.atleast_1d(np.asarray(dH(ctx.phi_hat), dtype=float))
            jac = np.atleast_2d(
                np.asarray(
                    _parameter_jacobian(
                        dH, ctx.phi_hat, (type(self.dist), "window")
                    ),
                    dtype=float,
                )
            )
            var = np.einsum("ij,jk,ik->i", jac, ctx.cov, jac)
        scale = (
            np.log,
            np.exp,
            lambda v: 1.0 / v,
            (_LN_TINY, _LN_MAX),
        )
        out = self._summary_wald(value, var, scale, alpha_ci, bound, "cs")
        return np.reshape(out, (value.size, -1))

    def _cs_cb_lr(
        self, xs: npt.NDArray, gs: npt.NDArray, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The likelihood-ratio bound on the cumulative hazard over each
        window: its extreme over the likelihood region (every fitted
        parameter of an offset, limited-failure or zero-inflated model),
        searched on its log."""
        self._ensure_surv_data()
        extended = self._lr_extended()
        fns: list[Callable[..., Any]]
        if extended is None:
            fns = self._cs_plain_fns(xs, gs)
        else:

            def at(phi: npt.NDArray, a: float, g: float) -> float:
                model = extended._at(phi)
                with np.errstate(all="ignore"):
                    H = np.asarray(model.Hf(np.array([g, a + g])), float)
                return float(H[1] - H[0])

            fns = [lambda phi, a=a, g=g: at(phi, a, g) for a, g in zip(xs, gs)]
        scale = (
            np.log,
            np.exp,
            lambda v: 1.0 / v,
            (_LN_TINY, _LN_MAX),
        )
        out = self._summary_cb_lr(
            fns,
            alpha_ci,
            bound,
            "cs",
            scale,
            lambda limit: limit._cs_plain_fns(xs, gs),
        )
        if extended is not None:
            out = extended._summary_with_whole_share(
                out,
                alpha_ci,
                bound,
                "cs",
                lambda m: np.asarray(m.sf(xs + gs)) < 0.05,
                lambda m, at, a, side: m._cs_cb_lr(xs[at], gs[at], a, side),
            )
        return np.reshape(out, (len(fns), -1))

    def _cs_plain_fns(
        self, xs: npt.NDArray, gs: npt.NDArray
    ) -> list[Callable[..., Any]]:
        """``_cs_cb_lr``'s functions of the core parameters of a model with
        no extra parameters: the cumulative hazard over each window."""
        s0 = float(getattr(self.dist, "support", (-np.inf, np.inf))[0])

        def H0(t: float, theta: npt.NDArray) -> float:
            tg = t - self.gamma
            if tg <= s0:
                return 0.0
            return float(np.ravel(self.dist.Hf(np.array([tg]), *theta))[0])

        return self._lr_off_the_edge(
            [
                lambda theta, a=a, g=g: H0(a + g, theta) - H0(g, theta)
                for a, g in zip(xs, gs)
            ]
        )

    @positional_option(
        "a",
        "the lower truncation bound of the draws",
        "the seed 'random_state' of random(size, random_state) on the other "
        "models",
        "a=..., or random_state=... for a seed",
    )
    def random(
        self,
        size: int | tuple[int, ...],
        a: float | None = None,
        b: float | None = None,
        *,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""

        A method to draw random lifetimes from the distribution using the
        parameters found in the ``.params`` attribute.

        Each draw is ``qf(u)`` for one uniform ``u``. With no
        ``random_state`` the uniforms come from numpy's global random
        generator: so ``np.random.seed`` makes the draws reproducible, and
        ``random(size)`` gives the same values as
        ``qf(np.random.random_sample(size))`` after the same seed. A unit
        of a limited-failure population that never fails (``p < 1``) is
        ``inf``, and one dead on arrival (``f0``) is exactly 0. To simulate
        a data set to fit, with the never-failing units right-censored,
        use :meth:`random_data`. The one exception is
        ``FixedEventProbability``, whose draws are the 0/1 event indicators
        its ``fit`` takes: 1 exactly where ``qf(u)`` is 0.

        Parameters
        ----------
        size : int or tuple of ints
            The number (or shape) of random samples to be drawn from the
            distribution.
        a: float or None
            The left truncated value if sampling from a truncated
            distribution
        b: float or None
            The right truncated value if sampling from a truncated
            distribution: the draws are the model's given that they fall
            in the window ``(a, b]``. For an offset, limited-failure or
            zero-inflated model that is the model's own distribution
            truncated -- the units dead on arrival (at 0) are in the
            window where ``a < 0 <= b``, and the units that never fail
            (``inf``) where ``b`` is ``None`` -- and a window the model
            puts no probability in raises a ``ValueError``.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a reproducible draw of its own, which
            neither depends on nor advances numpy's global stream (an int
            is ``np.random.default_rng(seed)``). ``None`` (the default)
            draws from the global stream, as above.

        Returns
        -------
        random : numpy array
            An array of shape ``size`` of lifetimes drawn from the model.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> np.random.seed(1)
        >>> model.random(1)
        array([8.14127103])
        >>> model.random(10)
        array([10.84103403,  0.48542084,  7.11387062,  5.41420125, 4.59286657,
                5.90703589,  7.5124326 ,  7.96575225,  9.18134126, 8.16000438])
        >>> lfp = Weibull.from_params([10, 3], lfp_p=0.8, f0=0.1)
        >>> np.random.seed(6)
        >>> lfp.random(5)
        array([       inf, 7.38380246,        inf, 0.        , 2.22387058])
        >>> bool(np.array_equal(model.random(3, random_state=1),
        ...                     model.random(3, random_state=1)))
        True
        """
        truncated = (a is not None) or (b is not None)
        if truncated and (self.offset or self.lfp or self.zi or self.hr != 1):
            return self._random_truncated(size, a, b, random_state)
        if self.hr != 1:
            # qf(u) with the hazard ratio, through isf
            return np.reshape(self.qf(uniform_draws(size, random_state)), size)

        if (self.lfp_p == 1) and (self.f0 == 0):
            if (a is None) and (b is None):
                # A model whose draws are outcomes, not the times its qf
                # gives (FixedEventProbability: 0/1 event indicators, which
                # its fit and mean take), draws them itself.
                if hasattr(self.dist, "qf") and not getattr(
                    self.dist, "_draws_indicators", False
                ):
                    u = uniform_draws(size, random_state)
                    formula = _unchecked_qf(self.dist)
                    if formula is None:
                        q = self.dist.qf(u, *self.params)
                    else:
                        # uniforms are in [0, 1): nothing for the checks
                        # of the distribution's qf to find (#769)
                        with np.errstate(over="ignore", divide="ignore"):
                            q = formula(self.dist, u, *self.params)
                    return _plus(self.gamma, q, u)
                else:
                    return self.dist.random(
                        size, *self.params, random_state=random_state
                    )

            else:
                # Truncated sampling
                # F-1(u) = G-1[u(G(b) - G(a)) + G(a)]
                if a is None:
                    Fa = 0
                else:
                    Fa = self.dist.ff(a, *self.params)
                if b is None:
                    Fb = 1
                else:
                    Fb = self.dist.ff(b, *self.params)
                u = uniform_draws(size, random_state)
                return self.dist.qf((u * (Fb - Fa) + Fa), *self.params)

        # One uniform per draw through the model's quantile function: inf
        # for a unit that never fails, 0 for one dead on arrival (#403).
        # This used to return (x, c, n, t) survival data for an LFP model
        # (now random_data), and to draw a zero-inflated sample by a
        # binomial count and a shuffle, which qf(u) could not reproduce.
        return np.reshape(self.qf(uniform_draws(size, random_state)), size)

    def _random_truncated(
        self,
        size: int | tuple[int, ...],
        a: float | None,
        b: float | None,
        random_state: Any,
    ) -> npt.NDArray:
        """Draws from an offset, limited-failure or zero-inflated model
        truncated to the window ``(a, b]`` (see :meth:`random`): each is
        ``qf(u)`` for ``u`` uniform between ``ff(a)`` and ``ff(b)``, the
        model's own distribution function, so the draws are those of the
        model given that they fall in the window. The window keeps the
        model's mass in it and only that: the units dead on arrival (at
        0) where ``a < 0 <= b``, the ones that never fail (``inf``) where
        ``b`` is ``None``, and nothing below the offset."""
        lo = -np.inf if a is None else float(a)
        hi = np.inf if b is None else float(b)
        if not lo < hi:
            raise ValueError(
                f"The truncation window (a, b] = ({lo:g}, {hi:g}] is "
                "empty: a must be below b."
            )
        F_a = 0.0 if a is None else float(self.ff(lo))
        # With no upper end the window reaches past every failure: the
        # units that never fail are in it (F(inf) is lfp_p, not 1)
        F_b = 1.0 if b is None else float(self.ff(hi))
        if not F_b > F_a:
            raise ValueError(
                f"The model puts no probability in the truncation window "
                f"(a, b] = ({lo:g}, {hi:g}], so it has no draws to give "
                f"there."
            )
        u = uniform_draws(size, random_state)
        with np.errstate(all="ignore"):
            # Strictly above F(a): u = 0 would give qf(F(a)), at or below a
            q = self.qf(F_a + (1.0 - u) * (F_b - F_a))
        return np.reshape(np.asarray(q, dtype=float), np.shape(u))

    @positional_option(
        "a",
        "the lower truncation bound of the draws",
        "the seed 'random_state' of random(size, random_state) on the other "
        "models",
        "a=..., or random_state=... for a seed",
    )
    def random_data(
        self,
        size: int,
        a: float | None = None,
        b: float | None = None,
        *,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        r"""

        Draw a random survival data set from the model, in xcnt format, for
        simulate-and-refit studies (a data set to pass to ``fit``).

        The lifetimes are those of :meth:`random` (the same values after
        the same seed). A unit that never fails (``p < 1``) cannot be
        observed failing, so it is right-censored just after the last
        failure drawn, as if the test stopped there; every other draw is
        an observed failure, with the dead-on-arrival units (``f0``) at
        exactly 0. Repeated values are counted in ``n``.

        Parameters
        ----------
        size : int
            The number of units to draw.
        a: float or None
            The left truncation value if sampling from a truncated
            distribution; it is recorded as every row's left truncation.
        b: float or None
            The right truncation value if sampling from a truncated
            distribution; it is recorded as every row's right truncation.
        random_state : int or numpy.random.Generator, optional
            As for :meth:`random`: ``None`` (the default) draws from
            numpy's global stream, anything else from a stream of its own.

        Returns
        -------
        x, c, n, t : numpy arrays
            The draw in xcnt format: values, censoring flags (0 failed,
            1 right-censored), counts and ``[left, right]`` truncation.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3], lfp_p=0.5)
        >>> np.random.seed(3)
        >>> x, c, n, t = model.random_data(8)
        >>> x
        array([ 6.61335008,  8.11938035,  9.55304821, 10.55304821])
        >>> c, n
        (array([0, 0, 0, 1]), array([1, 1, 1, 5]))
        """
        x = np.ravel(
            self.random(size, a=a, b=b, random_state=random_state)
        ).astype(float)
        finite = np.isfinite(x)
        f = x[finite]
        s = np.full(int(np.sum(~finite)), self._censor_time(f))
        xcnt = fsli_to_xcnt(f, s)
        if (a is not None) or (b is not None):
            t = xcnt[3]
            t[:, 0] = -np.inf if a is None else a
            t[:, 1] = np.inf if b is None else b
        return xcnt

    def _censor_time(self, f: npt.NDArray) -> float:
        """A censoring time beyond every drawn failure, valid even when the
        LFP draw produced no failures (``np.max`` of an empty array raised
        before, #256)."""
        if np.size(f):
            return float(np.max(f)) + 1.0
        return float(self.dist.qf(0.999, *self.params)) + self.gamma + 1.0

    @positional_option(
        "defective",
        "whether the mean counts only the units that fail",
        "the time 'tau' to restrict the mean to, as in a non-parametric "
        "model's mean(tau)",
        "defective=..., or tau=... for a restricted mean",
    )
    def mean(self, defective: bool = False, tau: float | None = None) -> float:
        r"""
        The mean of the distribution using the parameters found in the
        ``.params`` attribute; with ``tau``, the restricted mean up to
        ``tau`` (see :meth:`rmst`), as the non-parametric models' ``mean``.

        Parameters
        ----------
        defective : bool, optional
            Only matters for a limited-failure-population model
            (``p < 1``). If :code:`False` (the default), the mean
            lifetime, which is infinite there, since a fraction ``1 - p``
            never fails. If :code:`True`, the *defective* mean
            :math:`(p - f_0)\,\mathbb{E}[\gamma + X]`, the integral of
            :math:`t\,dF(t)` over the units that fail, with :math:`X` the
            base distribution; that is not the mean life of the units that
            fail, which is :math:`\gamma + \mathbb{E}[X]`.
        tau : scalar, optional
            A horizon: the restricted mean survival time
            :math:`\int_0^\tau S(t)\, dt`, the point estimate of
            :meth:`rmst`, which is finite with a limited failure
            population too (``defective`` then does not matter).

        Returns
        -------
        mean : float
            Returns the mean of the distribution.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.mean()
        np.float64(8.929795115692489)
        >>> lfp = Weibull.from_params([100, 2], lfp_p=0.9)
        >>> lfp.mean(), lfp.mean(defective=True)
        (inf, np.float64(79.76042329074821))

        Notes
        -----
        With ``p = 1`` the two agree, and give the mean lifetime of the
        model: for a zero-inflated model the mass ``f0`` at 0 contributes
        nothing, so it is :math:`(1 - f_0)\,\mathbb{E}[\gamma + X]`.
        """
        if tau is not None:
            return float(self._rmst_values(self._rmst_taus(tau, "mean"))[0])
        if self.hr != 1:
            return _hr.mean(self, defective)
        if self.lfp_p < 1 and not defective:
            # A fraction 1 - p never fails, so E[T] is infinite (#404).
            return np.inf
        # The zero-inflated mass f0 sits at 0 and contributes nothing,
        # so the continuous part carries (p - f0) (#256).
        return (self.lfp_p - self.f0) * (
            self.dist.mean(*self.params) + self.gamma
        )

    def var(self, defective: bool = False) -> float:
        r"""
        The variance of the distribution using the parameters found in the
        ``.params`` attribute.

        Parameters
        ----------
        defective : bool, optional
            Only matters for a limited-failure-population model
            (``p < 1``). If :code:`False` (the default), the variance of
            the lifetime, which is infinite there (a fraction ``1 - p``
            never fails). If :code:`True`, ``moment(2, defective=True) -
            mean(defective=True)**2``, as in the Notes.

        Returns
        -------
        var : float
            Returns the variance of the distribution.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 3])
        >>> model.var()
        np.float64(10.533288486847923)

        Notes
        -----
        For a zero-inflated model (``p = 1``) this is the variance of the
        mixture, the mass ``f0`` sitting at 0. For a limited-failure model
        it is infinite, unless ``defective=True``, which scores the
        never-failing fraction ``1 - p`` at 0 as well (the *defective*
        convention of :meth:`mean` and :meth:`moment`). With
        :math:`q = p - f_0` the proportion failing through the base
        distribution :math:`X` (offset by :math:`\gamma`), both are

        .. math::
            \mathrm{Var}(T) = q\,\mathrm{Var}(X)
                + q(1 - q)\left(\gamma + \mathbb{E}[X]\right)^2,

        which reduces to :math:`\mathrm{Var}(X)` for a plain model (the
        offset does not change a variance). The defective variance of a
        limited-failure model is not a variance conditional on failure
        (fit without ``lfp`` for that).
        """
        if self.hr != 1:
            return _hr.var(self, defective)
        if self.lfp_p < 1 and not defective:
            # A fraction 1 - p never fails: Var(T) is infinite (#404).
            return np.inf
        m1 = self.dist._moment(1, *self.params)
        base_var = self.dist._var(*self.params)
        q = self.lfp_p - self.f0
        if q == 1:
            return base_var
        # Written as q Var(X) + q (1 - q) mu^2 rather than as
        # moment(2) - mean()**2, which subtracts two nearly equal numbers
        # once the offset is large. It used to return Var(X) whatever p
        # and f0 were, while mean() already applied the (p - f0) weight.
        return q * base_var + q * (1 - q) * (m1 + self.gamma) ** 2

    def moment(self, n: int, defective: bool = False) -> float:
        r"""

        The n-th moment of the distribution using the parameters found
        in the ``.params`` attribute.

        Parameters
        ----------
        n : integer
            The degree of the moment to be computed
        defective : bool, optional
            Only matters for a limited-failure-population model
            (``p < 1``). If :code:`False` (the default), the moment of the
            lifetime, which is infinite there for ``n >= 1`` (a fraction
            ``1 - p`` never fails). If :code:`True`, the *defective*
            moment described in the Notes.

        Returns
        -------
        moment[n] : float
            Returns the n-th moment of the distribution

        Examples
        --------
        >>> from surpyval import Normal
        >>> model = Normal.from_params([10, 3])
        >>> model.moment(1)
        10.0
        >>> model.moment(5)
        202150.0

        Notes
        -----
        For an offset or zero-inflated model this is the moment of the
        lifetime, consistent with :meth:`mean` (``moment(1) == mean()``):
        the offset shifts the failure times, and the zero-inflated mass
        sits at 0 and contributes nothing to a moment about zero. It is
        :math:`(p - f_0)\,\mathbb{E}\!\left[(\gamma + X)^n\right]` for
        :math:`X` the base distribution. For a limited-failure model the
        moment of the lifetime diverges (those units never fail);
        ``defective=True`` gives the same expression, in which the cured
        fraction ``1 - p`` contributes nothing.
        """
        if self.hr != 1:
            return _hr.moment(self, n, defective)
        if self.lfp_p < 1 and n >= 1 and not defective:
            # A fraction 1 - p never fails: E[T^n] is infinite (#404).
            return np.inf
        # Defective n-th moment E[(gamma + X)^n] weighted by the failing
        # proportion p; the binomial expansion recombines the base raw
        # moments. Reduces to the base moment for a plain model (gamma = 0,
        # p = 1) and to mean() for n = 1.
        base = [1.0] + [
            float(self.dist.moment(k, *self.params)) for k in range(1, n + 1)
        ]
        shifted = shifted_moment(self.gamma, base)
        # The zero-inflated mass f0 sits at 0 and contributes nothing to a
        # moment about zero, so the continuous part carries (p - f0) (#256).
        return float((self.lfp_p - self.f0) * shifted)

    def entropy(self) -> float:
        r"""
        The entropy of the distribution using the parameters found in
        the ``.params`` attribute.

        Returns
        -------

        entropy : float
            Returns entropy of the distribution

        Examples
        --------
        >>> from surpyval import Normal
        >>> model = Normal.from_params([10, 3])
        >>> model.entropy()
        np.float64(2.5175508218727822)

        Notes
        -----
        The (differential) entropy is translation-invariant, so an offset does
        not change it. It is only defined when the distribution has no
        probability atom; a limited-failure model places mass ``1 - p`` at
        infinity (the cured fraction) and a zero-inflated model places mass
        ``f0`` at 0, so a single differential entropy does not exist
        for those and a ``ValueError`` is raised. The entropy *conditional on
        failure* of a limited-failure model equals the entropy of the same
        model fitted without ``lfp``.
        """
        if self.hr != 1:
            return _hr.entropy(self)
        if self.lfp_p == 1 and self.f0 == 0:
            return self.dist.entropy(*self.params)
        raise ValueError(
            "Differential entropy is undefined for a distribution with a "
            "probability atom: a limited-failure model places mass 1 - p at "
            "infinity (the cured fraction never fails) and a zero-inflated "
            "model places mass f0 at 0. Fit without lfp / zi to take "
            "the entropy (which, for lfp, is the entropy conditional on "
            "failure)."
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        n_sim: int = 9999,
    ) -> npt.NDArray:
        r"""
        Confidence bounds of the ``on`` function at the ``alpha_ci`` level of
        significance. Can be the upper, lower, or two-sided confidence by
        changing value of ``bound``.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the confidence bounds
            will be calculated
        on : ('sf', 'ff', 'Hf', 'hf', 'df'), optional
            The function on which the confidence bound will be calculated.
            The Wald bounds on ``sf``, ``ff`` and ``Hf`` come from one bound
            on the log cumulative hazard, ``log Hf = log(-log sf)`` (the
            "log-log" transform, on which a Weibull is a straight line in
            log time); those on ``hf`` and ``df`` are on the log scale (the
            logit scale for a discrete distribution, whose hazard and mass
            are probabilities), and are 0 where the rate is 0. Each ``x``'s
            Wald bound is computed on its own. Where the delta-method
            variance is negative (the covariance is not positive definite)
            a Wald bound is ``nan``, with a warning; where the function's
            derivatives overflow at an ``x`` far in a tail, that ``x``'s
            bound alone is ``nan``, with a warning naming it. The ``Hf``
            bound is on ``log Hf`` wherever the survival has underflowed
            (for the log-log families everywhere: it is the same bound), so
            it stays finite and contains the estimate there. The ``ff``
            and ``Hf`` bounds are mapped from the band's scale to their
            own, so they keep their digits in the left tail, where ``sf``
            rounds to 1 (``1 - sf`` and ``-log sf`` of its bound were 0).
            The Wald band on ``sf`` and ``ff`` rises (or falls) with ``x``
            as the function does whenever the shape's own Wald interval
            excludes 0; with fewer failures than that it can turn back in a
            tail, and the likelihood-ratio band (``method="lr"``), which is
            always monotone, is the one to use.
            The Wald bound is the first-order delta method, whose standard
            error is the function's gradient in the parameters times
            theirs. Where the function is stationary in the parameters the
            gradient is 0 and so is the width (Casella and Berger, 2002,
            Thm 5.5.26), while the estimate's error, now second order, is
            not. This is a property of the method, and it shows in ``df``:
            an Exponential's ``log df`` has derivative ``1 - lambda x`` in
            ``log lambda``, 0 at the mean. Its 95% Wald bound (n = 100)
            covers 0.91 at the median, 0.99 at the mean and 0.88 at the
            70% quantile, and those of the Rayleigh and Geometric at the
            median 0.89 to 0.92. The stretch of ``x`` it affects narrows
            as ``1 / sqrt(n)``. At the exact stationary point the bound
            can over-cover instead (0.99 above). Use ``method="lr"``
            there; it held at the Exponential's median.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Compute either the two-sided, upper or lower confidence bound(s).
            Defaults to two-sided.
        alpha_ci : scalar, optional
            The level of significance at which the bound will be computed.
        method : str, optional
            ``"wald"`` (default) propagates the parameter covariance through
            the ``on`` function by the delta method. In a tail the data
            barely reach (left-truncated, or heavily censored) it can be
            short on one side, as ``quantile_cb``'s is: a Gamma's ``df`` at
            its 10% quantile on left-truncated data, n = 100, covered 0.916
            at 95% (0.923 in a separate run of 300, where ``method="lr"``
            covered 0.980). Use ``method="lr"`` there. For an offset model
            the covariance leaves the offset out (it is a threshold, whose
            likelihood is not regular), so the Wald bounds hold it at its
            estimate and are too narrow near it, with a warning saying so;
            ``"bootstrap"`` and ``"bca"`` include it (#645). ``"lr"`` gives
            a profile-likelihood (likelihood-ratio) band: at each ``x`` the
            bound is the extreme value of the ``on`` function over the
            parameter confidence region
            ``{theta : 2[nll(theta) - nll_hat] <= chi2}``
            (the piece of it around the estimate), which is where the
            function's own profile deviance reaches ``chi2``; a band whose
            region reaches the edge of the function's range (0 or 1 for
            ``sf``) is that edge. The ``sf``, ``ff`` and ``Hf`` bands are
            one band, so they agree exactly, except far in the upper tail,
            where ``sf`` has no room left (below 1e-308) and the ``Hf``
            band is found on the scale of ``log Hf`` (the same extreme of
            the same region).
            The likelihood-ratio band is transformation-invariant and does not
            rely on a quadratic approximation, so it is usually better in small
            samples (Meeker and Escobar recommend it there), but it is computed
            pointwise and so is slower, and needs the original data (a model
            restored from ``to_dict(with_data=True)`` has it; one saved
            without it raises). For an offset, limited-failure or
            zero-inflated model the region is over every fitted parameter,
            ``gamma``, ``lfp_p`` and ``f0`` included, and the function is
            the model's own; at a time before the estimated offset the band
            reaches below 1 wherever the region holds an offset below it.
            Where an offset model's region reaches the first failure with
            its offset, where the likelihood is unbounded, the band at that
            level is ``nan``, with a warning. Where the constrained search
            cannot find a bound from any start, that bound is ``nan``, with
            a warning.
            ``"bootstrap"`` is the case (unit) bootstrap (Efron 1981,
            "Censored data and the bootstrap", JASA 76; Davison & Hinkley
            1997, section 3.5): the units are drawn with replacement, each
            with its own time or interval, censoring, truncation window
            and weight (a row of count ``n`` is ``n`` units), the model is
            refitted to each of ``n_boot`` resamples with its own options
            (offset, ``lfp``, ``zi``, fixed parameters, the estimation
            method), and the bound is the percentile interval of the
            refits' ``on`` function (Davison & Hinkley 1997, section
            5.2.2). ``"bca"`` is the BCa interval of the same refits
            (Efron 1987; Davison & Hinkley 1997, section 5.3), its
            acceleration from the jackknife (the model refitted without
            each unit in turn). Neither is chosen over the other by its
            coverage; both are offered. Both include the uncertainty of
            every estimated parameter, an offset's among them, and need
            the original data. Nothing is simulated from the model, so
            left- and interval-censored, truncated, weighted and discrete
            data are resampled as they are. A refit with no finite
            maximum is kept at the estimate it reached, one that raises
            is left out, and one warning counts them.
            The refits are kept on the model for each ``n_boot`` and integer
            ``random_state``, so bounds at other ``x`` (and ``quantile_cb``
            and ``param_cb``) reuse them.
            ``"pivotal"`` is for a probability-plotting fit (``how="MPP"``) of
            the Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel,
            GumbelLEV or Exponential, and only for it: the Monte Carlo
            pivotal bound, from the fits of ``n_sim`` simulated standard
            samples of the same size and rank pattern by the same
            regression; exact for complete and type II censored samples,
            up to Monte Carlo error (see :doc:`/Parametric SurPyval
            Modelling`, "Bounds for a probability-plotting fit").
            It bounds ``sf``, ``ff`` and ``Hf`` (one band, the inverse of
            ``quantile_cb``'s), not ``hf`` or ``df``.
            ``"exact"``, for the families and data of
            :meth:`param_cb`'s ``"exact"``: the function at the ends of
            the parameter's exact interval, on ``sf``, ``ff``, ``Hf`` and
            ``hf``, which are monotone in it; not on ``df``, which is not.
            ``"guaranteed"``, for a ``Weibull``: the truth is held with a
            chance of at least ``1 - alpha_ci``, with any number of units
            (see :meth:`param_cb`); on ``sf``, ``ff`` and ``Hf``. The bounds
            at all ``x`` hold together, so they are a band for the curve.
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``
            or ``"bca"``. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples, the pivotal bound's
            simulations or the guaranteed bound's deals; the pivotal fits
            are kept on the model for an integer seed, as the refits are, and
            what the deals gave also without a seed.
        n_sim : int, optional
            The number of simulated fits, with ``method="pivotal"``.
            Defaults to 9999, for which ``(n_sim + 1) a`` is a whole number
            at every tail probability ``a`` that is a multiple of 1e-4.

        Returns
        -------

        cb : scalar or numpy array
            The value(s) of the upper, lower, or both confidence bound(s) of
            the selected function at x. A two-sided bound has one row per
            ``x`` holding the ``[lower, upper]`` pair.

        See Also
        --------
        coverage_check : Simulate how often such bounds hold the truth.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> x = Weibull.random(30, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.cb([5, 10], on="sf")
        array([[0.65083522, 0.88949979],
               [0.1629223 , 0.41352719]])
        >>> model.cb([5, 10], on="sf", bound="lower")
        array([0.67916426, 0.18042915])
        """
        check_alpha_ci(alpha_ci)
        self._refuse_hr_bound("cb", method)
        t = np.atleast_1d(x)
        if self._is_pivotal(method):
            check_option("bound", bound, BOUNDS)
            from . import _pivotal

            return _pivotal.cb_pivotal(
                self, t, on, alpha_ci, bound, n_sim, random_state
            )
        self._refuse_unbounded_fit(method)
        self._refuse_probability_model("cb")
        if self._is_guaranteed(method):
            check_option("bound", bound, BOUNDS)
            from . import _guaranteed

            return _guaranteed.cb(self, t, on, alpha_ci, bound, random_state)
        if self._is_exact("cb", method, bootstrap=True):
            check_option("bound", bound, BOUNDS)
            return self._cb_exact(t, on, alpha_ci, bound)
        # Checked up front, as param_cb does: an unrecognised value (say
        # 'both') used to fall through to the lower-bound branch and
        # return one bound as if it were what was asked for.
        check_option("bound", bound, BOUNDS)
        if np.size(t) == 0 and on in CB_ON:
            # Nothing to bound (the Jacobian of no values fails).
            return np.empty((0, 2) if bound == "two-sided" else (0,))

        self._refuse_weighted_method(method, bootstrap=True)
        if self._is_lr("cb", method, bootstrap=True):
            from ._bound_check import function_advice

            check_option("on", on, CB_ON)
            warn_past_tested(
                alpha_ci,
                "lr",
                lambda: function_advice(self, on, t, alpha_ci, bound),
            )
            found = self._cb_lr(t, on, alpha_ci, bound)
            _peaks.warn_if_left_out(
                self,
                found,
                lambda m: getattr(m, {"R": "sf", "F": "ff"}.get(on, on))(t),
                on,
                alpha_ci,
                bound,
            )
            return found
        kind = self._boot_kind(method)
        if kind:
            if not 0 < alpha_ci < 1:
                raise alpha_ci_error(alpha_ci)
            from . import _bootstrap

            return _bootstrap.cb_bootstrap(
                self, t, on, alpha_ci, bound, n_boot, random_state, kind
            )
        self._warn_offset_wald("cb")

        ctx = self._cb_context()
        asked = bound

        # ff, F and Hf are decreasing transforms of R; flip one-sided bounds
        if on in ["ff", "F", "Hf"] and bound == "lower":
            bound = "upper"
        elif on in ["ff", "F", "Hf"] and bound == "upper":
            bound = "lower"

        old_err_state = np.seterr(all="ignore")
        try:
            if (on == "ff") or (on == "F"):
                cb = self._cb_sf_bound(t, ctx, alpha_ci, asked, to="ff")
            elif (on == "sf") or (on == "R"):
                cb = self._cb_sf_bound(t, ctx, alpha_ci, bound)
                if bound == "two-sided":
                    cb = np.fliplr(cb)
            elif on == "Hf":
                cb = self._cb_Hf_bound(t, ctx, alpha_ci, asked)
            elif on in ["hf", "df"]:
                cb = self._cb_rate_bound(t, ctx, alpha_ci, bound, on)
            else:
                raise option_error("on", on, CB_ON)
        finally:
            np.seterr(**old_err_state)

        return cb

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        n_sim: int = 9999,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the quantile ``qf(p)``: the B-life at ``p``
        (the B10 life is ``p = 0.1``), the time by which a fraction ``p``
        has failed.

        Parameters
        ----------

        p : array like or scalar
            The probabilities, in (0, 1), whose quantiles are bounded.
            Outside it the bound is ``nan``, with one warning, as ``qf``
            gives outside [0, 1] (#626; it raised); a missing ``p`` gives
            ``nan``.
        alpha_ci : scalar, optional
            The level of significance at which the bound will be computed.
            Defaults to 0.05.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Compute either the two-sided, upper or lower confidence bound(s).
            Defaults to two-sided.
        method : str, optional
            ``"wald"`` (default) is the delta method on the log of the
            quantile above the support's start (``log t_p`` for a lifetime,
            ``log(t_p - gamma)`` with an offset; the quantile itself for a
            distribution on the whole line), from the gradient of ``t_p``
            with respect to the parameters, ``-dF/dtheta / f`` at ``t_p``;
            for the Weibull, :math:`\log t_p = \log\alpha +
            \log(-\log(1 - p))/\beta`, the "Fisher matrix" bound on time
            of Nelson (1982) and of Meeker and Escobar (1998). ``"lr"`` is
            the likelihood-ratio bound: the extreme of ``qf(p)`` over the
            parameters' likelihood region, as ``cb(method="lr")`` is for
            a function of time. It is invariant to the parameterisation
            and better in small samples, and slower; like ``cb``'s, it is
            over every fitted parameter of an offset, limited-failure or
            zero-inflated model (a quantile at or above ``lfp_p`` is
            infinite, and one at or below ``f0`` is 0, and so are their
            bounds where the region reaches them).
            The Wald bound does not follow the error of ``lfp_p`` or
            ``f0``: where ``p`` is inside that share's own interval, on
            the side asked for, it warns, and names a bound the fit offers
            that does. For a ``p`` past the Wald upper limit of ``lfp_p``
            the lower bound is infinite, and the call searches for that
            share's likelihood-ratio limit, once, to tell whether to warn
            (about 0.2 s at 300 units and 2 s at 100,000); with no such
            limit (weights, no data) it warns at every ``p`` past the share.
            For an offset model the Wald bound holds the offset at its
            estimate, with a warning; ``"bootstrap"`` and ``"bca"`` (the
            case bootstrap's percentile and BCa intervals of the refits'
            quantiles, as for ``cb``) include its uncertainty (#645).
            In a tail the data barely reach (left-truncated, or heavily
            censored) the Wald bound is short, on one side: the tail is
            then an extrapolation from the shape, whose estimate is
            skewed, and the first-order delta method gives a symmetric
            interval on the log scale that cannot follow the skew. This is
            a property of the method. A Gamma (shape 3) on left-truncated,
            30% right-censored data with n = 100: the 95% Wald bound on the
            10% quantile covered 0.905, every miss with the truth below it
            (0.946 at n = 400); in a separate run of 300 the Wald bound
            covered 0.903 and ``method="lr"`` 0.953. Use ``method="lr"``
            there.
            ``"pivotal"`` is for a probability-plotting fit (``how="MPP"``) of
            the Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel,
            GumbelLEV or Exponential, and only for it: the Monte Carlo
            pivotal bound, from the fits of ``n_sim`` simulated standard
            samples of the same size and rank pattern by the same
            regression; exact for complete and type II censored samples,
            up to Monte Carlo error (see :doc:`/Parametric SurPyval
            Modelling`, "Bounds for a probability-plotting fit").
            ``"exact"``, for the families and data of
            :meth:`param_cb`'s ``"exact"``: the quantile at the ends of
            the parameter's exact interval.
            ``"guaranteed"``, for a ``Weibull``: the truth is held with a
            chance of at least ``1 - alpha_ci``, with any number of units
            (see :meth:`param_cb`).
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``
            or ``"bca"``. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples, the pivotal bound's
            simulations or the guaranteed bound's deals.
        n_sim : int, optional
            The number of simulated fits, with ``method="pivotal"``.
            Defaults to 9999, for which ``(n_sim + 1) a`` is a whole number
            at every tail probability ``a`` that is a multiple of 1e-4.

        Returns
        -------

        cb : scalar or numpy array
            The bound(s), shaped as ``p``; a two-sided bound adds a last
            ``[lower, upper]`` axis.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> x = Weibull.random(30, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.qf(0.1).round(3)
        np.float64(3.695)
        >>> model.quantile_cb(0.1).round(3)
        array([2.638, 5.175])
        >>> model.quantile_cb(0.1, bound="lower", method="lr").round(3)
        np.float64(2.648)

        A probability-plotting fit has the pivotal bound:

        >>> mpp = Weibull.fit(x, how="MPP")
        >>> mpp.quantile_cb(0.1, method="pivotal", random_state=1).round(3)
        array([1.465, 4.298])

        Notes
        -----
        The nonparametric models' ``quantile_cb`` is the same bound for a
        step estimate (Brookmeyer and Crowley); :meth:`mean_cb` bounds the
        mean.
        """
        check_alpha_ci(alpha_ci)
        self._refuse_hr_bound("quantile_cb", method)
        probs = np.atleast_1d(np.asarray(p, dtype=float))
        pivotal = self._is_pivotal(method)
        if pivotal:
            check_option("bound", bound, BOUNDS)
        else:
            self._check_summary_cb(alpha_ci, bound, "quantile_cb", method)
        if probs.size == 0:
            return np.empty((0, 2) if bound == "two-sided" else (0,))
        # As qf (#611): NaN, with one warning, where p is outside (0, 1),
        # and NaN for a missing p; the others are bounded (#626).
        outside = warn_outside_unit_interval(
            probs, "quantile_cb", closed=False
        )
        ok = ~outside & ~np.isnan(probs)
        from ._bound_check import function_advice

        warn_past_tested(
            alpha_ci,
            method,
            lambda: function_advice(
                self, "quantile", probs[ok], alpha_ci, bound
            ),
        )
        if not ok.all():
            out = np.full(
                probs.shape + ((2,) if bound == "two-sided" else ()), np.nan
            )
            if ok.any():
                out[ok] = self.quantile_cb(
                    probs[ok],
                    alpha_ci,
                    bound,
                    method,
                    n_boot,
                    random_state,
                    n_sim,
                )
            return out
        if pivotal:
            from . import _pivotal

            return _pivotal.quantile_cb_pivotal(
                self, probs, alpha_ci, bound, n_sim, random_state
            )
        if self._is_guaranteed(method):
            from . import _guaranteed

            return _guaranteed.quantile_cb(
                self, probs, alpha_ci, bound, random_state
            )
        kind = self._boot_kind(method)
        if self.dist.discrete and not kind:
            self._refuse_weighted_method(method)
            # (bootstrap=True: a refusal lists the bootstrap kinds it has)
            if self._is_exact("quantile_cb", method, bootstrap=True):
                return self._quantile_cb_exact(probs, alpha_ci, bound)
            self._is_lr("quantile_cb", method, bootstrap=True)
            return self._quantile_cb_discrete(probs, alpha_ci, bound, method)
        self._refuse_weighted_method(method, bootstrap=True)
        if self._is_exact("quantile_cb", method, bootstrap=True):
            return self._quantile_cb_exact(probs, alpha_ci, bound)
        if self._is_lr("quantile_cb", method, bootstrap=True):
            from surpyval._likelihood_ratio.check import bound_as_asked

            instead = function_advice(self, "quantile", probs, alpha_ci, bound)
            with bound_as_asked(instead=instead):
                found = self._lr_summary("qf", probs, alpha_ci, bound)
            _peaks.warn_if_left_out(
                self,
                found,
                lambda m: m.qf(probs),
                "the quantile",
                alpha_ci,
                bound,
            )
            return found
        if kind:
            from . import _bootstrap

            return _bootstrap.quantile_cb_bootstrap(
                self, probs, alpha_ci, bound, n_boot, random_state, kind
            )
        self._warn_offset_wald("quantile_cb")
        return self._quantile_cb_wald(probs, alpha_ci, bound)

    @positional_option(
        "alpha_ci",
        "the significance level of the bounds",
        "the time 'tau' to restrict the mean to, as in a non-parametric "
        "model's mean_cb(tau, alpha_ci)",
        "alpha_ci=...",
    )
    @wald_needs_a_maximum
    def mean_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        r"""
        Confidence bounds on the mean, :meth:`mean`.

        Parameters
        ----------

        alpha_ci : scalar, optional
            The level of significance at which the bound will be computed.
            Defaults to 0.05.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Compute either the two-sided, upper or lower confidence bound(s).
            Defaults to two-sided.
        method : ('wald', 'lr', 'bootstrap', 'bca', 'exact'), str, optional
            ``"wald"`` (default) is the delta method on the log of the mean
            above the support's start (on the mean itself for a
            distribution on the whole line); ``"lr"`` is the
            likelihood-ratio bound, the extreme of the mean over the
            parameters' likelihood region (with an offset, a limited
            failure population or zero inflation, over every fitted
            parameter; a limited failure population's upper bound is
            ``inf``). ``"bootstrap"`` and ``"bca"`` are the case
            bootstrap's percentile and BCa intervals of the refits'
            ``mean()`` (the refits of :meth:`cb`'s bootstrap); a refit
            with a limited failure population (``p < 1``) has an infinite
            mean and enters the interval at ``inf``.
            ``"exact"``, for the families and data of
            :meth:`param_cb`'s ``"exact"``: the mean at the ends of the
            parameter's exact interval.
            Where the mean has a pole in the parameters, the Wald upper
            bound is short: the estimate of the mean is skewed to the
            right, and a symmetric interval on its log does not follow it.
            This is a property of the method. A BetaGeometric's mean,
            ``(a + b - 1) / (a - 1)``, is infinite at ``a = 1``; at
            ``a = 2``, ``b = 3`` on 30% right-censored data (n = 200) the
            95% Wald bound covered 0.893, every miss with the mean above
            it; in a separate run of 300 the Wald bound covered 0.927 and
            ``method="lr"`` 0.970. Use ``method="lr"`` for
            a heavy-tailed fit whose mean exists on only part of the
            parameter space.
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``
            or ``"bca"``. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------

        cb : numpy array or scalar
            The ``[lower, upper]`` interval, or the one bound asked for.
            With a limited failure population (``p < 1``) the mean is
            infinite, and so are its bounds; with ``p`` estimated at 1 the
            upper bound is, as the data allow a smaller one. The mean of a
            heavy-tailed
            life can be infinite too (``LogLogistic`` with a shape of at
            most 1), where the data may still allow a finite one:
            ``"lr"`` and the bootstraps then give the lower bound, and the
            Wald bounds are infinite, with a warning.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> x = Weibull.random(30, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.mean().round(3)
        np.float64(8.073)
        >>> model.mean_cb().round(3)
        array([6.935, 9.398])

        Notes
        -----
        The nonparametric models' ``mean_cb`` bounds their (restricted)
        mean; :meth:`quantile_cb` bounds a quantile.
        """
        check_alpha_ci(alpha_ci)
        self._check_summary_cb(alpha_ci, bound, "mean_cb", method)
        if self._is_exact("mean_cb", method, bootstrap=True):
            from . import _exact

            return _exact.mean_cb(self, alpha_ci, bound)
        # (the name is checked before the infinite mean returns)
        self._is_lr("mean_cb", method, bootstrap=True)
        if self.lfp_p < 1:
            # A fraction 1 - p never fails: E[T] is infinite (#404).
            inf = np.inf
            return np.array([inf, inf]) if bound == "two-sided" else inf
        self._refuse_weighted_method(method, bootstrap=True)
        if kind := self._boot_kind(method):
            from . import _bootstrap

            return _bootstrap.mean_cb_bootstrap(
                self, alpha_ci, bound, n_boot, random_state, kind
            )
        if self._is_lr("mean_cb", method, bootstrap=True):
            from surpyval._likelihood_ratio.check import bound_as_asked

            from ._bound_check import function_advice

            instead = function_advice(self, "mean", None, alpha_ci, bound)
            warn_past_tested(alpha_ci, "lr", lambda: instead)
            with bound_as_asked(instead=instead):
                out = self._lr_summary("mean", [None], alpha_ci, bound)
            _peaks.warn_if_left_out(
                self, out, lambda m: m.mean(), "the mean", alpha_ci, bound
            )
            return out[0]
        ctx = self._cb_context()

        def mean_of(phi: npt.NDArray) -> Any:
            core, p, f0 = self._cb_unpack(phi, ctx)
            if self.hr != 1:
                # The hazard-scaled model's own mean (hr held fixed)
                return _hr.at(self, core, p, f0).mean()
            return (p - f0) * (self.dist.mean(*core) + self.gamma)

        with np.errstate(all="ignore"):
            value = np.atleast_1d(mean_of(ctx.phi_hat))
        if np.isinf(value[0]):
            self._warn_infinite_mean("mean")
            return np.array([np.inf] * 2) if bound == "two-sided" else np.inf
        with np.errstate(all="ignore"):
            grad = central_gradient(mean_of, ctx.phi_hat)
            var = np.atleast_1d(grad @ ctx.cov @ grad)
        # The mass f0 at 0 of a zero-inflated model is below any offset
        scale = self._summary_scale(zero_floor=bool(self.zi))
        out = self._summary_wald(value, var, scale, alpha_ci, bound, "mean")
        return self._mean_with_a_share_at_1(out, alpha_ci, bound)[0]

    @keeps_query_shape
    def mrl(self, x: npt.ArrayLike) -> npt.NDArray:
        r"""
        The mean residual life: the expected remaining life of a unit
        that has survived to age ``x``,

        .. math::
            \mathrm{MRL}(x) = E[T - x \mid T > x]
            = \frac{1}{R(x)} \int_x^\infty R(u)\, du .

        ``mrl(0)`` of a lifetime is its :meth:`mean`, and before the
        support starts ``mrl(x) = mean() - x``: no time has been used up.
        It is the distribution's own (``dist.mrl``): in closed form for the
        Exponential (constant), the Weibull and the LogLogistic, and
        otherwise the integral
        of the conditional survival, finite far in the tail where
        ``sf(x)`` underflows. A zero-inflated model's mass at 0 is behind
        any unit that has survived past 0, and an offset shifts the
        distribution's. With a limited failure population (``lfp_p < 1``)
        it is infinite, as the mean is: a fraction of the survivors never
        fails. It is ``nan`` at or past a finite end of the support and
        for a missing ``x``.

        Parameters
        ----------

        x : array like or scalar
            The ages survived to.

        Returns
        -------

        mrl : scalar or numpy array
            The mean residual life at each ``x``, shaped as ``x``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> model = Weibull.from_params([10, 2])
        >>> model.mrl([0, 5, 10, 20]).round(4)
        array([8.8623, 5.4564, 3.7894, 2.2634])

        A wearing-out unit's expected remaining life falls with age; an
        infant-mortality one's (``beta < 1``) rises:

        >>> Weibull.from_params([10, 0.5]).mrl([0, 5, 10]).round(2)
        array([20.  , 34.14, 40.  ])

        See Also
        --------
        mrl_cb : confidence bounds on it.
        """
        t = np.atleast_1d(np.asarray(x, dtype=float))
        if self.hr != 1:
            return _hr.mrl(self, t)
        if self.lfp_p < 1:
            # A fraction 1 - p never fails: E[T - x | T > x] is infinite
            # wherever there are survivors, which is everywhere.
            return np.where(np.isnan(t), np.nan, np.inf)
        out = np.atleast_1d(
            np.asarray(self.dist.mrl(t - self.gamma, *self.params), float)
        )
        if self.f0 > 0:
            # Before 0, the mass at 0 is still ahead
            before = self._mrl_before_0(t, out, self.params, self.f0)
            out = np.where(t < 0, before, out)
        return out

    def _mrl_before_0(self, t: Any, own: Any, core: Any, f0: Any) -> Any:
        """The mean residual life at ages ``t`` below 0 of a zero-inflated
        model with no limited failure population: ``E[T] - t`` where none
        has failed yet, and with a negative offset ``E[T; T > t] / R(t) -
        t``, ``own`` being the distribution's own mean residual life at
        ``t - gamma``."""
        if not self._fails_early():
            return (1.0 - f0) * (self.dist.mean(*core) + self.gamma) - t
        s0 = float(self.dist.support[0])
        xg = t - self.gamma
        F = np.where(
            xg < s0, 0.0, self.dist.ff(np.where(xg < s0, s0, xg), *core)
        )
        alive = 1.0 - (1.0 - f0) * F
        return (1.0 - f0) * (1.0 - F) * (own + t) / alive - t

    @keeps_query_shape
    @wald_needs_a_maximum
    def mrl_cb(
        self,
        x: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the mean residual life, :meth:`mrl`.

        Parameters
        ----------

        x : array like or scalar
            The ages survived to.
        alpha_ci : scalar, optional
            The level of significance at which the bound will be computed.
            Defaults to 0.05.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Compute either the two-sided, upper or lower confidence bound(s).
            Defaults to two-sided.
        method : ('wald', 'lr', 'bootstrap', 'bca', 'exact'), str, optional
            ``"wald"`` (default) is the delta method on the log of the mean
            residual life, which is positive; ``"lr"`` is the
            likelihood-ratio bound, the extreme of ``mrl(x)`` over the
            parameters' likelihood region, as for :meth:`mean_cb`;
            ``"bootstrap"`` and ``"bca"`` the case bootstrap's percentile
            and BCa intervals of the refits' ``mrl(x)``, as for
            :meth:`cb`, which include an offset's uncertainty (the Wald
            bound holds it at its estimate, with a warning).
            ``"exact"``, for the families and data of
            :meth:`param_cb`'s ``"exact"``: ``mrl(x)`` at the ends of the
            parameter's exact interval.
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``
            or ``"bca"``. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------

        cb : scalar or numpy array
            The bound(s), shaped as ``x``; a two-sided bound adds a last
            ``[lower, upper]`` axis. Where the mean residual life is
            infinite (a limited failure population) or ``nan``, so are its
            bounds; where it is infinite for a heavy tail, or the share
            that can ever fail is estimated at 1, they are as
            :meth:`mean_cb`'s.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> x = Weibull.random(30, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.mrl(5).round(3)
        np.float64(4.222)
        >>> model.mrl_cb(5).round(3)
        array([3.316, 5.375])
        """
        check_alpha_ci(alpha_ci)
        self._check_summary_cb(alpha_ci, bound, "mrl_cb", method)
        # (the name is checked whether or not any bound is finite)
        self._is_lr("mrl_cb", method, bootstrap=True)
        warn_past_tested(alpha_ci, method)
        t = np.atleast_1d(np.asarray(x, dtype=float))
        if self._is_exact("mrl_cb", method, bootstrap=True):
            from . import _exact

            return _exact.bound(
                self, lambda m: m.mrl(t), alpha_ci, bound, "mrl_cb"
            )
        value = np.asarray(self.mrl(t), dtype=float)
        out = np.repeat(value[:, None], 2 if bound == "two-sided" else 1, 1)
        ok = np.isfinite(value)
        if self.lfp_p == 1 and np.isinf(value).any():
            # Infinite at the estimate for a heavy tail: not in every
            # refit, nor over the whole likelihood region.
            if self._bound_kind("mrl_cb", method, True) == "wald":
                self._warn_infinite_mean("mean residual life")
            else:
                ok = ~np.isnan(value)
        if ok.any():
            log_scale = (
                np.log,
                np.exp,
                lambda v: 1.0 / v,
                (_LN_TINY, _LN_MAX),
            )
            self._refuse_weighted_method(method, bootstrap=True)
            if self._is_lr("mrl_cb", method, bootstrap=True):
                found = self._lr_summary(
                    "mrl", t[ok], alpha_ci, bound, scale=log_scale
                )
                _peaks.warn_if_left_out(
                    self,
                    found,
                    lambda m: m.mrl(t[ok]),
                    "the mean residual life",
                    alpha_ci,
                    bound,
                )
            elif kind := self._boot_kind(method):
                from . import _bootstrap

                found = _bootstrap.mrl_cb_bootstrap(
                    self,
                    t[ok],
                    alpha_ci,
                    bound,
                    n_boot,
                    random_state,
                    kind,
                )
            else:
                self._warn_offset_wald("mrl_cb")
                ctx = self._cb_context()
                t_ok = t[ok]

                def mrl_of(phi: npt.NDArray) -> Any:
                    core, p, f0 = self._cb_unpack(phi, ctx)
                    if self.hr != 1:
                        return _hr.at(self, core, p, f0).mrl(t_ok)
                    out = np.atleast_1d(
                        np.asarray(
                            self.dist.mrl(t_ok - self.gamma, *core), float
                        )
                    )
                    if f0 > 0:
                        before = self._mrl_before_0(t_ok, out, core, f0)
                        out = np.where(t_ok < 0, before, out)
                    return out

                with np.errstate(all="ignore"):
                    jac = central_jacobian(mrl_of, ctx.phi_hat)
                    var = np.einsum("ij,jk,ik->i", jac, ctx.cov, jac)
                found = self._mean_with_a_share_at_1(
                    self._summary_wald(
                        value[ok], var, log_scale, alpha_ci, bound, "mrl"
                    ),
                    alpha_ci,
                    bound,
                )
            out[ok] = np.reshape(found, (int(ok.sum()), -1))
        return out if bound == "two-sided" else out[:, 0]

    def _mean_with_a_share_at_1(
        self, out: npt.NDArray, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The Wald bounds ``out`` on a mean, their upper end infinite where
        the share that can ever fail is estimated at 1. The mean is
        infinite at any smaller share, and the data allow some, which the
        delta method cannot show: it would take the share for known. The
        lower end is the one at a share of 1, as by likelihood ratio
        (``_lr_summary``)."""
        from surpyval._likelihood_ratio.search import signed_side

        if not self.lfp or self.lfp_p != 1:
            return out
        side = signed_side(alpha_ci, bound)[1]
        if side == "lower":
            return out
        out = np.array(out, dtype=float)
        # (one row a value, of both ends or of the one asked for)
        out[(..., 1) if side == "two-sided" else ...] = np.inf
        return out

    def _warn_infinite_mean(self, what: str) -> None:
        """Say that the Wald bounds on a mean that is infinite at the
        estimate, for a heavy tail, are infinite whatever finite means the
        data allow, which the other methods find (#2040)."""
        instead = "" if self.weighted else ": use method='lr' or 'bootstrap'"
        warnings.warn(
            "The {} is infinite at the estimate (the survival falls no "
            "faster than 1 / t), and both its Wald bounds are given as "
            "infinite. The data may still allow a finite one, which the "
            "delta method cannot show{}.".format(what, instead),
            stacklevel=caller_stacklevel(),
        )

    def _rmst_taus(self, tau: Any, what: str = "rmst") -> npt.NDArray:
        """The horizons ``tau`` as a flat array, refused where one is
        negative or infinite (a missing one gives ``nan``)."""
        t = horizons(tau, what)
        self._refuse_probability_model(what)
        refuse_discrete(self.dist, what)
        return t

    def _rmst_default_tau(self, what: str) -> float:
        """The default horizon: the largest observed time."""
        if self.data is None:
            raise ValueError(
                f"{what} with tau left out takes the largest time in the "
                "data the model was fitted to, which this model does not "
                "have (it was built from parameters, or restored from a "
                "dict saved without its data -- save it with "
                "to_dict(with_data=True) to keep them). Give tau."
            )
        # (the last time by which a unit is known to have failed, too)
        x = onp.concatenate(
            rows_as_read(self.data["x"], self.data["c"], self.data.get("t"))[
                :2
            ]
        )
        x = x[onp.isfinite(x)]
        if not x.size:
            raise ValueError(
                f"{what}: the data hold no finite time; pass tau."
            )
        return float(onp.max(x))

    def _rmst_of(self, taus: Any, core: Any, p: Any, f0: Any) -> Any:
        """The restricted means at ``taus`` of the model at the parameters
        ``(core, p, f0)``: ``(1 - p) tau + (p - f0) int_{-gamma}^{tau -
        gamma} S_0(u) du``, with the base survival ``S_0`` 1 below its
        support (an offset, or a zero-inflated mass at 0)."""
        name = canonical_name(self.dist)
        closed = None
        if not self._has_custom_distribution():
            closed = _RMST_CLOSED_FORM.get(name)
        p, f0 = float(p), float(f0)
        out = onp.full(len(taus), onp.nan)
        for i, tau in enumerate(onp.asarray(taus, dtype=float)):
            if onp.isnan(tau):
                continue
            base = _sf_area(
                self.dist, -self.gamma, tau - self.gamma, core, closed
            )
            out[i] = (1.0 - p) * tau + (p - f0) * base
        return out

    def _rmst_values(self, taus: Any) -> npt.NDArray:
        """The restricted means at ``taus`` at the fitted parameters."""
        if self.hr != 1:
            return _hr.rmst(self, taus)
        return self._rmst_of(taus, self.params, self.lfp_p, self.f0)

    @staticmethod
    def _rmst_scale(tau: float) -> tuple:
        """The scale of a bound on the restricted mean to ``tau``: the
        logit of its fraction of ``tau``, so the bounds stay in (0, tau)."""
        return (
            lambda v: np.log(v) - np.log(tau - v),
            lambda u: tau * expit(u),
            lambda v: 1.0 / v + 1.0 / (tau - v),
            (_LN_TINY, -_LN_TINY),
        )

    def _rmst_wald(
        self, taus: npt.NDArray, alpha_ci: float, bound: str
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """The restricted means at ``taus``, their delta-method standard
        errors and their Wald bounds (on the scale of :meth:`_rmst_scale`).
        """
        ctx = self._cb_context()

        def rmst_of(phi: npt.NDArray) -> Any:
            core, p, f0 = self._cb_unpack(phi, ctx)
            if self.hr != 1:
                return _hr.at(self, core, p, f0)._rmst_values(taus)
            return self._rmst_of(taus, core, p, f0)

        value = onp.asarray(rmst_of(ctx.phi_hat), dtype=float)
        with np.errstate(all="ignore"):
            jac = onp.atleast_2d(central_jacobian(rmst_of, ctx.phi_hat))
            var = onp.einsum("ij,jk,ik->i", jac, ctx.cov, jac)
        sd = self._cb_sd(var, taus, "rmst")
        width = 2 if bound == "two-sided" else 1
        out = onp.full((len(taus), width), onp.nan)
        for i, tau in enumerate(taus):
            if onp.isnan(value[i]):
                continue
            if tau == 0:
                out[i] = 0.0
                continue
            found = self._summary_wald(
                value[i : i + 1],
                var[i : i + 1],
                self._rmst_scale(float(tau)),
                alpha_ci,
                bound,
                "rmst",
            )
            out[i] = onp.ravel(found)
        return value, sd, out

    @wald_needs_a_maximum
    def rmst(self, tau: float | None = None, alpha_ci: float = 0.05) -> dict:
        r"""
        Restricted mean survival time up to ``tau`` with inference: the
        expected time a unit lives within the first ``tau`` of its life,
        as the non-parametric models' ``rmst`` gives it from their curve.

        It is the area under the fitted survival function from 0 to
        ``tau``,

        .. math::
            \mu(\tau) = \int_0^\tau S(t)\, dt = E[\min(T, \tau)],

        in closed form for the Exponential,
        :math:`(1 - e^{-\lambda\tau}) / \lambda`, the Weibull,
        :math:`\alpha\, \Gamma(1 + 1/\beta)\, P(1/\beta, (\tau/\alpha)^\beta)`
        (:math:`P` the regularised lower incomplete gamma function), the
        Gamma and the LogNormal, and otherwise by adaptive quadrature of
        :meth:`sf`. An offset (``gamma``) adds the time before it, where
        nothing fails; a limited failure population (``lfp_p < 1``) adds
        :math:`(1 - p)\tau` for the units that never fail (so its RMST is
        finite while its mean is not); zero inflation takes the mass at 0
        out. For a distribution on the whole line it is still the area
        from 0, the time lived in :math:`[0, \tau]`.

        The standard error is the delta method's,
        :math:`\sqrt{g^\top \Sigma g}` with :math:`g` the gradient of
        :math:`\mu(\tau)` in the parameters (central differences) and
        :math:`\Sigma` the parameters' :meth:`covariance` (the inverse
        observed information; the robust one for a weighted fit). The
        interval is that Wald bound on the logit of
        :math:`\mu(\tau)/\tau`, so it stays inside :math:`(0, \tau)`:
        :meth:`rmst_cb` with ``method="wald"``, which also has the
        likelihood-ratio and bootstrap bounds.

        Parameters
        ----------
        tau : scalar, optional
            The horizon. Defaults to the largest observed time (or the
            last by which a unit is known to have failed), as for the
            non-parametric models; a model with no data needs it.
            Unlike theirs, a ``tau`` past the data is allowed: the
            fitted distribution extrapolates.
        alpha_ci : scalar, optional
            Significance level for the interval (default 0.05).

        Returns
        -------
        dict
            ``{"rmst", "se", "lower", "upper", "tau"}``, as the
            non-parametric models' ``rmst``.

        Raises
        ------
        ValueError
            Where the model has no bounds (not fitted by MLE, or no
            covariance): ``mean(tau=tau)`` gives the point estimate. Also
            for a discrete distribution, and for a negative or infinite
            ``tau``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> model = Weibull.fit(Weibull.random(30, 10, 3))
        >>> res = model.rmst(tau=8)
        >>> print(round(res["rmst"], 4), round(res["se"], 4))
        6.6396 0.3239
        >>> print(round(res["lower"], 4), round(res["upper"], 4))
        5.8845 7.1635

        See Also
        --------
        rmst_cb : bounds on it at several horizons, by other methods.
        surpyval.rmst_diff : compare the RMST of two groups.
        """
        check_alpha_ci(alpha_ci)
        if tau is None:
            tau = self._rmst_default_tau("rmst")
        t = self._rmst_taus(tau)
        if t.size != 1:
            raise ValueError(
                "rmst takes one tau; rmst_cb bounds several at once."
            )
        try:
            self._check_summary_cb(alpha_ci, "two-sided", "rmst")
            if not self._has_core_covariance():
                raise self._no_covariance_error()
        except ValueError as error:
            raise ValueError(
                "{}. The point estimate alone is model.mean(tau={:g}).".format(
                    str(error).rstrip("."), float(t[0])
                )
            ) from None
        self._warn_offset_wald("rmst")
        value, sd, cb = self._rmst_wald(t, alpha_ci, "two-sided")
        return {
            "rmst": float(value[0]),
            "se": float(sd[0]),
            "lower": float(cb[0, 0]),
            "upper": float(cb[0, 1]),
            "tau": float(t[0]),
        }

    @keeps_query_shape
    @wald_needs_a_maximum
    def rmst_cb(
        self,
        tau: npt.ArrayLike | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the restricted mean survival time,
        :meth:`rmst`, at one horizon or several.

        Parameters
        ----------
        tau : array like or scalar, optional
            The horizons. Defaults to that of :meth:`rmst`.
        alpha_ci : scalar, optional
            The level of significance at which the bound will be computed.
            Defaults to 0.05.
        bound : ('two-sided', 'upper', 'lower'), str, optional
            Compute either the two-sided, upper or lower confidence bound(s).
            Defaults to two-sided.
        method : ('wald', 'lr', 'bootstrap', 'bca', 'exact'), str, optional
            ``"wald"`` (default) is the delta method on the logit of
            ``rmst / tau``, which keeps the bounds in ``(0, tau)``;
            ``"lr"`` the likelihood-ratio bound, the extreme of the RMST
            over the parameters' likelihood region, as for
            :meth:`mean_cb` (with an offset, a limited failure population
            or zero inflation, over every fitted parameter);
            ``"bootstrap"`` and ``"bca"`` the case bootstrap's percentile
            and BCa intervals of the refits' RMST, as for :meth:`cb`,
            which include an offset's uncertainty (the Wald bound holds
            it at its estimate, with a warning).
            ``"exact"``, for the families and data of
            :meth:`param_cb`'s ``"exact"``: the RMST at the ends of the
            parameter's exact interval.
        n_boot : int, optional
            The number of bootstrap refits, with ``method="bootstrap"``
            or ``"bca"``. Defaults to 1000.
        random_state : int or numpy Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------
        cb : scalar or numpy array
            The bound(s), shaped as ``tau``; a two-sided bound adds a last
            ``[lower, upper]`` axis. At ``tau = 0`` the RMST and its
            bounds are 0.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> model = Weibull.fit(Weibull.random(30, 10, 3))
        >>> model.rmst_cb([4, 8]).round(3)
        array([[3.642, 3.946],
               [5.885, 7.163]])
        >>> model.rmst_cb(8, method="lr").round(3)
        array([5.906, 7.178])
        """
        check_alpha_ci(alpha_ci)
        self._check_summary_cb(alpha_ci, bound, "rmst_cb", method)
        if tau is None:
            tau = self._rmst_default_tau("rmst_cb")
        t = self._rmst_taus(tau, "rmst_cb")
        if self._is_exact("rmst_cb", method, bootstrap=True):
            from . import _exact

            return _exact.bound(
                self, lambda m: m._rmst_values(t), alpha_ci, bound, "rmst_cb"
            )
        self._refuse_weighted_method(method, bootstrap=True)
        if self._is_lr("rmst_cb", method, bootstrap=True):
            warn_past_tested(alpha_ci, "lr")
            out = onp.full((t.size, 2 if bound == "two-sided" else 1), 0.0)
            for i, tau_i in enumerate(t):
                if onp.isnan(tau_i):
                    out[i] = onp.nan
                elif tau_i > 0:
                    found = self._lr_summary(
                        "rmst",
                        [tau_i],
                        alpha_ci,
                        bound,
                        scale=self._rmst_scale(float(tau_i)),
                    )
                    out[i] = onp.ravel(found)
            _peaks.warn_if_left_out(
                self,
                out,
                lambda m: m._rmst_values(t),
                "the restricted mean",
                alpha_ci,
                bound,
            )
        elif kind := self._boot_kind(method):
            from . import _bootstrap

            out = _bootstrap.rmst_cb_bootstrap(
                self,
                t,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                kind,
            )
            out = onp.reshape(out, (t.size, -1))
        else:
            if not self._has_core_covariance():
                raise self._no_covariance_error()
            self._warn_offset_wald("rmst_cb")
            out = self._rmst_wald(t, alpha_ci, bound)[2]
        return out if bound == "two-sided" else out[:, 0]

    def _lr_summary(
        self,
        kind: str,
        args: Any,
        alpha_ci: float,
        bound: str,
        scale: tuple | None = None,
        solve: bool = True,
    ) -> npt.NDArray:
        """The likelihood-ratio bounds on the quantiles ``qf(args)``, the
        mean (``args`` ``[None]``) or the mean residual lives
        ``mrl(args)`` (``kind``), on the ``scale`` of ``_summary_scale``
        (or the one given), through ``_summary_cb_lr``, or from the
        family's closed form where it has one (``_lr_closed_form``), or
        solved directly (``_lr_solved``, but not without ``solve``).

        For an offset, limited-failure or zero-inflated model they are
        functions of every fitted parameter (``ExtendedLikelihoodRatio``),
        the model's own: a quantile can then be 0 (below ``f0``) or
        infinite (above ``lfp_p``), and its bound is that edge where the
        region reaches it (and past 0, where some fail before the mass
        there: ``_lr_past_the_mass``). An offset model's quantile and mean
        are bounded on their own scale (the offset moves the support's
        start). The
        mean and the mean residual life of a limited-failure model are
        infinite wherever ``lfp_p < 1``, so with ``lfp_p`` estimated (at 1:
        the callers return ``inf`` below it) their upper bound is
        infinite, and the lower bound is the least over the region's
        slice at ``lfp_p = 1``.
        """
        from surpyval._likelihood_ratio.search import signed_side

        # (a one-sided bound beyond one half is the other side's: the
        # infinite upper end below is then the lower asked for)
        alpha_ci, bound = signed_side(alpha_ci, bound)
        self._ensure_surv_data()
        extended = self._lr_extended()

        def limit_fns(limit: Parametric) -> list[Callable[..., Any]]:
            # The same functions of a limit of the family (a plain model)
            return limit._lr_plain_fns(kind, args)

        own = self._lr_closed_form(kind, args, alpha_ci, bound)
        if own is not None:
            return own
        if solve:
            found = self._lr_solved_and(
                kind,
                args,
                alpha_ci,
                bound,
                lambda rest: self._lr_summary(
                    kind, rest, alpha_ci, bound, scale, False
                ),
            )
            if found is not None:
                return found
        in_another = self._lr_summary_in_a_larger_unit(
            kind, args, alpha_ci, bound, scale
        )
        if in_another is not None:
            return in_another
        fns: list[Callable[..., Any]]
        if extended is None:
            ends = self._lr_infinite_ends(kind, args, alpha_ci, bound)
            if ends is not None:
                rows = ends.reshape(len(ends), -1)
                rest = np.isnan(rows).any(axis=1)
                if not rest.all():
                    if rest.any():
                        ends[rest] = self._lr_summary(
                            kind,
                            np.asarray(args)[rest],
                            alpha_ci,
                            bound,
                            scale,
                        )
                    return ends
            fns = self._lr_plain_fns(kind, args)
            out = self._summary_cb_lr(
                fns, alpha_ci, bound, kind, scale, limit_fns
            )
            out = self._lr_open_ends(kind, out, alpha_ci, bound)
            if ends is not None:
                out = np.where(np.isnan(ends), out, ends)
            return out

        def value_of(phi: npt.NDArray, a: Any) -> float:
            model = extended._at(phi)
            with np.errstate(all="ignore"):
                if kind == "qf":
                    out = model.qf(a)
                elif kind == "mean":
                    out = model.mean()
                elif kind == "rmst":
                    out = model._rmst_values([a])
                else:
                    out = model.mrl(a)
            return float(onp.ravel(onp.asarray(out, dtype=float))[0])

        fns = [lambda phi, a=a: value_of(phi, a) for a in args]
        if scale is None:
            if self.offset:
                scale = (
                    lambda v: v,
                    lambda u: u,
                    lambda v: np.ones_like(v),
                    (-1e300, 1e300),
                )
            else:
                scale = self._summary_scale(zero_floor=bool(self.zi))
        to_psi, from_psi, slope, ends = scale

        def to_value(u: Any) -> Any:
            # The end of the scale is the edge of the range: an infinite
            # quantile (past lfp_p)
            if np.isfinite(ends[1]) and u >= ends[1]:
                return np.inf
            return from_psi(u)

        if kind != "rmst":
            # (a restricted mean is at most tau: the end of its scale is
            # tau, not an infinite value)
            scale = (to_psi, to_value, slope, ends)
        if (
            kind in ("mean", "mrl")
            and self.lfp
            and not self._is_fixed_param(self.lfp_name)
        ):
            from ._likelihood_ratio_extended import ExtendedLikelihoodRatio

            held = ExtendedLikelihoodRatio(self, held={extended._p_idx})
            n = len(fns)
            inf = np.full(n, np.inf)
            if bound == "upper":
                return inf
            found = held._summary_cb_lr(fns, alpha_ci, bound, kind, scale)
            self._warn_may_be_short(found, f"on {kind}", alpha_ci, bound)
            if bound == "lower":
                return found
            return np.column_stack([found[:, 0], inf])
        out = extended._summary_cb_lr(
            fns, alpha_ci, bound, kind, scale, limit_fns
        )
        if kind == "qf":
            out = extended._summary_with_whole_share(
                out,
                alpha_ci,
                bound,
                kind,
                lambda m: np.asarray(args, dtype=float) > 0.95,
                lambda m, at, a, side: m._lr_summary(
                    kind, np.asarray(args, dtype=float)[at], a, side
                ),
            )
            if self.zi and self.offset:
                # (asked of the region, not of the fit: an offset fitted
                # above 0 has some below it there)
                out = self._lr_past_the_mass(out, args, alpha_ci, bound)
        self._warn_may_be_short(out, f"on {kind}", alpha_ci, bound)
        return out

    def _lr_open_ends(
        self, kind: str, out: npt.NDArray, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The bounds ``out`` on ``kind``, infinite where a mean or a mean
        residual life is at the end of the log scale: the region holds
        infinite ones."""
        if kind not in ("mean", "mrl"):
            return out
        out = np.where(out >= np.exp(_LN_MAX), np.inf, out)
        self._warn_may_be_finite(out, f"on {kind}", alpha_ci, bound)
        return out

    def _lr_infinite_ends(
        self, kind: str, args: Any, alpha_ci: float, bound: str
    ) -> npt.NDArray | None:
        """The ends of ``_lr_summary`` that are known to be infinite, and
        ``nan`` for the others (:func:`~._lr_constant_chance.infinite_ends`);
        ``None`` where none is known. A mean on the whole line is ``mu`` plus
        ``sigma`` times a number, as the quantile is that is this fit's mean.
        """
        if kind == "mean" and self.dist.support[0] == -np.inf:
            args = [self.ff(self.mean())]
        elif kind != "qf":
            return None
        return infinite_ends(self, args, alpha_ci, bound)

    def _lr_past_the_mass(
        self, out: npt.NDArray, probs: Any, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The likelihood-ratio bounds ``out`` on the quantiles at
        ``probs`` of a model that can fail before 0 beside its mass there
        (an offset and zero inflation), with the ends that stopped at 0
        taken past it where the region goes past it.

        The quantile is 0 all over the mass, so the search has nothing to
        follow from there. The band on ``ff`` says where it goes: the
        greatest quantile is above 0 where the least ``ff(0)`` is below
        ``p``, and it is then the time at which the least ``ff`` reaches
        ``p``; the least quantile is below 0 where the greatest ``ff``
        just before 0 is above ``p``, and so on."""
        from surpyval._likelihood_ratio.check import warn_unsettled

        x = np.abs(onp.ravel(np.asarray(self.data["x"], dtype=float)))
        x = x[np.isfinite(x) & (x > 0)]
        middle = float(np.log(np.median(x))) if x.size else 0.0
        ends = onp.array(out, dtype=float)
        rows = ends.reshape(len(ends), -1)
        signs = {"two-sided": (-1, 1), "lower": (-1,)}.get(bound, (1,))
        side = {"upper": "lower", "lower": "upper"}.get(bound, bound)
        unsure = []
        for i, k in zip(*onp.nonzero(rows == 0.0)):
            p, up = float(probs[i]), signs[k] > 0

            def past(t: float, p: float = p, up: bool = up) -> float:
                """How far ``p`` is past the band at ``t``, from 0 out:
                below 0 while the quantile can be further out."""
                band = onp.ravel(self._cb_lr([t], "ff", alpha_ci, side))
                return float(band[0] - p if up else p - band[-1])

            with collecting_warnings() as said:
                found, met = _crossing_out(past, middle, up)
            rows[i, k] = found
            if said or not met:
                unsure.append(p)
        if unsure:
            warn_unsettled(
                f"on qf at p = {sorted(set(unsure))}",
                alpha_ci,
                bound,
                self._lr_instead(),
            )
        return ends

    def _lr_plain_fns(self, kind: str, args: Any) -> list[Callable[..., Any]]:
        """``_lr_summary``'s functions of the core parameters of a model
        with no extra parameters: the quantiles ``qf(args)``, the mean
        (``args`` ``[None]``), the restricted means or the mean residual
        lives at ``args`` (``kind``)."""
        return self._lr_off_the_edge(self._lr_fitted_fns(kind, args))

    def _lr_off_the_edge(self, fns: list) -> list[Callable[..., Any]]:
        """Functions of the core parameters for a likelihood-ratio search,
        which can reach one the distribution's functions refuse (a
        Hypoexponential's rate rounded to 0 or infinity): there, at the
        nearest they take (``dist._lr_off_the_edge``)."""
        inside = getattr(self.dist, "_lr_off_the_edge", None)
        if inside is None:
            return fns
        return [lambda theta, f=f: f(inside(tuple(theta))) for f in fns]

    def _lr_fitted_fns(self, kind: str, args: Any) -> list[Callable[..., Any]]:
        """:meth:`_lr_plain_fns`' functions, as the distribution gives
        them."""
        if kind == "qf":
            return [
                lambda theta, a=a: self.dist.qf(np.array([a]), *theta)[0]
                for a in args
            ]
        if kind == "mean":
            return [lambda theta: self.dist.mean(*theta)]
        if kind == "rmst":
            return [
                lambda theta, a=a: float(
                    self._rmst_of([a], theta, 1.0, 0.0)[0]
                )
                for a in args
            ]
        return [
            lambda theta, a=a: float(self.dist.mrl(a - self.gamma, *theta))
            for a in args
        ]

    def _refuse_weighted_method(
        self, method: Any, bootstrap: bool = False
    ) -> None:
        """Refuse, for a fit with weights ``w``, the likelihood-ratio
        bound, which weights make invalid, and the bootstrap where the
        caller has no case bootstrap (``bootstrap=False``); Wald bounds use
        the robust covariance."""
        if not self.weighted or not isinstance(method, str):
            return
        from surpyval.utils.weights import refuse_bootstrap, refuse_lr

        m = str(method or "wald").lower()
        if m in ("lr", "likelihood", "likelihood-ratio", "profile"):
            raise refuse_lr()
        if m in ("bootstrap", "bca") and not bootstrap:
            raise refuse_bootstrap()

    def _refuse_hr_bound(self, what: str, method: Any) -> None:
        """Refuse, saying what to use, the pivotal bound on a function
        (``cb``, ``quantile_cb``) of a model with a hazard ratio: it is for
        a probability-plotting fit, which cannot take ``hr``. Every other
        bound holds ``hr`` fixed."""
        if self.hr == 1 or not self._is_pivotal(method):
            return
        raise ValueError(
            f"{what}(method='{method}') is not available for a model "
            f"with a hazard ratio (hr = {self.hr:g}): the pivotal bound "
            "is for a probability-plotting fit, which cannot carry hr; "
            "use method='wald', 'lr' or 'bootstrap', which hold hr fixed."
        )

    @staticmethod
    def _boot_kind(method: Any) -> str | None:
        """The bootstrap interval ``method`` asks for: ``"bootstrap"`` (the
        percentile interval) or ``"bca"``; ``None`` for any other method."""
        if isinstance(method, str) and method.lower() in ("bootstrap", "bca"):
            return method.lower()
        return None

    @staticmethod
    def _is_pivotal(method: Any) -> bool:
        """Whether ``method`` asks for the pivotal Monte Carlo bound of a
        probability-plotting fit (``_pivotal``)."""
        return isinstance(method, str) and method.lower() == "pivotal"

    @staticmethod
    def _is_guaranteed(method: Any) -> bool:
        """Whether ``method`` asks for the bound that holds at least its
        level (``_guaranteed``)."""
        return isinstance(method, str) and method.lower() == "guaranteed"

    def _offers_pivotal(self) -> bool:
        """Whether this fit has the pivotal bound (``_pivotal``): a plain
        probability-plotting fit of a location-scale family, with every
        parameter estimated, that keeps its data, exact or right censored
        and not truncated. A refusal of ``method`` lists ``'pivotal'``
        only where this holds (#1657)."""
        from ._pivotal import PIVOTAL_FAMILIES

        if not (
            self.method == "MPP"
            and self.dist.canonical_name in PIVOTAL_FAMILIES
            and not self.offset
            and not (self.lfp or self.zi or getattr(self, "weighted", False))
            and not self._user_fixed_idx()
        ):
            return False
        # (and the data _pivotal._units takes: kept, exact or right
        # censored, not truncated)
        data = getattr(self, "data", None)
        if data is None:
            return False
        c = np.asarray(data["c"])
        t = data.get("t")
        return bool(np.all((c == 0) | (c == 1))) and not (
            t is not None and np.isfinite(np.asarray(t, dtype=float)).any()
        )

    def _mpp_offered(self, name: str) -> tuple[str, ...]:
        """The bounds ``name`` gives a probability-plotting fit: the
        bootstrap's, and the pivotal bound where :meth:`_offers_pivotal`
        (#1657). Refused for a line that the data do not settle."""
        if self._line_range is not None and self._line_range.many:
            raise self._unsettled_line_error(name)
        offered: tuple[str, ...] = ("bootstrap", "bca")
        if name in _PIVOTAL_BOUNDS and self._offers_pivotal():
            offered += ("pivotal",)
        return offered

    def _is_lr(self, name: str, method: Any, bootstrap: bool = False) -> bool:
        """Whether ``method`` asks the bound method ``name`` for the
        likelihood-ratio bound; ``"wald"`` (and, where the caller has it,
        ``"bootstrap"``, and where the family has it, ``"exact"``) is not,
        and anything else is refused by
        :func:`~surpyval.utils.validation.check_bound_method`."""
        return self._bound_kind(name, method, bootstrap) == "lr"

    def _is_exact(
        self, name: str, method: Any, bootstrap: bool = False
    ) -> bool:
        """Whether ``method`` asks the bound method ``name`` for the
        exact interval (:mod:`._exact`), checked as :meth:`_is_lr`."""
        return self._bound_kind(name, method, bootstrap) == "exact"

    def _bound_kind(
        self, name: str, method: Any, bootstrap: bool = False
    ) -> str:
        """``method`` as :func:`check_bound_method` reads it, for the
        bound method ``name``."""
        from . import _exact, _guaranteed

        if self._is_guaranteed(method):
            # (the three that have it hand over before they ask)
            raise _guaranteed.refused(self, name)
        if self.data is None and self._weibayes_alpha_ci is None:
            # (a weibayes model's refusals say what it is, below)
            return self._bound_kind_without_data(name, method, bootstrap)
        if self.method == "MPP" and bootstrap:
            # A probability-plotting fit has the bootstrap's bounds and,
            # where it applies, the pivotal one: not the Wald or the
            # likelihood-ratio bound, as it carries no covariance and is
            # not a maximum of the likelihood (#1657).
            mpp = self._mpp_offered(name)
            use = _use_methods(mpp)
            return check_bound_method(
                str(self.dist.name),
                name,
                method,
                mpp,
                wald=(_MPP_NO_COVARIANCE, use),
                lr=(
                    "a probability-plotting fit (how='MPP') is not a "
                    "maximum of the likelihood, which the likelihood-ratio "
                    "bound profiles",
                    use,
                ),
                exact=(
                    _exact.refusal(self)
                    or "it is built for a maximum-likelihood fit "
                    "(how='MLE')",
                    use,
                ),
            )
        # A fit that is not a maximum, its likelihood unbounded where it
        # stopped (a Beta4 end on an observation, #1862), has no bound of
        # any kind
        self._refuse_no_maximum(name)
        offered: tuple[str, ...] = ("wald", "lr")
        refused: Any = None
        if bootstrap and self._bootstrap_refusal is not None:
            refused = (self._bootstrap_refusal, "method='lr' or method='wald'")
        elif bootstrap:
            offered += ("bootstrap", "bca")
        asked = canonical_bound_method(method, (*offered, "exact"))
        if _exact.offers(self) and (
            # (asked for where it is not built, or the data do not allow
            # it, it is refused with why)
            asked == "exact"
            or _exact.built_for(self, name)
            and (asked in offered or _exact.data_allow(self))
        ):
            offered += ("exact",)
        if name in _PIVOTAL_BOUNDS and _guaranteed.refusal(self) is None:
            offered += ("guaranteed",)
        # (the alternative an 'exact' refusal names is one this fit has)
        why = _exact.refusal(self)
        exact: Any = why
        parametric: Any = None
        if self.dist.name == "Uniform":
            use = "method='lr' (a Uniform has no Wald bounds)"
            exact = (why, use)
            # (not the default, 'wald', which a Uniform refuses)
            if "exact" in offered:
                use += " or method='exact'"
            parametric = (PARAMETRIC_NOT_BUILT, use)
        elif self.method == "MPP" and bootstrap:
            use = "method='bootstrap' (a probability-plotting fit has no "
            use += "Wald bounds)"
            exact = (why, use)
        elif self.dist.name in _exact.FAMILIES and (
            self.data is None or self.method != "MLE"
        ):
            exact = (why, "a maximum-likelihood fit to the data, fit(x)")
        return check_bound_method(
            str(self.dist.name),
            name,
            method,
            offered,
            exact=exact,
            bootstrap=refused,
            bca=refused,
            parametric_bootstrap=parametric,
        )

    def _bound_kind_without_data(
        self, name: str, method: Any, bootstrap: bool
    ) -> str:
        """:meth:`_bound_kind` for a model without its data (built from
        parameters, or restored from a dict saved without them): the Wald
        bound, where it carries a covariance, is the only one it can
        compute; every other kind is refused by name, and with no
        covariance every call is (#1693). A fit with no maximum has no
        bound of any kind (#1862)."""
        self._refuse_no_maximum(name)
        what = f"{self.dist.name}.{name}"
        if self._too_few_units is not None:
            raise self._no_covariance_error()
        if not self._has_core_covariance():
            raise ValueError(
                f"{what} has no bound here: this model {_WITHOUT_DATA} and "
                "carries no parameter covariance, so neither the Wald bound "
                "nor any bound computed from the data is available. "
                f"{self._refit_for_bounds()}."
            )
        use = "method='wald' (the default), from the stored covariance"
        why = f"it is computed from the data, and this model {_WITHOUT_DATA}"
        return check_bound_method(
            str(self.dist.name),
            name,
            method,
            ("wald",),
            lr=(why, use),
            bootstrap=(why, use),
            exact=(why, use),
            bca=(
                f"method='bca' resamples the data, and this model "
                f"{_WITHOUT_DATA}",
                use,
            ),
        )

    def _quantile_cb_exact(
        self, probs: npt.NDArray, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """``quantile_cb(method="exact")``: the quantile at the ends of
        the parameter's exact interval (:mod:`._exact`)."""
        from . import _exact

        return _exact.quantile_cb(self, probs, alpha_ci, bound)

    def _cb_exact(
        self, t: npt.NDArray, on: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """``cb(method="exact")`` (:mod:`._exact`)."""
        from . import _exact

        if on not in CB_ON and on not in ("F", "R"):
            raise option_error("on", on, CB_ON)
        return _exact.cb(self, t, on, alpha_ci, bound)

    def _warn_offset_wald(self, what: str) -> None:
        """Warn that an offset model's Wald bound holds the offset at its
        estimate (#645)."""
        if not self.offset:
            return
        warnings.warn(
            _OFFSET_WALD_WARNING.format(what=what),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    def _check_summary_cb(
        self,
        alpha_ci: float,
        bound: str,
        what: str = "this bound",
        method: Any = None,
    ) -> None:
        self._refuse_unbounded_fit(method)
        self._refuse_no_maximum(what)
        self._refuse_probability_model(what)
        check_option("bound", bound, BOUNDS)
        if not 0 < alpha_ci < 1:
            raise alpha_ci_error(alpha_ci)

    def _weibayes_note(self) -> str:
        """Why a model built by ``weibayes`` has no bounds of its own."""
        alpha_ci = float(self._weibayes_alpha_ci or 0.0)
        level = f"{100 * (1 - alpha_ci):g}%"
        return (
            f"a weibayes model is itself the bound. Its scale is the lower "
            f"{level} confidence bound, so its sf(x) is the lower bound on "
            "the reliability at x and its qf(p) the lower bound on the life "
            "at p. Call weibayes with another alpha_ci for another "
            "confidence level."
        )

    def _refuse_unbounded_fit(self, method: Any) -> None:
        """Refuse a bound of a model not fitted by maximum likelihood,
        except the case bootstrap of a fit to data by a method a refit
        repeats (:data:`._bootstrap.REFIT_METHODS`): the bootstrap is the
        sampling law of the estimator, whatever it is (Efron 1979; Efron &
        Tibshirani 1993, ch. 6), so it needs no likelihood."""
        if self.method == "MLE":
            return
        from ._bootstrap import REFIT_METHODS

        if self._boot_kind(method) and self.method in REFIT_METHODS:
            return
        raise self._no_bounds_error()

    def _unsettled_line_error(self, name: str) -> ValueError:
        return ValueError(
            f"{self.dist.name}.{name} has no bound here: "
            f"{self._bootstrap_refusal}. model.solution.range() says how far "
            "the line is open. For bounds fit with how='MLE'."
        )

    def _no_bounds_error(self) -> ValueError:
        """The refusal of a bound on a model that was not fitted by MLE.

        A Weibayes model gets its own explanation: its parameters already
        are the bound, so asking ``cb`` for one is a misunderstanding the
        bare "Only MLE" message does not clear up."""
        from ._bootstrap import REFIT_METHODS

        if self._line_range is not None and self._line_range.many:
            return self._unsettled_line_error("cb")
        message = "Only MLE has confidence bounds"
        if self.data is None and self._weibayes_alpha_ci is None:
            # (every bound it could have needs the data: say so, #1693)
            return ValueError(
                f"{message}; this model {_WITHOUT_DATA}. "
                f"{self._refit_for_bounds()}"
            )
        if self.method in REFIT_METHODS:
            message += (
                f", except the case bootstrap of a fit by {self.method} "
                "(method='bootstrap' or 'bca'), which refits by the same "
                "method"
            )
        if self.method == "MPP":
            message += (
                ", and the pivotal bounds of a probability-plotting fit: "
                "cb, quantile_cb and param_cb with method='pivotal' (for "
                "the Weibull, LogNormal, LogLogistic, Normal, Logistic, "
                "Gumbel, GumbelLEV and Exponential)"
            )
        if self.method in REFIT_METHODS:
            message += ". For other bounds refit with how='MLE'"
        if self._weibayes_alpha_ci is not None:
            message += ": " + self._weibayes_note()
        return ValueError(message)

    def _refit_for_bounds(self) -> str:
        """What a model without its data does to have bounds: fit to the
        data by maximum likelihood, or, for a fit whose bounds the data
        give (maximum likelihood, and the case bootstrap of a fit a refit
        repeats, :data:`._bootstrap.REFIT_METHODS`), save it with them; a
        model built from parameters has no data to save (#1693)."""
        from ._bootstrap import REFIT_METHODS

        out = (
            f"Fit it to the data by maximum likelihood, "
            f"{self.dist.name}.fit(x)"
        )
        if self.method == "MLE" or self.method in REFIT_METHODS:
            out += ", or save a fitted model with to_dict(with_data=True)"
        return out

    def _no_covariance_error(self) -> ValueError:
        """The refusal of a standard error or Wald bound: as
        ``no_covariance_error``, but a Weibayes model says why it has
        none (see ``_no_bounds_error``)."""
        if self._weibayes_alpha_ci is not None:
            note = self._weibayes_note()
            return ValueError(
                "The model carries no parameter covariance: "
                + note[0].upper()
                + note[1:]
            )
        if self._is_solved_uniform():
            from .fitters.direct_uniform import NO_BOUND

            return ValueError(
                "This Uniform has no parameter covariance, no standard error "
                f"and no bound of any kind: {NO_BOUND}."
            )
        if self._too_few_units is not None:
            error = no_covariance_error(self._too_few_units.why())
            return ValueError(f"{error} {ENOUGH_UNITS}")
        uniform = self.dist.name == "Uniform" and self.method == "MLE"
        error = no_covariance_error(
            "a Uniform's parameters are the ends of its support, where the "
            "likelihood has no curvature to give one"
            if uniform
            else _NO_COVARIANCE_WHY
        )
        from ._bootstrap import REFIT_METHODS

        if self.method in REFIT_METHODS and self.data is not None:
            return ValueError(
                f"{str(error).rstrip('.')}: a fit by {self.method} "
                "maximises no likelihood. Use method='bootstrap' or 'bca' "
                "(the case bootstrap, refitting by the same method), or "
                "refit with how='MLE' for the Wald and likelihood-ratio "
                "bounds."
            )
        if self.method != "MLE" or self.data is None:
            return error
        # A maximum likelihood fit still has the bounds that need no
        # covariance: say which (principles 2 and 22).
        discrete = bool(getattr(self.dist, "discrete", False))
        boot = (
            "method='bootstrap' (on cb, param_cb, quantile_cb, rmst_cb "
            "and mrl_cb)"
        )
        if self.weighted:
            # Weights refuse the likelihood-ratio bounds; the case
            # bootstrap is what is left, for a continuous distribution.
            if discrete:
                return error
            use = boot
        elif uniform:
            # Not the bootstrap: every refit's ends are inside the
            # estimate's, so its percentile intervals on them stop at
            # the estimate and never hold the truth (#1585).
            return ValueError(
                "A Uniform has no parameter covariance, and no Wald bound "
                "(method='wald', the default): "
                "it is a non-regular family, whose parameters are the ends "
                "of its support, and its likelihood is largest at the "
                "sample's extremes, where it has no derivative, so there is "
                "no Fisher information to give a standard error (Cox and "
                "Hinkley 1974, section 9.2). Use method='lr' (on every "
                "bound; Wilks' limit fails at a support end, so it covers "
                "less than its level, about 83 to 85% at a nominal 95%) or, "
                "on complete data, "
                "method='exact' (the order-statistic interval, which holds "
                "its level; on param_cb, cb on sf, ff and Hf, quantile_cb "
                "and mean_cb, with no parameter fixed)."
            )
        else:
            use = "method='lr' (the likelihood-ratio bound, on every bound)"
            if not discrete:
                use += " or " + boot
        return ValueError(
            f"{error} The bounds that need no covariance are "
            f"available: use {use}."
        )

    def _refuse_probability_model(self, what: str) -> None:
        """The one message for the bounds a Bernoulli,
        FixedEventProbability or Binomial fit does not have (#580): its
        uncertainty is that of ``p``, which ``param_cb`` bounds."""
        if getattr(self.dist, "_probability_cb", None) is None:
            return
        raise ValueError(
            "{} is not available for a {} model, whose one estimated "
            "parameter is the event probability p: bound it with "
            "param_cb('p') (exact Clopper-Pearson bounds by default). The "
            "probability of no event, 1 - p, has the bounds 1 - upper and "
            "1 - lower.".format(what, self.dist.name)
        )

    def _summary_scale(self, zero_floor: bool = False) -> tuple:
        """The scale a quantile or the mean is bounded on, from the
        model's support ``(lo, hi)``: the logit of its position in the
        support when both ends are finite, the log of its distance above
        ``lo`` when only that end is, and its own scale otherwise (a
        distribution on the whole line, or one whose support ends are
        parameters). Returns ``(to_psi, from_psi, slope, ends)``: the
        transform, its inverse, its derivative and the ends of its range.
        ``zero_floor`` puts ``lo`` at 0, or a negative offset (the mean of
        a zero-inflated model, whose mass at 0 is below any other).
        """
        s0, s1 = (float(v) for v in getattr(self.dist, "support", (0, 0)))
        lo = s0 + self.gamma
        if zero_floor:
            lo = min(0.0, lo)
        hi = s1 + self.gamma
        if np.isfinite(lo) and np.isfinite(hi):
            width = hi - lo

            def to_psi(v: Any) -> Any:
                return np.log(v - lo) - np.log(hi - v)

            def from_psi(u: Any) -> Any:
                return lo + width * expit(u)

            def slope(v: Any) -> Any:
                return 1 / (v - lo) + 1 / (hi - v)

            return to_psi, from_psi, slope, (_LN_TINY, -_LN_TINY)
        if np.isfinite(lo):
            return (
                lambda v: np.log(v - lo),
                lambda u: lo + np.exp(u),
                lambda v: 1 / (v - lo),
                (_LN_TINY, _LN_MAX),
            )
        return (
            lambda v: v,
            lambda u: u,
            lambda v: np.ones_like(v),
            (-1e300, 1e300),
        )

    def _summary_wald(
        self,
        value: npt.NDArray,
        var: npt.NDArray,
        scale: tuple,
        alpha_ci: float,
        bound: str,
        what: str,
    ) -> npt.NDArray:
        """The Wald bound on ``value`` with delta-method variance ``var``,
        on the ``scale`` of ``_summary_scale``."""
        to_psi, from_psi, slope, _ = scale
        sd = self._cb_sd(var, value, what)
        if bound == "two-sided":
            k = z(1 - alpha_ci / 2) * np.array([-1.0, 1.0])
        elif bound == "lower":
            k = np.array([-z(1 - alpha_ci)])
        else:
            k = np.array([z(1 - alpha_ci)])
        with np.errstate(all="ignore"):
            psi = to_psi(value)
            se = sd * np.abs(slope(value))
            out = from_psi(psi[:, None] + k * se[:, None])
            # A value that is infinite (a quantile past a limited failure
            # population's p) or at an end of the scale is its own bound.
            edge = ~np.isfinite(psi) | (sd == 0)
        out = np.where(edge[:, None], value[:, None], out)
        return out if bound == "two-sided" else out[:, 0]

    def _quantile_cb_wald(
        self, p: npt.NDArray, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The delta-method bound on ``qf(p)``. The gradient of the
        quantile ``t`` is implicit, from ``F(t; theta) = p``:
        ``dt/dtheta = -(dF/dtheta) / f(t)``, which needs only the
        distribution function, not a differentiable ``qf``."""
        ctx = self._cb_context()
        t = np.atleast_1d(np.asarray(self.qf(p), dtype=float))
        core, p_lfp, f0 = self._cb_unpack(ctx.phi_hat, ctx)
        finite = np.isfinite(t)
        t_eval = np.where(finite, t, self.gamma + 1.0)
        with np.errstate(all="ignore"):
            jac = _parameter_jacobian(
                lambda phi: self._cb_full_ff(t_eval, phi, ctx),
                ctx.phi_hat,
                (type(self.dist), "quantile"),
            )
            if self.hr != 1:
                dens = np.asarray(
                    self.df(t_eval, continuous=True), dtype=float
                )
            else:
                dens = (p_lfp - f0) * np.asarray(
                    self.dist.df(t_eval - self.gamma, *core), dtype=float
                )
            grad = -jac / dens[:, None]
            var = np.einsum("ij,jk,ik->i", grad, ctx.cov, grad)
        # A probability within a zero-inflated model's mass at 0 has the
        # quantile 0 whatever the parameters near the estimate (the atom
        # is below the continuous part): its bound is [0, 0], with no
        # density to divide by and nothing to warn about (#663).
        mass = _hr.zero_mass(self) if self.hr != 1 else f0
        at_zero = (np.asarray(p, dtype=float) <= mass) & bool(self.zi)
        if self._fails_early():
            at_zero = t == 0
        var = np.where(finite & ~at_zero, var, 0.0)
        out = self._summary_wald(
            t, var, self._summary_scale(), alpha_ci, bound, "qf"
        )
        if self.lfp or self.zi:
            self._warn_quantile_at_share(p, out, ctx, alpha_ci, bound)
        return out

    def _warn_quantile_at_share(
        self,
        p: npt.NDArray,
        out: npt.NDArray,
        ctx: Any,
        alpha_ci: float,
        bound: str,
    ) -> None:
        """Warn where the Wald bound ``out`` on ``qf(p)`` is asked for at a
        probability inside the Wald interval of the share that can ever
        fail, or of the share failed at 0 (#2013): the limits
        ``param_cb`` gives ``lfp_p`` and ``f0``, on the logit, read at the
        model's hazard ratio. Past the upper limit of ``lfp_p`` its
        likelihood-ratio limit is asked for too."""
        tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci

        def at_hr(v: Any) -> float:
            if v >= 1:
                return float(v)
            return float(-onp.expm1(self.hr * onp.log1p(-v)))

        shares = []
        for kind, has, i in (
            ("limit", self.lfp, ctx.n_core),
            ("zero", self.zi, len(ctx.phi_hat) - 1),
        ):
            if not has:
                continue
            v = float(ctx.phi_hat[i])
            limits: list[float | None] = [None, None]
            with onp.errstate(all="ignore"):
                u = onp.log(v) - onp.log1p(-v)
                half = z(1 - tail) * onp.sqrt(ctx.cov[i, i]) / (v * (1 - v))
                if v in (0, 1):
                    # (exactly at its bound there is no slope to go by, and
                    # the interval is every share, as it is just beside it)
                    u, half = 0.0, onp.inf
                # (the quantile's upper bound goes with the share's lower
                # limit, and its lower bound with the upper)
                if bound != "lower":
                    limits[0] = at_hr(expit(u - half))
                if bound != "upper":
                    limits[1] = at_hr(expit(u + half))
            reach = None
            top = limits[1]
            if kind == "limit" and top is not None and top > at_hr(v):
                # (past the Wald limit the bound is [inf, inf]: a short
                # follow-up's likelihood-ratio limit is far above it)
                if onp.any(onp.asarray(p) > top):
                    reach = at_hr(self._lfp_upper_lr(tail))
            if kind == "zero" and self._fails_early():
                shares.extend(self._shares_at_0(alpha_ci, bound))
                continue
            shares.append(Share(kind, at_hr(v), limits[0], top, reach))
        warn_quantile_at_share(
            p,
            out,
            shares,
            alpha_ci,
            bound,
            self._share_bound_instead,
            "" if self.hr == 1 else f" (at the hazard ratio {self.hr:g})",
        )

    def _shares_at_0(self, alpha_ci: float, bound: str) -> list[Share]:
        """The two edges of the mass at 0 of a model that fails before it
        too: the shares failed by just before 0 and by 0, with their Wald
        limits. Between them the quantile is 0."""
        side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
        out = []
        for x in (float(onp.nextafter(0.0, -1.0)), 0.0):
            with ignoring_warnings():
                ends = onp.ravel(
                    self.cb(x, on="ff", alpha_ci=alpha_ci, bound=side)
                )
            low = None if side == "upper" else float(ends[0])
            high = None if side == "lower" else float(ends[-1])
            out.append(Share("zero", float(self.ff(x)), low, high, None))
        return out

    def _lfp_upper_lr(self, tail: float) -> float:
        """The one-sided likelihood-ratio upper limit of ``lfp_p`` at
        ``tail``, or ``inf`` where the fit has none, or its search failed
        in any way or did not confirm it: a check of the default bound
        never fails the call, nor warns of itself."""
        with collecting_warnings() as caught:
            try:
                limit = self.param_cb(
                    "lfp_p", alpha_ci=tail, bound="upper", method="lr"
                )
                value = float(onp.ravel(limit)[0])
            except Exception:  # weights, no data, or a failed search
                return np.inf
        return np.inf if caught or onp.isnan(value) else value

    def _share_bound_instead(self) -> str | None:
        """The ``quantile_cb`` this fit offers which follows the error of
        ``lfp_p`` and ``f0``: the likelihood-ratio bound, else the
        bootstrap, else none (a model without its data). An offset fit
        whose likelihood still rises towards the first failure is refused
        the first, and its refits by the second have no maximum either, so
        there the offset is to be fixed."""
        from surpyval._bootstrap import offered_alternative

        def check(method: str) -> None:
            self._refuse_weighted_method(method, bootstrap=True)
            self._bound_kind("quantile_cb", method, bootstrap=True)

        use = offered_alternative(check, ("lr",))
        if use:
            try:
                # (the set-up's own warnings are not this bound's)
                with ignoring_warnings():
                    self._lr_extended()
            except ValueError:
                return (
                    "The likelihood of this fit still rises as the offset "
                    "nears the first failure, so no bound of it includes "
                    "the share's error. Fix the offset, "
                    "fixed={'gamma': value} in the fit, and use "
                    "method='lr', which does."
                )
        use = use or offered_alternative(check, ("bootstrap",))
        return use and f"Use {use}, which includes the share's error."

    def _quantile_cb_discrete(
        self, p: npt.NDArray, alpha_ci: float, bound: str, method: str
    ) -> npt.NDArray:
        """The bound on a discrete quantile, the smallest ``k`` with
        ``F(k) >= p``: that ``k`` from the band on ``F`` instead of from
        ``F`` -- from its upper end for the lower bound on the quantile,
        and its lower end for the upper -- as the nonparametric
        ``quantile_cb`` inverts its band (Brookmeyer and Crowley). A
        discrete quantile is a step, with no gradient for the delta
        method. Each ``k`` is found by doubling and then bisection, so a
        heavy tail costs a few dozen evaluations of the band, not one per
        count; ``inf`` where the band does not reach ``p`` by ``2**40``.

        The Wald band is evaluated at blocks of counts, each in one
        vectorised call (see ``_first_reaching``): the doubling's counts
        all at once, then the bisection's next ten levels at a time. Its
        cost was the delta method's gradient, one reverse pass of
        autograd per count, 491 of them in one conformance test; a block's
        gradients take one pass (#591). The likelihood-ratio band is a
        search at each count, so it is still asked for one at a time.
        """
        start = float(getattr(self.dist, "support", (0, np.inf))[0])
        start = 0.0 if not np.isfinite(start) else start
        self._refuse_weighted_method(method)
        lr = self._is_lr("quantile_cb", method)
        ctx = None if lr else self._cb_context()

        def band_ends(ks: npt.NDArray, end: str) -> npt.NDArray:
            # "upper" or "lower" end of the band on F at the counts ks: the
            # one-sided bound at alpha_ci for a one-sided bound on the
            # quantile, the end of the two-sided band otherwise
            if lr:
                values = np.empty(len(ks))
                for j, k in enumerate(ks):
                    if seen is not None:
                        seen.k = float(k)
                    values[j] = self._ff_band_end(
                        k, end, alpha_ci, bound, method
                    )
                    if seen is not None:
                        seen.take()
            else:
                values = self._ff_band_ends_wald(ks, end, alpha_ci, bound, ctx)
            return np.where(np.isfinite(values), values, 0.0)

        block = 1 if lr else _QUANTILE_BLOCK
        # the warnings of the likelihood-ratio band, each given once (not
        # once per count): an unconfirmed side as one warning on the
        # quantile, the p it was searched for and the counts named
        seen = _BandWarnings() if lr else None

        def search(end: str) -> npt.NDArray:
            out = []
            for p_i in p:
                if seen is not None:
                    seen.p = float(p_i)
                out.append(
                    _first_reaching(
                        lambda ks: band_ends(ks, end), start, p_i, block
                    )
                )
            return np.array(out)

        lower = np.full(len(p), np.nan)
        upper = np.full(len(p), np.nan)
        if seen is None:
            with ignoring_warnings():
                # (the Wald band's warnings are of its own counts)
                if bound in ("two-sided", "lower"):
                    lower = search("upper")
                if bound in ("two-sided", "upper"):
                    upper = search("lower")
        else:
            with collecting_warnings() as caught:
                seen.caught = caught
                if bound in ("two-sided", "lower"):
                    lower = search("upper")
                if bound in ("two-sided", "upper"):
                    upper = search("lower")
            seen.give(alpha_ci, bound, self._lr_instead())
        if bound == "two-sided":
            return np.column_stack([lower, upper])
        return lower if bound == "lower" else upper

    def _ff_band_end(
        self, k: float, end: str, alpha_ci: float, bound: str, method: str
    ) -> float:
        """The ``end`` of the band on ``F`` at one count ``k``, from
        ``cb``."""
        from surpyval._likelihood_ratio.check import bound_as_asked

        # (a warning names the side asked for on the quantile, which
        # bound_check does not take)
        with bound_as_asked(bound, instead=self._lr_instead()):
            if bound == "two-sided":
                b = self.cb(k, on="ff", alpha_ci=alpha_ci, method=method)
                return float(b[1] if end == "upper" else b[0])
            return float(
                self.cb(
                    k, on="ff", alpha_ci=alpha_ci, bound=end, method=method
                )
            )

    def _ff_band_ends_wald(
        self,
        ks: npt.NDArray,
        end: str,
        alpha_ci: float,
        bound: str,
        ctx: Any,
    ) -> npt.NDArray:
        """``_ff_band_end`` of the Wald band at all the counts ``ks`` in
        one call: ``cb(ks, on="ff")``, step for step, with the delta
        method's gradients in one reverse pass."""
        # One reverse pass for every count needs functions that take the
        # parameters point by point: true of every built-in distribution,
        # but a user's CustomDistribution (or Discretize of one) may mix
        # points, and its gradients would then be silently wrong, so it is
        # differentiated a point at a time.
        elementwise = not self._has_custom_distribution()
        with np.errstate(all="ignore"):
            if bound == "two-sided":
                # 1 - [upper, lower] on R is [lower, upper] on F
                band = 1.0 - self._cb_sf_bound(
                    ks, ctx, alpha_ci, bound, elementwise=elementwise
                )
                return band[:, 1] if end == "upper" else band[:, 0]
            # The upper end of F is the lower end of R, and vice versa
            side = "lower" if end == "upper" else "upper"
            return 1.0 - self._cb_sf_bound(
                ks, ctx, alpha_ci, side, elementwise=elementwise
            )

    def _has_custom_distribution(self) -> bool:
        """Whether the model's distribution, or the one it discretizes, is
        a user's ``CustomDistribution``."""
        from .distributions.custom_distribution import CustomDistribution

        dist = self.dist
        return isinstance(dist, CustomDistribution) or isinstance(
            getattr(dist, "dist", None), CustomDistribution
        )

    def _cb_context(self) -> Any:
        """Assemble the parameter vector and covariance used by ``cb``.

        The variance is computed over the extended parameter vector
        ``(*params, p?, f0?)`` so that the uncertainty of the LFP and
        zero-inflation parameters widens the bounds. gamma is held fixed:
        the threshold parameter is non-regular, so it carries no Wald
        variance. Models deserialized without a covariance fall back to
        treating p and f0 as fixed.
        """
        n_core = len(self.params)
        phi_hat = list(self.params)
        if self.lfp:
            phi_hat.append(self.lfp_p)
        if self.zi:
            phi_hat.append(self.f0)
        phi_hat = np.array(phi_hat)

        cov = self._covariance
        if cov is None:
            cov = np.zeros((len(phi_hat), len(phi_hat)))
            cov[:n_core, :n_core] = np.copy(self._core_covariance())

        return _CBContext(phi_hat=phi_hat, cov=cov, n_core=n_core)

    def _cb_unpack(self, phi: npt.NDArray, ctx: Any) -> Any:
        """Split an extended parameter vector into ``(core, p, f0)``."""
        core = phi[: ctx.n_core]
        i = ctx.n_core
        if self.lfp:
            p = phi[i]
            i += 1
        else:
            p = 1.0
        f0 = phi[i] if self.zi else 0.0
        return core, p, f0

    def _cb_full_sf0(self, x: Any, phi: npt.NDArray, ctx: Any) -> Any:
        """Survival function including the LFP and zero-inflation mass.

        Points below the (offset) support are clamped *before* the base sf is
        evaluated: a negative argument produces NaN (fractional powers), and
        one NaN poisons the whole autograd jacobian in the delta-method
        variance (#256).
        """
        core, p, f0 = self._cb_unpack(phi, ctx)
        s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
        xg = x - self.gamma
        below = xg < s0
        if np.any(below):
            # Evaluate the unselected branch just inside the support so it
            # stays finite (np.where evaluates both branches under autograd).
            xg = np.where(below, s0 + 1e-10, xg)
        base_sf = np.where(below, 1.0, self.dist.sf(xg, *core))
        out = 1 - p + (p - f0) * base_sf
        if self.zi:
            # No zero-inflation mass before 0, matching ``sf``.
            before = 1.0
            if self._fails_early():
                before = 1 - (p - f0) * (1 - base_sf)
            out = np.where(x < 0, before, out)
        return out

    def _cb_full_ff0(self, x: Any, phi: npt.NDArray, ctx: Any) -> Any:
        """``1 - _cb_full_sf``, from the base ``ff``, so that it is
        accurate where it is small (in the left tail, where ``1 - sf``
        is not): ``f0 + (p - f0) F``."""
        core, p, f0 = self._cb_unpack(phi, ctx)
        s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
        xg = x - self.gamma
        below = xg < s0
        if np.any(below):
            xg = np.where(below, s0 + 1e-10, xg)
        base_ff = np.where(below, 0.0, self.dist.ff(xg, *core))
        out = f0 + (p - f0) * base_ff
        if self.zi:
            before = (p - f0) * base_ff if self._fails_early() else 0.0
            out = np.where(x < 0, before, out)
        return out

    def _jacobian_key(self, func: Callable[..., Any]) -> Any:
        """What ``_parameter_jacobian`` remembers a reverse-only Jacobian
        by: the family and the function differentiated."""
        return (type(self.dist), getattr(func, "__qualname__", None))

    def _cb_delta_var(
        self,
        func: Callable[..., Any],
        ctx: Any,
        n_points: int | None = None,
    ) -> Any:
        """First-order delta-method variance: ``Var(g) = J Sigma J^T``.

        ``_parameter_jacobian`` takes one forward pass per parameter. Given
        ``n_points``, ``func`` is elementwise over that many points --
        the value at each depends on the parameters only through the
        parameters at that point -- and is passed the parameter vector
        repeated along a last axis, one copy per point: one reverse pass
        of the sum then gives every row at once, each the gradient of its
        own point (#591)."""
        if n_points is None:
            jac = _parameter_jacobian(
                func, ctx.phi_hat, self._jacobian_key(func)
            )
        else:
            copies = np.repeat(ctx.phi_hat[:, None], n_points, axis=1)
            jac = grad(lambda phi: np.sum(func(phi)))(copies).T
        var = np.einsum("ij,jk,ik->i", jac, ctx.cov, jac)
        # Rounding can leave a zero variance (a flat direction, or a point
        # outside the support) a hair below zero; only a variance
        # negative beyond it says the covariance is not positive definite.
        scale = np.einsum("ij,jk,ik->i", abs(jac), abs(ctx.cov), abs(jac))
        return np.where((var < 0) & (var >= -1e-10 * scale), 0.0, var)

    def _cb_delta_var_each(
        self, func_at: Callable[[Any], Callable[..., Any]], ctx: Any, n: int
    ) -> Any:
        """``_cb_delta_var`` of a function of ``n`` points, each point's
        variance its own: ``func_at(idx)`` is the function at the points
        ``idx``. A gradient that is not finite at one point (its function
        overflows far in a tail) is ``0 * nan`` in every other point's
        reverse pass, so it made every variance ``nan`` (#652); those
        points are differentiated again one at a time, and only the point
        that overflows keeps its ``nan``."""
        var = np.array(self._cb_delta_var(func_at(slice(None)), ctx))
        bad = ~np.isfinite(var)
        if n > 1 and bad.any():
            for i in np.flatnonzero(bad):
                var[i] = self._cb_delta_var(func_at(slice(i, i + 1)), ctx)[0]
        return var

    def _cb_sd(self, var: Any, x: Any, on: str, cov: Any = None) -> Any:
        """The delta-method standard error, ``sqrt(var)``, ``nan`` with one
        warning where there is none (#411; it used to be a silent nan):
        where the variance is negative the covariance is not positive
        definite; where it is not finite while the covariance ``cov`` is,
        the function's gradient overflowed at that ``x`` (far in a tail),
        and the message says so rather than blaming the covariance
        (#652). A missing ``x`` is ``nan`` in silence (#710)."""
        where = np.broadcast_to(np.atleast_1d(x), np.shape(var))
        bad = ~(var >= 0) & ~np.isnan(where)
        if np.any(bad):
            overflow = bad & ~np.isfinite(var)
            if cov is None or not np.all(np.isfinite(cov)):
                overflow = np.zeros_like(bad)
            singular = bad & ~overflow
            if np.any(singular):
                warn_wald_undefined(
                    f"{on} at x = {where[singular].tolist()}",
                    "its delta-method variance is negative or not finite, "
                    "so the parameter covariance is not positive definite "
                    "(the estimate is at or near a boundary of the "
                    "parameter space, or the likelihood is not regular "
                    "there)",
                )
            if np.any(overflow):
                warn_wald_undefined(
                    f"{on} at x = {where[overflow].tolist()}",
                    f"the derivatives of {on} with respect to the "
                    "parameters overflow there (that x is too far in the "
                    "distribution's tail for double precision), so it has "
                    "no delta-method variance; the bounds at the other x "
                    "are computed on their own",
                )
        return np.sqrt(np.where(bad, np.nan, var))

    def _cb_sf_bound(
        self,
        x: npt.ArrayLike,
        ctx: Any,
        alpha_ci: float,
        bound: str,
        elementwise: bool = False,
        on: str = "sf",
        to: str = "sf",
    ) -> Any:
        """Confidence bound on the survival function: a Wald bound on the
        scale on which the family is a straight line in (log) time -- its
        probability-plot scale -- mapped back to ``R``, or (``to`` = ``"ff"``
        or ``"Hf"``) straight to the failure probability or the cumulative
        hazard, ``[lower, upper]`` on it, each to full precision where it
        is small: ``1 - R`` and ``-log R`` of the bound on ``R`` lost every
        digit where ``R`` rounds to 1 (#728).

        The scale is the distribution's ``_cb_link``: ``log(-log R)`` (the
        log cumulative hazard) for the Weibull, Exponential, Rayleigh and
        Gumbel, the normal quantile of ``F`` for the Normal and LogNormal,
        and the logit for the Logistic and LogLogistic, and for every other
        family, which has no such scale. Each keeps the bound within
        ``(0, 1)``. On a family's straight-line scale the function is
        ``a s - b`` in ``s`` = (log) time, so the pointwise band is the
        envelope of the lines of the Wald ellipsoid for ``(a, b)``: it
        rises with ``s`` whenever the slope's (the shape's) own Wald
        interval excludes 0. The logit band used for every family before
        (#477) has no such property: on small samples it turned back in a
        tail for most Weibull, LogNormal and Normal fits -- a lower bound on
        ``F(10)`` of 0.00004 under one on ``F(5)`` of 0.39 -- where this one
        does only when the shape's interval reaches 0. The scales agree to
        first order, so large-sample bounds are essentially unchanged. A
        two-sided bound is ``[upper, lower]`` on ``R`` on the last axis,
        the layout the public ``cb`` method expects.

        ``elementwise`` takes the delta method's gradients at all of the
        points ``x`` (a 1-d array) in one reverse pass (see
        ``_cb_delta_var``), for a distribution whose functions take
        parameters of the shape of ``x``: the discrete ``quantile_cb``
        evaluates the band at blocks of counts.
        """

        R_hat = self._cb_full_sf(x, ctx.phi_hat, ctx)
        F_hat = self._cb_full_ff(x, ctx.phi_hat, ctx)
        # The smaller of R and F, each accurate where it is small (1 - R
        # is not): the scales below are taken from it in each tail, and so
        # is the variance (Var R = Var F), relative to it, since its square
        # can underflow and the derivative of R where R is near 1 has lost
        # the digits that F's keeps.
        left = F_hat < 0.5
        small = np.where(left, F_hat, R_hat)
        unit = np.where(small > 0, small, 1.0)

        def sf_at(idx: Any) -> Callable[..., Any]:
            xi, left_i, unit_i = (
                np.atleast_1d(a)[idx] for a in (x, left, unit)
            )

            def sf_func(phi: npt.NDArray) -> Any:
                R = self._cb_full_sf(xi, phi, ctx)
                F = self._cb_full_ff(xi, phi, ctx)
                return np.where(left_i, -F, R) / unit_i

            return sf_func

        if elementwise:
            # Each point's gradient is its own parameters' already.
            var = self._cb_delta_var(sf_at(slice(None)), ctx, np.size(x))
        else:
            var = self._cb_delta_var_each(sf_at, ctx, np.size(x))
        # Where R or F is below the normal range the bound is the edge it
        # is at (sf_link_bound), whatever its variance.
        var = np.where(small < np.finfo(float).tiny, 0.0, var)
        sd_R = unit * self._cb_sd(var, x, on, ctx.cov)
        # On the family's scale (surpyval.utils.linalg.sf_link_bound, which
        # the degradation and regression bands share). At the boundary (R =
        # 0 or 1, e.g. t <= gamma) the transform degenerates to 0/0; the
        # bound there is the boundary itself (#256).
        R_cb = sf_link_bound(
            R_hat, sd_R, alpha_ci, bound, cb_link(self.dist), F_hat, on=to
        )
        if to != "sf":
            # (+ 0.0: -log_ndtr(inf), at F = 0, is -0.0)
            return R_cb + 0.0
        # [upper, lower] on R for a two-sided bound: the layout the public
        # cb method expects (it flips it for sf).
        return R_cb[..., ::-1] if bound == "two-sided" else R_cb

    def _cb_full_Hf0(self, x: Any, phi: npt.NDArray, ctx: Any) -> Any:
        """The cumulative hazard, ``-log _cb_full_sf``: the distribution's
        own ``Hf`` for a plain model (finite far past where its survival
        underflows), plus ``-log(1 - f0)`` for a zero-inflated one; else
        (a limited failure population) from the failure probability where
        it is below 1/2 and the survival elsewhere (which it keeps at
        least ``1 - p``)."""
        if not self.lfp:
            core, _, f0 = self._cb_unpack(phi, ctx)
            s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
            xg = x - self.gamma
            below = xg < s0
            xg = np.where(below, s0 + 1e-10, xg)
            H = np.where(below, 0.0, self.dist.Hf(xg, *core))
            if not self.zi:
                return H
            # Zero inflation alone: -log(1 - f0) + H from 0 on, finite
            # where sf underflows, as ``Hf`` (#710).
            before = 0.0
            if self._fails_early():
                F = np.where(below, 0.0, self.dist.ff(xg, *core))
                before = -np.log1p(-(1 - f0) * F)
            return np.where(x < 0, before, -np.log1p(-f0) + H)
        F = self._cb_full_ff0(x, phi, ctx)
        R = self._cb_full_sf0(x, phi, ctx)
        return np.where(F < 0.5, -np.log1p(-F), -np.log(R))

    def _cb_full_sf(self, x: Any, phi: npt.NDArray, ctx: Any) -> Any:
        """The model's survival at the parameters ``phi``: with a
        hazard ratio, ``exp(-hr H0)`` (``hr`` is known: held fixed)."""
        if self.hr == 1:
            return self._cb_full_sf0(x, phi, ctx)
        return np.exp(-self.hr * self._cb_full_Hf0(x, phi, ctx))

    def _cb_full_ff(self, x: Any, phi: npt.NDArray, ctx: Any) -> Any:
        """``1 - _cb_full_sf``, accurate where it is small: with a
        hazard ratio, ``-expm1(-hr H0)``."""
        if self.hr == 1:
            return self._cb_full_ff0(x, phi, ctx)
        return -np.expm1(-self.hr * self._cb_full_Hf0(x, phi, ctx))

    def _cb_full_Hf(self, x: Any, phi: npt.NDArray, ctx: Any) -> Any:
        """The model's cumulative hazard at ``phi``, ``hr H0``."""
        if self.hr == 1:
            return self._cb_full_Hf0(x, phi, ctx)
        return self.hr * self._cb_full_Hf0(x, phi, ctx)

    def _cb_Hf_bound(
        self, t: Any, ctx: Any, alpha_ci: float, bound: str
    ) -> Any:
        """The Wald bound on the cumulative hazard, ``[lower, upper]`` for
        a two-sided bound.

        For a family whose band scale is ``log(-log R)`` (the Weibull,
        Exponential, Rayleigh and Gumbel) the band is the bound on ``log
        H`` itself, the same bound as the ``sf`` band's, computed from the
        cumulative hazard so that it stays finite, and contains the
        estimate, far past where the survival underflows (#652: it was
        ``[inf, inf]`` at ``Hf = 85302``). For the other families it is
        ``-log`` of the ``sf`` band, except where the survival has
        underflowed to 0, or the band's end does: there, too, it is the
        bound on ``log H``.
        """
        t = np.atleast_1d(t)
        H_hat = np.asarray(self._cb_full_Hf(t, ctx.phi_hat, ctx), dtype=float)
        R_hat = np.asarray(self._cb_full_sf(t, ctx.phi_hat, ctx), dtype=float)
        finite = np.isfinite(H_hat) & (H_hat > 0)
        if cb_link(self.dist) == "loglog":
            on_log_H = finite
        else:
            on_log_H = finite & (R_hat == 0)
        shape = t.shape + ((2,) if bound == "two-sided" else ())
        cb = np.full(shape, np.nan)
        rest = ~on_log_H
        if rest.any():
            cb[rest] = self._cb_sf_bound(
                t[rest], ctx, alpha_ci, bound, on="Hf", to="Hf"
            )
            # The survival band's end underflowed: Hf's is inf there.
            ends = np.reshape(cb, (len(t), -1))
            on_log_H = on_log_H | (finite & np.any(ends == np.inf, axis=1))
        if on_log_H.any():
            cb[on_log_H] = self._cb_log_Hf_bound(
                t[on_log_H], H_hat[on_log_H], ctx, alpha_ci, bound
            )
        return cb

    def _cb_log_Hf_bound(
        self, t: Any, H_hat: Any, ctx: Any, alpha_ci: float, bound: str
    ) -> Any:
        """The Wald bound on ``log H`` at the times ``t`` (where the
        cumulative hazard ``H_hat`` is finite and positive), back on the
        scale of ``H``."""

        def func_at(idx: Any) -> Callable[..., Any]:
            ti = t[idx]
            return lambda phi: np.log(self._cb_full_Hf(ti, phi, ctx))

        var = self._cb_delta_var_each(func_at, ctx, len(t))
        sd = self._cb_sd(var, t, "Hf", ctx.cov)
        alpha, signs = bound_signs(alpha_ci, bound)
        out = H_hat[:, None] * np.exp(signs * z(1 - alpha) * sd[:, None])
        return out if bound == "two-sided" else out[:, 0]

    def _cb_rate_bound(
        self, t: Any, ctx: Any, alpha_ci: float, bound: str, on: str
    ) -> Any:
        """Confidence bound on the hazard (``hf``) or density (``df``).

        Both are non-negative, so the bound is computed on the log scale to
        keep the result positive. The delta method is applied directly to the
        rate function rather than differentiating the ``Hf`` bound curve.
        The hazard is the model's own: ``df(x) / sf(x)``, or for a discrete
        distribution ``df(k) / sf(k - 1)`` (#414). Where the rate is 0 --
        below the (offset) support, or at a discrete ``k`` with no mass --
        both bounds are 0 (#413). A zero-inflated model's density and
        hazard at 0 are both the point mass ``f0``, a probability bounded on
        the logit scale from ``f0``'s variance (they were bounded by the
        continuous part's, ``[0, 0]`` for a Weibull, #728).
        """
        s0 = getattr(self.dist, "support", (-np.inf, np.inf))[0]
        xg = t - self.gamma
        below = xg < s0
        # Evaluated just inside the support there (and then replaced), so
        # a negative argument cannot put a nan in the Jacobian (#256).
        xg = np.where(below, s0 + 1e-10, xg)
        # A zero-inflated model's point mass at 0: its density there is
        # the mass f0 and its hazard f0 / sf(0-) = f0, as ``df`` and ``hf``.
        atom = (t == 0) & bool(self.zi and self.f0 != 0)

        if self.hr != 1 and self.dist.discrete:
            raise ValueError(
                f"cb(on='{on}') of a discrete model with a hazard ratio is "
                "not available: bound sf with cb(on='sf'), whose steps "
                "give the probability at each point."
            )
        func_at = self._cb_rate_functions(t, xg, below, atom, ctx, on)
        if self.hr != 1:
            func_at = self._cb_rate_scaled(func_at, t, atom, ctx, on)
        g_hat = func_at(slice(None))(ctx.phi_hat)
        return self._cb_rate_finish(
            func_at, g_hat, t, atom, ctx, (alpha_ci, bound, on)
        )

    def _cb_rate_scaled(
        self, func_at: Any, t: Any, atom: Any, ctx: Any, on: str
    ) -> Callable[..., Any]:
        """``_cb_rate_functions`` with the hazard ratio: the hazard ``hr
        h0``, the density ``hr h0 R`` and a point mass at 0 of ``1 - (1 -
        f0) ** hr``; ``func_at`` gives ``h0``."""
        hr = self.hr

        def scaled_at(idx: Any) -> Callable[..., Any]:
            ti, atom_i = (np.atleast_1d(a)[idx] for a in (t, atom))
            h0 = func_at(idx)

            def g(phi: npt.NDArray) -> Any:
                core, p, f0 = self._cb_unpack(phi, ctx)
                alive = 1.0 - self._early_share(core, p, f0)
                mass = -np.expm1(hr * np.log1p(-f0 / alive))
                if on == "df":
                    mass = mass * alive**hr
                rate = hr * h0(phi)
                if on == "df":
                    rate = rate * self._cb_full_sf(ti, phi, ctx)
                return np.where(atom_i, mass, rate)

            return g

        return scaled_at

    def _cb_rate_functions(
        self, t: Any, xg: Any, below: Any, atom: Any, ctx: Any, on: str
    ) -> Callable[..., Any]:
        """For :meth:`_cb_rate_bound`: ``func_at(idx)``, the function of
        the parameters whose value is the rate at ``t[idx]`` (with a
        hazard ratio, the hazard without it)."""
        # A continuous model's hazard is the distribution's own, accurate
        # far in the tail, where df / sf is 0 / 0 (#652). Zero inflation
        # cancels from it (from 0 on, as ``hf``); a limited failure
        # population's survival stays above 1 - p.
        own_hazard = not (self.dist.discrete or self.lfp)
        if self.hr != 1:
            on = "hf"

        def func_at(idx: Any) -> Callable[..., Any]:
            ti, xgi, below_i, atom_i = (
                np.atleast_1d(a)[idx] for a in (t, xg, below, atom)
            )

            def density(phi: npt.NDArray) -> Any:
                core, p, f0 = self._cb_unpack(phi, ctx)
                base = np.where(below_i, 0.0, self.dist.df(xgi, *core))
                at_0 = f0
                if self.dist.discrete and self._fails_early():
                    at_0 = f0 + (p - f0) * base
                return np.where(atom_i, at_0, (p - f0) * base)

            if on == "df":
                return density
            if own_hazard:

                def hazard(phi: npt.NDArray) -> Any:
                    core, p, f0 = self._cb_unpack(phi, ctx)
                    base = np.where(below_i, 0.0, self.dist.hf(xgi, *core))
                    if self._fails_early():
                        # (before 0 the mass is among the survivors)
                        rate = density(phi) / self._cb_full_sf0(ti, phi, ctx)
                        base = np.where(ti < 0, rate, base)
                    at_0 = f0 / (1.0 - self._early_share(core, p, f0))
                    return np.where(atom_i, at_0, base)

                return hazard
            # The survival that conditions the hazard: to the step before
            # for a discrete distribution, as its hf is defined, and to
            # just before 0 (1) at the point mass there.
            t_sf = ti - 1.0 if self.dist.discrete else ti

            def ratio(phi: npt.NDArray) -> Any:
                core, p, f0 = self._cb_unpack(phi, ctx)
                rate = density(phi) / self._cb_full_sf0(t_sf, phi, ctx)
                if self.dist.discrete and self._fails_early():
                    return rate
                at_0 = f0 / (1.0 - self._early_share(core, p, f0))
                return np.where(atom_i, at_0, rate)

            return ratio

        return func_at

    def _cb_rate_finish(
        self,
        func_at: Any,
        g_hat: Any,
        t: Any,
        atom: Any,
        ctx: Any,
        how: tuple,
    ) -> Any:
        """The rest of :meth:`_cb_rate_bound`, from ``func_at`` and the
        rate ``g_hat`` at the estimate; ``how`` is ``(alpha_ci, bound,
        on)``."""
        alpha_ci, bound, on = how
        var = self._cb_delta_var_each(func_at, ctx, np.size(t))
        # A rate of 0 is bounded by 0 (below), whatever its variance.
        var = np.where(g_hat == 0.0, 0.0, var)
        sd_g = self._cb_sd(var, t, on, ctx.cov)

        if bound == "two-sided":
            diff = z(alpha_ci / 2) * np.array([1.0, -1.0]).reshape(2, 1)
        elif bound == "upper":
            diff = -z(alpha_ci)
        else:
            diff = z(alpha_ci)

        # A discrete hazard and mass are probabilities, as is the point
        # mass at 0 of a zero-inflated model: the logit scale keeps their
        # bounds in [0, 1], as for sf.
        logit = np.broadcast_to(atom | bool(self.dist.discrete), np.shape(t))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if not logit.all():
                cb = g_hat * np.exp(diff * sd_g / g_hat)
            if logit.any():
                exponent = -diff * sd_g / (g_hat * (1 - g_hat))
                on_logit = g_hat / (g_hat + (1 - g_hat) * np.exp(exponent))
                on_logit = np.where(g_hat == 1.0, 1.0, on_logit)
                cb = on_logit if logit.all() else np.where(logit, on_logit, cb)
        # Neither scale has a point at a rate of 0: the bounds are 0.
        cb = np.where(np.broadcast_to(g_hat == 0.0, cb.shape), 0.0, cb)
        if bound == "two-sided":
            cb = cb.T
        return cb

    # neg_ll/aic/bic/aic_c come from InformationCriteriaMixin. The aic_c
    # correction uses the same parameter count as the aic() penalty it
    # corrects — including gamma / p / f0 when fitted (#256).
    def _ic_k(self) -> int:
        """The number of *estimated* parameters, the ``k`` of AIC and BIC.

        ``self.k`` counts every parameter of the model -- the
        distribution's, plus gamma / p / f0 when fitted -- including any the
        user fixed. A fixed parameter is known, not estimated, so it costs
        no degree of freedom: counting it penalised a Weibull with its
        shape fixed as a two-parameter model, which is not the standard
        definition and biased every comparison against fixed fits.
        """
        return self.k - len(self._user_fixed_idx())

    def _require_data(self, what: str) -> None:
        if self.data is None:
            raise ValueError(
                "{} needs the data the model was fitted to, which this model "
                "does not have (it was built from parameters, or restored "
                "from a dict saved without its data -- save it with "
                "to_dict(with_data=True) to keep them)".format(what)
            )

    def _ic_sample_size_from_data(self) -> float:
        self._require_data("This information criterion")
        # The observed failures -- exact, left- or interval-censored --
        # falling back to the units when there is none; the rule every
        # model's BIC and AIC_c share (ic_sample_size).
        c, n, t = (self.data.get(name) for name in ("c", "n", "t"))
        silent = None
        if t is not None:
            silent = says_nothing(
                self.data["x"], c, t, self.dist, self.offset, self.zi
            )
        return ic_sample_size(c, n, t=t, silent=silent)

    def get_plot_data(
        self,
        heuristic: str = "Fleming-Harrington",
        alpha_ci: float = 0.05,
        method: str = "wald",
    ) -> dict:
        """

        A method to gather plot data

        Parameters
        ----------

        heuristic : {'Blom', 'Median', 'ECDF', 'Modal', 'Midpoint', 'Mean',\
            'Weibull', 'Benard', 'Exact', 'Beard', 'Hazen', 'Gringorten',\
            'None',\
            'Tukey', 'DPW', 'Fleming-Harrington', 'Kaplan-Meier',\
            'Nelson-Aalen', 'Filliben', 'Larsen', 'Turnbull'}, optional
            The method that the plotting point on the probability plot will
            be calculated. Default is "Fleming-Harrington", as of
            :meth:`fit`; for the points a model fitted with another
            heuristic was fitted to, name that heuristic.

        alpha_ci : float, optional
            The level of significance at which the confidence bounds, if
            able, will be calculated. Defaults to 0.05.

        method : ('wald', 'lr'), str, optional
            The method of the confidence band, as for :meth:`cb`. Defaults
            to ``"wald"``; ``"lr"``, the likelihood-ratio band, is slower
            but better in small samples, and always monotone.

        Returns
        -------

        data : dict
            Returns dictionary containing the data needed to do a plot.
            ``x_`` and ``F`` are every row of the plotting positions,
            suspensions included (a suspension's row carries the ``F`` of
            the failure before it); ``failed`` is a boolean mask of the
            same length, True where the row records a failure, and
            ``x_censored`` holds the suspension times. :meth:`plot` draws
            only the rows ``failed`` selects:
            ``d["x_"][d["failed"]], d["F"][d["failed"]]``.

        Examples
        --------
        >>> from surpyval import Weibull
        >>> x = Weibull.random(100, 10, 3)
        >>> model = Weibull.fit(x)
        >>> data = model.get_plot_data()

        With suspensions, the rows to draw are the failures:

        >>> model = Weibull.fit([10, 20, 30, 40, 50, 60], [0, 0, 0, 0, 1, 1])
        >>> data = model.get_plot_data()
        >>> data["x_"][data["failed"]]
        array([10., 20., 30., 40.])
        >>> data["x_censored"]
        array([50., 60.])
        """
        check_alpha_ci(alpha_ci)
        self._require_data("get_plot_data()")
        cb_func: Callable[[Any], Any] | None
        # (a fit with no maximum has no band to draw: its bounds refuse,
        # #1862)
        if (
            self.method == "MLE"
            and self._has_core_covariance()
            and self._no_maximum() is None
        ):
            check_heuristic(heuristic)
            warn_past_tested(alpha_ci, method)

            def _cb_func(x_model: npt.NDArray) -> Any:
                # (the plot's band is drawn as the bound is, and an offset
                # model's caveat is the bound's to give, not the plot's)
                with ignoring_warnings(message=_OFFSET_WALD_START):
                    return self.cb(
                        x_model, on="ff", alpha_ci=alpha_ci, method=method
                    )

            cb_func = _cb_func
        else:
            cb_func = None

        return probability_plot_data(
            dist=self.dist,
            ff=self.ff,
            x=self.data["x"],
            c=self.data["c"],
            n=self.data["n"],
            t=self.data["t"],
            heuristic=heuristic,
            gamma=self.gamma,
            params=self.params,
            cb_func=cb_func,
            w=self.data.get("w"),
        )

    def plot(
        self,
        heuristic: str = "Fleming-Harrington",
        plot_bounds: bool = True,
        alpha_ci: float = 0.05,
        ax: Axes | None = None,
        show_censored: bool = False,
        method: str = "wald",
        color: Any = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """
        A method to do a probability plot.

        The points are the failures, at their plotting positions (the
        rows :meth:`get_plot_data` marks ``failed``). A suspension
        (right-censored unit) moves the plotting positions of the
        failures after it but has no point of its own (Abernethy's *New
        Weibull Handbook*, Weibull++); ``show_censored=True`` marks each
        suspension time with a tick on the time axis. The time axis spans
        every time, suspensions included.

        A model without data (built with ``from_params``, or restored from
        a dict saved without its data) draws its CDF alone on the same
        axes, over its 1% to 99% quantiles, with no plotting points or
        bounds -- for comparing a specification with a fit.

        Parameters
        ----------

        heuristic : {'Blom', 'Median', 'ECDF', 'Modal', 'Midpoint', 'Mean', \
            'Weibull', 'Benard', 'Exact', 'Beard', 'Hazen', 'Gringorten',\
            'None',\
            'Tukey', 'DPW', 'Fleming-Harrington', 'Kaplan-Meier',\
            'Nelson-Aalen', 'Filliben', 'Larsen', 'Turnbull'}, optional
            The method that the plotting point on the probability plot will
            be calculated. Default is "Fleming-Harrington", as of
            :meth:`fit`. To see the points that a model fitted with another
            heuristic was fitted to, name that heuristic here too.

        plot_bounds : Boolean, optional
            A Boolean value to indicate whether you want the probability
            bounds to be calculated.

        alpha_ci : float, optional
            The level of significance at which the confidence bounds, if
            able, will be calculated. Defaults to 0.05.

        ax: matplotlib.axes.Axes, optional
            The axis onto which the plot will be created. Optional, if not
            provided a new axes will be created.

        show_censored : bool, optional
            Mark the suspension (right-censored) times with ticks along
            the time axis. Defaults to False.

        method : ('wald', 'lr'), str, optional
            The method of the confidence band, as for :meth:`cb`. Defaults
            to ``"wald"``; ``"lr"``, the likelihood-ratio band, is slower
            but better in small samples, and always monotone.

        color : matplotlib color, optional
            The colour of the points, the fitted line and its bounds. By
            default the next colour of the axes' colour cycle, so that
            models plotted on the same axes differ.

        label : str, optional
            The legend label of the fitted line.

        **kwargs
            Other keyword arguments for the fitted line (a
            ``matplotlib.lines.Line2D``: ``linestyle``, ``linewidth``, ...).

        Returns
        -------

        plot : matplotlib.axes.Axes
            the axes the probability plot was drawn onto. The x label is
            "Time" unless the axes already have one; change it with
            ``ax.set_xlabel``.

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> np.random.seed(1)
        >>> x = Weibull.random(100, 10, 3)
        >>> model = Weibull.fit(x)
        >>> model.plot()
        <Axes: title={'center': 'Weibull Probability Plot'}, xlabel='Time',
        ylabel='Fraction failed'>

        Two populations on one plot, each in its own colour, with a
        legend:

        >>> import matplotlib.pyplot as plt
        >>> fig, ax = plt.subplots()
        >>> north = Weibull.fit(Weibull.random(30, 10, 3))
        >>> south = Weibull.fit(Weibull.random(30, 20, 2))
        >>> ax = north.plot(ax=ax, label="North")
        >>> ax = south.plot(ax=ax, label="South")
        >>> legend = ax.legend()
        >>> [text.get_text() for text in legend.get_texts()]
        ['North', 'South']
        >>> plt.close(fig)
        """
        check_alpha_ci(alpha_ci)
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        if not hasattr(self, "params"):
            raise ValueError("Can't plot model that failed to fit")

        if not (
            hasattr(self.dist, "mpp_y_transform")
            and hasattr(self.dist, "mpp_inv_y_transform")
        ):
            raise NotAvailable(
                f"{self.dist.name} does not support probability plotting. "
                + (
                    "It has no time axis: bound its probability with "
                    "param_cb('p')."
                    if self.dist.name in ("Bernoulli", "FixedEventProbability")
                    else "Plot sf(x) against x, beside KaplanMeier.fit of "
                    "the data where there are any."
                )
            )

        if self.data is None:
            # Built from parameters (or restored without its data): the
            # model's CDF on the same axes, with no points or bounds, to
            # compare a specification with a fit (#485).
            d = curve_plot_data(
                self.dist, self.ff, self.qf, self.gamma, self.params
            )
        else:
            heuristic = adjust_heuristic(
                self.data["c"], self.data["t"], heuristic
            )
            check_heuristic(heuristic)
            if plot_bounds:
                warn_past_tested(alpha_ci, method)
            d = self.get_plot_data(
                heuristic=heuristic, alpha_ci=alpha_ci, method=method
            )

        return draw_probability_plot(
            ax,
            d,
            lambda x: self.dist.mpp_y_transform(x, *self.params),
            lambda x: self.dist.mpp_inv_y_transform(x, *self.params),
            title=f"{self.dist.name} Probability Plot",
            plot_bounds=plot_bounds,
            show_censored=show_censored,
            color=color,
            label=label,
            xlabel=axis_label(self.unit),
            **kwargs,
        )
