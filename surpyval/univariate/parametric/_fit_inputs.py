"""The checks a parametric fit makes of its inputs, and its starts.

``FitInputsMixin``, which
:class:`~surpyval.univariate.parametric.optimised_fit.OptimisedFitMixin`
inherits, holds what ``fit`` does before it searches: refusing data and
options it cannot fit (``_validate_fit_inputs``, with the identifiability
and point-mass checks and the tests of ``_maximum_exists``), and the
initial guesses the searches start from
(``_initial_guess`` and the alternative starts).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy.typing as npt

import surpyval
import surpyval.utils.boxed_numpy as np
from surpyval.utils.aliases import canonical_name, is_own, ours_behind
from surpyval.utils.errors import NotAvailable
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fitted_anyway,
    maximum_warnings_quiet,
    no_maximum_refusal,
    quiet_maximum_warnings,
    reason_of,
    warn_as_of_ours,
    warn_local_maximum,
    warn_no_maximum,
    zeros_alone_refusal,
)
from surpyval.utils.numeric import unique_pairs
from surpyval.utils.rows_as_read import rows_as_read
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import (
    collecting_warnings,
    ignoring_warnings,
)

from ..nonparametric import plotting_positions as pp
from ..nonparametric._heuristics import canonical_heuristic
from ._maximum_exists import (
    LimitLaw,
    covered,
    failure_ranges,
    limit_to_beat,
    position_is_fixed,
    read_data,
)
from ._other_measures import data_have_one
from .fitters import direct_uniform, offset_step
from .fitters._truncated_maximum import (
    best_limit,
    best_with_spread_held,
    likelihood_at,
)
from .fitters._truncated_maximum import limit_to_beat as truncated_limit
from .fitters._truncated_maximum import (
    own_end_proves_none,
    truncated_rows,
    windows_decide,
    windows_prove_none,
)
from .fitters.concave import family_of
from .fitters.no_ceiling import offset_has_no_ceiling
from .fitters.offset_formula import a_peak_is_in_sight
from .fitters.offset_verdict import no_peak_refusal, offset_verdict
from .fitters.ordinary_peak import is_ordinary_peak
from .fitters.share_proof import split_zeros, zero_share, zeros_alone
from .fitters.windowed_gompertz import (
    gompertz_has_maximum,
    level_with_a_limit,
    on_its_way,
)
from .parametric import Parametric

# The families whose likelihood grows without bound as they concentrate
# on one point (a location or scale with a free shape; see
# ``ParametricFitter._point_mass_region``), and those that do so only
# with an offset: a scale family whose offset runs up to the point.
POINT_MASS_FAMILIES = frozenset(
    {
        "Weibull",
        "Gamma",
        "LogNormal",
        "LogLogistic",
        "ExpoWeibull",
        "GeneralizedF",
        "GeneralizedGamma",
        "Normal",
        "Gumbel",
        "GumbelLEV",
        "Logistic",
        "Beta",
        "Beta4",
        "BirnbaumSaunders",
        "Uniform",
    }
)


_OFFSET_POINT_MASS_FAMILIES = frozenset({"Exponential", "Rayleigh"})

# The families not refused by the point-mass check that move their mass
# later (or earlier) without limit through a parameter in which they are
# ordered by likelihood ratio: a scale (Exponential, Rayleigh, the
# DiscreteWeibull's q) or the Poisson, Geometric and NegativeBinomial
# success parameter. On data that bound no failure from above (or below)
# their likelihood has no finite maximum (``_warn_if_one_sided``).
_ONE_SIDED_FAMILIES = frozenset(
    {
        "Exponential",
        "Rayleigh",
        "Poisson",
        "Geometric",
        "NegativeBinomial",
        "DiscreteWeibull",
    }
)


def _offset_start(x: npt.ArrayLike) -> float:
    """Starting offset: just below the smallest value, by a step on the
    data's own scale.

    The step is the mean spacing of the sorted finite values (see
    ``offset_step``), which scales with the data. A step of one *unit*
    (``min(x) - 1``) would make the start depend on the units the data
    were recorded in: at a scale of 1e-3 it sits a thousand spreads below
    the data, where the likelihood is flat in the offset and the search
    never moves it, and at 1e5 a hair below the smallest value.

    The other parameters are seeded from the data shifted by this same
    value (``FitInputsMixin._offset_seed``): shape and scale seeds taken
    against a different shift describe a different distribution from the
    one the search starts at. The Weibull's were its probability plot's,
    fitted with the plot's own offset, and kept when the offset was
    replaced by this one: a start with a scale of 1.7e5 and a shape of
    8.5e4 for data between 22 and 31, a negative log-likelihood of 1.3e7,
    from which the search stopped at once on a point it then reported as
    "no finite maximum" (4.8e6, #622).
    """
    finite = np.asarray(x, dtype=float).ravel()
    return float(np.min(finite[np.isfinite(finite)])) - offset_step(x)


#: How many times the largest age half a range is whose far end is taken for
#: no end, where a search is to start
_NO_END = 1e4


def ranges_to_start_from(
    x: npt.NDArray, c: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """Rows of ranges ``x`` (two columns) for a search to start from: one
    whose end is far beyond all the ages, as 1e15 written for "no end", is a
    unit still running at its near end, or found failed by it. (Its midpoint
    is an age of 5e14, and the search never came back from there.)

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric._fit_inputs import (
    ...     ranges_to_start_from,
    ... )
    >>> x = np.array([[0.0, 2.0], [2.0, 1e15], [3.0, 5.0]])
    >>> at, flags = ranges_to_start_from(x, np.array([2, 2, 2]))
    >>> at.tolist(), flags.tolist()
    ([[0.0, 2.0], [2.0, 2.0], [3.0, 5.0]], [2, 1, 2])
    """
    low, high = np.asarray(x, dtype=float).T
    both = (c == 2) & np.isfinite(low) & np.isfinite(high)
    if not np.any(both):
        return x, c
    near = np.where(np.abs(low) <= np.abs(high), low, high)
    # (halves of the width, as from -1e308 to 1e308 there is no number)
    wide = np.where(both, high / 2.0 - low / 2.0, 0.0)
    ages = np.abs(near[np.isfinite(near)])
    size = float(np.max(ages)) or 2.0 * float(np.min(wide[both]))
    far = wide > _NO_END * size
    if not np.any(far):
        return x, c
    at = np.where(far, near, low), np.where(far, near, high)
    c = np.where(far, np.where(near == low, 1, -1), c)
    return np.column_stack(at), c


def imputed_data(
    x: npt.NDArray, c: npt.NDArray, n: npt.NDArray
) -> SurpyvalData:
    """Wrap ``_initial_guess``'s working copy as a ``SurpyvalData``.

    ``group_and_sort=False`` because this is not user input. The rows
    have already been validated once, and merging duplicates or
    reordering them would change what the initialisers see for no gain.

    The truncation bounds are deliberately left at their defaults rather
    than carried over from the data being seeded. The imputation moves
    interval- and left-censored points to a midpoint, which can put an
    observation at or before its own left-truncation time -- a
    contradiction ``xcnt_handler`` rejects outright (#260). Seeding is
    not inference, so the untruncated copy is the right one: it is what
    every initialiser has always been given, since no caller ever passed
    ``t`` down.
    """
    return SurpyvalData(x=x, c=c, n=n, group_and_sort=False)


def _rows_as_read(
    surv_data: SurpyvalData,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Each row's lower and upper bounds and censoring code as the
    likelihood reads it.

    A right censored row with a finite right truncation ``tr`` is the
    interval ``[x, tr]``, and a left censored row with a finite left
    truncation ``tl`` the interval ``[tl, x]`` (#310; the masks of
    ``SurpyvalData._split_to_observation_types``), so such rows are
    returned with code 2 and those bounds. Every other row is returned as
    given, an exact or censored value ``x`` as ``(x, x)``. The checks that
    decide whether the data leave a fit read the data this way, as the
    likelihood does (#559).
    """
    return rows_as_read(surv_data.x, surv_data.c, surv_data.t)


def _row_sets(
    surv_data: SurpyvalData,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """The lower and upper ends of each row's set of failure times, and
    its censoring code as the likelihood reads it (``_rows_as_read``).

    An exact value is ``{x}``, a right censored one ``(x, inf)``, a left
    censored one ``(-inf, x]`` and an interval ``(xl, xr]``; a set that
    reaches an edge of its truncation window extends beyond it (see
    ``FitInputsMixin._point_mass_region``).
    """
    xl, xr, c = _rows_as_read(surv_data)
    tl = np.asarray(surv_data.tl, dtype=float)
    tr = np.asarray(surv_data.tr, dtype=float)
    lower = np.where(c == -1, -np.inf, xl)
    upper = np.where(c == 1, np.inf, np.where(c == 0, xl, xr))
    # Sets that reach an edge of their window extend beyond it
    lower = np.where((c != 0) & (lower == tl), -np.inf, lower)
    upper = np.where(upper == tr, np.inf, upper)
    return lower, upper, c


def best_step(surv_data: SurpyvalData) -> float:
    """The highest log-likelihood that a fit with a limited share tends to as
    its law gathers at one age: a share ``w`` fails there, the others never.
    No failure is at a known age here.

    By an age the share failed is 0, or ``w`` from the step on, and 1 is
    reached at infinity only. So each row's chance is ``w``, ``1 - w``, 1 or 0,
    the same for every step between two of the ages in the data, and the best
    ``w`` is the share of the rows of the first two kinds that failed. A
    window that ends before the step, or that starts after it and ends, holds
    next to nothing of the law, and that at its end next to the step: a row
    that reaches this end is certain. Where rows meet at the age itself the law
    can be split there (:func:`_split_step`).

    (Not counted: a share that tends to 1 as the law gathers, so that those
    that never fail are weighed against the law's tail beyond a late entry.
    The value is then too low.)"""
    xl, xr, c = _rows_as_read(surv_data)
    tl = np.asarray(surv_data.tl, dtype=float)
    tr = np.asarray(surv_data.tr, dtype=float)
    n = np.asarray(surv_data._likelihood_counts(), dtype=float)
    low = np.maximum(np.where(c == -1, -np.inf, xl), tl)
    high = np.minimum(np.where(c == 1, np.inf, xr), tr)
    ages = np.unique(np.concatenate([low, high, tl, tr]))
    best = -np.inf
    for age in ages[ages > -np.inf]:
        # (0 before the step, 1 from it on, 2 at infinity)
        by_low, by_high, by_tl, by_tr = (
            (v >= age) * 1 + np.isposinf(v) for v in (low, high, tl, tr)
        )
        after = (by_tl == 1) & (by_tr == 1) & (low == tl)
        before = (by_tr == 0) & (high == tr)
        if np.any((by_low == by_high) & ~(after | before)):
            continue
        whole = (by_tl == 0) & (by_tr == 2)
        fails = float(np.sum(n[whole & (by_low == 0) & (by_high == 1)]))
        runs = float(np.sum(n[whole & (by_low == 1)]))
        kinds = [v for v in (fails, runs) if v > 0]
        best = max(best, sum(v * np.log(v / (fails + runs)) for v in kinds))
    ends = np.array([low, high, tl, tr])
    for age in ages[np.isfinite(ages)]:
        # (a row alone at the age is best served by all or nothing there)
        if np.sum(np.any(ends == age, axis=0)) > 1:
            best = max(best, _split_step(ends, n, age))
    return float(best)


def _split_step(ends: npt.NDArray, n: npt.NDArray, age: float) -> float:
    """The highest log-likelihood of the laws of :func:`best_step` that gather
    at ``age`` with a part of the share just before it and the rest just after
    it, as they can where their place tends to it as fast as their spread to
    0.

    A unit fails before, after, or never. A row, and its window, holds one of
    the three, two that follow each other, all, or none. ``ends`` are the
    lower and upper ends of the rows, and of their windows. (Without
    windows ``_edge_laws.one_step`` has it in closed form.)"""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    # (how many of the three are over by each end)
    over = (ends >= age) * 1 + (ends > age) + np.isposinf(ends)
    low, high, first, last = over
    none = low == high
    # (a window without any of them, and a row that reaches its nearer end)
    sure = (first == last) & np.where(
        last == 0, ends[1] == ends[3], ends[0] == ends[2]
    )
    if np.any(none & ~sure):
        return -np.inf
    if np.all(none):
        return 0.0
    kinds, of = np.unique(over[:, ~none], axis=1, return_inverse=True)
    weight = np.bincount(np.ravel(of), n[~none], kinds.shape[1])
    three = np.arange(3)[:, None]
    held = (three >= kinds[0]) & (three < kinds[1])
    seen = (three >= kinds[2]) & (three < kinds[3])

    def fall(odds: npt.NDArray) -> tuple[float, npt.NDArray]:
        logs = np.array([*odds, 0.0])[:, None]
        value, slope = 0.0, np.zeros(3)
        for cells, sign in ((held, -1.0), (seen, 1.0)):
            among = np.where(cells, logs, -np.inf)
            total = logsumexp(among, axis=0)
            value += sign * float(weight @ total)
            slope += sign * (np.exp(among - total) @ weight)
        return value, slope[:2]

    starts = [(0.0, 0.0), (3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0)]
    ask: dict = dict(jac=True, method="L-BFGS-B", bounds=[(-60, 60)] * 2)
    ask["options"] = {"ftol": 1e-15, "gtol": 1e-10}
    found = [minimize(fall, start, **ask).fun for start in starts]
    return -float(min(found))


def too_few_distinct(
    surv_data: SurpyvalData, n_free: int, plain: bool = True
) -> int | None:
    """How many distinct failures the rows locate, where that is fewer
    than ``n_free``, else ``None``. What locates a failure is an exact
    value, a left censored one or an interval; data with none, which are
    refused for that, give ``None``.

    Left and right censored rows only (current-status data, such as
    go/no-go responses to a stress) are enough for two parameters where a
    unit right censored above one left censored disagrees with every
    single failure time: the spread is then bounded away from 0, with
    one distinct left censored value too. That holds for a ``plain`` fit,
    one with no offset, limited failure population or zero inflation."""
    # A right censored row with a finite ``tr`` is an interval, and
    # locates a failure as one (#559)
    lo, hi, c = _rows_as_read(surv_data)
    informative = c != 1
    if not informative.any():
        return None
    distinct = unique_pairs(lo[informative], hi[informative])[0].size
    if distinct >= n_free or (
        n_free == 2
        and plain
        and (c[informative] == -1).all()
        and (c == 1).any()
        and lo[c == 1].max() > lo[c == -1].min()
    ):
        return None
    return int(distinct)


PARA_METHODS = ["MPP", "MLE", "MPS", "MSE", "MOM"]


def normalise_how(how: Any) -> Any:
    """``how`` in upper case when it names an estimation method: it is
    typed by hand, and ``how="mle"`` raised (#485). Anything else is
    returned as it is, for the caller's own check to refuse."""
    if isinstance(how, str) and how.upper() in PARA_METHODS:
        return how.upper()
    return how


class OutsideSupportError(ValueError):
    """Data outside a distribution's support, so the distribution cannot
    describe it at all. A ``ValueError``; its own class lets
    ``fit_best`` pass over such a candidate quietly."""


def _check_mps_data(surv_data: SurpyvalData) -> None:
    """The data maximum product of spacings (MPS) can take."""
    if (surv_data.c == 2).any():
        # neg_mean_D has no interval-censored term; without this
        # guard 2-D input dies deep in np.hstack with a cryptic
        # dimensions error (#268).
        raise ValueError(
            "MPS does not support interval-censored observations; "
            "use MLE (or MPP with the Turnbull heuristic) for "
            "interval data."
        )

    if (surv_data.tl[0] != surv_data.tl).any():
        raise ValueError(
            "Left truncated value can only be single number when using MPS: "
            "one tl for every row. Use how='MLE', which takes one per row."
        )

    if (surv_data.tr[0] != surv_data.tr).any():
        raise ValueError(
            "Right truncated value can only be single number when using "
            "MPS: one tr for every row. Use how='MLE', which takes one per "
            "row."
        )


def _why_ours_has_none(
    ours: Any,
    surv_data: SurpyvalData,
    offset: bool,
    lfp: bool,
    zi: bool,
    fixed: dict[str, float] | None,
    hr: float,
) -> str | None:
    """Why ``ours``, a distribution of SurPyval's, has no maximum on the
    data, in the words of its refusal; ``None`` where it does not refuse
    them."""
    try:
        ours._validate_fit_inputs(
            surv_data,
            "MLE",
            offset,
            lfp,
            zi,
            fixed,
            "Nelson-Aalen",
            "Fleming-Harrington",
            hr,
        )
    except NoFiniteMaximumError as refusal:
        return reason_of(str(refusal))
    except ValueError:
        pass
    return None


def _what_ours_says(
    ours: Any,
    surv_data: SurpyvalData,
    results: dict,
    offset: bool,
    lfp: bool,
    zi: bool,
    fixed: dict[str, float] | None,
    hr: float,
) -> str:
    """What else ``ours``, a distribution of SurPyval's, would say of a
    maximum that is not found, of the fit in ``results``; ``""`` for nothing.
    It is fitted only with a limited share seen through windows, whose limits
    nothing but its own search knows."""
    with collecting_warnings() as caught:
        if not fixed:
            asked = {**results, "hr": hr, "offset": offset, "fixed": {}}
            if not ours._warn_if_at_limit(surv_data, asked, zi, lfp):
                if not ours._warn_if_abutting(
                    surv_data, asked, offset, zi, lfp
                ) and not (offset or zi or lfp):
                    ours._warn_if_below_a_limit(surv_data, asked)
        if lfp and not caught and np.any(np.isfinite(surv_data.t)):
            try:
                ours._fit_from_surpyval_data(
                    surv_data,
                    how="MLE",
                    offset=offset,
                    lfp=lfp,
                    zi=zi,
                    fixed=fixed,
                    hr=hr,
                )
            except (ValueError, ArithmeticError):
                pass
    said = [str(w.message) for w in caught]
    for text in said:
        if text.startswith("No finite maximum"):
            return reason_of(text)
        # (a peak that a limit is above, where the share is of one age)
        if text.startswith("A local maximum: "):
            return reason_of(text.partition(": ")[2])
    return ""


class FitInputsMixin:
    """The input checks and initial guesses of
    :class:`~surpyval.univariate.parametric.optimised_fit.OptimisedFitMixin`,
    which inherits this mixin."""

    if TYPE_CHECKING:
        # Supplied by ParametricFitter, which every user of this mixin
        # also inherits. Declared rather than defined so the methods
        # below type check without the mixin pretending to own them.
        name: str
        k: int
        parameter_names: list[str]
        support: tuple[int | float, int | float]
        discrete: bool
        supports_mpp: bool

        def _fit_from_surpyval_data(
            self, surv_data: SurpyvalData, how: str = "MLE"
        ) -> Parametric: ...

        def _parameter_initialiser(
            self, data: SurpyvalData, offset: bool = False
        ) -> npt.NDArray: ...

    #: The end of the range of a family's one parameter at which it still has
    #: a law of its own, under which every unit has the first possible value;
    #: ``None`` for a family with no such law (an Exponential's units never
    #: fail as its rate falls to 0).
    _law_at_end: float | None = None

    def _mle_at_an_end(self, data: SurpyvalData) -> npt.NDArray | None:
        """The parameter at that end, where every row allows the first
        possible value; else ``None``. The data are then certain, and under
        any other value they are not, so it is the maximum, and the only one:
        no law of any kind gives data more than a probability of 1."""
        if self._law_at_end is None:
            return None
        if np.any(np.isfinite(data.tr)) or np.any(data.tl > self.support[0]):
            return None
        rows = failure_ranges(self, data)
        if not rows.start.size or np.any(np.isfinite(rows.start)):
            return None
        return np.array([self._law_at_end])

    #: The fits that a count of the failures refuses only after a search that
    #: ran to no peak (:meth:`_refuse_few_without_a_peak`): ``"all"``, or
    #: those with ``"zi"``, as of every discrete family
    _counted_after: str = ""

    def _refuse_few_without_a_peak(
        self, surv_data: SurpyvalData, how: str, maximum: str, options: tuple
    ) -> None:
        """Refuse data with too few failures of which nothing was known
        before the fit, and whose search ran to no peak: such a fit has no
        meaning, and says no more than the count."""
        after = self._counted_after or ("zi" if self.discrete else "")
        asked = after == "all" or (after == "zi" and options[2])
        if asked and how == "MLE" and maximum == "no finite maximum":
            self._check_identifiable(surv_data, *options)

    def _check_identifiable(
        self,
        surv_data: SurpyvalData,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
        how: str = "MLE",
    ) -> Any:
        """
        Reject data with too few distinct failures for the free
        parameters, for the methods and models whose data are not read
        for a maximum (``_refuse_without_maximum``).

        A right censored observation says only "later than this", so it
        constrains a fitted curve without locating a point on it. What
        locates a point is an exact observation, a left censored one, or
        an interval. With fewer *distinct* such values than free
        parameters there may be no best fit, and the reported answer is
        then wherever the optimiser happened to stop. The count does not
        decide it: a likelihood can have a maximum with one distinct
        failure, and none with two.

        The count is of *free* parameters, not of the distribution's
        parameters, so fixing one buys back a degree of freedom: a
        Weibull fit to a single observation with ``beta`` fixed is well
        posed and recovers ``alpha = (sum x^beta / n) ** (1 / beta)``.
        That is why this cannot be a per-distribution constant.

        Data that are proven to have a best answer by the measure of
        ``how="MPS"`` or ``"MSE"`` are fitted whatever the count says
        (``_other_measures.data_have_one``): failures at 1 and 1 and a unit
        still running at 2 have one best Weibull by spacings.
        """
        n_free = (
            self.k
            + int(bool(offset))
            + int(bool(lfp))
            + int(bool(zi))
            - len(fixed or {})
        )
        if n_free <= 0:
            return

        distinct = too_few_distinct(
            surv_data, n_free, plain=not (offset or lfp or zi)
        )
        if distinct is not None and not (
            how in ("MPS", "MSE")
            and not (lfp or zi)
            and data_have_one(self, surv_data, how, offset, fixed)
        ):
            raise NoFiniteMaximumError(self._too_few(n_free, distinct))

    def _too_few(self, n_free: int, distinct: int | None) -> str:
        """Why the count of :meth:`_check_identifiable` refuses data."""
        return (
            f"{self.name} has {n_free} free parameter(s) but the data "
            f"contains only {distinct} distinct non-right-censored "
            f"value(s), too few to pin that many parameters down. "
            f"Provide more distinct observations, fix a parameter "
            f"with `fixed=`, or choose a distribution with fewer "
            f"parameters."
        )

    def _leaves_a_peak(self, surv_data: SurpyvalData, hr: float) -> bool:
        """Whether the likelihood with an offset is proven to have a peak
        before the first failure (``fitters.offset_verdict``). Data proven to
        leave none are refused. Asked of a Gamma, for which a peak is as a
        rule seen in some milliseconds, and else only of data with fewer
        distinct failures than parameters: the proof takes longer than most
        fits, and data that leave no peak are told after the search
        (``optimised_fit``)."""
        if family_of(self) != "Gamma_" and (
            too_few_distinct(surv_data, self.k + 1, plain=False) is None
        ):
            return False
        if not offset_has_no_ceiling(self, surv_data, None, False):
            return False
        if hr == 1 and a_peak_is_in_sight(self, surv_data):
            return True
        known = offset_verdict(self, surv_data, hr)
        if known is None:
            return False
        if known.peaks:
            return True
        if not (maximum_warnings_quiet() or fitted_anyway()):
            raise NoFiniteMaximumError(
                no_peak_refusal(self, surv_data, known.rises)
            )
        return False

    def _refuse_too_few_without_peak(
        self, surv_data: SurpyvalData, results: dict, plain: bool, maximum: str
    ) -> None:
        """Refuse a plain Gompertz on truncated data where its search did not
        end at a peak, and either no Gompertz is the best on them, proven
        (``gompertz_has_maximum``), or nothing is proven and the distinct
        failures are too few. (The count alone is no proof: with one distinct
        failure some have a maximum, so the search is made first. Without a
        peak what it reached is no estimate. A peak is kept, and told as a
        local maximum where it is below a limit.)"""
        if not plain or canonical_name(self) != "Gompertz":
            return
        if not is_own(self) or truncated_rows(self, surv_data) is None:
            return
        known, why = gompertz_has_maximum(surv_data)
        # (a law that explains every row has a likelihood of 1: a fit as high
        # as that is on its way there, not at a peak; and so is one from which
        # the likelihood only rises to it)
        there = known is False and (
            results["_neg_ll"] <= 1e-6
            or on_its_way(self, surv_data, results["params"])
        )
        few = known is None and too_few_distinct(surv_data, self.k) is not None
        ran_off = maximum in ("no finite maximum", "unverified") or (
            few
            and results.get("hr", 1.0) == 1
            and level_with_a_limit(
                self, surv_data, results["params"], results["_neg_ll"]
            )
        )
        if known is True or not (ran_off or there):
            return
        wanted = maximum_warnings_quiet() or fitted_anyway()
        if known is False and results.get("hr", 1.0) == 1 and not wanted:
            raise NoFiniteMaximumError(
                no_maximum_refusal(
                    self.name,
                    why,
                    "Provide a unit without a tr that failed at a known time, "
                    "or between two known ones",
                )
            )
        if ran_off:
            self._check_identifiable(surv_data, False, False, False, None)

    def _refuse_without_maximum(
        self,
        surv_data: SurpyvalData,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
        hr: float,
    ) -> None:
        """Refuse, before any search, data that are proven to leave the
        likelihood without a maximum, for the families and options whose
        data can be read for one (``_maximum_exists.read_data``, which has
        the tests and their proofs, or ``fitters._truncated_maximum`` for a
        plain fit to truncated data). A fit whose caller reads its
        ``maximum`` (a bootstrap's refit), or asks for one all the same
        (``fit_anyway``), is made where it runs to a simpler law, and is
        held to it afterwards (``_warn_if_limit_not_beaten``)."""
        answer = read_data(self, surv_data, offset, lfp, zi, fixed, hr)
        if answer is None and not (offset or lfp or zi or fixed):
            answer = windows_prove_none(self, surv_data, hr)
        if answer is None or answer.refusal is None or answer.peak_stays:
            return
        wanted = maximum_warnings_quiet() or fitted_anyway()
        if answer.limit is None or not wanted:
            raise NoFiniteMaximumError(answer.refusal)

    def _refuse_unless_at_a_peak(
        self, surv_data: SurpyvalData, results: dict, maximum: str, plain: bool
    ) -> LimitLaw | None:
        """After the search of a ``plain`` maximum-likelihood fit: refuse data
        proven to have no maximum where it did not end at an ordinary peak
        (``Answer.peak_stays``); where it did, the law that is above it. So
        too data of few distinct failures of which nothing is proven
        (``Answer.few``), but by the count, which claims nothing."""
        answer = read_data(self, surv_data) if plain else None
        if answer is None or not (answer.peak_stays or answer.few):
            return None
        ran_off = ("_runaway", "_falling_to_0", "_placed")
        # (a fit as high as the law is next to it, not at a peak below it)
        at_the_law = (
            answer.limit is not None
            and abs(answer.limit.log_likelihood + results["_neg_ll"]) <= 1e-6
        )
        at_a_peak = (
            maximum in PASSED_CHECKS
            and not at_the_law
            and not any(results.get(name) for name in ran_off)
        )
        if answer.few:
            if not at_a_peak:
                distinct = too_few_distinct(surv_data, self.k)
                raise NoFiniteMaximumError(self._too_few(self.k, distinct))
            assert answer.limit is not None
            beaten = answer.limit.beaten_by(-float(results["_neg_ll"]))
            return None if beaten else answer.limit
        wanted = maximum_warnings_quiet() or fitted_anyway()
        if not (at_a_peak or wanted):
            raise NoFiniteMaximumError(str(answer.refusal))
        return answer.limit

    def _warn_of_a_proven_limit(self, limit: LimitLaw | None) -> bool:
        """Warn, and return ``True``, where the fit is proven to be below
        ``limit`` (:meth:`_refuse_unless_at_a_peak`) and its family's own
        comparison saw no difference."""
        if limit is None:
            return False
        warn_local_maximum(
            f"no {self.name} is the most likely on this data: the likelihood "
            f"is higher towards {limit.what}",
            "The standard errors and the bounds describe the likelihood "
            "around the reported parameters only",
            limit.advice,
        )
        return True

    def _limit_above(
        self, surv_data: SurpyvalData, results: dict, told: dict
    ) -> tuple[Any, bool]:
        """What the rows say of a fit with a limited share that ended below a
        law the family can run to (``Answer.peak_stays``), and whether it is
        at an ordinary peak; ``None`` where no such law is above it. ``told``
        has the fit's options."""
        options = (told["offset"], told["lfp"], told["zi"], None, told["hr"])
        answer = read_data(self, surv_data, *options) if told["lfp"] else None
        if answer is None or not answer.peak_stays or answer.limit is None:
            return None, False
        reached = -float(results["_neg_ll"])
        if answer.refusal is None and answer.limit.beaten_by(reached):
            return None, False
        below = answer.limit.log_likelihood - reached
        ran_off = ("_runaway", "_falling_to_0", "_placed")
        # (a fit as high as the law is next to it, not at a peak below it)
        at_a_peak = (
            below > 1e-6
            and bool(results.get("_verified"))
            and not any(results.get(name) for name in ran_off)
            and is_ordinary_peak(
                self,
                surv_data,
                results["params"],
                float(results.get("f0", 0.0)),
                float(results["lfp_p"]),
                below,
            )
        )
        return answer, at_a_peak

    def _refuse_share_without_a_peak(
        self, surv_data: SurpyvalData, results: dict, told: dict
    ) -> LimitLaw | None:
        """After the search of a maximum-likelihood fit: the law above it,
        where it ended at an ordinary peak, which is kept as a local maximum
        (:meth:`_limit_above`). Where it did not, data proven to have no
        maximum are refused. (And so is one below a step where nothing else
        reads the data: :meth:`_refuse_below_a_step`.)"""
        self._refuse_below_a_step(surv_data, results, told)
        answer, at_a_peak = self._limit_above(surv_data, results, told)
        if answer is None or at_a_peak:
            return None if answer is None else answer.limit
        wanted = maximum_warnings_quiet() or fitted_anyway()
        if answer.refusal is not None and not wanted:
            raise NoFiniteMaximumError(answer.refusal)
        return None

    def _warn_of_a_limit_above(
        self, limit: LimitLaw | None, results: dict
    ) -> bool:
        """Warn, and return ``True``, where the fit is at a peak that
        ``limit`` is above (:meth:`_refuse_share_without_a_peak`)."""
        if limit is None:
            return False
        warn_local_maximum(
            f"the {self.name} likelihood is higher in the limit where the "
            f"distribution tends to {limit.what} (log-likelihood "
            f"{limit.log_likelihood:.7g} against "
            f"{-float(results['_neg_ll']):.7g}), which no {self.name} reaches",
            "The standard errors and the bounds describe the likelihood "
            "around the reported parameters only",
            limit.advice or "compare the fit with another distribution's",
        )
        return True

    def _warn_if_below_a_step(
        self, surv_data: SurpyvalData, results: dict, told: dict
    ) -> bool:
        """Warn, and return ``True``, where a fit with a limited share, of
        units only found failed or still running, is below a share that fails
        at one age (:func:`best_step`)."""
        c = np.asarray(surv_data.c)
        if not told["lfp"] or told["zi"] or told["offset"] or np.any(c == 0):
            return False
        gathers = POINT_MASS_FAMILIES | {"InverseGaussian", "Gompertz"}
        if canonical_name(self) not in gathers or not is_own(self):
            return False
        at = -float(results["_neg_ll"])
        step = best_step(surv_data) if np.any(c == 1) else -np.inf
        if not step > at + 1e-6:
            return False
        what = "one under which a share of the units fails at one age"
        return self._warn_of_a_limit_above(LimitLaw(step, what), results)

    def _warn_of_a_run_off_above(
        self, ran_off: "tuple[float, list[str]] | None", results: dict
    ) -> bool:
        """Warn, and return ``True``, where the fit is at a peak below what a
        search reached on which parameters ran off (``ran_off``: that
        log-likelihood, and their names)."""
        at = -float(results["_neg_ll"])
        if ran_off is None or not ran_off[0] > at + 1e-6:
            return False
        warn_local_maximum(
            f"the {self.name} likelihood is higher where "
            f"{' and '.join(ran_off[1])} "
            f"run{'s' if len(ran_off[1]) == 1 else ''} off (log-likelihood "
            f"{ran_off[0]:.7g} against {at:.7g}), with no maximum found there",
            "The standard errors and the bounds describe the likelihood "
            "around the reported parameters only",
            "compare the fit with another distribution's",
        )
        return True

    def _warn_if_limit_not_beaten(
        self, surv_data: SurpyvalData, results: dict, zi: bool, lfp: bool
    ) -> bool:
        """Warn, and return ``True``, when the data do not prove that
        there is a maximum and the fit is no better than the simpler law
        it could run to (``_maximum_exists.limit_to_beat``): a law that
        no member of the family reaches, so the fit is not the maximum,
        though a search can stop next to it, or at a lower peak, and
        verify that. A Beta fitted to a unit found failed by 0.2 and
        others working at 0.1 and 0.4 came back so."""
        held = results.get("offset") or {"f0", "lfp_p"} & set(
            results.get("fixed") or {}
        )
        if zi and not held and zeros_alone(surv_data):
            # (a refit whose caller reads its ``maximum``: the user's own
            # fit was refused)
            warn_no_maximum(
                "every unit but the zeros entered late, so nothing in the "
                "data speaks against a share f0 of 1",
                "The reported f0 is where the search stopped",
                "give the share with `fixed={'f0': ...}`",
            )
            return True
        limit = limit_to_beat(
            self,
            surv_data,
            bool(results.get("offset")),
            lfp,
            zi,
            hr=float(results.get("hr", 1.0)),
        )
        ll = -float(results.get("_neg_ll", np.nan))
        if limit is None or not np.isfinite(ll) or limit.beaten_by(ll):
            return False
        # (before anything is said of a fit that is not returned)
        plain = not (held or zi or lfp or results.get("fixed"))
        self._refuse_too_few_without_peak(
            surv_data, results, plain, "no finite maximum"
        )
        warn_no_maximum(
            f"the {self.name} likelihood is no higher anywhere the search "
            f"went (log-likelihood {ll:.7g}) than in the limit where the "
            f"distribution tends to {limit.what} (log-likelihood "
            f"{limit.log_likelihood:.7g}), which no {self.name} reaches",
            f"The reported {self._reached(results)}{limit.reported}",
            limit.advice,
        )
        return True

    def _reached(self, results: dict) -> str:
        """The parameters a search stopped at, in words."""
        params = np.atleast_1d(np.asarray(results.get("params", [])))
        return ", ".join(
            f"{name} = {value:.4g}"
            for name, value in zip(self.parameter_names, params)
        )

    def _check_has_maximum(
        self,
        surv_data: SurpyvalData,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
    ) -> None:
        """Refuse data whose likelihood has no maximum because one failure
        time explains every row (see ``_point_mass_region``)."""
        if fixed or zi:
            return
        region = self._point_mass_region(surv_data, offset, lfp)
        if region is not None and canonical_name(self) == "Uniform":
            x = np.asarray(surv_data.x, dtype=float)
            if x.ndim == 1 and np.min(x) < np.max(x):
                # (no time explains these: the first is at its own limit)
                raise NoFiniteMaximumError(
                    "The Uniform likelihood has no maximum on this data: the "
                    f"first failure ({np.min(x):g}) is at the end of its own "
                    "window (x equal to its tr), and its density there grows "
                    "without end as the lower end of the distribution comes "
                    "up to it. Check that tr, or leave the row out."
                )
        if region is not None:
            raise NoFiniteMaximumError(self._one_time_words(region))
        # (a step whose every row is certain cannot be beaten)
        region = self._share_at_one_time(surv_data, offset, lfp)
        if region is not None and best_step(surv_data) >= -1e-9:
            raise NoFiniteMaximumError(self._one_time_words(region))

    def _one_time_words(self, region: str) -> str:
        return (
            f"The {self.name} likelihood has no maximum on this data: "
            f"a single failure time {region} is consistent with every "
            f"observation, so a distribution ever more concentrated "
            f"there explains the data ever better, and the fit would "
            f"run off to a degenerate spike. Provide observations "
            f"that disagree about when the failures happened, or fix "
            f"a parameter with `fixed=`."
        )

    def _share_at_one_time(
        self, surv_data: SurpyvalData, offset: bool, lfp: bool
    ) -> str | None:
        """The time that explains every unit that failed, where a limited
        share explains those still running and no failure is at a known age. A
        member that tells the running units apart can be likelier than a share
        that fails at that time (#2348), and only such a one is given
        (:meth:`_refuse_below_a_step`)."""
        if not lfp or self._point_mass_region(surv_data, offset, lfp):
            return None
        return self._point_mass_region(surv_data, offset, lfp, chances=True)

    def _unread_share(
        self, surv_data: SurpyvalData, offset: bool = False, hr: float = 1.0
    ) -> str | None:
        """:meth:`_share_at_one_time` of a fit with a limited share, on data
        that nothing else reads."""
        options = (offset, True, False, None)
        if covered(self, surv_data, *options, hr):
            return None
        if windows_decide(self, surv_data, *options):
            return None
        return self._share_at_one_time(surv_data, offset, True)

    def _refuse_below_a_step(
        self, surv_data: SurpyvalData, results: dict, told: dict
    ) -> None:
        """Refuse a fit with a limited share, on data that one failure time
        explains (:meth:`_share_at_one_time`) and that nothing else reads, but
        an ordinary peak above every step (:func:`best_step`). A fit above
        them that is no peak is on its way to another limit: an ExpoWeibull's
        to a power law that stops at an age."""
        if not told["lfp"] or told["zi"]:
            return
        region = self._unread_share(surv_data, told["offset"], told["hr"])
        if region is None:
            return
        above = -float(results["_neg_ll"]) - best_step(surv_data)
        params, share = results["params"], float(results["lfp_p"])
        kept = above > 1e-6 and (
            bool(told["offset"])
            or is_ordinary_peak(self, surv_data, params, 0.0, share, 1.0)
        )
        if not kept:
            raise NoFiniteMaximumError(self._one_time_words(region))

    def _point_mass_region(
        self,
        surv_data: SurpyvalData,
        offset: bool,
        lfp: bool,
        chances: bool = False,
    ) -> str | None:
        """Where a single failure time consistent with every row of the
        data lies, if this family can concentrate its mass there; else
        ``None``.

        Such a time means the likelihood has no maximum (#392): a failure
        at 0.5 and one known only to be before 1 are both explained
        perfectly by a spike at 0.5, so a Weibull's likelihood grows
        without bound with its shape, and the fit would return wherever it
        stopped (``beta = 395.7``, a Normal ``sigma`` of 5e-324) in
        silence. Tied exact values are the special case the distinct-value
        count already refuses; this is the general one, as the Turnbull
        existence check (#327) is for the non-parametric fit.

        Each row's times form a set: an exact value ``{x}``, a right
        censored one ``(x, inf)``, a left censored one ``(-inf, x]`` and an
        interval ``(xl, xr]``. The time exists when their intersection
        meets the support. With a limited failure population the right
        censored rows are explained by the units that never fail, so they
        are left out. An exact failure at that time leaves the likelihood
        without a limit; with none, that time is only sure to be the best
        where no unit is still running (``chances`` gives it all the same).
        Only the families that approach a point mass anywhere in their support
        are checked (``POINT_MASS_FAMILIES``,
        and any scale family given an offset); a one-parameter family such
        as the Exponential has a maximum on such data.

        A truncated row is conditioned on its window ``(tl, tr]``, and a
        spike outside the window keeps its likelihood where the row's set
        reaches the window's edge: the conditional distribution then piles
        up at that edge. So a set ending at ``tr`` (an exact value at its
        own ``tr``, whose ``f(x) / F(tr)`` grows without bound, or a left
        censored or interval one up to ``tr``) extends to every time
        above ``tr``, and a set starting at ``tl`` (an interval from
        ``tl``) to every time below it. An exact failure at 1 observable
        only up to 1, one at 2 and one known to be before 3 would give a
        Weibull ``beta`` of 455.6 (a Normal ``sigma`` of 0.037), in
        silence.
        """
        if (
            self.discrete
            or not is_own(self)
            or canonical_name(self)
            not in POINT_MASS_FAMILIES
            | (_OFFSET_POINT_MASS_FAMILIES if offset else frozenset())
        ):
            return None
        lower, upper, c = _row_sets(surv_data)
        if lfp:
            kept = c != 1
            running = not np.all(kept)
            lower, upper, c = lower[kept], upper[kept], c[kept]
            if running and not np.any(c == 0) and not chances:
                # (units found failed by an age, or within an interval, have
                # chances: a law at the one time is likely, and a member that
                # tells the running units apart can be likelier, #2348)
                return None
        if c.size == 0 or np.all(c == 1):
            return None
        if canonical_name(self) == "Uniform" and not np.any(c == 0):
            # Its own fit refuses these, saying it needs an exact value
            return None
        lo, hi = float(np.max(lower)), float(np.min(upper))
        # Only an exact value's lower end is closed
        lo_closed = bool(np.all(c[lower == lo] == 0))
        support = np.asarray(self.support, dtype=float)
        if offset or np.isnan(support).any():
            support = np.array([-np.inf, np.inf])
        if lo == hi:
            if not support[0] < lo < support[1]:
                return None
            if lo_closed:
                return f"({lo:g})"
            # Sets that only meet at ``lo``, an interval ending or
            # starting there, and an exact value on it: a spike there,
            # its mass split either side, gives that value an unbounded
            # density and the intervals their share (#392). Without an
            # exact value the likelihood is bounded, and its supremum is
            # in that limit too (``_warn_if_abutting``).
            if np.any(c[lower == lo] == 0):
                return (
                    f"({lo:g}, an exact failure that every other "
                    f"observation's set of times reaches)"
                )
            return None
        lo, hi = max(lo, support[0]), min(hi, support[1])
        if not lo < hi:
            return None
        if not np.isfinite(hi):
            return f"(any time after {lo:g})"
        if not np.isfinite(lo):
            return f"(any time up to {hi:g})"
        return f"(any time in ({lo:g}, {hi:g}])"

    def _warn_if_one_sided(
        self, surv_data: SurpyvalData, results: dict, zi: bool, lfp: bool
    ) -> bool:
        """Warn, and return ``True``, when no row of the data bounds a
        failure from above (or none from below), where the likelihood of
        the families in ``_ONE_SIDED_FAMILIES`` has no finite maximum.

        Each row's set of failure times (``_row_sets``) then reaches up to
        infinity: every row is right censored, or an interval reaching the
        top of its truncation window, which is how the likelihood reads a
        right censored row with a finite ``tr`` (#559). Each row's
        likelihood is the probability of its set given its window, and a
        family ordered by likelihood ratio in a parameter raises every
        such probability as that parameter moves its mass later: the
        likelihood keeps rising toward the end of that parameter's range.
        Suspensions at 1, ..., 5 truncated at 2, 6, 4, 8 and 9 ran an
        Exponential to ``failure_rate = 3.6e-7`` and a Rayleigh to
        ``sigma = 313.5``, reported as verified maxima. Data whose every
        row is left censored, or an interval from the bottom of its window
        or of the support, are the mirror image. The other families
        refuse such data in ``_check_has_maximum``.

        The criterion is on the data alone, and an observation bounded on
        both sides (an exact value, an interval inside its window) breaks
        it, so it cannot fire on data with a finite maximum. Only a free
        fit is checked: with ``zi`` or ``lfp`` the extra parameter changes
        the argument, the caller does not check a fit with ``fixed``
        parameters, and an offset fit of these families on such data is
        refused by ``_check_has_maximum`` before it starts.

        A family whose data were read before the fit without settling the
        question is held to its limit instead
        (``_warn_if_limit_not_beaten``).
        """
        if self._warn_if_limit_not_beaten(surv_data, results, zi, lfp):
            return True
        if zi or lfp or canonical_name(self) not in _ONE_SIDED_FAMILIES:
            return False
        if not is_own(self):
            return False
        lower, upper, _ = _row_sets(surv_data)
        # (with an offset the family starts at the offset, not at its
        # support's edge, and can start below any value)
        start = -np.inf if results.get("offset") else self.support[0]
        if np.all(np.isposinf(upper)):
            side, kind, edge, way = "above", "right", "top", "later"
        elif np.all(lower <= start):
            side, kind, edge, way = "below", "left", "bottom", "earlier"
        else:
            return False
        reached = self._reached(results)
        warn_no_maximum(
            f"no observation bounds a failure from {side} (every row is "
            f"{kind} censored, or an interval reaching the {edge} of its "
            f"truncation window), so the {self.name} likelihood keeps "
            f"rising as the distribution moves its mass {way} than every "
            f"observation",
            f"The reported {reached}, the standard errors and the bounds "
            f"are where the search stopped and are meaningless",
            "a fit needs a failure observed exactly, or known to lie in an "
            "interval inside its truncation window",
        )
        return True

    def _abutting_limit(
        self, surv_data: SurpyvalData, offset: bool
    ) -> tuple[float, float, float, float] | None:
        """``(t, below, above, log_likelihood)`` where every row's set of
        failure times (``_row_sets``) reaches the one time ``t`` without
        all of them containing it: some end at ``t``, some start there,
        and the rest contain it inside them -- intervals that abut, such
        as (1, 3] and (3, 5]. ``below`` and ``above`` count the units of
        the rows that end and start at ``t``, and ``log_likelihood`` is
        that of a spike at ``t`` with ``below / (below + above)`` of its
        mass just below and the rest just above, the limit a family that
        concentrates its mass anywhere (``POINT_MASS_FAMILIES``, and the
        scale families given an offset) approaches. ``None`` otherwise,
        and for an exact value at ``t`` (which ``_point_mass_region``
        refuses: its density there is unbounded).

        Without truncation that limit is the supremum of the likelihood
        over every distribution (each row ending at ``t`` has probability
        at most ``F(t)``, each starting there at most ``1 - F(t)``), and
        no member of the family reaches it: a member puts mass outside
        every interval, or, where every interval is a censoring time at
        ``t``, the data hold one informative value, which a fit with more
        parameters refuses (``_check_degrees_of_freedom``). So the
        likelihood has no finite maximum, and a fit runs up a ridge
        towards the spike: a Normal returned sigma = 0.35 with a verified
        maximum on (1, 3] and (3, 5], a log-likelihood within 1e-8 of the
        limit's log(1/4).
        """
        if self.discrete or canonical_name(self) not in POINT_MASS_FAMILIES | (
            _OFFSET_POINT_MASS_FAMILIES if offset else frozenset()
        ):
            return None
        lower, upper, c = _row_sets(surv_data)
        if c.size == 0 or np.all(c == 1):
            return None
        t, top = float(np.max(lower)), float(np.min(upper))
        support = np.asarray(self.support, dtype=float)
        if offset or np.isnan(support).any():
            support = np.array([-np.inf, np.inf])
        if t != top or not support[0] < t < support[1]:
            return None
        if np.any((c == 0) & (lower == t)):
            return None
        n = np.asarray(surv_data.n, dtype=float)
        below = float(np.sum(n[upper == t]))
        above = float(np.sum(n[lower == t]))
        if below <= 0 or above <= 0:
            return None
        total = below + above
        limit = below * np.log(below / total) + above * np.log(above / total)
        return t, below, above, float(limit)

    def _warn_if_abutting(
        self,
        surv_data: SurpyvalData,
        results: dict,
        offset: bool,
        zi: bool,
        lfp: bool,
    ) -> bool:
        """Warn, and return ``True``, when the data's sets of failure
        times only meet at one time, and the fit has not done better than
        the spike there (``_abutting_limit``): the likelihood has no
        finite maximum, but a flat ridge rising towards that limit, where
        a search can stop with a gradient too small to see.

        With truncation the limit need not be the supremum, so the fit is
        held to it: one that beat it has found a finite maximum, and says
        nothing. A limited-failure or zero-inflated fit, whose extra mass
        changes the limit, is not checked. A distribution of the user's own
        need not come near the spike, whatever its name: it is told only
        where its search did, and stopped level with it."""
        if zi or lfp:
            return False
        found = self._abutting_limit(surv_data, offset)
        if found is None:
            return False
        t, below, above, limit = found
        ll = results.get("log_likelihood")
        if ll is None:
            ll = -float(results.get("_neg_ll", np.inf))
        level = 1e-6 * max(1.0, abs(limit))
        if np.isfinite(ll) and ll > limit + level:
            return False
        if not (is_own(self) or ll >= limit - level):
            return False
        # (seen through windows, a location-scale family's fit has been held
        # to every such limit, more finely)
        windowed = best_limit(self, surv_data)
        if windowed is not None and windowed.beaten_by(
            likelihood_at(self, surv_data, results["params"])
        ):
            return False
        reached = self._reached(results)
        share = below / (below + above)
        warn_no_maximum(
            f"every observation's interval ends at {t:g}, starts there or "
            f"contains it (intervals that abut there), so a distribution "
            f"ever more concentrated at {t:g}, with {share:.3g} of its "
            f"mass just below it and the rest just above, explains the "
            f"data ever better, and the {self.name} likelihood rises along "
            f"a flat ridge towards that limit",
            f"The reported {reached}, the standard errors and the bounds "
            f"are where the search stopped and are meaningless",
            f"the data only say that the failures happened around {t:g}; "
            f"a fit needs observations that do not all meet there (an "
            f"exact failure, or intervals that overlap)",
        )
        return True

    def _warn_as_of_ours(
        self,
        surv_data: SurpyvalData,
        results: dict,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
        hr: float,
        level_only: bool = False,
    ) -> bool:
        """Of a fit that says nothing itself, by a distribution of the user's
        own: warn wherever the one of SurPyval's behind it
        (``utils.aliases.ours_behind``) would refuse the data or warn of this
        fit. The proofs are about ours, so nothing is claimed of the user's
        by them: ``True``, for no finite maximum, only where the search
        stopped level with a limit of ours, as in :meth:`_warn_if_abutting`;
        elsewhere the warning says that it is not known, and none is given
        with ``level_only`` (of a fit that has its own)."""
        ours = None if is_own(self) else ours_behind(self)
        if ours is None:
            return False
        ll = -float(results.get("_neg_ll", np.nan))
        limit = limit_to_beat(ours, surv_data, offset, lfp, zi, fixed, hr)
        if limit is None and hr == 1:
            # (that of a truncated sample, which its search is held to)
            limit = truncated_limit(ours, surv_data, offset, lfp, zi, fixed)
        below = limit is not None and not limit.beaten_by(ll)
        if limit is not None and below:
            level = 1e-6 * max(1.0, abs(limit.log_likelihood))
            if ll >= limit.log_likelihood - level:
                warn_no_maximum(
                    f"the {self.name} likelihood is no higher anywhere the "
                    f"search went (log-likelihood {ll:.7g}) than in the "
                    f"limit where SurPyval's {ours.name} tends to "
                    f"{limit.what} (log-likelihood "
                    f"{limit.log_likelihood:.7g}), and the search stopped "
                    "level with it",
                    f"The reported {self._reached(results)}{limit.reported}",
                    # (the limit's own advice is about ours, whose search is
                    # held to it: this one can have stalled there)
                    f"whether {self.name} has a better answer elsewhere is "
                    "not known: try another `init`, such as the parameters "
                    f"of SurPyval's {ours.name} where it can be fitted to "
                    "these data",
                )
                return True
        if level_only or maximum_warnings_quiet():
            return False
        reason = _why_ours_has_none(
            ours, surv_data, offset, lfp, zi, fixed, hr
        )
        if reason is not None:
            known = f"the likelihood has no maximum on this data: {reason}"
        elif limit is not None and below:
            known = (
                f"the limit where the distribution tends to {limit.what} is "
                f"no less likely than this fit (log-likelihood "
                f"{limit.log_likelihood:.7g}, and {ll:.7g} here)"
            )
        else:
            known = _what_ours_says(
                ours, surv_data, results, offset, lfp, zi, fixed, hr
            )
        if known:
            warn_as_of_ours(ours.name, known, self.name)
        return False

    def _validate_fit_inputs(
        self,
        surv_data: SurpyvalData,
        how: str,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
        heuristic: str,
        turnbull_estimator: str,
        hr: float = 1.0,
    ) -> Any:
        # (imported here: ``turnbull`` imports the fitters)
        from surpyval.univariate.nonparametric.turnbull import (
            check_turnbull_estimator,
        )

        heuristic = canonical_heuristic(heuristic)
        # Checked whether or not the heuristic is Turnbull: an unknown
        # value was ignored where it was not used (principle 2).
        check_turnbull_estimator(turnbull_estimator)
        self._check_offset_and_grid(surv_data, offset)
        # A count of distinct values is not the question for a maximum
        # likelihood fit whose data can be read for a maximum: they are,
        # once they are known to lie in the support
        # (Truncated data are also read with ``lfp`` or ``zi`` where they
        # settle a maximum, and then prove nothing against a plain fit)
        # (a user's own law as ours behind it: a count is not the question
        # there either)
        law = ours_behind(self) or self
        read = how == "MLE" and bool(
            covered(law, surv_data, offset, lfp, zi, fixed, hr)
            or windows_decide(law, surv_data, offset, lfp, zi, fixed)
        )
        if read and law is not self:
            # (but the count is, where ours has no maximum)
            none = _why_ours_has_none(
                law, surv_data, offset, lfp, zi, fixed, hr
            )
            read = none is None
        # With an offset it is asked whether they leave a peak, where that is
        # quickly known, and where the count would refuse them
        read = read or (
            how == "MLE"
            and offset
            and not (lfp or zi or fixed)
            and self._leaves_a_peak(surv_data, hr)
        )
        # A Uniform is solved for, which says itself where there is no answer
        read_or_solved = read or direct_uniform.is_solved(
            self, surv_data, how, (offset, lfp, zi, fixed), hr
        )
        # Probability plotting is exempt. It is a regression through the
        # plotting positions, not a likelihood maximisation, and counts the
        # points it plots itself (``fitters.mpp._refuse_too_few_points``).
        # It is also how several distributions seed themselves, and that
        # internal call does not carry the caller's ``fixed``, so checking
        # it would reject well posed fits.
        if how != "MPP" and not read_or_solved:
            self._check_identifiable(surv_data, offset, lfp, zi, fixed, how)
        if how == "MLE" and not read_or_solved:
            self._check_has_maximum(surv_data, offset, lfp, zi, fixed)
        self._check_method(surv_data, how, offset, lfp, zi, fixed)
        # (rows that are all left, or all right, censored are read too
        # where the position alone is fixed)
        # (or their answer is known, at the end of a parameter's range)
        plain = how == "MLE" and not (offset or lfp or zi or fixed)
        known = plain and self._mle_at_an_end(surv_data) is not None
        if not (known or (read and position_is_fixed(self, fixed))):
            self._check_censoring_for_method(surv_data, how, heuristic)

        if (
            (heuristic == "Turnbull")
            and (not ((-1 in surv_data.c) or (2 in surv_data.c)))
            and ((~np.isfinite(surv_data.tr)).all())
        ):
            # The Turnbull method is extremely memory intensive.
            # So if no left or interval censoring and no right-truncation
            # then this is equivalent.
            heuristic = turnbull_estimator

        if not offset:
            # A zero-inflated fit is checked too (#610): its point mass
            # makes 0 a possible failure time, but nothing lies below 0.
            # Every row, as the regressions on the distribution check it
            # (#565): a censored time below the support was accepted
            # (#611). An offset fit's support starts at ``gamma``, which
            # is bounded by the smallest value, so nothing lies below it.
            self._check_inside_support(
                surv_data, every_row=True, zero_inflated=zi
            )
        else:
            # With an offset only an infinite value is outside the support
            # (#622): a failure at inf was fitted (an Exponential) or ended
            # "MLE Failed" with an infinite likelihood (a Weibull), as the
            # fit without an offset refuses it
            self._check_inside_support(surv_data, offset=True)

        if how == "MPS":
            _check_mps_data(surv_data)
        if read:
            self._refuse_without_maximum(surv_data, offset, lfp, zi, fixed, hr)
        elif how == "MLE" and not (zi or fixed or read_or_solved):
            refusal = own_end_proves_none(self, surv_data, offset, lfp, hr)
            if refusal is not None:
                raise NoFiniteMaximumError(refusal)
        # (with an offset the fit is made: its likelihood-ratio bounds hold
        # though the best share is 1)
        given = offset or {"f0", "lfp_p"} & set(fixed or {})
        if how == "MLE" and zi and not given:
            if zeros_alone(surv_data) and not maximum_warnings_quiet():
                raise NoFiniteMaximumError(zeros_alone_refusal(self.name))

        return heuristic

    def _check_offset_and_grid(
        self, surv_data: SurpyvalData, offset: bool
    ) -> None:
        """Whether the family can be offset, and a discrete one's grid."""
        # Offsetting (a free location/threshold ``gamma``) only makes sense
        # for distributions supported on a half-line ``[0, inf)``. A
        # distribution with a finite upper bound (e.g. Beta on ``[0, 1]``)
        # or a data-dependent support cannot be offset: shifting the lower
        # bound while pinning the upper one is not a member of the family.
        # Use the 4-parameter Beta instead if you need a shifted/scaled
        # Beta on an arbitrary ``[a, b]`` interval.
        offsettable = (self.support[0] == 0) and np.isinf(self.support[1])
        if offset and not offsettable:
            raise ValueError(
                f"{self.name} distribution cannot be offset: an offset moves "
                "the start of a distribution on [0, inf). Leave offset out, "
                "or subtract a known start from the data."
            )

        # A discrete distribution's mass sits on the integers, and its
        # likelihood reads the data as integer counts: shifting it by a
        # continuous ``gamma`` is not a member of the family. Its support
        # of ``[0, inf)`` passes the check above, and the fit would then
        # die deep in the optimiser with an unrelated zip() error.
        if offset and self.discrete:
            raise ValueError(
                f"{self.name} is a discrete distribution and cannot be "
                "offset; subtract a known integer shift from the data "
                "instead."
            )

        # A discrete distribution's mass sits on the integers, and between
        # them its sf is interpolated by some formulas (Geometric,
        # NegativeBinomial, ...) and floored by others (Poisson), so a
        # non-integer observation has no consistent meaning (Geometric
        # would fit [1.5, 2.2, 3.7, 1.1] and return p = 0.47).
        if self.discrete:
            values = np.concatenate(
                [np.ravel(surv_data.x), np.ravel(surv_data.t)]
            ).astype(float)
            values = values[np.isfinite(values)]
            off_grid = values[values != np.round(values)]
            if off_grid.size:
                raise ValueError(
                    f"{self.name} is a discrete distribution, so its data "
                    "(and any truncation bounds) must be whole numbers; "
                    f"got {off_grid[0]:g}. Round or bin the data first, or "
                    "use a continuous distribution."
                )

    def _refuse_mpp_without_plot(self) -> None:
        """Refuse probability plotting for a distribution with no
        straight-line probability plot."""
        if not self.supports_mpp:
            # (spacings are of continuous times)
            spacings = "" if self.discrete else " 'MPS',"
            detail = (
                f"{self.name} distribution does not work"
                f" with probability plot fitting; use how='MLE',{spacings}"
                " 'MSE' or 'MOM' instead"
            )
            raise ValueError(detail)

    def _check_method(
        self,
        surv_data: SurpyvalData,
        how: str,
        offset: bool,
        lfp: bool,
        zi: bool,
        fixed: dict[str, float] | None,
    ) -> None:
        """Whether ``how`` (and the model options) can fit this data."""
        if fixed and how == "MPP":
            detail = (
                "Probability plotting (MPP) does not support"
                " fixing parameters"
            )
            raise ValueError(detail)

        check_option("how", how, PARA_METHODS, "Case does not matter.")

        if how == "MPP":
            self._refuse_mpp_without_plot()

        if how == "MPS" and self.discrete:
            detail = (
                f"{self.name} is a discrete distribution; maximum product"
                " of spacings (MPS) is defined by increments of a"
                " continuous CDF, and repeated integer observations make"
                " the spacings degenerate. Use how='MLE' instead."
            )
            raise ValueError(detail)

        if np.isfinite(surv_data.t).any() and how == "MSE":
            detail = (
                "Mean square error doesn't yet support truncation (t, tl, "
                "tr). Use how='MLE', which does."
            )
            raise NotAvailable(detail)

        if np.isfinite(surv_data.t).any() and how == "MOM":
            detail = (
                "Method of moments doesn't support truncation (t, tl, tr). "
                "Use how='MLE', which does."
            )
            raise ValueError(detail)

        if (lfp or zi) and (how != "MLE"):
            detail = (
                "Limited failure or zero-inflated models"
                " can only be made with MLE"
            )
            raise ValueError(detail)

        if zi and (self.support[0] != 0):
            detail = (
                "zero-inflated models can only work with models starting at 0"
            )
            raise ValueError(detail)

    @staticmethod
    def _check_censoring_for_method(
        surv_data: SurpyvalData, how: str, heuristic: str
    ) -> None:
        """Censoring the data has (or lacks) that leaves no fit.

        Maximum likelihood and probability plotting (whose Turnbull
        heuristic is a likelihood) read a censored row with a finite
        truncation bound on its censored side as an interval (#310), so
        whether any row locates a failure is decided from the rows as they
        read them (#559). Maximum product of spacings refuses data whose
        every row is right (or left) censored as before, whatever their
        truncation: with no exact value it has no spacing to score, and
        its objective is the conditional likelihood of the censored rows,
        which has no maximum on such data (it would run a Weibull to
        ``beta = 23.9`` on suspensions at 1, ..., 5 truncated at 9).
        """
        if how == "MPS":
            only_right = bool((surv_data.c == 1).all())
            only_left = bool((surv_data.c == -1).all())
        else:
            only_right = bool(surv_data.mask_r.all())
            only_left = bool(surv_data.mask_l.all())
        if only_right:
            # No failure: the likelihood keeps rising as the distribution
            # moves out past every suspension, with a shape fixed or not.
            raise NoFiniteMaximumError(
                "Cannot have only right censored data: with no failure the "
                "likelihood has no maximum (it keeps rising as the "
                "distribution moves out past every suspension). For a "
                "zero-failure analysis of a Weibull or Exponential with a "
                "known shape, surpyval.weibayes(x, c, n, beta=...) gives the "
                "standard lower bound on the scale"
            )

        if only_left:
            raise NoFiniteMaximumError(
                "Cannot have only left censored data: with no unit known to "
                "have lasted past any time the likelihood has no maximum (it "
                "keeps rising as the distribution moves down below every "
                "observation). Provide observations that give a lower limit "
                "to some failure: exact failure times, intervals, or units "
                "still working (right censored, c = 1)"
            )

        if surpyval.utils.check_no_censoring(surv_data.c) and (how == "MOM"):
            raise ValueError(
                "Method of moments doesn't support censoring (c). Use "
                "how='MLE', which does."
            )

        if (
            (surpyval.utils.no_left_or_int(surv_data.c))
            and (how == "MPP")
            and (not heuristic == "Turnbull")
        ):
            detail = (
                "Probability plotting estimation with left or "
                "interval censoring (c = -1 or 2) only works with Turnbull "
                "heuristic: heuristic='Turnbull', or use how='MLE'"
            )
            raise ValueError(detail)

    def _check_inside_support(
        self,
        surv_data: SurpyvalData,
        every_row: bool = False,
        zero_inflated: bool = False,
        offset: bool = False,
    ) -> None:
        """Every observation leaves the event some probability.

        With ``every_row`` -- the univariate fits (#611) and the
        regression fits on this distribution (#565) -- a time below the
        support's lower end is refused whatever its censoring: a unit
        cannot be censored before the support begins (a negative time for
        a positive distribution is a mistake in the data, which R's
        ``survreg`` and lifelines refuse too), and the regression
        likelihoods are not defined there. A censored time at the lower
        end itself (a suspension at 0) is accepted.

        With ``zero_inflated`` (a ``zi=True`` fit, #610) the point mass at
        the support's lower end, 0, makes a failure at 0 (or before a left
        censoring time of 0) possible, so those rows pass; a value below
        0 is refused as in the plain fit.

        With ``offset`` the support starts at the fitted offset, which can
        lie below any finite value: only an infinite value is outside it.
        """
        lower, upper = self.support
        if offset:
            lower = -np.inf
        if zero_inflated:
            detail = (
                f"Some of your data is outside the support of the "
                f"zero-inflated {self.name} distribution: observed values "
                f"('x') must lie in [{lower}, {upper}) (the point mass makes "
                f"{lower} a possible failure time, but nothing lies below "
                f"it), and a censored value must leave the event some "
                f"probability. Are some of your values negative, -inf or "
                f"inf?"
            )
        else:
            # One line that names the bounds as the check applies them:
            # an observation must lie strictly inside, so the bounds are
            # written open ("[0, inf]" would read as though 0 were
            # allowed while 0 is what it rejects).
            detail = (
                f"Some of your data is outside the support of the "
                f"{'offset ' if offset else ''}{self.name} distribution: "
                f"observed values ('x') must lie "
                f"strictly between {lower} and {upper}, i.e. in "
                f"({lower}, {upper}), and a censored value must leave the "
                f"event some probability. Are some of your observed values "
                f"{'' if offset else f'{lower}, '}-inf or inf?"
            )
        # The zero-inflated model's mass sits at ``lower``: a failure
        # there, or a left censoring time there, has probability f0.
        below = np.less if zero_inflated else np.less_equal
        x_sd, c_sd = surv_data.x, surv_data.c
        if x_sd.ndim == 2:
            bad = (
                (below(x_sd[:, 0], lower) & (c_sd == 0))
                | ((x_sd[:, 1] >= upper) & (c_sd == 0))
                # An interval endpoint strictly below the support makes
                # the CDF evaluate outside its domain: NaN likelihood
                # everywhere and a silent initial-guess "fit" (#261).
                | ((x_sd[:, 0] < lower) & (c_sd == 2))
                # Survival past the end of the support, or a window
                # wholly beyond it, has probability zero.
                | ((x_sd[:, 0] >= upper) & ((c_sd == 1) | (c_sd == 2)))
            )
        else:
            bad = (
                (below(x_sd, lower) & (c_sd == 0))
                | ((x_sd >= upper) & (c_sd == 0))
                # A left-censored point at or below the support start
                # is a zero-probability observation: the likelihood is
                # -inf/NaN everywhere and the optimiser silently
                # returns the initial guess (#261).
                | (below(x_sd, lower) & (c_sd == -1))
                # Likewise a right-censored point at or beyond the
                # support's end (a Beta censored at 1.5 would return its
                # start with an infinite likelihood).
                | ((x_sd >= upper) & (c_sd == 1))
            )
        infinite = (c_sd == 0) & ~np.isfinite(x_sd.reshape(len(c_sd), -1)).all(
            axis=1
        )
        if infinite.any() and not bad.any():
            # A support whose ends are the data's own (a Uniform's, a
            # Beta4's: nan here) catches nothing above, and the fit ended
            # "produced non-finite parameters" or with an IndexError.
            raise OutsideSupportError(
                "Exactly observed values (c=0) must be finite in 'x'; an "
                "item that had not failed by the end of observation is "
                "right censored (c=1)."
            )
        if every_row and np.isfinite(lower):
            below = (x_sd if x_sd.ndim == 1 else x_sd[:, 0]) < lower
            if (below & ~bad).any():
                detail += (
                    f" A time below {lower} is outside the support "
                    "whatever its censoring: a unit cannot be censored "
                    f"before {lower}."
                )
            bad = bad | below
        if bad.any():
            # A failure at exactly 0 is a unit dead on arrival, which
            # the zero-inflated model is for; a new user will not know
            # the option exists (#514). It needs a support from 0.
            at_zero = (x_sd if x_sd.ndim == 1 else x_sd.max(axis=1)) == 0
            if lower == 0 and (bad & at_zero & (c_sd == 0)).any():
                detail += (
                    " For units that failed at time 0 (dead on "
                    "arrival), fit with `zi=True`."
                )
            raise OutsideSupportError(detail)

    def _clamp_truncation_to_support(
        self, t: Any, offset: bool = False
    ) -> Any:
        """Clamp the truncation bounds to the distribution's support.

        Returns the left and right truncation arrays with any value that
        falls outside a *finite* support edge moved onto that edge. An
        infinite support edge leaves the corresponding bound untouched.

        With ``offset`` the support is that of ``x - gamma``, not of the
        data, so the left bound is left as it is: an untruncated offset
        fit's ``-inf`` was clamped to 0, a left truncation at time 0 that
        the maximum product of spacings applied as soon as ``gamma`` went
        below 0, and a fit to data with a value below 0 had a NaN
        objective at every point (#616). The objective moves a bound with
        the offset and drops it below the support itself.
        """
        tl = t[:, 0]
        tr = t[:, 1]

        if np.isfinite(self.support[0]) and not offset:
            tl = np.where(tl < self.support[0], self.support[0], tl)

        if np.isfinite(self.support[1]):
            tr = np.where(tr > self.support[1], self.support[1], tr)

        return tl, tr

    def _initial_guess(
        self,
        data: SurpyvalData,
        offset: bool,
        zi: bool,
        lfp: bool,
        heuristic: str,
        how: str = "MLE",
    ) -> npt.NDArray:
        """Derive an initial parameter vector for the iterative fitters.

        Builds a working copy of the data with interval- and
        left-censored points imputed to point observations, asks the
        distribution's ``_parameter_initialiser`` for a seed, and appends
        the limited-failure (``p``) and zero-inflation (``f0``) seeds when
        those models are requested. The returned vector is in the natural
        (untransformed) parameter space.

        The working copy is rewrapped as a ``SurpyvalData`` before it is
        handed on, rather than the caller's own object being forwarded:
        the imputation rewrites ``x`` and ``c``, and the masks below drop
        rows, so the caller's object no longer describes it.
        """
        x, c, n = data.x, data.c, data.n
        if (c == 1).all():
            # No row is a failure, so the rows that locate one are those
            # the likelihood reads as intervals: right censored with a
            # finite ``tr`` (#559). They are seeded as the interval rows
            # are, below; with a failure anywhere else, a suspension is
            # seed enough and the start stays as it was.
            lo, hi, c = _rows_as_read(data)
            x = np.column_stack([lo, np.where(c == 2, hi, lo)])
        if x.ndim == 2:
            x, c = ranges_to_start_from(x, c)
            # If x has 2 dims, then there is intervally
            # censored data. Simply take the midpoint to
            # get the initial estimate.
            x_init = x.mean(axis=1)
            c_init = np.copy(c)
            c_init[c_init == 2] = 0
            n_init = np.copy(n)
        else:
            x_init = np.copy(x)
            c_init = np.copy(c)
            n_init = np.copy(n)

        # If there is left censoring, assume that the
        # left censored value is the midpoint between
        # the censored value and the lowest x value
        x_init[c_init == -1] = (x_init[c_init == -1] + x.min()) / 2
        c_init[c_init == -1] = 0

        # Units still running and nothing else can be fitted where the
        # position is fixed (``_maximum_exists``). A start needs failures:
        # it is seeded as if each had failed when last seen.
        if (c_init == 1).all():
            c_init = np.zeros_like(c_init)

        # check if the one support is -inf or inf and the other is
        # finite. If it isn't, then the distribution cannot be offset.
        # i.e if both finite or both infinite, then cannot be offset,
        # zero-inflated, or limited failure.
        if (
            np.all(np.isinf(self.support))
            or np.all(np.isfinite(self.support))
            or np.all(np.isnan(self.support))
        ):
            with np.errstate(all="ignore"):
                init = np.array(
                    self._parameter_initialiser(
                        imputed_data(x_init, c_init, n_init)
                    )
                )
            failed = np.unique(x_init[c_init == 0])
            wide = np.ptp(x_init)
            if (
                np.all(np.isinf(self.support))
                and failed.size == 1
                and wide > 0
            ):
                # A line through one point has any slope, and the scale was 1
                # whatever the unit of the ages: a Gumbel in units of 1e6
                # was not fitted at all
                at = (failed[0] - init[0]) / init[1]
                init[1] = wide / 2.0
                init[0] = failed[0] - at * init[1]
        else:
            with np.errstate(all="ignore"):
                # Remove x where x is out of support
                # This is if data for a zi or lfp model is present
                if not offset:
                    in_support_mask = (x_init > self.support[0]) & (
                        x_init < self.support[1]
                    )

                    # Reduce x, c, and n to the case where it is in the
                    # support of the distribution
                    x_init = x_init[in_support_mask]
                    c_init = c_init[in_support_mask]
                    n_init = n[in_support_mask]
                elif zi:
                    # Exact zeros belong to the zero-inflation
                    # mass; including them would drag the offset
                    # initial guess below zero
                    nonzero_mask = x_init != 0
                    x_init = x_init[nonzero_mask]
                    c_init = c_init[nonzero_mask]
                    n_init = n_init[nonzero_mask]

                # Create an initial estimate with the new points: with an
                # offset, at the starting offset (below every value of the
                # data, the imputed ones' own bounds included) and from the
                # points shifted by it
                imputed = imputed_data(x_init, c_init, n_init)
                if offset:
                    # Below the imputed points too: a left-censored row is
                    # imputed half way down to the smallest value, which
                    # with ``zi`` is an exact zero, below the nonzero data
                    # the start was taken from; shifted by it, the seed's
                    # data went negative and the initialiser refused them
                    # (#631)
                    x_nonzero = x[x != 0] if zi else x
                    start = _offset_start(x_nonzero)
                    lowest = float(np.min(x_init)) if x_init.size else start
                    if lowest <= start:
                        start = lowest - offset_step(x_nonzero)
                    init = self._offset_seed(imputed, start)
                    if how == "MLE":
                        # (the offset alone: values below the new one, of
                        # units censored before it, would spoil the seeds)
                        some = x != 0 if zi else np.ones(x.shape, dtype=bool)
                        some = some if some.ndim == 1 else some.any(axis=1)
                        init[0] = self._start_that_matters(
                            start, x[some], c[some], data.t[some, 0]
                        )
                else:
                    init = np.array(self._parameter_initialiser(imputed))

        if lfp:
            _, _, _, F = pp(x_init, c_init, n_init, heuristic="Nelson-Aalen")

            max_F = np.max(F)
            # Kept off the bounds 0 and 1, which the optimiser's arctanh
            # transform maps to -inf and inf.
            init = np.concatenate(
                [init, [np.clip(min(0.6, max_F), 1e-3, 0.999)]]
            )

        if zi:
            if x.ndim == 2:
                x_0 = x[c == 0, 0]
            else:
                x_0 = x[c == 0]

            n_0 = n[c == 0]
            total_failures_at_zero = n_0[x_0 == 0].sum()

            f_0_init = total_failures_at_zero / n.sum()
            # With no failures at zero the natural seed is 0, the edge of
            # f0's bounds, which the optimiser's arctanh transform maps to
            # -inf: every evaluation then warned (35 RuntimeWarnings for a
            # small lfp + zi fit). Start just inside instead.
            f0 = np.clip(f_0_init, 1e-3, 0.999)
            if lfp and init[-1] <= f0:
                # (p is the share of all of the units that ever fail, the
                # zeros among them: at or below f0 there is no likelihood)
                init[-1] = 0.5 * (1.0 + f0)
            init = np.concatenate([init, [f0]])

        return init

    def _start_that_matters(
        self, start: float, x: npt.NDArray, c: npt.NDArray, tl: npt.NDArray
    ) -> float:
        """The starting offset ``start`` for the data ``x``, ``c`` left
        truncated at ``tl``, moved where the likelihood does not depend on
        the offset there or on the way up (the Exponential's)."""
        return start

    def _flat_offsets(
        self, gamma: float, x: npt.NDArray, c: npt.NDArray, tl: npt.NDArray
    ) -> "tuple[float, float] | None":
        """The ends of the stretch of offsets about ``gamma`` in which the
        likelihood is the same, ``None`` where it depends on the offset
        (every family but the Exponential)."""
        return None

    def _offset_seed(
        self, data: SurpyvalData, gamma: float | None = None
    ) -> npt.NDArray:
        """A start for an offset fit: the offset ``gamma`` (by default the
        fitter's starting offset, ``_offset_start``), then the
        distribution's own initial values for the data shifted by it
        (``_shifted_initialiser``).

        Every offset start is built this way, so that it is one member of
        the family, fitted to the data at its own offset: the search then
        starts from a distribution that describes the data. Where the
        other parameters were seeded against another shift (the Weibull
        from its probability plot's own offset, the Exponential from the
        unshifted data) the start could be far from anything useful
        (#622; see ``_offset_start``).
        """
        x = np.asarray(data.x, dtype=float)
        if gamma is None:
            gamma = _offset_start(x)
        shifted = imputed_data(x - gamma, data.c, data.n)
        with np.errstate(all="ignore"):
            base = np.atleast_1d(
                np.asarray(self._shifted_initialiser(shifted), dtype=float)
            )
        return np.concatenate([[float(gamma)], base])

    def _shifted_initialiser(self, data: SurpyvalData) -> npt.NDArray:
        """The initial values of the distribution's own parameters for
        ``data`` already shifted by an offset (``_offset_seed``): its
        ``_parameter_initialiser`` by default."""
        return self._parameter_initialiser(data)

    def _start_above_fit(
        self,
        surv_data: SurpyvalData,
        results: dict,
        options: tuple,
    ) -> npt.NDArray | None:
        """A start for the distribution's own parameters that the family
        knows to be more likely than the maximum-likelihood fit
        ``results`` (``_neg_ll``), searched from once more; ``None`` by
        default. ``options`` are the fit's ``(offset, zi, lfp, fixed)``.

        For a Logistic and a LogLogistic with the spread held, on units that
        all entered at one age, the best place is known (the refusal of such
        data names a spread to hold), and a search can stop on the level
        ground beside it."""
        offset, zi, lfp, fixed = options
        others = offset or zi or lfp
        if others or set(fixed or {}) != set(self.parameter_names[1:]):
            return None
        best = best_with_spread_held(self, surv_data, results["params"])
        if best is None or not np.all(np.isfinite(best)):
            return None
        there = likelihood_at(self, surv_data, best)
        level = 1e-9 * max(1.0, abs(there))
        reached = -float(results["_neg_ll"])
        return best if there > reached + level else None

    def _start_on_a_ridge(self, surv_data: SurpyvalData) -> Any:
        """The distribution's own parameters next to the maximum on
        ``surv_data``, for a plain fit whose first searches stopped short of
        a maximum, where the family has a quicker way there than Newton's
        method along a ridge; ``None`` by default."""
        return None

    def _gap_where_it_ran(
        self, surv_data: SurpyvalData, results: dict
    ) -> float | None:
        """How far a fit whose search looked like running off to a limit is
        below the maximum, at most, where the family can prove that it is at
        it all the same; ``None`` by default. A slower proof than that of
        every fit (:meth:`_ceiling_above_fit`) can serve, for the few."""
        return None

    def _known_of_the_best(
        self, surv_data: SurpyvalData
    ) -> tuple[str, str] | None:
        """What the family knows of the best answer to a plain fit that
        stopped short of it, and what to do then, for the warning; nothing by
        default."""
        return None

    def _ceiling_above_fit(
        self, surv_data: SurpyvalData, params: npt.NDArray, memo: dict | None
    ) -> float | None:
        """How far below the highest likelihood over every parameter value
        the fit ``params`` (the distribution's own, with no offset, share
        or fixed parameter) is at most, by a proof of the family's own,
        where it is no more than ``PROVEN_WITHIN``; ``None`` where there is
        none (the default) or it does not show that. The answer is then
        proven to be the maximum (``fitters.mle``). ``memo`` is a dict for
        the rest of this fit (``fitters.mle.one_fit``; ``None`` outside one),
        for what the proof learnt of the data, keyed by them."""
        return None

    def _ceiling_with_held(
        self, surv_data: SurpyvalData, params: npt.NDArray, held: list[int]
    ) -> float | None:
        """:meth:`_ceiling_above_fit` for a fit with the parameters ``held``
        (their positions) fixed, over every value of the others; ``None``
        where there is no such proof (the default)."""
        return None

    def _warn_if_nearly_level(self, results: dict) -> None:
        """Warn of a maximum, a proven one too, that the data hardly
        determine; nothing by default."""

    def _alternative_base_starts(
        self, data: SurpyvalData, offset: bool
    ) -> list[npt.NDArray]:
        """
        Further starting points for the distribution's own parameters
        (leading with the offset when ``offset``), tried in addition to the
        default one when fitting by maximum likelihood; none by default.
        """
        return []

    def _alternative_starts(
        self,
        surv_data: SurpyvalData,
        offset: bool,
        zi: bool,
        lfp: bool,
        heuristic: str,
    ) -> list[npt.NDArray]:
        """
        Complete alternative starting vectors for a maximum-likelihood fit:
        the distribution's own alternatives, with the default's ``p`` /
        ``f0`` seeds appended, and for a limited failure population a start
        from the failures alone and one from the fit without it. With zeros
        too, where they split off the likelihood, the start from the
        failures is that of the other units, and ``f0`` the zeros' share.
        """
        bases = self._alternative_base_starts(surv_data, offset)
        starts: list = []
        if bases:
            with np.errstate(all="ignore"):
                default = np.atleast_1d(
                    self._initial_guess(surv_data, offset, zi, lfp, heuristic)
                )
            tail = default[len(default) - int(lfp) - int(zi) :]
            starts += [np.concatenate([np.asarray(b), tail]) for b in bases]
        if lfp and not zi:
            failures = self._lfp_failures_start(surv_data, offset)
            if failures is not None:
                starts.append(failures)
            whole = None if offset else self._lfp_whole_start(surv_data)
            if whole is not None:
                starts.append(whole)
        split = split_zeros(surv_data) if lfp and zi and not offset else None
        if split is not None:
            failures = self._lfp_failures_start(split.rest, False)
            if failures is not None:
                f0 = zero_share(split, 0.0)[0]
                f0 = float(np.clip(f0, 1e-3, 0.999))
                p = f0 + (1.0 - f0) * failures[-1]
                starts.append(np.array([*failures[:-1], p, f0]))
        return starts

    def _lfp_whole_start(self, surv_data: SurpyvalData) -> npt.NDArray | None:
        """
        A limited-failure-population starting point where all of the units
        can fail: the fit without the limited share, with ``p`` next to 1.
        Only for data with no exact failure that are read for a maximum,
        where the likelihood stays finite as the distribution flattens: the
        search can go that way from the other starts, past a maximum that
        is at ``p = 1``. ``None`` where that fit has no maximum.
        """
        # (a start, and no claim: of a user's own law as of ours behind it)
        if np.any(np.asarray(surv_data.c) == 0) or not covered(
            ours_behind(self) or self, surv_data, lfp=True
        ):
            return None
        try:
            with ignoring_warnings(), quiet_maximum_warnings():
                fit = self._fit_from_surpyval_data(surv_data, how="MLE")
        except (ValueError, ArithmeticError):
            return None
        if fit.maximum == "no finite maximum":
            return None
        return np.append(np.asarray(fit.params, dtype=float), 0.999)

    def _lfp_failures_start(
        self, surv_data: SurpyvalData, offset: bool
    ) -> npt.NDArray | None:
        """
        A limited-failure-population starting point from the failures
        alone: the distribution's own initialiser on the observed failures
        (treated as a complete sample of the susceptible units; an
        interval-censored one at its midpoint), and ``p`` at the observed
        failure fraction. ``None`` when there are too few distinct failures
        to seed from.
        """
        x = np.asarray(surv_data.x, dtype=float)
        c = np.asarray(surv_data.c)
        n = np.asarray(surv_data.n, dtype=float)
        if x.ndim != 1:
            # An interval-censored failure is a failure at its midpoint,
            # as the default start reads it (``_initial_guess``). Interval
            # data had no start of this kind: a Weibull with ``lfp=True``
            # on monthly return counts had only the default, which ran
            # ``p`` to 1 (#579).
            x, c = ranges_to_start_from(x, c)
            x = x.mean(axis=1)
            c = np.where(c == 2, 0, c)
        observed = c == 0
        if n[observed].sum() < 2 or np.unique(x[observed]).size < 2:
            return None
        failures = imputed_data(
            x[observed],
            np.zeros(int(observed.sum()), dtype=int),
            n[observed],
        )
        with np.errstate(all="ignore"):
            try:
                if offset:
                    base = self._offset_seed(failures, _offset_start(x))
                else:
                    base = np.array(
                        self._parameter_initialiser(failures), dtype=float
                    )
            except Exception:
                return None
        if not np.all(np.isfinite(base)):
            return None
        p0 = float(np.clip(n[observed].sum() / n.sum(), 1e-3, 0.999))
        return np.concatenate([base, [p0]])

    def _check_fixed_and_init(
        self, model: Parametric, fixed: Any, init: Any, how: str
    ) -> None:
        """Refuse a ``fixed`` or ``init`` the fit cannot use, with a
        message that says why.

        Without it, an unknown name in ``fixed`` would be a bare KeyError,
        a fixed value outside its parameter's bounds (a negative scale, a
        proportion above one, an offset past the first observation) would
        send the optimiser a nan and end in an "MLE Failed" warning and a
        "non-finite parameters" error, and a wrongly sized or
        out-of-bounds ``init`` would fail in ``zip`` or with an
        IndexError.
        """
        names = sorted(model.param_map, key=model.param_map.__getitem__)

        def outside(name: str, value: Any) -> str | None:
            lo, hi = model.bounds[model.param_map[name]]
            lo_v = -np.inf if lo is None else lo
            hi_v = np.inf if hi is None else hi
            if np.isfinite(value) and lo_v < value < hi_v:
                return None
            return f"{name} = {value} lies outside its bounds ({lo_v}, {hi_v})"

        unknown = [name for name in fixed or {} if name not in model.param_map]
        if unknown:
            hints = {
                "gamma": "an offset needs offset=True",
                "f0": "zero inflation needs zi=True",
                model.lfp_name: (
                    "the limited-failure proportion needs lfp=True"
                ),
            }
            hint = "; ".join(hints[k] for k in unknown if k in hints)
            raise ValueError(
                "Unknown parameter(s) {} in `fixed`{}; this model's "
                "parameters are {}.".format(
                    unknown,
                    f" ({hint})" if hint else "",
                    names,
                )
            )
        for name, value in (fixed or {}).items():
            problem = outside(name, value)
            if problem is not None:
                raise ValueError(f"Cannot fix {name}: {problem}.")

        if how == "MPP" or init is None or len(np.atleast_1d(init)) == 0:
            return
        init_arr = np.atleast_1d(np.asarray(init, dtype=float))
        n_free = len(names) - len(fixed or {})
        free = [name for name in names if name not in (fixed or {})]
        if fixed and len(init_arr) == n_free:
            checked = list(zip(free, init_arr))
        elif len(init_arr) == len(names):
            checked = list(zip(names, init_arr))
        else:
            expected = (
                f"{n_free} (one per free parameter, {free}) or "
                f"{len(names)}"
                if fixed
                else f"{len(names)}"
            )
            raise ValueError(
                f"`init` has {len(init_arr)} value(s) but this {self.name} "
                f"model needs {expected}: {names}."
            )
        for name, value in checked:
            if fixed and name in fixed:
                continue
            problem = outside(name, value)
            if problem is not None:
                raise ValueError(f"Bad `init`: {problem}.")
