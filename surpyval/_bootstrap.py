"""The case bootstrap: the units drawn with replacement, the model refitted
to each resample, and the percentile interval of what the refits give;
and the parametric bootstrap (:class:`Simulation`): data simulated from
the fitted model and refitted, through the same loop
(:func:`bootstrap_draws`).

The method is Efron's (1979, "Bootstrap methods: another look at the
jackknife", Annals of Statistics 7), applied to censored data by drawing
whole observations, each with its time, censoring and covariates (Efron
1981, "Censored data and the bootstrap", JASA 76; Efron & Tibshirani 1993,
*An Introduction to the Bootstrap*, ch. 13; Davison & Hinkley 1997,
*Bootstrap Methods and their Application*, section 3.5 and ch. 7). A
unit is what was sampled: a row (a row of count ``n`` is ``n`` units)
for one time per unit; a subject or a cluster, with every row it has,
for recurrent, multi-state and clustered data. Left- or interval-censored
and truncated rows are drawn as they are.

The interval is the percentile interval (Efron & Tibshirani 1993, ch.
13; Davison & Hinkley 1997, section 5.2), each level read at the
``(n + 1) p``-th smallest refit
(:data:`surpyval.utils.linalg.BOOTSTRAP_QUANTILE_METHOD`).

Edges, each by the textbook definition:

- a refit whose likelihood has no finite maximum is kept, as it is a
  draw of the estimator: in a bound on a parameter, a covariate
  coefficient it ran off in enters at its limit (:func:`at_limit`,
  #1683), where the linear predictor ran off (separation); where
  another parameter ran off, the refit has no value of any and is left
  out of the bound (#1684); a function of the parameters is of the refit
  as returned;
- a refit that raises is left out, and the count said in one warning;
- fewer than 2 usable refits give ``nan``, with a warning;
- where every kept refit is of one and the same resample (two units, of
  which only the draw of both can be fitted, #2505), they are one refit,
  counted as one, so the bounds are ``nan``: there is no spread to read, not
  one of 0. This is told by the units drawn, not by the refits or the bound:
  refits of different resamples can rightly agree;
- a value that more than half of the kept refits leave undefined (``nan``,
  whatever the reason) has its bound refused, ``nan``, with a warning
  (:func:`past_half`, #1752): its percentile end would come from a
  minority of the resamples;
- a degenerate resample (one unit drawn every time, say) goes to the
  fitter like any data, which decides;
- a bootstrap distribution with no spread gives a point interval;
- where every refit is strictly on one side of the estimate the interval
  cannot hold the estimate, and a warning says so, with the count (the
  percentile bootstrap of an extreme order statistic is inconsistent:
  Bickel & Freedman 1981, section 6; #1585).

:func:`bootstrap_draws` runs the loop; each model says what a resample is
and how to refit it with a :class:`Resampling`.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import islice
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr, ndtri

from surpyval.utils.linalg import bootstrap_quantile, percentile_bounds
from surpyval.utils.no_maximum import (
    AT_A_MAXIMUM,
    FAILED_SHARE,
    BootstrapRefitWarning,
    NoFiniteMaximumError,
    describe_causes,
    fit_anyway,
    likelihood_maximum,
    noting_local_maxima,
    ordinary_maximum,
    refit_cause,
    warn_bootstrap_refits,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.wald_maximum import wald_is_nan
from surpyval.utils.warnings import (
    caller_stacklevel,
    collecting_warnings,
    ignoring_warnings,
)

#: What a refit that raises is left out for (any other error propagates).
REFIT_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    RuntimeError,
    ArithmeticError,
    np.linalg.LinAlgError,
)


def check_n_boot(n_boot: Any) -> int:
    """``n_boot`` as an int, or a ``ValueError`` naming it.

    At least 2: one refit has no spread.

    Examples
    --------
    >>> from surpyval._bootstrap import check_n_boot
    >>> check_n_boot(200)
    200
    """
    if (
        isinstance(n_boot, bool)
        or not isinstance(n_boot, (int, np.integer))
        or n_boot < 2
    ):
        raise ValueError(
            "'n_boot' must be a positive integer of at least 2 (the number "
            "of bootstrap refits; 1000 or more is usual, and a few hundred "
            "give rough bounds); got {!r}".format(n_boot)
        )
    return int(n_boot)


def check_refits(n_boot: Any, random_state: Any) -> None:
    """Refuse the ``n_boot`` and ``random_state`` that
    :func:`bootstrap_draws` refuses, as it does, with nothing drawn (not
    the global generator's seed either): for a bound that is answered
    without its refits.

    Examples
    --------
    >>> from surpyval._bootstrap import check_refits
    >>> check_refits(200, 1)
    >>> check_refits(200, -1)
    Traceback (most recent call last):
        ...
    ValueError: expected non-negative integer
    """
    check_n_boot(n_boot)
    check_seed(random_state)


def check_seed(random_state: Any) -> None:
    """Refuse a ``random_state`` that seeds no generator, as
    :func:`~surpyval.utils.rng.as_generator` does, with nothing drawn."""
    if random_state is not None:
        as_generator(random_state)


@dataclass(frozen=True)
class Resample:
    """One resample of the units.

    ``counts`` is how many times each row of the data is in it. ``drawn``
    is the draw itself: the row of each drawn unit, in the order drawn (in
    row order for a ``multinomial`` draw), or, with ``units``, the code of
    each drawn subject or cluster in the order drawn."""

    counts: npt.NDArray
    drawn: npt.NDArray


class Resampling:
    """What a case bootstrap draws from, and how it refits.

    Parameters
    ----------
    counts : array_like
        Each row's count ``n``, whole numbers.
    refit : callable
        ``refit(resample)``: the model refitted to one :class:`Resample`.
        It raises (one of ``errors``) where the resample cannot be fitted;
        that refit is left out and counted. A fit that reports
        ``maximum == "no finite maximum"`` or ``"unverified"`` is kept
        and counted.
    units : array_like, optional
        Each row's unit, coded ``0`` to ``K - 1``: a subject or cluster,
        drawn with every row it has (each row keeping its count). By
        default each of a row's ``n`` is a unit.
    multinomial : bool, optional
        Draw the rows' counts at once, as one multinomial of the ``N``
        units over the rows (probability ``n_i / N`` each), instead of
        the units one by one. The resample is the same in distribution;
        the stream of random numbers is not.
    errors : tuple of exception types, optional
        What a failed refit raises.
    refit_many : callable, optional
        ``refit_many(resamples)``: for a list of them, what ``refit`` would
        return for each, worked out together, or ``None`` for one that
        ``refit`` is to be asked for. It raises nothing.
    """

    def __init__(
        self,
        counts: npt.ArrayLike,
        refit: Callable[[Resample], Any],
        units: npt.ArrayLike | None = None,
        multinomial: bool = False,
        errors: tuple[type[BaseException], ...] = REFIT_ERRORS,
        refit_many: Callable[[list], list] | None = None,
    ) -> None:
        n = np.asarray(counts)
        if n.ndim != 1 or n.size == 0:
            raise ValueError(
                "A bootstrap needs at least one row of data to resample."
            )
        if not np.all(np.isfinite(n)) or np.any(n != np.round(n)):
            raise ValueError(
                "The bootstrap resamples whole units, so the counts 'n' "
                "must be whole numbers; got fractional counts. Pass "
                "sampling weights as 'w', or use a bound that needs no "
                "refits, where the model offers one."
            )
        self.counts: npt.NDArray = n.astype(np.int64)
        self.refit = refit
        self.refit_many = refit_many
        self.units: npt.NDArray | None = (
            None if units is None else np.asarray(units, dtype=np.int64)
        )
        self.multinomial = multinomial
        self.errors = errors
        self._ends = np.cumsum(self.counts)

    def draw(self, rng: np.random.Generator) -> Resample:
        """One resample: the units drawn with replacement."""
        counts = self.counts
        if self.units is not None:
            codes = self.units
            k = int(codes.max()) + 1
            drawn = rng.integers(0, k, size=k)
            times = np.bincount(drawn, minlength=k)
            return Resample(counts * times[codes], drawn)
        total = int(self._ends[-1])
        if self.multinomial:
            n = rng.multinomial(total, counts / total)
            return Resample(n, np.repeat(np.arange(counts.size), n))
        rows = np.searchsorted(
            self._ends, rng.integers(0, total, size=total), side="right"
        )
        return Resample(np.bincount(rows, minlength=counts.size), rows)


def _refitted(
    rs: Resampling | Simulation, resamples: Iterator[Any]
) -> Iterator[tuple[Any, Any]]:
    """Each of ``resamples`` with its refit, where ``rs`` works out many
    together (``refit_many``), or ``None``: as many at a time as keep the
    counts of their rows within ``_TOGETHER`` numbers."""
    many = getattr(rs, "refit_many", None)
    if many is None:
        for resample in resamples:
            yield resample, None
        return
    size = max(1, _TOGETHER // rs.counts.size)  # type: ignore[union-attr]
    while block := list(islice(resamples, size)):
        with ignoring_warnings(), np.errstate(all="ignore"):
            fits = many(block)
        yield from zip(block, fits)


#: The counts of the resamples refitted together: some 8 MB
_TOGETHER = 1_000_000


class Simulation:
    """What a parametric bootstrap draws, and how it refits: each draw a
    data set simulated from the fitted model, refitted as the data were
    (Efron and Tibshirani 1993, section 6.5; Davison and Hinkley 1997,
    section 2.2). :func:`bootstrap_draws` runs it as it runs a
    :class:`Resampling`, so the two bootstraps share one loop, one
    refusal of a failed refit and one warning.

    The draws are of the model, not of the data's units: the bound is
    conditional on the fitted model being the one that made the data
    (its family and the design of the observation), and it is the
    bootstrap for data with no independent units to resample, one series
    of events (Davison and Hinkley 1997, section 8.2).

    Parameters
    ----------
    simulate : callable
        ``simulate(rng)``: one data set from the fitted model, by the
        generator ``rng``.
    refit : callable
        ``refit(data)``: the model refitted to one simulated data set. It
        raises (one of ``errors``) where the data cannot be fitted (too
        few events, say); that draw is left out and counted. A draw for
        which ``simulate`` raises one of ``errors`` (a data set the
        fitted model cannot make) is left out and counted the same way.
        The bound is then conditional on the data set being made and the
        refit existing, said with the counts in the one warning.
    errors : tuple of exception types, optional
        What a failed refit raises.

    Examples
    --------
    The parametric bootstrap of a Poisson count's mean (one count, 7):
    each draw a Poisson(7) count, its own estimate.

    >>> import numpy as np
    >>> from surpyval._bootstrap import Simulation, bootstrap_draws
    >>> sim = Simulation(lambda rng: rng.poisson(7.0), float)
    >>> fits = bootstrap_draws(sim, None, 5, random_state=1)
    >>> len(fits.fits), fits.failed
    (5, 0)
    """

    def __init__(
        self,
        simulate: Callable[[np.random.Generator], Any],
        refit: Callable[[Any], Any],
        errors: tuple[type[BaseException], ...] = REFIT_ERRORS,
    ) -> None:
        self.simulate = simulate
        self.refit = refit
        self.errors = errors

    def draw(self, rng: np.random.Generator) -> Any:
        """One simulated data set."""
        return self.simulate(rng)


@dataclass
class Refits:
    """The refits of one bootstrap: what each kept refit gave, and how
    many of the ``n_boot`` were kept short of a verified maximum or left
    out."""

    n_boot: int
    #: ``g`` of each kept refit, one row each (empty without ``g``).
    values: npt.NDArray
    #: Each kept refit, as ``refit`` returned it.
    fits: list
    #: Which of the ``n_boot`` resamples each kept refit is of.
    index: npt.NDArray
    #: Kept refits whose likelihood had no finite maximum (at the limit
    #: they ran to), or whose maximum was not verified.
    no_maximum: int = 0
    unverified: int = 0
    #: Resamples left out: their likelihood has no maximum at all
    #: (``NoFiniteMaximumError``), or the refit raised for another reason.
    no_estimate: int = 0
    failed: int = 0
    #: Why the ``failed`` refits were left out: each :func:`refit_cause`
    #: with its count.
    causes: dict = field(default_factory=dict)
    #: Kept refits at a maximum on the boundary of the model's support
    #: (``no_maximum.ordinary_maximum``).
    held: int = 0
    #: Kept refits at an ordinary peak that is not the highest point of the
    #: likelihood, of the models whose refits say so
    #: (``no_maximum.noting_local_maxima``: not distributions and their
    #: regressions).
    local: int = 0
    #: How many refits were kept, where all of them (one can be all) were of
    #: one resample:
    #: ``values``, ``fits`` and ``index`` then hold the first alone, and the
    #: other counts are as drawn. 0 where the resamples differ.
    of_one: int = 0

    def warn(
        self,
        advice: str = "treat the bounds as rough, or use bounds that need "
        "no refits",
        what: str = "bounds",
        likelihood: bool = True,
        at_limit: bool | int = False,
    ) -> None:
        """The one warning about these refits, where one is due: every
        refit left out is said, with the count. For a maximum-likelihood
        model, refits with no finite maximum, and more than
        ``FAILED_SHARE`` at an unverified one, at a peak that is not the
        highest point or on the boundary of the model's support, are said too
        (:func:`surpyval.utils.no_maximum.warn_bootstrap_refits`);
        ``likelihood=False`` for an estimator with none, whose
        ``unverified`` refits are those that did not converge;
        ``at_limit`` where the caller moves a refit with no finite maximum
        onto the limit it ran to (else it is said to be kept at the
        estimate it reached), or how many of them it does so for. Where
        every kept refit is of one resample (``of_one``) the warning says
        that, and that there are no bounds."""
        if self.say_of_one(advice, what):
            return
        bad = self.no_maximum + self.no_estimate + self.unverified
        bad += self.failed + self.held + self.local
        if likelihood and (
            self.no_maximum
            or self.no_estimate
            or bad > FAILED_SHARE * self.n_boot
        ):
            warn_bootstrap_refits(
                self.n_boot,
                no_maximum=self.no_maximum,
                no_estimate=self.no_estimate,
                unverified=self.unverified,
                held=self.held,
                local=self.local,
                failed=self.failed,
                advice=advice,
                what=what,
                causes=self.causes,
                at_limit=at_limit,
            )
            return
        left_out = self.failed + self.no_estimate
        unsettled = 0 if likelihood else self.unverified
        if not (left_out or unsettled):
            return
        parts = []
        if left_out:
            why = describe_causes(self.causes)
            if self.no_estimate:
                why = "; ".join(
                    filter(
                        None,
                        [
                            f"{self.no_estimate} had no finite maximum at "
                            "all",
                            why,
                        ],
                    )
                )
            parts.append(
                f"{left_out} of the {self.n_boot} bootstrap refits failed "
                f"and {'was' if left_out == 1 else 'were'} left out ({why}), "
                f"so the {what} are from the other {self.n_boot - left_out}"
            )
        if unsettled:
            parts.append(
                f"{unsettled} of the {self.n_boot} bootstrap refits did not "
                "converge and are kept at their last estimate"
            )
        warnings.warn(
            BootstrapRefitWarning(
                "; ".join(parts) + f". The data barely determine the "
                f"estimate: {advice}.",
                n_boot=self.n_boot,
                no_estimate=self.no_estimate,
                unverified=self.unverified,
                failed=self.failed,
            ),
            stacklevel=caller_stacklevel(),
        )

    def say_of_one(self, advice: str = "", what: str = "bounds") -> bool:
        """The warning where every kept refit is of one resample, with what
        ``advice`` offers besides treating the bounds as rough, and whether
        that is so. (:meth:`warn` begins with it; for a caller that counts
        its refits in words of its own.)"""
        _OF_ONE.set(bool(self.of_one))
        if not self.of_one:
            return False
        left_out, kept = self.failed + self.no_estimate, self.of_one
        why = "every resample drew the same units"
        if left_out:
            others = (
                "resample could not be fitted and was"
                if left_out == 1
                else f"{left_out} of the {self.n_boot} resamples could not be "
                "fitted and were"
            )
            why = f"the other {others} left out"
        if kept == 1:
            what_is = (
                "only one refit could be used, and bounds need at least 2"
            )
        else:
            what_is = (
                f"{'both' if kept == 2 else f'all {kept}'} refits that could "
                "be used are of one and the same resample, and so are the "
                "same fit"
            )
        # (there are no bounds to treat as rough, or to compare)
        use = _AS_ROUGH.sub("", advice).strip(" ;.")
        use = use.replace("compare them with", "use")
        use = use[:1].upper() + use[1:] + ". " if use else ""
        # (of a handful of resamples all can be the same by chance)
        more = "More units"
        if self.n_boot < 20 or kept == 1:
            more += ", or a larger n_boot,"
        nan = {
            "bounds": "the bounds are nan",
            "interval": "the interval is nan",
        }.get(what, f"there is no telling the {what}")
        warnings.warn(
            BootstrapRefitWarning(
                "The bootstrap says nothing of the uncertainty here, and "
                f"{nan}: {what_is} ({why}). {use}{more} would give resamples "
                "that differ.",
                n_boot=self.n_boot,
                no_maximum=self.no_maximum,
                no_estimate=self.no_estimate,
                unverified=self.unverified,
                failed=self.failed,
                held=self.held,
                local=self.local,
            ),
            stacklevel=caller_stacklevel(),
        )
        return True


#: What a caller's advice says of bounds that are there.
_AS_ROUGH = re.compile(
    r"treat the \w+ as rough(, or|, and|;|\.)?"
    r"|their spread is a rough guide to its uncertainty"
)

#: Whether the refits last warned of were all of one resample, which has said
#: why there is no bound: what a single refit, the refits past half and the
#: jackknife would say besides is left out.
_OF_ONE: ContextVar[bool] = ContextVar(
    "surpyval_refits_of_one_resample", default=False
)


def bootstrap_draws(
    rs: Resampling | Simulation,
    g: Callable[[Any], Any] | None,
    n_boot: Any,
    random_state: Any,
    point: bool = False,
) -> Refits:
    """``g`` of the model refitted to each of ``n_boot`` resamples of its
    units (see the module docstring), or, with a :class:`Simulation`, to
    each of ``n_boot`` data sets simulated from the fit (the parametric
    bootstrap); with ``g=None``, the refits alone.

    The refits' own warnings are held back: the caller says what happened
    to them once (:meth:`Refits.warn`). Refits that are all of one resample
    are counted as one (``Refits.of_one``), unless ``point`` says that the
    caller sees to them itself, with a warning of its own (a probability of
    0 or 1, #1632; the MCF of a single item).

    Examples
    --------
    The bootstrap of the mean of three values, by the units drawn one by
    one:

    >>> import numpy as np
    >>> from surpyval._bootstrap import Resampling, bootstrap_draws
    >>> x = np.array([1.0, 2.0, 6.0])
    >>> rs = Resampling([1, 1, 1], lambda r: x[r.drawn])
    >>> fits = bootstrap_draws(rs, np.mean, 4, random_state=1)
    >>> fits.values.shape, fits.failed
    ((4,), 0)
    """
    n_boot = check_n_boot(n_boot)
    rng = as_generator(random_state)
    _OF_ONE.set(False)
    values, fits, index = [], [], []
    no_maximum = unverified = held = local = 0
    no_estimate = failed = 0
    causes: dict = {}
    simulated = isinstance(rs, Simulation)
    #: How often each unit is in the kept resamples, while it is always so
    units: npt.NDArray | None = None
    differ = simulated or point
    # (a case resample is drawn outside the guard, so an error in drawing it
    # is raised)
    drawn = (None if simulated else rs.draw(rng) for _ in range(n_boot))
    for b, (resample, fit) in enumerate(_refitted(rs, drawn)):
        try:
            with (
                ignoring_warnings(),
                np.errstate(all="ignore"),
                fit_anyway(),
                noting_local_maxima() as said,
            ):
                # (a simulated data set that cannot be made is left out and
                # counted as a refit that fails is)
                if simulated:
                    resample = rs.draw(rng)
                if fit is None:
                    fit = rs.refit(resample)
                value = None if g is None else g(fit)
        except NoFiniteMaximumError:
            no_estimate += 1
            continue
        except rs.errors as err:
            failed += 1
            cause = refit_cause(err)
            causes[cause] = causes.get(cause, 0) + 1
            continue
        state = getattr(fit, "maximum", None)
        no_maximum += state == "no finite maximum"
        unverified += state == "unverified"
        reached = likelihood_maximum(fit)
        at_one = reached in AT_A_MAXIMUM
        on_edge = at_one and not ordinary_maximum(fit)
        held += on_edge
        local += reached == "local maximum" and bool(said) and not on_edge
        if g is not None:
            values.append(np.asarray(value, dtype=float))
        fits.append(fit)
        index.append(b)
        if not differ:
            if units is None:
                units = resample.counts
            differ = not np.array_equal(units, resample.counts)
    of_one = 0 if differ else len(fits)
    if of_one:
        values, fits, index = values[:1], fits[:1], index[:1]
    return Refits(
        n_boot,
        np.array(values, dtype=float),
        fits,
        np.asarray(index, dtype=int),
        int(no_maximum),
        int(unverified),
        no_estimate,
        failed,
        causes,
        int(held),
        int(local),
        of_one,
    )


def keep_last(kept: dict, key: Any, value: Any, most: int) -> None:
    """Put ``value`` in ``kept`` under ``key``, and the oldest out so that it
    holds no more than ``most``. Threads can share ``kept``: its keys are
    read in one step, not one after another while another thread changes it,
    and one that is gone already is passed over.

    Examples
    --------
    >>> from surpyval._bootstrap import keep_last
    >>> kept = {}
    >>> for k in range(5):
    ...     keep_last(kept, k, str(k), 3)
    >>> kept
    {2: '2', 3: '3', 4: '4'}
    """
    kept[key] = value
    keys = list(kept)
    for old in keys[: max(len(keys) - most, 0)]:
        kept.pop(old, None)


def array_bytes(held: Any) -> int:
    """The bytes of every array within ``held`` (an object, or a list or
    dictionary of them), each counted once: about what it takes to keep it.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval._bootstrap import array_bytes
    >>> x = np.zeros(100)
    >>> array_bytes({"x": x, "again": [x], "part": x[:10]})
    800
    """
    total, seen, todo = 0, set(), [held]
    while todo:
        one = todo.pop()
        if isinstance(one, np.ndarray) and isinstance(one.base, np.ndarray):
            one = one.base
        if id(one) in seen:
            continue
        seen.add(id(one))
        if isinstance(one, np.ndarray):
            total += one.nbytes
        elif isinstance(one, dict):
            todo.extend(one.values())
        elif isinstance(one, (list, tuple)):
            todo.extend(one)
        elif not isinstance(one, type) and hasattr(one, "__dict__"):
            todo.extend(vars(one).values())
    return total


def at_limit(params: npt.ArrayLike, runaway: npt.ArrayLike) -> npt.NDArray:
    """``params`` with each coefficient in ``runaway`` at its limit: the
    infinity on the side it ran to (the sign of the value its search
    stopped at). Where the likelihood has no finite maximum the estimate
    is that limit, not the point the search stopped at, which depends on
    the search's tolerance (Albert & Anderson 1984; Heinze & Schemper
    2001, for the Cox model).

    Examples
    --------
    >>> from surpyval._bootstrap import at_limit
    >>> at_limit([0.3, -17.2, 16.8], [1, 2])
    array([ 0.3, -inf,  inf])
    """
    out = np.array(params, dtype=float)
    idx = np.asarray(runaway, dtype=int)
    out[idx] = np.copysign(np.inf, out[idx])
    return out


def bootstrap_covariance(
    draws: npt.ArrayLike, names: list | None = None
) -> npt.NDArray:
    """The covariance of the refits ``draws`` (one a row; a row of
    ``nan`` is a refit that failed, left out). A coefficient with a refit
    at an infinite limit has an infinite bootstrap variance: ``inf`` on
    the diagonal, ``nan`` off it, said in one warning with the count.
    Fewer than 2 usable refits give ``nan``.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np
    >>> from surpyval._bootstrap import bootstrap_covariance
    >>> draws = np.array([[1.0, 0.0], [2.0, -np.inf], [3.0, 1.0]])
    >>> with warnings.catch_warnings():
    ...     warnings.simplefilter("ignore")
    ...     bootstrap_covariance(draws)
    array([[ 1., nan],
           [nan, inf]])
    """
    rows = np.atleast_2d(np.asarray(draws, dtype=float))
    usable: npt.NDArray = rows[~np.all(np.isnan(rows), axis=1)]
    p = usable.shape[1]
    cov = np.full((p, p), np.nan)
    if usable.shape[0] < 2:
        return cov
    off = np.any(np.isinf(usable), axis=0)
    on = np.flatnonzero(~off)
    if on.size:
        cov[np.ix_(on, on)] = np.atleast_2d(
            np.cov(usable[:, on], rowvar=False)
        )
    if off.any():
        cov[off, off] = np.inf
        n_limit = int(np.sum(np.any(np.isinf(usable), axis=1)))
        which = (
            [names[i] for i in np.flatnonzero(off)]
            if names is not None
            else np.flatnonzero(off).tolist()
        )
        warnings.warn(
            f"{n_limit} of the {usable.shape[0]} bootstrap refits have "
            f"coefficient(s) {which} at an infinite limit (their likelihood "
            "has no finite maximum), so the bootstrap variance of those "
            "coefficients is infinite: inf, with nan covariances. Use "
            "param_cb(method='bootstrap'), whose percentile ends read those "
            "refits as limits, or method='profile'.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return cov


#: What the one-sided refits warning names where its caller names no
#: alternative: nothing in particular, as not every model has a bound
#: that needs no refits, nor the same one (#1949).
NO_REFITS = "a bound that needs no refits, where the model offers one"


#: The bounds that need no refits which the call in progress takes
#: (``taking``), or ``None`` where no caller said.
_TAKES: ContextVar[tuple[str, ...] | None] = ContextVar(
    "surpyval_bound_methods_taken", default=None
)


@contextmanager
def taking(kinds: tuple[str, ...]) -> Iterator[None]:
    """Within it, a warning names only the bounds in ``kinds``: those the
    bound the user called takes, where it asks one of its parts for the
    bound. (A cause's own probability-plotting fit has a pivotal bound,
    which the competing-risks model's ``cb`` does not take.)"""
    token = _TAKES.set(kinds)
    try:
        yield
    finally:
        _TAKES.reset(token)


def offered_alternative(
    check: Callable[[str], Any], kinds: tuple[str, ...] = ("lr", "wald")
) -> str | None:
    """The bounds that need no refits which a fit offers, as a warning
    names them (``"method='lr' or method='wald'"``), or ``None`` where it
    offers none: each of ``kinds`` that ``check`` (the model's own check
    of a bound method's ``method``, which raises ``ValueError`` on one it
    refuses) accepts, in that order, and that the call in progress takes
    (``taking``).

    >>> from surpyval._bootstrap import offered_alternative
    >>> def check(method):
    ...     if method == "lr":
    ...         raise ValueError("no likelihood-ratio bound")
    >>> offered_alternative(check)
    "method='wald'"
    """
    named = []
    takes = _TAKES.get()
    for kind in kinds:
        if takes is not None and kind not in takes:
            continue
        if kind == "wald" and wald_is_nan():
            continue
        try:
            check(kind)
        except ValueError:
            continue
        named.append(f"method={kind!r}")
    return " or ".join(named) or None


def _span(counts: npt.NDArray) -> str:
    """``"3"``, or ``"3 to 5"`` where the values' ``counts`` differ."""
    low, high = int(counts.min()), int(counts.max())
    return str(low) if low == high else f"{low} to {high}"


def _warn_one_sided(
    draws: npt.NDArray,
    estimate: npt.ArrayLike,
    nan_skip: bool = False,
    alternative: str | None = None,
    left_out: int = 0,
) -> None:
    """Warn, with the count, of the columns where every refit is strictly
    on one side of the estimate: no bootstrap interval of them holds it
    (the percentile bootstrap of an extreme order statistic is
    inconsistent: Bickel & Freedman 1981, section 6). With ``nan_skip``,
    a column's ``nan`` refits are left out, and a column with fewer than 2
    others, or more than half ``nan`` (its bound ``nan`` either way), is
    not counted; ``left_out`` more refits were left out of every column
    before the call. The count given is of the refits compared, with how
    many were left out. The warning says to use ``alternative``, the caller's
    bound that needs no refits and works on the fit; with none, it names
    nothing in particular (:data:`NO_REFITS`)."""
    est = np.broadcast_to(np.asarray(estimate, dtype=float), draws.shape[1:])
    skip = np.isnan(draws) if nan_skip else np.zeros(draws.shape, bool)
    with np.errstate(invalid="ignore"):
        sided = np.all((draws > est) | skip, axis=0) | np.all(
            (draws < est) | skip, axis=0
        )
    sided &= np.sum(~skip, axis=0) >= 2
    if nan_skip:
        # (nor is one whose bound is refused: past_half)
        sided &= ~past_half(np.sum(skip, axis=0), draws.shape[0])
    count = int(np.sum(sided))
    if count:
        out = np.sum(skip, axis=0)[sided] + left_out
        total = draws.shape[0] + left_out
        note = cause = ""
        if out.max():
            note = (
                f" with a value ({_span(out)} of the {total} had none and "
                f"{'was' if out.max() == 1 else 'were'} left out)"
            )
            cause = ", or the refits left out"
        warnings.warn(
            f"In {count} of {est.size} values, every one of the "
            f"{_span(total - out)} bootstrap refits{note} is strictly on "
            "one side of the estimate, so the bootstrap interval does not "
            "hold it: the bootstrap of this estimate is not reliable there "
            "(an estimate at the edge of the data, such as an extreme order "
            f"statistic{cause}). Use {alternative or NO_REFITS}.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


#: What a bound refused past half points to where its caller names no
#: method the model offers in its place.
INSTEAD = "method='wald' or method='lr', where the model offers them"


def past_half(missing: npt.ArrayLike, kept: int) -> npt.NDArray:
    """Whether more than half of the ``kept`` refits have no value
    (``missing`` of them, one count per value): the rule that refuses a
    bootstrap bound, whatever the reason the values are missing (#1752).
    Past half, a percentile (or BCa) end would be read from a minority of
    the resamples, so the interval would describe the resamples that
    happen to define the value, not the estimator. Exactly half is kept.

    >>> from surpyval._bootstrap import past_half
    >>> past_half([2, 3], 6)
    array([False, False])
    >>> past_half([4], 6)
    array([ True])
    """
    return 2 * np.asarray(missing, dtype=int) > int(kept)


#: How many refused values one warning names (the rest it counts).
NAMED = 20


def warn_past_half(
    missing: npt.ArrayLike,
    kept: int,
    n_values: int,
    instead: str = INSTEAD,
    names: Any = None,
) -> None:
    """One :class:`~surpyval.utils.no_maximum.BootstrapRefitWarning` for
    the values whose bootstrap bounds :func:`past_half` refuses: each
    value, by ``names`` (one per value refused; by default its index in
    the ``n_values`` asked for), with the count of the ``kept`` refits
    that lack it (``missing``), why, and what to use (``instead``)."""
    missing = np.atleast_1d(np.asarray(missing, dtype=int))
    if not missing.size or _OF_ONE.get():
        return
    if n_values == 1 and missing.size == 1:
        on = "" if names is None else f" on {np.ravel(names)[0]}"
        head = (
            f"The bootstrap bound{on} is refused (nan): "
            f"{missing[0]} of the {kept} kept refits lack it, more than "
            "half"
        )
    else:
        if names is None:
            names = [f"index {i}" for i in range(missing.size)]
        names = [str(name) for name in np.ravel(np.asarray(names, object))]
        each = [
            f"{name} ({k} of {kept})"
            for name, k in zip(names[:NAMED], missing[:NAMED])
        ]
        more = missing.size - NAMED
        head = (
            f"The bootstrap bounds of {missing.size} of the {n_values} "
            "values are refused (nan), each lacking in more than half of "
            f"the {kept} kept refits: {', '.join(each)}"
            + (f", and {more} more" if more > 0 else "")
        )
    warnings.warn(
        BootstrapRefitWarning(
            f"{head}. A percentile end read from the others would come "
            f"from a minority of the resamples. Use {instead}.",
            n_boot=kept,
        ),
        stacklevel=caller_stacklevel(),
    )


def refuse_past_half(
    draws: npt.ArrayLike,
    cb: npt.ArrayLike,
    bound: str,
    instead: str = INSTEAD,
    estimate: npt.ArrayLike | None = None,
    names: Any = None,
) -> npt.NDArray:
    """``cb`` (the bounds of each column of ``draws``, one refit a row),
    with the bound of each value :func:`past_half` refuses set to ``nan``,
    said in one warning (:func:`warn_past_half`), each value named by
    ``names`` (one per column, flattened; by default its index). A value
    whose ``estimate`` is ``nan`` (a coefficient the model itself does not
    estimate) is no refit's to lack: the rule leaves it alone."""
    draws = np.asarray(draws, dtype=float)
    cb = np.asarray(cb, dtype=float)
    missing = np.sum(np.isnan(draws), axis=0)
    refused = past_half(missing, draws.shape[0])
    if estimate is not None:
        own = np.isnan(np.asarray(estimate, dtype=float))
        refused &= ~np.broadcast_to(own, refused.shape)
    if not refused.any():
        return cb
    if names is not None:
        names = list(
            np.ravel(np.asarray(names, dtype=object))[refused.ravel()]
        )
    elif refused.ndim:
        names = [
            f"index {w[0]}" if len(w) == 1 else f"index {tuple(w)}"
            for w in np.argwhere(refused).tolist()
        ]
    warn_past_half(
        missing[refused], draws.shape[0], refused.size, instead, names
    )
    mask = refused[..., None] if bound == "two-sided" else refused
    return np.where(mask, np.nan, cb)


#: The levels at which the end-refits warning speaks of a bound between
#: the most extreme two refits too: ``alpha_ci`` of 0.01 and below (99%
#: and above), with room for ``1 - 0.99``.
_END_ALPHA = 0.01 * (1.0 + 1e-9)

#: The position, counted from an end refit's 1, up to which a level is read
#: at that refit, with room for rounding (``40 * 0.025``).
_RESOLVED = 1.0 + 1e-9


#: What the end-refits warnings held in the block in progress
#: (``one_end_warning``) have to say, or ``None`` outside one.
_ENDS: ContextVar[list | None] = ContextVar(
    "surpyval_end_refits", default=None
)


class one_end_warning:
    """A block that reads several bounds for one call: the warnings of
    :func:`warn_end_refits` inside it are held, and the worst (the bound
    the furthest past its refits) said once, as it ends."""

    def __enter__(self) -> None:
        self._token = _ENDS.set([])

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        held = _ENDS.get()
        _ENDS.reset(self._token)
        if held and exc_type is None:
            _say_end_refits(*min(held, key=lambda h: (h[0] + 1) * h[1]))


def _say_end_refits(
    n: int, tail: float, alpha_ci: float, end: str = "each end"
) -> None:
    outer = _ENDS.get()
    if outer is not None:
        outer.append((n, tail, alpha_ci, end))
        return
    # (rounded first: 10 / 0.005 may come out a hair above 2000)
    need = math.ceil(round(10.0 / tail, 6))
    warnings.warn(
        f"{n} bootstrap refits are few for a bound at "
        f"{100.0 * (1.0 - alpha_ci):.14g}%: {end} rests on the most "
        "extreme one or two of them, so it moves from one random_state to "
        "another, and at higher levels it stops growing at the most "
        f"extreme refit. Use a larger n_boot: n_boot={need} leaves about "
        "ten refits beyond each end.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def warn_end_refits(
    draws: npt.ArrayLike,
    alpha_ci: float,
    bound: str,
    nan_skip: bool = False,
    default_rule: bool = False,
    levels: npt.NDArray | None = None,
) -> None:
    """Warn where a bootstrap bound rests on the most extreme refit or two
    at its end. With ``n`` the refits (rows of ``draws``) and ``tail``
    ``alpha_ci / 2`` for a two-sided bound, ``alpha_ci`` for a one-sided
    one:

    - at a level of 99% or above, where ``(n + 1) tail < 2`` (#1907);
    - below it, where ``(n + 1) tail <= 1``: the level is as fine as the
      refits resolve or finer, so the bound is the most extreme refit. A
      two-sided 95% bound is, from fewer than 40 refits.

    A BCa bound is judged at its nominal level too; below 99% it must also
    be read at the most extreme refit, by its own ``levels`` (one row an
    end, one column a value), which its corrections move.

    ``n`` is the fewest refits any column's bound is read from: with
    ``nan_skip`` a column's ``nan`` refits are left out, and one refused
    for them (:func:`past_half`) is not counted; without it a column with
    a ``nan`` refit has no bound, and is not counted either. Nor is one
    where every refit gives the same value (a survival of 1 before the
    first failure), which has no end to rest on.
    ``default_rule`` is for bounds read by ``np.quantile``'s default, at
    ``(n - 1) p`` from the first refit, which are between the first two
    where ``(n - 1) tail < 1`` (and so wherever the rule below 99% holds).

    Below 99% it says nothing of a bound between the most extreme two: the
    default ``n_boot`` is enough there.

    Examples
    --------
    >>> import warnings
    >>> import numpy as np
    >>> from surpyval._bootstrap import warn_end_refits
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     warn_end_refits(np.arange(200.0), 0.05, "two-sided")
    ...     warn_end_refits(np.arange(200.0), 0.01, "two-sided")
    >>> print(caught[0].message)  # doctest: +NORMALIZE_WHITESPACE
    200 bootstrap refits are few for a bound at 99%: each end rests on the
    most extreme one or two of them, so it moves from one random_state to
    another, and at higher levels it stops growing at the most extreme
    refit. Use a larger n_boot: n_boot=2000 leaves about ten refits beyond
    each end.
    >>> len(caught)
    1
    """
    draws = np.asarray(draws, dtype=float)
    kept = draws.shape[0]
    if kept < 2:
        return
    tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
    high = alpha_ci <= _END_ALPHA
    if not high and (kept / 2.0 + 1.0) * tail > _RESOLVED:
        # (enough refits even with half of them left out, the most a
        # bound is read without)
        return
    missing = np.sum(np.isnan(draws), axis=0)
    read = ~past_half(missing, kept) if nan_skip else missing == 0
    # (a value every refit agrees on is its own bound at any level)
    read = read & (np.fmin.reduce(draws) < np.fmax.reduce(draws))
    end = "each end"
    if levels is not None and not high:
        at = (kept + 1) * np.asarray(levels, dtype=float)
        at_end = (at <= _RESOLVED) | (at >= kept + 1 - _RESOLVED)
        read = read & np.any(at_end, axis=0)
        if not np.all(at_end[:, read]):
            end = "an end"
    left = np.atleast_1d(kept - missing)[np.atleast_1d(read)]
    left = left[left >= 2]
    if not left.size:
        return
    n = int(left.min())
    if not high:
        few = (n + 1) * tail <= _RESOLVED
    elif default_rule:
        few = (n - 1) * tail < 1.0
    else:
        few = (n + 1) * tail < 2.0
    if few:
        _say_end_refits(n, float(tail), float(alpha_ci), end)


def percentile_interval(
    draws: npt.ArrayLike,
    alpha_ci: float,
    bound: str = "two-sided",
    estimate: npt.ArrayLike | None = None,
    nan_skip: bool = False,
    instead: str = INSTEAD,
    names: Any = None,
    alternative: str | None = None,
    left_out: int = 0,
    read: npt.NDArray | None = None,
) -> npt.NDArray:
    """The percentile bootstrap interval of ``draws`` (one refit a row):
    the ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` levels for a two-sided
    bound (stacked on a last axis of 2), ``alpha_ci`` for ``"lower"`` and
    ``1 - alpha_ci`` for ``"upper"``, each the ``(n + 1) p``-th smallest
    refit (Davison & Hinkley 1997, section 5.2.2).

    Fewer than 2 refits give ``nan``, with a warning. Given the
    ``estimate`` (one per column), a warning counts the columns where
    every refit is strictly on one side of it, so that the interval
    cannot hold it, and says to use ``alternative`` (the caller's bound
    that needs no refits and works on the fit; by default it names none in
    particular). A column with a ``nan`` refit is ``nan``; with
    ``nan_skip=True`` its ``nan`` refits are left out instead (a value a
    refit does not define, such as a curve past the refit's last
    determined time), and a column left with fewer than 2 is ``nan``; so
    is one more than half of whose refits are ``nan`` (:func:`past_half`),
    said in one warning that names each (by ``names``, one per column,
    else its index) and points to ``instead``. ``left_out`` is how many
    refits the caller left out of ``draws`` for having no value, for the
    warning's count. ``read`` marks the columns whose bound the caller
    gives (all, by default): no other is warned of as resting on its most
    extreme refit (:func:`warn_end_refits`).

    Examples
    --------
    Every resample of three values, each mean once per way of drawing it:
    the 27 draws of the bootstrap of a mean, enumerated.

    >>> import itertools
    >>> import numpy as np
    >>> from surpyval._bootstrap import percentile_interval
    >>> x = [1.0, 2.0, 6.0]
    >>> means = [np.mean(d) for d in itertools.product(x, repeat=3)]
    >>> percentile_interval(means, 0.5)
    array([1.66666667, 4.33333333])
    """
    draws = np.asarray(draws, dtype=float)
    if draws.shape[0] < 2:
        if not (draws.shape[0] == 1 and _OF_ONE.get()):
            warnings.warn(
                f"Only {draws.shape[0]} bootstrap refit"
                f"{'' if draws.shape[0] == 1 else 's'} could be used, and a "
                "percentile interval needs at least 2, so the bounds are nan. "
                "Use more data, a larger n_boot, or bounds that need no "
                "refits.",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        shape = (
            draws.shape[1:] if estimate is None else np.shape(estimate)
        ) + ((2,) if bound == "two-sided" else ())
        return np.full(shape, np.nan)
    if estimate is not None:
        _warn_one_sided(draws, estimate, nan_skip, alternative, left_out)
    warn_end_refits(
        draws if read is None else draws[:, read], alpha_ci, bound, nan_skip
    )
    out = np.asarray(percentile_bounds(draws, alpha_ci, bound, nan_skip))
    if nan_skip:
        few = np.sum(~np.isnan(draws), axis=0) < 2
        out = np.where(
            few[..., None] if bound == "two-sided" else few, np.nan, out
        )
        out = refuse_past_half(draws, out, bound, instead, estimate, names)
    return out


def jackknife_fits(rs: Resampling) -> list:
    """The model refitted with one unit left out, for each unit the
    bootstrap draws: ``[(fit, weight), ...]``, one per distinct
    leave-one-out refit. Without ``units``, each row of count ``n`` stands
    for its ``n`` units, whose removals are the same refit (weight ``n``);
    with ``units``, each subject or cluster is left out once (weight 1).
    A refit that raises (one of ``rs.errors``) is left out, and the count
    said in one warning."""
    counts = rs.counts
    leave: list = []
    if rs.units is None:
        for i in np.flatnonzero(counts):
            n = counts.copy()
            n[i] -= 1
            drawn = np.repeat(np.arange(n.size), n)
            leave.append((Resample(n, drawn), float(counts[i])))
    else:
        codes = rs.units
        k = int(codes.max()) + 1
        for j in range(k):
            others = np.setdiff1d(np.arange(k), [j])
            leave.append((Resample(counts * (codes != j), others), 1.0))
    out = []
    causes: dict = {}
    no_estimate = 0
    together = _refitted(rs, (each for each, _ in leave))
    for (_, weight), (resample, fit) in zip(leave, together):
        try:
            with (
                ignoring_warnings(),
                np.errstate(all="ignore"),
                fit_anyway(),
            ):
                if fit is None:
                    fit = rs.refit(resample)
                out.append((fit, weight))
        except NoFiniteMaximumError:
            no_estimate += 1
        except rs.errors as err:
            cause = refit_cause(err)
            causes[cause] = causes.get(cause, 0) + 1
    failed = len(leave) - len(out)
    if failed and not _OF_ONE.get():
        why = [f"{no_estimate} had no finite maximum at all"] * bool(
            no_estimate
        ) + [describe_causes(causes)] * bool(causes)
        warnings.warn(
            BootstrapRefitWarning(
                f"{failed} of the {len(leave)} jackknife refits (one unit "
                f"left out) failed and {'was' if failed == 1 else 'were'} "
                f"left out of the BCa acceleration ({'; '.join(why)}), "
                f"which is from the other {len(out)}. Treat the BCa bounds "
                "as rough, or use method='bootstrap', which needs no "
                "jackknife.",
                n_boot=len(leave),
                no_estimate=no_estimate,
                failed=failed - no_estimate,
            ),
            stacklevel=caller_stacklevel(),
        )
    return out


class JackknifeFits(list):
    """:func:`jackknife_fits`' refits, kept on a model for its BCa bounds,
    with what was warned when they were drawn (the count of those that
    failed), said again by :meth:`warn` each time they are used, as a
    bootstrap's kept refits are (:meth:`Refits.warn`): a bound read from
    a partial jackknife says so on every call, not only the first."""

    def __init__(self, fits: list, said: list | None = None) -> None:
        super().__init__(fits)
        #: ``(message, category)`` of each warning, in order.
        self.said: list = list(said or [])

    def warn(self) -> None:
        """Say again what was warned when the refits were drawn."""
        if _OF_ONE.get():
            return
        for message, category in self.said:
            warnings.warn(message, category, stacklevel=caller_stacklevel())


def kept_jackknife_fits(rs: Resampling) -> JackknifeFits:
    """:func:`jackknife_fits` to keep: the refits, with the warning about
    those that failed held on them rather than raised, for the caller to
    say on this and every later use (:meth:`JackknifeFits.warn`).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval._bootstrap import Resampling, kept_jackknife_fits
    >>> def mean(r):
    ...     if r.counts[0] == 0:
    ...         raise ValueError("no first value")
    ...     return np.repeat([1.0, 2.0, 6.0], r.counts).mean()
    >>> fits = kept_jackknife_fits(Resampling([1, 2, 1], mean))
    >>> len(fits), len(fits.said)
    (2, 1)
    """
    token = _OF_ONE.set(False)
    try:
        with collecting_warnings(BootstrapRefitWarning) as caught:
            fits = jackknife_fits(rs)
    finally:
        _OF_ONE.reset(token)
    return JackknifeFits(fits, [(w.message, w.category) for w in caught])


def warn_jackknife(fits: list) -> None:
    """Say again what was warned when the kept jackknife ``fits`` were
    drawn (:meth:`JackknifeFits.warn`; nothing for a plain list)."""
    if isinstance(fits, JackknifeFits):
        fits.warn()


def jackknife_draws(
    rs: Resampling, g: Callable[[Any], Any], fits: list | None = None
) -> tuple:
    """``g`` of the model refitted with one unit left out, for each unit
    the bootstrap draws (:func:`jackknife_fits`, or ``fits`` already
    drawn): ``(values, weights)``, one row per leave-one-out refit.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval._bootstrap import Resampling, jackknife_draws
    >>> x = np.array([1.0, 2.0, 6.0])
    >>> rs = Resampling([1, 2, 1], lambda r: np.repeat(x, r.counts))
    >>> values, weights = jackknife_draws(rs, np.mean)
    >>> values.round(4), weights
    (array([3.3333, 3.    , 1.6667]), array([1., 2., 1.]))
    """
    if fits is None:
        fits = jackknife_fits(rs)
    values, weights = [], []
    with ignoring_warnings(), np.errstate(all="ignore"):
        for fit, weight in fits:
            values.append(np.asarray(g(fit), dtype=float))
            weights.append(weight)
    return np.array(values, dtype=float), np.array(weights, dtype=float)


def jackknife_acceleration(
    values: npt.ArrayLike, weights: npt.ArrayLike
) -> npt.NDArray:
    """The BCa acceleration of each column of ``values`` (one
    leave-one-out estimate a row, each standing for ``weights`` units),
    by the jackknife (Efron & Tibshirani 1993, eq. 14.15):
    ``sum w d^3 / (6 (sum w d^2)^(3/2))``, ``d`` the weighted mean of the
    estimates less each. With :func:`jackknife_fits`' weights (each row
    of count ``n`` one leave-one-unit-out refit, standing for its ``n``
    units) this is the jackknife over the units. 0 where it is not
    defined: fewer than 3 units, or no spread among the estimates.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval._bootstrap import jackknife_acceleration
    >>> jackknife_acceleration([[1.0], [2.0], [6.0]], [1, 1, 1]).round(4)
    array([-0.0573])
    """
    values = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(
        (-1,) + (1,) * (values.ndim - 1)
    )
    # (the units, not the distinct rows: k events in N trials are two
    # rows of N units)
    if values.shape[0] == 0 or np.sum(w) < 3:
        return np.zeros(values.shape[1:])
    with np.errstate(all="ignore"):
        d = np.sum(w * values, axis=0) / np.sum(w) - values
        m2 = np.sum(w * d**2, axis=0)
        a = np.sum(w * d**3, axis=0) / (6.0 * m2**1.5)
    return np.where(np.isfinite(a), a, 0.0)


def bca_interval(
    draws: npt.ArrayLike,
    estimate: npt.ArrayLike,
    a: npt.ArrayLike,
    alpha_ci: float,
    bound: str = "two-sided",
    alternative: str | None = None,
    left_out: int = 0,
) -> npt.NDArray:
    """The BCa interval (Efron 1987, "Better bootstrap confidence
    intervals", JASA 82; Efron & Tibshirani 1993, ch. 14; Davison &
    Hinkley 1997, section 5.3) of each column of ``draws`` (one refit a
    row) about its ``estimate``, with acceleration ``a``
    (:func:`jackknife_acceleration`): the refits read at the levels
    ``Phi(z0 + w / (1 - a w))``, ``w = z0 + z_alpha``, each the
    ``(n + 1) p``-th smallest refit, read as :func:`percentile_interval`
    reads its levels (a refit at a limit counts at its end).

    ``z0`` is the normal quantile of the share of refits below the
    estimate, a refit equal to it counted half. Edges: the share is kept
    within half a refit of 0 and 1 (where every refit is on one side,
    ``z0`` would be infinite); where ``1 - a w`` is not positive the level
    is the end refit on that side; fewer than 2 refits give ``nan``, with
    a warning; an estimate that is ``nan`` gives ``nan``. Where every
    refit is strictly on one side of the estimate, a warning says so and
    to use ``alternative``, as :func:`percentile_interval`'s does (with
    its ``left_out``).

    Examples
    --------
    With no bias and no acceleration it is the percentile interval:

    >>> import numpy as np
    >>> from surpyval._bootstrap import bca_interval
    >>> draws = np.arange(1.0, 100.0)
    >>> bca_interval(draws, 50.0, 0.0, 0.1)
    array([ 5., 95.])
    """
    draws = np.asarray(draws, dtype=float)
    est = np.asarray(estimate, dtype=float)
    shape = est.shape
    n = draws.shape[0]
    if n < 2:
        return percentile_interval(
            draws.reshape((n,) + shape),
            alpha_ci,
            bound,
            est,
            alternative=alternative,
        )
    draws = draws.reshape(n, -1)
    m = draws.shape[1]
    est = est.reshape(-1)
    _warn_one_sided(draws, est, alternative=alternative, left_out=left_out)
    a = np.broadcast_to(np.asarray(a, dtype=float), (m,))
    tails = {
        "two-sided": [alpha_ci / 2.0, 1.0 - alpha_ci / 2.0],
        "lower": [alpha_ci],
        "upper": [1.0 - alpha_ci],
    }[bound]
    with np.errstate(invalid="ignore"):
        below = np.sum(draws < est, axis=0)
        tied = np.sum(draws == est, axis=0)
    share = np.clip((below + 0.5 * tied) / n, 0.5 / n, 1.0 - 0.5 / n)
    z0 = ndtri(share)
    ends = []
    for tail in tails:
        w = z0 + ndtri(tail)
        denom = 1.0 - a * w
        with np.errstate(divide="ignore", invalid="ignore"):
            adjusted = np.where(denom > 0, z0 + w / denom, np.sign(w) * np.inf)
        ends.append(ndtr(adjusted))
    known = ~np.isnan(est)
    warn_end_refits(
        draws[:, known],
        alpha_ci,
        bound,
        levels=np.array(ends)[:, known],
    )
    out = []
    for levels in ends:
        v = np.array(
            [bootstrap_quantile(draws[:, j], levels[j]) for j in range(m)]
        )
        out.append(np.where(np.isnan(est), np.nan, v))
    cb = np.stack(out, axis=-1) if bound == "two-sided" else out[0]
    return cb.reshape(shape + cb.shape[1:])
