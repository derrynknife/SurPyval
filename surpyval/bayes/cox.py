"""Bayesian Cox regression: proportional hazards with a piecewise-constant
baseline hazard and gamma priors on its heights.

``CoxPH.fit_bayes(x, Z, c, n, tl, strata=..., priors=...)`` comes here.

The model
---------
The hazard of a unit with covariates ``z`` is ``lambda_j exp(beta'z)``
while ``t`` is in interval ``j`` of a grid of cut points (a grid for each
stratum), and the heights have independent gamma priors, ``lambda_j ~
Gamma(a_j, b_j)``: Kalbfleisch's (1978) gamma process for the baseline's
cumulative hazard, on a grid, the textbook Bayesian Cox model (Ibrahim,
Chen and Sinha 2001, chapter 3). The coefficients have the priors every
regression's have (``Normal(0, 2.5 / sd)`` for one given none).

How it is computed
------------------
Given ``beta`` the heights are conjugate: ``lambda_j | beta ~ Gamma(a_j +
d_j, b_j + E_j(beta))``, with ``d_j`` the failures in interval ``j`` and
``E_j(beta)`` the time at risk there, each unit's weighted by its count
and ``exp(beta'z)`` (a unit with delayed entry is at risk from its
entry). So the heights integrate out in closed form, and the marginal
likelihood of ``beta`` is

.. math::
    \\prod_j \\frac{\\Gamma(a_j + d_j)}{(b_j + E_j(\\beta))^{a_j + d_j}}
    \\, \\exp\\Big(\\sum_{\\text{failures}} \\beta' z\\Big)

up to a factor free of ``beta``. The shared engines carry ``beta`` alone
(:mod:`surpyval.bayes.result`: the grid for one to three coefficients,
the Laplace approximation with its checks beyond), and the baseline is
exact gamma draws given each draw of ``beta``. There is no sampler.

The defaults, and Cox's model as their limit
--------------------------------------------
- **The grid** has a cut at every distinct time in the data (failure,
  censoring and entry times, the times ``CoxPH``'s own baseline holds).
  No unit then enters or leaves inside an interval, so ``E_j(beta)`` is
  the interval's length times Cox's risk set at its end.
- **The prior on a height** is the limit of ``Gamma(eps, eps)`` as
  ``eps`` goes to 0: flat on the log of the height, as every positive
  parameter given no prior is. An interval with no failure then drops
  out of the marginal likelihood (its height is 0, the limit of its
  posterior), and what is left is Cox's partial likelihood, exactly.
  With the default priors the posterior of ``beta`` is therefore the
  partial likelihood times the coefficients' priors, and the posterior
  mean of the baseline's cumulative hazard given ``beta`` is the
  baseline ``CoxPH.fit`` gives at ``beta``. Nothing depends on the unit
  of time or on a covariate's origin.

Ties
----
The formula above, one height for an interval's ``d`` tied failures, is
the textbook construction, and its partial likelihood is Breslow's
(``tie_method="breslow"``). The default is Efron's, as ``CoxPH.fit``'s
is: an interval with ``m`` tied failures is cut into ``m`` equal steps,
one failure in each, and the tied units' weight at risk falls by an
equal share from step to step (each of them is taken to have failed
before step ``l`` with probability ``l / m``). With ``w`` the interval's
length, ``S_R`` the risk set's sum of ``n exp(beta'z)`` and ``S_D`` the
tied failures', step ``l = 0, ..., m - 1`` has its own height, a prior
``Gamma(a_j / m, b_j)`` on its part ``h_l`` of the interval's (so that
the interval's, their sum, keeps the prior ``Gamma(a_j, b_j)``), and

.. math::
    h_l | \\beta \\sim \\Gamma\\big(a_j / m + 1,
    \\; b_j + w (S_R - \\tfrac{l}{m} S_D)\\big)

With no prior on the heights, integrating the steps out leaves the
product of ``1 / (S_R - (l / m) S_D)``: Efron's partial likelihood,
exactly, and the baseline's mean given ``beta`` is the sum of those
terms, Efron's estimate. Everything stays in closed form, and with no
tied failures the two are the same fit. Efron's is an approximation for
times grouped by rounding, not the likelihood of a model that generates
ties, here as in ``CoxPH.fit``; so is Breslow's on this grid.

``breakpoints=`` gives another grid (the model is then a
piecewise-exponential one, with the time at risk counted exactly up to
each unit's own time, whether or not others fail then: it has no ties to
handle, and ``tie_method`` is refused with it), and
``baseline_prior=`` a proper gamma process centred on a guess ``H*`` of
the baseline's cumulative hazard: an interval's cumulative hazard is
``Gamma(c dH*, c)``, with ``c`` (``baseline_strength``) the number of
units at covariates of 0, followed over the whole grid, the guess is
worth.

After the last cut
------------------
The baseline is defined on its grid. Before the first cut (time 0)
nothing has happened: survival is 1. After the last cut (the largest
time in the data, by default) every function, every draw and every
credible interval holds its value at the last cut, as ``CoxPH.fit``'s
baseline holds its last step (the maintainer's decision, 8 Dec 2026):
the fit adds no hazard where it has no data, which is a convention, not
knowledge that nothing fails there. So the hazard of a model at a point
of the posterior (``PiecewiseExponentialPH.hf``) is 0 there: ``Hf`` is
flat (the maintainer's decision, 9 Dec 2026). A quantile not reached by
the last cut is ``nan``, and a life drawn past it ``inf``. To model the
baseline further, give ``breakpoints`` that go further with a
``baseline_prior``; the baseline there is then that prior's, held after
the last of those cuts.

References
----------
- Kalbfleisch, J. D. (1978). Non-parametric Bayesian analysis of
  survival time data. Journal of the Royal Statistical Society, Series
  B, 40(2), 214-221.
- Efron, B. (1977). The efficiency of Cox's likelihood function for
  censored data. Journal of the American Statistical Association,
  72(359), 557-565.
- Ibrahim, J. G., Chen, M.-H. and Sinha, D. (2001). Bayesian Survival
  Analysis. Springer. Chapter 3, semiparametric models: the
  piecewise-constant hazard and the gamma process.
"""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from surpyval.bayes.engines.grid import weighted_quantile
from surpyval.bayes.prior import BoundPriors, PowerPrior
from surpyval.bayes.regression import (
    _NOT_HERE,
    _mle,
    coefficient_priors,
    refuse_time_varying,
)
from surpyval.bayes.result import BayesianResult, fit_target, interval_levels
from surpyval.bayes.target import Target, register_target
from surpyval.utils.no_maximum import PASSED_CHECKS
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
    paired_shape,
)
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds
from surpyval.utils.window_sums import WindowSums

#: The seed of the joint draws of the coefficients and the heights that
#: the predictive functions and intervals are formed from (as the
#: Laplace engine's draws have one): a fit's results are then the same
#: on every call. The methods that draw for the caller (``random``,
#: ``draw_models``) take ``random_state``.
SEED = 20261207
#: The joint draws.
DRAWS = 4096
#: The joint draws are fewer where a stratum's grid is so fine that
#: ``DRAWS`` of them would not fit in memory: ``draws x intervals`` is
#: kept under this, with at least ``MIN_DRAWS``.
DRAW_CELLS = 2.5e7
MIN_DRAWS = 256
#: The rows of ``exp(beta'z)`` formed at once (coefficient points times
#: units).
_CHUNK = 4e6
#: The least share of the units not yet gone that those at risk may be, by
#: weight, for their sum to be taken as a difference.
_KEPT = 1e-6
_ON = ("sf", "ff", "Hf")
#: The tie methods of the default grid.
TIES = ("efron", "breslow")

_REFUSED = {
    "w": _NOT_HERE["w"],
    "penalizer": _NOT_HERE["penalizer"].replace(
        "fit_penalised gives", "fit(..., penalizer=) gives"
    ),
    "l1_ratio": "a penalty (use fit(..., penalizer=, l1_ratio=) for the "
    "penalised maximum partial likelihood fit, or a prior on the "
    "coefficients)",
    "init": _NOT_HERE["init"],
    "fixed": "fixed (hold a coefficient with its prior: "
    "priors={'coef_0': surpyval.prior.fixed(value)})",
    "center": "centring (the fit is centred on the covariates' means "
    "inside, and every prediction is at the covariates asked for; "
    "baseline(Z=...) gives the baseline at any covariates)",
    "t": "a truncation pair t (give the entry times as tl; right "
    "truncation is not covered: use a parametric fitter's fit_bayes, "
    "such as WeibullPH.fit_bayes(x, Z, c, t=...))",
    "tr": "right truncation (use a parametric fitter's fit_bayes, such as "
    "WeibullPH.fit_bayes(x, Z, c, tr=...), or CoxPH.fit(..., tr=) for "
    "the maximum-likelihood fit)",
    "e": "causes of failure (fit one cause at a time, the others "
    "censored, for its cause-specific hazard; or use "
    "ParametricCompetingRisksRegression.fit_bayes)",
    "time_interaction": "time-varying coefficients (use fit(..., "
    "time_interaction=) for the maximum partial likelihood fit)",
    "masked": "masked causes (use fit(..., e=, masked=))",
    "tol": "a tolerance (the engines have their own checks: see the "
    "result's diagnostics)",
}

_CENSORING = (
    "CoxPH.fit_bayes takes observed (c=0) and right-censored (c=1) times, "
    "with delayed entry tl: its likelihood counts the time each unit was "
    "at risk in each interval, which a left-censored (c=-1) or "
    "interval-censored (c=2) row does not give. Use IntervalCoxPH.fit(x, "
    "Z, c) for the maximum-likelihood fit of such data with a "
    "non-parametric baseline, or a parametric fitter's fit_bayes (such as "
    "WeibullPH.fit_bayes(x, Z, c)), which takes every kind of censoring."
)


def refuse_options(what: str, options: dict) -> None:
    """Refuse the arguments of ``CoxPH.fit`` that its Bayesian fit does
    not take, each with what to do instead (as the parametric
    regressions' :func:`surpyval.bayes.regression.refuse_options`).

    Examples
    --------
    >>> from surpyval.bayes.cox import refuse_options
    >>> refuse_options("fit_bayes", {"w": [1.0, 2.0]})  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: fit_bayes does not take w: weights (the posterior of ...
    """
    for k in options:
        if k in _REFUSED:
            raise ValueError(f"{what} does not take {k}: {_REFUSED[k]}.")
    if options:
        raise ValueError(
            f"{what} does not take {', '.join(sorted(options))}. It takes "
            "the data (x, Z, c, n, tl, strata), priors, tie_method, "
            "breakpoints, baseline_prior, baseline_strength, method and "
            "importance."
        )


def _ties(tie_method: Any, breakpoints: Any) -> str | None:
    """The ties of a fit: Efron's unless Breslow's are asked for, and
    ``None`` with ``breakpoints``, where there are none to handle and
    asking for either is refused."""
    if tie_method is None:
        return "efron" if breakpoints is None else None
    if not isinstance(tie_method, str) or tie_method not in TIES:
        raise ValueError(
            "tie_method must be 'efron' (the default, as in CoxPH.fit) or "
            f"'breslow' for fit_bayes; got {tie_method!r}. For the exact "
            "and Kalbfleisch-Prentice likelihoods use the "
            'maximum-likelihood fit, CoxPH.fit(..., tie_method="exact").'
        )
    if breakpoints is not None:
        raise ValueError(
            f"tie_method={tie_method!r} was given with breakpoints. On "
            "those cuts the model is a piecewise-exponential one, whose "
            "likelihood counts each unit's time at risk up to its own "
            "time: it has no tie problem, so there is nothing for "
            "tie_method to choose. Leave tie_method out, or leave "
            "breakpoints out for Cox's model."
        )
    return tie_method


def _refuse_censoring(x: Any, c: Any) -> None:
    """Refuse left- and interval-censored rows before the
    maximum-likelihood fit (which would take them, by another
    likelihood)."""
    if c is not None:
        with ignoring_warnings():
            try:
                codes = np.asarray(c, dtype=float).ravel()
            except (TypeError, ValueError):
                codes = np.array([])
        if np.any(np.isin(codes, (-1.0, 2.0))):
            raise ValueError(_CENSORING)
    if x is not None and not hasattr(x, "x"):
        try:
            two = np.ndim(np.asarray(x, dtype=float)) == 2
        except (TypeError, ValueError):
            two = False
        if two:
            raise ValueError(_CENSORING)


# ---------------------------------------------------------------------------
# One stratum's rows on its grid
# ---------------------------------------------------------------------------
class Stratum:
    """One stratum's rows on its grid: the failures in each interval and
    what gives the time at risk there at any coefficients.

    Parameters
    ----------
    label : object
        The stratum's label (``None`` for a fit with no strata).
    x, c, n, entry : numpy.ndarray
        The rows: time, censoring code (0 or 1), count and entry time (0
        for a unit followed from the start).
    Zc : numpy.ndarray
        The rows' covariates, less the fit's centre.
    cuts : numpy.ndarray
        The grid, from its start (0) to its last cut: interval ``j`` is
        ``(cuts[j], cuts[j + 1]]``.
    a, b : numpy.ndarray
        The gamma prior of each height (at covariates of 0); 0 and 0 for
        the default, flat on the log of the height.
    efron : bool, optional
        Efron's ties: an interval with ``m`` tied failures has a height
        for each of ``m`` steps, whose sum is the interval's (see
        :mod:`surpyval.bayes.cox`). Needs a cut at every time in the
        rows. By default one height for each interval.

    Attributes
    ----------
    split : bool
        Whether any interval has more than one step.
    of : numpy.ndarray
        The interval of each step.
    shape, prior_shape : numpy.ndarray
        Each step's posterior shape given the coefficients (``A`` where
        no interval is split), and its prior's.

    Examples
    --------
    Three units, one censored at 2, on a grid with a cut at each time:

    >>> import numpy as np
    >>> from surpyval.bayes.cox import Stratum
    >>> s = Stratum(None, np.array([1.0, 2.0, 3.0]), np.array([0, 1, 0]),
    ...             np.ones(3), np.zeros(3), np.zeros((3, 1)),
    ...             np.array([0.0, 1.0, 2.0, 3.0]), np.zeros(3), np.zeros(3))
    >>> s.d
    array([1., 0., 1.])
    >>> np.exp(s.log_exposure(np.zeros((1, 1)))[0])
    array([3., 2., 1.])

    With two of them failing together at 3, Efron's second step has half
    of their weight at risk:

    >>> tied = Stratum(None, np.array([1.0, 3.0, 3.0]), np.zeros(3, int),
    ...                np.ones(3), np.zeros(3), np.zeros((3, 1)),
    ...                np.array([0.0, 1.0, 3.0]), np.zeros(2), np.zeros(2),
    ...                efron=True)
    >>> tied.of
    array([0, 1, 1])
    >>> tied.log_rates(np.zeros((1, 1)), 0.0).round(3) + 0.0
    array([[1.099, 1.386, 0.693]])
    """

    def __init__(
        self,
        label: Any,
        x: npt.NDArray,
        c: npt.NDArray,
        n: npt.NDArray,
        entry: npt.NDArray,
        Zc: npt.NDArray,
        cuts: npt.NDArray,
        a: npt.NDArray,
        b: npt.NDArray,
        efron: bool = False,
    ) -> None:
        self.label = label
        self.x = np.asarray(x, dtype=float)
        self.c = np.asarray(c, dtype=int)
        self.n = np.asarray(n, dtype=float)
        self.entry = np.asarray(entry, dtype=float)
        self.Zc = np.asarray(Zc, dtype=float)
        self.cuts = np.asarray(cuts, dtype=float)
        self.widths = np.diff(self.cuts)
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        J = self.widths.size
        event = self.c == 0
        at = np.searchsorted(self.cuts, self.x[event], side="left") - 1
        self.d = np.bincount(at, weights=self.n[event], minlength=J)[:J]
        #: Each height's posterior shape given the coefficients.
        self.A = self.a + self.d
        with np.errstate(divide="ignore"):
            self.log_b = np.log(self.b)
        # The risk set is constant between the times at which a unit
        # enters or leaves: on the fine grid of the cuts with those
        # times, a row is at risk in the fine intervals from its entry's
        # to (not including) its exit's.
        fine = np.unique(np.concatenate([self.cuts, self.x, self.entry]))
        fine = fine[(fine >= self.cuts[0]) & (fine <= self.cuts[-1])]
        self._fine_widths = np.diff(fine)
        G = self._fine_widths.size
        leave = np.searchsorted(fine, self.x)
        enter = np.searchsorted(fine, self.entry)
        # suffix sums of the rows' weights, by exit and by entry: the
        # rows in the order of leaving last, and how many leave after
        # each fine interval's start
        self._by_exit = np.argsort(-leave, kind="stable")
        self._after_exit = np.searchsorted(
            -leave[self._by_exit], -np.arange(G), side="left"
        )
        late = np.flatnonzero(enter > 0)
        self._late = late[np.argsort(-enter[late], kind="stable")]
        self._after_entry = np.searchsorted(
            -enter[self._late], -np.arange(G), side="left"
        )
        # Where a sum less that of the rows still to enter is all but
        # rounding, the rows at risk are summed on their own
        self._risk_sums = (
            WindowSums(enter, leave, G) if self._late.size else None
        )
        #: Where each interval starts on the fine grid (the same grid
        #: where the cuts are every time in the data).
        self._starts = np.searchsorted(fine, self.cuts[:-1])
        self._same = G == J
        if efron and not self._same:
            raise ValueError(
                "Efron's ties need a cut at every time in the rows "
                "(breakpoints=None)."
            )
        self._split(at, np.flatnonzero(event), efron)
        #: The key of this stratum's stream of gamma draws: its own rows
        #: as places on its grid (where each enters and leaves, its
        #: code, and the count at each), sorted. So its draws depend
        #: neither on its label, nor on its place among the strata, nor
        #: on the unit of time. Draws are combined across strata
        #: (``function_cri`` of a contrast between two strata), so two
        #: strata must not share
        #: a stream: ``CoxTarget`` adds to the key of a stratum whose
        #: rows are, place for place, another's (see ``_distinct``).
        # (counts pooled by place: a row of count 2 is two rows)
        places, at = np.unique(
            np.column_stack([leave, enter, self.c]),
            axis=0,
            return_inverse=True,
        )
        counts = np.bincount(np.ravel(at), weights=self.n)
        self.stream = int(
            zlib.crc32(places.astype(np.int64).tobytes() + counts.tobytes())
        )

    def _split(self, at: npt.NDArray, rows: npt.NDArray, efron: bool) -> None:
        """Cut each interval with ``m`` tied failures into Efron's ``m``
        steps (one step for every other interval, and for every interval
        with Breslow's ties); ``at`` is the interval of each failed row
        in ``rows``."""
        J = self.d.size
        m = np.ones(J, dtype=int)
        if efron:
            m = np.maximum(np.round(self.d), 1.0).astype(int)
        #: The steps of each interval, and where its first is.
        self.m = m
        self.first = np.cumsum(m) - m
        self.of = np.repeat(np.arange(J), m)
        self.split = self.of.size > J
        self.prior_shape = self.a[self.of] / m[self.of]
        self.shape = self.A[self.of] / m[self.of]
        if not self.split:
            return
        # the split intervals' steps, the interval of each among the
        # split ones, and the share of the tied weight gone by it; and
        # the tied rows, by interval
        self._tied = tied = np.flatnonzero(m > 1)
        self._tied_steps = np.flatnonzero(m[self.of] > 1)
        of = self.of[self._tied_steps]
        self._tied_of = np.searchsorted(tied, of)
        self._gone = (self._tied_steps - self.first[of]) / m[of]
        mine = np.isin(at, tied)
        order = np.argsort(at[mine], kind="stable")
        self._tied_rows = rows[mine][order]
        self._tied_first = np.searchsorted(at[mine][order], tied)
        self._tied_widths = self.widths[tied]

    def by_interval(self, steps: npt.NDArray) -> npt.NDArray:
        """A quantity of each step (the last axis) summed over the steps
        of each interval."""
        if not self.split:
            return steps
        out: npt.NDArray = np.add.reduceat(steps, self.first, axis=-1)
        return out

    def log_exposure(self, beta: npt.NDArray) -> npt.NDArray:
        """The log of the time at risk in each interval at rows of
        coefficients, each unit's weighted by its count and
        ``exp(beta'(z - centre))``: ``(N, p) -> (N, J)``; ``-inf`` for
        an interval no unit is at risk in."""
        return self._log_exposure(beta)[0]

    def _log_exposure(
        self, beta: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray | None]:
        """:meth:`log_exposure`, and in the same way the part of it that
        is the tied failures', in each interval Efron's ties split
        (``None`` where they split none)."""
        beta = np.atleast_2d(np.asarray(beta, dtype=float))
        N, J = len(beta), self.widths.size
        out = np.empty((N, J))
        fell = np.empty((N, self._tied_widths.size)) if self.split else None
        step = max(1, int(_CHUNK // max(len(self.x), 1)))
        for lo in range(0, N, step):
            eta = beta[lo : lo + step] @ self.Zc.T
            top = eta.max(axis=1, keepdims=True)
            w = self.n * np.exp(eta - top)
            zero = np.zeros((len(w), 1))
            risk = staying = np.concatenate(
                [zero, np.cumsum(w[:, self._by_exit], axis=1)], axis=1
            )[:, self._after_exit]
            if self._risk_sums is not None:
                risk = (
                    staying
                    - np.concatenate(
                        [zero, np.cumsum(w[:, self._late], axis=1)], axis=1
                    )[:, self._after_entry]
                )
                if np.any(risk < _KEPT * staying):
                    risk = self._risk_sums.by_time(w.T).T
            time = np.maximum(risk, 0.0) * self._fine_widths
            if not self._same:
                time = np.add.reduceat(time, self._starts, axis=1)
            with np.errstate(divide="ignore"):
                out[lo : lo + step] = top + np.log(time)
                if fell is not None:
                    tied = np.add.reduceat(
                        w[:, self._tied_rows], self._tied_first, axis=1
                    )
                    fell[lo : lo + step] = top + np.log(
                        tied * self._tied_widths
                    )
        return out, fell

    def _first_rates(
        self, beta: npt.NDArray, shift: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray | None]:
        """The log of the rate of each interval's gamma posterior, or of
        its first step's, ``(N, J)``; and what the log falls by at each
        step of the intervals Efron's ties split (``None`` where they
        split none): the rate at step ``l`` is ``1 - (l / m) share`` of
        the first's, ``share`` the tied units' share of it."""
        shift = np.asarray(shift, dtype=float).reshape(-1, 1)
        exposure, fell = self._log_exposure(beta)
        first = np.logaddexp(self.log_b - shift, exposure)
        if fell is None:
            return first, None
        # (the units that fail are at risk: a share of at most 1,
        # whatever the rounding)
        share = np.exp(np.minimum(fell - first[:, self._tied], 0.0))
        return first, np.log1p(-self._gone * share[:, self._tied_of])

    def log_rates(self, beta: npt.NDArray, shift: npt.NDArray) -> npt.NDArray:
        """The log of the rate of each step's gamma posterior given
        rows of coefficients (an interval has one step, its height, but
        where Efron's ties split it), for the height of a unit at the
        fit's centre: ``log(b_j e^{-shift} + E_j)``, ``shift =
        beta'centre`` per row."""
        first, falls = self._first_rates(beta, shift)
        if falls is None:
            return first
        out: npt.NDArray = first[:, self.of]
        out[:, self._tied_steps] += falls
        return out

    def weighed_log_rates(
        self, beta: npt.NDArray, shift: npt.NDArray
    ) -> npt.NDArray:
        """The sum over the steps of the posterior's shape times the log
        of its rate, one for each row of coefficients."""
        use = self.A > 0
        out = np.empty(len(beta))
        # (in pieces where intervals are split: there are as many steps
        # as failures, for each of the grid engine's points)
        size = max(1, int(_CHUNK // self.of.size) if self.split else len(out))
        for lo in range(0, len(out), size):
            at = slice(lo, lo + size)
            first, falls = self._first_rates(beta[at], shift[at])
            out[at] = first[:, use] @ self.A[use]
            if falls is not None:
                out[at] += falls @ self.shape[self._tied_steps]
        return out


def _cumulative(
    cuts: npt.NDArray, cum: npt.NDArray, t: npt.NDArray
) -> npt.NDArray:
    """A piecewise-linear cumulative hazard, ``cum`` at the cuts (the
    last axis, 0 at the first), at times ``t``: 0 up to the first cut,
    its value at the last cut after it (held, as ``CoxPH.fit``'s
    baseline is), ``nan`` at a missing time."""
    t = np.asarray(t, dtype=float)
    J = cuts.size - 1
    with np.errstate(invalid="ignore"):
        j = np.clip(np.searchsorted(cuts, t, side="right") - 1, 0, J - 1)
        frac = np.clip((t - cuts[j]) / (cuts[j + 1] - cuts[j]), 0.0, 1.0)
        low, high = cum[..., j], cum[..., j + 1]
        # (written so that a cut gives its own value, to the last bit)
        out = np.where(frac >= 1.0, high, low + frac * (high - low))
        out = np.where(t <= cuts[0], 0.0, out)
        out = np.where(t > cuts[-1], cum[..., -1:], out)
        return np.where(np.isnan(t), np.nan, out)


def _first_passage(
    cuts: npt.NDArray, cum: npt.NDArray, level: npt.NDArray
) -> npt.NDArray:
    """When each row of a piecewise-linear cumulative hazard ``cum``
    (``(K, J + 1)``, at the cuts) first reaches its ``level`` (``(K,)``):
    ``inf`` where it does not by the last cut, ``nan`` for a missing
    level."""
    level = np.asarray(level, dtype=float)
    K, J = cum.shape[0], cuts.size - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        reached = cum[:, 1:] >= level[:, None]
        j = np.where(reached.any(axis=1), reached.argmax(axis=1), J - 1)
        rows = np.arange(K)
        low, high = cum[rows, j], cum[rows, j + 1]
        frac = np.where(high > low, (level - low) / (high - low), 0.0)
        out = cuts[j] + np.clip(frac, 0.0, 1.0) * (cuts[j + 1] - cuts[j])
        out = np.where(reached.any(axis=1), out, np.inf)
        out = np.where(level <= 0, cuts[0], out)
        return np.where(np.isnan(level), np.nan, out)


# ---------------------------------------------------------------------------
# The plain model at given coefficients and heights
# ---------------------------------------------------------------------------
class PiecewiseExponentialPH:
    """
    A proportional hazards model with a piecewise-constant baseline
    hazard on a grid of cuts, at given coefficients and heights: what a
    Bayesian Cox fit is at one point of its posterior
    (``model.at_params()``, ``model.draw_models()``, and the argument of
    ``model.function_cri``).

    ``sf``, ``ff``, ``Hf``, ``hf`` and ``qf`` take the times (or
    probabilities) and the covariates, one row for all or one per time,
    and ``stratum`` for a stratified fit. Before the grid's start
    nothing has happened; after its last cut every function holds its
    value there (``hf``, the rate of the held ``Hf``, is 0), and a
    quantile not reached by
    then is ``nan``.

    Attributes
    ----------
    params : numpy.ndarray
        The coefficients.
    center : numpy.ndarray
        The covariates the heights are at.
    baselines : dict
        ``{stratum: (cuts, heights)}``; one entry, under ``None``, for a
        fit with no strata.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> rng = np.random.default_rng(3)
    >>> Z = rng.normal(size=(40, 1))
    >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
    >>> point = sp.CoxPH.fit_bayes(x, Z).at_params()
    >>> type(point).__name__
    'PiecewiseExponentialPH'
    >>> bool(0 < point.sf(5.0, [[1.0]]) < point.sf(5.0, [[0.0]]) < 1)
    True
    >>> t = point.qf(0.5, [[0.0]])
    >>> bool(abs(point.ff(t, [[0.0]]) - 0.5) < 1e-12)
    True
    """

    def __init__(
        self,
        params: npt.NDArray,
        center: npt.NDArray,
        baselines: dict,
        prepare: Any = None,
    ) -> None:
        self.params = np.asarray(params, dtype=float)
        self.center = np.asarray(center, dtype=float)
        self.baselines = {
            k: (np.asarray(cuts, float), np.asarray(h, float))
            for k, (cuts, h) in baselines.items()
        }
        self.is_stratified = list(self.baselines) != [None]
        self._prepare = prepare

    def _baseline(self, stratum: Any) -> tuple:
        return self.baselines[
            _stratum_key(list(self.baselines), self.is_stratified, stratum)
        ]

    def _risk(self, Z: Any) -> npt.NDArray:
        Z = Z if self._prepare is None else self._prepare(Z)
        rows = covariate_rows(Z, self.params.size)
        out: npt.NDArray = (rows - self.center) @ self.params
        return out

    def _paired(self, values: npt.NDArray, Z: Any) -> npt.NDArray:
        log_risk = self._risk(Z)
        check_paired_rows(values.size, log_risk.size, grid=False)
        with np.errstate(over="ignore", invalid="ignore"):
            out: npt.NDArray = np.where(
                values == 0, 0.0, np.exp(log_risk) * values
            )
        return np.where(np.isnan(log_risk), np.nan, out)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike, Z: Any, stratum: Any = None) -> Any:
        """The cumulative hazard at ``x`` for covariates ``Z``."""
        cuts, heights = self._baseline(stratum)
        cum = np.concatenate([[0.0], np.cumsum(heights * np.diff(cuts))])
        return self._paired(_cumulative(cuts, cum, np.atleast_1d(x)), Z)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike, Z: Any, stratum: Any = None) -> Any:
        """The hazard at ``x`` for covariates ``Z``: the height of the
        interval ``x`` is in (at a cut, the interval it ends), times
        ``exp(beta'Z)``; 0 after the last cut, where :meth:`Hf` is held
        and so has no rate (the maintainer's decision, 9 Dec 2026)."""
        cuts, heights = self._baseline(stratum)
        t = np.atleast_1d(np.asarray(x, dtype=float))
        with np.errstate(invalid="ignore"):
            j = np.clip(
                np.searchsorted(cuts, t, side="left") - 1, 0, heights.size - 1
            )
            base = np.where((t <= cuts[0]) | (t > cuts[-1]), 0.0, heights[j])
            base = np.where(np.isnan(t), np.nan, base)
        return self._paired(base, Z)

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike, Z: Any, stratum: Any = None) -> Any:
        """The survival function at ``x`` for covariates ``Z``."""
        return np.exp(-self.Hf(x, Z, stratum))

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike, Z: Any, stratum: Any = None) -> Any:
        """The probability of failure by ``x`` for covariates ``Z``."""
        return -np.expm1(-self.Hf(x, Z, stratum))

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: Any, stratum: Any = None) -> Any:
        """The time by which a unit with covariates ``Z`` has failed
        with probability ``p``; ``nan`` where it is not reached by the
        last cut (the baseline is held after it)."""
        cuts, heights = self._baseline(stratum)
        p = np.atleast_1d(np.asarray(p, dtype=float))
        log_risk = self._risk(Z)
        check_paired_rows(p.size, log_risk.size, grid=False, at="probability")
        p, log_risk = np.broadcast_arrays(p, log_risk)
        cum = np.concatenate([[0.0], np.cumsum(heights * np.diff(cuts))])
        with np.errstate(all="ignore"):
            level = -np.log1p(-p) * np.exp(-log_risk)
            level = np.where((p < 0) | (p > 1), np.nan, level)
        out = _first_passage(
            cuts, np.broadcast_to(cum, (level.size, cum.size)), level
        )
        return np.where(np.isinf(out), np.nan, out)


def _stratum_key(labels: list, stratified: bool, stratum: Any) -> Any:
    """The key of ``stratum`` among a fit's strata, refused as the
    maximum-likelihood Cox model refuses it."""
    if not stratified:
        if stratum is not None:
            raise ValueError(
                "'stratum' was given but this model is not stratified"
            )
        return None
    if stratum is None:
        raise ValueError(
            "this is a stratified Cox model; pass stratum=... to select "
            f"which stratum's baseline hazard to use (one of {labels})"
        )
    if stratum not in labels:
        raise ValueError(
            f"unknown stratum {stratum!r}; known strata are {labels}"
        )
    return labels[labels.index(stratum)]


# ---------------------------------------------------------------------------
# The grid and the prior on its heights
# ---------------------------------------------------------------------------
def _cuts(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    entry: npt.NDArray,
    breakpoints: Any,
    proper: bool,
    longest: float | None = None,
) -> npt.NDArray:
    """One stratum's grid, from 0: every distinct time in its rows by
    default; ``breakpoints`` cuts (an int: that many intervals, cut at
    the quantiles of the failure times), with the largest time in the
    rows as the last cut unless the cuts given go further (which only a
    ``baseline_prior`` allows)."""
    last = float(np.max(x))
    longest = last if longest is None else float(longest)
    if isinstance(breakpoints, (bool, np.bool_)):
        raise ValueError(
            "breakpoints must be a number of intervals or increasing, "
            "finite, positive times (the cuts between the intervals; the "
            f"grid starts at 0); got {breakpoints!r}."
        )
    if breakpoints is None:
        times = np.concatenate([x, entry])
        return np.unique(np.concatenate([[0.0], times[times > 0]]))
    if isinstance(breakpoints, (int, np.integer)) and not isinstance(
        breakpoints, bool
    ):
        k = int(breakpoints)
        if k < 1:
            raise ValueError(
                "breakpoints, as a number of intervals, must be at least "
                f"1; got {k}."
            )
        event = c == 0
        if not event.any():
            return np.array([0.0, last])
        order = np.argsort(x[event], kind="stable")
        times, counts = x[event][order], n[event][order]
        share = np.cumsum(counts) / counts.sum()
        levels = np.arange(1, k) / k
        inner = times[
            np.minimum(
                np.searchsorted(share, levels - 1e-12, side="left"),
                times.size - 1,
            )
        ]
        return np.unique(np.concatenate([[0.0], inner, [last]]))
    try:
        given = np.asarray(breakpoints, dtype=float).ravel()
    except (TypeError, ValueError):
        given = np.array([np.nan])
    if (
        given.size == 0
        or not np.all(np.isfinite(given))
        or np.any(given <= 0)
        or np.any(np.diff(given) <= 0)
    ):
        raise ValueError(
            "breakpoints must be a number of intervals or increasing, "
            "finite, positive times (the cuts between the intervals; the "
            f"grid starts at 0); got {breakpoints!r}."
        )
    if given[-1] > longest and not proper:
        raise ValueError(
            f"breakpoints go to {given[-1]:g}, past the largest time in "
            f"the data ({longest:g}), where the data say nothing about "
            "the baseline and the default prior on its heights says "
            "nothing either. Stop the breakpoints at the largest time, or "
            "give a baseline_prior (a guess of the baseline's cumulative "
            "hazard), which then carries the baseline there."
        )
    if not proper:
        # a stratum's grid ends at its own largest time: the cuts
        # after it are another stratum's
        given = given[given < last]
    return np.unique(np.concatenate([[0.0], given, [last]]))


def _guess(baseline_prior: Any, label: Any, stratified: bool) -> Any:
    """The guess of the baseline's cumulative hazard for a stratum, as a
    function of time, and its name."""
    prior = baseline_prior
    if isinstance(prior, dict):
        if not stratified or label not in prior:
            raise ValueError(
                "baseline_prior, as a dict, gives a guess for each "
                f"stratum by its label; it has {list(prior)}, and "
                + (
                    f"the fit has the stratum {label!r}."
                    if stratified
                    else "the fit has no strata."
                )
            )
        prior = prior[label]
    Hf = getattr(prior, "Hf", None)
    if callable(Hf):
        said = (
            getattr(getattr(prior, "dist", None), "name", None)
            or type(prior).__name__
        )
        params = getattr(prior, "params", None)
        if params is not None and np.ndim(params) == 1:
            said += "(" + ", ".join(f"{float(v):.4g}" for v in params) + ")"
        return Hf, said
    if callable(prior):
        return prior, "the function given"
    raise ValueError(
        "baseline_prior must be a guess of the baseline's cumulative "
        "hazard: a model with Hf (a distribution with its parameters, "
        "surpyval.Weibull.from_params([alpha, beta]), or a fit), a "
        "function of time, or a dict of these by stratum; got "
        f"{type(baseline_prior).__name__}."
    )


def _heights_prior(
    cuts: npt.NDArray,
    baseline_prior: Any,
    strength: float,
    label: Any,
    stratified: bool,
) -> tuple[npt.NDArray, npt.NDArray, str]:
    """``(a, b, said)``: the gamma prior of each height on a grid, and
    its description."""
    J = cuts.size - 1
    if baseline_prior is None:
        return np.zeros(J), np.zeros(J), ""
    Hf, said = _guess(baseline_prior, label, stratified)
    with ignoring_warnings(), np.errstate(all="ignore"):
        try:
            H = np.asarray(Hf(cuts), dtype=float).reshape(-1)
        except Exception as e:  # the user's function
            raise ValueError(
                "baseline_prior could not be evaluated at the grid's cuts "
                f"({type(e).__name__}: {e}). It must give the cumulative "
                "hazard at an array of times."
            ) from None
    if H.shape != cuts.shape:
        raise ValueError(
            "baseline_prior must give one cumulative hazard for each "
            f"time: {cuts.size} times gave {H.size} values."
        )
    steps = np.diff(H)
    if not np.all(np.isfinite(H)) or np.any(steps < 0):
        raise ValueError(
            "baseline_prior must give a finite cumulative hazard that "
            "does not fall with time; at the grid's cuts it gives "
            f"{np.array2string(H, precision=4, threshold=8)}."
        )
    if np.any(steps == 0):
        j = int(np.flatnonzero(steps == 0)[0])
        name = label.item() if isinstance(label, np.generic) else label
        where = "" if not stratified else f" of stratum {name!r}"
        raise ValueError(
            "baseline_prior does not rise between "
            f"{cuts[j]:g} and {cuts[j + 1]:g}, an interval of the grid"
            f"{where}: its height's prior would be a point at 0 (no "
            "failure could happen there), which is not a prior the fit "
            "can carry. Give a guess that rises over every interval "
            "(move the cuts with breakpoints=, or start the guess "
            "earlier)."
        )
    return strength * steps, strength * np.diff(cuts), said


# ---------------------------------------------------------------------------
# The target
# ---------------------------------------------------------------------------
class _CoxFamily:
    """What the priors see as the model's family (a prior built for
    another family is refused by its name)."""

    name = "CoxPH"

    def __reduce__(self) -> str:
        return "_FAMILY"


_FAMILY = _CoxFamily()


@register_target
class CoxTarget(Target):
    """The Cox model's side of a Bayesian fit
    (:mod:`surpyval.bayes.target`): the coefficients are the
    parameters, and the likelihood is the marginal one, the baseline's
    heights integrated out against their gamma priors
    (:mod:`surpyval.bayes.cox`).

    Parameters
    ----------
    mle : SemiParametricRegressionModel
        ``CoxPH.fit`` on the same data, with the same ties: the
        coefficients' names, the search's start and the comparison in
        the summary.
    rows : dict
        The rows fitted: ``x``, ``c``, ``n``, ``entry``, ``Z`` and
        ``strata`` (each row's position among ``labels``).
    labels : list or None
        The strata's labels; ``None`` for a fit with no strata.
    grids : list of dict
        Each stratum's ``cuts``, ``a`` and ``b``.
    said : dict
        ``grid`` and ``heights``: the grid and the prior on its heights
        in words.
    tie_method : {'efron', 'breslow'} or None, optional
        How the grid's intervals take tied failures; ``None`` for a grid
        of breakpoints, which has no ties to handle. Default
        ``'breslow'`` (every fit saved before there was a choice).

    Examples
    --------
    With the defaults the marginal likelihood is Cox's partial
    likelihood with Efron's ties, up to a constant:

    >>> import numpy as np
    >>> import surpyval as sp
    >>> rng = np.random.default_rng(3)
    >>> Z = rng.normal(size=(40, 1))
    >>> x = np.ceil(rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0])))
    >>> target = sp.CoxPH.fit_bayes(x, Z).target
    >>> cox = sp.CoxPH.fit(x, Z)
    >>> at = np.array([[0.0], [0.3], [cox.params[0]]])
    >>> partial = np.array([-cox.neg_ll_of(b - 0.0) for b in at])
    >>> gap = target.log_lik(at) - partial
    >>> bool(np.ptp(gap) < 1e-9)
    True
    """

    tag = "cox"
    family = "Cox proportional hazards"
    unit_name = "row"
    default_method = "auto"

    def __init__(
        self,
        mle: Any,
        rows: dict,
        labels: list | None,
        grids: list[dict],
        said: dict,
        tie_method: str | None = "breslow",
    ) -> None:
        self.mle = mle
        self.tie_method = tie_method
        self.dist = _FAMILY
        self.names = list(mle.parameter_names)
        self.bounds = [(None, None)] * len(self.names)
        self.fixed = {}
        self.rows = {
            "x": np.asarray(rows["x"], dtype=float),
            "c": np.asarray(rows["c"], dtype=int),
            "n": np.asarray(rows["n"], dtype=float),
            "entry": np.asarray(rows["entry"], dtype=float),
            "Z": np.atleast_2d(np.asarray(rows["Z"], dtype=float)),
            "strata": np.asarray(rows["strata"], dtype=int),
        }
        self.data = self.rows
        self.labels = None if labels is None else list(labels)
        self.said = dict(said)
        r = self.rows
        #: The covariates' means (count-weighted), which the fit is
        #: centred on inside.
        self.center = np.sum(r["n"][:, None] * r["Z"], axis=0) / r["n"].sum()
        self.strata = []
        for k, grid in enumerate(grids):
            at = r["strata"] == k
            self.strata.append(
                Stratum(
                    None if self.labels is None else self.labels[k],
                    r["x"][at],
                    r["c"][at],
                    r["n"][at],
                    r["entry"][at],
                    r["Z"][at] - self.center,
                    grid["cuts"],
                    grid["a"],
                    grid["b"],
                    efron=tie_method == "efron",
                )
            )
        _distinct(self.strata)
        event = r["c"] == 0
        #: The failures' covariates, summed (less the centre).
        self._events = np.sum(
            (r["n"][:, None] * (r["Z"] - self.center))[event], axis=0
        )
        self._prior_shape = float(sum(s.a.sum() for s in self.strata))
        #: Whether every height has a proper prior (the evidence is then
        #: defined).
        self.baseline_proper = all(
            bool(np.all((s.a > 0) & (s.b > 0))) for s in self.strata
        )
        const = 0.0
        for s in self.strata:
            const += float(np.sum(gammaln(s.shape[s.shape > 0])))
            a, log_b = s.prior_shape, s.log_b[s.of]
            given = a > 0
            const += float(np.sum(a[given] * log_b[given] - gammaln(a[given])))
            if s.split:
                # each step is an m-th of its interval, so the rate its
                # failure is seen at is m times its part of the height
                const += float(np.sum(np.log(s.m[s.of])))
        self._const = const

    # -- the likelihood -----------------------------------------------------
    def log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        """The log of the marginal likelihood at rows of coefficients."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        shift = theta @ self.center
        with np.errstate(all="ignore"):
            out = theta @ self._events - shift * self._prior_shape
            out = out + self._const
            for s in self.strata:
                out = out - s.weighed_log_rates(theta, shift)
        return np.where(np.isnan(out), -np.inf, out)

    def neg_ll(self, theta: npt.NDArray) -> float:
        return -float(self.log_lik(np.asarray(theta, dtype=float))[0])

    def estimates(self) -> npt.NDArray:
        return np.asarray(self.mle.params, dtype=float)

    # -- the baseline given the coefficients --------------------------------
    def heights(self, theta: npt.NDArray, k: int = 0) -> tuple:
        """``(shape, log_rate)`` of the gamma posterior of stratum
        ``k``'s heights given rows of coefficients, for a unit at the
        fit's centre: ``(J,)`` and ``(N, J)``, or with Efron's ties one
        for each step (the height of an interval is the sum of its
        steps': ``Stratum.by_interval``)."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        s = self.strata[k]
        return s.shape, s.log_rates(theta, theta @ self.center)

    def prepare_Z(self, Z: Any) -> npt.NDArray:
        """Covariates as the fit reads them (a DataFrame's columns by
        the names it was fitted with), refused at the wrong width."""
        out: npt.NDArray = self.mle._prepare_Z(Z)
        return out

    def with_params(self, theta: npt.NDArray) -> PiecewiseExponentialPH:
        """The model at coefficients ``theta``, each height at its
        posterior mean given them."""
        theta = np.asarray(theta, dtype=float).reshape(-1)
        baselines = {}
        for k, s in enumerate(self.strata):
            shape, log_rate = self.heights(theta, k)
            with np.errstate(all="ignore"):
                mean = np.where(shape > 0, shape * np.exp(-log_rate[0]), 0.0)
            baselines[s.label] = (s.cuts, s.by_interval(mean))
        return PiecewiseExponentialPH(
            theta, self.center, baselines, self.prepare_Z
        )

    # -- priors ---------------------------------------------------------------
    def default_priors(self, spec: Any, fixed: dict) -> dict:
        """``Normal(0, 2.5 / sd)`` on each coefficient given none, as
        the parametric regressions'."""
        r = self.rows
        mean = self.center
        sds = np.sqrt(
            np.sum(r["n"][:, None] * (r["Z"] - mean) ** 2, axis=0)
            / r["n"].sum()
        )
        out: dict = coefficient_priors(
            {name: k for k, name in enumerate(self.names)}, sds, spec, fixed
        )
        return out

    def check(self, bound: BoundPriors) -> None:
        for j in bound.spec.joint:
            if isinstance(j, PowerPrior):
                raise ValueError(
                    "prior.from_data holds the lives of a life "
                    "distribution, without covariates; a Cox model's "
                    "coefficients take a prior each (priors={'coef_0': "
                    "...}), or an earlier Bayesian Cox fit's posterior "
                    "(earlier.as_prior(param=...))."
                )

    def check_flat(self, bound: BoundPriors) -> None:
        """A coefficient may be flat only where the partial likelihood
        has a maximum: where it has none (a coefficient that runs off),
        the posterior has no finite mass along it."""
        improper = bound.improper_names
        if improper and self.maximum() not in PASSED_CHECKS:
            raise ValueError(
                f"{', '.join(improper)} "
                f"{'has' if len(improper) == 1 else 'have'} a flat prior, "
                "and the data alone do not determine the coefficients: "
                "the partial likelihood's maximum is "
                f"{self.maximum()!r}. Give a proper prior (leave it out "
                "for the default, Normal(0, 2.5 / sd))."
            )

    # -- words ----------------------------------------------------------------
    def describe_data(self) -> str:
        r = self.rows
        total = float(r["n"].sum())
        failed = float(r["n"][r["c"] == 0].sum())
        k = r["Z"].shape[1]
        out = (
            f"{total:g} items ({failed:g} failed), {k} "
            f"covariate{'s' if k != 1 else ''}"
        )
        if self.labels is not None:
            out += f", {len(self.labels)} strata"
        return out

    def same_data(self, other: Any) -> bool:
        return all(
            np.array_equal(self.rows[k], other.rows[k]) for k in self.rows
        )

    # -- saving ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "target": self.tag,
            "mle": self.mle.to_dict(),
            "rows": {k: v.tolist() for k, v in self.rows.items()},
            "stratified": self.labels is not None,
            "grids": [
                {
                    "cuts": s.cuts.tolist(),
                    "a": s.a.tolist(),
                    "b": s.b.tolist(),
                }
                for s in self.strata
            ],
            "said": dict(self.said),
            "tie_method": self.tie_method,
            # (a reader that does not know tie_method takes Breslow's
            # ties: wrong only where Efron's split an interval)
            "efron_steps": any(s.split for s in self.strata),
        }

    @classmethod
    def from_dict(cls, d: dict) -> CoxTarget:
        import surpyval

        with ignoring_warnings():
            mle = surpyval.from_dict(d["mle"])
        labels = list(mle.strata_labels) if d.get("stratified") else None
        return cls(
            mle,
            d["rows"],
            labels,
            d["grids"],
            d.get("said", {}),
            d.get("tie_method", "breslow"),
        )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def _distinct(strata: list) -> None:
    """Give strata whose rows are the same, place for place, streams
    of their own: the second and later of them (in the strata's order)
    take the key and their turn among them. Only then does a stream
    depend on the order of the strata, and only among strata the key
    cannot tell apart."""
    seen: dict[int, int] = {}
    for s in strata:
        turn = seen.get(s.stream, 0)
        seen[s.stream] = turn + 1
        if turn:
            s.stream = int(zlib.crc32(f"{s.stream}:{turn}".encode()))


def _strength(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        out = float("nan")
    if not (np.isfinite(out) and out > 0):
        raise ValueError(
            "baseline_strength must be a positive number: how many units "
            "at covariates of 0, followed over the whole grid, the guess "
            f"of the baseline is worth; got {value!r}."
        )
    return out


def from_mle(
    mle: Any,
    priors: Any = None,
    breakpoints: Any = None,
    baseline_prior: Any = None,
    baseline_strength: float = 1.0,
    importance: bool = False,
    method: str = "auto",
) -> BayesianCox:
    """The Bayesian fit of the Cox model ``mle`` was fitted for (by
    ``CoxPH.fit``), with its ties, Efron's or Breslow's; see
    ``CoxPH.fit_bayes``.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.bayes.cox import from_mle
    >>> rng = np.random.default_rng(3)
    >>> Z = rng.normal(size=(40, 1))
    >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
    >>> model = from_mle(sp.CoxPH.fit(x, Z))
    >>> type(model).__name__, model.method
    ('BayesianCox', 'grid')
    """
    if getattr(mle, "estimator", "partial likelihood") != (
        "partial likelihood"
    ) or not hasattr(mle, "_fit_data"):
        raise ValueError(_CENSORING)
    ties = _ties(mle.tie_method, None) if breakpoints is None else None
    aliased = np.flatnonzero(np.isnan(np.asarray(mle.params, dtype=float)))
    if aliased.size:
        names = list(mle.parameter_names)
        raise ValueError(
            f"The data do not determine "
            f"{', '.join(names[j] for j in aliased.tolist())} (the "
            "coefficient of a column that is constant, constant within "
            "each stratum, or a combination of the others). Leave the "
            "column out."
        )
    fitted = mle._fit_data
    x = np.asarray(fitted["x"], dtype=float)
    tl = np.asarray(fitted["tl"], dtype=float)
    if np.any(x <= 0) or np.any(tl[np.isfinite(tl)] < 0):
        raise ValueError(
            "CoxPH.fit_bayes takes positive times x (and entry times tl "
            "of 0 or more): the baseline's grid starts at time 0. Shift "
            "the times so that they are measured from a start before "
            "every one of them."
        )
    stratified = bool(getattr(mle, "is_stratified", False))
    labels = list(mle.strata_labels) if stratified else None
    rows = {
        "x": x,
        "c": np.asarray(fitted["c"], dtype=int),
        "n": np.asarray(fitted["n"], dtype=float),
        "entry": np.where(np.isfinite(tl) & (tl > 0), tl, 0.0),
        "Z": np.asarray(fitted["Z"], dtype=float),
        "strata": (
            np.asarray(fitted["strata"], dtype=int)
            if stratified
            else np.zeros(x.size, dtype=int)
        ),
    }
    proper = baseline_prior is not None
    strength = _strength(baseline_strength) if proper else 1.0
    grids, names = [], []
    for k in range(1 if labels is None else len(labels)):
        at = rows["strata"] == k
        label = labels[k] if labels is not None else None
        cuts = _cuts(
            rows["x"][at],
            rows["c"][at],
            rows["n"][at],
            rows["entry"][at],
            breakpoints,
            proper,
            float(np.max(rows["x"])),
        )
        a, b, name = _heights_prior(
            cuts, baseline_prior, strength, label, stratified
        )
        grids.append({"cuts": cuts, "a": a, "b": b})
        names.append(name)
    if breakpoints is None:
        grid_said = "a cut at every distinct time in the data"
    elif np.ndim(breakpoints) == 0:
        grid_said = (
            f"{int(breakpoints)} intervals, cut at the quantiles of the "
            "failure times"
        )
    else:
        grid_said = "the breakpoints given"
    if proper:
        which = sorted(set(names))
        heights_said = (
            "a gamma process centred on "
            + (which[0] if len(which) == 1 else "each stratum's guess")
            + f", strength {strength:g}"
        )
    else:
        heights_said = (
            "no prior given; flat on the log of each height (the limit "
            "of Gamma(eps, eps))"
        )
    target = CoxTarget(
        mle,
        rows,
        labels,
        grids,
        {"grid": grid_said, "heights": heights_said},
        ties,
    )
    model: BayesianCox = fit_target(
        target,
        priors,
        method=method,
        importance=importance,
        result=BayesianCox,
    )
    if target.maximum() == "no finite maximum":
        _warn_no_maximum(model)
    return model


def _warn_no_maximum(model: Any) -> None:
    """Say, as ``CoxPH.fit`` says it, that the partial likelihood has no
    finite maximum: the coefficients that run off have a posterior only
    because they have a prior."""
    from surpyval.utils.no_maximum import warn_no_maximum

    names = model.parameter_names
    estimates = np.asarray(model.mle.params, dtype=float)
    far = [
        names[k]
        for k in np.argsort(-np.abs(estimates))
        if abs(estimates[k]) > 5 * np.max(np.abs(model.params[k]) + 1.0)
    ] or names
    warn_no_maximum(
        "the partial likelihood has no maximum in "
        f"{', '.join(far)} (a covariate, or a combination of them, "
        "orders the failures completely, so the likelihood keeps rising "
        "as the coefficient runs off)",
        "The posterior of such a coefficient rests on its prior (the "
        "data only bound it on one side), and so do the hazard ratios "
        "and every prediction that uses it",
        "give it a prior from what is known "
        "(priors={name: surpyval.Normal.from_params([mean, sd])}), or "
        "fit fewer covariates",
    )


def fit(
    fitter: Any,
    x: Any,
    Z: Any,
    c: Any = None,
    n: Any = None,
    tl: Any = None,
    *,
    strata: Any = None,
    priors: Any = None,
    tie_method: str | None = None,
    breakpoints: Any = None,
    baseline_prior: Any = None,
    baseline_strength: float = 1.0,
    importance: bool = False,
    method: str = "auto",
    **options: Any,
) -> BayesianCox:
    """The Bayesian fit of the Cox model; see ``CoxPH.fit_bayes``."""
    refuse_options("fit_bayes", options)
    refuse_time_varying(Z)
    if not hasattr(Z, "columns") and np.ndim(Z) > 2:
        # a covariate path as an array of rows by times by covariates
        refuse_time_varying({})
    _refuse_censoring(x, c)
    ties = _ties(tie_method, breakpoints) or "breslow"
    mle = _mle(
        fitter,
        lambda: fitter.fit(x, Z, c, n, tl=tl, strata=strata, tie_method=ties),
    )
    if mle.feature_names is None:
        # (a SurpyvalData's covariate names)
        from surpyval.univariate.regression._aliasing import fit_columns

        mle.feature_names = fit_columns()
    return from_mle(
        mle,
        priors,
        breakpoints,
        baseline_prior,
        baseline_strength,
        importance,
        method,
    )


def fit_from_df(
    fitter: Any,
    df: Any,
    *,
    priors: Any = None,
    tie_method: str | None = None,
    breakpoints: Any = None,
    baseline_prior: Any = None,
    baseline_strength: float = 1.0,
    importance: bool = False,
    method: str = "auto",
    **columns: Any,
) -> BayesianCox:
    """``CoxPH.fit_bayes`` on the columns of a DataFrame, named as
    ``CoxPH.fit_from_df`` names them."""
    from surpyval.utils.dataframe import as_pandas

    df = as_pandas(df)
    refused = {
        "w_col": "w",
        "tr_col": "tr",
        "e_col": "e",
        "time_interaction": "time_interaction",
        "center": "center",
        "masked": "masked",
    }
    for k, name in refused.items():
        if columns.get(k) is not None:
            refuse_options("fit_bayes_from_df", {name: 1})
        columns.pop(k, None)
    if columns.get("xl_col") is not None or columns.get("xr_col") is not None:
        raise ValueError(_CENSORING)
    columns.pop("xl_col", None)
    columns.pop("xr_col", None)
    known = ("x_col", "Z_cols", "c_col", "n_col", "formula", "strata_col")
    extra = {k: v for k, v in columns.items() if k not in known + ("tl_col",)}
    if extra:
        raise ValueError(
            f"fit_bayes_from_df does not take {', '.join(sorted(extra))}. "
            "It takes the columns x_col, Z_cols (or formula), c_col, "
            "n_col, tl_col and strata_col, and priors, tie_method, "
            "breakpoints, baseline_prior, baseline_strength, method and "
            "importance."
        )
    c_col = columns.get("c_col")
    if c_col is not None and c_col in df:
        _refuse_censoring(None, df[c_col].to_numpy())
    ties = _ties(tie_method, breakpoints) or "breslow"
    mle = _mle(
        fitter, lambda: fitter.fit_from_df(df, tie_method=ties, **columns)
    )
    return from_mle(
        mle,
        priors,
        breakpoints,
        baseline_prior,
        baseline_strength,
        importance,
        method,
    )


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------
@names_its_missing_bounds
class BayesianCox(BayesianResult):
    """
    A Bayesian fit of the Cox proportional hazards model
    (``CoxPH.fit_bayes``): the posterior of the coefficients and of a
    piecewise-constant baseline hazard, and the posterior predictive
    distribution of a new unit's life at given covariates.

    The coefficients' posterior is computed by the shared engines from
    the marginal likelihood (the baseline integrated out in closed
    form); the baseline is exact gamma draws given draws of the
    coefficients (:mod:`surpyval.bayes.cox`). With the default priors
    the coefficients' posterior is Cox's partial likelihood (Efron's
    ties, or Breslow's) times their priors.

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians of the coefficients, named by
        ``parameter_names`` (as ``CoxPH.fit`` names them).
    posterior : Posterior
        The coefficients' posterior: ``draws``, ``to_dataframe``,
        ``quantile``.
    priors : PriorSpec
        The coefficients' priors, the defaults among them.
    default_priors : dict
        The priors SurPyval chose (none was given), in words.
    mle : SemiParametricRegressionModel
        ``CoxPH.fit`` on the same data, with the same ties (with
        ``breakpoints``, which have none to handle, Breslow's).
    tie_method : str or None
        ``"efron"`` or ``"breslow"``; ``None`` for a fit with
        ``breakpoints``.
    method : str
        The engine that carried the coefficients: ``"grid"`` (one to
        three of them: exact, to the stated integration error) or
        ``"laplace"`` (a checked normal approximation).
    diagnostics : dict
        How the posterior was computed, with the engine's checks;
        ``baseline_draws``, the joint draws behind the predictive
        functions and intervals.
    is_stratified : bool
        Whether the fit has strata (each with its own baseline;
        prediction then takes ``stratum=``).
    strata_labels : list or None
        The strata's labels.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> rng = np.random.default_rng(3)
    >>> Z = rng.normal(size=(60, 1))
    >>> x = rng.exponential(10.0 * np.exp(-0.7 * Z[:, 0]))
    >>> c = (x > 15).astype(int)
    >>> x = np.minimum(x, 15)
    >>> model = sp.CoxPH.fit_bayes(x, Z, c)
    >>> model.parameter_names, model.method
    (['coef_0'], 'grid')
    >>> lo, hi = model.param_cri("coef_0")
    >>> bool(lo < model.params[0] < hi)
    True
    >>> bool(0 < model.sf(5.0, [[1.0]]) < model.sf(5.0, [[0.0]]) < 1)
    True
    >>> lo, hi = model.cri(5.0, [[0.0]])
    >>> bool(lo < model.sf(5.0, [[0.0]]) < hi)
    True
    """

    model_tag = "BayesianCox"

    def __init__(
        self,
        target: Any,
        posterior: Any,
        priors: Any,
        default_priors: dict[str, str],
        diagnostics: dict,
    ) -> None:
        super().__init__(
            target, posterior, priors, default_priors, diagnostics
        )
        self.kind = "Proportional Hazard"
        self.is_stratified = target.labels is not None
        self.strata_labels = target.labels
        self.center = target.center
        self.tie_method = target.tie_method
        if not target.baseline_proper and "log_evidence" in self.diagnostics:
            # (the default prior on the heights is improper: the
            # marginal likelihood is known up to a constant only)
            self.diagnostics["log_evidence"] = float("nan")
        cells = max(s.widths.size for s in target.strata)
        self._n_draws = int(
            min(DRAWS, max(MIN_DRAWS, DRAW_CELLS // max(cells, 1)))
        )
        self.diagnostics["baseline_draws"] = self._n_draws
        self._joint_cache: dict | None = None
        self._mean_cache: dict | None = None

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_joint_cache"] = None
        state["_mean_cache"] = None
        return state

    # ------------------------------------------------------------------
    # The joint draws
    # ------------------------------------------------------------------
    def _joint(self) -> dict:
        """The joint draws of the coefficients and of each stratum's
        cumulative baseline hazard at its cuts (for a unit at the fit's
        centre), made once with the module's seed."""
        if self._joint_cache is None:
            beta = self.posterior.draws(self._n_draws, random_state=SEED)
            self._joint_cache = {
                "beta": beta,
                "cum": [
                    self._cumulative_draws(
                        beta, k, np.random.default_rng([SEED, s.stream])
                    )
                    for k, s in enumerate(self.target.strata)
                ],
            }
        return self._joint_cache

    def _mean_points(self) -> dict:
        """What the predictive means are averaged over: the engine's
        own points of the coefficients with their weights (a grid's
        lattice, exactly; the Laplace engine's draws), or the joint
        draws' coefficients where those points times a grid's intervals
        would not fit in memory; and, for each stratum, one over the
        rate of each step's gamma posterior at every point (an
        interval's height is one step, but where Efron's ties split
        it)."""
        if self._mean_cache is None:
            beta, w = self._points()
            cells = max(s.of.size for s in self.target.strata)
            if len(beta) * cells > DRAW_CELLS:
                # (the joint draws are independent, so the first of them
                # are a sample too)
                keep = int(max(MIN_DRAWS, DRAW_CELLS // cells))
                beta = self._joint()["beta"][:keep]
                w = np.full(len(beta), 1.0 / len(beta))
            scale = []
            for k, s in enumerate(self.target.strata):
                shape, log_rate = self.target.heights(beta, k)
                with np.errstate(all="ignore"):
                    scale.append(np.where(shape > 0, np.exp(-log_rate), 0.0))
            self._mean_cache = {
                "beta": beta,
                "w": w / w.sum(),
                "scale": scale,
            }
        return self._mean_cache

    def _mean_survival_row(
        self, x: npt.NDArray, row: npt.NDArray, k: int
    ) -> npt.NDArray:
        """The predictive survival function at times ``x`` for one
        covariate row in stratum ``k``. Given the coefficients a
        height is gamma, so the mean of ``exp(-s height length)`` over
        it is ``(1 + s length / rate) ** -shape`` in closed form (``s``
        the row's ``exp(beta'z)``): the product of those over the
        intervals up to ``x`` (over the steps of each, where Efron's
        ties split it), averaged over the coefficients. After the last
        cut it holds its value there."""
        mean = self._mean_points()
        s = self.target.strata[k]
        cuts, J = s.cuts, s.widths.size
        out = np.full(x.size, np.nan)
        if not np.all(np.isfinite(row)):
            return out
        inside = ~np.isnan(x)
        # (held after the last cut, as CoxPH.fit's baseline is)
        t = np.minimum(x[inside], cuts[-1])
        with np.errstate(all="ignore"):
            risk = np.exp(mean["beta"] @ (row - self.center))[:, None]
            scale = mean["scale"][k]

            def over(length: Any, cols: Any) -> npt.NDArray:
                """The log of each interval ``cols``'s term, over
                ``length`` of it."""
                if s.split:
                    m = s.m[cols]
                    first = np.cumsum(m) - m
                    steps = np.repeat(s.first[cols] - first, m)
                    steps = steps + np.arange(steps.size)
                    length = np.repeat(length, m)
                else:
                    steps = cols
                reach = np.where(
                    (length > 0) & (scale[:, steps] > 0),
                    risk * length * scale[:, steps],
                    0.0,
                )
                full: npt.NDArray = s.shape[steps] * np.log1p(reach)
                if s.split:
                    full = np.add.reduceat(full, first, axis=1)
                return full

            whole = np.concatenate(
                [
                    np.zeros((len(risk), 1)),
                    np.cumsum(over(s.widths, np.arange(J)), axis=1),
                ],
                axis=1,
            )
            j = np.clip(np.searchsorted(cuts, t, side="right") - 1, 0, J - 1)
            part = np.clip(t - cuts[j], 0.0, s.widths[j])
            total = whole[:, j]
            inner = part > 0
            if inner.any():
                total[:, inner] += over(part[inner], j[inner])
            values = (np.exp(-total) * mean["w"][:, None]).sum(axis=0)
            # (no hazard up to a time at any point: survival is 1
            # there, exactly, not the weights' sum)
            none = (t <= cuts[0]) | (total.max(axis=0) == 0)
        out[inside] = np.where(none, 1.0, values)
        return out

    def _mean_survival(
        self, x: npt.NDArray, Z: Any, stratum: Any, grid: bool
    ) -> npt.NDArray:
        """The predictive survival function at flat times ``x`` and
        covariates ``Z``, paired or on the grid of rows by times."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        rows = self._rows(Z)
        k = self._stratum(stratum)
        if grid:
            if k is None:
                return np.full((len(rows), x.size), np.nan)
            return np.stack(
                [self._mean_survival_row(x, row, k) for row in rows]
            )
        check_paired_rows(x.size, len(rows))
        size = max(x.size, len(rows))
        out = np.full(size, np.nan)
        if k is None:
            return out
        if len(rows) == 1:
            return self._mean_survival_row(x, rows[0], k)
        x = np.broadcast_to(x, (size,))
        for i, row in enumerate(rows):
            out[i] = self._mean_survival_row(x[i : i + 1], row, k)[0]
        return out

    def _cumulative_draws(
        self, beta: npt.NDArray, k: int, rng: Any
    ) -> npt.NDArray:
        """Draws of stratum ``k``'s cumulative baseline hazard at its
        cuts given rows of coefficients, ``(N, J + 1)``: each height a
        gamma draw from its posterior given the row."""
        s = self.target.strata[k]
        if s.split:
            # (in pieces: only the intervals' sums are kept. The draws
            # are the same however they are cut)
            size = max(1, int(_CHUNK // s.of.size))
            pieces = [
                self._height_draws(beta[lo : lo + size], k, rng)
                for lo in range(0, max(len(beta), 1), size)
            ]
            steps = np.concatenate(pieces)
        else:
            steps = self._height_draws(beta, k, rng)
        return np.concatenate(
            [np.zeros((len(steps), 1)), np.cumsum(steps, axis=1)], axis=1
        )

    def _height_draws(self, beta: npt.NDArray, k: int, rng: Any) -> Any:
        """Draws of the hazard over each interval of stratum ``k``'s
        grid (its height times its length) given rows of
        coefficients."""
        s = self.target.strata[k]
        shape, log_rate = self.target.heights(beta, k)
        unit = rng.standard_gamma(np.broadcast_to(shape, log_rate.shape))
        with np.errstate(all="ignore"):
            steps = np.where(
                shape > 0, unit * np.exp(-log_rate) * s.widths[s.of], 0.0
            )
        return s.by_interval(steps)

    def _stratum(self, stratum: Any) -> int | None:
        """The position of ``stratum`` among the fit's; ``None`` for a
        missing label (which predicts ``nan``, as a missing covariate
        does)."""
        labels = self.strata_labels
        if labels is not None and stratum is not None:
            try:
                missing = bool(stratum != stratum)
            except (TypeError, ValueError):
                missing = False
            if missing:
                return None
        key = _stratum_key(labels or [None], labels is not None, stratum)
        return 0 if labels is None else labels.index(key)

    def _rows(self, Z: Any) -> npt.NDArray:
        return covariate_rows(
            self.target.prepare_Z(Z), len(self.parameter_names)
        )

    def _survival_draws(
        self, x: npt.NDArray, Z: Any, stratum: Any, grid: bool
    ) -> npt.NDArray:
        """Each joint draw's survival function at flat times ``x`` and
        covariates ``Z``: ``(draws, points)``, or ``(draws, rows,
        times)`` on the grid of every row by every time."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        rows = self._rows(Z)
        joint = self._joint()
        k = self._stratum(stratum)
        if k is None:
            H = np.full((len(joint["beta"]), x.size), np.nan)
        else:
            H = _cumulative(self.target.strata[k].cuts, joint["cum"][k], x)
        log_risk = joint["beta"] @ (rows - self.center).T
        if grid:
            H, log_risk = H[:, None, :], log_risk[:, :, None]
        else:
            # (for cri, which has no grid for the refusal to name: #2002)
            check_paired_rows(x.size, len(rows), grid=False)
        with np.errstate(over="ignore", invalid="ignore"):
            total = np.where(H == 0, 0.0, np.exp(log_risk) * H)
            total = np.where(np.isnan(log_risk), np.nan, total)
            out: npt.NDArray = np.exp(-total)
        return out

    def _predict(
        self, fname: str, x: Any, Z: Any, stratum: Any, grid: bool
    ) -> Any:
        sf = self._mean_survival(x, Z, stratum, grid)
        if fname == "sf":
            return sf
        if fname == "ff":
            return 1.0 - sf
        with np.errstate(divide="ignore"):
            # (0.0 - log: Hf is 0, not -0.0, where nothing has happened)
            return 0.0 - np.log(sf)

    # ------------------------------------------------------------------
    # The posterior predictive at covariates
    # ------------------------------------------------------------------
    @keeps_query_shape
    def sf(
        self,
        x: npt.ArrayLike,
        Z: Any,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> Any:
        """
        The posterior predictive survival function at covariates ``Z``:
        the probability that a new unit with those covariates survives
        past ``x``, the uncertainty in the coefficients and in the
        baseline averaged in.

        Parameters
        ----------
        x : array like or scalar
            The times. Survival is 1 up to time 0 and holds its value at
            the grid's last cut (the largest time in the data, by
            default) after it, as ``CoxPH.fit``'s does.
        Z : array like or DataFrame
            The covariates: one row per time, or one row for every time.
        stratum : object, optional
            The stratum of a stratified fit.
        grid : bool, optional
            ``True`` gives every time for every row,
            ``(len(Z),) + x.shape``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> model.sf([2.0, 5.0], [[0.0]]).shape
        (2,)
        >>> model.sf([2.0, 5.0], [[0.0], [1.0], [2.0]], grid=True).shape
        (3, 2)
        >>> bool(model.sf(1e6, [[0.0]]) == model.sf(x.max(), [[0.0]]))
        True
        """
        return self._predict("sf", x, Z, stratum, grid)

    @keeps_query_shape
    def ff(
        self,
        x: npt.ArrayLike,
        Z: Any,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> Any:
        """The posterior predictive probability of failure by ``x`` at
        covariates ``Z``, ``1 - sf`` (see :meth:`sf`).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> bool(abs(model.ff(5.0, [[0.0]])
        ...          + model.sf(5.0, [[0.0]]) - 1) < 1e-12)
        True
        """
        return self._predict("ff", x, Z, stratum, grid)

    @keeps_query_shape
    def Hf(
        self,
        x: npt.ArrayLike,
        Z: Any,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> Any:
        """The cumulative hazard of the posterior predictive
        distribution at covariates ``Z``, ``-log sf`` (see :meth:`sf`;
        the posterior of the baseline's own cumulative hazard is
        :meth:`baseline`).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> bool(model.Hf(5.0, [[0.0]]) > 0)
        True
        """
        return self._predict("Hf", x, Z, stratum, grid)

    def _grid_curve(self, row: npt.NDArray, k: int) -> tuple:
        """One covariate row's predictive failure probability at the
        cuts of stratum ``k``."""
        cuts = self.target.strata[k].cuts
        return cuts, 1.0 - self._mean_survival_row(cuts, row, k)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike, Z: Any, stratum: Any = None) -> Any:
        """
        The quantile function of the posterior predictive distribution
        at covariates ``Z``: the time by which a new unit with those
        covariates has failed with probability ``p``. It inverts
        :meth:`ff`; where ``ff`` has not reached ``p`` by the grid's
        last cut (after which it is held) the quantile is ``nan``.

        Parameters
        ----------
        p : array like or scalar
            Probabilities; outside [0, 1] gives ``nan``, with a warning.
        Z : array like or DataFrame
            One row per probability, or one row for all of them.
        stratum : object, optional
            The stratum of a stratified fit.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> median = model.qf(0.5, [[0.0]])
        >>> bool(abs(model.ff(median, [[0.0]]) - 0.5) < 1e-8)
        True
        """
        from scipy.optimize import brentq

        from surpyval.utils.validation import warn_outside_unit_interval

        p = np.atleast_1d(np.asarray(p, dtype=float))
        warn_outside_unit_interval(p)
        rows = self._rows(Z)
        check_paired_rows(p.size, len(rows), grid=False, at="probability")
        out = np.full(max(p.size, len(rows)), np.nan)
        k = self._stratum(stratum)
        if k is None:
            return out
        rows = np.broadcast_to(rows, (out.size, rows.shape[1]))
        p = np.broadcast_to(p, out.shape)
        curves: dict = {}
        for i, (pi, row) in enumerate(zip(p, rows)):
            if not (0 <= pi <= 1) or not np.all(np.isfinite(row)):
                continue
            key = row.tobytes()
            if key not in curves:
                curves[key] = self._grid_curve(row, k)
            cuts, F = curves[key]
            reached = np.flatnonzero(F >= pi)
            if not reached.size:
                continue
            j = int(reached[0])
            if j == 0 or F[j] == pi:
                out[i] = cuts[j]
                continue

            def gap(t: float, pi: float = pi, row: Any = row) -> float:
                return float(self.ff(t, row[None, :], stratum)) - pi

            out[i] = brentq(gap, cuts[j - 1], cuts[j], xtol=1e-300, rtol=1e-13)
        return out

    def _draw_quantiles(
        self, p: npt.NDArray, rows: npt.NDArray, k: int, joint: dict
    ) -> npt.NDArray:
        """Each joint draw's own quantile at paired ``(p, rows)``:
        ``(draws, points)``, ``inf`` where a draw's curve has not
        reached ``p`` by the last cut (the baseline is held after
        it)."""
        cuts = self.target.strata[k].cuts
        log_risk = joint["beta"] @ (rows - self.center).T
        with np.errstate(all="ignore"):
            level = -np.log1p(-p)[None, :] * np.exp(-log_risk)
            level = np.where((p < 0) | (p > 1), np.nan, level)
        return np.stack(
            [
                _first_passage(cuts, joint["cum"][k], level[:, i])
                for i in range(level.shape[1])
            ],
            axis=1,
        )

    def random(
        self,
        size: int,
        Z: Any,
        random_state: Any = None,
        *,
        stratum: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Lives drawn from the posterior predictive distribution at
        covariates ``Z``: for each, one of the joint draws of the
        coefficients and the baseline at random, and a life from it. A
        life beyond the grid's last cut is ``inf``: the baseline is
        held after it, so the unit never fails, as often as :meth:`sf`
        at the last cut says.

        Parameters
        ----------
        size : int
            The number of lives at each covariate row.
        Z : array like or DataFrame
            The covariate rows.
        random_state : None, int or numpy.random.Generator, optional
            The seed, by the one seed rule (``None``: numpy's global
            stream).
        stratum : object, optional
            The stratum of a stratified fit.

        Returns
        -------
        x : numpy.ndarray
            The ``size`` lives of each row, row after row.
        Z : numpy.ndarray
            The covariate row of each life.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> lives, rows = model.random(5, [[0.0], [1.0]], random_state=3)
        >>> lives.shape, rows.shape
        ((10,), (10, 1))
        """
        from surpyval.utils.rng import as_generator

        rows = np.repeat(self._rows(Z), int(size), axis=0)
        rng = as_generator(random_state)
        joint = self._joint()
        which = rng.integers(0, len(joint["beta"]), size=len(rows))
        u = rng.random(len(rows))
        k = self._stratum(stratum)
        if k is None:
            return np.full(len(rows), np.nan), rows
        log_risk = np.einsum(
            "ij,ij->i", joint["beta"][which], rows - self.center
        )
        with np.errstate(all="ignore"):
            level = -np.log(u) * np.exp(-log_risk)
        out = _first_passage(
            self.target.strata[k].cuts, joint["cum"][k][which], level
        )
        return out, rows

    # ------------------------------------------------------------------
    # Credible intervals
    # ------------------------------------------------------------------
    def cri(
        self,
        x: npt.ArrayLike,
        Z: Any,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        stratum: Any = None,
    ) -> npt.NDArray:
        """
        A credible interval for a function of the model at covariates
        ``Z``: the ``alpha_ci / 2`` and ``1 - alpha_ci / 2`` points of
        the function's value over the joint draws of the coefficients
        and the baseline. After the grid's last cut it holds its value
        there, as every draw's baseline does.

        The interval is formed from 4,096 joint draws (fewer, down to
        256, where the grid is so fine that draws times intervals would
        pass 25 million: ``diagnostics["baseline_draws"]`` says how
        many): at 4,096 an end's Monte Carlo standard error is about
        0.04 of the function's posterior standard deviation, and it
        grows as one over the square root of the draws (:meth:`sf`
        itself has none from the baseline: it is a closed form given
        the coefficients).

        With the default prior on the heights (none), an interval of
        the grid with no failure has height 0, the limit of its
        posterior. So before the first failure, and in a stratum with
        no failure at all, survival is 1 and this interval is ``[1,
        1]``: that is the limit's value (and ``CoxPH.fit``'s), not
        knowledge that nothing can fail there (the fit warns of a
        stratum with no failure, as ``CoxPH.fit`` does). A
        ``baseline_prior`` gives those intervals a width.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or DataFrame
            The covariates: one row per time, or one row for all.
        on : {'sf', 'ff', 'Hf'}, optional
            The function (``'R'`` and ``'F'`` are ``'sf'`` and
            ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            1 minus the credible level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided adds a last ``[lower, upper]`` axis.
        stratum : object, optional
            The stratum of a stratified fit.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> lo, hi = model.cri(5.0, [[0.0]])
        >>> bool(lo < model.sf(5.0, [[0.0]]) < hi)
        True
        >>> bool(np.all(model.cri(1e6, [[0.0]])
        ...             == model.cri(x.max(), [[0.0]])))
        True
        """
        check_alpha_ci(alpha_ci)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        if on not in _ON:
            raise ValueError(
                f"on must be one of {', '.join(_ON)}; got {on!r}. "
                "(quantile_cri gives the interval of a quantile, param_cri "
                "of a coefficient, baseline of the baseline's cumulative "
                "hazard.)"
            )
        levels = interval_levels(alpha_ci, bound)
        flat = np.reshape(np.asarray(x, dtype=float), -1)
        draws = self._survival_draws(flat, Z, stratum, False)
        # (one time for several covariate rows, as sf takes them)
        shape = paired_shape(x, draws.shape[1])
        out = []
        for level in levels:
            # (ff and Hf fall in sf: their interval is sf's, turned
            # over, so that the three agree exactly)
            at = level if on == "sf" else 1.0 - level
            sf = _draw_quantile(draws, at)
            with np.errstate(divide="ignore"):
                value = (
                    sf
                    if on == "sf"
                    else (1.0 - sf if on == "ff" else 0.0 - np.log(sf))
                )
            out.append(np.reshape(value, shape))
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    @keeps_query_shape
    def quantile_cri(
        self,
        p: npt.ArrayLike,
        Z: Any,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        stratum: Any = None,
    ) -> npt.NDArray:
        """
        A credible interval for the ``p`` quantile of life at
        covariates ``Z`` (a median life, a B10 life): the posterior's
        points of each joint draw's own quantile. An end that is beyond
        the grid's last cut (too many draws have not reached ``p`` by
        then, the baseline being held after it) is ``nan``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> lo, hi = model.quantile_cri(0.25, [[0.0]])
        >>> bool(lo < model.qf(0.25, [[0.0]]) < hi)
        True
        """
        check_alpha_ci(alpha_ci)
        from surpyval.utils.validation import warn_outside_unit_interval

        levels = interval_levels(alpha_ci, bound)
        flat = np.reshape(np.asarray(p, dtype=float), -1)
        warn_outside_unit_interval(flat, "quantile_cri")
        rows = self._rows(Z)
        check_paired_rows(flat.size, len(rows), grid=False, at="probability")
        size = max(flat.size, len(rows))
        flat = np.broadcast_to(flat, (size,))
        rows = np.broadcast_to(rows, (size, rows.shape[1]))
        k = self._stratum(stratum)
        if k is None:
            per_draw = np.full((2, size), np.nan)
        else:
            per_draw = self._draw_quantiles(flat, rows, k, self._joint())
        shape = paired_shape(p, size)
        out = [
            np.reshape(_draw_quantile(per_draw, level), shape)
            for level in levels
        ]
        return np.stack(out, axis=-1) if len(out) == 2 else out[0][()]

    def param_cri(
        self, name: str, alpha_ci: float = 0.05, bound: str = "two-sided"
    ) -> npt.NDArray:
        """
        A credible interval for a coefficient, by its name (``coef_0``,
        or its column's).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> model.param_cri("coef_0").shape
        (2,)
        """
        check_alpha_ci(alpha_ci)
        return super().param_cri(name, alpha_ci, bound)

    def hazard_ratios(self, alpha_ci: float = 0.05) -> dict:
        """
        Each covariate's hazard ratio, ``exp`` of its coefficient: the
        posterior median and the credible interval,
        ``{name: (median, lower, upper)}``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> median, lo, hi = model.hazard_ratios()["coef_0"]
        >>> bool(lo < median < hi)
        True
        """
        check_alpha_ci(alpha_ci)
        out = {}
        for i, name in enumerate(self.parameter_names):
            lo, hi = self.param_cri(name, alpha_ci)
            out[name] = (
                float(np.exp(self.params[i])),
                float(np.exp(lo)),
                float(np.exp(hi)),
            )
        return out

    def baseline(
        self, stratum: Any = None, alpha_ci: float = 0.05, Z: Any = None
    ) -> dict:
        """
        The posterior of the baseline's cumulative hazard at the grid's
        cuts: its mean and credible interval.

        Parameters
        ----------
        stratum : object, optional
            The stratum of a stratified fit.
        alpha_ci : float, optional
            1 minus the credible level. Default 0.05.
        Z : array like, optional
            The covariates the baseline is for (one row). By default
            covariates of 0, as ``CoxPH.fit``'s ``H0``.

        Returns
        -------
        dict
            ``x`` (the cuts after time 0), ``H0`` (the posterior mean of
            the cumulative hazard at each), ``lower`` and ``upper``.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> base = model.baseline()
        >>> sorted(base)
        ['H0', 'lower', 'upper', 'x']
        >>> bool(np.all(np.diff(base["H0"]) >= 0))
        True
        """
        check_alpha_ci(alpha_ci)
        lo_level, hi_level = interval_levels(alpha_ci, "two-sided")
        k = self._stratum(stratum)
        if k is None:
            raise ValueError("stratum is missing; give one of the fit's.")
        row = (
            np.zeros((1, len(self.parameter_names)))
            if Z is None
            else self._rows(Z)
        )
        if len(row) != 1:
            raise ValueError(
                f"Z must be one covariate row; got {len(row)}. Call "
                "baseline once for each."
            )
        joint = self._joint()
        mean = self._mean_points()
        s = self.target.strata[k]
        with np.errstate(over="ignore", invalid="ignore"):
            risk = np.exp(joint["beta"] @ (row[0] - self.center))
            cum = joint["cum"][k][:, 1:]
            draws = np.where(cum == 0, 0.0, risk[:, None] * cum)
            # the mean in closed form given the coefficients (a gamma's
            # mean, shape over rate), averaged over them
            at = np.exp(mean["beta"] @ (row[0] - self.center))
            steps = s.by_interval(s.shape * s.widths[s.of] * mean["scale"][k])
            exact = np.cumsum(
                np.where(steps > 0, at[:, None] * steps, 0.0), axis=1
            )
            exact = (exact * mean["w"][:, None]).sum(axis=0)
        return {
            "x": s.cuts[1:].copy(),
            "H0": exact,
            "lower": _draw_quantile(draws, lo_level),
            "upper": _draw_quantile(draws, hi_level),
        }

    # ------------------------------------------------------------------
    # Models at points of the posterior
    # ------------------------------------------------------------------
    def at_params(self) -> PiecewiseExponentialPH:
        """The plug-in model: the coefficients at their posterior
        medians, and each height at its posterior mean given them (with
        the default priors, the baseline ``CoxPH.fit`` gives at those
        coefficients, Efron's or Breslow's).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> bool(0 < model.at_params().sf(5.0, [[0.0]]) < 1)
        True
        """
        out: PiecewiseExponentialPH = self.target.with_params(self.params)
        return out

    def _models(self, beta: npt.NDArray, cum: list) -> list:
        target = self.target
        out = []
        for i, b in enumerate(beta):
            baselines = {
                s.label: (s.cuts, np.diff(cum[k][i]) / s.widths)
                for k, s in enumerate(target.strata)
            }
            out.append(
                PiecewiseExponentialPH(
                    b, self.center, baselines, target.prepare_Z
                )
            )
        return out

    def draw_models(self, k: int = 100, random_state: Any = None) -> list:
        """
        ``k`` models, one per joint posterior draw of the coefficients
        and the baseline's heights
        (:class:`~surpyval.bayes.cox.PiecewiseExponentialPH`).

        Parameters
        ----------
        k : int, optional
            How many. Default 100.
        random_state : None, int or numpy.random.Generator, optional
            The seed, by the one seed rule (``None``: numpy's global
            stream).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> models = model.draw_models(3, random_state=1)
        >>> len(models), models[0].sf(5.0, [[0.0]]).shape
        (3, ())
        """
        from surpyval.utils.rng import as_generator

        rng = as_generator(random_state)
        beta = self.posterior.draws(
            int(k), random_state=int(rng.integers(0, 2**31 - 1))
        )
        cum = [
            self._cumulative_draws(beta, j, rng)
            for j in range(len(self.target.strata))
        ]
        return self._models(beta, cum)

    def function_draws(self, fn: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """
        A function of the model at every joint draw of the coefficients
        and the baseline: ``(values, weights)``.

        Parameters
        ----------
        fn : callable
            ``fn(model)`` of a
            :class:`~surpyval.bayes.cox.PiecewiseExponentialPH`,
            returning a number or an array.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> lo, hi = model.function_cri(
        ...     lambda m: m.sf(5.0, [[1.0]]) / m.sf(5.0, [[0.0]]))
        >>> bool(lo < hi < 1)
        True
        """
        joint = self._joint()
        models = self._models(joint["beta"], joint["cum"])
        with ignoring_warnings(), np.errstate(all="ignore"):
            values = np.stack([np.asarray(fn(m), dtype=float) for m in models])
        return values, np.full(len(models), 1.0 / len(models))

    # ------------------------------------------------------------------
    # What a Bayesian Cox fit does not have
    # ------------------------------------------------------------------
    def _refuse_cb(self, what: str, instead: str) -> Any:
        raise ValueError(
            f"A Bayesian fit has credible intervals, not confidence "
            f"bounds: use {instead} in place of {what}."
        )

    def cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: a Bayesian fit's interval is :meth:`cri`."""
        return self._refuse_cb("cb", "cri(x, Z, on=...)")

    def quantile_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`quantile_cri`."""
        return self._refuse_cb("quantile_cb", "quantile_cri(p, Z)")

    def param_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`param_cri`."""
        return self._refuse_cb("param_cb", "param_cri(name)")

    def _refuse_rate(self, what: str) -> Any:
        raise ValueError(
            f"A Bayesian Cox fit has no {what}: its baseline has a height "
            "for every interval of the grid (by default one between each "
            "pair of neighbouring times in the data), so a hazard or a "
            "density would be the grid's, not the data's. Use Hf, sf or "
            "ff with cri(x, Z, on=...), baseline() for the baseline's "
            "cumulative hazard, or a parametric fitter's fit_bayes (such "
            "as WeibullPH.fit_bayes) for a smooth hazard."
        )

    def hf(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: the baseline is a step for every interval, which has
        no hazard rate to report. Use :meth:`Hf`."""
        return self._refuse_rate("hf")

    def df(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: the baseline is a step for every interval, which has
        no density to report. Use :meth:`ff`."""
        return self._refuse_rate("df")

    def _refuse_criterion(self, what: str) -> Any:
        raise ValueError(
            f"{what} is not available for a Bayesian Cox fit: the "
            "coefficients' posterior comes from the marginal likelihood, "
            "the baseline integrated out, which is not a sum of one term "
            "per row, and with a height for every interval the criterion's "
            "effective number of parameters would be the baseline's. "
            "Compare parametric proportional hazards fits (such as "
            "WeibullPH.fit_bayes) by waic() and loo(), or Cox fits by "
            "CoxPH.fit(...).aic()."
        )

    def waic(self) -> Any:
        """Refuses: see :meth:`loo`."""
        return self._refuse_criterion("WAIC")

    def loo(self) -> Any:
        """Refuses: the marginal likelihood is not a sum over rows.
        Compare parametric fits by their ``waic()`` and ``loo()``."""
        return self._refuse_criterion("LOO")

    def as_prior(
        self, weight: float = 1.0, param: Any = None, widen: float = 1.0
    ) -> Any:
        """
        The coefficients' posterior as the prior of another fit with the
        same covariates (a later study): a normal fitted to it, its
        covariance divided by ``weight`` and widened by ``widen``, for
        every coefficient or for those named in ``param``. (The baseline
        is not carried: give the later fit a ``baseline_prior``.)

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> earlier = sp.CoxPH.fit_bayes(x, Z)
        >>> later = sp.CoxPH.fit_bayes(
        ...     x, Z, priors={"coef_0": earlier.as_prior(param="coef_0")})
        >>> a, b = earlier.param_cri("coef_0"), later.param_cri("coef_0")
        >>> bool(b[1] - b[0] < a[1] - a[0])
        True
        """
        names = list(self.posterior.free_names)
        return super().as_prior(
            weight, names if param is None else param, widen
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def summary(self, alpha_ci: float = 0.05) -> str:
        """The fit in words: the data, the priors (the defaults
        marked), the baseline's grid and the prior on its heights, the
        posterior of each coefficient and how it was computed.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.normal(size=(40, 1))
        >>> x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
        >>> model = sp.CoxPH.fit_bayes(x, Z)
        >>> "coef_0: default: Normal(0," in model.summary()
        True
        >>> "a cut at every distinct time" in model.summary()
        True
        """
        check_alpha_ci(alpha_ci)
        # (the comparison's ties are the fit's own)
        ties = str(self.mle.tie_method).capitalize()
        lines = [
            (
                line.replace("max. lik.", f"max. partial lik. ({ties})")
                if line.startswith("Posterior")
                else line
            )
            for line in super().summary(alpha_ci).split("\n")
        ]
        target = self.target
        cells = [s.widths.size for s in target.strata]
        last = [float(s.cuts[-1]) for s in target.strata]
        count = (
            f"{cells[0]} intervals"
            if len(cells) == 1
            else f"{min(cells)} to {max(cells)} intervals a stratum"
        )
        until = (
            f"{last[0]:.4g}"
            if len(set(last)) == 1
            else "each stratum's last cut"
        )
        said = target.said
        extra = [
            "Baseline: piecewise-constant hazard, "
            f"{count} ({said.get('grid', 'the grid given')}); held after "
            f"{until}",
            f"  heights: {said.get('heights', '')}",
        ]
        at = lines.index("Priors:") + 1
        while at < len(lines) and lines[at].startswith("  "):
            at += 1
        return "\n".join(lines[:at] + extra + lines[at:])


def _draw_quantile(draws: npt.NDArray, level: float) -> npt.NDArray:
    """The ``level`` point of each column of ``draws`` (equal weights):
    ``nan`` for a column with a missing draw, or whose point falls among
    draws that are infinite (a quantile past the grid's last cut)."""
    draws = np.asarray(draws, dtype=float)
    K = len(draws)
    out = np.full(draws.shape[1], np.nan)
    known = ~np.isnan(draws).any(axis=0)
    if known.any():
        with np.errstate(invalid="ignore"):
            out[known] = weighted_quantile(
                draws[:, known], np.full(K, 1.0 / K), level
            )
    return np.where(np.isfinite(out), out, np.nan)


__all__ = [
    "BayesianCox",
    "CoxTarget",
    "PiecewiseExponentialPH",
    "Stratum",
    "fit",
    "fit_from_df",
    "from_mle",
    "refuse_options",
]
