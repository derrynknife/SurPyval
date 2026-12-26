"""The Littlewood-Verrall model of software failures: a fix may make the
software better or worse.

The time from failure ``i - 1`` to failure ``i`` is exponential with a
rate ``lambda_i`` that is itself uncertain: gamma with shape ``alpha``
and rate ``psi(i)``, where ``psi`` grows with ``i`` (``beta0 + beta1 i``,
or with ``i**2``). So the rates fall on average, which is reliability
growth, but any one fix may leave the rate higher than before. With the
rate integrated out each gap is Pareto,

.. math::
    f(t_i) = \\frac{\\alpha\\, \\psi(i)^{\\alpha}}
    {(\\psi(i) + t_i)^{\\alpha + 1}}, \\qquad
    S(t_i) = \\left(\\frac{\\psi(i)}{\\psi(i) + t_i}\\right)^{\\alpha},

and the gaps are independent, so the log-likelihood is a sum over them
(a test that goes on after the last failure adds the log of ``S`` at the
time since it, with ``psi(n + 1)``).

As ``alpha`` grows with ``psi / alpha`` held, the gamma closes on a
point and the gaps become exponential with the mean ``psi(i) / alpha``:
a model with no scatter in the rates. Data whose gaps are no more
scattered than that are fitted best at that edge, where ``alpha`` has no
finite estimate; the fit says so, by comparing its likelihood with that
of the limit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.stats import gamma as gamma_dist
from scipy.stats import norm

from surpyval.recurrent.inference import check_alpha_ci
from surpyval.recurrent.parametric._no_best_fit import (
    run_offs_are_kept,
    run_offs_kept,
)
from surpyval.serialisation import (
    ARRAY,
    FLOATS,
    INT,
    Field,
    Maximum,
    SerialisableMixin,
)
from surpyval.univariate.parametric.fitters import verify_or_polish
from surpyval.utils.dataframe import fit_from_columns
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import numerical_hessian
from surpyval.utils.no_maximum import (
    NoFiniteMaximumError,
    estimates_only_active,
    reached,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.recurrent_data import accepts_recurrent_surpyval_data
from surpyval.utils.shapes import keeps_query_shape, numeric_array
from surpyval.utils.surpyval_data import SurpyvalData, notation_as_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    BOUNDS,
    check_bound_method,
    check_option,
    warn_past_tested,
)
from surpyval.utils.ways_out import names_its_missing_bounds

from ._gap_cover import (
    best_limit_ends,
    better_than_limits,
    no_best_gaps,
    prove_gaps,
)
from .jelinski_moranda import _NO_BCA, _campaign, _from_data

#: The forms of ``psi(i)``: the power of the failure number it is linear
#: in.
PSI = {"linear": 1, "quadratic": 2}

#: Why a single campaign has no bootstrap bound (DECISIONS, D2, 10 Dec
#: 2026).
_ONE_SERIES = (
    "one campaign is one series of failures, and the case bootstrap "
    "resamples independent units, of which a single series has none: "
    "its failures are one dependent sequence (Efron and Tibshirani 1993, "
    "ch. 8; Davison and Hinkley 1997, section 8.2)"
)

#: Why a model without its failure times has no parametric bootstrap.
_NO_SIMULATION = (
    "it simulates the campaign again as it was run (to its last failure, "
    "or to the end of testing), and this model does not hold its failure "
    "times (it was built from its parameters or restored with from_dict "
    "/ from_json)",
    "method='wald' or method='lr', or refit it to the data",
)


class _NoAlpha(NoFiniteMaximumError):
    """A fit's refusal where ``alpha`` has no finite estimate: the
    likelihood keeps rising toward the limit (exponential gaps with a
    steadily changing mean). ``ends`` are the limit's mean gaps, at the
    first and at the next."""

    ends: tuple[float, float] = (np.nan, np.nan)


class _RunOff:
    """A parametric bootstrap refit whose ``alpha`` runs off (gaps no
    more scattered than exponential ones): a run-off of a shape, with
    ``beta0`` and ``beta1`` moving with it, so the refit has no value of
    any parameter (``nan``), left out of each bound and counted, and a
    bound refused past half (DECISIONS, #1684 (b)). What it predicts has a
    value, that of the limit it ran to: ``now``, as the model's ``_now``
    gives it, with no scatter in the rates."""

    def __init__(self, ends: tuple[float, float] = (np.nan, np.nan)) -> None:
        self.params = np.full(3, np.nan)
        self.now = np.r_[0.0, ends]


#: What leaves a simulated campaign with no value of a parameter.
_NO_VALUE = (
    "a simulated campaign whose gaps are no more scattered than "
    "exponential ones, whose alpha has no finite estimate (it runs off), or "
    "one that reaches a failure whose psi(i) <= 0, where the fitted model is "
    "not defined"
)


def _over_scatter(function: Any, s: float, v: np.ndarray) -> np.ndarray:
    """``function(s v) / s`` for ``log1p`` or ``expm1``, and its limit
    ``v`` at a scatter ``s`` of 0."""
    return v if s == 0 else function(s * v) / s


#: A fit must beat the model's limit (exponential gaps, no scatter in the
#: rates) by more than this much log-likelihood to have a finite alpha.
LIMIT_MARGIN = 1e-6


class _Gaps:
    """One campaign's gaps and the likelihoods of them."""

    def __init__(self, gaps: np.ndarray, since: float, power: int) -> None:
        self.t = np.asarray(gaps, dtype=float)
        self.n = self.t.size
        self.since = float(since)
        self.power = power
        #: psi is linear in g: from its value at the first gap (g = 0) to
        #: its value at the gap after the last failure (g = 1)
        index = np.arange(1.0, self.n + 2.0) ** power
        self.g = (index - 1.0) / (index[-1] - 1.0)

    def psi(self, first: float, last: float) -> np.ndarray:
        """``psi`` at gaps 1 to n + 1, from its two ends."""
        return first + (last - first) * self.g

    def betas(self, first: Any, last: Any) -> tuple[Any, Any]:
        """``(beta0, beta1)`` of ``psi(i) = beta0 + beta1 i**power``."""
        span = float((self.n + 1.0) ** self.power - 1.0)
        beta1 = (last - first) / span
        return first - beta1, beta1

    def ends(self, beta0: Any, beta1: Any) -> tuple[Any, Any]:
        return (
            beta0 + beta1,
            beta0 + beta1 * float((self.n + 1.0) ** self.power),
        )

    def log_likelihood(self, alpha: float, first: float, last: float) -> float:
        psi = self.psi(first, last)
        own, after = psi[:-1], psi[-1]
        with np.errstate(all="ignore"):
            # alpha log(psi) - (alpha + 1) log(psi + t), written so that
            # it keeps its digits as alpha grows
            value = np.sum(
                np.log(alpha)
                - alpha * np.log1p(self.t / own)
                - np.log(own + self.t)
            ) - alpha * np.log1p(self.since / after)
        return float(value) if np.isfinite(value) else -np.inf

    def log_likelihoods(
        self, alpha: np.ndarray, first: np.ndarray, last: np.ndarray
    ) -> np.ndarray:
        """:meth:`log_likelihood` at many points at once (one value each
        of ``alpha``, ``first`` and ``last`` a point)."""
        out = np.empty(np.shape(alpha))
        block = max(int(2e6 / (self.n + 1)), 1)
        with np.errstate(all="ignore"):
            for k in range(0, out.size, block):
                a = alpha[k : k + block, None]
                psi = (
                    first[k : k + block, None]
                    + (last - first)[k : k + block, None] * self.g
                )
                own, after = psi[:, :-1], psi[:, -1]
                out[k : k + block] = np.sum(
                    np.log(a)
                    - a * np.log1p(self.t / own)
                    - np.log(own + self.t),
                    axis=1,
                ) - a[:, 0] * np.log1p(self.since / after)
        return np.where(np.isfinite(out), out, -np.inf)

    def mp_log_likelihood(self, alpha: Any, beta0: Any, beta1: Any) -> Any:
        """``log_likelihood`` at 50 digits, for the check of a far
        likelihood-ratio root (``_likelihood_ratio.precision``): ``alpha``
        and ``psi`` run to infinity together along the valley to the
        limit (#1690). Minus infinity where ``psi`` is not positive at
        every gap."""
        from surpyval._likelihood_ratio.precision import mpmath

        power = self.power
        total = mpmath.mpf(0)
        for i, t in enumerate(self.t, start=1):
            psi = beta0 + beta1 * mpmath.mpf(i) ** power
            if psi <= 0:
                return mpmath.ninf
            total += (
                mpmath.log(alpha)
                - alpha * mpmath.log1p(mpmath.mpf(t) / psi)
                - mpmath.log(psi + mpmath.mpf(t))
            )
        after = beta0 + beta1 * mpmath.mpf(self.n + 1) ** power
        if after <= 0:
            return mpmath.ninf
        return total - alpha * mpmath.log1p(mpmath.mpf(self.since) / after)

    def limit_log_likelihood(self, first: float, last: float) -> float:
        """The log-likelihood of exponential gaps with means linear from
        ``first`` to ``last``: the model as alpha grows without bound."""
        mean = self.psi(first, last)
        with np.errstate(all="ignore"):
            value = (
                np.sum(-np.log(mean[:-1]) - self.t / mean[:-1])
                - self.since / mean[-1]
            )
        return float(value) if np.isfinite(value) else -np.inf

    def starts(self) -> tuple[float, float]:
        """Rough mean gaps at the start and at the end."""
        third = max(self.n // 3, 1)
        scale = float(np.mean(self.t)) or 1.0
        first = max(float(np.mean(self.t[:third])), 1e-3 * scale)
        last = max(float(np.mean(self.t[-third:])), 1e-3 * scale)
        return first, last

    def best_limit(self) -> float:
        """The greatest log-likelihood of the limit."""
        return self.limit_fit()[0]

    def limit_fit(self) -> tuple[float, float, float]:
        """The limit's fit: its greatest log-likelihood, and the ends
        ``(first, last)`` of the mean gaps, linear in ``g``, where it is
        reached."""
        first, last = self.starts()

        def objective(u: np.ndarray) -> float:
            value = -self.limit_log_likelihood(*np.exp(u))
            return value if np.isfinite(value) else 1e300

        res = minimize(
            objective,
            np.log([first, last]),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
        )
        ends = np.exp(res.x)
        # (there can be two peaks, and the search is run from one start)
        there = best_limit_ends(self)
        with np.errstate(divide="ignore"):
            found = -objective(np.log(there))
        if found > 1e-9 - float(res.fun):
            return found, *there
        return -float(res.fun), float(ends[0]), float(ends[1])

    def limit_fit_held(self, idx: int) -> float:
        """The limit's greatest log-likelihood with the coefficient ``idx``
        of its mean gaps ``m(i) = m0 + m1 i**power`` (1 for ``m0``, 2 for
        ``m1``) held to the sign opposite the one its fit gives
        (``limit_fit``): the limit a side of ``beta0 = alpha m0`` or
        ``beta1 = alpha m1`` runs to where it runs against that sign.
        Its maximum is on the coefficient's 0 or inside the region the
        sign leaves, and both are searched: on 0 the means are
        proportional to known weights, constant (``m1``) or
        ``i**power`` (``m0``), and their scale has a closed form, the
        exposure over the failures (the exponential's)."""
        _, first, last = self.limit_fit()
        m0, m1 = self.betas(first, last)
        held = m0 if idx == 1 else m1
        index = np.arange(1.0, self.n + 2.0) ** self.power
        w = np.ones(self.n + 1) if idx == 2 else index
        scale = (np.sum(self.t / w[:-1]) + self.since / w[-1]) / self.n
        best = self.limit_log_likelihood(scale * w[0], scale * w[-1])
        top = float(index[-1])
        sign = -1.0 if held > 0 else 1.0

        def ends(u: np.ndarray) -> tuple[float, float]:
            # (first, last) with the coefficient of the held sign: m1 <= 0
            # is last <= first; m0 <= 0 is first <= last / top (and the
            # reverse for a sign of +1)
            a, b = float(np.exp(u[0])), float(np.exp(-np.exp(u[1])))
            if idx == 2:
                return (a, a * b) if sign < 0 else (a * b, a)
            return (a * b / top, a) if sign < 0 else (a, a * b * top)

        def objective(u: np.ndarray) -> float:
            value = -self.limit_log_likelihood(*ends(u))
            return value if np.isfinite(value) else 1e300

        res = minimize(
            objective,
            [np.log(scale * w[-1]), 0.0],
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
        )
        return max(best, -float(res.fun))

    def little_scatter(self) -> bool:
        """Whether the gaps look no more scattered about a steadily changing
        mean than exponential ones, or not by much: whether to look first if
        that limit is the best (the mean square of an exponential time is
        twice the square of its mean). It is a guess, and proves nothing."""
        ratio = self.t / self.psi(*self.starts())[:-1]
        return bool(np.mean(ratio**2) < 2.5 * np.mean(ratio) ** 2)

    def search(self, alpha: float | None = None) -> tuple:
        """The maximum of the likelihood (over the two ends of psi only,
        with ``alpha`` given): ``(u, log-likelihood, objective)`` with
        ``u`` the logs of the free parameters."""
        first, last = self.starts()

        if alpha is None:

            def objective(u: np.ndarray) -> float:
                value = -self.log_likelihood(*np.exp(u))
                return value if np.isfinite(value) else 1e300

            trials = [
                np.log(
                    [a, first * max(a - 1.0, 0.5), last * max(a - 1.0, 0.5)]
                )
                for a in (1.5, 4.0, 20.0)
            ]
        else:

            def objective(u: np.ndarray) -> float:
                value = -self.log_likelihood(alpha, *np.exp(u))
                return value if np.isfinite(value) else 1e300

            scale = max(alpha - 1.0, 0.5)
            trials = [np.log([first * scale, last * scale])]
        best = None
        for start in trials:
            res = minimize(
                objective,
                start,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 6000},
            )
            if best is None or res.fun < best.fun:
                best = res
        return best, objective


#: Why there is no best fit where ``psi`` falls to 0 at the next failure.
_NO_PSI = (
    "The Littlewood-Verrall model has no maximum-likelihood fit to these "
    "data: the gaps shrink so fast that the likelihood keeps rising as psi(i) "
    "falls to 0 at the next failure, which would then come at once, and the "
    "test ended at the last failure, so nothing says that it did not. Give "
    "the time tested since the last failure (a c=1 row), or fit a model of a "
    "rate that rises (CrowAMSAA)."
)


def _no_alpha(
    fitted: float | None, limit: tuple[float, float, float]
) -> _NoAlpha:
    """The refusal of gaps with no estimate of ``alpha``: a search ended at
    the log-likelihood ``fitted``, or (``None``) none was needed, and
    ``limit`` is the limit's fit."""
    shown = (
        "log-likelihood {:.6g} for the limit, more than at any alpha".format(
            limit[0]
        )
        if fitted is None
        else "log-likelihood {:.6g} at the search's end, {:.6g} for the "
        "limit".format(fitted, limit[0])
    )
    refusal = _NoAlpha(
        "The times between failures are no more scattered than "
        "exponential times with a steadily changing mean would "
        "be, so the Littlewood-Verrall model's alpha has no "
        "estimate: the likelihood keeps rising as alpha grows "
        f"without bound ({shown}). Its uncertainty about each "
        "rate is not needed for these data. Fit a model without "
        "it and compare with aic(): MusaOkumoto or GoelOkumoto "
        "(Poisson processes) or JelinskiMoranda."
    )
    refusal.ends = (limit[1], limit[2])
    return refusal


def _proven(
    data: _Gaps, res: Any, objective: Any
) -> tuple[Any, float | None, bool | None]:
    """The search's answer, and the most that its log-likelihood can be below
    the greatest there is, where that is proven (``_gap_cover``). Where a
    model that is more likely turns up, the search is run again from
    there; last comes whether what it found passed the checks of a maximum
    (``None`` where it was not run)."""
    passed = None
    for again in (True, False):
        gap, better = prove_gaps(data, np.exp(res.x))
        if better is None or not again:
            break
        other = minimize(objective, np.log(better), method="Nelder-Mead")
        other, checked = verify_or_polish(
            objective, other, float(data.n), numerical=True
        )
        if not other.fun < res.fun:
            break
        res, passed = other, checked
    return res, gap, passed


def _read(x: Any, c: Any, gaps: bool) -> tuple:
    """The gaps and the time tested since the last failure."""
    x = notation_as_data(x)
    if isinstance(x, SurpyvalData):
        x, c = _from_data(x, c, "Littlewood-Verrall")
    try:
        _, failures, end = _campaign(x, c, gaps)
    except ValueError as error:
        raise ValueError(
            str(error)
            .replace("Jelinski-Moranda", "Littlewood-Verrall")
            .replace("fit GoelOkumoto", "fit GoelOkumoto (an NHPP)")
            .replace("has two parameters", "has three parameters")
        ) from None
    spans = np.diff(failures, prepend=0.0)
    if np.any(spans <= 0):
        raise NoFiniteMaximumError(
            "{} of the times between failures are 0 (failures at the "
            "same time, or one at time 0): the likelihood has no greatest "
            "value, as it rises without end as psi(i) falls to 0. "
            "Record each failure's own "
            "time.".format(int(np.sum(spans <= 0)))
        )
    return spans, float(end - failures[-1]), failures


@singleton_fitter
class LittlewoodVerrall(FitterRepr):
    """
    The Littlewood-Verrall software reliability model: the time to the
    ``i``-th failure is exponential with a rate that is itself random,
    gamma with shape ``alpha`` and rate ``psi(i) = beta0 + beta1 i`` (or
    ``beta0 + beta1 i**2``). The rates fall on average as failures are
    fixed, but a fix can make things worse: the model does not suppose
    that every fix works, nor that there is a fixed number of faults.

    It is fitted by maximum likelihood to one test campaign's times
    between failures, each of which is Pareto once the rate is integrated
    out. Its predictions of the next failure carry the uncertainty about
    the rate: :meth:`LittlewoodVerrallModel.next_failure_sf` is a Pareto
    survival function, with a heavier tail than an exponential's.

    ``LittlewoodVerrall`` is an instance of this class; ``fit`` and
    ``from_params`` return a
    :class:`~surpyval.recurrent.LittlewoodVerrallModel`.

    References
    ----------
    Littlewood, B. and Verrall, J. L. (1973), "A Bayesian reliability
    growth model for computer software", Journal of the Royal Statistical
    Society C 22(3), 332-346.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import LittlewoodVerrall
    >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
    >>> gaps = truth.random(200, random_state=1)
    >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
    >>> model.params.round(2)
    array([ 4.64, 17.65,  3.19])
    >>> model.next_failure_sf([10.0, 100.0]).round(3)
    array([0.933, 0.519])
    """

    #: The ``repr`` (#614)
    fitter_kind = "rate-uncertainty model fitter"
    name = "Littlewood-Verrall"
    parameter_names = ["alpha", "beta0", "beta1"]

    @takes_unit
    @accepts_recurrent_surpyval_data
    def fit(
        self,
        x: ArrayLike,
        c: ArrayLike | None = None,
        *,
        gaps: bool = False,
        psi: str = "linear",
    ) -> LittlewoodVerrallModel:
        """
        Fit the model to one test campaign by maximum likelihood.

        Parameters
        ----------
        x : array_like
            The failure times, from the start of testing; or, with
            ``gaps=True``, the times between failures in the order they
            happened. At least two failures, at different times; with few
            of them there is often no estimate of ``alpha``.
        c : array_like, optional
            0 for a failure and 1 for the end of testing (one row, after
            the last failure; with ``gaps=True`` the last value of ``x``
            is then the time tested since the last failure). Default:
            every row a failure, the test ending at the last.
        gaps : bool, optional
            Whether ``x`` is the times between failures. Default False.
            Keyword only.
        psi : {'linear', 'quadratic'}, optional
            How ``psi`` grows with the failure number ``i``: ``beta0 +
            beta1 i`` (default) or ``beta0 + beta1 i**2``. Keyword only.

        Returns
        -------
        LittlewoodVerrallModel
            The fitted model.

        Raises
        ------
        ValueError
            Where the gaps are no more scattered than exponential times
            with a growing mean would be: the likelihood then rises for
            ever as ``alpha`` grows, and there is no estimate. The
            message says so and what to fit instead.
        """
        check_option("psi", psi, tuple(PSI))
        spans, since, failures = _read(x, c, gaps)
        data = _Gaps(spans, since, PSI[psi])
        # (a bootstrap's refits need no proof)
        plain = run_offs_are_kept() or estimates_only_active()
        limit = None
        if not plain and data.little_scatter():
            limit = data.limit_fit()
            if no_best_gaps(data) == "alpha":
                raise _no_alpha(None, limit)
        best, objective = data.search()
        fitted = -float(best.fun)
        res, verified = verify_or_polish(
            objective, best, float(data.n), numerical=True
        )
        gap = None
        if not plain:
            res, gap, again = _proven(data, res, objective)
            verified = verified if again is None else again
        state = reached(verified, proven=gap is not None)
        if gap is None:
            limit = data.limit_fit() if limit is None else limit
            at_limit = not -float(res.fun) > limit[0] + LIMIT_MARGIN
            if at_limit and plain:
                raise _no_alpha(fitted, limit)
            if at_limit or not (plain or verified):
                runs = no_best_gaps(data)
                if runs == "alpha":
                    raise _no_alpha(fitted, limit)
                if runs == "psi":
                    raise NoFiniteMaximumError(_NO_PSI)
            start = better_than_limits(data) if at_limit else None
            if start is not None:
                # There is a best model, and the search stopped short of it
                res, verified = verify_or_polish(
                    objective,
                    minimize(objective, np.log(start), method="Nelder-Mead"),
                    float(data.n),
                    numerical=True,
                )
                res, gap, again = _proven(data, res, objective)
                verified = verified if again is None else again
                state = reached(verified, proven=gap is not None)
                if gap is None and not verified:
                    warn_unverified("The Littlewood-Verrall fit")
            elif at_limit:
                # (not proven: no fit is refused for it)
                state = "no finite maximum"
                warn_no_maximum(
                    "the Littlewood-Verrall likelihood is no higher anywhere "
                    "the search went than in the limit as alpha grows without "
                    "bound",
                    "The reported alpha, beta0 and beta1 are only where the "
                    "search stopped, and their standard errors and bounds "
                    "mean nothing",
                    "fit MusaOkumoto or GoelOkumoto and compare them with "
                    "aic()",
                )
            elif not verified:
                warn_unverified("The Littlewood-Verrall fit")
        return self._fitted_model(
            data,
            res.x,
            psi,
            failures,
            state,
            gap,
        )

    def _fitted_model(
        self,
        data: _Gaps,
        u: np.ndarray,
        psi: str,
        failures: np.ndarray,
        maximum: str,
        gap: float | None = None,
    ) -> LittlewoodVerrallModel:
        """The model of ``data`` at ``u``, the logs of alpha and of the
        two ends of psi."""
        alpha, first, last = np.exp(u)
        beta0, beta1 = data.betas(first, last)
        model = LittlewoodVerrallModel()
        model.dist = self
        model.psi_form = psi
        model.params = np.array([alpha, beta0, beta1])
        model.n = data.n
        model.how = "MLE"
        model.maximum, model.maximum_gap = maximum, gap
        model._data = data
        model._u = np.asarray(u, dtype=float)
        model.x = failures
        return model

    @takes_unit
    def fit_from_df(
        self,
        df: Any,
        x_col: str = "x",
        c_col: str | None = None,
        *,
        gaps: bool = False,
        psi: str = "linear",
    ) -> LittlewoodVerrallModel:
        """
        Fit the model to one campaign held in a ``pandas.DataFrame``:
        ``x_col`` the column of failure times (or of times between
        failures, with ``gaps=True``), ``c_col`` that of 0 (a failure)
        and 1 (the end of testing), if there is one. See :meth:`fit`.
        """
        return fit_from_columns(self, locals())

    @takes_unit
    @accepts_recurrent_surpyval_data
    def fit_bayes(
        self,
        x: ArrayLike,
        c: ArrayLike | None = None,
        *,
        gaps: bool = False,
        psi: str = "linear",
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
    ) -> Any:
        """
        Fit the model to one test campaign by Bayes' rule: priors on
        ``alpha``, ``beta0`` and ``beta1`` times the likelihood
        :meth:`fit` maximises.

        Its predictions of the next failure carry the uncertainty of the
        parameters too, which the maximum-likelihood fit's do not, and it
        answers where ``alpha`` has no estimate.

        Parameters
        ----------
        x, c, gaps, psi
            The campaign and the form of ``psi``, as for :meth:`fit`.
        priors : dict
            ``{"alpha": ..., "beta0": ..., "beta1": ...}``. **alpha needs a
            proper prior**, on any data: as it grows the likelihood tends
            to a constant (that of rates with no scatter), so without one
            the posterior would have no finite mass, and the fit is
            refused. The rates' coefficient of variation from one fix to
            the next is ``1 / sqrt(alpha)``. ``beta0`` and ``beta1`` given
            none are flat on their ratio to ``alpha``, the typical time
            between failures, with which the posterior is proper.
        method : ('auto', 'grid', 'laplace'), str, optional
            ``'auto'`` (the default) is the grid, the exact posterior to a
            stated integration error. ``'laplace'`` is quicker, and is
            refused where its checks fail, as they often do with few
            failures.
        points : int, optional
            The grid's starting points per parameter.

        Returns
        -------
        surpyval.recurrent.software.bayes.BayesianLittlewoodVerrall
            With ``next_failure_sf`` and its ``cri``, ``next_failure_qf``
            and ``quantile_cri``, ``current_rate_cri``, ``param_cri``,
            ``waic``, ``loo`` and ``ppc``.

        Examples
        --------
        The rates vary by 30% to 100% from one fix to the next, it is
        believed:

        >>> import surpyval as sp
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
        >>> gaps = truth.random(40, random_state=1)
        >>> model = LittlewoodVerrall.fit_bayes(
        ...     gaps, gaps=True, priors={"alpha": sp.prior.between(1, 11)})
        >>> model.cri(10.0).round(2)
        array([0.58, 0.83])
        """
        from surpyval.recurrent.software.bayes import fit_littlewood_verrall

        return fit_littlewood_verrall(
            x,
            c,
            gaps=gaps,
            psi=psi,
            priors=priors,
            method=method,
            points=points,
        )

    @takes_unit
    def fit_bayes_from_df(
        self,
        df: Any,
        x_col: str = "x",
        c_col: str | None = None,
        *,
        gaps: bool = False,
        psi: str = "linear",
        priors: Any = None,
        method: str = "auto",
        points: int | None = None,
    ) -> Any:
        """
        :meth:`fit_bayes` on one campaign held in a
        ``pandas.DataFrame``, the columns as for :meth:`fit_from_df`.

        Examples
        --------
        >>> import pandas as pd
        >>> import surpyval as sp
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> df = pd.DataFrame({"gap": [9.0, 30, 12, 41, 8, 77, 60, 25, 120]})
        >>> model = LittlewoodVerrall.fit_bayes_from_df(
        ...     df, x_col="gap", gaps=True,
        ...     priors={"alpha": sp.prior.between(1, 11)})
        >>> model.n
        9
        """
        return fit_from_columns(self, locals(), "fit_bayes")

    @takes_unit
    def from_params(
        self, params: ArrayLike, n: int = 0, psi: str = "linear"
    ) -> LittlewoodVerrallModel:
        """
        The model at given parameters, without data.

        Parameters
        ----------
        params : array_like
            ``[alpha, beta0, beta1]``.
        n : int, optional
            The failures already seen: the model then answers for the
            next one, number ``n + 1``. Default 0.
        psi : {'linear', 'quadratic'}, optional
            The form of ``psi``.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> model = LittlewoodVerrall.from_params([3.0, 10.0, 2.0], n=20)
        >>> model.psi(21)
        52.0
        >>> round(model.next_failure_mean(), 1)
        26.0
        """
        check_option("psi", psi, tuple(PSI))
        values = np.asarray(params, dtype=float)
        if values.shape != (3,) or not np.all(np.isfinite(values)):
            raise ValueError(
                "params must be [alpha, beta0, beta1], three finite "
                "numbers; got {}".format(np.asarray(params).tolist())
            )
        if not (isinstance(n, (int, np.integer)) and n >= 0):
            raise ValueError(
                "n is the number of failures already seen, a whole "
                f"number of at least 0; got {n!r}"
            )
        if not values[0] > 0:
            raise ValueError(
                f"alpha is a gamma shape, which is positive; got {values[0]!r}"
            )
        model = LittlewoodVerrallModel()
        model.dist = self
        model.psi_form = psi
        model.params = values
        model.n = int(n)
        model.how = "from_params"
        for i in (1, model.n + 1):
            if not model.psi(i) > 0:
                raise ValueError(
                    "psi({i}) = beta0 + beta1 * {i}{power} = {value:g} is "
                    "not positive: psi is a gamma rate, which must be "
                    "above 0 at every failure from the first to the "
                    "next (number {last}). Raise beta0, or beta1.".format(
                        i=i,
                        power="" if PSI[psi] == 1 else "**2",
                        value=model.psi(i),
                        last=model.n + 1,
                    )
                )
        return model


@names_its_missing_bounds
class LittlewoodVerrallModel(SerialisableMixin):
    """
    A fitted Littlewood-Verrall model.

    Attributes
    ----------
    params : numpy.ndarray
        ``[alpha, beta0, beta1]``: the shape of the rates' gamma
        distribution, and ``psi(i) = beta0 + beta1 i`` (or ``i**2``), its
        rate at failure ``i``.
    psi_form : str
        ``"linear"`` or ``"quadratic"``.
    n : int
        The failures seen.

    The software has no "number of faults" in this model: each failure's
    rate is drawn afresh, lower on average than the one before. What it
    gives is the distribution of the time to the next failure (number
    ``n + 1``), :meth:`next_failure_sf`, :meth:`next_failure_qf` and
    :meth:`next_failure_mean`, and of the rate now,
    :meth:`current_rate` and :meth:`current_rate_qf`.

    Examples
    --------
    >>> from surpyval.recurrent import LittlewoodVerrall
    >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
    >>> gaps = truth.random(200, random_state=1)
    >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
    >>> round(model.next_failure_qf(0.5), 1)   # the median time to the next
    106.3
    >>> round(model.current_rate(), 4)
    0.007

    Bounds: ``param_cb`` by the likelihood ratio (the default for
    ``alpha``, whose likelihood is lopsided, and whose upper bound is
    ``inf`` where the data do not rule out rates with no scatter) and by
    the delta method (Wald), for all three, and the same on what the
    model predicts: :meth:`next_failure_sf_cb`,
    :meth:`next_failure_qf_cb`, :meth:`mtbf_cb` and
    :meth:`current_rate_cb`. A single campaign has no units to resample,
    so its bootstrap is the parametric one.
    """

    maximum: str = "not applicable"
    maximum_gap: float | None = None
    dist: Any
    params: np.ndarray
    psi_form: str
    n: int
    how: str
    x: np.ndarray
    _data: _Gaps
    _u: np.ndarray
    _covariance: np.ndarray

    @property
    def parameter_names(self) -> list[str]:
        return ["alpha", "beta0", "beta1"]

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches,
        which are rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_region", None)
        state.pop("_scatter_region", None)
        return state

    def _parameter_bounds(self) -> list:
        return [(0, None), (None, None), (None, None)]

    @property
    def alpha(self) -> float:
        return float(self.params[0])

    def psi(self, i: ArrayLike) -> Any:
        """``psi`` at failure number ``i``: ``beta0 + beta1 i`` (or
        ``i**2``), the rate parameter of that failure's gamma."""
        index = np.asarray(i, dtype=float) ** PSI[self.psi_form]
        out = self.params[1] + self.params[2] * index
        return float(out) if np.ndim(out) == 0 else out

    def __repr__(self) -> str:
        names = self.parameter_names
        lines = [
            "Littlewood-Verrall SurPyval Model",
            "=================================",
            "Fitted by           : "
            + (
                "MLE" if self.how == "MLE" else "given parameters (not fitted)"
            ),
            "psi(i)              : beta0 + beta1 i"
            + ("" if self.psi_form == "linear" else "**2"),
            f"Failures            : {self.n}",
            "Parameters          :",
        ]
        lines += [f"{n:>10}: {p}" for n, p in zip(names, self.params)]
        lines.append(f"Median to next      : {self.next_failure_qf(0.5)}")
        return "\n".join(lines)

    # -- serialisation ---------------------------------------------------

    _model_tag = "LittlewoodVerrallModel"
    _model_kind = "a Littlewood-Verrall model"
    _dict_notes = """
        The parameters, the form of ``psi``, the failures seen and, for a
        fitted model, its parameter covariance. The data are not stored,
        so the likelihood (``aic``, the likelihood-ratio bound) needs a
        refit.
    """
    _fields = (
        Field("params", FLOATS),
        Field("psi", attr="psi_form", default="linear"),
        Field("n", INT),
        Field("how", default="from_params"),
        Field(
            "covariance",
            ARRAY,
            attr="_covariance",
            get=lambda model: (
                model.covariance() if model._has_covariance() else None
            ),
            null_unset=True,
        ),
        Maximum(),
    )

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> LittlewoodVerrallModel:
        return LittlewoodVerrall.from_params(
            values.pop("params"),
            n=values.pop("n"),
            psi=values.pop("psi_form"),
        )

    # -- the next failure -----------------------------------------------------

    def next_failure_sf(self, x: ArrayLike) -> np.ndarray:
        """
        The chance that the software runs a further ``x`` from the last
        failure without another: ``(psi / (psi + x))**alpha`` with ``psi
        = psi(n + 1)``, a Pareto survival function. (The name the other
        models of failures use.)

        It already allows for not knowing the rate: it is the
        exponential survival averaged over the gamma distribution of the
        rate, so it has a heavier tail than any one exponential. The
        uncertainty left out is that of ``alpha`` and ``psi`` themselves,
        which :meth:`next_failure_sf_cb` carries.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> model = LittlewoodVerrall.from_params([3.0, 10.0, 2.0], n=20)
        >>> model.next_failure_sf([0.0, 26.0, 260.0]).round(4)
        array([1.    , 0.2963, 0.0046])
        """
        values = numeric_array(x, "x")
        if np.any(values < 0):
            raise ValueError(
                "x is time ahead of now, so it cannot be negative; got "
                "{}".format(values[values < 0][:5])
            )
        psi = self.psi(self.n + 1)
        return np.exp(-self.alpha * np.log1p(values / psi))

    def _next_gap(self, gap: float) -> tuple[float, float]:
        """``(sf, log density)`` of the next gap at ``gap`` (for
        ``compare_predictions``)."""
        psi = self.psi(self.n + 1)
        log_sf = -self.alpha * np.log1p(gap / psi)
        return float(np.exp(log_sf)), float(
            np.log(self.alpha) - np.log(psi + gap) + log_sf
        )

    def next_failure_qf(self, p: ArrayLike) -> Any:
        """
        The time by which the next failure comes with probability ``p``:
        ``psi ((1 - p)**(-1 / alpha) - 1)``. ``p = 0.5`` is the median
        time to the next failure, which exists whatever ``alpha`` is.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> model = LittlewoodVerrall.from_params([3.0, 10.0, 2.0], n=20)
        >>> round(model.next_failure_qf(0.5), 3)
        13.516
        """
        values = np.asarray(p, dtype=float)
        if np.any((values < 0) | (values > 1)):
            raise ValueError(
                "p is a probability, between 0 and 1; got {}".format(
                    values[(values < 0) | (values > 1)][:5]
                )
            )
        with np.errstate(divide="ignore"):
            out = self.psi(self.n + 1) * np.expm1(
                -np.log1p(-values) / self.alpha
            )
        return float(out) if out.ndim == 0 else out

    def next_failure_mean(self) -> float:
        """
        The mean time to the next failure, ``psi(n + 1) / (alpha - 1)``.
        It is infinite where ``alpha <= 1`` (the Pareto's tail is too
        heavy for a mean), and that is refused: use the median,
        ``next_failure_qf(0.5)``.
        """
        if not self.alpha > 1:
            raise ValueError(
                "The mean time to the next failure is infinite: alpha = "
                "{:.4g} is not above 1, and a Pareto time with such a "
                "tail has no mean. Use the median, next_failure_qf(0.5), "
                "or another quantile.".format(self.alpha)
            )
        return float(self.psi(self.n + 1) / (self.alpha - 1.0))

    def mtbf(self) -> float:
        """The mean time to the next failure: :meth:`next_failure_mean`
        (refused where it is infinite)."""
        return self.next_failure_mean()

    def current_rate(self) -> float:
        """The expected failure rate now, ``alpha / psi(n + 1)``: the
        mean of the gamma distribution of the next failure's rate."""
        return float(self.alpha / self.psi(self.n + 1))

    def current_rate_qf(self, p: ArrayLike) -> Any:
        """
        Quantiles of the failure rate now: those of its gamma
        distribution (shape ``alpha``, rate ``psi(n + 1)``). The model
        holds that the rate is not known exactly, even with its
        parameters given; ``current_rate_qf([0.05, 0.95])`` is a 90%
        interval for it.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> model = LittlewoodVerrall.from_params([3.0, 10.0, 2.0], n=20)
        >>> model.current_rate_qf([0.05, 0.5, 0.95]).round(4)
        array([0.0157, 0.0514, 0.1211])
        """
        out = gamma_dist.ppf(
            np.asarray(p, dtype=float),
            self.alpha,
            scale=1.0 / self.psi(self.n + 1),
        )
        return float(out) if np.ndim(out) == 0 else out

    def random(self, size: int, random_state: Any = None) -> np.ndarray:
        """
        Draw the times between the first ``size`` failures of a campaign
        from the model (from failure 1, whatever ``n`` is): each rate
        from its gamma, then the time from that rate.

        Parameters
        ----------
        size : int
            The number of failures.
        random_state : int or numpy.random.Generator, optional
            Seed or generator for a reproducible draw.
        """
        from surpyval.utils.rng import as_generator

        if not (isinstance(size, (int, np.integer)) and size >= 1):
            raise ValueError(
                f"size is the number of failures to draw, at least 1; got "
                f"{size!r}"
            )
        psi = np.asarray(self.psi(np.arange(1, size + 1)), dtype=float)
        if np.any(psi <= 0):
            raise ValueError(
                "psi(i) is not positive for every failure up to {}: the "
                "model is not defined that far.".format(size)
            )
        rng = as_generator(random_state)
        rates = rng.gamma(self.alpha, 1.0 / psi)
        return rng.exponential(1.0 / rates)

    def _simulation(self) -> Any:
        """The parametric bootstrap's draw: the campaign run again under
        the fit (each failure's rate from its gamma, its gap from that
        rate's exponential, as :meth:`random`), to the data's number of
        failures, or to its end of testing where it tested on past the
        last failure; refitted by :meth:`LittlewoodVerrall.fit` with the
        same ``psi``. A refit whose ``alpha`` has no finite estimate runs
        off: it has no value of any parameter (:class:`_RunOff`), left
        out of each bound and counted, and past half a bound is refused,
        as the engine has any other run-off (#1684). A draw that
        reaches a failure whose ``psi(i) <= 0``, where the fitted model is
        not defined, has no value either, and is counted and refused past
        half the same way. One the fit cannot take (fewer than 5
        failures) is left out and counted."""
        from surpyval._bootstrap import Simulation

        data, n, form = self._data, int(self.n), self.psi_form
        alpha = float(self.params[0])
        T = float(self.x[-1]) + data.since
        timed = data.since > 0

        def gaps(rng: np.random.Generator, first: int, size: int) -> Any:
            """The gaps of failures ``first`` on, up to ``size`` of them,
            stopping before the first whose ``psi`` is not positive (the
            fitted model is not defined there): fewer than ``size`` says
            the campaign reached it."""
            psi = np.asarray(
                self.psi(np.arange(first, first + size)), dtype=float
            )
            bad = np.flatnonzero(psi <= 0)
            psi = psi[: bad[0]] if bad.size else psi
            return rng.exponential(1.0 / rng.gamma(alpha, 1.0 / psi))

        def simulate(rng: np.random.Generator) -> Any:
            # A campaign that needs a failure whose psi(i) <= 0 (before its
            # end of testing, or within its n failures) has no value of any
            # parameter, as a run-off has none: None, refitted as such.
            if not timed:
                drawn = gaps(rng, 1, n)
                return None if drawn.size < n else (drawn, None)
            drawn = np.zeros(0)
            while drawn.sum() <= T:
                block = gaps(rng, drawn.size + 1, n)
                drawn = np.append(drawn, block)
                if block.size < n and drawn.sum() <= T:
                    return None
            times = np.cumsum(drawn)
            kept = drawn[times <= T]
            since = T - float(times[times <= T][-1]) if kept.size else T
            return np.append(kept, since), np.r_[np.zeros(kept.size), 1]

        def refit(draw: Any) -> Any:
            if draw is None:
                # (a campaign that would need psi(i) <= 0: no value)
                return _RunOff()
            x, c = draw
            try:
                with run_offs_kept():
                    return LittlewoodVerrall.fit(x, c=c, gaps=True, psi=form)
            except _NoAlpha as limit:
                # (a run-off: no value of any parameter, #1684 (b))
                return _RunOff(limit.ends)

        return Simulation(simulate, refit)

    # -- the likelihood ------------------------------------------------------

    def _fitted(self, what: str) -> _Gaps:
        if not hasattr(self, "_data"):
            raise ValueError(
                "{} needs the likelihood of a fitted model; this one was "
                "built from its parameters or loaded from a dict. Fit it "
                "with LittlewoodVerrall.fit.".format(what)
            )
        return self._data

    @property
    def log_likelihood(self) -> float:
        """The log-likelihood at the fitted parameters."""
        data = self._fitted("log_likelihood")
        return data.log_likelihood(*np.exp(self._u))

    def neg_ll(self) -> float:
        """The negative log-likelihood at the fitted parameters."""
        return -self.log_likelihood

    def aic(self) -> float:
        """Akaike's criterion, ``2 * 3 + 2 neg_ll()``; comparable with
        the ``aic()`` of the other models fitted to the same failure
        times."""
        return 6.0 + 2.0 * self.neg_ll()

    def aic_c(self) -> float:
        """The small-sample AIC, with the failures as the sample size:
        ``aic() + 24 / (n - 4)`` (``nan`` with four failures or fewer,
        where it is undefined, as on every other model)."""
        from surpyval.univariate.information_criteria import corrected_aic

        return corrected_aic(self.aic(), 3, self.n)

    def bic(self) -> float:
        """The Bayesian criterion, ``3 log(n) + 2 neg_ll()``."""
        return 3.0 * float(np.log(self.n)) + 2.0 * self.neg_ll()

    def _has_covariance(self) -> bool:
        return hasattr(self, "_covariance") or hasattr(self, "_data")

    def covariance(self) -> np.ndarray:
        """
        The covariance of ``[alpha, beta0, beta1]``: the inverse of the
        observed information (a numerical Hessian of the log-likelihood
        in the search's parameters, carried to these by the delta
        method).
        """
        if hasattr(self, "_covariance"):
            return self._covariance
        data = self._fitted("covariance")

        def objective(u: np.ndarray) -> float:
            return -data.log_likelihood(*np.exp(u))

        hessian = numerical_hessian(objective, self._u)
        try:
            cov_u = np.linalg.inv(hessian)
        except np.linalg.LinAlgError:
            raise ValueError(
                "The Littlewood-Verrall fit has no covariance: the "
                "likelihood is flat in some direction at the estimate "
                "(alpha is likely unbounded: see param_cb('alpha'))."
            ) from None
        alpha, first, last = np.exp(self._u)
        span = float((data.n + 1.0) ** data.power - 1.0)
        # d(alpha, beta0, beta1) / d(log alpha, log first, log last)
        jac = np.array(
            [
                [alpha, 0.0, 0.0],
                [0.0, first * (1.0 + 1.0 / span), -last / span],
                [0.0, -first / span, last / span],
            ]
        )
        self._covariance = jac @ cov_u @ jac.T
        return self._covariance

    def standard_errors(self) -> np.ndarray:
        """The standard errors of ``[alpha, beta0, beta1]``."""
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self.covariance()))

    # -- bounds --------------------------------------------------------------

    def _bound_kind(self, name: str, method: Any) -> str:
        """The kind of bound asked of the bound method ``name``: the
        likelihood ratio, the Wald bound, or, for a fit that holds its
        campaign, the parametric bootstrap."""
        simulates = self.how == "MLE" and hasattr(self, "_data")
        use = "method='wald' or method='lr'"
        if simulates:
            use = (
                "method='parametric_bootstrap' (campaigns simulated from the "
                "fit and refitted, conditional on the model), " + use
            )
        return check_bound_method(
            self,
            name,
            method,
            ("lr", "wald") + (("parametric_bootstrap",) if simulates else ()),
            bootstrap=(_ONE_SERIES, use),
            parametric_bootstrap=None if simulates else _NO_SIMULATION,
            bca=(_NO_BCA, use),
            exact=(
                "no closed-form (exact) interval is built for it",
                "method='wald' or method='lr'",
            ),
        )

    def _now(self, params: ArrayLike) -> np.ndarray:
        """``(s, first, last)`` for the parameters ``[alpha, beta0,
        beta1]``: ``s = 1 / alpha``, the scatter of the rates, and ``psi /
        alpha`` at the first gap and at the next. Every prediction is a
        function of ``s`` and ``last``, and so is its limit as ``alpha``
        grows without end, at ``s = 0``."""
        alpha, beta0, beta1 = np.asarray(params, dtype=float)
        top = float((self.n + 1.0) ** PSI[self.psi_form])
        ends = np.array([beta0 + beta1, beta0 + beta1 * top])
        return np.r_[1.0 / alpha, ends / alpha]

    def _next_bounds(
        self,
        name: str,
        value: Any,
        size: int,
        scale: Any,
        alpha_ci: float,
        bound: str,
        method: Any,
        n_boot: Any,
        random_state: Any,
        names: list,
    ) -> np.ndarray:
        """The bounds of a prediction: ``value(s, last, at)`` of
        :meth:`_now`'s ``s`` and ``last``, ``size`` values bounded on
        ``scale`` (:mod:`surpyval._function_bounds`)."""
        from surpyval._function_bounds import Source, function_bounds
        from surpyval.recurrent.parametric._bounds import interval

        from ._likelihood_ratio import scatter_region

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._bound_kind(name, method)
        warn_past_tested(alpha_ci, method, depth=1)

        def covariance() -> np.ndarray:
            s, first, last = self._now(self.params)
            top = float((self.n + 1.0) ** PSI[self.psi_form])
            jac = s * np.array(
                [[-s, 0.0, 0.0], [-first, 1.0, 1.0], [-last, 1.0, top]]
            )
            return jac @ self.covariance() @ jac.T

        def region() -> Any:
            self._fitted("A likelihood-ratio bound")
            kept = self.__dict__.get("_scatter_region")
            if kept is None:
                kept = scatter_region(self, self._now(self.params), covariance)
                self.__dict__["_scatter_region"] = kept
            return kept

        def resampled(psi: Any, estimate: np.ndarray, asked: Any) -> Any:
            return interval(
                self._simulation(),
                lambda m: psi(getattr(m, "now", self._now(m.params))),
                self,
                asked.alpha_ci,
                asked.bound,
                asked.n_boot,
                asked.random_state,
                False,
                "method='wald' or method='lr'",
                why="a simulated campaign that reaches a failure whose "
                "psi(i) <= 0, where the fitted model is not defined",
                names=asked.names,
            )

        return function_bounds(
            Source(self._now(self.params), covariance, region, resampled),
            lambda th, at: value(float(th[0]), float(th[2]), at),
            size,
            scale,
            method,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            names,
        )

    @keeps_query_shape
    def next_failure_sf_cb(
        self,
        x: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_sf`, the chance of a
        further ``x`` without a failure.

        ``method="lr"`` (the default) is the likelihood-ratio bound: the
        extremes of the chance over the parameters whose likelihood is
        within the chi-squared(1) quantile of the maximum (Meeker and
        Escobar 1998, section 8.3), among them the model's limit, with no
        scatter in the rates, where the data do not rule it out.
        ``"wald"`` is the delta method, on the log of ``-log`` of the
        chance, and ``"parametric_bootstrap"`` the percentile interval of
        campaigns simulated from the fit and refitted; see
        :meth:`param_cb`. (A campaign with no more scatter than exponential
        gaps has no estimate of ``alpha``, but it has one of the chance:
        that of the limit.) Two-sided bounds put ``[lower, upper]`` on the
        last axis.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
        >>> gaps = truth.random(200, random_state=1)
        >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
        >>> model.next_failure_sf([20.0, 100.0]).round(3)
        array([0.871, 0.519])
        >>> model.next_failure_sf_cb([20.0, 100.0]).round(3)
        array([[0.838, 0.895],
               [0.45 , 0.584]])
        """
        from surpyval._function_bounds import FROM_HAZARD

        check_alpha_ci(alpha_ci)
        ahead = np.asarray(x, dtype=float).reshape(-1)
        self.next_failure_sf(ahead)  # (refuses a time before now)
        return self._next_bounds(
            "next_failure_sf_cb",
            lambda s, last, at: _over_scatter(np.log1p, s, ahead[at] / last),
            ahead.size,
            FROM_HAZARD["sf"],
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            [f"time {v:g}" for v in ahead],
        )

    @keeps_query_shape
    def next_failure_qf_cb(
        self,
        p: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on :meth:`next_failure_qf`, the time by which
        the next failure comes with probability ``p`` (its median at
        ``p=0.5``), on the log of the time; the rest is as for
        :meth:`next_failure_sf_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
        >>> gaps = truth.random(200, random_state=1)
        >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
        >>> model.next_failure_qf_cb(0.5).round(1)
        array([ 85.4, 130.3])
        """
        from surpyval._function_bounds import LOG

        check_alpha_ci(alpha_ci)
        probs = np.asarray(p, dtype=float).reshape(-1)
        self.next_failure_qf(probs)  # (refuses what is no probability)
        with np.errstate(divide="ignore"):
            energy = -np.log1p(-probs)
        return self._next_bounds(
            "next_failure_qf_cb",
            lambda s, last, at: last * _over_scatter(np.expm1, s, energy[at]),
            probs.size,
            LOG,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            [f"p = {v:g}" for v in probs],
        )

    def current_rate_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`current_rate`, the expected failure
        rate now, on its log; the rest is as for
        :meth:`next_failure_sf_cb`. (:meth:`current_rate_qf` is of the
        scatter of the rate itself, with the parameters taken as known.)

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
        >>> gaps = truth.random(200, random_state=1)
        >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
        >>> model.current_rate_cb().round(4)
        array([0.0056, 0.0091])
        """
        from surpyval._function_bounds import LOG

        check_alpha_ci(alpha_ci)
        out = self._next_bounds(
            "current_rate_cb",
            lambda s, last, at: np.array([1.0 / last]),
            1,
            LOG,
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            ["the failure rate now"],
        )[0]
        return out if bound == "two-sided" else float(out)

    def mtbf_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`mtbf`, the mean time to the next
        failure; the rest is as for :meth:`next_failure_sf_cb`. They are
        those of its reciprocal, ``(alpha - 1) / psi(n + 1)``, which goes
        through 0 where the mean becomes infinite (``alpha`` of 1): the
        upper bound is ``inf`` where the data do not rule that out. A fit
        whose mean is infinite has no bounds on it, as it has no
        :meth:`mtbf`: use :meth:`next_failure_qf_cb`.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
        >>> gaps = truth.random(200, random_state=1)
        >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
        >>> model.mtbf_cb().round(1)
        array([148.8, 229.3])
        """
        from surpyval._function_bounds import Scale

        check_alpha_ci(alpha_ci)
        self.next_failure_mean()  # (refuses an infinite one)

        def back(reciprocal: np.ndarray) -> np.ndarray:
            return np.where(
                np.isnan(reciprocal) | (reciprocal > 0),
                1.0 / reciprocal,
                np.inf,
            )

        out = self._next_bounds(
            "mtbf_cb",
            lambda s, last, at: np.array([(1.0 - s) / last]),
            1,
            Scale(lambda v: v, back, falls=True),
            alpha_ci,
            bound,
            method,
            n_boot,
            random_state,
            ["the mean time to the next failure"],
        )[0]
        return out if bound == "two-sided" else float(out)

    def next_failure_mean_cb(
        self,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "lr",
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on :meth:`next_failure_mean`: :meth:`mtbf_cb`,
        by the name the other models use (its arguments and methods).

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
        >>> gaps = truth.random(200, random_state=1)
        >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
        >>> round(model.next_failure_mean_cb(bound="lower"), 1)
        153.5
        """
        check_alpha_ci(alpha_ci)
        # (mtbf_cb, called from here, leaves the warning to its caller,
        # which refuses a wrong method or side first)
        method = self._bound_kind("next_failure_mean_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        return self.mtbf_cb(
            alpha_ci,
            bound,
            method,
            n_boot=n_boot,
            random_state=random_state,
        )

    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        *,
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> Any:
        """
        Confidence bounds on a parameter.

        Parameters
        ----------
        name : {'alpha', 'beta0', 'beta1'}
            The parameter.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are an array ``[lower, upper]``.
        method : {'lr', 'wald', 'parametric_bootstrap'}, optional
            ``"lr"``: the likelihood ratio (the default for ``alpha``):
            the values of the parameter whose profile likelihood, the
            likelihood maximised over the other two with it held there,
            is within the chi-squared(1) quantile of the maximum (Cox and
            Hinkley 1974, section 9.3; Meeker and Escobar 1998, section
            8.3). The profiles keep ``psi`` positive at every failure,
            the edge of the space. As ``alpha`` grows the model tends to
            one with no scatter in the rates, with ``psi`` growing in
            proportion: where that limit is within the quantile of the
            maximum, ``alpha``'s upper bound is ``inf``, and so is the
            bound on ``beta0`` or ``beta1`` on the side it runs to there.

            ``"wald"``: the delta method, from :meth:`covariance`
            (the default for ``beta0`` and ``beta1``): on the log scale
            for ``alpha``, which is positive. For ``alpha`` it is a poor
            bound where the likelihood is lopsided; compare it with
            ``"lr"``.

            ``"parametric_bootstrap"``: the percentile interval of the
            refits to campaigns simulated from the fit (Efron and
            Tibshirani 1993, section 6.5; Davison and Hinkley 1997,
            section 2.2): each failure's rate drawn from its gamma, its
            gap from that rate's exponential (Littlewood and Verrall
            1973), to the same number of failures or the same end of
            testing, and refitted with the same ``psi``. It is
            conditional on the model. A simulated campaign whose gaps are
            no more scattered than exponential ones has no finite
            ``alpha`` (a run-off): its refit has no value of any
            parameter, and is left out of the bound and counted in one
            warning; past half of the refits, the bound is refused
            (``nan``, with that warning), as for any run-off in a
            bootstrap (#1684). So does a simulated campaign that reaches
            a failure whose ``psi(i)`` is not positive (before its end of
            testing), where the fitted model is not defined. One with
            fewer than 5 failures is left out and counted.

            ``"bootstrap"`` (the case bootstrap) is refused: one campaign
            is one series of failures, with no independent units to
            resample.
        n_boot : int, optional
            Keyword only: the parametric bootstrap's refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            Keyword only: the parametric bootstrap's seed.

        Examples
        --------
        >>> from surpyval.recurrent import LittlewoodVerrall
        >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
        >>> gaps = truth.random(200, random_state=1)
        >>> model = LittlewoodVerrall.fit(gaps, gaps=True)
        >>> model.param_cb("alpha").round(2)
        array([ 2.38, 17.7 ])
        >>> model.param_cb("alpha", method="wald").round(2)
        array([ 2.01, 10.73])
        >>> model.param_cb("beta0", method="lr").round(2)
        array([ 2.4 , 91.85])
        """
        names = self.parameter_names
        check_option("name", name, tuple(names))
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        chosen = self._bound_kind(
            "param_cb", method or ("lr" if name == "alpha" else "wald")
        )
        warn_past_tested(alpha_ci, chosen)
        if chosen == "parametric_bootstrap":
            from surpyval.recurrent.parametric._bounds import interval

            k = names.index(name)
            out = interval(
                self._simulation(),
                lambda m: np.asarray(m.params, dtype=float)[k : k + 1],
                self,
                alpha_ci,
                bound,
                n_boot,
                random_state,
                False,
                "method='wald' or method='lr'",
                why=_NO_VALUE,
                names=[name],
            )
            out = np.asarray(out, dtype=float)[0]
            return out if bound == "two-sided" else float(out)
        if chosen == "lr":
            from surpyval._likelihood_ratio.profile import profile_bounds

            from ._likelihood_ratio import littlewood_verrall_region

            self._fitted("A likelihood-ratio bound")
            region = self.__dict__.get("_lr_region")
            if region is None:
                region = littlewood_verrall_region(self)
                self.__dict__["_lr_region"] = region
            out = profile_bounds(region, name, alpha_ci, bound)
            return out if bound == "two-sided" else float(out[0])
        k = names.index(name)
        tail = alpha_ci / 2.0 if bound == "two-sided" else alpha_ci
        z = float(norm.ppf(1.0 - tail))
        estimate = float(self.params[k])
        se = float(self.standard_errors()[k])
        if name == "alpha":
            pair = (
                estimate * np.exp(-z * se / estimate),
                estimate * np.exp(z * se / estimate),
            )
        else:
            pair = (estimate - z * se, estimate + z * se)
        if bound == "two-sided":
            return np.array(pair)
        return float(pair[0] if bound == "lower" else pair[1])
