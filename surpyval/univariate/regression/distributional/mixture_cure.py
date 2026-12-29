"""Mixture-cure regression: covariates on the fraction that ever fails and
on the lifetime of those that do.

Some units never have the event: parts without the defect, patients who
are cured. A unit is *susceptible* with probability :math:`\\pi(z)`, and a
susceptible unit fails at a time with survival function
:math:`S_u(t \\mid z)`, so the population's survival levels off above zero,

.. math::
    S(t \\mid z) = 1 - \\pi(z) + \\pi(z)\\, S_u(t \\mid z).

``MixtureCure(Weibull)`` fits both parts at once by maximum likelihood.
It is the limited-failure-population model (``Weibull.fit(..., lfp=True)``)
with covariates: the *incidence* :math:`\\pi(z)` (the univariate fit's
``lfp_p``) has its own linear predictor through a logit (or probit, or
complementary log-log) link, and the *latency* :math:`S_u` is the
distribution with covariates on its parameters, as in a distributional
regression (covariates on the scale alone are the AFT model).

The model is a distributional regression of the *defective* distribution,
the lifetime distribution with one more parameter, ``lfp_p``. So the
likelihood is the regressions' own (every censoring, truncation, count
and weight of SurPyval's data model), a failure contributing
:math:`\\pi f_u`, a unit still running :math:`1 - \\pi + \\pi S_u`, and
late entry dividing by the same at the entry age; and the fit, its
checks, the bounds and the saved model are that family's.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as onp
import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    unboxed,
)
from surpyval.utils.aliases import called, canonical_name, name_here
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.linalg import no_wald_at_an_end
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    estimates_only_active,
    reached,
    warn_at_an_end,
)
from surpyval.utils.shapes import check_paired_rows, covariate_rows
from surpyval.utils.share_window import log_share_of_window
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    warn_past_tested,
)
from surpyval.utils.warnings import caller_stacklevel
from surpyval.utils.ways_out import refuses_other_letters

from .._fit_skeleton import optimise_ph, search_derivatives
from .._no_maximum import (
    COVARIATES,
    UNPENALISED,
    Words,
    baseline_start,
    refusal_wanted,
)
from . import _by_univariate, _concave, _links, _one_shape, _ways_out
from ._cure_bounds import CuredShareBounds
from ._few_looks import looks_alone
from .fitter import DistributionalFitter, uniform_draws
from .model import DistributionalRegressionModel

if TYPE_CHECKING:
    import pandas as pd

#: The latency distributions a mixture-cure regression takes (lifetimes
#: on the positive half-line), each with the parameter that sets how long
#: a susceptible unit lasts: the one the covariates are on by default.
LATENCIES = {
    "Exponential": "failure_rate",
    "Weibull": "alpha",
    "Gamma": "beta",
    "LogNormal": "mu",
    "LogLogistic": "alpha",
}

#: The name of the susceptible probability, the univariate fits' name
#: for the proportion that ever fails.
INCIDENCE = "lfp_p"

#: The largest and smallest starting value of ``lfp_p``.
_START = (0.02, 0.98)


#: How near 0 or 1 the susceptible probability at ``Z = 0`` is taken to
#: be at its limit, where the Wald bounds mean nothing.
_SHARE_LIMIT = 1e-6


def _smallest_eigenvalue(
    cov: Any, held: Any, names: list
) -> tuple[float, float] | None:
    """``(relative, absolute)`` smallest eigenvalue of the covariance's
    block of free, estimated parameters (``relative`` to the largest in
    size, so that ``<= 0`` means not positive definite to rounding); None
    for no such block, ``(nan, nan)`` where it is not finite."""
    cov = onp.asarray(cov, dtype=float)
    keep = [
        i
        for i, n in enumerate(names)
        if n not in held and onp.isfinite(cov[i, i]) and cov[i, i] != 0.0
    ]
    if cov.ndim != 2 or not keep:
        return None
    block = cov[onp.ix_(keep, keep)]
    if not onp.all(onp.isfinite(block)):
        return float("nan"), float("nan")
    values = onp.linalg.eigvalsh(0.5 * (block + block.T))
    top = float(onp.max(onp.abs(values)))
    smallest = float(values[0])
    relative = smallest / top - 1e-12 if top > 0 else -1.0
    return relative, smallest


class CuredDistribution:
    """A lifetime distribution with a fraction that never fails: the
    latency distribution's parameters, then ``lfp_p``, the probability of
    ever failing. Its functions are the population's (``sf`` levels off
    at ``1 - lfp_p``)."""

    def __init__(self, latency: Any) -> None:
        self.latency = latency
        self.name = latency.name + "MixtureCure"
        self.parameter_names = [*latency.parameter_names, INCIDENCE]
        self.bounds = (*latency.bounds, (0, 1))
        self.support = latency.support
        self.k = len(self.parameter_names)

    def __reduce__(self) -> Any:
        return (_cured, (self.latency.name,))

    def __repr__(self) -> str:
        return f"{self.name} (a {self.latency.name} latency)"

    def sf(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, p = params
        return 1.0 - p + p * self.latency.sf(x, *lat)

    def ff(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, p = params
        return p * self.latency.ff(x, *lat)

    def df(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, p = params
        return p * self.latency.df(x, *lat)

    def hf(self, x: Numeric, *params: Boxable) -> Boxable:
        return self.df(x, *params) / self.sf(x, *params)

    def Hf(self, x: Numeric, *params: Boxable) -> Boxable:
        return -self.log_sf(x, *params)

    def log_sf(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, p = params
        if onp.all(unboxed(p) == 1.0):
            # (the sum below has no slope there: each term's is infinite)
            alone = self.latency.log_sf(x, *lat)
            cured = (1.0 - p) * np.exp(np.minimum(-alone, 700.0))
            return alone + np.log(p + cured)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.logaddexp(
                np.log1p(-p), np.log(p) + self.latency.log_sf(x, *lat)
            )

    def log_ff(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, p = params
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(p) + self.latency.log_ff(x, *lat)

    def log_df(self, x: Numeric, *params: Boxable) -> Boxable:
        *lat, p = params
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(p) + self.latency.log_df(x, *lat)

    def window_from_latency(
        self,
        alone: Boxable,
        low: npt.NDArray,
        high: npt.NDArray,
        *params: Boxable,
    ) -> Boxable:
        """``log(F(high) - F(low))`` from ``alone``, the latency's."""
        return log_share_of_window(alone, low, high, 0.0, params[-1])

    def qf(self, u: Numeric, *params: Boxable) -> Boxable:
        """The population's quantile: infinite at and above ``lfp_p``,
        the units that never fail."""
        *lat, p = params
        u = onp.asarray(u, dtype=float)
        with onp.errstate(all="ignore"):
            ratio = u / p
            inside = ratio < 1
            value = self.latency.qf(onp.where(inside, ratio, 0.5), *lat)
            out = onp.where(inside, value, onp.inf)
        return onp.where(onp.isnan(ratio), onp.nan, out)

    def mean(self, *params: float) -> float:
        *lat, p = params
        return float(self.latency.mean(*lat)) if p >= 1 else float("inf")

    def _latency_start(
        self, data: Any, held: dict | None, words: Words
    ) -> Any:
        """The latency fitted as if every unit could fail, or a guess at
        it. (``held`` and ``words``: see ``baseline_start``.)"""
        return baseline_start(
            self.latency, data, refusal_wanted(), held, words, cured=True
        )

    def _fit_from_surpyval_data(
        self, data: Any, held: dict | None = None, words: Words = COVARIATES
    ) -> Any:
        """The start of the search: the limited-failure fit without
        covariates, its proportion kept off the ends."""
        from surpyval.utils.warnings import ignoring_warnings

        with ignoring_warnings():
            try:
                # (where one time explains the failures the fit with a share
                # is one of few that is not refused, and no better a start)
                if self.latency._unread_share(data) is not None:
                    raise ValueError("one time explains the failures")
                fitted = self.latency._fit_from_surpyval_data(data, lfp=True)
                params = [float(v) for v in fitted.params]
                p = float(fitted.lfp_p)
            except Exception:
                fitted = self._latency_start(data, held, words)
                params = [float(v) for v in fitted.params]
                p = 0.5
        if not onp.all(onp.isfinite(params)) or not onp.isfinite(p):
            fitted = self._latency_start(data, held, words)
            params, p = [float(v) for v in fitted.params], 0.5

        class _Start:
            pass

        start = _Start()
        start.params = onp.array(  # type: ignore[attr-defined]
            [*params, min(max(p, _START[0]), _START[1])]
        )
        return start

    def fit(self, **kwargs: Any) -> Any:
        """The limited-failure fit without covariates (the null model of
        the global likelihood-ratio test)."""
        return self.latency.fit(lfp=True, **kwargs)

    def from_params(self, params: Any) -> Any:
        """The univariate limited-failure model with these parameters."""
        *lat, p = (float(v) for v in params)
        return self.latency.from_params(lat, lfp_p=p)


_CURED: dict[str, CuredDistribution] = {}


def _cured(name: str) -> CuredDistribution:
    """The cured form of the latency distribution called ``name`` (one
    object per distribution, so fitters and models share it)."""
    import surpyval

    if name not in _CURED:
        _CURED[name] = CuredDistribution(getattr(surpyval, name))
    return _CURED[name]


def _check_latency(latency: Any) -> None:
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    if not isinstance(latency, ParametricFitter):
        raise ValueError(
            "MixtureCure takes the latency's distribution (Weibull, "
            "LogNormal, ...); got {!r}.".format(latency)
        )
    if name_here(latency, LATENCIES) is None:
        raise ValueError(
            "Mixture-cure regression is not available with a {} latency: "
            "the time to failure of the susceptible units is one of {} "
            "(lifetimes on the positive half-line).".format(
                called(latency), ", ".join(LATENCIES)
            )
        )


#: Where on the search's scale of any link the share is 1 in floating point
_AT_ONE = 40.0
#: A bootstrap's refit looks at a share of 1 only where the log-likelihood
#: there, the other parameters as the search left them, is at most this much
#: lower. (A fit always looks.)
_WITHIN_REACH = 5.0


def _at_one(verdict: Any) -> bool:
    """Whether the ``verdict`` is of a search that was put at a share of 1."""
    return bool(onp.any(onp.asarray(verdict.res.x) == _AT_ONE))


def _best_beside(
    fun: Any, at: npt.NDArray, place: int, near: float
) -> "npt.NDArray | None":
    """The minimum of ``fun`` from ``at`` with the coordinate ``place`` as it
    is, or ``None`` where the search does not end at one. It is searched for
    with that coordinate at ``near``, the last value in floating point where
    the slopes are defined."""

    def beside(v: Any) -> Any:
        return fun(np.concatenate([v[:place], onp.array([near]), v[place:]]))

    res = optimise_ph(beside, onp.delete(at, place), quiet=True)
    derivatives = search_derivatives(beside, res.x)
    if derivatives is None:
        return None
    H, g = derivatives
    try:
        onp.linalg.cholesky(H)
        step = onp.linalg.solve(H, g)
    except (onp.linalg.LinAlgError, ValueError):
        return None
    # (where another parameter runs off the gain left is small, and Newton's
    # step is not)
    if not (float(g @ step) <= 2e-6 and onp.all(onp.abs(step) <= 1e-2)):
        return None
    return onp.insert(onp.asarray(res.x, dtype=float), place, at[place])


#: A share in the search's coordinates that is 1 to rounding.
_SURELY = 40.0


class MixtureCureFitter(DistributionalFitter):
    """A mixture-cure regression fitter; build one with
    :func:`MixtureCure`.

    The parameters are the latency distribution's at the reference row
    (``Z = 0``, or the covariate means with ``center=True``), then
    ``lfp_p``, the probability there of ever failing, then each
    parameter's coefficients on its link scale, named
    ``<parameter>_<column>``. Every coefficient has SurPyval's sign: a
    positive one means a shorter life (on ``lfp_p``, a higher chance of
    ever failing).
    """

    fitter_kind = "mixture-cure regression fitter"
    name_suffix = ""

    def _likelier(
        self, name: str, data: SurpyvalData
    ) -> tuple[npt.NDArray, npt.NDArray] | None:
        # The share that can fail: a unit that did is one of it, late entry
        # or not. (It cancels for a unit known of only if it failed by an
        # age.)
        if name != INCIDENCE:
            return None
        ends = onp.isfinite(onp.asarray(data.t, dtype=float)[:, 1])
        return ~onp.asarray(data.mask_r, dtype=bool), ~ends

    def _other_starts(
        self, data: SurpyvalData, held: dict, space: Any, x: npt.NDArray
    ) -> list[npt.NDArray]:
        """The answer with the share turned over: most units able to fail at
        the covariates' means, and a share that goes from few to all, or from
        all to few, over two standard deviations of one covariate. A share
        with covariates that are numbers can have several peaks, and one that
        switches at some value of a covariate can be likelier than any. A
        share without covariates can have a peak at 1 and a higher one below,
        so it is started from other shares there too."""
        k = self.k_dist - 1
        if k not in space.positions_free:
            return []
        if self._share_is_constant(held) and onp.any(data.c == 1):
            return self._inside_starts(data, space, x)
        Z = onp.asarray(data.Z, dtype=float)
        first = self.k_dist + sum(
            c.size for c in self._require_positions()[:k]
        )
        places = [
            (space.positions_free[first + j], col)
            for j, col in enumerate(self._require_positions()[k])
            if first + j in space.positions_free
        ]
        out = []
        for pos, col in places:
            sd = float(onp.std(Z[:, col]))
            if not sd > 0:
                continue
            for turn in (4.0, -4.0):
                start = onp.array(x, dtype=float)
                start[[p for p, _ in places]] = 0.0
                start[space.positions_free[k]] = _links.link(
                    self.links[k], 0.88
                )
                start[pos] = turn / sd
                out.append(start)
        return out

    def _inside_starts(
        self, data: SurpyvalData, space: Any, x: npt.NDArray
    ) -> list[npt.NDArray]:
        """The answer ``x`` with other shares, and the life that fits best the
        units that failed as if no other could fail, with their share."""
        k = self.k_dist - 1
        place = space.positions_free[k]

        def at(share: float, x: npt.NDArray) -> npt.NDArray:
            start = onp.array(x, dtype=float)
            start[place] = _links.link(self.links[k], share)
            return start

        starts = [at(0.9, x), at(0.6, x)]
        failed = onp.asarray(data.c) != 1
        n = onp.asarray(data.n, dtype=float)
        rows, end = data[onp.flatnonzero(failed)], onp.array([_AT_ONE])

        def alone(life: Any) -> Any:
            v = np.concatenate([life[:place], end, life[place:]])
            return self.neg_ll(rows, *space.to_natural(v))

        with onp.errstate(all="ignore"):
            found = optimise_ph(alone, onp.delete(x, place), quiet=True).x
        if onp.all(onp.isfinite(found)):
            share = float(onp.sum(n[failed]) / onp.sum(n))
            starts.append(at(share, onp.insert(found, place, 0.0)))
        return starts

    def _likelier_limit(
        self, data: SurpyvalData, space: Any, res: Any
    ) -> list[int]:
        """The share's coefficients, where the answer ``res`` is less likely
        than the units split by the line that its own share draws: those on
        one side of it can all fail, with the best latency for them, and
        those on the other never do. On the way to such a split the
        likelihood is a slope with bends in it, where a search can stop far
        from level (Rossi's data, 1.4 below the split)."""
        k = self.k_dist - 1
        columns = self._require_positions()
        first = self.k_dist + sum(c.size for c in columns[:k])
        numbers = [k, *range(first, first + columns[k].size)]
        x = onp.asarray(res.x, dtype=float)
        if (
            self.links[k] not in _links.PROBABILITY_LINKS
            or len(numbers) == 1
            or any(i not in space.positions_free for i in numbers)
            or not onp.all(onp.isfinite(x))
        ):
            return []
        share = [space.positions_free[i] for i in numbers]
        Z = onp.asarray(data.Z, dtype=float)[:, columns[k]]
        fails = x[share[0]] + Z @ x[share[1:]] > 0
        never = ~fails
        closed = onp.isfinite(onp.asarray(data.t, dtype=float)[:, 1])
        if not fails.any() or onp.any(
            never & ((onp.asarray(data.c) != 1) | closed)
        ):
            # (a unit that failed, or was sure to be seen to fail, can)
            return []
        rows = data[onp.flatnonzero(fails)]
        rest = [i for i in range(x.size) if i not in share]
        if not rest:
            return []
        order = onp.argsort([*share, *rest])
        # (so far out that the share is 1)
        surely = onp.array([_SURELY] + [0.0] * (len(share) - 1))

        def split(latency: Any) -> Any:
            at = np.concatenate([surely, latency])[order]
            return self.neg_ll(rows, *space.to_natural(at))

        with onp.errstate(all="ignore"):
            if not onp.isfinite(split(x[rest])):
                return []
            best = float(optimise_ph(split, x[rest], quiet=True).fun)
        if not best < float(res.fun) - 1e-4:
            return []
        return [i - self.k_dist for i in numbers[1:]]

    def _say_higher(self, higher: Any) -> None:
        from surpyval.utils.no_maximum import warn_local_maximum

        warn_local_maximum(
            "from other starts the search reaches a likelihood higher by "
            "{:.3g}, with no maximum there: as a rule coefficients of the "
            "share that can fail (lfp_p) run off, until it switches between "
            "none and all at some value of a covariate".format(higher.rise),
            "The estimates are those of the peak inside, not of the highest "
            "likelihood, which no finite estimates reach",
            "leave a covariate off lfp_p (covariates={...}), make groups of "
            "its values, or fit with a penalty (penalizer=0.1, say)",
        )

    def _refuse_no_maximum(
        self,
        data: SurpyvalData,
        held: Any,
        names: list[str],
        words: Words = COVARIATES,
    ) -> None:
        # (a share that no covariate moves can be 1: ``_at_an_end``)
        if words is not UNPENALISED and INCIDENCE not in held:
            if not self._share_is_constant(held):
                _ways_out.refuse_all_failed(self, data)
        super()._refuse_no_maximum(data, held, names, words)
        if words is UNPENALISED:
            # (with a penalty, only of the covariates that it leaves alone)
            return
        _ways_out.refuse_tightening(self, data, held, "running")

    def _refuse_after_search(
        self,
        data: SurpyvalData,
        held: dict,
        params: npt.NDArray,
        Z: npt.NDArray,
    ) -> bool:
        return _ways_out.refuse_short_follow_up(self, data, held, params, Z)

    def _share_is_constant(self, held: Any) -> bool:
        """Whether the share that can fail is estimated, and has no
        covariates."""
        on_it = onp.size(self._require_positions()[-1])
        return INCIDENCE not in held and not on_it

    def _inside(self, start: npt.NDArray) -> npt.NDArray:
        # (such as the estimate that a refit starts from)
        k = self.k_dist - 1
        if start[k] < 1.0:
            return start
        start = onp.array(start, dtype=float)
        start[k] = _START[1]
        return start

    def _at_an_end(
        self,
        fun: Any,
        verdict: Any,
        data: SurpyvalData,
        held: dict,
        space: Any,
    ) -> Any:
        """The best fit with every unit able to fail, ``lfp_p = 1``, where no
        covariate moves the share and that is no less likely than ``verdict``:
        a maximum at the end of the range, which the logit of the search does
        not reach. ``"verified"`` where it is proven to be the highest
        (``_by_univariate.best_at_one``)."""
        k = self.k_dist - 1
        if not self._share_is_constant(held) or looks_alone(data):
            # (of units each looked at once a search says too little)
            return None
        place = space.positions_free[k]
        x = onp.asarray(verdict.res.x, dtype=float)
        if not onp.all(onp.isfinite(x)):
            return None
        with onp.errstate(all="ignore"):
            at = onp.array(x)
            at[place] = _AT_ONE
            if float(space.to_natural(at)[k]) != 1.0:
                return None
            f = float(verdict.res.fun)
            if estimates_only_active() and not (
                float(fun(at)) <= f + _WITHIN_REACH
            ):
                return None

            def none_better(at: Any) -> bool:
                """Whether no share below 1 is better: neither one a little
                below it, nor where the search was."""
                inside = onp.array(at)
                inside[place] = _links.link(self.links[k], 1.0 - 1e-6)
                least = float(fun(at))
                slack = 1e-12 * max(abs(least), 1.0)
                return (
                    least <= float(fun(inside)) + slack and least <= f + slack
                )

            beside = _best_beside(
                fun,
                at,
                place,
                float(_links.link(self.links[k], 1.0 - 2.0**-52)),
            )
            if beside is None or not none_better(beside):
                return None
            at = beside
            proof = None
            if not estimates_only_active():
                free = onp.array(space.free, dtype=int)
                natural = onp.asarray(space.to_natural(at), dtype=float)
                proof = _by_univariate.best_at_one(
                    self, data, held, natural[free]
                )
            if proof is not None:
                full = onp.array(space.values, dtype=float)
                full[free] = onp.insert(proof.params, place, 0.5)
                proven = onp.asarray(space.to_search(full), dtype=float)
                proven[place] = _AT_ONE
                if none_better(proven):
                    at = proven
                else:
                    proof = None
            f_end = float(fun(at))
        res = copy.copy(verdict.res)
        res.x, res.fun, res.success = at, f_end, True
        gap = None if proof is None else proof.short_by
        state = reached(True, proven=gap is not None)
        return verdict._replace(
            res=res,
            maximum=state,
            derivatives=None,
            runaway=[],
            baseline=(),
            gap=gap,
        )

    def _concave(self, data: SurpyvalData, held: dict) -> Any:
        return _concave.cure(self, data, held, mixture=True)

    def _share_alone(
        self, data: SurpyvalData, held: dict, at: npt.NDArray
    ) -> Any:
        return _by_univariate.share_alone(self, data, held, at)

    def _shapes(self, data: Any, held: dict) -> Any:
        return _one_shape.shapes_of(self, data, held, mixture=True)

    @staticmethod
    def _check_distribution(distribution: Any) -> None:
        if not isinstance(distribution, CuredDistribution):
            raise ValueError(
                "MixtureCureFitter is built by MixtureCure(latency), e.g. "
                "MixtureCure(Weibull)."
            )

    def _model_class(self) -> Any:
        return MixtureCureModel

    def _say_verdict(self, verdict: Any, values: dict, data: Any) -> None:
        """As the family's, except where the only thing running off is
        the susceptible probability towards 1: the data then show no
        cured fraction, and the warning says so."""
        from surpyval.utils.no_maximum import warn_no_maximum

        from .._fit_skeleton import NO_MAXIMUM_CONSEQUENCE

        p = float(values.get(INCIDENCE, onp.nan))
        only_incidence = (
            verdict.no_maximum
            and not verdict.runaway
            and list(verdict.baseline or ()) == [INCIDENCE]
        )
        if only_incidence and p > 0.5:
            warn_no_maximum(
                "the likelihood keeps increasing as lfp_p ({:.4g}), the "
                "probability of ever failing at the reference row, runs "
                "on towards 1: the data show no sign of units that never "
                "fail there (no plateau at the end of follow-up)".format(p),
                NO_MAXIMUM_CONSEQUENCE,
                "fit the latency alone, without a cure fraction (an AFT "
                "model or Distributional({})), or follow the units for "
                "longer".format(self.dist.latency.name),
            )
            return
        if p == 1.0 and verdict.res.x is not None and _at_one(verdict):
            why = (
                "the data show no units that never fail (every unit failed, "
                "or the follow-up is too short to show them), and no share "
                "below 1 is more likely"
            )
            if verdict.maximum != "verified":
                why = (
                    "no share next to 1 is more likely, nor one that the "
                    "search found, though it is not proven that none is"
                )
            warn_at_an_end({INCIDENCE: 1.0}, why)
        super()._say_verdict(verdict, values, data)

    def _repr_details(self) -> list[str]:
        return [f"{self.dist.latency.name} latency"]

    @refuses_other_letters()
    @accepts_surpyval_data
    def fit_bayes(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        *,
        priors: Any = None,
        fixed: dict[str, float] | None = None,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """
        Fit the mixture-cure regression by Bayes' rule: priors on the
        latency's parameters, on ``lfp_p`` (the probability of ever
        failing at the reference row) and on the coefficients, times the
        likelihood ``fit`` uses, approximated by a normal at the
        posterior's peak (the Laplace engine, checked against the exact
        posterior by importance sampling, ``importance=True`` to correct
        it). For the exact posterior, sample it with PyMC.

        In words: some units never fail, and the covariates move both
        how many (the incidence) and when the rest fail (the latency).
        With follow-up long enough to see the survival curve level off,
        the data say how large the cured fraction is; with too short a
        follow-up they cannot tell a cured unit from one that has not
        failed yet: this fit warns (Maller and Zhou's check), and where
        the data show no cured fraction at all it warns as the
        maximum-likelihood fit does; the answer about the cure fraction
        is then the prior's.

        ``lfp_p`` with no prior given is uniform on (0, 1), a proper
        prior. It cannot be flat on its logit scale (``prior.flat()``,
        refused): the cure model holds the model with no cure as
        ``lfp_p`` goes to 1, where the likelihood tends to a positive
        constant, so such a posterior has no finite mass on any data.

        Where the Laplace approximation cannot be trusted (its Pareto k
        above 0.7, the cure model's posterior far from normal, as with
        short follow-up) the fit refuses, saying to give ``lfp_p`` an
        informative prior or to sample the exact posterior with PyMC;
        with k between 0.5 and 0.7 it returns the approximation flagged
        "poor", which ``importance=True`` corrects.

        Parameters
        ----------
        x, Z, c, n, t, tl, tr, fixed
            The data and fixed parameters, as for ``fit``.
        priors : dict, joint prior or list, optional
            A prior for each parameter it names: the latency's (``alpha``,
            ``beta`` for a Weibull), ``lfp_p`` (``surpyval.prior.between
            (0.6, 0.95)`` says "60% to 95% of units at the reference row
            fail eventually"; with none, uniform on (0, 1)) and the
            coefficients by name (``lfp_p_coef_0``, ``alpha_coef_0``). A
            coefficient with no prior gets ``Normal(0, 2.5 / sd)``,
            ``sd`` its covariate's standard deviation (on the incidence's
            logit scale, a change of 2.5 in the log odds for one standard
            deviation of the covariate); the latency's parameters with
            none are flat on their log scales.
        importance : bool, optional
            Reweight the normal's draws towards the exact posterior.
        method : {'auto', 'laplace', 'grid'}, optional
            ``'auto'`` is the Laplace approximation.

        Returns
        -------
        surpyval.bayes.regression.BayesianMixtureCure
            A regression's results (``sf``/``ff``/``qf`` and ``cri`` at
            covariates, ``param_cri``, ``compare``, ``waic``, ``loo``),
            and :meth:`cure_probability` and :meth:`cure_cri` for the
            cured fraction at covariates.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(3)
        >>> Z = rng.binomial(1, 0.5, size=(150, 1)).astype(float)
        >>> cured = rng.uniform(size=150) < np.where(Z[:, 0] > 0, 0.5, 0.25)
        >>> life = sp.Weibull.random(150, 10.0, 2.0, random_state=4)
        >>> x = np.where(cured, 40.0, np.minimum(life, 40.0))
        >>> c = np.where(cured | (life > 40.0), 1, 0)
        >>> model = sp.MixtureCure(sp.Weibull).fit_bayes(x, Z, c)
        >>> sorted(model.default_priors)
        ['alpha_coef_0', 'lfp_p', 'lfp_p_coef_0']
        >>> model.default_priors["lfp_p"]
        'Uniform(0, 1)'
        """
        return super().fit_bayes(
            x,
            Z,
            c,
            n,
            t,
            priors=priors,
            fixed=fixed,
            tl=tl,
            tr=tr,
            importance=importance,
            method=method,
            **options,
        )

    @refuses_other_letters()
    def fit_bayes_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        *,
        priors: Any = None,
        importance: bool = False,
        method: str = "auto",
        **columns: Any,
    ) -> Any:
        """:meth:`fit_bayes` on the columns of a DataFrame, named as
        ``fit_from_df`` names them (``x_col``, ``Z_cols``, ``c_col``,
        ``n_col``, ``tl_col``, ``tr_col``, ``xl_col``, ``xr_col``); a
        coefficient is then named by its parameter and its covariate's
        column."""
        return super().fit_bayes_from_df(
            df,
            x_col=x_col,
            Z_cols=Z_cols,
            c_col=c_col,
            n_col=n_col,
            xl_col=xl_col,
            xr_col=xr_col,
            tl_col=tl_col,
            tr_col=tr_col,
            priors=priors,
            importance=importance,
            method=method,
            **columns,
        )

    @property
    def latency(self) -> Any:
        """The distribution of the time to failure of a susceptible
        unit."""
        return self.dist.latency

    @property
    def _failures_from(self) -> Any:
        """The distribution whose support the failures lie in."""
        return self.dist.latency

    @property
    def signs(self) -> tuple[float, ...]:
        latency = self.dist.latency.name
        return tuple(
            1.0 if name == INCIDENCE else _links.sign(latency, name)
            for name in self.parameter_names
        )

    def _resolve_covariates(
        self,
        covariates: Mapping[str, Any] | None,
        p: int,
        names: list[str] | None,
    ) -> tuple[npt.NDArray, ...]:
        """As the distributional regression's, with this default: every
        column on the incidence (``lfp_p``) and on the latency's life
        parameter (its scale, location or rate), none on its shape."""
        if covariates is None:
            life = LATENCIES[canonical_name(self.dist.latency)]
            covariates = {INCIDENCE: list(range(p)), life: list(range(p))}
        return super()._resolve_covariates(covariates, p, names)

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        *params: float,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``size`` draws at each covariate row of ``Z``, row by row, and
        the row each was drawn at. A unit that never fails is drawn as
        ``inf``, as the univariate limited-failure model draws it."""
        from surpyval.utils.rng import as_generator

        Z_arr = onp.atleast_2d(onp.asarray(Z, dtype=float))
        rng = None if random_state is None else as_generator(random_state)
        x, Z_out = [], []
        for row in Z_arr:
            dist_params = [
                float(onp.ravel(v)[0])
                for v in self._dist_params_at(row, params)
            ]
            U = uniform_draws(size, rng)
            x.append(onp.asarray(self.dist.qf(U, *dist_params), dtype=float))
            Z_out.append(onp.tile(row, (size, 1)))
        return onp.concatenate(x), onp.vstack(Z_out)


class MixtureCureModel(CuredShareBounds, DistributionalRegressionModel):
    r"""
    A fitted mixture-cure regression (:func:`MixtureCure`).

    A unit with covariates :math:`z` is susceptible (ever fails) with
    probability :math:`\pi(z)`, and a susceptible unit's time to failure
    has the latency distribution at that row's parameters:

    .. math::
        S(t \mid z) = 1 - \pi(z) + \pi(z)\, S_u(t \mid z), \qquad
        g\bigl(\pi(z)\bigr) = g(\pi) + x_\pi(z)' b_\pi .

    ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf`` and the bounds are the
    population's: the survival levels off at the cure probability, the
    quantile function is infinite beyond the susceptible probability,
    and :meth:`mean` is infinite. Each takes ``susceptible=True`` for
    the latency alone, the life of a unit that does fail.

    ``params`` are the latency's parameters at ``Z = 0`` (at ``center``
    for a fit with ``center=True``), then ``lfp_p``, the susceptible
    probability there, then each parameter's coefficients, named
    ``<parameter>_<column>``. A positive coefficient means a shorter
    life: on ``lfp_p``, a higher chance of ever failing (``exp`` of a
    logit coefficient is the odds ratio of failing); on a scale or
    location, an earlier failure, as in the AFT models.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import WeibullMixtureCure
    >>> rng = np.random.default_rng(5)
    >>> lot = rng.binomial(1, 0.5, 600)
    >>> fails = rng.random(600) < np.where(lot == 1, 0.5, 0.2)
    >>> life = 100 * rng.weibull(2.0, 600)
    >>> x = np.where(fails & (life < 400), life, 400.0)
    >>> c = np.where(fails & (life < 400), 0, 1)
    >>> model = WeibullMixtureCure.fit(x, lot, c=c)
    >>> model.parameter_names
    ['alpha', 'beta', 'lfp_p', 'alpha_coef_0', 'lfp_p_coef_0']
    >>> model.susceptible_probability([[0], [1]]).round(2)
    array([0.22, 0.53])
    """

    _dict_model = "MixtureCureModel"
    _repr_title = "Mixture-Cure Regression SurPyval Model"

    @classmethod
    def _fitter_from_dict(cls, model_dict: dict, links: tuple) -> Any:
        latency = str(model_dict.get("latency"))
        if canonical_name(latency) not in LATENCIES:
            raise ValueError(f"Unknown latency distribution {latency!r}")
        dist = _cured(latency)
        return MixtureCureFitter(
            dist, links=dict(zip(dist.parameter_names, links))
        )

    def to_dict(self) -> dict:
        """
        Serialise the fitted model to a plain, JSON-ready ``dict``: the
        latency distribution, each parameter's link and columns, the
        parameters and, where it can be computed, their covariance.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval
        >>> rng = np.random.default_rng(5)
        >>> lot = rng.binomial(1, 0.5, 600)
        >>> fails = rng.random(600) < np.where(lot == 1, 0.5, 0.2)
        >>> life = 100 * rng.weibull(2.0, 600)
        >>> x = np.where(fails & (life < 400), life, 400.0)
        >>> c = np.where(fails & (life < 400), 0, 1)
        >>> model = surpyval.WeibullMixtureCure.fit(x, lot, c=c)
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool(np.allclose(restored.sf(50, [1]), model.sf(50, [1])))
        True
        """
        return super().to_dict()

    def _subclass_dict_entries(self) -> dict:
        return {"latency": self.latency.name}

    @property
    def latency(self) -> Any:
        """The distribution of the time to failure of a susceptible
        unit."""
        dist: Any = self.distribution
        return dist.latency

    @property
    def incidence_link(self) -> str:
        """The link of the susceptible probability: ``"logit"``,
        ``"probit"`` or ``"cloglog"``."""
        return str(self.links[-1])

    # -- when the Wald bounds mean nothing (the incidence at its limit) -----

    def _wald_problem(self) -> str | None:
        """Why the Wald bounds of this fit mean nothing, or None: the fit
        has no finite maximum (the susceptible probability at 0 or 1, or a
        coefficient running off, as its fit warned), or the covariance of
        its parameters is not positive definite."""
        names = list(self.parameter_names)
        share = float(self.params[names.index(INCIDENCE)])
        at_limit = min(share, 1.0 - share) < _SHARE_LIMIT
        if self._on_an_end():
            # (the others' bounds take it as known)
            at_limit = False
        if at_limit:
            where = (
                "the share that can ever fail (lfp_p) with every covariate "
                f"at 0 is at its limit ({share:.6g})"
            )
        else:
            where = None
        if getattr(self, "maximum", None) == "no finite maximum":
            return where or (
                "the fit's likelihood has no finite maximum (as its fit "
                "warned)"
            )
        try:
            _, _, cov = self._inference_state()
        except ValueError:
            return None
        smallest = _smallest_eigenvalue(
            cov, self._held() | self._on_an_end(), names
        )
        if smallest is None:
            return None
        if not onp.isfinite(smallest[1]):
            return "the parameters' covariance is not finite"
        if where is not None or smallest[0] <= 0.0:
            return (where + ", and " if where else "") + (
                "the parameters' covariance is not positive definite "
                f"(its smallest eigenvalue is {smallest[1]:.3g})"
            )
        return None

    def _on_an_end(self) -> set:
        """``lfp_p`` where its estimate is 1, the end of its range, and the
        fit is a maximum there."""
        share = float(self.params[list(self.parameter_names).index(INCIDENCE)])
        at = share == 1.0 and INCIDENCE not in self.fixed
        return {INCIDENCE} if at and self.maximum in PASSED_CHECKS else set()

    def _parameter_at_rows_cb(
        self,
        name: str,
        Z: Any,
        alpha_ci: float,
        bound: str,
        method: str,
        *args: Any,
        **kwargs: Any,
    ) -> npt.NDArray:
        if method == "wald" and name in self._on_an_end():
            row = no_wald_at_an_end(name, bound, 1.0)
            return onp.tile(row, (len(self._prepare_Z(Z)), 1))
        return super()._parameter_at_rows_cb(
            name, Z, alpha_ci, bound, method, *args, **kwargs
        )

    def _refuse_wald(self, method: str) -> None:
        """Refuse the Wald bounds where :meth:`_wald_problem` says they
        mean nothing, naming the bounds that take the limit into
        account."""
        if method != "wald":
            return
        why = self._wald_problem()
        if why is None:
            return
        use = (
            "Use method='lr' (the likelihood-ratio bounds, which follow the "
            "likelihood to the limit) or method='bootstrap'"
        )
        if getattr(self, "_restored", False):
            # (both need the data, which a restored model does not keep)
            use = (
                "Refit the model to its data for the likelihood-ratio "
                "(method='lr') or bootstrap bounds, which a model restored "
                "from a dict cannot compute"
            )
        raise ValueError(
            f"No Wald bounds for this {self.distribution.name} fit: {why}, "
            f"so its standard errors mean nothing. {use}; or fit fewer "
            "covariates on lfp_p, or a penalised fit, if the data cannot "
            "tell the share that never fails (follow-up that ends before "
            "the survival levels off)."
        )

    def _wald_state(
        self, robust: bool, cluster: npt.ArrayLike | None, method: str
    ) -> tuple[npt.NDArray, npt.NDArray | None, npt.NDArray]:
        self._refuse_wald("wald")
        return super()._wald_state(robust, cluster, method)

    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
        Z: npt.ArrayLike | pd.DataFrame | None = None,
    ) -> npt.NDArray:
        check_alpha_ci(alpha_ci)
        from surpyval.univariate.regression._bootstrap import bound_method

        self._refuse_wald(bound_method(self, "param_cb", method, bca=True))
        check_option("bound", bound, BOUNDS)
        if name in (
            self.parameter_names
            if Z is None
            else self.distribution.parameter_names
        ):  # (any other is refused there)
            warn_past_tested(alpha_ci, method)
        if method == "wald" and Z is None and name in self._on_an_end():
            return no_wald_at_an_end(name, bound, 1.0)
        return super().param_cb(
            name,
            alpha_ci=alpha_ci,
            bound=bound,
            method=method,
            n_boot=n_boot,
            random_state=random_state,
            robust=robust,
            cluster=cluster,
            Z=Z,
        )

    param_cb.__doc__ = DistributionalRegressionModel.param_cb.__doc__

    @says_its_state
    def covariance(self) -> npt.NDArray:
        cov = super().covariance()
        names = list(self.parameter_names)
        smallest = _smallest_eigenvalue(
            cov, self._held() | self._on_an_end(), names
        )
        if smallest is not None and (
            not onp.isfinite(smallest[1]) or smallest[0] <= 0.0
        ):
            warnings.warn(
                "The covariance of this mixture-cure fit is not positive "
                f"definite (its smallest eigenvalue is {smallest[1]:.3g}): "
                "the likelihood is not at a maximum it can be read at "
                "(the share that can ever fail at its limit, or a "
                "coefficient running off), so the standard errors mean "
                "nothing. Use the likelihood-ratio or bootstrap bounds "
                "(method='lr' or 'bootstrap').",
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return cov

    covariance.__doc__ = DistributionalRegressionModel.covariance.__doc__

    # -- the two parts ------------------------------------------------------

    _share_kind = "limit"
    _cure_parameter = INCIDENCE
    _cure_words = "1 - lfp_p"

    def _cured_from_value(self, value: npt.NDArray) -> npt.NDArray:
        return 1.0 - value

    def _cured_from_link(self, eta: npt.NDArray) -> npt.NDArray:
        # (the share at eta is 1 less than one at -eta, or falls from 1 as
        # exp(-exp(eta)): not 1 - lfp_p, whose digits are gone next to 1)
        link = self.incidence_link
        if link == "cloglog":
            return onp.exp(-onp.exp(eta))
        return onp.asarray(_links.inverse(link, -eta), dtype=float)

    def _wald_cure_problem(self) -> str | None:
        return self._wald_problem()

    def _share_hazard(self, Z: Any, params: Any) -> Any:
        return -np.log1p(-self.model._dist_params_at(Z, params)[-1])

    def _parts(self, Z: Any) -> tuple[list[npt.NDArray], npt.NDArray]:
        """The latency's parameters and the susceptible probability at
        each row of ``Z``."""
        rows = self._rows(Z)
        with onp.errstate(all="ignore"):
            values = self.model._dist_params_at(rows, self._eval_params())
        values = [
            onp.asarray(v, dtype=float) * onp.ones(rows.shape[0])
            for v in values
        ]
        missing = ~onp.all(onp.isfinite(rows), axis=1)
        values = [onp.where(missing, onp.nan, v) for v in values]
        return values[:-1], values[-1]

    def susceptible_probability(self, Z: Any) -> Any:
        """
        The probability that a unit with covariates ``Z`` ever fails,
        :math:`\\pi(z)`: one value per row of ``Z`` (a number for one
        row).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullMixtureCure
        >>> rng = np.random.default_rng(5)
        >>> lot = rng.binomial(1, 0.5, 600)
        >>> fails = rng.random(600) < np.where(lot == 1, 0.5, 0.2)
        >>> life = 100 * rng.weibull(2.0, 600)
        >>> x = np.where(fails & (life < 400), life, 400.0)
        >>> c = np.where(fails & (life < 400), 0, 1)
        >>> model = WeibullMixtureCure.fit(x, lot, c=c)
        >>> round(float(model.susceptible_probability([1])), 2)
        0.53
        """
        _, pi = self._parts(Z)
        return float(pi[0]) if pi.size == 1 else pi

    def cure_probability(self, Z: Any) -> Any:
        """
        The probability that a unit with covariates ``Z`` never fails,
        :math:`1 - \\pi(z)`: the level its survival curve settles at.
        """
        _, pi = self._parts(Z)
        out = 1.0 - pi
        return float(out[0]) if out.size == 1 else out

    def cure_given_survival(self, x: npt.ArrayLike, Z: Any) -> npt.NDArray:
        r"""
        The probability that a unit still running at age ``x`` is one
        that never fails:

        .. math::
            P(\text{cured} \mid T > x, z)
            = \frac{1 - \pi(z)}{1 - \pi(z) + \pi(z)\, S_u(x \mid z)} .

        It starts at the cure probability and rises towards 1 as the
        unit outlives the susceptible ones: the chance that a part still
        in service is free of the defect, or that a patient still
        event-free is cured. ``x`` and ``Z`` pair as for :meth:`sf`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullMixtureCure
        >>> rng = np.random.default_rng(5)
        >>> lot = rng.binomial(1, 0.5, 600)
        >>> fails = rng.random(600) < np.where(lot == 1, 0.5, 0.2)
        >>> life = 100 * rng.weibull(2.0, 600)
        >>> x = np.where(fails & (life < 400), life, 400.0)
        >>> c = np.where(fails & (life < 400), 0, 1)
        >>> model = WeibullMixtureCure.fit(x, lot, c=c)
        >>> model.cure_given_survival([0, 100, 300], [1]).round(2)
        array([0.47, 0.73, 1.  ])
        """
        t = onp.asarray(x, dtype=float)
        cure = onp.asarray(self.cure_probability(Z), dtype=float)
        check_paired_rows(t.size, cure.size, grid=False)
        S = onp.asarray(self.sf(t, Z), dtype=float)
        with onp.errstate(all="ignore"):
            out = cure / S
        return onp.where(onp.isnan(S), onp.nan, onp.minimum(out, 1.0))

    def _latency_call(self, fn: str, x: Any, Z: Any) -> npt.NDArray:
        """The latency distribution's ``fn`` at ``x`` for each row of
        ``Z``, paired as the model's own functions pair them."""
        t = onp.asarray(x, dtype=float)
        lat, _ = self._parts(Z)
        check_paired_rows(t.size, lat[0].size)
        size = max(t.size, lat[0].size)
        flat = onp.broadcast_to(t.reshape(-1), (size,))
        lat = [onp.broadcast_to(v, (size,)) for v in lat]
        lower = float(self.latency.support[0])
        at_start = {"sf": 1.0, "ff": 0.0, "Hf": 0.0, "df": 0.0, "hf": 0.0}
        below = flat <= lower if onp.isfinite(lower) else flat < -onp.inf
        with onp.errstate(all="ignore"):
            inside = onp.where(below, lower + 1.0, flat)
            out = onp.asarray(
                getattr(self.latency, fn)(inside, *lat), dtype=float
            )
            if fn != "qf":
                out = onp.where(below & (flat < lower), at_start[fn], out)
                out = onp.where(
                    below & (flat == lower) & (fn in ("sf", "ff", "Hf")),
                    at_start[fn],
                    out,
                )
        out = onp.where(onp.isnan(flat + lat[0]), onp.nan, out)
        if t.ndim == 0 and size == 1:
            return out[0]
        return out.reshape(t.shape) if t.size == size else out

    def sf(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """
        Survival at ``x`` for covariates ``Z``: the population's, which
        levels off at :meth:`cure_probability`. ``susceptible=True``
        gives the latency's, the survival of a unit that does fail.
        """
        if susceptible:
            return self._latency_call("sf", x, Z)
        return super().sf(x, Z, **kw)

    def ff(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Failure probability by ``x``; as :meth:`sf`. The population's
        rises to :meth:`susceptible_probability`, not to 1."""
        if susceptible:
            return self._latency_call("ff", x, Z)
        return super().ff(x, Z, **kw)

    def df(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Density at ``x``; as :meth:`sf`."""
        if susceptible:
            return self._latency_call("df", x, Z)
        return super().df(x, Z, **kw)

    def hf(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Hazard rate at ``x``; as :meth:`sf`. The population's falls
        towards 0 as the survivors become mostly the cured."""
        if susceptible:
            return self._latency_call("hf", x, Z)
        return super().hf(x, Z, **kw)

    def Hf(
        self, x: npt.ArrayLike, Z: Any, *, susceptible: bool = False, **kw: Any
    ) -> npt.NDArray:
        """Cumulative hazard at ``x``; as :meth:`sf`."""
        if susceptible:
            return self._latency_call("Hf", x, Z)
        return super().Hf(x, Z, **kw)

    def qf(
        self,
        p: npt.ArrayLike,
        Z: Any,
        *,
        grid: bool = False,
        susceptible: bool = False,
    ) -> npt.NDArray:
        """
        The quantile at probability ``p`` for covariates ``Z``. The
        population's is infinite at and beyond the susceptible
        probability (that fraction never fails); ``susceptible=True``
        gives the latency's, the age by which a fraction ``p`` of the
        units that do fail have failed.
        """
        if not susceptible:
            return super().qf(p, Z, grid=grid)
        from surpyval.utils.validation import warn_outside_unit_interval

        u = onp.asarray(p, dtype=float)
        u = onp.where(warn_outside_unit_interval(u), onp.nan, u)
        if grid:
            rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
            return onp.stack(
                [self._latency_call("qf", u.reshape(-1), row) for row in rows]
            )
        return self._latency_call("qf", u, Z)

    def _quantile_cb_rows(
        self,
        probs: npt.NDArray,
        rows: npt.NDArray,
        alpha_ci: float,
        bound: str,
        method: str,
        *args: Any,
        **kwargs: Any,
    ) -> npt.NDArray:
        """``quantile_cb``'s bounds (see the regressions' own). With
        ``method="lr"`` the upper bound is ``inf`` wherever the
        likelihood region holds parameters whose susceptible probability
        at the row is at most ``p``: a fraction ``p`` of such units may
        never fail, so the quantile is infinite there. Whether it does is
        the profile lower bound on ``lfp_p`` at the row, at the same
        level; that side is not searched, and the other is the one-sided
        bound at the same critical value."""
        sup = super()._quantile_cb_rows
        if method != "lr":
            return sup(probs, rows, alpha_ci, bound, method, *args, **kwargs)
        return self._cured_quantile_lr(
            sup,
            "lfp_p",
            lambda low, q: low <= q,
            "lfp_p's lower bound is at most p",
            probs,
            rows,
            alpha_ci,
            bound,
            *args,
            **kwargs,
        )

    def mean(self, Z: Any, *, susceptible: bool = False) -> Any:
        """
        The mean life of a unit with covariates ``Z``. The population's
        is infinite wherever some units never fail (returned as ``inf``,
        without a warning, as the univariate limited-failure model's);
        ``susceptible=True`` gives the latency's mean, the mean life of
        the units that do fail.
        """
        lat, pi = self._parts(Z)
        out = onp.full(pi.shape, onp.nan)
        with onp.errstate(all="ignore"):
            for j in onp.flatnonzero(~onp.isnan(pi)):
                out[j] = float(self.latency.mean(*(float(v[j]) for v in lat)))
        if not susceptible:
            out = onp.where((pi < 1) & ~onp.isnan(out), onp.inf, out)
        elif onp.any(onp.isposinf(out)):
            warnings.warn(
                "The latency's mean is infinite at {} of the {} covariate "
                "rows (for example a log-logistic shape at or below 1). "
                "Use a quantile, qf(p, Z, susceptible=True), "
                "instead.".format(int(onp.sum(onp.isposinf(out))), out.size),
                UserWarning,
                stacklevel=caller_stacklevel(),
            )
        return float(out[0]) if out.size == 1 else out

    def distribution_at(self, Z: Any) -> Any:
        """
        The distribution of a unit with the covariate row ``Z``, as a
        univariate limited-failure model (``Weibull.from_params(...,
        lfp_p=...)``), with every univariate function.
        """
        return super().distribution_at(Z)

    def _times_at_hazard(
        self, params: Any, center: Any, H_target: Any, Z: Any
    ) -> npt.NDArray:
        """The times at which the population's cumulative hazard reaches
        ``H_target``, row by row of ``Z`` (a bootstrap refit's
        quantiles, for ``quantile_cb``): the population's quantile
        function, in closed form, infinite where the target is past the
        plateau."""
        rows = onp.asarray(self._centred(Z, center), dtype=float)
        with onp.errstate(all="ignore"):
            u = -onp.expm1(-onp.asarray(H_target, dtype=float))
            values = self.model._dist_params_at(rows, params)
            values = [
                onp.asarray(v, dtype=float) * onp.ones(rows.shape[0])
                for v in values
            ]
            return onp.asarray(self.distribution.qf(u, *values), dtype=float)

    # -- follow-up ------------------------------------------------------------

    def follow_up(self) -> dict:
        r"""
        Whether the units were followed for long enough to tell a cured
        fraction from failures still to come (Maller and Zhou's check).

        A cure fraction is only identified by a *plateau*: a stretch at
        the end of follow-up in which units are still under observation
        and nothing fails. With :math:`t_f` the largest failure time and
        :math:`t_{max}` the largest time of all, the check counts the
        failures :math:`N` in the last stretch of the failure times as
        long as the plateau, :math:`(2 t_f - t_{max},\ t_f]`. Few
        failures there says the failures had thinned out before
        follow-up ended; many says they were still arriving at their
        usual rate. The p-value is Maller and Zhou's approximation,
        :math:`(1 - N/n)^n`: small values are evidence that follow-up
        was sufficient.

        Returns
        -------
        dict
            ``{"last_failure", "last_time", "plateau", "n_plateau",
            "n_failures_in_window", "n", "p_value", "sufficient"}``:
            the largest failure time and the largest time, their
            difference, the number of units censored after the last
            failure, :math:`N`, the number of units, the p-value, and
            whether it is below 0.05.

        Raises
        ------
        ValueError
            For a model without its data, or data with left or interval
            censoring or truncation (the check is for exact and
            right-censored times).

        References
        ----------
        Maller, R. A. and Zhou, X. (1996), "Survival Analysis with
        Long-Term Survivors", Wiley, section 4.3.
        """
        data = getattr(self, "data", None)
        if data is None:
            raise ValueError(
                "follow_up needs the data the model was fitted to, which "
                "a restored model does not keep."
            )
        return _follow_up(data)


def _follow_up(data: Any) -> dict:
    c = onp.asarray(data.c)
    if onp.any((c != 0) & (c != 1)) or bool(onp.any(data.truncated_mask)):
        raise ValueError(
            "The follow-up check is for exact and right-censored times "
            "without truncation; these data have left or interval "
            "censoring or truncation. Look at the non-parametric estimate "
            "(Turnbull.fit) for a plateau instead."
        )
    x = onp.asarray(data.x, dtype=float)
    n = onp.asarray(data.n, dtype=float)
    failed = c == 0
    if not failed.any():
        raise ValueError(
            "There are no failures, so there is nothing to check the "
            "follow-up against."
        )
    t_f = float(x[failed].max())
    t_max = float(x.max())
    window = failed & (x > 2 * t_f - t_max) & (x <= t_f)
    N = float(n[window].sum())
    total = float(n.sum())
    p_value = float((1.0 - N / total) ** total)
    return {
        "last_failure": t_f,
        "last_time": t_max,
        "plateau": t_max - t_f,
        "n_plateau": float(n[(~failed) & (x > t_f)].sum()),
        "n_failures_in_window": N,
        "n": total,
        "p_value": p_value,
        "sufficient": bool(p_value < 0.05),
    }


def MixtureCure(
    latency: Any,
    incidence: str = "logit",
    covariates: Mapping[str, Any] | None = None,
    links: Mapping[str, str] | None = None,
) -> MixtureCureFitter:
    r"""
    A mixture-cure regression fitter: a fraction of the units never
    fails, and covariates act both on that fraction and on the lifetime
    of the rest.

    .. math::
        S(t \mid z) = 1 - \pi(z) + \pi(z)\, S_u(t \mid z)

    :math:`\pi(z)` is the probability of ever failing (the *incidence*;
    ``lfp_p`` in the model), with ``g(\pi(z))`` linear in the covariates;
    :math:`S_u` is the ``latency`` distribution with covariates on its
    parameters. Both parts are fitted together by maximum likelihood,
    with every censoring, truncation, count and weight of SurPyval's
    data model. It is ``latency.fit(..., lfp=True)`` with covariates.

    Parameters
    ----------
    latency : ParametricFitter
        The distribution of the time to failure of a susceptible unit:
        Weibull, LogNormal, LogLogistic, Gamma or Exponential.
    incidence : {"logit", "probit", "cloglog"}, optional
        The link of the susceptible probability. Default ``"logit"``
        (logistic regression: ``exp`` of a coefficient is an odds
        ratio).
    covariates : dict, optional
        The default of ``fit``'s ``covariates``: each parameter's
        columns of ``Z``, e.g. ``{"lfp_p": [0, 1], "alpha": [0]}``. By
        default every column acts on ``lfp_p`` and on the latency's life
        parameter (the scale ``alpha`` of a Weibull or LogLogistic,
        ``mu`` of a LogNormal, the rate of a Gamma or Exponential), and
        none on its shape.
    links : dict, optional
        A link per latency parameter (the default is log for a positive
        parameter and identity for one on the whole line).

    Returns
    -------
    MixtureCureFitter
        With ``fit``, ``fit_from_df`` (``formulas={"lfp_p": ...,
        "alpha": ...}`` gives each part its own formula) and
        ``fit_penalised``, each returning a :class:`MixtureCureModel`.

    Examples
    --------
    >>> from surpyval import MixtureCure, Weibull
    >>> MixtureCure(Weibull)
    WeibullMixtureCure: mixture-cure regression fitter (Weibull latency)
    >>> MixtureCure(Weibull, incidence="probit").links
    ('log', 'log', 'probit')
    """
    _check_latency(latency)
    if incidence not in _links.PROBABILITY_LINKS:
        raise ValueError(
            "incidence = {!r} is not a link of a probability; use one of "
            "{}.".format(incidence, list(_links.PROBABILITY_LINKS))
        )
    given = dict(links or {})
    if INCIDENCE in given and given[INCIDENCE] != incidence:
        raise ValueError(
            "links['lfp_p'] and incidence both name the incidence's link; "
            "give incidence only."
        )
    given[INCIDENCE] = incidence
    return MixtureCureFitter(
        _cured(name_here(latency, LATENCIES) or latency.name),
        covariates,
        given,
    )
