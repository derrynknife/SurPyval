"""Bayesian fits of the single-campaign software reliability models:
``JelinskiMoranda.fit_bayes`` and ``LittlewoodVerrall.fit_bayes``.

One campaign is one series of failures, and says little about some of
what these models hold: how many faults there are in all, or how much a
fix changes the rate. The likelihood levels off instead of falling as
those run off, so the maximum-likelihood fit often has no estimate and
its bounds no end. What is known beforehand (the size of the program, an
earlier release) goes in as a prior, and the posterior is then exact: a
sum over the whole numbers of faults, or the grid.

Which parameters must have a proper prior
-----------------------------------------
**Jelinski-Moranda's** ``N``, on any data. With a flat prior on ``log
phi`` the likelihood integrated over the rate is, but for a constant,
``prod(N - i + 1) / (N T - K)**n``, which tends to ``T**-n`` as ``N``
grows: a positive constant, so the sum over ``N`` is finite only where
the prior's is, and always then. ``phi`` may be left flat on its log: the
integral over it is finite at every ``N >= n``.

**Littlewood-Verrall's** ``alpha``, on any data. As ``alpha`` grows with
``psi / alpha`` held, the likelihood tends to that of exponential gaps,
again a positive constant. ``beta0`` and ``beta1`` given no prior are flat
on ``beta0 / alpha`` and ``beta1 / alpha``, the size of the gaps
(:class:`~surpyval.bayes.prior.FlatMeanGap`): writing ``m(i) = psi(i) /
alpha``, each gap's density is at most the smaller of ``1 / (e t_i)`` and
``1 / m(i)``, whose product over four failures or more has an integral
over ``m`` that no ``alpha`` exceeds, so the posterior is proper with any
proper prior on ``alpha``. A coefficient given ``prior.flat()`` is flat on
its own scale, which multiplies that by ``alpha``: ``alpha``'s prior must
then have a finite mean (a finite second moment with both), and that is
checked.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from surpyval.bayes.posterior import Posterior
from surpyval.bayes.prior import (
    DistributionPrior,
    Flat,
    FlatMeanGap,
    PriorSpec,
)
from surpyval.bayes.region import RegionFamily, RegionTarget
from surpyval.bayes.result import (
    BayesianResult,
    fit_target,
    interval_levels,
)
from surpyval.bayes.target import (
    Reparameterisation,
    Target,
    register_adapter,
    register_target,
)
from surpyval.recurrent.software.jelinski_moranda import (
    _FAR,
    JelinskiMoranda,
    _Campaign,
    _campaign,
    _from_data,
    _NoGrowth,
)
from surpyval.recurrent.software.littlewood_verrall import (
    PSI,
    LittlewoodVerrall,
    _Gaps,
    _NoAlpha,
    _read,
)
from surpyval.utils.shapes import keeps_query_shape, numeric_array
from surpyval.utils.surpyval_data import SurpyvalData, notation_as_data
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
)
from surpyval.utils.warnings import ignoring_warnings

#: Jelinski-Moranda's sum over the whole numbers of faults: every one up
#: to ``n + WHOLE``, then blocks each ``STEP`` longer than the last, each
#: read at its middle.
WHOLE = 2000
STEP = 1.005
#: Points of the rate at each number of faults (an even lattice of its
#: log, over the range where the density is within ``DEPTH`` of its peak,
#: in log density): as many as make ``POINTS`` in all, within these.
RATES = (129, 2049)
POINTS = 40_000
DEPTH = 25.0
#: The posterior's share left out: the numbers of faults that together
#: hold less.
_LEFT_OUT = 1e-8
#: (``LittlewoodVerrall`` is an instance, the decorated class's)
_FITTER: Any = LittlewoodVerrall
#: The start of alpha where it has no maximum-likelihood estimate.
_ALPHA_START = 10.0


# ---------------------------------------------------------------------------
# Jelinski-Moranda
# ---------------------------------------------------------------------------
@register_target
class JelinskiMorandaTarget(Target):
    """The Jelinski-Moranda model's side of a Bayesian fit: the
    campaign's likelihood, that ``fit`` maximises, over the whole numbers
    ``N`` and the rate ``phi``, summed and integrated by a grid of its
    own (:meth:`own_grid`).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent.software.bayes import JelinskiMorandaTarget
    >>> target = JelinskiMorandaTarget(np.array([3.0, 8, 20]), 30.0, True)
    >>> target.names, bool(np.isfinite(target.neg_ll(np.array([4, 0.03]))))
    (['N', 'phi'], True)
    """

    tag = "jelinski_moranda"
    family = "Jelinski-Moranda model"
    unit_name = "time between failures"
    default_method = "grid"
    names = ["N", "phi"]
    bounds = [(0, None), (0, None)]

    def __init__(
        self, failures: npt.ArrayLike, end: float, ended: bool
    ) -> None:
        self.failures = np.asarray(failures, dtype=float)
        self.end = float(end)
        self.ended = bool(ended)
        given = np.append(self.failures, self.end) if ended else self.failures
        c = (
            np.r_[np.zeros(self.failures.size, dtype=int), 1]
            if ended
            else None
        )
        self.stats: _Campaign = _campaign(given, c, False)[0]
        self.data = self.failures
        self.fixed = {}
        self.dist = RegionFamily("Jelinski-Moranda", self.names, self.bounds)
        try:
            self.mle = JelinskiMoranda.fit(given, c)
        except _NoGrowth:
            # (N has no estimate: the likelihood rises for ever with it)
            self.mle = None

    # -- the likelihood ------------------------------------------------------
    def log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        N = theta[:, 0]
        # (a whole number carried through its log and back is one still)
        near = np.round(N)
        N = np.where(np.abs(N - near) <= 1e-9 * near, near, N)
        n = self.stats.n
        with np.errstate(all="ignore"):
            out = self.stats.log_likelihood(np.maximum(N, n), theta[:, 1])
        ok = (N >= n) & (theta[:, 1] > 0) & np.isfinite(out)
        return np.where(ok, out, -np.inf)

    def neg_ll(self, theta: npt.NDArray) -> float:
        return -float(self.log_lik(theta)[0])

    def _spans(self) -> tuple[npt.NDArray, npt.NDArray]:
        """The times between failures (and the time since the last, where
        testing went on), and how many faults had been found before
        each."""
        gaps = np.diff(self.failures, prepend=0.0)
        since = self.end - self.failures[-1]
        if since > 0:
            gaps = np.append(gaps, since)
        return gaps, np.arange(gaps.size, dtype=float)

    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        gaps, found = self._spans()
        with np.errstate(all="ignore"):
            rate = theta[:, 1:] * np.round(theta[:, :1] - found)
            failed = found < self.stats.n
            out = np.where(failed, np.log(rate), 0.0) - rate * gaps
        return np.where(np.isfinite(out), out, -np.inf)

    def unit_counts(self) -> npt.NDArray:
        return np.ones(self._spans()[0].size)

    # -- the models ----------------------------------------------------------
    def with_params(self, theta: npt.NDArray) -> Any:
        return JelinskiMoranda.from_params(
            [float(np.round(theta[0])), float(theta[1])], n=self.stats.n
        )

    def mle_interval(self, name: str, alpha_ci: float) -> tuple | None:
        found = super().mle_interval(name, alpha_ci)
        if found is None and self.mle is not None:
            # (an upper bound without end is one)
            with ignoring_warnings():
                lo, hi = self.mle.param_cb(name, alpha_ci=alpha_ci)
            return float(lo), float(hi)
        return found

    def simulate(self, theta: npt.NDArray, rng: Any) -> Any:
        model = self.with_params(theta)
        model.x, model.T, model._ended = self.failures, self.end, self.ended
        x, c = model._simulation().simulate(rng)
        failures = x if c is None else x[np.asarray(c) == 0]
        return failures, float(np.max(x, initial=0.0))

    def observed(self) -> Any:
        return self.failures, self.end

    def statistics(self) -> dict:
        return _campaign_statistics(self.ended)

    # -- priors --------------------------------------------------------------
    def check(self, bound: Any) -> None:
        N = bound.fixed.get("N")
        if N is not None and not (N == np.round(N) and N >= self.stats.n):
            raise ValueError(
                "N is the number of faults, a whole number of at least the "
                f"{self.stats.n} failures found; it is fixed at {N:g}."
            )

    def check_flat(self, bound: Any) -> None:
        if "N" in bound.improper_names:
            raise ValueError(
                "N, the number of faults, needs a proper prior: as N grows "
                "with each fault's rate phi falling, the likelihood tends to "
                "a constant (that of a steady rate), on any data, so "
                "without a prior every number of faults however large stays "
                "as likely and the posterior has no finite mass. Give the "
                "range the number of faults is believed to be in, for "
                f"example priors={{'N': surpyval.prior.between("
                f"{self.stats.n}, {5 * self.stats.n})}}."
            )

    # -- the posterior: a sum over N, a quadrature over phi ------------------
    def _numbers(self, bound: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The whole numbers of faults summed over, and how many each
        stands for."""
        if "N" in bound.fixed:
            return np.array([bound.fixed["N"]]), np.ones(1)
        n = self.stats.n
        near = np.arange(n, n + WHOLE + 1, dtype=float)
        k = int(np.log(_FAR / near[-1]) / np.log(STEP)) + 1
        ends = np.unique(np.floor(near[-1] * STEP ** np.arange(k + 1)))
        sizes = np.diff(ends)
        middle = np.floor(ends[:-1] + 0.5 * (sizes + 1))
        return np.append(near, middle), np.append(np.ones(near.size), sizes)

    def _log_prior(self, bound: Any) -> Any:
        """``log_prior(N, log phi)``: the density at the whole numbers
        ``N`` (its own scale) and of ``log phi``."""
        own = bound.spec.single.get("N")
        t = bound.transforms[0]
        if "N" in bound.fixed or own is None:
            rest = bound
        else:
            from surpyval.bayes.prior import BoundPriors

            rest = BoundPriors(
                PriorSpec(
                    {**bound.spec.single, "N": Flat()}, bound.spec.joint
                ),
                bound.dist,
                bound.names,
                self.bounds,
                False,
                False,
                False,
                {k: v for k, v in bound.fixed.items()},
                target=self,
            )

        def of_number(N: npt.NDArray) -> npt.NDArray:
            if "N" in bound.fixed:
                return np.zeros(N.shape)
            if own is None:  # (a joint prior's density is of log N)
                return -np.log(N)
            if isinstance(own, DistributionPrior):
                # (at the whole number itself: a uniform's end, carried
                # through its log, is outside it)
                with np.errstate(all="ignore"):
                    return np.asarray(own._log_df(N), dtype=float)
            return np.asarray(
                own.log_density_phi(np.log(N), t), dtype=float
            ) - np.log(N)

        def log_prior(N: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
            """At ``N`` (m,) and ``u`` (m, r)."""
            r = u.shape[1]
            cols = []
            for name in bound.free_names:
                cols.append(
                    np.repeat(np.log(N), r) if name == "N" else u.ravel()
                )
            lp = rest.log_prior(np.stack(cols, axis=1)).reshape(u.shape)
            out: npt.NDArray = lp + of_number(N)[:, None]
            return np.where(np.isnan(out), -np.inf, out)

        return log_prior

    def own_grid(self, bound: Any) -> tuple:
        """The posterior: at each number of faults the rate on an even
        lattice in its log, over the range that holds it (found by
        narrowing a wide one, the density having one peak there), and the
        sum over the numbers."""
        n, stats = self.stats.n, self.stats
        N, size = self._numbers(bound)
        log_prior = self._log_prior(bound)
        E = stats.exposure(N)
        from surpyval.recurrent.software.jelinski_moranda import _log_falling

        head = _log_falling(N, n) + np.log(size)

        def density(rows: npt.NDArray, u: npt.NDArray) -> npt.NDArray:
            with np.errstate(all="ignore"):
                ll = n * u - np.exp(u) * E[rows, None]
                out = ll + log_prior(N[rows], u) + head[rows, None]
            return np.where(np.isnan(out), -np.inf, out)

        def over_rates(rows: npt.NDArray, r: int) -> tuple:
            if "phi" in bound.fixed:
                u = np.full((rows.size, 1), np.log(bound.fixed["phi"]))
                return u, density(rows, u), np.ones(rows.size)
            return self._rates(bound, density, rows, E, r)

        rows = np.arange(N.size)
        u, lp, step = over_rates(rows, 65)
        by_number = np.logaddexp.reduce(lp + np.log(step)[:, None], axis=1)
        if not np.isfinite(by_number.max()):
            raise ValueError(
                "The prior gives no density to any number of faults N of at "
                f"least the {n} failures found with a rate the data allow. "
                "Check the priors' ranges."
            )
        self._check_tail(N, by_number)
        # the numbers that hold the posterior, the rate finer at each the
        # fewer they are
        order = np.argsort(by_number, kind="stable")
        share = np.exp(by_number[order] - logsumexp(by_number))
        rows = np.sort(order[np.cumsum(share) >= _LEFT_OUT])
        u, lp, step = over_rates(
            rows, int(np.clip(POINTS // rows.size, *RATES)) | 1
        )
        log_w = lp + np.log(step)[:, None]
        log_z = float(logsumexp(log_w))
        points = np.stack(
            [np.repeat(N[rows], u.shape[1]), np.exp(u).ravel()], axis=1
        )
        w = np.exp(log_w.ravel() - log_z)
        i, j = np.unravel_index(
            int(np.argmax(lp - np.log(size[rows])[:, None])), lp.shape
        )
        post = Posterior(
            bound.names,
            bound.free_names,
            points,
            w,
            "grid",
            transforms=[bound.transforms[i] for i in bound.free_idx],
            # (each number's rates a lattice of its own)
            shape=None if "phi" in bound.fixed else u.shape,
            whole=["N"],
        )
        diag = {
            "method": "grid",
            "free_parameters": list(bound.free_names),
            "grid_points": int(w.size),
            "how": (
                f"Computed exactly: a sum over {int(rows.size)} numbers of "
                "faults"
                + (
                    "."
                    if "phi" in bound.fixed
                    else ", with the rate phi integrated at each."
                )
            ),
            "mode": [float(N[rows[i]]), float(np.exp(u[i, j]))],
            "log_evidence": (
                log_z - self._prior_mass(bound)
                if bound.proper and not bound.spec.joint
                else float("nan")
            ),
            "ok": True,
            "approximate": False,
        }
        return post, diag

    def _rates(
        self,
        bound: Any,
        density: Any,
        rows: npt.NDArray,
        E: npt.NDArray,
        r: int,
    ) -> tuple:
        """``(u, log density, step)``: at each number of faults, ``r``
        values of ``log phi`` over the range where the density
        is within ``DEPTH`` of its peak."""
        j = bound.free_names.index("phi")
        centre = np.log(self.stats.n / E[rows])
        lo, hi = centre - 60.0, centre + 60.0
        at = bound.centres()[j]
        if np.isfinite(at):
            lo, hi = np.minimum(lo, at - 60.0), np.maximum(hi, at + 60.0)
        cuts = bound.cuts()[j]
        lo, hi = np.maximum(lo, cuts[0]), np.minimum(hi, cuts[1])
        hi = np.maximum(hi, lo)
        share = np.linspace(0.0, 1.0, r)
        here = np.arange(rows.size)
        for _ in range(60):
            u = lo[:, None] + (hi - lo)[:, None] * share
            # (the ends themselves, not a rounding outside a prior's)
            u[:, -1] = hi
            lp = density(rows, u)
            top = np.argmax(lp, axis=1)
            near = lp > np.max(lp, axis=1)[:, None] - DEPTH
            near[here, top] = True
            first = np.maximum(np.argmax(near, axis=1) - 1, 0)
            last = np.minimum(r - np.argmax(near[:, ::-1], axis=1), r - 1)
            # (numbers the prior rules out have no range to find)
            out = ~np.isfinite(lp[here, top])
            if np.all((last - first >= r // 2) | out):
                break
            lo, hi = u[here, first], u[here, last]
        # (the trapezium rule: half a cell at each end)
        lp = lp.copy()
        lp[:, [0, -1]] -= np.log(2.0)
        step = np.maximum((hi - lo) / (r - 1), 1e-300)
        return u, lp, step

    def _check_tail(self, N: npt.NDArray, by_number: npt.NDArray) -> None:
        """Refuse a prior on ``N`` whose tail still holds some of the
        posterior past every number summed."""
        if N.size == 1:
            return
        far = N > N[-1] / 10.0
        if logsumexp(by_number[far]) - logsumexp(by_number) > np.log(1e-6):
            raise ValueError(
                "The prior on N gives too much to numbers of faults without "
                f"end: past {N[-1] / 10.0:.0e} faults the posterior still "
                "holds more than one part in a million. Give N a prior with "
                "a lighter tail, such as surpyval.prior.between(low, high)."
            )

    def _prior_mass(self, bound: Any) -> float:
        """The log of the sum of ``N``'s prior density over every whole
        number from 1, which the evidence divides by."""
        if "N" in bound.fixed:
            return 0.0
        own = bound.spec.single["N"]
        near = np.arange(1, self.stats.n, dtype=float)
        N, size = self._numbers(bound)
        N, size = np.append(near, N), np.append(np.ones(near.size), size)
        with np.errstate(all="ignore"):
            if isinstance(own, DistributionPrior):
                lp = np.asarray(own._log_df(N), dtype=float)
            else:
                lp = np.asarray(
                    own.log_density_phi(np.log(N), bound.transforms[0])
                ) - np.log(N)
        return float(
            logsumexp(np.where(np.isnan(lp), -np.inf, lp) + np.log(size))
        )

    # -- words and saving ----------------------------------------------------
    def describe_data(self) -> str:
        return f"{self.stats.n} failures in a test of {self.end:g}"

    def same_data(self, other: Any) -> bool:
        return _same_campaign(self, other)

    def to_dict(self) -> dict:
        return {
            "target": self.tag,
            "failures": self.failures.tolist(),
            "end": self.end,
            "ended": self.ended,
        }

    @classmethod
    def from_dict(cls, d: dict) -> JelinskiMorandaTarget:
        return cls(
            np.asarray(d["failures"], dtype=float), d["end"], d["ended"]
        )


def _campaign_statistics(ended: bool) -> dict:
    """What a posterior predictive check compares of a campaign,
    ``(failure times, end)``."""

    def count(campaign: Any) -> float:
        return float(np.size(campaign[0]))

    def last(campaign: Any) -> float:
        return float(campaign[1])

    def early(campaign: Any) -> float:
        failures, end = campaign
        if np.size(failures) == 0:
            return float("nan")
        return float(np.mean(np.asarray(failures)) / end)

    first = (
        {"number of failures": count}
        if ended
        else {"time to the last failure": last}
    )
    return {**first, "mean failure time as a share of the test": early}


def _same_campaign(a: Any, b: Any) -> bool:
    return bool(
        np.array_equal(a.failures, b.failures)
        and a.end == b.end
        and a.ended == b.ended
    )


# ---------------------------------------------------------------------------
# Littlewood-Verrall
# ---------------------------------------------------------------------------
@register_target
class LittlewoodVerrallTarget(RegionTarget):
    """The Littlewood-Verrall model's side of a Bayesian fit: the
    likelihood region of its likelihood-ratio bounds, over ``[alpha,
    beta0, beta1]`` as reported
    (:class:`~surpyval.bayes.region.RegionTarget`).

    The engines work in the logs of ``alpha`` and of the two ends of
    ``psi`` (its values at the first gap and at the next one), inside
    which ``psi`` is positive at every gap; the priors stay on the
    parameters reported.

    Examples
    --------
    >>> from surpyval.recurrent import LittlewoodVerrall
    >>> from surpyval.recurrent.software.bayes import (
    ...     LittlewoodVerrallTarget)
    >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
    >>> mle = LittlewoodVerrall.fit(truth.random(200, 1), gaps=True)
    >>> LittlewoodVerrallTarget(mle, False).names
    ['alpha', 'beta0', 'beta1']
    """

    tag = "littlewood_verrall"
    grid_words = "method='grid' (the default)"
    unit_name = "time between failures"

    def __init__(self, model: Any, ended: bool) -> None:
        from surpyval.recurrent.software._likelihood_ratio import (
            littlewood_verrall_region,
        )

        self.gaps: _Gaps = model._data
        self.shell = model
        self.failures = np.asarray(model.x, dtype=float)
        self.end = float(self.failures[-1] + self.gaps.since)
        self.ended = bool(ended)
        super().__init__(
            model,
            littlewood_verrall_region(model),
            family="Littlewood-Verrall model",
            dist_name="Littlewood-Verrall",
            data=self.failures,
        )
        if model.maximum == "no finite maximum":
            # (alpha has no estimate; the model is where the search
            # starts, and no fit)
            self.mle = None

    # -- the likelihood ------------------------------------------------------
    def start(self) -> npt.NDArray:
        return self._estimates.copy()

    def log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        with np.errstate(all="ignore"):
            first, last = self.gaps.ends(theta[:, 1], theta[:, 2])
            ok = (theta[:, 0] > 0) & (first > 0) & (last > 0)
            out = np.full(len(theta), -np.inf)
            out[ok] = self.gaps.log_likelihoods(
                theta[ok, 0], first[ok], last[ok]
            )
        return out

    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        d = self.gaps
        a = theta[:, :1]
        with np.errstate(all="ignore"):
            first, last = d.ends(theta[:, 1:2], theta[:, 2:3])
            psi = d.psi(first, last)
            own = psi[:, :-1]
            out = np.log(a) - a * np.log1p(d.t / own) - np.log(own + d.t)
            if d.since > 0:
                after = -a * np.log1p(d.since / psi[:, -1:])
                out = np.hstack([out, after])
        return np.where(np.isfinite(out), out, -np.inf)

    def unit_counts(self) -> npt.NDArray:
        return np.ones(self.gaps.n + int(self.gaps.since > 0))

    def reparam(self, bound: Any) -> Any | None:
        free = list(bound.free_names)
        if not {"beta0", "beta1"} <= set(free):
            return None
        i0, i1 = free.index("beta0"), free.index("beta1")
        d = self.gaps
        span = float((d.n + 1.0) ** d.power - 1.0)

        def forward(phi: npt.NDArray) -> npt.NDArray:
            u = np.array(np.atleast_2d(phi), dtype=float)
            with np.errstate(all="ignore"):
                first, last = d.ends(u[:, i0].copy(), u[:, i1].copy())
                u[:, i0], u[:, i1] = np.log(first), np.log(last)
            return u

        def inverse(u: npt.NDArray) -> npt.NDArray:
            phi = np.array(np.atleast_2d(u), dtype=float)
            with np.errstate(all="ignore"):
                first, last = np.exp(phi[:, i0]), np.exp(phi[:, i1])
                phi[:, i0], phi[:, i1] = d.betas(first, last)
            return phi

        def log_det(u: npt.NDArray) -> npt.NDArray:
            u = np.atleast_2d(u)
            # |d(beta0, beta1) / d(first, last)| = 1 / span
            out: npt.NDArray = u[:, i0] + u[:, i1] - np.log(span)
            return out

        names = ["log alpha" if n == "alpha" else n for n in free]
        names[i0], names[i1] = "log psi(1)", f"log psi({d.n + 1})"
        return Reparameterisation(names, forward, inverse, log_det)

    # -- the models ----------------------------------------------------------
    def with_params(self, theta: npt.NDArray) -> Any:
        return LittlewoodVerrall.from_params(
            np.asarray(theta, dtype=float),
            n=self.gaps.n,
            psi=self.shell.psi_form,
        )

    def simulate(self, theta: npt.NDArray, rng: Any) -> Any:
        model = copy.copy(self.shell)
        model.params = np.asarray(theta, dtype=float)
        drawn = model._simulation().simulate(rng)
        if drawn is None:
            raise ValueError("psi(i) is not positive as far as this runs.")
        gaps, c = drawn
        times = np.cumsum(gaps)
        failures = times if c is None else times[:-1]
        return failures, float(times[-1])

    def observed(self) -> Any:
        return self.failures, self.end

    def statistics(self) -> dict:
        return _campaign_statistics(self.gaps.since > 0)

    # -- priors --------------------------------------------------------------
    def default_priors(self, spec: Any, fixed: dict) -> dict:
        """``beta0`` and ``beta1`` given none are flat on their ratio to
        ``alpha`` (:class:`~surpyval.bayes.prior.FlatMeanGap`)."""
        covered = set(spec.single) | set(fixed)
        for j in spec.joint:
            if not j.is_likelihood:
                covered |= set(j.names or self.names)
        return {
            name: FlatMeanGap()
            for name in ("beta0", "beta1")
            if name not in covered
        }

    def extra_prior(self, bound: Any) -> Any | None:
        """The density of :class:`~surpyval.bayes.prior.FlatMeanGap`: ``1
        / alpha`` a coefficient that has it."""
        k = sum(isinstance(p, FlatMeanGap) for p in bound.spec.single.values())
        if k == 0 or "alpha" in bound.fixed:
            return None
        j = bound.free_names.index("alpha")

        def log_density(phi: npt.NDArray) -> npt.NDArray:
            out: npt.NDArray = -k * np.atleast_2d(phi)[:, j]
            return out

        return log_density

    def check_flat(self, bound: Any) -> None:
        if "alpha" in bound.improper_names:
            raise ValueError(
                "alpha needs a proper prior: as alpha grows with psi growing "
                "in proportion, the likelihood tends to a constant (that of "
                "exponential gaps, whose rates have no scatter), on any "
                "data, so without a prior every alpha however large stays "
                "as likely and the posterior has no finite mass. Give the "
                "range alpha is believed to be in: the failure rates' "
                "coefficient of variation from one fix to the next is "
                "1 / sqrt(alpha), so for one between 0.3 and 1 give "
                "priors={'alpha': surpyval.prior.between(1, 11)}."
            )
        flat = [
            n
            for n in ("beta0", "beta1")
            if n in bound.improper_names
            and not isinstance(bound.spec.single.get(n), FlatMeanGap)
        ]
        if flat and "alpha" not in bound.fixed:
            self._check_moment(bound, flat)

    def _check_moment(self, bound: Any, flat: list) -> None:
        """Refuse a prior on ``alpha`` with too heavy a tail for the flat
        coefficients (see the module's description)."""
        p = bound.spec.single.get("alpha")
        if p is None:  # (a joint normal of log alpha: every moment)
            return
        t = bound.transforms[0]
        phi = np.array([150.0, 300.0])
        with np.errstate(all="ignore"):
            lp = np.asarray(p.log_density_phi(phi, t), dtype=float)
        if not np.all(np.isfinite(lp)):
            return
        slope = (lp[1] - lp[0]) / (phi[1] - phi[0])
        if slope + len(flat) < -1e-6:
            return
        raise ValueError(
            f"With {' and '.join(flat)} flat on the scale reported "
            "(prior.flat()), alpha's prior must "
            f"have a finite {'second moment' if len(flat) == 2 else 'mean'}, "
            f"and {p.describe(t)} does not: the posterior would have no "
            f"finite mass. Give alpha a prior with a lighter tail, such as "
            "surpyval.prior.between(low, high), or leave "
            f"{' and '.join(flat)}"
            " without a prior, for the default (flat on the ratio to alpha)."
        )

    # -- words and saving ----------------------------------------------------
    def describe_data(self) -> str:
        form = "" if self.shell.psi_form == "linear" else "**2"
        return (
            f"{self.gaps.n} failures in a test of {self.end:g}, "
            f"psi(i) = beta0 + beta1 i{form}"
        )

    def same_data(self, other: Any) -> bool:
        return _same_campaign(self, other)

    def to_dict(self) -> dict:
        return {
            "target": self.tag,
            "gaps": self.gaps.t.tolist(),
            "since": self.gaps.since,
            "failures": self.failures.tolist(),
            "psi": self.shell.psi_form,
            "u": self.shell._u.tolist(),
            "maximum": self.shell.maximum,
            "ended": self.ended,
        }

    @classmethod
    def from_dict(cls, d: dict) -> LittlewoodVerrallTarget:
        gaps = _Gaps(np.asarray(d["gaps"]), d["since"], PSI[d["psi"]])
        return cls(
            _FITTER._fitted_model(
                gaps,
                np.asarray(d["u"], dtype=float),
                d["psi"],
                np.asarray(d["failures"], dtype=float),
                d["maximum"],
            ),
            d["ended"],
        )


def _is_littlewood_verrall_fit(model: Any) -> bool:
    from surpyval.recurrent.software.littlewood_verrall import (
        LittlewoodVerrallModel,
    )

    return isinstance(model, LittlewoodVerrallModel) and hasattr(
        model, "_data"
    )


def _is_jelinski_moranda_fit(model: Any) -> bool:
    from surpyval.recurrent.software.jelinski_moranda import (
        JelinskiMorandaModel,
    )

    return isinstance(model, JelinskiMorandaModel) and hasattr(model, "x")


register_adapter(
    _is_littlewood_verrall_fit,
    lambda m: LittlewoodVerrallTarget(m, m._data.since > 0),
)
register_adapter(
    _is_jelinski_moranda_fit,
    lambda m: JelinskiMorandaTarget(m.x, m.T, bool(m._ended)),
)


# ---------------------------------------------------------------------------
# The results
# ---------------------------------------------------------------------------
class _BayesianCampaign(BayesianResult):
    """What the two software models' Bayesian fits share: the time to
    the next failure and the failure rate now, for the software as the
    campaign left it."""

    _on: tuple = ("next_failure_sf",)

    @property
    def n(self) -> int:
        """The failures found."""
        return int(self.target.failures.size)

    # -- every point's functions ---------------------------------------------
    def _function(self, on: str, x: npt.NDArray) -> npt.NDArray:
        """``on`` at the times ``x`` (m,) at every point: ``(points,
        m)``."""
        raise NotImplementedError

    def _rate(self) -> npt.NDArray:
        """The (expected) failure rate now at every point."""
        raise NotImplementedError

    def _wait(self, p: npt.NDArray) -> npt.NDArray:
        """The ``p`` quantiles of the time to the next failure at every
        point."""
        raise NotImplementedError

    def _levels(
        self, values: npt.NDArray, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The credible interval of each column of ``values``."""
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        levels = interval_levels(alpha_ci, bound)
        out = np.array(
            [
                np.asarray(self.posterior.wquantile(col, levels), dtype=float)
                for col in values.T
            ]
        ).reshape(values.shape[1], len(levels))
        return out if len(levels) == 2 else out[:, 0]

    @staticmethod
    def _ahead(x: npt.ArrayLike) -> npt.NDArray:
        values = numeric_array(x, "x")
        if np.any(values < 0):
            raise ValueError(
                "x is time ahead of now (or from the start of testing), so "
                f"it cannot be negative; got {values[values < 0][:5]}"
            )
        return values.ravel()

    # -- the next failure ----------------------------------------------------
    @keeps_query_shape
    def next_failure_sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """
        The chance that the software runs a further ``x`` without a
        failure, the uncertainty in the parameters averaged in (the
        posterior predictive).
        """
        values = self._function("next_failure_sf", self._ahead(x))
        return self.posterior.expectation(values)

    @keeps_query_shape
    def next_failure_qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """
        The time by which the next failure comes with probability ``p``,
        the uncertainty in the parameters averaged in
        (:meth:`next_failure_sf` inverted); ``inf`` where the chance that
        there is ever another is no more than ``p``.
        """
        from scipy.optimize import brentq

        flat = np.asarray(p, dtype=float).ravel()
        if np.any((flat < 0) | (flat > 1)):
            raise ValueError(
                "p is a probability, between 0 and 1; got "
                f"{flat[(flat < 0) | (flat > 1)][:5]}"
            )
        out = np.full(flat.size, np.nan)
        never = float(self.posterior.weights @ (self._rate() == 0))
        for j, pj in enumerate(flat):
            if np.isnan(pj):
                continue
            if pj == 0:
                out[j] = 0.0
                continue
            if pj >= 1.0 - never:
                out[j] = np.inf
                continue
            own = self._wait(np.array([pj]))[:, 0]
            finite = own[np.isfinite(own)]
            lo, hi = float(finite.min()), float(finite.max())

            def gap(t: float, pj: float = float(pj)) -> float:
                return float(self.next_failure_sf(t)) - (1.0 - pj)

            while gap(hi) > 0:
                hi *= 2.0
            out[j] = lo if gap(lo) <= 0 else brentq(gap, lo, hi, rtol=1e-12)
        return out

    def cri(
        self,
        x: npt.ArrayLike,
        on: str = "next_failure_sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        A credible interval for a function of the model at the times
        ``x``: the posterior's ``alpha_ci / 2`` and ``1 - alpha_ci / 2``
        points of its value over the parameters.

        Parameters
        ----------
        x : array like or scalar
            The times: ahead of now for ``"next_failure_sf"``, from the
            start of testing for the others.
        on : str, optional
            The function: ``"next_failure_sf"`` (the default), and for
            Jelinski-Moranda also ``"cif"`` and ``"iif"``.
        alpha_ci : float, optional
            1 minus the credible level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided adds a last ``[lower, upper]`` axis.
        """
        if on not in self._on:
            raise ValueError(
                f"on must be one of {', '.join(self._on)}; got {on!r}. "
                "(quantile_cri gives the interval of a quantile of the time "
                "to the next failure, current_rate_cri of the failure rate "
                "now, param_cri of a parameter.)"
            )
        shape = np.shape(x)
        out = self._levels(self._function(on, self._ahead(x)), alpha_ci, bound)
        return out.reshape(shape + out.shape[1:])[()]

    def quantile_cri(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """A credible interval for the time by which the next failure
        comes with probability ``p``."""
        flat = np.asarray(p, dtype=float).ravel()
        if np.any((flat < 0) | (flat > 1)):
            raise ValueError(
                "p is a probability, between 0 and 1; got "
                f"{flat[(flat < 0) | (flat > 1)][:5]}"
            )
        # (through the inverse, which is finite where no fault is left)
        with np.errstate(divide="ignore"):
            inverse = 1.0 / self._wait(flat)
            turned = {"lower": "upper", "upper": "lower"}.get(bound, bound)
            out = 1.0 / self._levels(inverse, alpha_ci, turned)
        if bound == "two-sided":
            out = out[:, ::-1]
        return out.reshape(np.shape(p) + out.shape[1:])[()]

    # -- the rate now --------------------------------------------------------
    def current_rate(self) -> float:
        """The expected failure rate now, after the failures found: its
        posterior mean."""
        return float(self.posterior.weights @ self._rate())

    def current_rate_cri(
        self, alpha_ci: float = 0.05, bound: str = "two-sided"
    ) -> npt.NDArray:
        """A credible interval for the failure rate now."""
        out: npt.NDArray = self._levels(
            self._rate()[:, None], alpha_ci, bound
        )[0]
        return out

    # -- confidence bounds are another thing ---------------------------------
    def _refuse_cb(self, what: str, instead: str) -> Any:
        raise ValueError(
            "A Bayesian fit has credible intervals, not confidence bounds: "
            f"use {instead} in place of {what}."
        )

    def param_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`param_cri`."""
        return self._refuse_cb("param_cb", "param_cri(name)")

    def current_rate_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: use :meth:`current_rate_cri`."""
        return self._refuse_cb("current_rate_cb", "current_rate_cri()")


class BayesianJelinskiMoranda(_BayesianCampaign):
    """
    A Bayesian Jelinski-Moranda model (``JelinskiMoranda.fit_bayes``): the
    posterior of the number of faults ``N``, a whole number, and of the
    rate ``phi`` at which each is found.

    The posterior is a sum over the whole numbers of faults with the
    rate integrated at each, so it is exact. The interval of ``N`` (and of
    the faults left) is of whole numbers, and holds at least its stated
    probability.

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians of ``N`` and ``phi``.
    posterior : Posterior
        The posterior's points.
    mle : JelinskiMorandaModel or None
        The maximum-likelihood fit; ``None`` where the data show no
        growth and it has no estimate.
    n : int
        The failures found.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.recurrent import JelinskiMoranda
    >>> x = [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99]
    >>> model = JelinskiMoranda.fit_bayes(
    ...     x, priors={"N": sp.prior.between(12, 40)})
    >>> model.remaining_faults_cri()
    array([ 1., 30.])
    >>> lo, hi = model.cri(20.0)    # no failure in the next 20 days
    >>> bool(0 < lo < model.next_failure_sf(20.0) < hi)
    True
    """

    model_tag = "BayesianJelinskiMoranda"
    _on = ("next_failure_sf", "cif", "iif")

    def _function(self, on: str, x: npt.NDArray) -> npt.NDArray:
        N, phi = self.posterior.points[:, :1], self.posterior.points[:, 1:]
        if on == "cif":
            out = -N * np.expm1(-phi * x)
        elif on == "iif":
            out = N * phi * np.exp(-phi * x)
        else:
            out = np.exp(-self._rate()[:, None] * x)
        return np.asarray(out)

    def _rate(self) -> npt.NDArray:
        N, phi = self.posterior.points.T
        return np.asarray(phi * (N - self.n))

    def _wait(self, p: npt.NDArray) -> npt.NDArray:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = -np.log1p(-p) / self._rate()[:, None]
        return np.where((p == 0)[None, :], 0.0, out)

    @keeps_query_shape
    def cif(self, x: npt.ArrayLike) -> npt.NDArray:
        """The expected number of failures by the test time ``x`` from
        the start, the uncertainty in the parameters averaged in."""
        return self.posterior.expectation(
            self._function("cif", self._ahead(x))
        )

    @keeps_query_shape
    def iif(self, x: npt.ArrayLike) -> npt.NDArray:
        """The expected failure rate at the test time ``x`` from the
        start, the uncertainty in the parameters averaged in."""
        return self.posterior.expectation(
            self._function("iif", self._ahead(x))
        )

    def remaining_faults(self) -> int:
        """The posterior median of the faults left, ``N - n``."""
        return int(self.params[0] - self.n)

    def remaining_faults_cri(
        self, alpha_ci: float = 0.05, bound: str = "two-sided"
    ) -> npt.NDArray:
        """A credible interval for the faults left: whole numbers, which
        hold at least ``1 - alpha_ci`` of the posterior."""
        return self.param_cri("N", alpha_ci=alpha_ci, bound=bound) - self.n

    @keeps_query_shape
    def remaining_faults_cdf(self, k: npt.ArrayLike) -> npt.NDArray:
        """The posterior probability that at most ``k`` faults are left;
        ``remaining_faults_cdf(0)`` is the probability that the software
        has none."""
        left = self.posterior.points[:, 0] - self.n
        w = self.posterior.weights
        return np.array(
            [
                float(w @ (left <= v)) if not np.isnan(v) else np.nan
                for v in np.asarray(k, dtype=float).ravel()
            ]
        )


class BayesianLittlewoodVerrall(_BayesianCampaign):
    """
    A Bayesian Littlewood-Verrall model
    (``LittlewoodVerrall.fit_bayes``): the posterior of ``alpha``,
    ``beta0`` and ``beta1``.

    Its predictions of the next failure carry both uncertainties: of the
    next failure's rate, as the model itself does, and of the parameters.

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians of ``alpha``, ``beta0`` and ``beta1``.
    posterior : Posterior
        The posterior's points.
    mle : LittlewoodVerrallModel or None
        The maximum-likelihood fit; ``None`` where ``alpha`` has no
        estimate.
    n : int
        The failures seen.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.recurrent import LittlewoodVerrall
    >>> truth = LittlewoodVerrall.from_params([3.0, 10.0, 2.0])
    >>> model = LittlewoodVerrall.fit_bayes(
    ...     truth.random(40, random_state=1), gaps=True,
    ...     priors={"alpha": sp.prior.between(1, 11)})
    >>> lo, hi = model.cri(10.0)
    >>> bool(0 < lo < model.next_failure_sf(10.0) < hi < 1)
    True
    """

    model_tag = "BayesianLittlewoodVerrall"

    def _psi_next(self) -> npt.NDArray:
        gaps = self.target.gaps
        _, last = gaps.ends(
            self.posterior.points[:, 1], self.posterior.points[:, 2]
        )
        return np.asarray(last)

    def _function(self, on: str, x: npt.NDArray) -> npt.NDArray:
        alpha = self.posterior.points[:, :1]
        return np.exp(-alpha * np.log1p(x / self._psi_next()[:, None]))

    def _rate(self) -> npt.NDArray:
        return np.asarray(self.posterior.points[:, 0] / self._psi_next())

    def _wait(self, p: npt.NDArray) -> npt.NDArray:
        alpha = self.posterior.points[:, :1]
        with np.errstate(divide="ignore", over="ignore"):
            out = self._psi_next()[:, None] * np.expm1(-np.log1p(-p) / alpha)
        return np.asarray(out)


# ---------------------------------------------------------------------------
# The fits
# ---------------------------------------------------------------------------
def fit_jelinski_moranda(
    x: Any,
    c: Any = None,
    *,
    gaps: bool = False,
    priors: Any = None,
    method: str = "auto",
) -> BayesianJelinskiMoranda:
    """See ``JelinskiMoranda.fit_bayes``."""
    if method not in ("auto", "grid"):
        raise ValueError(
            "method must be 'auto' or 'grid' for the Jelinski-Moranda model, "
            f"whose posterior is computed exactly; got {method!r}. (N is a "
            "whole number, which the Laplace approximation, a normal, does "
            "not describe.)"
        )
    x = notation_as_data(x)
    if isinstance(x, SurpyvalData):
        x, c = _from_data(x, c)
    _, failures, end = _campaign(x, c, gaps)
    ended = c is not None and bool(np.any(np.asarray(c) == 1))
    model: BayesianJelinskiMoranda = fit_target(
        JelinskiMorandaTarget(failures, end, ended),
        priors,
        method=method,
        result=BayesianJelinskiMoranda,
    )
    return model


def fit_littlewood_verrall(
    x: Any,
    c: Any = None,
    *,
    gaps: bool = False,
    psi: str = "linear",
    priors: Any = None,
    method: str = "auto",
    points: int | None = None,
) -> BayesianLittlewoodVerrall:
    """See ``LittlewoodVerrall.fit_bayes``."""
    from surpyval.utils.no_maximum import quiet_maximum_warnings

    check_option("psi", psi, tuple(PSI))
    spans, since, failures = _read(x, c, gaps)
    data = _Gaps(spans, since, PSI[psi])
    given = np.append(spans, since) if since > 0 else spans
    flags = np.r_[np.zeros(spans.size, dtype=int), 1] if since > 0 else None
    try:
        with quiet_maximum_warnings():
            mle = LittlewoodVerrall.fit(given, flags, gaps=True, psi=psi)
        mle.x, mle._data = failures, data
    except _NoAlpha:
        # (alpha has no estimate: the search for the posterior's peak
        # starts from the best psi at a middling alpha)
        best, _ = data.search(alpha=_ALPHA_START)
        mle = _FITTER._fitted_model(
            data,
            np.append(np.log(_ALPHA_START), best.x),
            psi,
            failures,
            "no finite maximum",
        )
    ended = c is not None and bool(np.any(np.asarray(c) == 1))
    model: BayesianLittlewoodVerrall = fit_target(
        LittlewoodVerrallTarget(mle, ended),
        priors,
        method=method,
        points=points,
        result=BayesianLittlewoodVerrall,
    )
    return model


__all__ = [
    "BayesianJelinskiMoranda",
    "BayesianLittlewoodVerrall",
    "JelinskiMorandaTarget",
    "LittlewoodVerrallTarget",
    "fit_jelinski_moranda",
    "fit_littlewood_verrall",
]
