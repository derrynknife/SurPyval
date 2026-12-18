"""The likelihood-ratio and bootstrap bounds of a parametric recurrence
model (``ParametricRecurrenceModel``): an NHPP's intensity family fitted
by maximum likelihood to one or more systems.

Likelihood ratio (the one front door,
``surpyval._likelihood_ratio.profile.profile_bounds``). The bound on a
parameter is its profile-likelihood interval; the bound on a positive
function of the parameters (the cumulative intensity, the intensity, the
faults left) is the extreme of its log over the likelihood-ratio region
``{theta : 2[l(theta_hat) - l(theta)] <= c}`` (Cox and Hinkley 1974,
section 9.3; Meeker and Escobar 1998, section 8.3; for the NHPP, Rigdon
and Basu 2000, section 5.3; Cook and Lawless 2007, section 2.4).

Bootstrap. The case bootstrap with the system as the unit (Cook and
Lawless 2007, section 3.6 for recurrent events; Davison and Hinkley
1997, section 3.8 for clustered data): the systems are drawn with
replacement, each with all its rows, each copy a system of its own, and
the model is refitted to each resample by its own fitter. The interval
is the percentile interval, or the BCa interval with the acceleration
from the jackknife over the systems (``surpyval._bootstrap``). One system
is one series of failures, with no independent units to resample, so its
case bootstrap is refused (DECISIONS, D2).

Parametric bootstrap (``method='parametric_bootstrap'``; Efron and
Tibshirani 1993, section 6.5; Davison and Hinkley 1997, section 2.2):
each draw is data simulated from the fitted intensity over the data's
own observation, system by system and window by window, and the model
refitted to it as the data were; the interval is the percentile interval
of the refits. It needs no independent units, so one system has it; it
is conditional on the fitted model (its family, and the observation as
recorded), and on each draw being fitted: a simulated data set the
fitter refuses (no failures, say) is left out and counted in the one
warning. A window
closed at a time (a censoring row) is simulated as time-truncated: its
count is Poisson with the window's cumulative intensity, its times the
inverse cumulative intensity of uniform points. A window that ends at
its last failure is failure-truncated: it is simulated to the same
number of failures, its times the inverse cumulative intensity of the
arrivals of a unit-rate Poisson process (Rigdon and Basu 2000, section
2.3); with a finite number of faults it is drawn given that its last
failure comes, as it did (:func:`_failure_truncated`). Exact event times
only.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import (
    Resample,
    Resampling,
    Simulation,
    bca_interval,
    bootstrap_draws,
    jackknife_acceleration,
    jackknife_draws,
    past_half,
    percentile_interval,
    refuse_past_half,
)
from surpyval.utils.warnings import caller_stacklevel

#: Why one system has no bootstrap bound, and what to use (D2).
ONE_SYSTEM = (
    "the data are one system, one series of failures, and the case "
    "bootstrap resamples independent systems, of which there is one: the "
    "failures of a series are one dependent sequence (Efron and "
    "Tibshirani 1993, ch. 8; Davison and Hinkley 1997, section 8.2)",
    "method='wald' or method='lr'",
)
#: What ``method='parametric_bootstrap'`` is, for the refusal that names
#: it as the fix for one system (the maintainer, 12 Dec 2026).
ONE_SYSTEM_FIX = (
    "method='parametric_bootstrap' (data simulated from the fit and "
    "refitted, conditional on the model), or method='wald' or "
    "method='lr'"
)
#: The same for ``method='bca'``, which reads that bootstrap's refits.
ONE_SYSTEM_BCA = (
    "method='bca' reads the case bootstrap's refits, and " + ONE_SYSTEM[0],
    ONE_SYSTEM[1],
)


# -- the likelihood ratio --------------------------------------------------


def lr_region(
    model: Any, params: Any = None, held: tuple[int, ...] = ()
) -> Any:
    """The likelihood-ratio searches over the fit's parameters
    (``LikelihoodRegion``; ``params`` the full vector, by default
    ``_mle``, with the positions ``held`` fixed: an aliased coefficient),
    kept on the model while its parameters are as they are."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )
    from surpyval.utils.warnings import ignoring_warnings

    params = np.asarray(model._mle if params is None else params, dtype=float)
    point = params.tobytes()
    kept = model.__dict__.get("_lr_region_kept")
    if kept is not None and kept.point == point:
        return kept
    neg_ll = model._neg_ll
    with ignoring_warnings():
        try:
            cov = model.covariance()
        except ValueError:
            cov = None
    region = LikelihoodRegion(
        lambda theta: float(neg_ll(theta)),
        params,
        list(model.parameter_names),
        model._parameter_bounds(),
        set(held),
        cov,
        point=point,
    )
    dist: Any = getattr(model, "dist", None)
    if getattr(dist, "_lr_limit_path", None) is not None and len(
        dist.parameter_names
    ) == len(model.parameter_names):
        # (the family's limiting process, a candidate of the bounds' own:
        # ``path_limits``; a ``_lr_`` attribute, which does not pickle)
        region.__dict__["_lr_limit_source"] = functools.partial(
            path_limits, dist
        )
    model.__dict__["_lr_region_kept"] = region
    return region


#: The relative distances from a growth model's limiting process at which
#: a function of its members is evaluated to find the function's value
#: on the limit (``PathLimit.function``): the value at the last, where the
#: three agree as a function that converges does (each change a ten
#: thousandth of the one before, or below rounding); infinite where they
#: run off as one that does not (the faults left, ``a e^{-b T}``, as ``b
#: -> 0`` with ``a b`` held).
_LIMIT_EPS = (1e-8, 1e-12, 1e-16)
#: The limit's fit (``PathLimit``): Nelder-Mead in the log of ``c`` (and
#: the model's own parameters the limit keeps), to ``_LIMIT_XATOL`` in
#: them and to the rounding of the likelihood there (``_LIMIT_NOISE`` of
#: it), at most ``_LIMIT_MAXITER`` iterations a run and
#: ``_LIMIT_RESTARTS`` runs while a run gains more than that rounding.
_LIMIT_XATOL = 1e-12
_LIMIT_NOISE = 1e-14
_LIMIT_MAXITER = 2000
_LIMIT_RESTARTS = 5


class PathLimit:
    """The limiting process ``c t**p`` a growth model tends to at the edge
    of its parameters (``GrowthNHPPFitter._limit_power``), fitted to the
    same data, as the model of a ``LimitFit`` (``path_limits``): a
    Goel-Okumoto's constant rate as ``b -> 0`` with ``a b`` held, Musa-
    Okumoto's as ``theta -> 0``, a Yamada delayed S-shaped and a Rayleigh
    model's rate rising in proportion to time (#1864).

    Its likelihood and its functions are the family's at its members
    near it, along the path the family's edge follows
    (``dist._lr_limit_member``, at the relative distance
    ``_LIMIT_EPS[-1]``), so that it is the same likelihood (every kind of
    data the family's takes, on its clock) and the same functions (the
    caller's own, of the family's parameters). Its parameters are ``c``
    and those of the model's own that the limit keeps (a change point's
    ratio). ``_neg_ll`` is its least negative log-likelihood, and
    ``_lr_searches()`` the ``LikelihoodRegion`` of its parameters."""

    def __init__(self, dist: Any, region: Any) -> None:
        from scipy.optimize import minimize

        from surpyval.univariate.regression._likelihood_ratio import (
            LikelihoodRegion,
        )

        self.dist = dist
        self.ref = np.array(region.params, dtype=float)
        self.family_neg_ll = region.neg_ll
        start = np.asarray(dist._lr_limit_of(self.ref), dtype=float)
        k = len(region.names) - (start.size - 1)
        if any(i < k for i in region._held_idx):
            # (a parameter the path moves is held: the limit is not
            # reached)
            raise ValueError("held")
        names = ["c", *region.names[k:]]
        bounds = [(0, None), *region._bounds[k:]]
        held = {1 + i - k for i in region._held_idx}
        free = [j for j in range(start.size) if j not in held]
        logged = [bounds[j][0] == 0 and bounds[j][1] is None for j in free]

        def at(v: npt.NDArray) -> float:
            lim = start.copy()
            lim[free] = [np.exp(x) if lg else x for x, lg in zip(v, logged)]
            with np.errstate(all="ignore"):
                nll = self.neg_ll(lim)
            return nll if np.isfinite(nll) else np.inf

        v = np.array(
            [
                np.log(start[j]) if lg else start[j]
                for j, lg in zip(free, logged)
            ]
        )
        best = at(v)
        # (the likelihood at members 1e-16 from the limit is computed to
        # about 2e-15 of itself, the rounding of parameters near 1e32: a
        # simplex held to less than that, or restarted for a gain within
        # it, ran to its 20,000 iterations on that noise, 120,000
        # likelihoods for a YamadaDelayedS on an EffortClock, #1879)
        noise = _LIMIT_NOISE * max(1.0, abs(best)) if np.isfinite(best) else 0
        # The fit is settled where a run converges (``res.success``)
        # without gaining more than the rounding; otherwise it stopped at
        # its caps, and ``shortfall`` keeps what the last run still
        # gained, for the bounds that take the limit as a candidate to
        # warn of (``limit_shortfalls``): a limit whose likelihood is not
        # its least is placed outside the region, or given too small a
        # region of its own, and the bound would fall short silently.
        settled, gain, runs = False, np.inf, 0
        for _ in range(_LIMIT_RESTARTS):
            runs += 1
            res = minimize(
                at,
                v,
                method="Nelder-Mead",
                options={
                    "xatol": _LIMIT_XATOL,
                    "fatol": max(1e-14, noise),
                    "maxiter": _LIMIT_MAXITER,
                },
            )
            gain = float(best - res.fun) if np.isfinite(res.fun) else 0.0
            if not res.fun < best - max(1e-14, noise):
                if res.fun < best:
                    best, v = float(res.fun), np.asarray(res.x, dtype=float)
                settled = bool(res.success)
                break
            best, v = float(res.fun), np.asarray(res.x, dtype=float)
        self.shortfall: dict[str, float] | None = (
            None
            if settled
            else {"gain": max(gain, 0.0), "runs": runs, "cap": _LIMIT_MAXITER}
        )
        params = start.copy()
        params[free] = [np.exp(x) if lg else x for x, lg in zip(v, logged)]
        if not np.isfinite(best):
            raise ValueError("no finite likelihood at the limit")
        self.params = params
        self._neg_ll = float(best)
        self.region = LikelihoodRegion(
            self.neg_ll, params, names, bounds, held, self._covariance(params)
        )
        self.region.__dict__["_lr_limit_function"] = self.function

    def member(self, lim: Any, eps: float) -> npt.NDArray:
        """The family's member at the relative distance ``eps`` from the
        limit with parameters ``lim``."""
        return np.asarray(
            self.dist._lr_limit_member(
                np.asarray(lim, dtype=float), eps, self.ref
            ),
            dtype=float,
        )

    def neg_ll(self, lim: Any) -> float:
        """The limit's negative log-likelihood at its parameters ``lim``."""
        return float(self.family_neg_ll(self.member(lim, _LIMIT_EPS[-1])))

    def _covariance(self, params: npt.NDArray) -> npt.NDArray | None:
        """The inverse of the Hessian of ``neg_ll`` at ``params`` (the
        searches' Wald scale), or ``None`` where it is not positive
        definite."""
        import numdifftools as nd  # type: ignore[import-untyped]

        with np.errstate(all="ignore"):
            try:
                H = np.atleast_2d(nd.Hessian(self.neg_ll)(params))
                cov = np.linalg.inv(H)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                # (a member computed in Python floats that overflows near
                # the limit: no Wald scale, and the searches go on
                # without it, rather than the limit being dropped)
                return None
        ok = np.all(np.isfinite(cov)) and np.all(np.diag(cov) > 0)
        return cov if ok else None

    def function(
        self, psi: Callable[[npt.NDArray], float]
    ) -> Callable[[npt.NDArray], float]:
        """``psi``, a function of the family's parameters, as a function
        of the limit's: its value along the path to the limit
        (``_LIMIT_EPS``), ``inf`` or ``-inf`` where it runs off that way,
        ``nan`` where it does neither."""

        def on_limit(lim: npt.NDArray) -> float:
            with np.errstate(all="ignore"):
                p1, p2, p3 = (
                    float(psi(self.member(lim, e))) for e in _LIMIT_EPS
                )
            if np.isnan(p1) or np.isnan(p2) or np.isnan(p3):
                return np.nan
            if np.isinf(p3):
                return p3 if p2 == p3 or np.isfinite(p2) else np.nan
            if not np.isfinite(p2):
                return np.nan
            d1, d2 = p2 - p1, p3 - p2
            if abs(d2) <= 1e-3 * abs(d1) + 1e-13 * max(1.0, abs(p3)):
                return p3
            if d1 * d2 > 0 and abs(d2) >= 0.5 * abs(d1):
                return float(np.sign(d2) * np.inf)
            return np.nan

        return on_limit

    def _lr_searches(self) -> Any:
        return self.region


def path_limits(dist: Any, region: Any) -> list:
    """The family's limiting process (``PathLimit``) as a ``LimitFit`` of
    ``region``: its path the side of ``dist._lr_limit_path``, its other
    sides ``dist._lr_limit_sides``; none where the family declares none,
    a parameter its path moves is held, or it cannot be fitted."""
    from surpyval._likelihood_ratio.search import LimitFit

    with np.errstate(all="ignore"):
        try:
            limit = PathLimit(dist, region)
        except (ValueError, ArithmeticError, NotImplementedError):
            return []
    return [
        LimitFit(
            limit,
            tuple(dist._lr_limit_path),
            tuple(tuple(side) for side in dist._lr_limit_sides),
        )
    ]


def lr_param_cb(
    model: Any, name: str, alpha_ci: float, bound: str, region: Any = None
) -> npt.NDArray:
    """The profile-likelihood bound(s) on the parameter ``name`` (``nan``
    for one ``region`` holds, as its Wald bound is)."""
    from surpyval._likelihood_ratio.profile import profile_bounds

    region = lr_region(model) if region is None else region
    return profile_bounds(region, name, alpha_ci, bound)


def lr_function_cb(
    model: Any,
    f: Callable[[npt.NDArray, npt.NDArray], npt.NDArray],
    x: npt.NDArray,
    alpha_ci: float,
    bound: str,
    zero: Callable[[float], bool] = lambda at: False,
    region: Any = None,
) -> npt.NDArray:
    """The likelihood-ratio bound(s) on ``f(x, theta)``, positive, at each
    of ``x``: the extreme of ``log f`` over the region, its exponential
    returned. Two-sided bounds are ``(len(x), 2)``; one side has the shape
    of ``x``. Where ``f`` is 0 at ``x`` for every parameter (``zero``:
    the cumulative intensity at 0) the bound is 0. Elsewhere, where ``f``
    is 0 or not finite at the estimate (a power law's intensity at 0),
    its log has no value to search from, and the bound is ``nan``, with a
    warning, as the Wald bound is."""
    from surpyval._likelihood_ratio.profile import profile_bounds

    region = lr_region(model) if region is None else region
    x = np.atleast_1d(np.asarray(x, dtype=float)).reshape(-1)
    width = 2 if bound == "two-sided" else 1
    out = np.empty((x.size, width))
    missing: list[float] = []
    for k, at in enumerate(x):

        def psi(theta: npt.NDArray, at: float = at) -> float:
            with np.errstate(all="ignore"):
                return float(np.log(f(np.array([at]), theta)[0]))

        if zero(at):
            out[k] = 0.0
            continue
        if not np.isfinite(psi(region.params)):
            missing.append(at)
            out[k] = np.nan
            continue
        out[k] = np.exp(profile_bounds(region, psi, alpha_ci, bound))
    if missing:
        warnings.warn(
            f"The likelihood-ratio bound is nan at {len(missing)} of the "
            f"{x.size} times ({missing[:5]}): the function is 0 or "
            "infinite there at the estimate, so its log has no value to "
            "search from. Ask at a time inside the data's range.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    return out if bound == "two-sided" else out[:, 0]


# -- the bootstrap ---------------------------------------------------------


def system_codes(model: Any) -> tuple[Any, npt.NDArray, npt.NDArray]:
    """The fit's data (as the fit worked on it), each row's system coded
    0 to K - 1, and each row's window coded 0 to W - 1. A system observed
    in several windows (``windows=``) has a row id per window, which
    ``window_map`` maps to the system: the system is the unit."""
    from surpyval.utils.model_data import event_data

    data = event_data(model)
    ids = np.asarray(data.i).reshape(-1)
    windows = getattr(data, "window_map", None)
    system = (
        ids
        if windows is None
        else np.array([windows[i][0] for i in ids.tolist()])
    )
    _, codes = np.unique(system, return_inverse=True)
    _, window = np.unique(ids, return_inverse=True)
    return data, codes.reshape(-1), window.reshape(-1)


def one_system(model: Any) -> bool:
    """Whether the fit is of one system."""
    _, codes, _ = system_codes(model)
    return int(codes.max()) == 0


def resampling(
    model: Any,
    refit: Callable[..., Any],
    units: npt.NDArray | None = None,
) -> Resampling:
    """The case bootstrap of the fit's systems: each drawn with all its
    rows (all its windows), each copy a system of its own (its windows
    each an id of their own), and the model refitted to the resampled
    data (an ``EventHistoryData``) by ``refit``.

    ``units``, each row's unit coded 0 to K - 1 (a cluster of systems
    that share a frailty), replaces the system as the unit; ``refit`` is
    then given the resampled data and ``{id: copy}``, the copy of the
    unit each of its ids is in (each copy a cluster of its own)."""
    from surpyval.utils.event_history_data import EventHistoryData

    data, codes, window = system_codes(model)
    clustered = units is not None
    if units is not None:
        codes = np.asarray(units, dtype=int).reshape(-1)
    rows_of = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    n_windows = int(window.max()) + 1

    def refit_drawn(resample: Resample) -> Any:
        rows = np.concatenate([rows_of[k] for k in resample.drawn])
        ids = np.concatenate(
            [
                j * n_windows + window[rows_of[k]]
                for j, k in enumerate(resample.drawn)
            ]
        )
        drawn = EventHistoryData(
            data.x[rows],
            ids,
            data.c[rows],
            data.n[rows],
            None if data.e is None else data.e[rows],
            tl=data.tl[rows],
            tr=data.tr[rows],
            unit=getattr(data, "unit", None),
        )
        if getattr(data, "Z", None) is not None:
            # (each row's covariates go with it)
            drawn.Z = np.asarray(data.Z)[rows]
            drawn.covariate_names = data.covariate_names
        if not clustered:
            return refit(drawn)
        copy = np.concatenate(
            [np.full(rows_of[k].size, j) for j, k in enumerate(resample.drawn)]
        )
        return refit(drawn, dict(zip(ids.tolist(), copy.tolist())))

    return Resampling(np.ones(codes.size, dtype=int), refit_drawn, units=codes)


def bootstrap_cb(
    model: Any,
    g: Callable[[Any], npt.NDArray],
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    bca: bool,
    refit: Callable[[Any], Any] | None = None,
    instead: str = "method='lr'",
) -> npt.NDArray:
    """The percentile (or, with ``bca``, BCa) bootstrap bound(s) on
    ``g(model)``, a flat array of values, from the refits to the
    resampled systems (two-sided bounds on a last axis of 2). ``refit``
    refits the model to resampled data; by default its fitter's ``fit``,
    by maximum likelihood (the fitters' default), as the model was
    fitted."""
    if refit is None:
        refit = model.dist.fit
    return interval(
        resampling(model, refit),
        g,
        model,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        bca,
        instead,
    )


def _failure_truncated(
    rng: np.random.Generator, start: float, ceiling: float, n: int
) -> npt.NDArray:
    """The cumulative intensities of the first ``n`` failures after
    ``start`` of a Poisson process, given that ``n`` come (a
    failure-truncated window stops at its ``n``-th failure, so it is
    observed only when one comes).

    With an infinite ``ceiling`` (the expected failures over all time)
    every failure comes, and the cumulative intensities are ``start``
    plus a unit-rate process's arrivals (Rigdon & Basu 2000, section
    2.3). With a finite one the failures still to come number
    ``K ~ Poisson(ceiling - start)``, at ``K`` independent points uniform
    on ``(start, ceiling)`` (Cox & Lewis 1966, section 2.3); given
    ``K >= n``, ``K`` is drawn by inversion from that truncated Poisson
    law and the first ``n`` points are kept, drawn without the other
    ``K - n``: the first ``n`` of ``K`` uniform order statistics are
    ``S_j / (S_n + R)``, ``S`` the running sums of ``n`` unit
    exponentials and ``R`` Gamma(``K + 1 - n``) (Devroye 1986, section
    V.2). So no draw is left out because the model's faults run out
    first."""
    from scipy.stats import poisson

    if not np.isfinite(ceiling):
        return start + np.cumsum(rng.exponential(size=n))
    mass = ceiling - start
    reach = float(poisson.sf(n - 1, mass)) if mass > 0 else 0.0
    if not reach > 0:
        raise ValueError(
            f"under the fitted model a failure-truncated window cannot "
            f"reach its {n} failures (it expects {mass:.3g} more in all)"
        )
    # P(K > k | K >= n) = sf(k) / reach: the least k with sf(k) <= u reach
    u = 1.0 - rng.uniform()
    count = max(int(poisson.isf(u * reach, mass)), n)
    sums = np.cumsum(rng.exponential(size=n))
    rest = rng.gamma(count + 1 - n)
    return start + mass * sums / (sums[-1] + rest)


def simulation(
    model: Any,
    refit: Callable[[Any], Any] | None = None,
    cif_of: Callable[[Any], Callable] | None = None,
    inv_of: Callable[[Any], Callable] | None = None,
    Z_of: Callable[[Any], Any] | None = None,
) -> Simulation:
    """The parametric bootstrap of the fit (the module docstring): each
    draw the fit's data simulated again from its intensity, window by
    window (``EventHistoryData``), and the model refitted to it by
    ``refit`` (by default its fitter's ``fit``, as the case bootstrap
    refits). Refused, saying why, for data the simulation cannot
    reproduce (interval- or left-censored rows, right truncation).

    By default every item has the model's cumulative intensity; a
    regression gives each item's own, ``cif_of(item)`` and its inverse
    ``inv_of(item)`` (functions of time and of cumulative intensity), and
    its covariate row ``Z_of(item)``, carried on the simulated data."""
    from surpyval.recurrent import diagnostics
    from surpyval.utils.event_history_data import EventHistoryData
    from surpyval.utils.model_data import event_data

    data = event_data(model)
    diagnostics.validate_diagnostic_data(data, "The parametric bootstrap")
    windows = diagnostics._per_item_windows(data)
    if cif_of is None or inv_of is None:
        params = np.asarray(model.params, dtype=float)
        dist = model.dist

        def cif_of(item: Any) -> Callable:
            return lambda t: dist.cif(t, *params)

        def inv_of(item: Any) -> Callable:
            return lambda u: dist.inv_cif(u, *params)

        refit = dist.fit if refit is None else refit
    assert refit is not None
    items = [w[0] for w in windows]
    cifs = {item: cif_of(item) for item in items}
    invs = {item: inv_of(item) for item in items}
    # The expected number of failures over all time: finite for a model
    # with a finite number of faults (Goel-Okumoto and the others).
    with np.errstate(all="ignore"):
        ceilings = {
            item: float(np.ravel(cifs[item](np.inf))[0]) for item in items
        }

    def simulate(rng: np.random.Generator) -> Any:
        x, i, c, tl, Z = [], [], [], [], []
        for k, (item, events, entry, close, timed) in enumerate(windows):
            cif, ceiling = cifs[item], ceilings[item]
            start = float(np.ravel(cif(entry))[0])
            if timed:
                span = float(np.ravel(cif(close))[0]) - start
                count = rng.poisson(span) if span > 0 else 0
                at = start + span * rng.uniform(size=count)
            else:
                at = _failure_truncated(rng, start, ceiling, events.size)
            times = np.sort(np.asarray(invs[item](at), float).reshape(-1))
            times = np.atleast_1d(times)
            if not np.all(np.isfinite(times)):
                raise ValueError(
                    "the fitted model's inverse cumulative intensity is not "
                    "finite at a simulated failure"
                )
            x.extend(times.tolist())
            c.extend([0] * times.size)
            if timed:
                x.append(close)
                c.append(1)
            n_rows = times.size + int(timed)
            i.extend([k] * n_rows)
            tl.extend([entry] * n_rows)
            if Z_of is not None:
                Z.extend([Z_of(item)] * n_rows)
        out = EventHistoryData(
            np.asarray(x, dtype=float),
            np.asarray(i),
            np.asarray(c),
            np.ones(len(x), dtype=int),
            tl=np.asarray(tl, dtype=float),
            unit=getattr(data, "unit", None),
        )
        if Z_of is not None:
            out.Z = np.asarray(Z, dtype=float)
        return out

    return Simulation(simulate, refit)


def parametric_cb(
    model: Any,
    g: Callable[[Any], npt.NDArray],
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    refit: Callable[[Any], Any] | None = None,
    instead: str = "method='lr'",
) -> npt.NDArray:
    """The parametric bootstrap's percentile bound(s) on ``g(model)``, a
    flat array of values, from the refits to data simulated from the fit
    (:func:`simulation`; two-sided bounds on a last axis of 2)."""
    return interval(
        simulation(model, refit),
        g,
        model,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        False,
        instead,
    )


def interval(
    rs: Resampling | Simulation,
    g: Callable[[Any], npt.NDArray],
    model: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    bca: bool,
    instead: str = "method='lr'",
    why: str | None = None,
    names: Any = None,
) -> npt.NDArray:
    """The percentile (or BCa) bootstrap bound(s) on ``g`` of the fit
    ``model``, from the refits of ``rs`` (a :class:`Simulation`, the
    parametric bootstrap, has the percentile interval only: BCa's
    acceleration is the case jackknife's). A value a refit does not
    determine (``nan`` in its ``g``: a coefficient absent from its
    resample) is read from the refits that do, value by value, and the
    count said in one warning; past half of them, its bound is refused
    (the engine's rule, :func:`surpyval._bootstrap.past_half`). BCa's
    acceleration is read value by value from the leave-one-out refits
    that determine it. ``instead`` is the bound a refused one names,
    ``why`` what leaves a value undetermined where the caller knows it
    (a run-off), and ``names`` the values' names for the refusal."""
    if bca and isinstance(rs, Simulation):
        raise ValueError(
            "The BCa interval reads the case bootstrap's jackknife, and the "
            "parametric bootstrap has none: use its percentile interval."
        )
    estimate = np.asarray(g(model), dtype=float).reshape(-1)
    fits = bootstrap_draws(rs, g, n_boot, random_state)
    fits.warn()
    draws = fits.values.reshape(len(fits.fits), -1)
    missing = np.isnan(draws)
    if not bca:
        _warn_undetermined(missing, None, why, instead)
        return percentile_interval(
            draws,
            alpha_ci,
            bound,
            estimate,
            nan_skip=bool(missing.any()),
            instead=instead,
            names=names,
        )

    def or_nan(fit: Any) -> Any:
        try:
            return g(fit)
        except ValueError:
            # (a leave-one-out refit left out, as a refit that fails is)
            return np.full(estimate.shape, np.nan)

    assert isinstance(rs, Resampling)  # (a Simulation is refused above)
    jack, weights = jackknife_draws(rs, or_nan)
    jack = jack.reshape(len(jack), -1)
    _warn_undetermined(missing, np.isnan(jack), None, instead)
    refused = past_half(missing.sum(axis=0), missing.shape[0])
    refused &= ~np.isnan(estimate)
    out = []
    for j in range(estimate.size):
        if refused[j]:
            out.append(np.full(2 if bound == "two-sided" else (), np.nan))
            continue
        d, jk = ~missing[:, j], ~np.isnan(jack[:, j])
        a = jackknife_acceleration(jack[jk, j : j + 1], weights[jk])
        out.append(
            bca_interval(draws[d, j], estimate[j], a[0], alpha_ci, bound)
        )
    return refuse_past_half(
        draws,
        np.array(out, dtype=float),
        bound,
        instead,
        estimate,
    )


def _warn_undetermined(
    missing: npt.NDArray,
    jack_missing: npt.NDArray | None,
    why: str | None = None,
    instead: str = "method='lr'",
) -> None:
    """One warning counting the refits (and leave-one-out refits) that do
    not determine a value of the bound."""
    k = int(missing.sum(axis=0).max()) if missing.size else 0
    m = (
        0
        if jack_missing is None or not jack_missing.size
        else int(jack_missing.sum(axis=0).max())
    )
    if not (k or m):
        return
    parts = []
    if k:
        parts.append(f"{k} of the {missing.shape[0]} bootstrap refits")
    if m and jack_missing is not None:
        parts.append(
            f"{m} of the {jack_missing.shape[0]} leave-one-out refits "
            "(BCa's acceleration)"
        )
    warnings.warn(
        f"{' and '.join(parts)} leave a value of the bound undetermined "
        "(counted at the value most often left so): "
        + (
            why
            if why is not None
            else "a coefficient absent from their resample (no system in "
            "it has a nonzero value of its covariate), or a parameter its "
            "fit leaves undetermined"
        )
        + ". Each "
        "value's bounds are from the refits that determine it, "
        "conditional on its being determined, and refused where more "
        f"than half do not; use {instead}, which needs no refits.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def causes_refusal(data: Any) -> Any:
    """Why a model of several causes has no parametric bootstrap of
    ``data`` (its marked recurrent data), with what to use; ``None``
    where it has. Each cause is simulated on its own over each item's
    window, which repeats a window closed at a time; an item observed to
    its last failure stopped at a failure of any cause, a design the
    causes' separate simulations do not repeat."""
    if data is None:
        return None
    item = np.asarray(data.i)
    c = np.asarray(data.c)
    # (an item with a c = 1 row was watched to that time, even one at the
    # time of its last failure)
    ended = [bool(np.any(c[item == k] == 1)) for k in np.unique(item)]
    if all(ended):
        return None
    return (
        "it simulates each cause on its own over each item's window, and "
        f"{len(ended) - sum(ended)} of the {len(ended)} items were observed "
        "to their last failure (no c=1 row): such an item stopped at a "
        "failure of any cause, which the causes' separate simulations do "
        "not repeat. Give each item its end of observation (a c=1 row)",
        "method='wald' or method='lr'",
    )
