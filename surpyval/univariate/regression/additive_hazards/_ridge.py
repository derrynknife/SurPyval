"""The ridge along which an additive hazards likelihood is unbounded.

With a baseline that has a shape or a scale (Weibull, LogNormal, Normal,
Gumbel, Logistic, Gamma), the additive hazards likelihood can be made as
large as one likes by concentrating the baseline at the largest exact
failure, ``x*``, with the coefficients refitted. Before ``x*`` the
baseline's hazard and cumulative hazard fall to 0, so the units there see
only the additive term (the coefficients times ``Z``); at ``x*`` the
baseline's hazard grows without bound while its cumulative hazard stays
bounded. The log-likelihood grows as ``log h0(x*)`` (by about
``log beta`` for a Weibull shape ``beta``) wherever that limit has a
finite likelihood: the additive term positive at every earlier failure,
and no unit observed alive, or in an interval, beyond ``x*``. The fit is
then a local maximum, as an offset model's is at its first failure
(Smith 1985). The Exponential has no shape or scale to concentrate, and
no such ridge.

A fit warns where there is a ridge
(``AdditiveHazardsFitter._warn_if_on_ridge``), and the likelihood-ratio
bounds take a function past ``x*``, and the side of the parameter that
concentrates, out to their edges along it
(``surpyval.univariate.regression._likelihood_ratio``).

The ridge is followed along one path per family (``RIDGE_PATHS``): the
baseline's spread relative to ``x*`` falls as ``eps = 10 ** -k``, half
a decade at a time and then in longer strides out to the family's last
decade (``1e-100``, where every double other than ``x*`` is at the
limit; ``1e-14`` for the Gamma, whose mean ``alpha / beta`` is not
exactly ``x*`` in doubles, so its spread must stay well above the
doubles' resolution there). At each point the coefficients are refitted
by Newton's method on the likelihood with the baseline held (convex in
the coefficients for exact, right- and left-censored data), from the
point before. Each point is a point of the parameter space, and its
deviance from the fit is computed as any other, so a point at or below a
likelihood-ratio region's critical value is in that region.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd import grad, hessian

#: The decades of the baseline's relative spread the ridge is followed
#: through (up to its family's last, ``RidgePath.last``): every half
#: decade to 1e-20, then out to 1e-100.
RIDGE_DECADES = (
    *[k / 2.0 for k in range(1, 41)],
    25.0,
    30.0,
    40.0,
    50.0,
    75.0,
    100.0,
)
#: The decades a fit checks: its last, reached from the fit's own
#: coefficients, or through these where those are outside the limit's
#: support (the hazard ``beta'Z`` not positive at an earlier failure).
FIT_DECADES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


@dataclass(frozen=True)
class RidgePath:
    """A family's path along the ridge: ``make(x_star, scale, eps)``,
    the baseline's parameters at the relative spread ``eps`` about
    ``x_star`` (``scale`` the data's spread, the unit of a baseline on
    the whole line), and ``spread(value, idx, x_star, scale)``, the
    spread at which parameter ``idx`` has ``value`` on the path; the
    sides of the parameters that run to an edge of their space along it
    (``{position: direction}``); the last decade followed; the path in
    words; and the parameter whose holding removes the ridge."""

    make: Callable[[float, float, float], tuple[float, float]]
    spread: Callable[[float, int, float, float], float]
    edges: dict[int, float]
    last: float
    words: str
    shape: str


def _weibull(x_star: float, scale: float, eps: float) -> tuple:
    return x_star, 1.0 / eps


def _weibull_spread(
    value: float, idx: int, x_star: float, scale: float
) -> float:
    return 1.0 / value


def _lognormal(x_star: float, scale: float, eps: float) -> tuple:
    return float(np.log(x_star)), eps


def _lognormal_spread(
    value: float, idx: int, x_star: float, scale: float
) -> float:
    return value


def _location(x_star: float, scale: float, eps: float) -> tuple:
    return x_star, eps * scale


def _location_spread(
    value: float, idx: int, x_star: float, scale: float
) -> float:
    return value / scale


def _gamma(x_star: float, scale: float, eps: float) -> tuple:
    shape = eps**-2.0
    return shape, shape / x_star


def _gamma_spread(
    value: float, idx: int, x_star: float, scale: float
) -> float:
    shape = value if idx == 0 else value * x_star
    return shape**-0.5


_ON_THE_LINE = "mu at x* and sigma falling to 0"

#: The paths, by the baseline's name.
RIDGE_PATHS = {
    "Weibull": RidgePath(
        _weibull,
        _weibull_spread,
        {1: 1.0},
        100.0,
        "alpha at x* and beta growing",
        "beta",
    ),
    "LogNormal": RidgePath(
        _lognormal,
        _lognormal_spread,
        {1: -1.0},
        100.0,
        "mu at log(x*) and sigma falling to 0",
        "sigma",
    ),
    "Normal": RidgePath(
        _location, _location_spread, {1: -1.0}, 100.0, _ON_THE_LINE, "sigma"
    ),
    "Gumbel": RidgePath(
        _location, _location_spread, {1: -1.0}, 100.0, _ON_THE_LINE, "sigma"
    ),
    "Logistic": RidgePath(
        _location, _location_spread, {1: -1.0}, 100.0, _ON_THE_LINE, "sigma"
    ),
    "Gamma": RidgePath(
        _gamma,
        _gamma_spread,
        {0: 1.0, 1: 1.0},
        14.0,
        "the shape alpha growing, the mean alpha / beta at x*",
        "alpha",
    ),
}


def _newton(
    f: Callable[[Any], Any], c0: npt.NDArray, max_iter: int = 100
) -> tuple[npt.NDArray, float]:
    """The minimum of the smooth, convex ``f`` from ``c0``, by Newton's
    method with a backtracking line search kept where ``f`` is finite;
    ``(c0, nan)`` where ``f(c0)`` is not finite."""
    g_of, h_of = grad(f), hessian(f)
    c = np.asarray(c0, dtype=float)
    with np.errstate(all="ignore"):
        fc = float(f(c))
        if not np.isfinite(fc):
            return c, np.nan
        for _ in range(max_iter):
            g = np.asarray(g_of(c), dtype=float)
            H = np.asarray(h_of(c), dtype=float).reshape(c.size, c.size)
            if not np.all(np.isfinite(g)):
                break
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                step = g
            if not (np.all(np.isfinite(step)) and g @ step > 0):
                step = g
            slope = float(g @ step)
            t = 1.0
            while t > 1e-12:
                trial = c - t * step
                ft = float(f(trial))
                if np.isfinite(ft) and ft <= fc - 1e-4 * t * slope:
                    break
                t /= 2.0
            else:
                break
            done = fc - ft <= 1e-13 * max(1.0, abs(fc))
            c, fc = trial, ft
            if done:
                break
    return c, fc


def _data_spread(data: Any) -> float:
    """The standard deviation of the data's finite times, 1 where they
    have none: the unit of the spread of a baseline on the whole line."""
    x = np.asarray(data.x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    spread = float(np.std(x)) if x.size > 1 else 0.0
    return spread if spread > 0 else 1.0


@dataclass
class Ridge:
    """The ridge of an additive hazards likelihood fitted at
    ``theta_hat``: the largest exact failure ``x_star``, the family's
    path (``RidgePath``), and the points followed along it, each
    ``(eps, theta, deviance)``, the deviance from the fit (``nan``
    where the likelihood there is not finite)."""

    fitter: Any
    data: Any
    theta_hat: npt.NDArray
    held: set[int]
    x_star: float
    path: RidgePath
    nll_hat: float
    scale: float
    points: list[tuple[float, npt.NDArray, float]] = field(
        default_factory=list
    )

    @property
    def family(self) -> str:
        return str(self.fitter.dist.name)

    @property
    def free(self) -> list[int]:
        """The positions of the coefficients refitted along the ridge."""
        k = int(self.fitter.k_dist)
        return [j for j in range(k, self.theta_hat.size) if j not in self.held]

    @property
    def far_deviance(self) -> float:
        """The deviance at the last point followed."""
        return float(self.points[-1][2]) if self.points else np.nan

    def refit(
        self, baseline: Any, start: npt.NDArray | None = None
    ) -> tuple[npt.NDArray, float]:
        """The parameters with the baseline's held at ``baseline`` and
        the free coefficients refitted (from ``start``, else the fit's),
        and their deviance from the fit (``nan`` where the likelihood is
        not finite from that start)."""
        k = int(self.fitter.k_dist)
        free = self.free
        theta = self.theta_hat.copy()
        theta[:k] = baseline
        if start is not None:
            theta[free] = np.asarray(start, dtype=float)[free]

        def at(cv: Any) -> Any:
            # The baseline as plain numbers: only the coefficients are
            # traced (through a Gamma's shape, a derivative took 0.4 s)
            parts: list[Any] = [float(v) for v in theta]
            for pos, j in enumerate(free):
                parts[j] = cv[pos]
            return self.fitter.neg_ll(self.data, *parts)

        if free:
            c, nll = _newton(at, theta[free])
            theta[free] = c
        else:
            with np.errstate(all="ignore"):
                nll = float(at(theta[free]))
        return theta, 2.0 * (nll - self.nll_hat)

    def follow(self, decades: tuple[float, ...]) -> None:
        """Follow the ridge through the spreads ``10 ** -k`` for ``k`` in
        ``decades`` (up to the path's last decade, which is always
        followed), each point's coefficients from the last point's whose
        likelihood was finite."""
        last = self.path.last
        start = None
        self.points = []
        for decade in [*(d for d in decades if d < last), last]:
            eps = 10.0**-decade
            theta, dev = self.point(eps, start)
            if np.isfinite(dev):
                start = theta
            self.points.append((eps, theta, dev))

    def point(
        self, eps: float, start: npt.NDArray | None = None
    ) -> tuple[npt.NDArray, float]:
        """The point of the ridge at the relative spread ``eps`` and its
        deviance (``refit``)."""
        base = self.path.make(self.x_star, self.scale, eps)
        return self.refit(base, start)

    def nearest_start(self, eps: float) -> npt.NDArray | None:
        """The parameters of the followed point nearest ``eps`` (in its
        log) with a finite deviance, to start a refit from."""
        found = [(e, t) for e, t, d in self.points if np.isfinite(d)]
        if not found:
            return None
        logs = np.array([np.log(e) for e, _ in found])
        return found[int(np.argmin(np.abs(logs - np.log(eps))))][1]

    def describe(self) -> str:
        """The ridge in words, for the warnings."""
        return (
            "the additive hazards likelihood is unbounded as the "
            f"{self.family} baseline concentrates at the last failure, "
            f"x* = {self.x_star:.6g} ({self.path.words}, the coefficients "
            "refitted)"
        )

    def remedy(self) -> str:
        """What a user can do, for the warnings."""
        return (
            f"fixing the baseline's {self.path.shape} "
            f"(fixed={{'{self.path.shape}': value}}) removes the ridge, "
            f"as does a proportional hazards model ({self.family}PH)"
        )


def find_ridge(
    fitter: Any,
    data: Any,
    params: npt.ArrayLike,
    held: set[int],
    decades: tuple[float, ...] = RIDGE_DECADES,
) -> Ridge | None:
    """The ridge of ``fitter``'s additive hazards likelihood on
    ``data``, from the fit at ``params`` (the parameters at the
    positions ``held`` held fixed or aliased), followed through the
    relative spreads ``10 ** -k`` for ``k`` in ``decades`` and the
    family's last decade; ``None`` where there is none: a baseline
    without a path (``RIDGE_PATHS``: the Exponential, or one built with
    ``AH`` on another family), a baseline parameter held, no exact
    failure, or a last point whose likelihood is not finite or not above
    the fit's."""
    path = RIDGE_PATHS.get(getattr(fitter.dist, "name", ""))
    k = int(fitter.k_dist)
    if path is None or any(i in held for i in range(k)):
        return None
    x_o = np.asarray(getattr(data, "x_o", []), dtype=float).ravel()
    x_o = x_o[np.isfinite(x_o)]
    if not x_o.size:
        return None
    x_star = float(x_o.max())
    if path.make is not _location and not x_star > 0:
        return None
    theta_hat = np.asarray(params, dtype=float)
    with np.errstate(all="ignore"):
        nll_hat = float(fitter.neg_ll(data, *theta_hat))
    if not np.isfinite(nll_hat):
        return None
    ridge = Ridge(
        fitter,
        data,
        theta_hat,
        set(held),
        x_star,
        path,
        nll_hat,
        _data_spread(data),
    )
    ridge.follow(decades)
    if not ridge.far_deviance < 0:
        return None
    return ridge


def fit_ridge(
    fitter: Any, data: Any, params: npt.ArrayLike, held: set[int]
) -> Ridge | None:
    """``find_ridge`` as a fit checks it: the family's last decade alone
    from the fit's coefficients, and only where those are outside the
    limit's support, through ``FIT_DECADES`` first."""
    found = find_ridge(fitter, data, params, held, ())
    if found is not None or not _start_outside(fitter, data, params, held):
        return found
    return find_ridge(fitter, data, params, held, FIT_DECADES)


def _start_outside(
    fitter: Any, data: Any, params: npt.ArrayLike, held: set[int]
) -> bool:
    """Whether the fit's coefficients give the ridge's last point no
    finite likelihood (so that its refit could not start there)."""
    path = RIDGE_PATHS.get(getattr(fitter.dist, "name", ""))
    x_o = np.asarray(getattr(data, "x_o", []), dtype=float).ravel()
    x_o = x_o[np.isfinite(x_o)]
    if path is None or not x_o.size:
        return False
    k = int(fitter.k_dist)
    theta = np.asarray(params, dtype=float).copy()
    theta[:k] = path.make(float(x_o.max()), _data_spread(data), 10**-path.last)
    with np.errstate(all="ignore"):
        return not np.isfinite(float(fitter.neg_ll(data, *theta)))
