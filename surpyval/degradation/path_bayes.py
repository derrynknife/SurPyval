"""The Bayesian fit of a fleet of degradation paths
(``DegradationAnalysis.fit_bayes``).

Every unit's readings follow a path with two parameters that is linear in
them (``linear``, ``logarithmic``, ``lloyd-lipow``), the parameters vary
from unit to unit as a bivariate normal, and the readings scatter about the
path:

    y = a_i + b_i g(t) + e,   (a_i, b_i) ~ N((a, b), Sigma),
                              e ~ N(0, sd_noise^2).

The posterior is of the fleet's seven parameters, and the predictions (a new
unit's life, and the remaining life of one with readings of its own)
average over it. ``DegradationAnalysis.fit``'s ``predict_rul`` takes the
fleet's estimates as if they were known, so with few units its interval
leaves out most of what is not known.

The default priors, and when they give a posterior
--------------------------------------------------
Flat on ``a`` and ``b``; flat on the standard deviations ``sd_a`` and
``sd_b`` themselves, from 0; uniform on ``corr_a_b``; flat on ``log
sd_noise``. The posterior is then proper with **three units or more read at
two or more different times, and at least one reading more than the lines
through them take up**:

- With ``a`` and ``b`` integrated out the likelihood of ``J`` such units is,
  as ``Sigma`` grows, at most a constant times ``|Sigma + V|^(-(J - 1) /
  2)``, ``V`` the least error with which a unit's readings give its line.
- One standard deviation ``s`` growing alone: ``s^-(J - 1)``, which has a
  finite integral for ``J >= 3``. Both growing, away from a correlation of
  1: the product of two such.
- Both growing with the correlation nearing ``+-1``, so that the spread
  across the line they leave stays finite: that needs ``1 - corr^2`` of the
  order of ``s^-2``, and the density over the ratio of the two and ``s`` is
  ``s * s^-2 * s^-(J - 1)``, finite for ``J >= 2``.
- The spreads near 0: the likelihood is finite there, and so is the prior's
  mass (flat on ``log sd_a`` it would not be, whatever the readings).
- ``sd_noise`` near 0: with a sum of squares left over the lines, the
  likelihood vanishes faster than any power; with none it does not, and
  the mass near 0 is infinite. ``sd_noise`` growing: a power of it.

Two units, or readings without one to spare, therefore need a proper prior
on the parameters concerned, and are refused without.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.stats import chi2

from surpyval.bayes.posterior import Posterior
from surpyval.bayes.prior import (
    BoundPriors,
    DistributionPrior,
    FitPowerPrior,
    Fixed,
    Flat,
    FlatSpread,
    MultivariateNormal,
    NormalOnScale,
    PriorSpec,
    uniform,
)
from surpyval.bayes.result import (
    BayesianResult,
    fit_target,
    interval_levels,
)
from surpyval.bayes.target import (
    Target,
    register_adapter,
    register_target,
)
from surpyval.bayes.transforms import Transform
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    warn_outside_unit_interval,
)
from surpyval.utils.ways_out import names_its_missing_bounds

from ._fleet_posterior import (
    WIDEST_SD,
    WIDEST_U,
    Conditional,
    Fleet,
    Lattice,
    NotSettled,
    PassageLaws,
    Spread,
    Unit,
    averaged_quantile,
    reduce_unit,
    unit_given,
)
from ._measurements import validate_xy
from .path_models import get_path_model, path_model_key
from .population import reml_estimate_woodbury
from .rul import RULPrediction

#: The paths taken, by class name: linear in two parameters, with a
#: failure time whose distribution is known.
_PATHS = {
    "LinearPath_": "Linear",
    "LogarithmicPath_": "Logarithmic",
    "LloydLipowPath_": "LloydLipow",
}
#: Fewer points of the posterior than this left counting, once a unit's own
#: readings have weighted them, and it is computed again with the unit.
_ENOUGH = 2000
_ON = ("sf", "ff")


def _path(path: Any) -> tuple[Any, str]:
    """The path model, and its name for the crossing law; refused where
    there is no Bayesian fit."""
    if isinstance(path, str) and path.lower() == "best":
        raise ValueError(
            "path='best' chooses a path by its fit, which a posterior would "
            "not know was chosen: name the path ('linear', 'logarithmic' or "
            "'lloyd-lipow')."
        )
    model = get_path_model(path)
    name = _PATHS.get(type(model).__name__)
    if name is not None:
        return model, name
    k = len(model.parameter_names)
    if model.linear_in_parameters:
        why = (
            f"it has {k} parameters, so the spread between units has "
            f"{k * (k + 1) // 2}, more than the lattice that computes the "
            "posterior exactly can take"
        )
    else:
        why = (
            "it is not linear in its parameters, so a unit's likelihood has "
            "no closed form"
        )
    raise ValueError(
        f"DegradationAnalysis.fit_bayes does not take the {model.name} path: "
        f"{why}. Use path='linear', 'logarithmic' or 'lloyd-lipow' where one "
        "describes the readings (or a transformation of them), or "
        "DegradationAnalysis.fit, whose predict_rul takes the fleet's "
        "estimates as known."
    )


class DegradationPopulation:
    """
    A fleet of degradation paths at given parameters: what
    ``DegradationAnalysis.fit_bayes`` has a posterior over.
    ``draw_models`` gives one for each draw, ``function_cri`` passes one to
    its function, and ``mle`` is the one at the maximum-likelihood
    estimates.

    Attributes
    ----------
    params : numpy.ndarray
        ``a``, ``b``, ``sd_a``, ``sd_b``, ``corr_a_b``, ``sd_noise``.
    path_param_mean, path_param_cov : numpy.ndarray
        The mean and the covariance of the units' path parameters.
    measurement_var : float
        The variance of the readings about a unit's path.

    Examples
    --------
    >>> from surpyval.degradation.path_bayes import DegradationPopulation
    >>> fleet = DegradationPopulation(
    ...     "linear", [10.0, 0.3, 3.0, 0.05, 0.0, 3.0], threshold=450)
    >>> fleet.ff([1200, 1500]).round(4)
    array([0.0915, 0.553 ])
    """

    def __init__(
        self,
        path: Any,
        params: npt.ArrayLike,
        threshold: float,
        side: float = 1.0,
        maximum: str = "unknown",
    ) -> None:
        self.path_model, self._name = _path(path)
        self.params = np.asarray(params, dtype=float)
        if self.params.shape != (6,):
            raise ValueError(
                "params are a, b, sd_a, sd_b, corr_a_b and sd_noise: six "
                f"numbers; got {self.params.size}."
            )
        self.threshold = float(threshold)
        self.side = float(side)
        self.maximum = maximum
        a, b, sd_a, sd_b, corr, sd_noise = self.params
        self.path_param_mean = np.array([a, b])
        self.path_param_cov = np.array(
            [
                [sd_a**2, corr * sd_a * sd_b],
                [corr * sd_a * sd_b, sd_b**2],
            ]
        )
        self.measurement_var = float(sd_noise**2)
        self._laws = PassageLaws(
            self._name,
            self.path_param_mean[:, None],
            np.array([[sd_a**2], [corr * sd_a * sd_b], [sd_b**2]]),
            self.threshold,
            self.side,
        )

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``."""
        a, b = self.path_model.parameter_names
        return [a, b, f"sd_{a}", f"sd_{b}", f"corr_{a}_{b}", "sd_noise"]

    @property
    def prob_never_fails(self) -> float:
        """The share of units whose path never reaches the threshold."""
        return float(self._laws.nevers[0])

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        """The share of units failed by ``x``."""
        return self._laws.ff(np.asarray(x, dtype=float))[0]

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """The share of units still working at ``x``."""
        return 1.0 - self._laws.ff(np.asarray(x, dtype=float))[0]

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """The time by which a share ``p`` of units has failed; ``inf`` in
        the share that never does."""
        return _quantiles(self._laws, np.ones(1), p)

    def __repr__(self) -> str:
        said = ", ".join(
            f"{n}={v:.4g}" for n, v in zip(self.parameter_names, self.params)
        )
        return (
            f"DegradationPopulation({self._name} path, {said}, "
            f"threshold={self.threshold:.6g})"
        )


def _quantiles(
    laws: PassageLaws, weights: npt.NDArray, p: npt.ArrayLike
) -> npt.NDArray:
    p = np.asarray(p, dtype=float)
    missing = np.isnan(p) | warn_outside_unit_interval(p)
    return averaged_quantile(laws, weights, np.where(missing, np.nan, p))


# ---------------------------------------------------------------------------
# The target
# ---------------------------------------------------------------------------
@register_target
class PathTarget(Target):
    """A fleet's readings, and their likelihood in ``a``, ``b``, ``sd_a``,
    ``sd_b``, ``corr_a_b`` and ``sd_noise`` (named after the path's own
    parameters), as the Bayesian layer reads it.

    Parameters
    ----------
    path : str or PathModel
    x, y, i : array_like
        The readings, as ``DegradationAnalysis.fit`` takes them.
    threshold : float
    """

    tag = "DegradationPaths"
    unit_name = "unit"
    default_method = "grid"
    grid_any = True

    def __init__(
        self, path: Any, x: Any, y: Any, i: Any, threshold: float
    ) -> None:
        self.path_model, self.path_name = _path(path)
        self.dist = self
        self.name = f"{self.path_name} degradation paths"
        self.family = f"{self.path_name} degradation paths"
        self.x, self.y, self.i = validate_xy(x, y, i)
        self.threshold = float(threshold)
        self.data = (self.x, self.y, self.i)
        self.unit_labels = np.unique(self.i)
        self.times = [self.x[self.i == u] for u in self.unit_labels]
        self.readings = [self.y[self.i == u] for u in self.unit_labels]
        self.units = [
            self.reduced(t, v) for t, v in zip(self.times, self.readings)
        ]
        a, b = self.path_model.parameter_names
        self.names = [a, b, f"sd_{a}", f"sd_{b}", f"corr_{a}_{b}", "sd_noise"]
        self.bounds = [
            (None, None),
            (None, None),
            (0, None),
            (0, None),
            (-1, 1),
            (0, None),
        ]
        self.fixed = {}
        self._lines()
        self.mle = self._maximum_likelihood()

    def design(self, t: npt.NDArray) -> npt.NDArray:
        """The design of readings at the times ``t``."""
        with np.errstate(all="ignore"):
            X = np.asarray(self.path_model.jacobian(t, 0.0, 0.0), dtype=float)
        if not np.all(np.isfinite(X)):
            raise ValueError(
                f"The {self.path_name} path has no value at "
                f"x = {np.asarray(t)[~np.isfinite(X).all(axis=1)][0]:g}: "
                "its times must be above 0."
            )
        return X

    def reduced(self, t: npt.NDArray, y: npt.NDArray) -> Unit:
        """What a unit's readings say."""
        return reduce_unit(self.design(t), y)

    def _lines(self) -> None:
        """The least-squares lines of the units that have one, the side of
        the threshold that is failure and the readings to spare."""
        from .degradation_model import _failure_side

        whole = [k for k, t in enumerate(self.times) if np.unique(t).size > 1]
        self.whole = whole
        lines = np.array(
            [np.linalg.solve(self.units[k].R, self.units[k].z) for k in whole]
        ).reshape(-1, 2)
        self.lines = lines
        self.spare = sum(
            u.n - (2 if k in set(whole) else 1)
            for k, u in enumerate(self.units)
        )
        # (what is left of a unit read at one time: about its mean)
        self.rss = sum(
            (
                self.units[k].rss
                if k in set(whole)
                else float(np.sum((v - v.mean()) ** 2))
            )
            for k, v in enumerate(self.readings)
        )
        with np.errstate(all="ignore"):
            crossings = np.asarray(
                [
                    float(self.path_model.inv_path(self.threshold, *line))
                    for line in lines
                ]
            )
        crosses = np.isfinite(crossings) & (crossings > 0)
        self.side = _failure_side(
            self.path_model,
            lines[crosses],
            crossings[crosses],
            self.threshold,
            self.y,
        )

    @property
    def noisy(self) -> bool:
        """Whether the readings leave something over the lines."""
        floor = np.finfo(float).eps * float(np.mean(self.y**2)) * self.y.size
        return bool(self.spare > 0 and self.rss > floor)

    def _maximum_likelihood(self) -> Any:
        """The fleet at the maximum-likelihood estimates, or ``None``
        where there are none."""
        if len(self.whole) < 2 or not self.noisy:
            return None
        s2 = self.rss / self.spare
        design = [self.design(t) for t in self.times]
        try:
            mean, cov, s2, ok, _ = reml_estimate_woodbury(
                self.readings,
                design,
                np.cov(self.lines, rowvar=False),
                s2,
                design,
                reml=False,
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        sd = np.sqrt(np.diag(cov))
        corr = cov[0, 1] / (sd[0] * sd[1]) if np.all(sd > 0) else 0.0
        params = [*mean, *sd, float(np.clip(corr, -1, 1)), np.sqrt(s2)]
        return DegradationPopulation(
            self.path_model, params, self.threshold, self.side
        )

    # -- the likelihood ------------------------------------------------------
    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        """The log density of each unit's readings, at rows of
        parameters."""
        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        a, b, sd_a, sd_b, corr, sd_noise = theta.T
        with np.errstate(all="ignore"):
            spread = Spread(sd_a, sd_b, np.arctanh(corr), sd_noise)
            aa, ab, bb, det = spread.covariance()
            s2 = sd_noise**2
            out = np.empty((len(theta), len(self.units)))
            for k, u in enumerate(self.units):
                R = u.R
                z1 = u.z[0] - R[0, 0] * a - R[0, 1] * b
                z2 = u.z[1] - R[1, 1] * b
                G = R.T @ R
                r = R[0, 0] * R[1, 1]
                q1, q2 = R[1, 1] * z1 - R[0, 1] * z2, R[0, 0] * z2
                D = r * r * det + s2 * s2
                D = D + s2 * (aa * G[0, 0] + 2 * ab * G[0, 1] + bb * G[1, 1])
                quad = s2 * (z1**2 + z2**2)
                quad = quad + bb * q1**2 - 2 * ab * q1 * q2 + aa * q2**2
                out[:, k] = -0.5 * (
                    u.n * np.log(2 * np.pi)
                    + (u.n - 2) * np.log(s2)
                    + np.log(D)
                    + quad / D
                    + u.rss / s2
                )
        return np.where(np.isnan(out), -np.inf, out)

    def unit_counts(self) -> npt.NDArray:
        return np.ones(len(self.units))

    def log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        return self.unit_log_lik(theta).sum(axis=1)

    def neg_ll(self, theta: npt.NDArray) -> float:
        return -float(self.log_lik(theta)[0])

    def with_params(self, theta: npt.NDArray) -> DegradationPopulation:
        return DegradationPopulation(
            self.path_model, theta, self.threshold, self.side
        )

    # -- replicates ----------------------------------------------------------
    def simulate(self, theta: npt.NDArray, rng: Any) -> list:
        fleet = self.with_params(theta)
        root = np.linalg.cholesky(
            fleet.path_param_cov
            + np.diag(1e-20 + 1e-14 * np.diag(fleet.path_param_cov))
        )
        out = []
        for t in self.times:
            line = fleet.path_param_mean + root @ rng.standard_normal(2)
            noise = fleet.params[5] * rng.standard_normal(t.size)
            out.append(self.design(t) @ line + noise)
        return out

    def observed(self) -> list:
        return self.readings

    def statistics(self) -> dict:
        """The scatter of the units' own lines, and how far the furthest
        reading is from its unit's line beside the typical one."""

        def reduced(sample: list) -> list:
            return [self.reduced(self.times[k], sample[k]) for k in self.whole]

        def slopes(sample: list) -> float:
            return float(
                np.std(
                    [np.linalg.solve(u.R, u.z)[1] for u in reduced(sample)],
                    ddof=1,
                )
            )

        def furthest(sample: list) -> float:
            left = []
            for k in self.whole:
                X = self.design(self.times[k])
                line = finite_lstsq(X, sample[k], rcond=None)[0]
                left.append(sample[k] - X @ line)
            every = np.concatenate(left)
            return float(np.max(np.abs(every)) / np.sqrt(np.mean(every**2)))

        out = {}
        if len(self.whole) > 1:
            out["spread of the units' slopes"] = slopes
        if self.noisy and self.whole:
            out["furthest reading from its line"] = furthest
        return out

    # -- priors ---------------------------------------------------------------
    def default_priors(self, spec: Any, fixed: dict) -> dict:
        taken = set(spec.single) | set(fixed)
        taken |= {n for j in spec.joint for n in (j.names or [])}
        return {
            k: uniform(-1, 1) if k == self.names[4] else FlatSpread()
            for k in self.names[2:5]
            if k not in taken
        }

    def check(self, bound: Any) -> None:
        self.prior_on_mean(bound)
        for name in self.names[2:4]:
            if type(bound.spec.single.get(name)) is Flat:
                raise ValueError(
                    f"prior.flat() is flat on the log of {name}, which has "
                    "infinite mass next to 0 whatever the readings. Leave "
                    f"{name} out for a prior flat on {name} itself, or give "
                    "it a proper one."
                )

    def prior_on_mean(self, bound: Any) -> tuple[npt.NDArray, npt.NDArray]:
        """The normal prior on the fleet's mean, as ``(mean, precision)``
        (a precision of 0 is flat); refused where it is another, which the
        exact integral over the mean does not take."""
        mean, precision = np.zeros(2), np.zeros((2, 2))
        own = self.names[:2]
        for k, name in enumerate(own):
            p = bound.spec.single.get(name)
            if name in bound.fixed or isinstance(p, Fixed):
                raise ValueError(
                    f"{name} cannot be fixed: give it a narrow normal prior, "
                    "surpyval.Normal.from_params([value, spread])."
                )
            if p is None or isinstance(p, Flat):
                continue
            if isinstance(p, NormalOnScale):
                at, sd = p._resolved(bound.transforms[k])
            elif (
                isinstance(p, DistributionPrior)
                and p.model.dist.name == "Normal"
                and p._is_plain()
            ):
                at, sd = (float(v) for v in p.model.params)
            else:
                raise ValueError(
                    f"The prior on {name} must be normal (prior.around, "
                    "prior.between, surpyval.Normal.from_params) or left "
                    "out: the fleet's mean is integrated out in closed form, "
                    f"which {p.describe(bound.transforms[k])} does not "
                    "allow."
                )
            mean[k], precision[k, k] = at, 1.0 / sd**2
        for j in bound.spec.joint:
            if isinstance(j, FitPowerPrior):
                if (
                    not isinstance(j.target, PathTarget)
                    or j.target.path_name != self.path_name
                ):
                    raise ValueError(
                        "The earlier fit in the priors is of "
                        f"{j.target.family}, and this one is of "
                        f"{self.family}: they have to be of the same path."
                    )
                continue
            if not isinstance(j, MultivariateNormal):
                raise ValueError(
                    f"DegradationAnalysis.fit_bayes does not take {j.said}: "
                    "give a prior by parameter "
                    f"({', '.join(self.names)}), or prior.from_model of an "
                    "earlier fleet's fit_bayes."
                )
            covered = list(j.names or [])
            on_mean = [n for n in covered if n in own]
            if not on_mean:
                continue
            if len(on_mean) < len(covered):
                raise ValueError(
                    f"A joint normal prior on {', '.join(covered)} is not "
                    "taken: the fleet's mean is integrated out in closed "
                    "form, so its prior cannot depend on the spreads. Use "
                    "prior.from_model(earlier_fit) without param= or widen=, "
                    "which takes the earlier fleet's readings themselves, or "
                    f"give {' and '.join(on_mean)} a prior of their own."
                )
            rows = [own.index(n) for n in covered]
            mean[rows] = j.mean
            precision[np.ix_(rows, rows)] = np.linalg.inv(j.cov)
        return mean, precision

    def _earlier(self, bound: Any) -> list[tuple[PathTarget, float]]:
        """The earlier fleets whose readings are part of the prior."""
        return [
            (j.target, j.weight)
            for j in bound.spec.joint
            if isinstance(j, FitPowerPrior)
        ]

    def data_allow(self, name: str, value: float) -> bool | None:
        """Whether ``value`` is in the 99% likelihood region of ``name``:
        an estimate of a spread is often near 0 where the readings allow
        much larger ones."""
        if self.mle is None:
            return None
        best = np.array(self.mle.params, dtype=float)
        tiny = 1e-6 * np.maximum(self._scales_of_readings()[0], 1e-300)
        best[2:4] = np.maximum(best[2:4], tiny)
        best[4] = np.clip(best[4], -1 + 1e-9, 1 - 1e-9)
        own = [Transform.for_bounds(b) for b in self.bounds]
        at = self.names.index(name)
        rest = [k for k in range(6) if k != at]
        errors = np.array([*self._scales_of_readings()[0], 1, 1, 1, 1])
        start = np.array([float(own[k].to_phi(best[k])) for k in range(6)])

        def loss(z: npt.NDArray) -> float:
            theta = np.empty(6)
            theta[at] = value
            for k, v in zip(rest, z):
                theta[k] = own[k].to_theta(start[k] + v * errors[k])
            out = -float(self.log_lik(theta)[0])
            return out if np.isfinite(out) else 1e30

        with np.errstate(all="ignore"):
            found = minimize(loss, np.zeros(5), method="BFGS")
            found = minimize(loss, found.x, method="Nelder-Mead")
        drop = 2.0 * (float(self.log_lik(best)[0]) + float(found.fun))
        return bool(drop <= chi2.ppf(0.99, 1))

    def check_flat(self, bound: Any) -> None:
        fleets = [(self, 1.0), *self._earlier(bound)]
        lines = sum(w * len(t.whole) for t, w in fleets)
        loose = [k for k in self.names[2:4] if k in bound.improper_names]
        if loose and lines < 3:
            given = f"{lines:g}" if lines != 2 else "2"
            raise ValueError(
                f"With {given} unit(s) read at two or more different times "
                f"the readings alone do not limit {' or '.join(loose)}, the "
                "spread between units: with no prior there it takes 3. Give "
                f"{' and '.join(loose)} a proper prior "
                "(prior.between(low, high)), or an earlier fleet's fit "
                "(prior.from_model), or fit more units."
            )
        if "sd_noise" in bound.improper_names and not any(
            t.noisy for t, _ in fleets
        ):
            raise ValueError(
                "No unit has readings to spare over its own line (or every "
                "one is exactly on it), so nothing says how much the readings "
                "scatter: give sd_noise a proper prior "
                "(prior.between(low, high), the gauge's own error)."
            )
        if not self.fleet(bound).identified:
            raise ValueError(
                "The readings are all at one time, so they do not say how "
                f"fast the units degrade: give {self.names[1]} a normal "
                "prior, or read the units at another time."
            )

    # -- the posterior --------------------------------------------------------
    def fleet(self, bound: Any) -> Fleet:
        """The units (those of the earlier fleets in the prior too) with
        the prior on the mean."""
        units = list(self.units)
        for target, w in self._earlier(bound):
            units += [u._replace(weight=w * u.weight) for u in target.units]
        return Fleet(units, *self.prior_on_mean(bound))

    def _spread_priors(self, bound: Any) -> BoundPriors:
        """The priors without the mean's and the earlier fleets'."""
        own = self.names[:2]
        spec = PriorSpec(
            {k: p for k, p in bound.spec.single.items() if k not in own},
            [
                j
                for j in bound.spec.joint
                if not isinstance(j, FitPowerPrior)
                and not set(j.names or []) & set(own)
            ],
        )
        return BoundPriors(
            spec,
            self,
            self.names,
            self.bounds,
            False,
            False,
            False,
            dict(bound.fixed),
            target=self,
        )

    def _scales_of_readings(self) -> tuple[npt.NDArray, float | None]:
        """How well one unit's line is known, or the units' lines scatter
        where that is more; and ``log sd_noise`` as the lines leave it."""
        rough = float(np.std(self.y)) or 1.0
        noise = 0.5 * np.log(self.rss / self.spare) if self.noisy else None
        sizes = np.sqrt(sum(np.diag(u.R.T @ u.R) for u in self.units))
        scale = np.exp(np.log(rough) if noise is None else noise) / np.where(
            sizes > 0, sizes, 1.0
        )
        if len(self.lines) > 1:
            scale = np.maximum(scale, 0.5 * np.std(self.lines, axis=0, ddof=1))
        return scale, noise

    def _scales(self, bound: Any) -> tuple[npt.NDArray, list[float]]:
        """The scale of each spread's axis, and values of ``log sd_noise``
        near the posterior's."""
        found = [
            t._scales_of_readings()
            for t in (self, *(t for t, _ in self._earlier(bound)))
        ]
        noise = [n for _, n in found if n is not None]
        noise.append(np.log(float(np.std(self.y)) or 1.0))
        return np.max([s for s, _ in found], axis=0), noise

    def own_grid(self, bound: Any) -> tuple[Posterior, dict]:
        """The posterior: the mean in closed form, and the rest on
        :class:`~surpyval.degradation._fleet_posterior.Lattice`."""
        fleet = self.fleet(bound)
        rest = self._spread_priors(bound)
        scale, noise = self._scales(bound)
        ranges = [
            _prior_range(bound, name, t)
            for name, t in zip(self.names[2:], bound.transforms[2:])
        ]
        for k in (0, 1):
            # (a prior well below what the readings show has its axis on
            # its own scale)
            scale[k] = min(scale[k], np.exp(ranges[k][2]))
        column = [bound.free_names.index(n) for n in rest.free_names]
        assert column == list(range(bound.d))

        def spread(va: Any, vb: Any, u: Any, ls: Any) -> Spread:
            return Spread(
                scale[0] * np.sinh(np.maximum(va, 1e-12)),
                scale[1] * np.sinh(np.maximum(vb, 1e-12)),
                u,
                np.exp(ls),
            )

        def log_density(va: Any, vb: Any, u: Any, ls: Any) -> npt.NDArray:
            phi = np.zeros((len(va), bound.d))
            jacobian = 0.0
            for k, (name, v) in enumerate(
                zip(self.names[2:], (va, vb, u, ls))
            ):
                if name in bound.fixed:
                    continue
                if k < 2:
                    v = np.maximum(v, 1e-12)
                    at = np.log(scale[k]) + v + np.log(-np.expm1(-2 * v) / 2)
                    jacobian = jacobian - np.log(np.tanh(v))
                elif k == 2:
                    at, jacobian = 2.0 * v, jacobian + np.log(2.0)
                else:
                    at = v
                phi[:, bound.free_names.index(name)] = at
            with np.errstate(all="ignore"):
                out = rest.log_prior(phi) + jacobian
                out = out + fleet.conditional(spread(va, vb, u, ls)).log_lik
            return np.where(np.isnan(out), -np.inf, out)

        held: list[float | None] = [None] * 4
        for k, name in enumerate(self.names[2:]):
            if name in bound.fixed:
                v = float(bound.fixed[name])
                held[k] = float(
                    np.arcsinh(v / scale[k])
                    if k < 2
                    else np.arctanh(v) if k == 2 else np.log(v)
                )
        near = [*noise]
        if np.isfinite(ranges[3][2]):
            near.append(ranges[3][2])
        widest = [
            tuple(
                np.arcsinh(
                    np.minimum(np.exp(v) / scale[k], np.sinh(WIDEST_SD))
                )
                for v in ranges[k][:2]
            )
            for k in (0, 1)
        ]
        widest.append(
            (
                max(0.5 * ranges[2][0], -WIDEST_U),
                min(0.5 * ranges[2][1], WIDEST_U),
            )
        )
        widest.append(
            (
                max(ranges[3][0], min(near) - 8.0),
                min(ranges[3][1], max(near) + 15.0),
            )
        )
        try:
            lattice = Lattice(log_density, held, widest, fleet.n_designs)
            at, log_w, normals, share = lattice.points()
        except NotSettled as error:
            raise ValueError(str(error)) from None
        s = spread(*at.T)
        given = fleet.conditional(s)
        mean = _draw(given.mean, given.cov, normals)
        points = np.column_stack(
            [mean.T, s.sd_a, s.sd_b, np.tanh(s.u), s.sd_noise]
        )
        for k, name in enumerate(self.names):
            if name in bound.fixed:
                points[:, k] = bound.fixed[name]
        posterior = Posterior(
            bound.names,
            bound.free_names,
            points,
            np.exp(log_w),
            "grid",
            transforms=[bound.transforms[i] for i in bound.free_idx],
        )
        cells = " x ".join(
            str(n) for n, v in zip(lattice.cells, held) if v is None
        )
        diagnostics = {
            "method": "grid",
            "free_parameters": list(bound.free_names),
            "grid_points": int(len(log_w)),
            "cells": [int(n) for n in lattice.cells],
            "integration_error": float(lattice.apart),
            "counting": share,
            "how": (
                "Computed exactly: the fleet's mean in closed form, and the "
                f"rest on two offset lattices of {cells} cells, which agree "
                f"to {max(lattice.apart, 1e-4):.2%} of a standard deviation; "
                f"given as {len(log_w)} points, each at its exact weight."
            ),
            "log_evidence": (
                float(lattice.log_z) if bound.proper else float("nan")
            ),
            "ok": True,
            "approximate": False,
        }
        return posterior, diagnostics

    # -- words and saving -----------------------------------------------------
    def describe_data(self) -> str:
        return f"{len(self.units)} units, {self.y.size} readings"

    def same_data(self, other: Any) -> bool:
        return (
            self.path_name == other.path_name
            and np.array_equal(self.x, other.x)
            and np.array_equal(self.y, other.y)
            and np.array_equal(self.i, other.i)
        )

    def with_unit(self, t: npt.NDArray, y: npt.NDArray) -> PathTarget:
        """The same fleet with one more unit."""
        i = np.unique(self.i, return_inverse=True)[1]
        return PathTarget(
            self.path_model,
            np.append(self.x, t),
            np.append(self.y, y),
            np.append(i, np.full(len(t), len(self.units))),
            self.threshold,
        )

    def to_dict(self) -> dict:
        return {
            "target": self.tag,
            "path": path_model_key(self.path_model),
            "x": self.x.tolist(),
            "y": self.y.tolist(),
            "i": self.i.tolist(),
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PathTarget:
        return cls(d["path"], d["x"], d["y"], d["i"], d["threshold"])


def _prior_range(bound: Any, name: str, t: Any) -> tuple[float, float, float]:
    """The least and greatest values of a parameter, on its unconstrained
    scale, that its own prior gives any weight to speak of, and its middle;
    infinite where it has none that says."""
    none = (-np.inf, np.inf, np.inf)
    p = bound.spec.single.get(name)
    if p is not None and not p.is_fixed:
        if isinstance(p, NormalOnScale):
            at, sd = p._resolved(t)
            return at - 8 * sd, at + 8 * sd, at
        if isinstance(p, DistributionPrior):
            with np.errstate(all="ignore"):
                q = np.asarray(p.model.qf([1e-14, 1 - 1e-14, 0.5]), float)
                lo, hi, mid = t.to_phi(np.clip(q, t.lower, t.upper))
            return float(lo), float(hi), float(mid)
        return none
    for j in bound.spec.joint:
        if isinstance(j, MultivariateNormal) and name in (j.names or []):
            k = list(j.names or []).index(name)
            sd = float(np.sqrt(j.cov[k, k]))
            return j.mean[k] - 8 * sd, j.mean[k] + 8 * sd, float(j.mean[k])
    return none


def _draw(
    mean: npt.NDArray, cov: npt.NDArray, normals: npt.NDArray
) -> npt.NDArray:
    """Two standard normals a point carried to the bivariate normal there:
    ``(2, N)``."""
    sd = np.sqrt(np.maximum(cov[0], 0.0))
    with np.errstate(all="ignore"):
        slope = np.where(sd > 0, cov[1] / np.where(sd > 0, sd, 1.0), 0.0)
    rest = np.sqrt(np.maximum(cov[2] - slope**2, 0.0))
    return mean + np.stack(
        [sd * normals[:, 0], slope * normals[:, 0] + rest * normals[:, 1]]
    )


def _is_degradation_fit(model: Any) -> bool:
    from .degradation_model import DegradationModel

    return isinstance(model, DegradationModel)


def _refuse_degradation_fit(model: Any) -> Any:
    raise ValueError(
        "A DegradationAnalysis.fit model holds the fleet's estimates and not "
        "how sure they are, so it cannot be a prior. Fit the earlier fleet "
        "with DegradationAnalysis.fit_bayes and pass that: it is its "
        "readings themselves, at the weight you choose."
    )


register_adapter(_is_degradation_fit, _refuse_degradation_fit)


# ---------------------------------------------------------------------------
# The result
# ---------------------------------------------------------------------------
@names_its_missing_bounds
class BayesianDegradation(BayesianResult):
    """
    A Bayesian fit of a fleet of degradation paths
    (``DegradationAnalysis.fit_bayes``): the posterior of the fleet's
    parameters, a new unit's life, and the remaining life of a unit from
    readings of its own.

    ``sf``, ``ff`` and ``qf`` are for one new unit, all that is not known
    averaged in. ``cri`` and ``quantile_cri`` are intervals for the fleet:
    where the share of its units that has failed lies. ``predict_rul`` is
    for one unit with readings. Each is computed from the crossing time's
    exact distribution at every point of the posterior.

    With few units the intervals are wide, because little is known: beside
    what it would be were the fleet known exactly, a new unit's 95% life
    interval is typically 1.3 times as wide with 10 units, 2.5 times with 5,
    and has no upper end with 3 (medians of 40 simulated fleets whose rates
    vary by 10%, ten readings a unit, no priors). An earlier fleet as the
    prior (``prior.from_model``) is the cure.

    A slope drawn from a normal can be 0 or point the other way, so some
    units never fail and the mean life is not finite: ``mean`` refuses, and
    the quantiles say what there is to say.

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians, named by ``parameter_names``: the fleet's
        mean path (``a``, ``b``), the standard deviations between units
        (``sd_a``, ``sd_b``) and their correlation (``corr_a_b``), and the
        readings' about a unit's path (``sd_noise``).
    threshold : float
        The degradation at failure.
    mle : DegradationPopulation or None
        The fleet at the maximum-likelihood estimates, where there are any.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.degradation import DegradationAnalysis
    >>> rng = np.random.default_rng(1)
    >>> x = np.tile(np.arange(100.0, 1100.0, 100.0), 5)
    >>> i = np.repeat(np.arange(5), 10)
    >>> a = np.repeat(rng.normal(10.0, 3.0, 5), 10)
    >>> b = np.repeat(rng.normal(0.3, 0.05, 5), 10)
    >>> y = a + b * x + rng.normal(0, 3.0, x.size)
    >>> model = DegradationAnalysis.fit_bayes(x, y, i, threshold=450)
    >>> lo, hi = model.cri(1200.0, on="ff")
    >>> bool(lo < model.ff(1200.0) < hi)
    True
    >>> rul = model.predict_rul([100.0, 200.0], [42.0, 71.0], random_state=0)
    >>> bool(rul.rul_interval[0] < rul.rul < rul.rul_interval[1])
    True
    """

    model_tag = "BayesianDegradation"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.threshold = float(self.target.threshold)
        self.path_model = self.target.path_model
        self.units = self.target.unit_labels
        self._held: dict = {}

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_held": {}}

    # -- the posterior's points as the predictions read them ------------------
    def _spread(self, points: npt.NDArray) -> Spread:
        _, _, sd_a, sd_b, corr, sd_noise = points.T
        return Spread(sd_a, sd_b, np.arctanh(corr), sd_noise)

    def _given(self) -> tuple[Fleet, Spread, Conditional]:
        """The fleet, and the mean's normal at every point."""
        if "given" not in self._held:
            fleet = self.target.fleet(self._bound())
            s = self._spread(self.posterior.points)
            self._held["given"] = fleet, s, fleet.conditional(s)
        found: tuple = self._held["given"]
        return found

    def _passage(self, mean: npt.NDArray, cov: npt.NDArray) -> PassageLaws:
        return PassageLaws(
            self.target.path_name,
            mean,
            cov,
            self.threshold,
            self.target.side,
        )

    def _new_unit(self) -> PassageLaws:
        """The crossing law of a new unit at each point, the fleet's mean
        integrated out."""
        if "new" not in self._held:
            _, s, given = self._given()
            aa, ab, bb, _ = s.covariance()
            self._held["new"] = self._passage(
                given.mean, given.cov + np.stack([aa, ab, bb])
            )
        found: PassageLaws = self._held["new"]
        return found

    def _fleets(self) -> PassageLaws:
        """The crossing law over the fleet's units at each point."""
        if "fleets" not in self._held:
            points = self.posterior.points
            aa, ab, bb, _ = self._spread(points).covariance()
            self._held["fleets"] = self._passage(
                points[:, :2].T, np.stack([aa, ab, bb])
            )
        found: PassageLaws = self._held["fleets"]
        return found

    # -- a new unit's life ----------------------------------------------------
    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        """The probability that a new unit has failed by ``x``, all
        uncertainty included."""
        laws = self._new_unit()
        return self.posterior.expectation(laws.ff(np.asarray(x, float)))

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """The probability that a new unit is still working at ``x``, all
        uncertainty included."""
        laws = self._new_unit()
        return 1.0 - self.posterior.expectation(laws.ff(np.asarray(x, float)))

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """The time by which a new unit has failed with probability ``p``,
        all uncertainty included; ``inf`` past the probability that it
        ever does."""
        return _quantiles(self._new_unit(), self.posterior.weights, p)

    @property
    def prob_never_fails(self) -> float:
        """The probability that a new unit's path never reaches the
        threshold."""
        return float(self.posterior.weights @ self._new_unit().nevers)

    def mean(self) -> float:
        """Refused: the mean life is not finite."""
        raise ValueError(
            "The mean life is not finite: a normal slope can be 0 or point "
            "away from the threshold, and such a unit never fails "
            f"(probability {self.prob_never_fails:.3g} here). Use qf(0.5), a "
            "new unit's median life, or quantile_cri(0.5), the interval of "
            "the fleet's."
        )

    # -- the fleet ------------------------------------------------------------
    def cri(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        A credible interval for the share of the fleet's units still
        working (``on="sf"``) or failed (``"ff"``) at the times ``x``.

        Parameters
        ----------
        x : array like or scalar
            The times.
        on : {'sf', 'ff'}, optional
            The function (``'R'`` and ``'F'`` are ``'sf'`` and ``'ff'``).
        alpha_ci : float, optional
            1 minus the credible level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided adds a last ``[lower, upper]`` axis.
        """
        check_alpha_ci(alpha_ci)
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("on", on, _ON)
        check_option("bound", bound, BOUNDS)
        x = np.asarray(x, dtype=float)
        values = self._fleets().ff(x.ravel())
        if on == "sf":
            values = 1.0 - values
        return self._interval(values, x.shape, alpha_ci, bound)

    def quantile_cri(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """A credible interval for the time by which a share ``p`` of the
        fleet's units has failed (``0.1`` for the B10 life); ``inf`` where
        that share may never."""
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        p = np.asarray(p, dtype=float)
        outside = np.isnan(p) | warn_outside_unit_interval(p)
        laws = self._fleets()
        values = np.stack(
            [
                laws.quantile(v) if not out else np.full(len(laws.starts), 0.0)
                for v, out in zip(p.ravel(), outside.ravel())
            ],
            axis=1,
        )
        found = self._interval(values, p.shape, alpha_ci, bound)
        found = np.array(found, dtype=float)
        found[outside] = np.nan
        return found[()]

    def _interval(
        self, values: npt.NDArray, shape: tuple, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """The credible interval of each column of ``values``."""
        levels = interval_levels(alpha_ci, bound)
        out = np.array(
            [self._quantile_with_ends(v, levels) for v in values.T]
        ).reshape(*shape, len(levels))
        return out if len(levels) == 2 else out[..., 0][()]

    def _quantile_with_ends(
        self, values: npt.NDArray, levels: list[float]
    ) -> npt.NDArray:
        """Weighted quantiles that do not interpolate to an infinity."""
        missing = np.isnan(values)
        if missing.all():
            return np.full(len(levels), np.nan)
        inf = np.isposinf(values)
        w = self.posterior.weights
        share = float(w[~inf].sum())
        out = np.full(len(levels), np.inf)
        levels_ = np.asarray(levels)
        inside = levels_ < share
        if inside.any() and share > 0:
            from surpyval.bayes.engines.grid import weighted_quantile

            out[inside] = weighted_quantile(
                values[~inf], w[~inf] / share, levels_[inside] / share
            )
        return out

    # -- one unit -------------------------------------------------------------
    def predict_rul(
        self,
        x: npt.ArrayLike = None,  # type: ignore[assignment]
        y: npt.ArrayLike = None,  # type: ignore[assignment]
        *,
        unit: Any = None,
        alpha_ci: float = 0.05,
        n_samples: int = 10_000,
        random_state: Any = None,
    ) -> RULPrediction:
        """
        The remaining life of one unit, from its own readings and the
        fleet's, with the uncertainty of both.

        A unit that is not in the fleet is itself evidence about the fleet,
        so its readings change what is known of it, as they would have in
        the fit: with few units that matters. Two units asked for one after
        the other each see the fleet and their own readings, never each
        other's; fit again with both to have them share.

        Parameters
        ----------
        x, y : array like
            The times and values of the readings of a unit that is not in
            the fleet (one is enough).
        unit : optional
            Instead, the label of a unit of the fleet, whose readings are in
            the fit already and are not counted again.
        alpha_ci : float, optional
            1 minus the interval's level. Default 0.05.
        n_samples : int, optional
            How many draws of the failure time the prediction carries
            (``samples``); its numbers do not come from them.
        random_state : None, int or numpy.random.Generator, optional
            The seed of those draws.

        Returns
        -------
        RULPrediction
            As ``DegradationAnalysis.fit``'s ``predict_rul`` returns;
            ``posterior_mean`` and ``posterior_cov`` are of the unit's own
            path parameters.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.degradation import DegradationAnalysis
        >>> rng = np.random.default_rng(1)
        >>> x = np.tile(np.arange(100.0, 1100.0, 100.0), 5)
        >>> i = np.repeat(np.arange(5), 10)
        >>> a = np.repeat(rng.normal(10.0, 3.0, 5), 10)
        >>> b = np.repeat(rng.normal(0.3, 0.05, 5), 10)
        >>> y = a + b * x + rng.normal(0, 3.0, x.size)
        >>> model = DegradationAnalysis.fit_bayes(x, y, i, threshold=450)
        >>> seen = model.predict_rul(unit=2)
        >>> bool(0 < seen.rul_interval[0] < seen.rul_interval[1])
        True
        """
        check_alpha_ci(alpha_ci)
        times, own, laws, w, mean, cov = self._one_unit(x, y, unit)
        age = float(np.max(times))
        levels = np.array([0.5, alpha_ci / 2.0, 1.0 - alpha_ci / 2.0])
        middle, lower, upper = averaged_quantile(laws, w, levels)
        centre = w @ mean.T
        apart = mean - centre[:, None]
        aa, ab, bb = (cov * w).sum(axis=1)
        whole = np.array([[aa, ab], [ab, bb]]) + (apart * w) @ apart.T
        rng = as_generator(random_state)
        pick = rng.choice(len(w), size=int(n_samples), p=w)
        lines = _draw(
            mean[:, pick], cov[:, pick], rng.normal(size=(len(pick), 2))
        )
        return RULPrediction(
            failure_time=float(middle),
            failure_time_interval=(float(lower), float(upper)),
            rul=float(middle - age),
            rul_interval=(float(lower - age), float(upper - age)),
            prob_failed=float(min(w @ laws.ff(np.array([age]))[:, 0], 1.0)),
            prob_never_fails=float(min(w @ laws.nevers, 1.0)),
            posterior_mean=centre,
            posterior_cov=whole,
            alpha_ci=alpha_ci,
            samples=self._crossings(lines),
        )

    def _crossings(self, lines: npt.NDArray) -> npt.NDArray:
        """When the paths with parameters ``lines`` (2, m) fail."""
        with np.errstate(all="ignore"):
            t = np.asarray(
                self.path_model.inv_path(self.threshold, *lines), dtype=float
            )
            crosses = np.isfinite(t) & (t > 0)
            # (one that does not cross is on one side throughout)
            level = np.asarray(
                [
                    float(np.ravel(self.path_model.path(1.0, *line))[0])
                    for line in lines[:, ~crosses].T
                ]
            )
        out = np.where(crosses, t, np.inf)
        failed = (level - self.threshold) * self.target.side >= 0
        out[np.flatnonzero(~crosses)[failed]] = 0.0
        return out

    def _one_unit(self, x: Any, y: Any, unit: Any) -> tuple:
        """``(times, readings, its crossing law at each point, the points'
        weights, its path parameters' mean and covariance there)``."""
        fleet, s, given = self._given()
        w = self.posterior.weights
        if unit is not None:
            if x is not None or y is not None:
                raise ValueError(
                    "Give either unit=, one of the fleet's, or the readings "
                    "x and y of another unit, not both."
                )
            at = np.flatnonzero(self.units == unit)
            if not at.size:
                raise ValueError(
                    f"No unit {unit!r} in the fleet; its units are "
                    f"{', '.join(map(str, self.units[:10].tolist()))}"
                    f"{', ...' if len(self.units) > 10 else ''}. For a unit "
                    "that is not in it give its readings, x and y."
                )
            k = int(at[0])
            times, own = self.target.times[k], self.target.units[k]
        else:
            if x is None or y is None:
                raise ValueError(
                    "Give the unit's readings, x (times) and y (values), or "
                    "unit=, the label of one of the fleet's."
                )
            times, readings, _ = validate_xy(x, y)
            own = self.target.reduced(times, readings)
            wider = fleet.with_unit(own)
            after = wider.conditional(s)
            with np.errstate(all="ignore"):
                log_w = np.log(w) + after.log_lik - given.log_lik
            log_w = log_w - np.max(log_w)
            new = np.exp(log_w)
            new = new / new.sum()
            if 1.0 / float(np.sum(new**2)) < _ENOUGH:
                # The unit is a surprise to the fleet: the posterior with it
                # is somewhere the fleet's has few points.
                post, _ = self.target.with_unit(times, readings).own_grid(
                    self._bound()
                )
                s, new = self._spread(post.points), post.weights
                after = wider.conditional(s)
            w, given = new, after
        mean, cov = unit_given(own, s, given)
        return times, own, self._passage(mean, cov), w, mean, cov


def fit(
    x: Any,
    y: Any,
    i: Any,
    threshold: float,
    path: Any = "linear",
    *,
    priors: Any = None,
) -> BayesianDegradation:
    """See ``DegradationAnalysis.fit_bayes``."""
    model: BayesianDegradation = fit_target(
        PathTarget(path, x, y, i, threshold),
        priors,
        result=BayesianDegradation,
    )
    return model


__all__ = [
    "BayesianDegradation",
    "DegradationPopulation",
    "PathTarget",
    "fit",
]
