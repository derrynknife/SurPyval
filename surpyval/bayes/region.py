"""A Bayesian target made from a fitted model's own likelihood region.

Many fitted models already hold their likelihood as a function of every
parameter, for their likelihood-ratio bounds: a ``LikelihoodRegion``
(its ``neg_ll``, the parameters' names and ranges, and, where the model
has one, the gradient). :class:`RegionTarget` is a
:class:`~surpyval.bayes.target.Target` on that function, so a Bayesian
fit of such a model has no second likelihood to keep in step with
``fit``.

**The parameters the priors are on.** A region is free to work in
coordinates of its own (the logs of a panel model's rates, in units of
the mean time between visits). A prior stated on those would be a prior
on something the user never sees, and silently wrong. So the priors, the
posterior and every summary here are always in the parameters the model
*reports*, and a region in other coordinates comes with ``to_region``,
the map from the reported parameters to its own. The likelihood is a
function of the parameters, not a density over them, so it takes no
Jacobian under that map; the priors' own change of scale (a density on a
rate, searched on its log) is the shared layer's
(:class:`~surpyval.bayes.transforms.Transform`).

The map is checked when the target is made: the model's estimates,
carried through it, must be the region's own, and the region's
likelihood there the model's. A region taken in the wrong coordinates
fails both, and no fit is made.

**Refusals.** Beyond three free parameters (or where the likelihood is
too slow for the grid) the posterior is the Laplace approximation, its
draws always reweighted by the exact posterior, and drawn a second time
from heavier tails. Where the weights are too uneven (their Pareto k is
above 0.7), or the two sets of draws disagree, there is no interval: the
fit is refused, saying what to do.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes.prior import FitPowerPrior, PowerPrior
from surpyval.bayes.target import Target
from surpyval.utils.warnings import ignoring_warnings

#: How closely the model's estimates, carried into the region's
#: coordinates, must be the region's (relative, at least 1), and the
#: region's negative log-likelihood there the model's.
_AGREE = 1e-6


class RegionFamily:
    """What the priors see as the model's family: a name, the reported
    parameters' names and their ranges.

    Examples
    --------
    >>> from surpyval.bayes.region import RegionFamily
    >>> RegionFamily("Panel", ["rate"], [(0, None)]).k
    1
    """

    support = (0.0, np.inf)

    def __init__(self, name: str, names: list[str], bounds: list) -> None:
        self.name = name
        self.parameter_names = list(names)
        self.bounds = list(bounds)
        self.k = len(names)
        self.param_map = {nm: i for i, nm in enumerate(names)}


class RegionTarget(Target):
    """The :class:`~surpyval.bayes.target.Target` of a fitted model whose
    likelihood is a ``LikelihoodRegion``.

    A family subclasses it, and gives the tag it is saved under
    (``tag``), ``with_params`` (the model at given parameters),
    ``to_dict`` and ``from_dict``, and ``check_flat`` (which parameters
    must have a proper prior). It may give ``default_priors``,
    ``unit_log_lik`` with ``unit_counts`` (for WAIC and LOO) and
    ``simulate`` with ``statistics`` (for the predictive check).

    Parameters
    ----------
    mle : fitted model
        The maximum-likelihood fit; ``mle.neg_ll()`` is compared with the
        region's likelihood, where the model has it.
    region : LikelihoodRegion
        The model's likelihood: ``neg_ll`` (and ``neg_ll_grad``, where it
        has one) in the region's coordinates.
    names, bounds : list, optional
        The reported parameters and their open ranges, by default the
        region's (right only where the region works in the reported
        parameters).
    to_region : callable, optional
        ``to_region(theta)``: the region's coordinates of the reported
        parameters ``theta``. By default they are the same.
    estimates : array_like, optional
        The reported parameters' maximum-likelihood estimates, by default
        ``region.params`` (again right only without ``to_region``). An
        estimate on the edge of its range (a rate of 0) is given as it
        is.
    data : object, optional
        The data the model was fitted to.

    Examples
    --------
    An exponential life seen as a region in the log of its rate. The
    prior is on the rate, the parameter reported:

    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.bayes.region import RegionTarget
    >>> from surpyval.univariate.regression._likelihood_ratio import (
    ...     LikelihoodRegion)
    >>> x = np.array([2.0, 5.0, 7.0, 11.0])
    >>> mle = sp.Exponential.fit(x)
    >>> def neg_ll(u):
    ...     return -(x.size * u[0] - np.exp(u[0]) * x.sum())
    >>> region = LikelihoodRegion(
    ...     neg_ll, np.log(mle.params), ["log rate"], [(None, None)],
    ...     set(), None)
    >>> target = RegionTarget(
    ...     mle, region, names=["rate"], bounds=[(0, None)],
    ...     to_region=np.log, estimates=mle.params)
    >>> model = sp.bayes.fit_target(
    ...     target, {"rate": sp.Gamma.from_params([2.0, 10.0])},
    ...     method="grid")
    >>> exact = sp.Gamma.from_params([2.0 + 4, 10.0 + 25])
    >>> bool(np.allclose(model.param_cri("rate"),
    ...                  exact.qf([0.025, 0.975]), rtol=1e-3))
    True
    """

    tag = "region"
    default_method = "auto"
    laplace_draws = 2048
    strict = True
    drop_weightless = True
    #: The exact engine, as a refusal names it.
    grid_words = "method='grid'"

    def __init__(
        self,
        mle: Any,
        region: Any,
        *,
        family: str = "model",
        dist_name: str = "",
        names: list[str] | None = None,
        bounds: list[tuple] | None = None,
        to_region: Callable[[npt.NDArray], npt.NDArray] | None = None,
        estimates: npt.ArrayLike | None = None,
        data: Any = None,
    ) -> None:
        self.mle = mle
        self.region = region
        self.data = data
        self.family = family
        if to_region is not None and (
            names is None or bounds is None or estimates is None
        ):
            raise ValueError(
                "A region in coordinates of its own (to_region) needs the "
                "names, bounds and estimates of the reported parameters: "
                "the priors are on those."
            )
        self.to_region = to_region
        self.names = list(region.names if names is None else names)
        ranges = region._bounds if bounds is None else bounds
        self.bounds = [_open_range(b) for b in ranges]
        if to_region is None and estimates is None:
            self._check_reported()
        self._estimates = np.array(
            region.params if estimates is None else estimates, dtype=float
        )
        held = sorted(region._held_idx)
        if held and to_region is not None:
            raise ValueError(
                "A region that holds parameters fixed must work in the "
                "reported parameters (no to_region)."
            )
        self.fixed = {self.names[j]: float(region.params[j]) for j in held}
        self.dist = RegionFamily(dist_name or family, self.names, self.bounds)
        self._check_coordinates()

    # -- the coordinates -----------------------------------------------------
    def _in_region(self, theta: npt.NDArray) -> npt.NDArray:
        theta = np.asarray(theta, dtype=float)
        if self.to_region is None:
            return theta
        return np.asarray(self.to_region(theta), dtype=float)

    def _check_reported(self) -> None:
        """Refuse a region taken to be in the reported parameters whose
        estimates are not the model's own ``params`` (one in the logs of
        them, say, given without its map). Those on the edge of their
        range, and those the model gives no value, are not compared."""
        there = np.asarray(self.region.params, dtype=float)
        try:
            own = np.ravel(np.asarray(self.mle.params, dtype=float))
        except (AttributeError, TypeError, ValueError):
            return
        if own.shape != there.shape:
            return
        edge = np.array(
            [v in (lo, hi) for v, (lo, hi) in zip(there, self.bounds)]
        )
        use = np.isfinite(own) & np.isfinite(there) & ~edge
        if np.any(np.abs(own - there)[use] > _AGREE * np.abs(own[use])):
            raise ValueError(
                "The likelihood region's estimates are not the model's "
                "params: the region works in other coordinates, and a prior "
                "would be put on the wrong quantity. Give the map to them "
                "(to_region), with the reported parameters' names, bounds "
                "and estimates."
            )

    def _check_coordinates(self) -> None:
        """Refuse a map that does not carry the model's estimates to the
        region's, or under which the region's likelihood is not the
        model's: a prior would be on the wrong quantity."""
        with np.errstate(all="ignore"), ignoring_warnings():
            here = self._in_region(self._estimates)
            there = np.asarray(self.region.params, dtype=float)
        if here.shape != there.shape:
            raise ValueError(
                f"The map to the region's coordinates gives {here.shape} "
                f"values for the region's {there.shape}."
            )
        both = np.isfinite(here) & np.isfinite(there)
        gap = np.abs(here - there)[both]
        size = np.maximum(np.abs(there[both]), 1.0)
        # (a rate small in the user's unit is compared relative to itself)
        if self.to_region is None:
            size = np.maximum(np.abs(there[both]), 1e-300)
        if np.any(gap > _AGREE * size):
            raise ValueError(
                "The reported parameters' estimates are not the likelihood "
                "region's under the map between them (to_region): the "
                "region works in other coordinates, and a prior would be "
                "put on the wrong quantity."
            )
        own = getattr(self.mle, "neg_ll", None)
        if own is None or not np.all(both):
            return
        try:
            with np.errstate(all="ignore"), ignoring_warnings():
                fitted = float(own() if callable(own) else own)
                value = float(self.neg_ll(self._estimates))
        except (ValueError, TypeError, AttributeError):
            return
        # (a region that takes a parameter to the edge, where the fit
        # stopped just short of it, is a little below the fit)
        # (and one that is not a number there agrees with nothing)
        if np.isfinite(fitted) and not (
            abs(value - fitted) <= 1e-4 * max(abs(fitted), 1.0)
        ):
            raise ValueError(
                "The likelihood region's negative log-likelihood at the "
                f"model's estimates is {value:.8g}, and the model's own is "
                f"{fitted:.8g}: they are not the same likelihood in the "
                "same parameters, so no Bayesian fit is made from it."
            )

    def __reduce__(self) -> tuple:
        # (a region is closures over the fit, which do not pickle: the
        # target is rebuilt, as from a saved fit)
        from surpyval.bayes.target import target_from_dict

        return target_from_dict, (self.to_dict(),)

    # -- the likelihood ------------------------------------------------------
    def neg_ll(self, theta: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            return float(self.region.neg_ll(self._in_region(theta)))

    def log_lik_gradient(self, theta: npt.NDArray) -> npt.NDArray | None:
        """The region's gradient, carried to the reported parameters
        (``J' g``, ``J`` the derivative of ``to_region`` by central
        differences); ``None`` where the region has none (the peak search
        then takes differences of the likelihood)."""
        grad = getattr(self.region, "neg_ll_grad", None)
        if grad is None:
            return None
        theta = np.asarray(theta, dtype=float)
        with np.errstate(all="ignore"):
            g = -np.asarray(grad(self._in_region(theta)), dtype=float)
            if self.to_region is None:
                return g
            J = np.empty((g.size, theta.size))
            for j in range(theta.size):
                h = 1e-6 * max(abs(theta[j]), 1e-300)
                e = np.zeros(theta.size)
                e[j] = h
                J[:, j] = (
                    self._in_region(theta + e) - self._in_region(theta - e)
                ) / (2.0 * h)
        out: npt.NDArray = J.T @ g
        return out

    def estimates(self) -> npt.NDArray:
        return self._estimates.copy()

    def data_allow(self, name: str, value: float) -> bool | None:
        """Whether ``value`` of ``name`` is inside the 99%
        likelihood-ratio region, the other parameters at their estimates.
        (An estimate on the edge of its range, a rate of 0, or run off
        towards infinity is far from any prior, and may say nothing
        against it.)"""
        from scipy.stats import chi2

        i = self.names.index(name)
        moved = self.estimates()
        moved[i] = value
        with ignoring_warnings(), np.errstate(all="ignore"):
            fall = 2.0 * (self.neg_ll(moved) - self.neg_ll(self._estimates))
        return bool(fall <= chi2.ppf(0.99, 1))

    # -- priors --------------------------------------------------------------
    def check(self, bound: Any) -> None:
        for j in bound.spec.joint:
            if isinstance(j, PowerPrior):
                raise ValueError(
                    "prior.from_data holds the lives of a life "
                    f"distribution. For an earlier {self.family}'s data use "
                    "prior.from_fit(earlier_model, weight=...)."
                )

    def example_prior(self, name: str) -> str:
        """A proper prior on ``name`` as the user would write it, for the
        refusals."""
        return f"priors={{{name!r}: surpyval.prior.between(low, high)}}"

    def poor_message(self, why: str) -> str:
        """Why a fit whose Laplace check failed gives no interval, and
        what to do."""
        free = [n for n in self.names if n not in self.fixed]
        if len(free) <= 3:
            use = (
                f"Use {self.grid_words}, which computes the posterior "
                "exactly for up to three free parameters"
            )
        else:
            use = (
                "Give the least certain parameters informative priors "
                "(surpyval.prior.between(low, high)), fix some "
                "(surpyval.prior.fixed(value)) so that at most three are "
                "free and method='grid' computes the posterior exactly, or "
                "fit a simpler model"
            )
        return (
            f"No credible interval can be trusted for this {self.family}: "
            "the posterior is too far from normal for the Laplace "
            "approximation, even with its draws reweighted by the exact "
            f"posterior ({why}). {use}; or "
            "add data."
        )


def _open_range(b: tuple) -> tuple:
    """A range with ``None`` for no limit."""
    lo, hi = b
    return (
        None if lo is None or not np.isfinite(lo) else lo,
        None if hi is None or not np.isfinite(hi) else hi,
    )


def earlier_data(bound: Any) -> list:
    """The targets of the earlier fits whose data are part of the prior
    (``prior.from_fit``): what they show counts with the new data."""
    return [j.target for j in bound.spec.joint if isinstance(j, FitPowerPrior)]


__all__ = ["RegionFamily", "RegionTarget", "earlier_data"]
