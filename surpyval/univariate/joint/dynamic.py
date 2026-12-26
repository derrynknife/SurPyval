"""The dynamic prediction of a joint model: one item's failure age given
its readings so far and that it is still running (#891)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from surpyval.utils.reading import as_list, to_json
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    warn_outside_unit_interval,
)
from surpyval.utils.ways_out import refuses_arguments

if TYPE_CHECKING:  # pragma: no cover
    from ._never import Forever
    from .joint_model import JointModel

#: The ages ``qf`` first looks at: the age now plus these multiples of
#: the model's ``alpha``, then refined by safeguarded Newton steps.
_GRID = np.logspace(-6.0, 3.0, 91)
#: The place of the scale itself.
_SCALE = 60
#: The ages past those, for an item that fails in the end but is still
#: running at the last of them.
_FAR_GRID = np.logspace(3.0, 30.0, 109)
#: Newton steps of ``qf``, and the log-survival they stop within
#: (relative, with a floor at the survival's own rounding).
_STEPS = 30
_QF_TOL = 1e-10
_QF_FLOOR = 1e-14
#: The quantiles the default grid of ``to_dict`` ends at, the first one
#: finite, and the remaining-life quantiles it reports.
_GRID_ENDS = (0.99, 0.9)
_REMAINING_P = (0.1, 0.5, 0.9)


class DynamicPrediction:
    """
    One item's failure-age distribution given its covariates, its marker
    readings so far and that it was still running at age ``age``: the
    dynamic prediction of a joint model, which :meth:`JointModel.predict
    <surpyval.univariate.joint.joint_model.JointModel.predict>` returns.

    The item's path parameters are averaged over their distribution given
    its readings and its survival to ``age`` (adaptive Gauss-Hermite
    quadrature at the mode), so ``sf(x)`` is ``P(T > x | T > age,
    readings)``: 1 up to ``age``, then falling. The functions take ages
    (since new, as the model's), not times from now; the remaining life
    is :meth:`remaining_life`. The estimates are at the fitted parameters;
    :meth:`cb` adds their uncertainty.

    Attributes
    ----------
    model : JointModel
        The model it was made from.
    age : float
        The age the item was last seen running.
    markers : dict
        The readings it is conditioned on, ``{age: value}``.
    covariates : numpy.ndarray
        The item's covariates, in the order of the model's
        ``feature_names``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
    >>> rng = np.random.default_rng(3)
    >>> items = []
    >>> for k in range(60):
    ...     start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
    ...     life = 100 * rng.weibull(2.0) * np.exp(-0.9 * (start - 2))
    ...     end = min(life, 120.0)
    ...     ages = np.arange(0.0, end, 10.0)
    ...     y = start + rate * ages + rng.normal(0, 0.2, ages.size)
    ...     outcome = "observed" if life < 120 else "right_censored"
    ...     items.append(
    ...         ItemLifetime(k, **{outcome: end},
    ...                      markers=dict(zip(ages, y)))
    ...     )
    >>> model = WeibullJointPH.fit(SurpyvalData.from_items(items))
    >>> pred = model.predict(markers={0: 2.1, 20: 2.5, 40: 3.0}, given=40)
    >>> float(pred.sf(40))
    1.0
    >>> life = pred.remaining_life([0.1, 0.5, 0.9])
    >>> bool(0 < life[0] < life[1] < life[2])
    True
    """

    def __init__(
        self, model: JointModel, Z: Any, markers: Any, given: Any
    ) -> None:
        z, ages, values, u = model._question(Z, markers, given)
        self.model = model
        self._args = (Z, markers, given)
        self.covariates = z
        self.age = float(u)
        names = getattr(model, "markers", None)
        if names is not None:
            self.markers: dict = {
                name: dict(zip(a.tolist(), as_list(v)))
                for name, a, v in zip(names, ages, values)
            }
        else:
            self.markers = dict(zip(ages.tolist(), as_list(values)))
        self._ages, self._values = ages, values
        self._missing = not bool(np.all(np.isfinite(z)))

    # -- the model's parameters ----------------------------------------------

    @property
    def params(self) -> npt.NDArray:
        """The joint model's parameters (``model.params``)."""
        return np.asarray(self.model.params, dtype=float)

    @property
    def covariance_names(self) -> list[str]:
        """The joint model's ``covariance_names``: the order of
        :meth:`covariance` and of the vector :meth:`with_params` takes."""
        return self.model.covariance_names

    @property
    def parameter_bounds(self) -> list[tuple[float | None, float | None]]:
        """The joint model's ``parameter_bounds``."""
        return self.model.parameter_bounds

    def covariance(self) -> npt.NDArray:
        """The joint model's parameter covariance (``model.covariance()``;
        ``nan`` for the entries the fit did not estimate)."""
        return self.model.covariance()

    def with_params(self, params: npt.ArrayLike) -> DynamicPrediction:
        """
        The same item's prediction from the joint model at other
        parameters: ``model.with_params(params).predict(...)`` with this
        prediction's covariates, readings and age now. Use it to carry
        the fit's parameter uncertainty into a prediction, from draws of
        :meth:`covariance`.

        Parameters
        ----------
        params : array like
            Every parameter, in the order of :attr:`covariance_names`
            (see :meth:`JointModel.with_params`).

        Returns
        -------
        DynamicPrediction
            The prediction from the rebuilt model, which has no
            covariance, so its :meth:`cb` refuses.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
        >>> rng = np.random.default_rng(3)
        >>> items = []
        >>> for k in range(60):
        ...     start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        ...     life = 100 * rng.weibull(2.0) * np.exp(-0.9 * (start - 2))
        ...     end = min(life, 120.0)
        ...     ages = np.arange(0.0, end, 10.0)
        ...     y = start + rate * ages + rng.normal(0, 0.2, ages.size)
        ...     outcome = "observed" if life < 120 else "right_censored"
        ...     items.append(
        ...         ItemLifetime(k, **{outcome: end},
        ...                      markers=dict(zip(ages, y)))
        ...     )
        >>> model = WeibullJointPH.fit(SurpyvalData.from_items(items))
        >>> pred = model.predict(markers={0: 2.1, 20: 2.5}, given=20)
        >>> bool(pred.with_params(pred.params).sf(60) == pred.sf(60))
        True
        """
        return DynamicPrediction(self.model.with_params(params), *self._args)

    # -- the failure age ---------------------------------------------------

    def _log_sf_hf(
        self, x: npt.NDArray, hazard: bool = True
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """``log sf`` and ``log hf`` at the flat ages ``x``: 0 and
        ``-inf`` before ``age``, 0 and the log hazard an instant later at
        it, ``nan`` for ``nan`` (and every age where a covariate is
        missing). At an infinite age ``log sf`` is the log of the chance of
        never failing, and ``log hf`` ``-inf``. ``hazard`` false: ``log
        hf`` is not worked out, which takes about half the time, and is not
        to be used."""
        x = np.asarray(x, dtype=float)
        log_sf = np.where(np.isnan(x), np.nan, 0.0)
        log_hf = np.where(np.isnan(x), np.nan, -np.inf)
        if self._missing:
            return np.full(x.shape, np.nan), np.full(x.shape, np.nan)
        after = np.isfinite(x) & (x > self.age)
        forever = np.isposinf(x)
        if forever.any():
            log_sf[forever] = self._log_never
        if after.any():
            s, h = self.model._conditional(
                x[after],
                self.covariates,
                self._ages,
                self._values,
                self.age,
                hazard,
                lambda: self._forever,
            )
            log_sf[after], log_hf[after] = s, np.nan if h is None else h
        now = x == self.age
        if hazard and now.any():
            log_hf[now] = self.model._log_hazard_now(
                self.covariates, self._ages, self._values, self.age
            )
        return log_sf, log_hf

    @functools.cached_property
    def _forever(self) -> Forever:
        """The item in the end (:meth:`JointModel._at_infinity`)."""
        return self.model._at_infinity(
            self.covariates, self._ages, self._values, self.age
        )

    @property
    def _log_never(self) -> float:
        """The log of the chance that the item never fails (``-inf`` where
        it fails in the end), its survival at an infinite age."""
        return self._forever.never()

    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """``P(T > x | T > age, readings)``: the probability the item is
        still running at age ``x`` (1 up to ``age``). At an infinite age,
        the chance that it never fails: 0, but where its path can carry the
        marker away from failure for good."""
        return np.exp(self._log_sf_hf(np.asarray(x, dtype=float), False)[0])

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        """The probability the item has failed by age ``x``, given it was
        running at ``age``: ``1 - sf(x)`` (0 up to ``age``)."""
        return -np.expm1(self._log_sf_hf(np.asarray(x, dtype=float), False)[0])

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike) -> npt.NDArray:
        """The cumulative hazard from ``age`` to ``x``, ``-log sf(x)``."""
        return 0.0 - self._log_sf_hf(np.asarray(x, dtype=float), False)[0]

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike) -> npt.NDArray:
        """The item's hazard at age ``x`` given its readings and that it
        reached ``x``: the hazard at ``x`` averaged over its path
        parameters' distribution given the readings and survival to
        ``x``. At ``age`` itself, now, it is the hazard an instant later (at
        age 0 it can be 0 or ``inf``, as ``Weibull.hf(0)``). It is 0 before
        ``age``, when the item is known to have been running."""
        return np.exp(self._log_sf_hf(np.asarray(x, dtype=float))[1])

    @keeps_query_shape
    def df(self, x: npt.ArrayLike) -> npt.NDArray:
        """The density of the failure age at ``x`` given the readings and
        survival to ``age``: ``hf(x) sf(x)``, so ``hf(age)`` at ``age``
        itself, and 0 before it."""
        log_sf, log_hf = self._log_sf_hf(np.asarray(x, dtype=float))
        return np.exp(log_sf + log_hf)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """The age by which the item has failed with probability ``p``,
        given it was running at ``age``: ``age`` for ``p = 0``, ``inf``
        for 1 and where the survival never falls to ``1 - p`` (a path
        that falls away can leave a chance of never failing), ``nan``
        with a warning outside [0, 1]."""
        p = np.asarray(p, dtype=float)
        p = np.where(warn_outside_unit_interval(p), np.nan, p)
        out = np.full(p.shape, np.nan)
        if self._missing:
            return out
        ok = np.isfinite(p)
        out[ok & (p <= 0)] = self.age
        out[ok & (p >= 1)] = np.inf
        inner = np.flatnonzero(ok & (p > 0) & (p < 1))
        if inner.size:
            out[inner] = self._solve(np.log1p(-p[inner]))
        return out

    def _solve(self, target: npt.NDArray) -> npt.NDArray:
        """The ages at which ``log sf`` falls to ``target`` (each below
        0), ``inf`` where it does not: a chance of failing that the item
        does not reach by the last age of the grid is looked for past it
        only where it is within its chance of ever failing."""
        out = self._solve_on(target, _GRID, _SCALE)
        beyond = np.flatnonzero(np.isinf(out))
        if beyond.size:
            beyond = beyond[target[beyond] > self._log_never]
        if beyond.size:
            out[beyond] = self._solve_on(target[beyond], _FAR_GRID, 0)
        return out

    def _solve_on(
        self, target: npt.NDArray, multiples: npt.NDArray, first: int
    ) -> npt.NDArray:
        """The ages at which ``log sf`` falls to ``target``, ``inf`` where
        that is past the last of the ages ``multiples`` of ``alpha`` from
        now: bracketed on them, from the place ``first``, then by Newton
        steps on ``log sf``, whose derivative is ``-hf``, kept inside the
        bracket (bisection where a step leaves it)."""
        u = self.age
        alpha = self.model._scale()
        grid = u + alpha * multiples
        # the first grid age at or below each target, by halving: from the
        # scale, and only past it from the last age, as the integrals there
        # take the longest
        known = {-1: 0.0}
        k_lo = np.full(target.size, -1)
        k_hi = np.full(target.size, grid.size)
        never = np.zeros(target.size, dtype=bool)
        ask = np.full(target.size, first)
        while True:
            open_ = (k_hi - k_lo > 1) & ~never
            if not open_.any():
                break
            new = np.setdiff1d(ask[open_], list(known))
            if new.size:
                found = self._log_sf_hf(grid[new], hazard=False)[0]
                known.update(zip(new.tolist(), found))
            value = np.array([known[int(j)] for j in ask])
            below = value <= target
            never |= open_ & ~below & (ask == grid.size - 1)
            k_hi = np.where(open_ & below, ask, k_hi)
            k_lo = np.where(open_ & ~below, ask, k_lo)
            ask = np.where(
                k_hi == grid.size, grid.size - 1, (k_lo + k_hi) // 2
            )
        k_hi = np.where(never, grid.size - 1, k_hi)
        hi = grid[k_hi]
        lo = np.where(k_lo >= 0, grid[k_lo], u)
        f_lo, f_hi = (
            np.array([known[int(j)] for j in k]) for k in (k_lo, k_hi)
        )
        # a start between them, by linear interpolation of log sf
        with np.errstate(all="ignore"):
            frac = (f_lo - target) / (f_lo - f_hi)
        frac = np.where(np.isfinite(frac), np.clip(frac, 0.0, 1.0), 0.5)
        t = lo + frac * (hi - lo)
        active = np.asarray(~never)
        for _ in range(_STEPS):
            if not active.any():
                break
            idx = np.flatnonzero(active)
            f, log_h = self._log_sf_hf(t[idx])
            gap = f - target[idx]
            done = np.abs(gap) <= np.maximum(
                _QF_TOL * np.abs(target[idx]), _QF_FLOOR
            )
            # narrow the bracket: log sf falls with age
            lo[idx] = np.where(gap > 0, t[idx], lo[idx])
            hi[idx] = np.where(gap > 0, hi[idx], t[idx])
            with np.errstate(all="ignore"):
                step = t[idx] + gap / np.exp(log_h)
            inside = np.isfinite(step) & (step > lo[idx]) & (step < hi[idx])
            t[idx] = np.where(
                done, t[idx], np.where(inside, step, 0.5 * (lo[idx] + hi[idx]))
            )
            active[idx[done]] = False
        return np.where(never, np.inf, t)

    def mean(self, tau: float | None = None) -> float:
        r"""
        The expected failure age given the readings and survival to
        ``age`` (``u``): ``u`` plus the expected remaining life,

        .. math::
            E[T \mid T > u, y] = u + \int_u^\infty
            P(T > t \mid T > u, y)\, dt ,

        or, with ``tau``, the restricted mean :math:`E[\min(T, \tau)
        \mid T > u, y]`, the same integral to ``tau``.

        In words: the area under the item's survival curve from now on,
        added to its age now. A path whose varying parameters can carry
        the marker away from failure (a straight line whose slope may be
        negative, say) leaves a chance, however small, that the item never
        fails, and then the mean is infinite: where that chance,
        ``sf(inf)``, is above 1e-12, ``mean()`` returns ``inf`` and warns,
        giving it; ``mean(tau)`` and :meth:`qf` are finite there.

        The integral is taken on ``t = u + a e^w`` (``a`` the model's
        ``alpha``) by Simpson's rule in ``w`` (steps of at most 1/32 from
        ``e^w = 1e-12``), stopping where the survival has fallen below
        1e-17 or what is left adds nothing. ``nan`` where a covariate is
        missing, and with a warning where the item fails in the end but may
        take more than 1e30 times ``alpha`` to.

        Parameters
        ----------
        tau : float, optional
            An age past ``age``: the restricted mean to it. ``None`` (the
            default) for the mean.

        Returns
        -------
        float
            The expected failure age (since new, as the model's ages).
        """
        import warnings

        from surpyval.utils.warnings import caller_stacklevel

        if self._missing:
            return float("nan")
        u = self.age
        a = self.model._scale()
        w_lo = np.log(1e-12)
        if tau is not None:
            tau = float(tau)
            if not np.isfinite(tau) or tau < u:
                raise ValueError(
                    f"tau is an age at or after the age now, {u:g}; got "
                    f"{tau:g}. Leave it out for the mean."
                )
            if tau == u:
                return u
            w_hi = np.log((tau - u) / a)
            if w_hi <= w_lo:
                return tau
        else:
            w_hi = np.log(1e3)
        n = max(int(np.ceil((w_hi - w_lo) * 16.0)) * 2, 2)
        w_all = np.linspace(w_lo, w_hi, n + 1)
        h = float(w_all[1] - w_all[0])
        floor = np.log(1e-17)
        never = 0.0
        if tau is None:
            # (first: with a survival that levels off no other age matters)
            far = np.array([u + a * np.exp(w_hi)])
            last = self._log_sf_hf(far, hazard=False)[0][0]
            if last > np.log(1e-12):
                never = float(np.exp(self._log_never))
                if never > 1e-12:
                    warnings.warn(
                        "The mean failure age is infinite: the item's "
                        f"survival levels off at about {never:.3g}, the "
                        "chance that its path never brings it to fail. Give "
                        "tau for the restricted mean to an age, or use qf "
                        "for the quantiles.",
                        UserWarning,
                        stacklevel=caller_stacklevel(),
                    )
                    return float("inf")
                # it fails in the end, but may take many times alpha to: to
                # where what is left adds nothing, however small the
                # survival is by then
                floor = -np.inf
                w_all = w_lo + h * np.arange(int(np.log(1e42) / h) + 1)
        parts = []
        so_far = 0.0
        # in blocks, stopping once the survival is below the floor: ages
        # far past it are not asked about
        for first in range(0, w_all.size, 128):
            w = w_all[first : first + 128]
            log_sf, _ = self._log_sf_hf(u + a * np.exp(w), hazard=False)
            parts.append((np.exp(log_sf + w) - never * np.exp(w)) * a)
            so_far += float(np.sum(parts[-1]))
            if log_sf[-1] < floor or parts[-1][-1] < 1e-15 * so_far:
                break
        else:
            if tau is None and last > np.log(1e-12):
                warnings.warn(
                    "The mean failure age could not be worked out (nan): "
                    "the item fails in the end, but the items like it "
                    "differ so much in their hazard that it may take more "
                    f"than 1e30 times alpha, {a:g}. Give tau for the "
                    "restricted mean to an age, or use qf for the "
                    "quantiles.",
                    UserWarning,
                    stacklevel=caller_stacklevel(),
                )
                return float("nan")
        terms = np.concatenate(parts)
        if terms.size % 2 == 0:
            # (stopped past the floor: what is left is below it)
            terms = np.append(terms, 0.0)
        # Simpson's rule: exact to h^4 where tau cuts the integrand off
        weights = np.ones(terms.size)
        weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0
        area = h / 3.0 * float(np.sum(weights * terms))
        # the part below e^w = 1e-12, where the survival is 1
        return float(u + area + 1e-12 * a)

    def remaining_life(self, p: npt.ArrayLike = 0.5) -> Any:
        """
        The remaining life from ``age`` that the item outlives with
        probability ``1 - p``: ``qf(p) - age``. The default is the median
        remaining life; ``remaining_life([0.05, 0.5, 0.95])`` gives it
        with a 90% prediction interval (of the item's life, at the fitted
        parameters: :meth:`cb` bounds the survival for the parameters'
        uncertainty).
        """
        return self.qf(p) - self.age

    # -- failure modes -----------------------------------------------------

    @property
    def modes(self) -> list | None:
        """The model's failure modes, ``None`` for a model of one way of
        failing."""
        causes = getattr(self.model, "causes", None)
        return None if causes is None else list(causes)

    def _cif_all(self, x: npt.NDArray) -> npt.NDArray:
        """Every mode's chance of failing by it by each age of the flat
        ``x``, ``(n_modes, x.size)``: 0 up to ``age``, ``nan`` for ``nan``
        (and every age where a covariate is missing)."""
        return self.model._cif_values(x, *self._args)

    @keeps_query_shape
    def cif(self, x: npt.ArrayLike, mode: Any = None) -> npt.NDArray:
        """
        The chance that the item fails by the failure mode ``mode`` by
        age ``x``, given its readings so far and that it was running at
        ``age`` (0 up to ``age``): the mode's cumulative incidence from
        now. ``mode=None`` is the chance of failing by any mode, ``ff``.
        The modes' chances and ``sf`` add to 1 at every age. At an
        infinite age it is the chance of ever failing by the mode.

        It is the expectation, over the item's path parameters given its
        readings and its survival to ``age``, of the chance of failing by
        that mode before any other, ``int_age^x h_k(s) S(s) ds /
        S(age)``. It is computed as the chance of failing at all by ``x``
        (``ff(x)``) times the mode's share, the share taken at each node
        of that average, inside the integral over age, so that the
        result is that expectation and the modes add to ``ff``.

        Parameters
        ----------
        x : array_like
            The ages (since new, as the model's).
        mode : optional
            One of the model's failure modes (:attr:`modes`), or ``None``
            for any.
        """
        x = np.asarray(x, dtype=float)
        k = self.model._check_mode(mode)
        if k is None:
            return self.ff(x)
        return self._cif_all(x)[k]

    @keeps_query_shape
    def total_cif(self, x: npt.ArrayLike) -> npt.NDArray:
        """The chance of failing by any mode by age ``x``: the modes'
        :meth:`cif` added up, which is ``ff(x)``, ``1 - sf(x)``."""
        return self.ff(np.asarray(x, dtype=float))

    # -- uncertainty -------------------------------------------------------

    @refuses_arguments(
        method="The bounds are Wald's, by the delta method. For others, draw "
        "parameters from covariance() and predict with with_params(params)."
    )
    def cb(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        mode: Any = None,
    ) -> npt.NDArray:
        """
        Wald confidence bounds on the item's conditional ``sf``, ``ff``,
        ``Hf`` or, with failure modes, chance of failing by ``mode``
        (``on="cif"``) at ages ``x``, from the parameters' covariance:
        the delta method on ``log(-log sf)`` (on ``log(-log(1 - cif))``
        for a mode), as :meth:`JointModel.cb
        <surpyval.univariate.joint.joint_model.JointModel.cb>`, which it
        is (``Hf`` is ``-log`` of the bounds on ``sf``). Up to ``age``
        the bounds are the estimate. Each mode's bounds are its own
        (pointwise, one mode at a time): the modes' upper bounds need not
        add up to the upper bound on ``ff``.

        Parameters
        ----------
        x : array_like
            The ages.
        on : {'sf', 'ff', 'Hf', 'cif'}, optional
            The function bounded (``'R'`` and ``'F'`` are ``'sf'`` and
            ``'ff'``). Default ``'sf'``.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Default ``'two-sided'``, ``[lower, upper]`` on a last axis.
        mode : optional
            With ``on='cif'``, the failure mode (:attr:`modes`); ``None``
            for any (``'ff'``).
        """
        check_option("on", on, ("sf", "R", "ff", "F", "Hf", "cif"))
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        Z, markers, given = self._args
        if on == "cif":
            return self.model.cb(
                x,
                Z,
                markers,
                given,
                on="cif",
                alpha_ci=alpha_ci,
                bound=bound,
                mode=mode,
            )
        if mode is not None:
            raise ValueError(
                "'mode' is for the chance of failing by a mode, on='cif'; "
                f"got on={on!r}."
            )
        if on != "Hf":
            return self.model.cb(
                x,
                Z,
                markers,
                given,
                on=on,
                alpha_ci=alpha_ci,
                bound=bound,
            )
        # an upper bound on Hf is a lower one on sf
        flipped = {
            "two-sided": "two-sided",
            "lower": "upper",
            "upper": "lower",
        }
        from surpyval._likelihood_ratio.check import bound_as_asked

        with bound_as_asked(bound):
            sf = self.model.cb(
                x,
                Z,
                markers,
                given,
                on="sf",
                alpha_ci=alpha_ci,
                bound=flipped[bound],
            )
        with np.errstate(divide="ignore"):
            out = 0.0 - np.log(sf)
        return out[..., ::-1] if bound == "two-sided" else out

    # -- the marker --------------------------------------------------------

    def marker(self, x: npt.ArrayLike, name: Any = None) -> Any:
        """The mean of the item's true (noise-free) marker at ages ``x``,
        given its readings and survival to ``age``: its smoothed path up
        to ``age``, and beyond it the path projected (not conditioned on
        surviving to ``x``). The ages are finite, 0 or more. With several
        markers, of the marker ``name`` (given every marker's readings)."""
        x_arr = np.asarray(x, dtype=float)
        mean, _ = self._moments(x_arr, name)
        return mean.reshape(x_arr.shape)[()]

    def _marker_name(self, name: Any) -> Any:
        """The marker ``name`` checked (``None`` for a model of one)."""
        names = getattr(self.model, "markers", None)
        if names is None:
            if name is not None:
                raise ValueError(
                    "This model has one marker: leave 'name' out."
                )
            return None
        if name is None and len(names) == 1:
            return names[0]
        if name not in names:
            raise ValueError(
                "With several markers, name the one whose path to give, "
                f"name= one of {list(names)!r}; got {name!r}."
            )
        return name

    def marker_interval(
        self, x: npt.ArrayLike, alpha_ci: float = 0.05, name: Any = None
    ) -> npt.NDArray:
        """An equal-tailed ``1 - alpha_ci`` interval for the item's true
        marker at ages ``x``, mean plus or minus a normal quantile of its
        standard deviation, at the fitted parameters: ``[lower, upper]``
        on a last axis. It is the spread of the item's own path, not of a
        new reading (which adds the noise, ``sd_noise``), and for a path
        not linear in its parameters a normal approximation. With
        several markers, of the marker ``name``."""
        check_alpha_ci(alpha_ci)
        x_arr = np.asarray(x, dtype=float)
        mean, sd = self._moments(x_arr, name)
        q = norm.ppf(1 - alpha_ci / 2)
        out = np.stack([mean - q * sd, mean + q * sd], axis=-1)
        return out.reshape(x_arr.shape + (2,))

    def _moments(
        self, x: npt.NDArray, name: Any = None
    ) -> tuple[npt.NDArray, npt.NDArray]:
        name = self._marker_name(name)
        flat = np.atleast_1d(x).ravel()
        if np.any(flat < 0):
            raise ValueError(
                f"'x' holds the age {flat[flat < 0][0]:g}: an item's marker "
                "starts at age 0. Give ages of 0 or more."
            )
        if np.any(np.isposinf(flat)):
            raise ValueError(
                "'x' holds an infinite age, where a marker need not settle "
                "on a value. Give finite ages."
            )
        if self._missing:
            return np.full(flat.shape, np.nan), np.full(flat.shape, np.nan)
        safe = np.where(np.isfinite(flat), flat, 0.0)
        if name is None:
            mean, sd = self.model._marker_moments(
                safe, self.covariates, self._ages, self._values, self.age
            )
        else:
            mean, sd = self.model._marker_moments(
                safe,
                self.covariates,
                self._ages,
                self._values,
                self.age,
                marker=name,
            )
        bad = ~np.isfinite(flat)
        return np.where(bad, np.nan, mean), np.where(bad, np.nan, sd)

    # -- draws -------------------------------------------------------------

    def random(
        self,
        size: int,
        random_state: int | np.random.Generator | None = None,
    ) -> npt.NDArray:
        """
        Failure ages drawn from the prediction (each after ``age``; ``inf``
        for a draw beyond where the survival stops falling), by the
        quantile function of uniform draws.

        Parameters
        ----------
        size : int
            The number of draws.
        random_state : int or numpy.random.Generator, optional
            ``None`` (the default) draws from numpy's global generator,
            so ``np.random.seed`` reproduces it; an int or a generator
            gives a stream of its own.
        """
        rng = as_generator(random_state)
        return np.asarray(self.qf(rng.uniform(size=int(size))), dtype=float)

    def _n_readings(self) -> int:
        if getattr(self.model, "markers", None) is None:
            return len(self.markers)
        return sum(len(r) for r in self.markers.values())

    # -- serialisation -----------------------------------------------------

    def _default_grid(self, size: int) -> npt.NDArray:
        """Ages from ``age`` to about the 0.99 quantile (the 0.9 one, or
        ten scales on, where the survival stops falling short of it)."""
        end = np.nan
        for p in _GRID_ENDS:
            q = float(self.qf(p))
            if np.isfinite(q) and q > self.age:
                end = q
                break
        if not np.isfinite(end):
            end = self.age + 10.0 * self.model._scale()
        return np.linspace(self.age, end, size)

    def to_dict(
        self, x: npt.ArrayLike | None = None, alpha_ci: float = 0.05
    ) -> dict:
        """
        The prediction as a dict of native Python values, strict JSON, for
        a report or a chart: an infinite or missing number is ``None``,
        and recorded under ``"non_finite"`` (as every SurPyval
        ``to_dict`` does).

        Parameters
        ----------
        x : array_like, optional
            The ages to evaluate the functions at. The default is 101
            ages from ``age`` to about the 0.99 quantile.
        alpha_ci : float, optional
            The total tail probability of the two-sided bounds on ``sf``
            and of the marker's interval. Default 0.05.

        Returns
        -------
        dict
            ``age``; ``covariates``, ``{name: value}``; ``markers``, the
            readings as ``[age, value]`` pairs; ``alpha_ci``; ``x``, the
            ages; ``sf``, ``ff`` and ``hf`` at them; ``sf_lower`` and
            ``sf_upper``, the Wald bounds of :meth:`cb` (``None`` where
            the model has no covariance); ``remaining_life``, ``{"p":
            [0.1, 0.5, 0.9], "life": [...]}``; ``cif``, with failure
            modes each mode's chance of failing by it by each age and
            its Wald bounds, ``{mode: {"estimate", "lower", "upper"}}``
            (``None`` for a model of one way of failing); and
            ``marker``, the item's path from its first reading (or
            ``age``) to the last age,
            ``{"x", "mean", "lower", "upper"}``; and ``how``, how the
            model was fitted (``"two-stage"`` for the approximate
            estimate, whose bounds are too narrow).

        Examples
        --------
        >>> import json
        >>> import numpy as np
        >>> from surpyval import ItemLifetime, SurpyvalData, WeibullJointPH
        >>> rng = np.random.default_rng(3)
        >>> items = []
        >>> for k in range(60):
        ...     start, rate = rng.normal(2.0, 0.4), rng.normal(0.02, 0.005)
        ...     life = 100 * rng.weibull(2.0) * np.exp(-0.9 * (start - 2))
        ...     end = min(life, 120.0)
        ...     ages = np.arange(0.0, end, 10.0)
        ...     y = start + rate * ages + rng.normal(0, 0.2, ages.size)
        ...     outcome = "observed" if life < 120 else "right_censored"
        ...     items.append(
        ...         ItemLifetime(k, **{outcome: end},
        ...                      markers=dict(zip(ages, y)))
        ...     )
        >>> model = WeibullJointPH.fit(SurpyvalData.from_items(items))
        >>> pred = model.predict(markers={0: 2.1, 20: 2.5, 40: 3.0}, given=40)
        >>> d = pred.to_dict()
        >>> d["age"], d["markers"][-1], len(d["x"])
        (40.0, [40.0, 3.0], 101)
        >>> isinstance(json.dumps(d, allow_nan=False), str)
        True
        """
        from surpyval.serialisation import encode_non_finite

        check_alpha_ci(alpha_ci)
        if x is None:
            grid = self._default_grid(101)
        else:
            grid = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        sf_lower: Any = None
        sf_upper: Any = None
        if not self._missing:
            try:
                band = np.asarray(
                    self.cb(grid, on="sf", alpha_ci=alpha_ci), dtype=float
                )
            except (ValueError, NotImplementedError, np.linalg.LinAlgError):
                band = None
            if band is not None and np.isfinite(band).any():
                sf_lower, sf_upper = band[:, 0], band[:, 1]
        marker_names = getattr(self.model, "markers", None)
        every = (
            np.concatenate(self._ages)
            if marker_names is not None
            else self._ages
        )
        start = min([self.age, *np.asarray(every).tolist()])
        finite = grid[np.isfinite(grid)]
        stop = float(finite.max()) if finite.size else self.age
        path = np.linspace(start, max(stop, start), 101)
        p = np.array(_REMAINING_P)
        names = list(getattr(self.model, "feature_names", None) or [])
        z = np.atleast_1d(np.asarray(self.covariates, dtype=float)).ravel()
        if len(names) == z.size:
            covariates: Any = dict(zip(names, z.tolist()))
        else:
            covariates = z.tolist()
        out: dict = {
            "result": type(self).__name__,
            "how": self.model.how,
            "age": self.age,
            "covariates": covariates,
            "markers": (
                [[float(a), to_json(v)] for a, v in self.markers.items()]
                if marker_names is None
                else {
                    str(name): [
                        [float(a), to_json(v)] for a, v in readings.items()
                    ]
                    for name, readings in self.markers.items()
                }
            ),
            "alpha_ci": float(alpha_ci),
            "x": grid,
            "sf": np.asarray(self.sf(grid), dtype=float),
            "ff": np.asarray(self.ff(grid), dtype=float),
            "hf": np.asarray(self.hf(grid), dtype=float),
            "sf_lower": sf_lower,
            "sf_upper": sf_upper,
            "remaining_life": {
                "p": p,
                "life": np.asarray(self.remaining_life(p), dtype=float),
            },
            "cif": self._cif_entry(grid, alpha_ci),
            "marker": (
                self._marker_entry(path, alpha_ci, None)
                if marker_names is None
                else {
                    str(name): self._marker_entry(path, alpha_ci, name)
                    for name in marker_names
                }
            ),
        }
        return encode_non_finite(out)

    def _cif_entry(self, grid: npt.NDArray, alpha_ci: float) -> Any:
        """``to_dict``'s ``cif``: each failure mode's chance by each age
        of ``grid`` with its Wald bounds (``None`` where the model has no
        covariance), ``{mode: {"estimate", "lower", "upper"}}``; ``None``
        for a model of one way of failing."""
        if self.modes is None:
            return None
        every = self._cif_all(grid)
        out: dict = {}
        for k, mode in enumerate(self.modes):
            lower: Any = None
            upper: Any = None
            if not self._missing:
                try:
                    band = np.asarray(
                        self.cb(grid, on="cif", alpha_ci=alpha_ci, mode=mode),
                        dtype=float,
                    )
                except (
                    ValueError,
                    NotImplementedError,
                    np.linalg.LinAlgError,
                ):
                    band = None
                if band is not None and np.isfinite(band).any():
                    lower, upper = band[:, 0], band[:, 1]
            out[str(mode)] = {
                "estimate": every[k],
                "lower": lower,
                "upper": upper,
            }
        return out

    def _marker_entry(
        self, path: npt.NDArray, alpha_ci: float, name: Any
    ) -> dict:
        """``to_dict``'s ``marker``: the item's path (of marker ``name``)
        and its interval along ``path``."""
        interval = self.marker_interval(path, alpha_ci=alpha_ci, name=name)
        return {
            "x": path,
            "mean": np.asarray(self.marker(path, name), dtype=float),
            "lower": interval[:, 0],
            "upper": interval[:, 1],
        }

    def __repr__(self) -> str:
        median = float(self.remaining_life(0.5))
        out = (
            "Dynamic prediction of a joint model\n"
            "===================================\n"
            f"Age now             : {self.age:.6g}\n"
            f"Readings            : {self._n_readings()}\n"
            f"Median life left    : {median:.6g}"
        )
        if self.model.how == "two-stage":
            out += (
                "\nModel               : two-stage fit (approximate; its "
                "bounds are too narrow)"
            )
        return out
