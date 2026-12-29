from __future__ import annotations

from typing import Any

import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    ParametricFitter,
    reject_structural_params,
)
from surpyval.utils.data_formats import xcnt_handler
from surpyval.utils.errors import NotAvailable
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.ways_out import refuses_arguments

from ..parametric import Parametric

#: What to do with a truncation bound, given as tl, tr or t.
_AS_CHECKS = (
    "It takes no truncation: give each bound as the check it is, c=1 at the "
    "left bound (the event had not yet happened) and c=-1 at the right bound "
    "(it already had)."
)


class ExactEventTime_(ParametricFitter):
    # How the parameters move with the time (rescale_time): T is a time.
    _time_roles = ("time",)

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=1,
            bounds=((None, None),),
            support=(-np.inf, np.inf),
            parameter_names=["T"],
            param_map={"T": 0},
            plot_x_scale="linear",
        )

    def sf(self, x: Numeric, T: Boxable) -> npt.NDArray:
        r"""Survival function: 1 before ``T`` and 0 from ``T`` on.

        Examples
        --------
        >>> from surpyval import ExactEventTime
        >>> ExactEventTime.sf([4., 5., 6.], 5.)
        array([1., 0., 0.])
        """
        out = (np.asarray(x) < T).astype(float)
        return out[()] if out.ndim == 0 else out

    def ff(self, x: Numeric, T: Boxable) -> npt.NDArray:
        r"""CDF: 0 before ``T`` and 1 from ``T`` on.

        Examples
        --------
        >>> from surpyval import ExactEventTime
        >>> ExactEventTime.ff([4., 5., 6.], 5.)
        array([0., 1., 1.])
        """
        out = (np.asarray(x) >= T).astype(float)
        return out[()] if out.ndim == 0 else out

    # ``df`` and ``hf`` do not exist for a point mass, and used to be
    # answered with ``inf``.
    #
    # All the probability sits at T, so the density is a Dirac delta:
    # zero everywhere, infinite at one point, integrating to one. There
    # is no function of x that represents it -- the old ``df`` returned
    # ``inf`` at T and 0 elsewhere, which integrates to ``inf``, not 1.
    # The hazard is the same delta divided by a survival that is zero
    # from T onwards, so it was ``inf`` at T *and everywhere after*.
    # Inherited ``log_df`` then computed ``log(inf) - inf`` and returned
    # ``nan``.
    #
    # Raising stops that at the call site. An ``inf`` does not: it
    # propagates into a plot, a likelihood or a mixture weight and
    # surfaces somewhere with no connection to the cause. Bernoulli
    # already omits all three for the same reason -- no time axis to
    # carry a density.
    #
    # ``sf``, ``ff``, ``Hf`` and ``qf`` are all well defined here and
    # are unaffected.
    def df(self, x: Numeric, T: Boxable) -> npt.NDArray:
        raise NotAvailable(
            "ExactEventTime has no density: all of its probability is a "
            "point mass at T, so the density is a Dirac delta rather than "
            "a function of x. Use sf, ff or Hf, which are step functions "
            "and well defined."
        )

    def hf(self, x: Numeric, T: Boxable) -> npt.NDArray:
        raise NotAvailable(
            "ExactEventTime has no hazard rate: its density is a Dirac "
            "delta at T and its survival is zero from T onwards, so the "
            "ratio is undefined at and after the event. Use Hf, which is "
            "well defined -- it steps from 0 to infinity at T."
        )

    def Hf(self, x: Numeric, T: Boxable) -> npt.NDArray:
        r"""Cumulative hazard :math:`-\ln R(x)`: 0 before ``T`` and
        infinite from ``T`` on.

        Examples
        --------
        >>> from surpyval import ExactEventTime
        >>> ExactEventTime.Hf([4., 5., 6.], 5.)
        array([ 0., inf, inf])
        """
        # -log R(x): zero while the item survives, infinite once the
        # event has certainly happened. Previously this returned hf,
        # which happened to be the same two values.
        x_arr = np.asarray(x)
        Hf = np.where(x_arr >= T, np.inf, 0.0)
        return Hf[()] if Hf.ndim == 0 else Hf

    def qf(self, u: Numeric, T: Boxable) -> Boxable:
        r"""Quantile function: :math:`T` for every :math:`u \in (0, 1)`.

        All the probability sits at ``T``, so the smallest ``x`` with
        :math:`F(x) \geq u` is ``T`` whatever ``u`` is. Unlike ``df`` and
        ``hf`` there is nothing undefined here -- a point mass has a
        perfectly good quantile, it is just a constant one.

        Examples
        --------
        >>> from surpyval import ExactEventTime
        >>> ExactEventTime.qf([0.1, 0.5, 0.9], 5.0)
        array([5., 5., 5.])
        """
        return np.ones_like(np.asarray(u, dtype=float)) * T

    def mean(self, T: Boxable) -> Boxable:
        r"""Mean of the distribution: :math:`E[X] = T`.

        Examples
        --------
        >>> from surpyval import ExactEventTime
        >>> ExactEventTime.mean(5.0)
        5.0
        """
        return T

    def moment(self, m: int, T: Boxable) -> Boxable:
        r"""m-th raw moment: :math:`E[X^m] = T^m`.

        Exact, where the inherited quadrature over a density would have
        had no density to integrate.

        Examples
        --------
        >>> from surpyval import ExactEventTime
        >>> ExactEventTime.moment(2, 5.0)
        25.0
        """
        return T**m

    def _var(self, T: Any) -> Any:
        return 0.0 * T

    def random(  # type: ignore[override]
        self,
        size: int | tuple[int, ...],
        T: Boxable,
        *,
        random_state: Any = None,
    ) -> npt.NDArray:
        """Every draw is ``T``: an array of shape ``size`` filled with it
        (``random_state`` is taken for a common signature; nothing is
        random)."""
        return np.ones(size) * T

    # Narrower than OptimisedFitMixin.fit by design, and no longer a
    # Liskov violation: ExactEventTime_ does not inherit that mixin,
    # so there is no wider fit above this one. The event time is
    # bracketed exactly by the censoring bounds, so there is nothing
    # for how, offset, zi or lfp to do.
    @refuses_arguments(tl=_AS_CHECKS, tr=_AS_CHECKS)
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
    ) -> Parametric:
        """
        Estimate the event time from "not yet" and "already" checks.

        Every ``T`` between the latest right-censored value (the event
        had not yet happened) and the earliest left-censored value (it
        already had) has likelihood one; the midpoint is returned.

        Parameters
        ----------
        x : array like
            The times at which the item was checked.
        c : array like, optional
            ``1`` where the event had not yet happened, ``-1`` where it
            already had. At least one of each is needed; an exactly
            observed value (``0``) raises, since then ``T`` is known (use
            :meth:`from_params`), and interval censoring is not
            supported.
        n : array like, optional
            Counts, accepted for the common signature (they do not change
            the estimate).
        t : array like, optional
            Truncation, in the common signature; a finite bound is
            refused. A unit watched from ``tl`` is a "not yet" check at
            ``tl``, and one in the data because its event had happened by
            ``tr`` an "already" check at ``tr``: give each as a row.

        Returns
        -------
        Parametric
            The fitted model, with ``params`` holding ``T``.

        Examples
        --------
        >>> from surpyval import ExactEventTime
        >>> ExactEventTime.fit([2, 3, 4, 5, 6], c=[1, 1, -1, -1, -1]).params
        array([3.5])
        """
        x, c, n, t = xcnt_handler(x=x, c=c, n=n, t=t)

        if 0 in c:
            raise ValueError(
                "Fully observed observations in the data (c == 0). If you "
                "have this data you know the failure time. Use the "
                "`from_params` method instead."
            )

        if 2 in c:
            raise NotAvailable(
                "ExactEventTime.fit does not take interval-censored data "
                "(c=2). Give each interval as the two checks it is: a row at "
                "its left end with c=1 (not yet happened) and a row at its "
                "right end with c=-1 (already happened)."
            )
        if np.isfinite(t).any():
            raise ValueError(
                f"ExactEventTime.fit does not take t. {_AS_CHECKS}"
            )

        # The estimator needs both a right-censored bound (below T) and a
        # left-censored bound (above T); raise informatively rather than an
        # opaque zero-size numpy reduction (#257).
        if not (c == 1).any() or not (c == -1).any():
            raise ValueError(
                "ExactEventTime needs at least one right-censored (c=1) and "
                "one left-censored (c=-1) observation to bracket the event "
                "time."
            )
        max_r = np.max(x[c == 1])
        min_l = np.min(x[c == -1])
        # "Not yet" at max_r and "already" at min_l bracket T only when
        # max_r < min_l. Otherwise the checks contradict each other and no
        # T has any likelihood; the midpoint of the reversed pair used to
        # be returned as if it were an estimate.
        if not max_r < min_l:
            raise ValueError(
                "The checks contradict each other: the event had not yet "
                f"happened at {max_r:g} (c=1) but had already happened at "
                f"{min_l:g} (c=-1). Every 'not yet' check must come before "
                "every 'already' check."
            )

        T = (max_r + min_l) / 2.0

        model = Parametric(self, "MLE", None, False, False, False)
        # The likelihood is 1, as large as it can be, across the whole
        # bracket
        model.maximum, model.maximum_gap = "verified", 0.0
        model.params = np.array([T])
        self._set_support(model, False)
        return model

    @takes_unit
    def from_params(
        self,
        params: npt.ArrayLike,
        gamma: Boxable | None = None,
        lfp_p: Boxable | None = None,
        f0: Boxable | None = None,
        hr: Boxable | None = None,
    ) -> Parametric:
        """Create an ExactEventTime model from the known event time.

        ``params`` is the event time, previously named ``T``. ``gamma``,
        ``lfp_p`` and ``f0`` are accepted so the signature matches
        :meth:`ParametricFitter.from_params`, and rejected.
        """
        reject_structural_params(self.name, gamma, lfp_p, f0, hr)
        model = Parametric(self, "from_params", None, False, False, False)
        # T given bare or as a one-element list, like every from_params
        model.params = np.atleast_1d(np.asarray(params, dtype=float)).ravel()
        self._set_support(model, False)
        return model


ExactEventTime: ExactEventTime_ = ExactEventTime_("ExactEventTime")
