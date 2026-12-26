"""The restricted mean life of a regression with a step baseline.

The survival curve of a semi-parametric regression (``CoxPH``,
``IntervalCoxPH``, ``ProportionalOdds``) is a step function that stops at the
last age the data reach. The area under it up to an age ``tau`` there or
before is a sum of rectangles; past it the curve is not known, so neither is
the area, nor the mean life.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.shapes import covariate_rows

from .life_at import _covariate_width


class StepRestrictedMeanMixin:
    """``rmst(tau, Z)`` for a regression whose ``sf`` is a step function
    moving at the ages :meth:`_curve_ages`."""

    def _curve_ages(self, **given: Any) -> tuple[npt.NDArray, float]:
        """The ages at which the curve can move, in order, and the last age
        that the data say anything of. ``given`` are the arguments of
        ``sf`` that choose the curve (a Cox model's ``stratum``)."""
        ages = np.asarray(getattr(self, "x"), dtype=float)
        return ages, float(ages[-1])

    def rmst(self, tau: float | None, Z: Any) -> dict:
        r"""
        Restricted mean survival time up to ``tau`` of a unit with
        covariates ``Z``: the expected time such a unit lives within the
        first ``tau`` of its life, the area under its predicted survival
        curve,

        .. math::
            \mu(\tau \mid Z) = \int_0^\tau S(t \mid Z)\, dt
            = E[\min(T, \tau) \mid Z].

        The curve is a step function, so the area is a sum of rectangles,
        exact. The curve stops at the last age the data reach, and a
        ``tau`` past it is refused where the curve is still above 0 there:
        the area beyond is not known (so the model has no mean life).

        There is no bound on it for this model. ``cb(x, Z)`` bounds the
        curve itself, and a parametric regression (``WeibullPH``) gives
        its ``rmst`` with an interval.

        Parameters
        ----------
        tau : scalar or None
            The horizon; ``None`` takes the last age the curve reaches.
        Z : array like or DataFrame
            One covariate row, or several (a result for each).

        Returns
        -------
        dict
            ``{"rmst", "tau"}``: a number for one row of ``Z``, an array
            (one entry per row) for several.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "prio"]].values, c=c)
        >>> model.rmst(52, [[0, 0], [0, 10]])["rmst"].round(2)
        array([47.13, 39.49])
        """
        return self._rmst(tau, Z)

    def _rmst(self, tau: float | None, Z: Any, **given: Any) -> dict:
        model: Any = self
        ages, last = self._curve_ages(**given)
        if ages.size and ages[0] < 0:
            raise ValueError(
                "The restricted mean is the area under the survival curve "
                "from age 0, and the ages this model was fitted to start "
                f"below it, at {ages[0]:g}."
            )
        end = last if tau is None else np.asarray(tau, dtype=float)
        if np.size(end) != 1 or not 0 <= float(np.ravel(end)[0]) < np.inf:
            raise ValueError(
                "'tau' must be one non-negative finite number (or None for "
                f"the last age the curve reaches, {last:g}); got {tau!r}. "
                "Call rmst once per horizon."
            )
        end = float(np.ravel(end)[0])
        rows = covariate_rows(model._prepare_Z(Z), _covariate_width(model))
        if end > last:
            at_last = np.atleast_2d(
                model.sf([last, end], rows, grid=True, **given)
            )
            left, there = at_last[:, 0], at_last[:, 1]
            # (a curve that has reached 0 has all of its area; one of
            # right-truncated data alone says nothing past the truncation)
            if (left > 0).any() or (np.isnan(there) > np.isnan(left)).any():
                where = (
                    f", where the survival is still {np.nanmax(left):.3g}"
                    if (left > 0).any()
                    else ""
                )
                raise ValueError(
                    f"tau = {end:g} is past the last age the curve reaches, "
                    f"{last:g}{where}: the area beyond it is not known. "
                    f"Use a tau at or below {last:g}, or a parametric "
                    "regression, WeibullPH.fit(x, Z).rmst(tau, Z), whose "
                    "curve goes on."
                )
        inside = np.unique(ages[(ages > 0) & (ages < end)])
        edges = np.concatenate([[0.0], inside, [end]])
        # (each step is held from the age it is reached at to the next one;
        # an event at age 0 has moved the first)
        heights = np.atleast_2d(model.sf(edges[:-1], rows, grid=True, **given))
        area = heights @ np.diff(edges)
        return {
            "rmst": float(area[0]) if area.size == 1 else area,
            "tau": end,
        }
