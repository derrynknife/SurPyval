r"""Whether a unit's readings have a best path, and whether the path fitted
to them is it. Paths are fitted by least squares: the readings ``y`` at the
times ``x`` are a point in space, a path model is a surface in it, and the
best path is the nearest point of the surface. A surface that is not closed
can have none.

*Linear in the parameters* (linear, logarithmic, Lloyd-Lipow, quadratic, a
spline): a flat. There is always a nearest point, which least squares gives
exactly, and the parameters are the only ones that reach it where the columns
of the design are independent: with readings at as many times as there are
parameters (Vandermonde), but for a spline, whose knots need readings about
them.

*One parameter that is not linear.* Given it, ``c``, the other parameters
are linear, and what is left is a direction ``v(c)`` (for the offset
exponential, with the mean taken out of ``v`` and of ``y``). The sum of
squares is ``|y|^2 sin^2`` of the angle between ``y`` and ``v(c)``, and that
angle changes no faster with ``c`` than ``v``'s direction turns:

- *exponential* ``v = exp(c x)`` and *power* ``v = x^c = exp(c log x)``: by
  the standard deviation of ``x`` (or ``log x``) under some weights, at most
  half of its range ``R``;
- *Michaelis-Menten* ``v = x / (b + x)``, ``c = log b``, ``b > 0``: by the
  standard deviation of ``b / (b + x)``, at most half of its range, which is
  at most ``(r - 1) / (r + 1)`` with ``r`` the root of the largest time over
  the least;
- *offset exponential* ``v = exp(c x)`` about its mean: by ``R``. (The part
  of ``dv/dc = x v`` that is not on the plane of ``1`` and ``v`` is no
  longer than ``(w log(w / m) - w + m) / c``, ``w`` the values of ``v`` and
  ``m`` their mean; each is at most ``|w - m| |log(w / m)| / |c|``, and
  ``|log(w / m)|`` is at most ``|c| R``; and ``v`` about its mean has the
  length of ``w - m``.)

So one angle bounds all those near it, and a few thousand of them all ``c`` up
to some far ones, beyond which ``v`` is as near as is asked to its limit: the
last reading's time alone, or the first's (exponential, power, offset), or a
constant or a line through 0 (Michaelis-Menten). The limits are no paths of the
model.

1. Readings above 0 at two times or more always have a best exponential, and a
   best power path: from the limit where the path is at the last reading alone
   and 0 before it, letting the others rise a little (all are above 0) comes
   nearer, whatever they are; and so at the first.
2. There is a best Michaelis-Menten path with ``b > 0``, or offset
   exponential, where one is nearer than every limit; for the offset
   exponential also the straight line, which it tends to as ``c`` goes to 0.
   Else there is none, or it is not known. Both do happen: no such path is as
   near as the line through 0 to the readings 1, 2.1, 3.3 at the times 1, 2,
   3; and an offset exponential rises or falls all the way, so that a peak (1,
   3, 1) is fitted best by the steps (2, 2, 1) and (1, 2, 2), which it only
   tends to.

Readings within about 1e-5 of a path (as a share of their size) leave too few
digits to tell it from its neighbours: of them 1 is all that is proven.

Of a Michaelis-Menten path only ``b > 0`` is spoken of. The formula takes
``b <= 0`` too, with a pole at ``-b``, and least squares may end there, on
readings that rise ever faster, say: nothing is said of such a path.

*Gompertz*: two parameters that are not linear. Not known. Its surface is not
closed either: an exponential path is a limit of it.

The population of the paths
---------------------------
``population_method="reml"`` fits a mixed model: ``y_i = X_i theta_i`` and
noise, ``theta_i ~ Normal(D_i gamma, Sigma)``, of ``N`` units. Split each
unit's readings into its least-squares ``theta``, whose law is ``Normal(D_i
gamma, Sigma + s2 G_i)`` with ``G_i`` the inverse of ``X_i'X_i``, and what is
left, whose sum of squares ``R`` over all units, on ``f`` degrees of freedom,
has the law of ``s2`` times a chi-square. Twice the negative log-likelihood
is ``f log s2 + R / s2`` and that of the ``theta``.

If ``R`` is above 0 there is a highest point, with ``Sigma`` in the closed
cone of covariances, a spread of 0 included (the fit refuses ``R = 0``, where
there is none). ``s2`` near 0: the second part falls no faster than a
multiple of ``log s2``, and ``R / s2`` outweighs it. ``s2`` above a level:
``Sigma + s2 G_i`` is above a fixed matrix, so the second part is bounded
below, and it rises with the logs of ``s2`` and of ``Sigma``'s largest
eigenvalue, as there are more units than coefficients for each parameter. Of
a path that is not linear this holds of its last linearisation alone. Whether
the point found is the highest is open: such a likelihood can have two peaks.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .path_models import (
    ExponentialPath_,
    MichaelisMentenPath_,
    OffsetExponentialPath_,
    PathModel,
    PowerPath_,
)

Array = npt.NDArray

#: The rounding allowed for in an angle.
_ULP = 64.0 * float(np.finfo(float).eps)
#: The most cells looked at.
_CELLS = 400_000


def _ours(model: Any) -> bool:
    """Whether ``model`` is one of the package's paths: one of the user's
    own, made from one of them or not, can be of any shape."""
    return type(model).__module__ == PathModel.__module__


class Answer(NamedTuple):
    """What is known of one unit's path."""

    #: Whether there is a best path: ``True``, ``False`` (proven to have
    #: none) or ``None``, with why.
    exists: "bool | None"
    why: str = ""
    #: Whether its parameters are the only ones (``None``: not known).
    unique: "bool | None" = None
    #: The most that a path can be better, ``n / 2`` times the log of the
    #: ratio of the sums of squares (the log-likelihood of normal noise of
    #: unknown spread); ``None`` where that is not proven to be 1e-6 or less.
    short_by: "float | None" = None

    @property
    def reached(self) -> bool:
        """Whether the path is proven to be the best."""
        return self.short_by is not None


class _Curve:
    """The directions ``v(c)`` of a model, one unit's readings, and the
    angles between them."""

    def __init__(self, model: PathModel, x: Array, y: Array) -> None:
        self.centred = isinstance(model, OffsetExponentialPath_)
        self.saturates = isinstance(model, MichaelisMentenPath_)
        if self.saturates:
            self.u = x
            r = float(np.sqrt(x.max() / x.min()))
            self.speed = 0.5 * (r - 1) / (r + 1)
        else:
            self.u = np.log(x) if isinstance(model, PowerPath_) else x
            across = float(np.ptp(self.u))
            self.speed = across if self.centred else 0.5 * across
        self.y = y - y.mean() if self.centred else y
        self.size = float(np.linalg.norm(self.y))

    def directions(self, c: Array) -> Array:
        """A unit vector for each ``c``."""
        if self.saturates:
            v = 1.0 / (1.0 + np.exp(c[:, None] - np.log(self.u)))
            v = v / v.max(axis=1, keepdims=True)
        else:
            # (from the time at which it is largest: times such as 2020 would
            # cost digits)
            largest = np.where(c > 0, self.u.max(), self.u.min())
            z = c[:, None] * (self.u - largest[:, None])
            if self.centred:
                # (from a base next to 1, so that small c keep their digits)
                v = np.expm1(z)
                line = self.u - self.u.mean()
                v = np.where(c[:, None] == 0, line, v)
                v = v - v.mean(axis=1, keepdims=True)
            else:
                v = np.exp(z)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def angles(self, v: Array) -> Array:
        """The angle between ``y`` and each line along ``v``."""
        along = v @ self.y
        off = self.y - along[:, None] * v
        return np.arctan2(np.linalg.norm(off, axis=1), np.abs(along))

    def ends(self) -> "list[tuple[float, float, float]]":
        """How far ``c`` has to go to be next to its limits: ``(c, the
        limit's angle, the most that the angles beyond c are off it)``, at
        each end."""
        n = len(self.u)
        out = []
        for sign in (-1.0, 1.0):
            if self.saturates:
                # v is constant (b = 0), or x (b infinite), but for a share
                # of b / the least time, or of the largest time / b
                far = np.ones(n) if sign < 0 else self.u
                edge = self.u.min() if sign < 0 else self.u.max()
                c = float(np.log(edge) + sign * np.log(1e10))
                slack = np.arcsin(1e-10)
            else:
                u = sign * self.u
                last = u == u.max()
                gap = float(u.max() - u[~last].max())
                far = last.astype(float)
                c = sign * np.log(1e10) / gap
                left = np.sqrt(float((~last).sum()))
                if self.centred:
                    far = far - far.mean()
                slack = np.arcsin(
                    min(1.0, 1e-10 * left / float(np.linalg.norm(far)))
                )
            angle = self.angles(far[None] / np.linalg.norm(far))[0]
            out.append((c, float(angle), float(slack)))
        return out


def _c_of(model: PathModel, params: Array) -> "float | None":
    """The parameter that is not linear."""
    if isinstance(model, MichaelisMentenPath_):
        return float(np.log(params[1])) if params[1] > 0 else None
    return float(params[-1])


def _one_parameter(
    model: PathModel, x: Array, y: Array, params: Array
) -> Answer:
    curve = _Curve(model, x, y)
    always = isinstance(model, (ExponentialPath_, PowerPath_))
    if not curve.size > 0:
        return Answer(None, "every reading is the same")
    residuals = y - model.path(x, *params)
    here = float(np.linalg.norm(residuals)) / curve.size
    n = len(y)
    at = _c_of(model, params)
    fitted = float(np.arcsin(min(here, 1.0)))
    if always and here <= 1e-12:
        # through every reading, to rounding: no path is nearer
        return Answer(True, short_by=0.0)
    if at is None or not (np.isfinite(at) and here < 1.0):
        # (a pole inside the times or beyond, not a path that saturates)
        return Answer(True if always else None, "b is not above 0")
    # the angle whose sum of squares is PROVEN_WITHIN / 2 below the fit's
    level = float(np.arcsin(here * np.exp(-0.5 * PROVEN_WITHIN / n)))
    low, high = curve.ends()
    for _, angle, slack in (low, high):
        if not angle - slack - _ULP > fitted:
            return Answer(
                True if always else None,
                "a limit of the path, which is no path of the model, fits "
                "as well as the path that was found",
            )
    if curve.centred:
        # the straight line, at c = 0, is a limit too
        line = float(curve.angles(curve.directions(np.zeros(1)))[0])
        if not fitted < line - _ULP:
            return Answer(
                None, "the straight line fits as well as the path found"
            )
    if here <= 1e-12:
        # through every reading, to rounding, and no limit is
        return Answer(True, short_by=0.0)
    looked = 0
    edges = np.unique(np.r_[np.linspace(low[0], high[0], 2049), at])
    edges = edges[(edges >= low[0]) & (edges <= high[0])]
    a, b = edges[:-1], edges[1:]
    least = np.inf
    while a.size:
        looked += a.size
        if looked > _CELLS:
            return Answer(True if always else None, "too many cells")
        middle = 0.5 * (a + b)
        angles = curve.angles(curve.directions(middle))
        floors = angles - curve.speed * 0.5 * (b - a) - _ULP
        done = floors >= level
        # (a cell that has shown a nearer path ends the search)
        if np.min(angles) < level - _ULP:
            return Answer(
                True if always else None, "a nearer path than that found"
            )
        if np.any(done):
            least = min(least, float(np.min(floors[done])))
        a, b, middle = a[~done], b[~done], middle[~done]
        if a.size and np.min(b - a) < 1e-15 * np.max(np.abs(np.r_[a, b])):
            return Answer(True if always else None, "rounding")
        a, b = np.r_[a, middle], np.r_[middle, b]
    lowest = min(np.sin(min(least, fitted)), here)
    short_by = max(n * float(np.log(here / lowest)), 0.0)
    return Answer(True, short_by=short_by)


def path_answer(
    model: PathModel, x: npt.ArrayLike, y: npt.ArrayLike, params: Any
) -> Answer:
    """What is known of the path ``params`` that ``model.fit(x, y)`` gave.

    Examples
    --------
    >>> from surpyval.degradation import ExponentialPath, LinearPath
    >>> from surpyval.degradation._path_proof import path_answer
    >>> x, y = [1.0, 2.0, 3.0, 5.0], [1.1, 1.9, 4.2, 14.0]
    >>> path_answer(LinearPath, x, y, LinearPath.fit(x, y))
    Answer(exists=True, why='', unique=True, short_by=0.0)
    >>> found = path_answer(ExponentialPath, x, y, ExponentialPath.fit(x, y))
    >>> found.exists, found.short_by < 1e-6
    (True, True)
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    params = np.asarray(params, dtype=float)
    if not _ours(model):
        return Answer(None, "a path of the user's own")
    if getattr(model, "linear_in_parameters", False):
        design = model.jacobian(x, *params)
        scale = np.linalg.norm(design, axis=0)
        if not (np.all(np.isfinite(design)) and np.all(np.isfinite(scale))):
            return Answer(None, "times too large to work with")
        rank = np.linalg.matrix_rank(design / np.where(scale > 0, scale, 1.0))
        only = bool(rank == design.shape[1])
        why = "" if only else "the readings leave a parameter free"
        return Answer(True, why, only, 0.0)
    known = (
        ExponentialPath_,
        PowerPath_,
        MichaelisMentenPath_,
        OffsetExponentialPath_,
    )
    if not isinstance(model, known):
        return Answer(None, "two or more parameters that are not linear")
    if np.unique(x).size < 2 + isinstance(model, OffsetExponentialPath_):
        return Answer(None, "readings at too few times")
    with np.errstate(all="ignore"):
        return _one_parameter(model, x, y, params)


def paths_of(model: Any) -> "list[Answer]":
    """What is known of the path of each unit of a fitted
    ``DegradationModel``, in the order of its ``units``. (A model whose
    stress speeds up the clock searches for the clock with the paths: not
    known.)"""
    if model.acceleration == "clock":
        return [Answer(None, "the clock is searched for too")] * len(
            model.units
        )
    out = []
    for unit, params in zip(model.units, model.path_params):
        mine = model.i == unit
        out.append(
            path_answer(model.path_model, model.x[mine], model.y[mine], params)
        )
    return out


def population_exists(model: Any) -> "tuple[bool | None, str]":
    """Whether the likelihood of the population of paths has a highest
    point: ``(True, "")`` or ``(None, why)``."""
    if model.population_method != "reml":
        return None, "the population is estimated by moments"
    if not _ours(model.path_model):
        return None, "a path of the user's own"
    if not model.path_model.linear_in_parameters or model.links is not None:
        return None, "the likelihood is that of a linearisation"
    if model.acceleration == "clock":
        return None, "the clock is searched for too"
    if len(model.units) < 2:
        return None, "one unit"
    # (the fit refuses readings that lie on every unit's path)
    return True, ""
