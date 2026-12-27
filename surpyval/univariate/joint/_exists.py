r"""What is known of whether a joint likelihood has a highest point.

No maximum
----------
1. *Hazard covariates that separate the items*, and *failure ages that one law
   reproduces*: :func:`~.joint_ph._refuse_no_maximum` and
   :func:`~.joint_ph._refuse_exact_ages`.
2. *A marker without noise* (:func:`refuse_noise_free`): every item's readings
   of it lie on a path of the model, with the parameters that do not vary
   between items the same for all (but for their covariates' shifts). Take
   those paths, any other parameter values and let ``sigma`` go to 0. An
   item's integral is at least its integrand's over the paths that miss each
   reading by at most ``sigma``: there the readings' density is at least a
   multiple of ``sigma^-n``, for ``n`` readings, the rest of the integrand is
   above a number that is above 0, and the paths fill a multiple of
   ``sigma^r``, ``r`` the rank of the varying parameters at its reading ages.
   So the likelihood grows as ``sigma`` to the power of minus the sum of ``n -
   r``, which is above 0 where some item has more readings than that. (Entry
   ages and right truncation only divide it by something below 1.) It is
   looked for in exact arithmetic, for paths that are polynomials of the age
   or of one over it.

A spread that goes to 0 is no such case: the covariance of the paths is in the
closed set of valid ones, whose edge is an answer (``joint_ph``'s
``_on_the_boundary``, ``_on_the_edge``).

What cannot run off
-------------------
*Only the lifetime's own parameters can run off*, where :func:`marker_held`
says so: with the logs of ``alpha`` and ``beta``, the hazard's coefficients
and the marker's effects inside any box, the likelihood goes to 0 as the
marker's parameters (the paths' means, shifts and covariance, the noise) leave
every closed and bounded set of valid ones with ``sigma`` above 0. So inside
the box there is a highest point.

Asked for are: a path linear in its parameters, a polynomial or a spline of the
age; no late entry nor right truncation; each marker's readings off every
such path (above); ``M > k``, with ``M`` the items whose readings determine
their varying parameters and are at least two (with several markers, one more
of each than its parameters) and ``k`` the others that failed at a known age;
means and shifts that the readings of those ``M`` determine; and, of several
markers, more readings of each than there are such failures.

- *An item's lifetime adds at most a multiple of* ``1 + |theta|``. A censored
  one adds at most 1. A failure adds ``h(T) exp(-H(T))``. The log of the hazard
  is, but for the baseline, linear in the path, and changes with the age no
  faster than a multiple ``B`` of ``1 + |theta|``; so just before ``T`` the
  hazard was not much below ``h(T)``, ``H(T)`` is at least a multiple of
  ``h(T) / (1 + B)``, and ``h exp(-c h / (1 + B))`` at most one of ``1 + B``.
  (The accelerated hazard is ``h0(A) psi(T)``, the effective age ``A`` at least
  a multiple of ``psi(T) / (1 + B)`` in the same way, and ``A^beta
  exp(-(A/alpha)^beta)`` is bounded. A failure of one mode among several is at
  most what it would be alone.)
- *An item of the* ``M``, ``n`` readings and ``q`` varying parameters, adds at
  most a multiple of ``sigma^-(n - q) |D + sigma^2 G|^(-1/2) (1 + sigma) (1 +
  |w|) exp(-|w|^2 / 2 - R / (2 sigma^2))``: ``R`` is the sum of squares about
  its own path, ``G`` the inverse of its cross-products, ``w`` the distance of
  its own path's parameters from their mean in the units of ``D + sigma^2 G``,
  and given its readings its parameters are within a multiple of ``sigma (1 +
  |w|)`` of its own path's. It falls as the largest eigenvalue ``v`` of ``D``
  to the power -1/2. Any other failure adds at most a multiple of ``sigma^-n
  (1 + |mean| + v^(1/2))``.
- So ``sigma`` to 0 is outweighed by ``exp(-R / (2 sigma^2))``, summed over the
  items; ``v`` to infinity by ``v^((k - M) / 2)``; the means by ``exp(-|w|^2 /
  2)``; and ``sigma`` to infinity, faster than ``v^(1/2)`` or with it, by
  ``sigma`` to minus the number of readings, which is above that of the
  failures.

Not known
---------
Whether the lifetime's parameters stay in some box. They need not: as the
marker's effect and ``beta`` grow together the hazard tends to a threshold,
at which an item fails for sure once its marker is there, and that limit,
which no hazard of the model reaches, can be above every one of them
(``tests/univariate/joint/test_joint_ends.py`` has such items; the fit looks
for that end and warns). So existence is not said to be proven of any joint
fit.

What a fit can claim
--------------------
The likelihood is computed, not known: the integral over the ages is settled
to 1e-6 in the log-likelihood, that over the paths to ``GRID_LOST`` at worst,
by the difference of two rules, which is an estimate of the error and no bound.
So "nowhere more than 1e-6 above the fit" cannot be said of the likelihood
itself, near the fit or far away, and a joint fit is never ``"verified"``.
If the error is at most ``e`` near the fit, and the computed log-likelihood is
lower than at the fit by more than ``2 e`` all round it at some distance, then
the likelihood itself has a peak within that distance: with ``e`` of 1e-6 that
is about 0.002 standard errors, with 0.01 about 0.2. That it is the highest
peak is open.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.degradation.path_models import (
    LinearPath_,
    LloydLipowPath_,
    PathModel,
    QuadraticPath_,
    SplinePath,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.no_maximum_proof import exactly

from ._likelihood import JointArrays, Layout

Array = npt.NDArray

#: How far from a path, as a share of their size, readings may be for the
#: exact arithmetic to be asked.
_NEAR = 1e-9

#: Why nothing is said of a path that a double cannot hold.
_TOO_LARGE = "ages or covariates too large to work with"


def _powers(model: PathModel) -> "list[Callable] | None":
    """The columns of the path in exact arithmetic (of a spline the straight
    ones: its bends at 0), or ``None``, as for a path of the user's own,
    made from one of these or not."""
    one: Callable = lambda t: Fraction(1)
    if type(model) in (LinearPath_, SplinePath):
        return [one, lambda t: t]
    if type(model) is QuadraticPath_:
        return [one, lambda t: t, lambda t: t * t]
    if type(model) is LloydLipowPath_:
        # a - b / t
        return [one, lambda t: -1 / t if t else None]
    return None


def _reduced(rows: list) -> list:
    """The rows ``[(columns, right side)]`` of a linear system in fractions
    with what follows from the others left out, in echelon form."""
    out: list = []
    for columns, right in rows:
        columns = list(columns)
        for lead, held, value in out:
            if columns[lead]:
                times = columns[lead]
                columns = [a - times * b for a, b in zip(columns, held)]
                right = right - times * value
        lead = next((j for j, a in enumerate(columns) if a), None)
        if lead is None:
            if right:
                return [(-1, [], right)]
            continue
        over = columns[lead]
        out.append((lead, [a / over for a in columns], right / over))
    return out


def _on_paths(
    readings: list, Z: Array, model: PathModel, varying: list, shifts: Array
) -> bool:
    """Whether the ``readings`` ``[(ages, values)]`` of every item lie on
    paths of the model, in exact arithmetic."""
    columns = _powers(model)
    if columns is None:
        return False
    straight = range(len(columns))
    own = [j for j in straight if j in varying]
    common = [j for j in straight if j not in varying]
    left: list = []
    for (ages, values), z in zip(readings, Z):
        z = [exactly(v) for v in z.tolist()]
        rows = []
        for t, y in zip(ages.tolist(), values.tolist()):
            t = exactly(t)
            if isinstance(model, LloydLipowPath_) and not t:
                return False
            at = [column(t) for column in columns]
            row = [at[j] for j in own]
            for j in common:
                row.append(at[j])
                row += [at[j] * v for v, on in zip(z, shifts[j]) if on]
            rows.append((row, exactly(y)))
        held = _reduced(rows)
        if held and held[0][0] == -1:
            return False
        # what is left of it to the parameters that all items share
        left += [
            (row[len(own) :], right)
            for lead, row, right in held
            if lead >= len(own)
        ]
    held = _reduced(left)
    return not (held and held[0][0] == -1)


def _near_a_path(ages: Array, values: Array, model: PathModel) -> bool:
    """Whether one item's readings are next to some path, a look before the
    exact arithmetic."""
    names = model.parameter_names
    design = model.jacobian(ages, *np.ones(len(names)))
    size = np.linalg.norm(design, axis=0)
    design = design / np.where(size > 0, size, 1.0)
    try:
        theta = finite_lstsq(design, values, rcond=None)[0]
    except np.linalg.LinAlgError:
        # (ages too large to square: nothing is said of them)
        return False
    off = np.max(np.abs(values - design @ theta))
    return bool(off <= _NEAR * np.max(np.abs(values), initial=0.0))


def _markers_of(path_model: Any, layout: Layout) -> list:
    """``(name, path model, its place in the path's parameters)`` of each
    marker."""
    if layout.n_markers == 1:
        return [(None, path_model, slice(0, layout.P))]
    return list(zip(path_model.names, path_model.models, path_model.slices))


def refuse_noise_free(
    arrays: JointArrays,
    Z: Array,
    layout: Layout,
    path_model: Any,
    how: str = "MLE",
) -> None:
    """Refuse items whose readings of a marker all lie on paths of the model
    (the module's docstring, 2), ``Z`` their covariates as given. Not of a
    two-stage fit (``how``), whose moments need no noise."""
    if how != "MLE":
        return
    for k, (name, model, place) in enumerate(_markers_of(path_model, layout)):
        if not getattr(model, "linear_in_parameters", False):
            continue
        varying = [
            j - place.start
            for j in layout.varying
            if place.start <= j < place.stop
        ]
        columns = arrays.columns(k) if layout.n_markers > 1 else slice(None)
        readings: list = []
        spare, near = 0, True
        for mask, ages, values in zip(
            arrays.mask[:, columns],
            arrays.ages[:, columns],
            arrays.values[:, columns],
        ):
            ages, values = ages[mask], values[mask]
            readings.append((ages, values))
            if ages.size and not _near_a_path(ages, values, model):
                near = False
                break
            spare += ages.size - min(np.unique(ages).size, len(varying))
        if not (near and spare > 0):
            continue
        if not _on_paths(readings, Z, model, varying, layout.shifts[place]):
            continue
        them = "the readings" if name is None else f"the readings of {name!r}"
        raise NoFiniteMaximumError(
            f"No finite maximum: {them} have no noise: every item's lie "
            f"exactly on a {model.name.lower()} path, so the joint "
            "likelihood keeps increasing as the noise's standard deviation "
            "falls to 0. Give the readings as they were taken, with all "
            "their digits; for a marker known without error at every age, "
            "fit a regression with time-varying covariates "
            "(WeibullPH.fit_tvc) on its values instead."
        )


def marker_held(model: Any) -> "tuple[bool, str]":
    """Whether it is proven that only the lifetime's own parameters of the
    fitted joint ``model`` could run off (the module's docstring): ``(True,
    "")``, or ``(False, why)``, which says nothing of the likelihood."""
    data, layout = model._fit_data, model._layout
    if data is None:
        return False, "restored without its data"
    arrays, path_model = data.arrays, data.fitter.path_model
    if np.any(arrays.truncated):
        return False, "late entry or right truncation"
    exact = arrays.d > 0
    whole = np.ones(len(exact), dtype=bool)
    varying = np.array(layout.varying, dtype=int)
    common = np.setdiff1d(np.arange(layout.P), varying)
    if layout.loaded is not None:
        return False, "a correlation held at its edge"
    markers = _markers_of(path_model, layout)

    def held_by(more: Any, fewer: Any) -> bool:
        # an item that counts w times is w items
        return bool(np.sum(arrays.w * more) > np.sum(arrays.w * fewer))

    for k, (_, own_model, place) in enumerate(markers):
        if type(own_model) not in (LinearPath_, QuadraticPath_, SplinePath):
            return False, "a path that is not a polynomial or a spline"
        inside = [j for j in layout.varying if place.start <= j < place.stop]
        columns = arrays.columns(k) if layout.n_markers > 1 else slice(None)
        mask = arrays.mask[:, columns]
        if layout.n_markers > 1 and not held_by(mask.sum(axis=1), exact):
            return False, "fewer readings of a marker than failures"
        stacked, right = [], []
        for i, (on, ages, values) in enumerate(
            zip(mask, arrays.ages[:, columns], arrays.values[:, columns])
        ):
            n = int(on.sum())
            if not n:
                whole[i] = whole[i] and not inside
                continue
            basis = own_model.jacobian(
                ages[on], *np.ones(place.stop - place.start)
            )
            if not np.all(np.isfinite(basis)):
                return False, _TOO_LARGE
            V = basis[:, [j - place.start for j in inside]]
            rank = np.linalg.matrix_rank(V) if inside else 0
            least = 2 if layout.n_markers == 1 else len(inside) + 1
            whole[i] = whole[i] and rank == len(inside) and n >= least
            # the common parameters and their shifts, off the item's own
            rest = []
            for j in range(place.start, place.stop):
                if j in inside:
                    continue
                column = basis[:, j - place.start]
                rest.append(column)
                rest += [
                    column * z
                    for z, on_it in zip(arrays.Z[i], layout.shifts[j])
                    if on_it
                ]
            block = np.column_stack([*rest, values[on]])
            if not np.all(np.isfinite(block)):
                return False, _TOO_LARGE
            if inside:
                block = block - V @ finite_lstsq(V, block, rcond=None)[0]
            stacked.append(block[:, :-1])
            right.append(block[:, -1])
        A, y = np.vstack(stacked), np.concatenate(right)
        if A.shape[1]:
            size = np.linalg.norm(A, axis=0)
            if not np.all(np.isfinite(size)):
                return False, _TOO_LARGE
            A = A / np.where(size > 0, size, 1.0)
            if np.linalg.matrix_rank(A) < A.shape[1]:
                return False, "path parameters that the readings do not fix"
            y = y - A @ finite_lstsq(A, y, rcond=None)[0]
        level = np.max(np.abs(arrays.values[:, columns][mask]))
        if not np.max(np.abs(y)) > _NEAR * level:
            return False, "readings all but on their paths"
    if not held_by(whole, exact & ~whole):
        return False, "too few items whose readings determine their path"
    for j in np.setdiff1d(varying, common):
        design = np.column_stack(
            [np.ones(int(whole.sum())), arrays.Z[whole][:, layout.shifts[j]]]
        )
        if np.linalg.matrix_rank(design) < design.shape[1]:
            return False, "path means that the readings do not fix"
    return True, ""


def exists(model: Any) -> "tuple[bool | None, str]":
    """Whether the likelihood of the fitted joint ``model`` has a highest
    point: not known of any (data proven to have none are refused), with what
    is missing."""
    held, why = marker_held(model)
    if held:
        return None, "the lifetime's parameters could run off"
    return None, why
