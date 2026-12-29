"""Likelihood-ratio bounds solved directly for lives with a share that failed
at 0 (``zi=True``, and the zero-inflated regressions), where the lives have a
law of ``_direct_lr`` and the covariates of the share have coefficients of
their own.

Whether a unit failed at 0 says nothing of the lives, and the rest nothing of
the share. So the log-likelihood is a sum, of that of a logistic regression and
that of the lives, and concave in the unknowns of both. A parameter is read
from one of them. Minus the log of the survival function,

    f = log(1 + e^l) + H(z),

``l`` the log odds of the share and ``z`` the standard value at the time, rises
with both and is convex. What the members allow of the two is a convex figure
in a plane, and the bounds are the greatest and the least ``f`` on it
(``docs/proofs/direct_lr_bounds.rst``, Theorem 4).
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import expit, logit

from surpyval.univariate._direct_lr import (
    _LAWS,
    _SURE,
    Direct,
    Region,
    Shares,
    _direct,
    _Law,
    _Parameter,
    _unit,
)
from surpyval.univariate.parametric.fitters.concave import family_of

Array = npt.NDArray

#: Directions looked in at first between two at right angles, the parts that a
#: gap between two of them is cut in, and how often
_FIRST, _PARTS, _ROUNDS = 9, 8, 14
#: How far to either side of the end's own direction the figure is fenced in
_BESIDE = 2e-4
#: Steps to a quantile
_TIMES = 40


class _Figure(NamedTuple):
    """The figure in the plane of ``l`` and ``z``, both from their values at
    the top and over the lengths of their rows in the region's unknowns."""

    region: Region
    depth: float
    #: The two rows, of the length 1
    rows: Array
    sizes: Array
    at_top: Array
    law: _Law

    def f(self, q: Array) -> tuple[Array, Array]:
        """``f`` at each of the places ``q``, and its slope there."""
        l, z = (self.at_top + self.sizes * q).T
        log, slope, _ = self.law.above(z)
        return np.logaddexp(0.0, l) - log, np.column_stack(
            [self.sizes[0] * expit(l), -self.sizes[1] * slope]
        )

    def ends(self, angles: Array, way: float) -> tuple[Array, Array]:
        """How far the figure goes in the directions ``way`` times (cos, sin)
        of the ``angles``, no less than it does, and a member at each."""
        turned = np.column_stack([np.cos(angles), np.sin(angles)])
        found = self.region.furthest_places(
            self.depth, way * turned @ self.rows
        )
        if found is None:
            raise _NotShown
        ends, X = found
        far = ends.value + ends.beyond
        if not np.all(np.isfinite(far)):
            raise _NotShown
        return far, X

    def at(self, X: Array) -> Array:
        """Where in the figure the members ``X`` are."""
        return X @ self.rows.T


class _NotShown(Exception):
    """An end that could not be shown: the searches have it."""


def _own_angle(figure: _Figure, q: Array) -> Array:
    """The direction in which ``f`` rises at each of the places ``q``."""
    rise = figure.f(q)[1]
    return np.arctan2(rise[:, 1], rise[:, 0])


def _greatest(
    figure: _Figure, within: float = np.inf
) -> tuple[float, float, Array]:
    """The greatest ``f`` that was found on the figure, what none is above, and
    the member: the two no further apart than ``within``, if it can be, and
    than :data:`_SURE` allows."""
    angles = np.linspace(0.0, 0.5 * np.pi, _FIRST)
    far, X = figure.ends(angles, 1.0)
    for turn in range(_ROUNDS):
        places = figure.at(X)
        value = figure.f(places)[0]
        k = int(np.argmax(value))
        best = float(value[k])
        # The lines at two directions next to each other meet at a corner, and
        # no place of the figure is beyond all of them: ``f`` is convex and
        # rises, so none has more than the greatest at a corner
        a, b = angles[:-1], angles[1:]
        apart = np.sin(b - a)
        corners = np.column_stack(
            [
                (far[:-1] * np.sin(b) - far[1:] * np.sin(a)) / apart,
                (far[1:] * np.cos(a) - far[:-1] * np.cos(b)) / apart,
            ]
        )
        above = figure.f(corners)[0]
        most = max(float(np.max(above)), best)
        way = best - float(figure.f(np.zeros((1, 2)))[0][0])
        near = min(0.3 * _SURE * way, within)
        if most - best <= near:
            break
        # (the end's own direction, and one to either side of it: the corners
        # there are next to it)
        own = float(_own_angle(figure, places[[k]])[0])
        new = [own] if turn else []
        beside = _BESIDE * 0.25 ** max(turn - 2, 0)
        if turn > 1:
            new += [own - beside, own + beside]
        for i in np.flatnonzero(above > best + near):
            if angles[i + 1] - angles[i] > beside:
                cuts = np.linspace(angles[i], angles[i + 1], _PARTS + 1)
                new += list(cuts[1:-1])
        fresh = np.setdiff1d(np.clip(new, 0.0, 0.5 * np.pi), angles)
        fresh = fresh[
            np.min(np.abs(fresh[:, None] - angles), axis=1) > 0.01 * beside
        ]
        if not len(fresh):
            break
        more, there = figure.ends(fresh, 1.0)
        angles = np.append(angles, fresh)
        order = np.argsort(angles)
        angles = angles[order]
        far = np.append(far, more)[order]
        X = np.vstack([X, there])[order]
    return best, most, X[k]


def _least(
    figure: _Figure, within: float = np.inf
) -> tuple[float, float, Array]:
    """The least ``f`` that was found on the figure, what none is below, and
    the member (``_greatest``)."""
    low, high = 0.0, 0.5 * np.pi
    best, least, member = np.inf, -np.inf, np.zeros(0)
    way0 = float(figure.f(np.zeros((1, 2)))[0][0])
    ask, wide = np.linspace(low, high, _FIRST), _radius(figure)
    for _ in range(_ROUNDS):
        far, X = figure.ends(ask, -1.0)
        places = figure.at(X)
        value, rise = figure.f(places)
        # ``f`` is above its tangents: at a place that is the end in the
        # direction in which ``f`` falls there it is the least
        size = np.linalg.norm(rise, axis=1)
        k = int(np.argmin(value))
        if value[k] < best:
            best, member = float(value[k]), X[k]
        turned = np.column_stack([np.cos(ask), np.sin(ask)])
        rest = rise / size[:, None] - turned
        # (no place is further than ``far`` along ``-turned``, and no member
        # further than the radius along what is left)
        left = np.linalg.norm(rest @ figure.rows, axis=1) * 2.0 * wide
        under = value - size * (far + np.sum(turned * places, axis=1) + left)
        least = max(least, float(np.max(under)))
        if best - least <= min(0.3 * _SURE * (way0 - best), within):
            break
        own = np.arctan2(rise[:, 1], rise[:, 0])
        off = own - ask
        order = np.argsort(ask)
        ask, own, off = ask[order], own[order], off[order]
        # The end is where the two directions are one
        before = np.flatnonzero(off >= 0)
        after = np.flatnonzero(off <= 0)
        if len(before):
            low = max(low, float(ask[before[-1]]))
        if len(after):
            high = min(high, float(ask[after[0]]))
        near = int(np.argmin(np.abs(off)))
        ask = np.linspace(low, high, _PARTS + 1)[1:-1]
        ask = np.append(ask, np.clip(own[near], 0.0, 0.5 * np.pi))
        if len(before) and len(after):
            i, j = before[-1], after[0]
            if off[i] > off[j]:
                line = low + (high - low) * off[i] / (off[i] - off[j])
                ask = np.append(ask, line)
        ask = np.unique(ask)
    if not len(member):
        raise _NotShown
    return best, least, member


def _radius(figure: _Figure) -> float:
    about = figure.region.within(figure.depth)
    if about is None:
        raise _NotShown
    return about.radius


class DirectZeros(NamedTuple):
    """A fitted model's region, and how its bounds are read from it: what
    :class:`~surpyval.univariate._direct_lr.Direct` is without zeros."""

    direct: Direct
    #: The multipliers of the share's own unknowns in its log odds at rows of
    #: covariates
    share_at: Callable[[Array], Array]

    def parameter(
        self, name: str, crit: float, want: tuple[bool, bool]
    ) -> tuple[float, float] | None:
        """The least and the greatest value of the parameter ``name``."""
        return self.direct.parameter(name, crit, want)

    def _lines(self, y: Array, Z: Array) -> tuple[Array, Array, Array, Array]:
        """At each row of ``Z``: the rows of ``l`` and of ``z``, at the times
        ``y`` on the law's scale, in the region's unknowns, and their values at
        the top."""
        d = self.direct
        rows, add = d._rows(Z)
        share = self.share_at(Z)
        V_l, at_l = d.region.along(d._middled(np.zeros(len(Z)), share))
        V_z, at_z = d.region.along(d._middled(y - add, rows))
        return V_l, V_z, at_l, at_z

    def _figure(
        self, V_l: Array, V_z: Array, at_l: float, at_z: float, crit: float
    ) -> _Figure:
        V = np.stack([V_l, V_z])
        sizes = np.linalg.norm(V, axis=1)
        if not (np.all(np.isfinite(V)) and np.all(sizes > 0)):
            raise _NotShown
        region = self.direct.region
        return _Figure(
            region,
            self.direct._depth(crit),
            V / sizes[:, None],
            sizes,
            np.array([at_l, at_z]),
            region.law,
        )

    def band(
        self,
        t: Array,
        Z: Array,
        on: str,
        crit: float,
        want: tuple[bool, bool],
    ) -> tuple[Array, Array] | None:
        """The least and the greatest ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``)
        at each time ``t[k]`` and row ``Z[k]``: ``nan`` where one was not
        shown."""
        t = np.asarray(t, dtype=float)
        lower, upper = np.full(len(t), np.nan), np.full(len(t), np.nan)
        falling = on == "sf"
        turned = want[::-1] if falling else want
        for k in range(len(t)):
            for side, asked in enumerate(turned):
                if not asked:
                    continue
                f = self._hazard(t[k], Z[[k]], crit, side)
                if on == "ff":
                    end = -np.expm1(-f)
                else:
                    end = np.exp(-f) if falling else f
                out = (lower, upper)[1 - side if falling else side]
                out[k] = end
        return lower, upper

    def _hazard(self, t: float, Z: Array, crit: float, side: int) -> float:
        """The least (``side`` 0) or the greatest (1) cumulative hazard."""
        if t < 0:
            return 0.0
        if t == np.inf:
            return np.inf
        if np.isnan(t):
            return np.nan
        with np.errstate(all="ignore"):
            try:
                if t == 0:
                    return self._at_0(Z, crit, side)
                y = np.log(t) if self.direct.logged else t
                V_l, V_z, at_l, at_z = self._lines(np.array([y]), Z)
                figure = self._figure(V_l[0], V_z[0], at_l[0], at_z[0], crit)
                end, fence, _ = (_least, _greatest)[side](figure)
                top = float(figure.f(np.zeros((1, 2)))[0][0])
            except _NotShown:
                return np.nan
        return end if abs(fence - end) <= _SURE * abs(end - top) else np.nan

    def _at_0(self, Z: Array, crit: float, side: int) -> float:
        """Minus the log of the share that did not fail at 0."""
        share = self.share_at(Z)
        want = (side == 0, side == 1)
        found = self.direct._straight(np.zeros(1), share, crit, want)
        if found is None:
            raise _NotShown
        return float(np.logaddexp(0.0, found[side][0]))

    def quantiles(
        self, p: Array, Z: Array, crit: float, want: tuple[bool, bool]
    ) -> tuple[Array, Array] | None:
        """The least and the greatest time by which the share ``p[k]`` has
        failed at the row ``Z[k]``."""
        p = np.asarray(p, dtype=float)
        lower, upper = np.full(len(p), np.nan), np.full(len(p), np.nan)
        with np.errstate(all="ignore"):
            for k in range(len(p)):
                if not 0 < p[k] < 1:
                    continue
                # (the least time is where the greatest hazard gets there)
                for side, out in ((1, lower), (0, upper)):
                    if want[1 - side]:
                        try:
                            out[k] = self._quantile(p[k], Z[[k]], crit, side)
                        except _NotShown:
                            pass
        return lower, upper

    def _quantile(self, p: float, Z: Array, crit: float, side: int) -> float:
        """The time at which the least (0) or the greatest (1) cumulative
        hazard is ``-log(1 - p)``: it rises with the time."""
        goal, d = float(-np.log1p(-p)), self.direct
        at_0 = self._at_0(Z, crit, side)
        if at_0 >= goal:
            # (that share can have failed at 0, or has with every member)
            return 0.0
        V_l, V_0, at_l, a = (v[0] for v in self._lines(np.zeros(1), Z))
        _, V_1, _, b_a = (v[0] for v in self._lines(np.ones(1), Z))
        V_b, b = V_1 - V_0, b_a - a

        def figure_at(y: float) -> _Figure:
            return self._figure(V_l, V_0 + y * V_b, at_l, a + y * b, crit)

        def slope(figure: _Figure, X: Array) -> float:
            """How fast the hazard of the member ``X`` rises with ``y``."""
            z = figure.at_top[1] + figure.sizes[1] * figure.at(X)[1]
            steep = d.region.law.above(np.array([z]))[1][0]
            return float(-steep * (b + V_b @ X))

        odds = float(np.logaddexp(0.0, at_l))
        middle = self._at_goal(goal - odds, a, b)
        y = self._led(goal, side, middle, 1.0 / b, figure_at, slope)
        low, high, wide = -np.inf, np.inf, 1.0 / b
        steep = np.nan
        for _ in range(_TIMES):
            aside = 0.5 * _SURE * abs(y - middle)
            # On either side of it the goal is passed, or not yet reached, by
            # all that can be there
            if aside > 0:
                sides = figure_at(y - aside), figure_at(y + aside)
                # (how much the hazard changes on the way there)
                small = 0.2 * aside * steep if steep > 0 else np.inf
                if self._passed(goal, side, *sides, small):
                    return float(np.exp(y) if d.logged else y)
            figure = figure_at(y)
            try:
                end, _, X = (_least, _greatest)[side](figure)
                # (the log of the hazard is the straighter)
                steep = slope(figure, X)
                there = y - np.log(end / goal) * end / steep
            except _NotShown:
                # (too far out for a number, on the one side or the other)
                end, there = (np.inf if y > middle else 0.0), np.nan
            low, high = (low, y) if end > goal else (y, high)
            if not low < there < high:
                if np.isfinite(low) and np.isfinite(high):
                    there = 0.5 * (low + high)
                else:
                    there = y + (wide if end < goal else -wide)
                    wide *= 2.0
            if there == y:
                break
            y = there
        raise _NotShown

    @staticmethod
    def _passed(
        goal: float,
        side: int,
        before: _Figure,
        after: _Figure,
        small: float,
    ) -> bool:
        """Whether the least (``side`` 0) or the greatest hazard is shown to
        reach the ``goal`` between two times."""
        try:
            if side == 0:
                return _least(before)[0] <= goal < _least(after, small)[1]
            return _greatest(before, small)[1] < goal <= _greatest(after)[0]
        except _NotShown:
            return False

    @staticmethod
    def _led(
        goal: float,
        side: int,
        y: float,
        wide: float,
        figure_at: Callable[[float], _Figure],
        slope: Callable[[_Figure, Array], float],
    ) -> float:
        """About where the end is, by steps in the time and in the direction
        at once: one end a step, and nothing shown."""
        way, angle, last = (-1.0, 1.0)[side], 0.25 * np.pi, np.inf
        start = y
        for _ in range(_TIMES):
            figure = figure_at(y)
            X = figure.ends(np.array([angle]), way)[1]
            q = figure.at(X)
            turned = float(_own_angle(figure, q)[0])
            end = float(figure.f(q)[0][0])
            step = np.log(goal / end) * end / slope(figure, X[0])
            if not np.isfinite(step + turned):
                return y
            step = float(np.clip(step, -4.0 * wide, 4.0 * wide))
            off = abs(step) + abs(turned - angle) * wide
            y, angle = y + step, min(max(turned, 0.0), 0.5 * np.pi)
            if off <= 1e-9 * abs(y - start) or off > 10.0 * last:
                break
            last = off
        return y

    def _at_goal(self, left: float, a: float, b: float) -> float:
        """About where the top has the quantile."""
        law = self.direct.region.law
        z = float(law.at_share(np.array([-np.expm1(-max(left, 1e-3))]))[0])
        return (z - a) / b


def _parts(data: Any) -> Any:
    """The units that did not fail at 0, as ``_direct_lr`` reads them; the
    covariates of all, and how many at each did fail at 0 and did not. ``None``
    where of some unit it is not known which."""
    x_o = np.asarray(data.x_o, dtype=float)
    low = np.asarray(data.x_il, dtype=float)
    x_r = np.asarray(data.x_r, dtype=float)
    if len(data.x_l) or np.any(low <= 0) or np.any(x_r < 0):
        return None
    if data.x_tl.size or data.x_tr.size or np.any(x_o < 0):
        return None
    dead = x_o == 0

    given = getattr(data, "Z", None)
    width = 0 if given is None else np.shape(given)[1]

    def rows(name: str, n: int) -> Array:
        found = getattr(data, name, None)
        found = np.zeros(0) if found is None else found
        return np.asarray(found, dtype=float).reshape(n, width)

    Z_o, Z_r, Z_i = (
        rows("Z_o", len(x_o)),
        rows("Z_r", len(x_r)),
        rows("Z_i", len(low)),
    )
    n_o, n_r, n_i = (
        np.asarray(n, dtype=float) for n in (data.n_o, data.n_r, data.n_i)
    )
    lives = SimpleNamespace(
        x_o=x_o[~dead],
        Z_o=Z_o[~dead],
        n_o=n_o[~dead],
        x_r=x_r,
        Z_r=Z_r,
        n_r=n_r,
        x_l=np.zeros(0),
        Z_l=np.zeros((0, Z_o.shape[1])),
        n_l=np.zeros(0),
        x_il=low,
        x_ir=data.x_ir,
        Z_i=Z_i,
        n_i=n_i,
        x_tl=data.x_tl,
        x_tr=data.x_tr,
        Z=np.zeros((0, width)),
    )
    every = np.vstack([Z_o, Z_r, Z_i])
    did = np.concatenate([n_o * dead, 0 * n_r, 0 * n_i])
    did_not = np.concatenate([n_o * ~dead, n_r, n_i])
    return lives, every, did, did_not


def _zeros(
    dist: Any,
    data: Any,
    params: Array,
    neg_ll: Callable[[Array], float],
    columns: "tuple[list[int], list[int]]",
    names: "list[str]",
) -> DirectZeros | None:
    """The bounds of the fit at ``params``: the law's two parameters, the
    share, the coefficients of the law's location or scale on the covariates
    ``columns[0]``, and those of the share on ``columns[1]``; named
    ``names``."""
    _, logged = _LAWS[family_of(dist)]
    shape = family_of(dist) in ("Weibull_", "LogLogistic_")
    of_life, of_share = columns
    parts = _parts(data)
    if parts is None or not 0 < params[2] < 1:
        return None
    lives, Z, did, did_not = parts
    if not (np.sum(did) > 0 and np.sum(did_not) > 0):
        # (the share is at an end of its range)
        return None
    p, m = len(of_life), 1 + len(of_share)

    def rows_at(Z: Array) -> tuple[Array, Array]:
        none = np.zeros((len(Z), m))
        return (
            np.column_stack([np.ones(len(Z)), Z[:, of_life], none]),
            np.zeros(len(Z)),
        )

    def share_at(Z: Array) -> Array:
        none = np.zeros((len(Z), 1 + p))
        return np.column_stack([none, np.ones(len(Z)), Z[:, of_share]])

    def theta_of(params: Array) -> Array:
        b = params[1] if shape else 1.0 / params[1]
        at = np.log(params[0]) if shape else params[0]
        coefs = params[3 : 3 + p]
        return np.concatenate(
            [[b, -b * at], b * coefs, [logit(params[2])], params[3 + p :]]
        )

    def params_of(theta: Array) -> Array:
        b, at = theta[0], -theta[1] / theta[0]
        first = [np.exp(at) if shape else at, b if shape else 1.0 / b]
        share = theta[2 + p :]
        return np.concatenate(
            [first, [expit(share[0])], theta[2 : 2 + p] / b, share[1:]]
        )

    size = 1 + p + m
    parameters = {
        names[0]: _Parameter("time", _unit(0, size), shape),
        names[1]: _Parameter("shape" if shape else "scale"),
        names[2]: _Parameter("share", _unit(1 + p, size)),
    }
    for j in range(p):
        parameters[names[3 + j]] = _Parameter("time", _unit(1 + j, size, -1.0))
    for j in range(m - 1):
        parameters[names[3 + p + j]] = _Parameter(
            "rate", _unit(2 + p + j, size)
        )
    # (a row for each of the covariates that there are)
    rows, which = np.unique(share_at(Z)[:, 1:], axis=0, return_inverse=True)
    did, did_not = (
        np.bincount(np.ravel(which), n, len(rows)) for n in (did, did_not)
    )
    direct = _direct(
        dist,
        lives,
        params,
        neg_ll,
        rows_at,
        parameters,
        theta_of,
        params_of,
        Shares(rows, did, did_not),
    )
    return None if direct is None else DirectZeros(direct, share_at)


def zeros_of_model(
    model: Any, params: Array, neg_ll: Callable[[Array], float]
) -> DirectZeros | None:
    """The bounds of a ``Parametric`` model fitted with ``zi=True``, or
    ``None`` where they are the searches'. ``neg_ll`` is its negative
    log-likelihood at the law's parameters and the share, which are
    ``params`` at the fit."""
    if family_of(model.dist) not in _LAWS or model.method != "MLE":
        return None
    if not model.zi or model.offset or model.lfp or model._user_fixed_idx():
        return None
    if getattr(model, "hr", 1.0) != 1:
        return None
    params = np.asarray(params, dtype=float)
    names = [*model.dist.parameter_names, "f0"]
    return _zeros(model.dist, model.surv_data, params, neg_ll, ([], []), names)


def zeros_of_regression(search: Any) -> DirectZeros | None:
    """The bounds of a zero-inflated regression, or ``None`` where they are
    the searches'. ``search`` is its ``RegressionLikelihoodRatio``."""
    model = search.fitted
    latency = getattr(model.distribution, "latency", None)
    if getattr(model, "penalty", None) is not None or model.fixed:
        return None
    if latency is None or family_of(latency) not in _LAWS:
        return None
    if type(model.distribution).__name__ != "ZeroInflatedDistribution":
        return None
    if set(search._held_idx) or len(model.aliased):
        return None
    if family_of(latency) in ("Weibull_", "LogLogistic_"):
        first = "log"
    else:
        first = "identity"
    if model.links[0] != first or model.links[2] != "logit":
        return None
    of_life, of_spread, of_share = (
        [int(j) for j in np.ravel(cols)] for cols in model.covariate_positions
    )
    if of_spread:
        return None
    return _zeros(
        latency,
        search.surv_data,
        np.asarray(search.params, dtype=float),
        search.neg_ll,
        (of_life, of_share),
        list(search.names),
    )
