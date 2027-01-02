"""The limits that a Weibull runs on to at the edge of its parameters, on
truncated data (``docs/proofs/every_range.rst``, whose names are used here).

The members that a likelihood-ratio test keeps need not stay within any bounds.
Where they do not, they run on to one of four limits of the family, each with a
number of its own: a power law, one in which the log of the age is spread
evenly, a Pareto law, and failures at one age. The log-likelihood of each limit
has one top (Theorem 2 of the page). :func:`arcs` gives those that the data
allow, and :meth:`Edge.near` members next to one that were shown to be kept,
with all those between them and the limit (Theorem 5 of
``docs/proofs/truncated_bounds.rst``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval.univariate.parametric.fitters import _truncated_floor as shown
from surpyval.utils.enclosures import Iv, iv_exp, iv_expm1, iv_log

Array = npt.NDArray


class Look(NamedTuple):
    """The log-likelihood at a member, its slopes in ``(b, phi)`` and its
    second slopes."""

    value: float
    slope: Array
    second: Array


def parts_of_j(
    v: Array, log_v: Array | None = None
) -> tuple[Array, Array, Array]:
    """``log((1 - e^-v) / v)``, ``v`` times its slope, and ``v^2`` times its
    second slope. Where ``v`` is past the largest number, from its log."""
    near, past = v < 1e-2, v == np.inf
    small, large = np.where(near, v, 0.0), np.where(near | past, 1.0, v)
    gone = -np.expm1(-large)
    share = np.where(past, 0.0, large * np.exp(-large) / gone)
    log = np.log(gone / large)
    if log_v is not None:
        log = np.where(past, -log_v, log)
    s = small
    return (
        np.where(near, -s / 2 + s**2 / 24 - s**4 / 2880, log),
        np.where(near, -s / 2 + s**2 / 12 - s**4 / 720, share - 1.0),
        np.where(near, s**2 / 12 - s**4 / 240, 1.0 - share * large / gone),
    )


class Likelihood:
    """The log-likelihood in plain numbers, the page's (1)."""

    def __init__(self, data: shown.Data) -> None:
        self.data = d = data
        self.y = np.log(d.age)
        self.after = d.p >= 0
        self.y_q = self.y[d.q]
        self.y_p = np.where(self.after, self.y[np.maximum(d.p, 0)], self.y_q)
        self.w = np.where(self.after, d.apart.mid, 0.0)
        self.of_w = np.where(self.after, d.of_pair, 0.0)
        self.n_z = float(np.sum(d.of_z))
        self.z_y = float(np.sum(d.of_z * self.y))
        self.rest = float(d.rest.mid)
        self.units = float(np.sum(d.rows.n))

    def at(self, b: float, phi: float) -> Look:
        d, y = self.data, self.y
        if not (b > 0 and np.isfinite(b) and np.isfinite(phi)):
            return Look(-np.inf, np.zeros(2), np.zeros((2, 2)))
        with np.errstate(over="ignore", invalid="ignore"):
            # (no unit needs H at an age with no share of it, so it may be
            # past the largest number)
            h = np.where(d.of_H != 0, d.of_H * np.exp(phi + b * y), 0.0)
            return self._seen(b, phi, h)

    def _seen(self, b: float, phi: float, h: Array) -> Look:
        d, y = self.data, self.y
        value = d.of_log * np.log(b) + self.n_z * phi + self.z_y * b
        value = value + self.rest + np.sum(h)
        # (each sum by numpy: a product of matrices is slow where other work
        # takes the threads it wants)
        bp, pp = np.sum(h * y), np.sum(h)
        bb = np.sum(h * y * y) - d.of_log / b**2
        slope = np.array([d.of_log / b + self.z_y + bp, self.n_z + pp])
        if len(d.p):
            K, v = d.of_pair, b * self.w
            far = np.where(self.after, v, 1.0)
            gone = np.where(self.after, -np.expm1(-far), 1.0)
            over = np.where(self.after, self.w * np.exp(-far) / gone, 0.0)
            log_q = phi + b * self.y_q
            value_D, one, two = parts_of_j(
                np.exp(log_q) * gone, log_q + np.log(gone)
            )
            value_v, one_v, two_v = parts_of_j(v)
            value += np.sum(K * value_D + self.of_w * value_v)
            by = self.y_q + over
            by_b2 = self.y_q**2 + (self.y_q + self.y_p) * over
            slope[0] += np.sum(K * one * by + self.of_w * one_v / b)
            slope[1] += np.sum(K * one)
            bb += np.sum(K * (two * by**2 + one * by_b2))
            bb += np.sum(self.of_w * two_v) / b**2
            bp += np.sum(K * (two + one) * by)
            pp += np.sum(K * (two + one))
        value = float(value) if value < np.inf else -np.inf
        return Look(value, slope, np.array([[bb, bp], [bp, pp]]))


class Arc(NamedTuple):
    """One of the limits that the family runs on to at the edge of its
    parameters: the members ``member(x, s)`` come near to the law at the place
    ``x`` of the limit as ``s`` goes to 0."""

    name: str
    #: The log-likelihood of the law at ``x``, and that as a range
    height: Callable[[float], float]
    exactly: Callable[[float], Iv]
    member: Callable[[float, float], tuple[float, float]]
    #: A number below the log-likelihood of every ``member(x, t)``, ``t <= s``
    floor: Callable[[float, float], float]
    #: The highest place
    top: float
    #: Of a limit that shares units out between two sides, how many are on
    #: each; and the age of the one that is at one age, with its place in the
    #: list
    before: float = 0.0
    after: float = 0.0
    age: float = np.nan
    place: int = -1


def _top(slope: Callable[[float], float]) -> float:
    """The log of the place above 0 at which a slope that falls is 0; an
    infinite one where it has one sign all the way."""
    with np.errstate(all="ignore"):
        low, high = -30.0, 30.0
        if not slope(np.exp(low)) > 0:
            return -np.inf
        if not slope(np.exp(high)) < 0:
            return np.inf
        return float(brentq(lambda q: slope(np.exp(q)), low, high, xtol=1e-12))


def _shares(up: float, down: float) -> float:
    """The log of the ``H`` at which ``up log(1 - e^-H) - down H`` is
    highest."""
    if up > 0 and down > 0:
        return float(np.log(np.log1p(up / down)))
    return np.inf if up > 0 else -np.inf if down > 0 else 0.0


def arcs(data: shown.Data) -> list[Arc]:
    """The limits at which the data have a likelihood above 0."""
    d, look = data, Likelihood(data)
    after = d.p >= 0
    K, w = d.of_pair[after], d.apart.mid[after]
    of_z, of_H = float(np.sum(d.of_z)), float(np.sum(d.of_H))
    before = float(np.sum(d.of_pair[~after]))
    out = []

    def mean(v: Array) -> Array:
        return parts_of_j(v)[1]

    # One b, and H at 0: the ages have a density of x^(b - 1)
    if of_z == 0:

        def rare(b: float) -> float:
            more = np.sum(K * parts_of_j(b * w)[0])
            return d.of_log * np.log(b) + look.z_y * b + more + look.rest

        def line_of(b: float) -> shown.Line:
            return shown.Line(d, 0.0, b, 0.0, 0.0, 1.0)

        top = np.exp(
            _top(lambda b: d.of_log + look.z_y * b + np.sum(K * mean(b * w)))
        )
        if 0 < top < np.inf:
            out.append(
                Arc(
                    "power law",
                    rare,
                    lambda b: _rare(d, b),
                    lambda b, s: (b, float(np.log(s))),
                    lambda b, s: shown.floor_to_0(
                        line_of(b), float(np.log(s))
                    ),
                    float(top),
                )
            )
    # b at 0, and one H at every age: x is phi
    if d.of_log == 0:

        def flat(phi: float) -> Iv:
            H = iv_exp(Iv([phi]))
            return d.rest + _dead(before, H) + of_H * H

        out.append(
            Arc(
                "flat",
                lambda phi: float(flat(phi).mid[0]),
                flat,
                lambda phi, s: (s, phi),
                lambda phi, s: shown.floor_at_0(
                    shown.Line(d, 0.0, 0.0, 1.0, phi, 0.0), s
                ),
                _shares(before, -of_H),
                before,
                -of_H,
            )
        )
    # b at 0, and H without end: a hazard of nu / x; x is log nu
    if of_H == 0:
        C_y = float(np.sum(d.of_H * look.y))

        def pareto(nu: float) -> float:
            v = np.exp(nu)
            more = np.sum(K * parts_of_j(v * w)[0])
            return d.of_log * nu + C_y * v + more + look.rest

        top = _top(lambda v: d.of_log + C_y * v + np.sum(K * mean(v * w)))
        if np.isfinite(top):
            out.append(
                Arc(
                    "Pareto",
                    pareto,
                    lambda nu: _pareto(d, nu),
                    lambda nu, s: (s, nu - float(np.log(s))),
                    lambda nu, s: shown.floor_to_pareto(d, nu, s),
                    top,
                )
            )
    one = _one_age(d)
    if one is not None:
        out.append(one)
    return out


def _dead(n: float, H: Iv) -> Iv:
    """``n log(1 - e^-H)``, 0 for no ``n``."""
    return n * iv_log((-iv_expm1(-H)).clip(0.0, 1.0)) if n else 0.0 * H


def _rare(d: shown.Data, b: float) -> Iv:
    out = Iv([b]) * (d.of_z * d.y).sum() + d.rest + _opened(d, Iv([b]))
    return out + d.of_log * iv_log(Iv([b])) if d.of_log else out


def _pareto(d: shown.Data, nu: float) -> Iv:
    rate = iv_exp(Iv([nu]))
    return (
        Iv([nu]) * d.of_log
        + rate * (d.of_H * d.y).sum()
        + d.rest
        + _opened(d, rate)
    )


def _opened(d: shown.Data, b: Iv) -> Iv:
    """The sum of ``K j(b w)`` over the pairs that start after 0."""
    after = d.p >= 0
    if not after.any():
        return 0.0 * b
    v = b * d.apart[after]
    return Iv([1.0]) * (d.of_pair[after] * shown.j(v)).sum()


def _one_age(d: shown.Data) -> Arc | None:
    """The limit of ``b`` without end, where all that is known of the units
    allows one age ``t`` of failure: ``x`` is the log of ``H(t)``, which ``n``
    units share out between before ``t`` and after it."""
    a, c, l, r, exact, n = d.rows  # noqa: E741
    last, first = a[(a != l)], c[(c != r)]
    if exact.any() or not (len(last) and len(first)):
        return None
    if np.max(last) != np.min(first):
        return None
    k = int(np.max(last))
    ends = float(np.sum(n[(c == k) & (c != r)]))
    starts = float(np.sum(n[(a == k) & (a != l)]))

    def height(x: float) -> Iv:
        H = iv_exp(Iv([x]))
        return _dead(ends, H) - starts * H

    def member(x: float, s: float) -> tuple[float, float]:
        return 1.0 / s, x - float(d.y.mid[k]) / s

    return Arc(
        "one age",
        lambda x: float(height(x).mid[0]),
        height,
        member,
        lambda x, s: shown.floor_to_one_age(d, k, *member(x, s)),
        _shares(ends, starts),
        ends,
        starts,
        float(d.age[k]),
        k,
    )


#: The steps towards a limit that are tried, and the places of one without a
#: highest that are looked at on a side
_STEPS, _SIDE = 60, 9


class Near(NamedTuple):
    """A member that was shown to be kept, with all those on the way from it
    to the place ``x`` of the limit ``arc``."""

    arc: Arc
    x: float
    b: float
    phi: float


class Edge:
    """The limits whose top is above a level, and members near them."""

    def __init__(self, data: shown.Data, low: float, high: float) -> None:
        #: The level is between ``low`` and ``high``
        self.low, self.high = low, high
        self.kept: dict[Any, Near | None] = {}
        self.arcs: list[Arc] = []
        #: Whether it is known of each limit on which side of the level its
        #: top is
        self.told = True
        for arc in arcs(data):
            top = max(
                (float(arc.exactly(x).hi[0]) for x in _places(arc.top)),
                default=-np.inf,
            )
            if top >= low - 1e-9 * (1.0 + abs(low)):
                self.arcs.append(arc)
                self.told &= self.near(arc) is not None

    def near(
        self, arc: Arc, least: float = -np.inf, most: float = np.inf
    ) -> Near | None:
        """A member next to a place of ``arc`` between two that was shown to
        be kept, with the way to the limit; ``None`` where there is none."""
        name = arc.name, least, most
        if name not in self.kept:
            with np.errstate(all="ignore"):
                self.kept[name] = self._near(arc, least, most)
        return self.kept[name]

    def _near(self, arc: Arc, least: float, most: float) -> Near | None:
        for x in _places(arc.top, least, most):
            if not arc.exactly(x).lo[0] > self.high:
                continue
            for k in range(_STEPS):
                s = 0.25**k
                member = arc.member(x, s)
                if arc.floor(x, s) > self.high:
                    return Near(arc, x, *member)
        return None


def _places(
    top: float, least: float = -np.inf, most: float = np.inf
) -> list[float]:
    """Places between two of a function that rises up to ``top`` and falls
    from there on, a high one first."""
    if least < top < most and np.isfinite(top):
        return [top]
    if top <= least or top == -np.inf:
        end, way = (least, 1.0) if np.isfinite(least) else (min(most, 0), -1.0)
    else:
        end, way = (most, -1.0) if np.isfinite(most) else (max(least, 0), 1.0)
    steps = 4.0 ** np.arange(_SIDE) * 1e-3
    # (well away from the end first, and then nearer to it and further off)
    steps = steps[np.argsort(np.abs(np.log(steps)), kind="stable")]
    out = [float(end + way * step) for step in steps]
    return [x for x in out if least < x < most]
