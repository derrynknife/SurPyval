"""The quick search for a likelihood-ratio bound: Newton's steps along the
edge of the likelihood region, asked before the searches of ``engine``.

A bound on ``P``, a parameter's search coordinate or a function, is its
extreme over the piece of the region ``{F <= c}`` that holds the estimate,
``F`` half the deviance and ``c`` half the critical value. At an end of it

    slope of F = m slope of P,  m > 0,  F = c,

``k + 1`` equations in the ``k`` free parameters and ``m``. They are solved in
coordinates in which ``F`` is near ``|z|^2 / 2`` at the estimate, first at a
quarter of ``c`` and from there at ``c`` (``_newton``), so that the end is the
one that the ends of the smaller regions lead to.

**What is checked, and not proven.** An end that solves these equations is one
from which no short move goes further. That none further away does is looked
for (``_ends_there``), not shown: the region is to be of about the size that
the covariance gives, along every axis both ways, and the same search from
other places on its edge is to come to no further end. Where any of this does
not hold, and where the question has more to it than one smooth edge (a fit
that is no peak or that a limit of the family beats, an open side, a support
that binds, a parameter on the edge of its space, one so far out that the
doubles may have lost the profile), there is no answer here (``NotQuick``),
and the searches of ``engine`` are run, from their own state, as if this one
had never been asked (:func:`quick_first`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.precision import is_far
from surpyval._likelihood_ratio.search import lr_gradient_in
from surpyval.utils.no_maximum import state_of_checks

Array = npt.NDArray

#: The step of the differences, in standard errors
_STEP = 1e-5
#: What is left of the equations where the steps end; what is left of the end
#: is of its square
_LEFT = 1e-5
#: The most steps from one start, and from one of the others
_STEPS, _OTHER_STEPS = 24, 12
#: How many times nearer or further than the covariance has it the edge may
#: be. (The regions of regressions, limited shares and cures were within 1.2
#: with 60 units; the made-up ones on which an end was missed were beyond 2.)
_SIZE = 1.5
#: How much further, beyond 1 of its size, another end has to be to count
_FURTHER = 1e-6
#: The most parameters with which the edge is looked at between the axes too
_DIAGONALS = 6
#: How near an end, in standard errors, a search from elsewhere is on its way
#: to it
_SAME = 0.3
#: The size of the moves along the edge that are not to go further
_ASIDE = 0.2

#: What does not hang on what was asked before, and is shared with the
#: searches of ``engine``: likelihoods by their parameters, the family's limits
_SHARED = {
    "_lr_nll_memo",
    "_lr_nll_hat",
    "_lr_limits_kept",
    "_lr_limit_fits_kept",
    "_lr_edges_kept",
    "_lr_problem_kept",
    "_lr_guard_met",
    "_lr_guarded",
    "_lr_reported",
    "_lr_not_quick",
}


class NotQuick(Exception):
    """The quick search has no answer; what it says is why."""


@contextmanager
def own_state(searches: Any) -> Iterator[None]:
    """Within it the searches keep what they find apart from what they keep
    otherwise, and ask here first."""
    kept = searches.__dict__

    def swap(there: dict) -> dict:
        names = [
            name
            for name in kept
            if name.startswith("_lr_") and name not in _SHARED
        ]
        out = {name: kept.pop(name) for name in names}
        kept.update(there)
        return out

    others = swap(kept.pop("_lr_quick_state", {}))
    kept["_lr_quickly"] = True
    try:
        yield
    finally:
        del kept["_lr_quickly"]
        own = swap(others)
        kept["_lr_quick_state"] = own


def quick_first(searches: Any, key: Any, ask: Callable[[], Any]) -> Any:
    """What ``ask()`` gives where every end that it asks for is found here,
    else what it gives by the searches of ``engine`` alone. ``key`` says what
    is asked, so that it is not tried here twice."""
    if "_lr_quickly" in searches.__dict__ or not searches._lr_quick:
        return ask()
    failed = searches.__dict__.setdefault("_lr_not_quick", {})
    if key not in failed:
        try:
            with own_state(searches):
                return ask()
        except NotQuick as why:
            failed[key] = str(why)
    return ask()


def asked_quickly(searches: Any) -> bool:
    """Whether the searches are to ask here (``quick_first``)."""
    return "_lr_quickly" in searches.__dict__


class _Region:
    """``F`` in the coordinates ``z``, with ``u = u_hat + L z`` the search
    coordinates and ``L`` the factor of their covariance."""

    def __init__(self, searches: Any, free: list[int], crit: float) -> None:
        s = searches
        if not crit > 0:
            raise NotQuick("the region is a point")
        fit = getattr(s, "model", None) or getattr(s, "fitted", None)
        said = None if fit is None else state_of_checks(fit)
        if said in ("local maximum", "no finite maximum", "unverified"):
            raise NotQuick("the fit is no peak that it can vouch for")
        if s._lr_support() is not None:
            raise NotQuick("the likelihood has a support that can bind")
        if s._lr_reference_deviance() > 0:
            raise NotQuick("a limit of the family is better than the fit")
        self.s, self.free, self.c = s, free, 0.5 * crit
        self.coords = [s._lr_coords()[0][j] for j in free]
        self.box = [s._lr_coords()[1][j] for j in free]
        if any(coord.held for coord in self.coords):
            raise NotQuick("a parameter is on the edge of its space")
        self.hat = np.array(s.params, dtype=float)
        self.u_hat = np.array(
            [coord.to_u(self.hat[j]) for coord, j in zip(self.coords, free)]
        )
        self.best = float(s._lr_reference_nll())
        cov = s._lr_wald_cov_u(s._lr_coords()[0], free, self.hat)
        try:
            self.L = np.linalg.cholesky(np.asarray(cov, dtype=float))
        except (np.linalg.LinAlgError, TypeError, ValueError):
            self.L = self._own_scale()
        if not np.all(np.isfinite(self.L)):
            self.L = self._own_scale()
        self.exact = bool(s._lr_gives_gradient())
        self.zero = np.zeros(len(free))
        self._sides: "list[tuple[Array, float]] | None" = None
        self._tips: "list[Array] | None" = None
        self.failed: "str | None" = None

    def _own_scale(self) -> Array:
        """``L`` from the likelihood's second differences at the fit, for a
        model without a covariance."""
        k = len(self.free)
        steps = np.full(k, 1e-3)
        for j in range(k):
            # (where the deviance rises by about a hundredth)
            for _ in range(20):
                self.L = np.diag(steps)
                f = self.F(np.eye(k)[j])
                if 1e-3 < f < 0.1:
                    break
                more = np.sqrt(0.01 / f) if 0 < f < np.inf else 0.1
                steps[j] *= min(max(more, 0.01), 100.0)
            else:
                raise NotQuick("there is no scale to take steps by")
        self.L = np.diag(steps)
        one = np.eye(k)
        up = np.array([self.F(e) for e in one])
        down = np.array([self.F(-e) for e in one])
        H = np.diag(up + down)
        for i in range(k):
            for j in range(i):
                both = self.F(one[i] + one[j]) + self.F(-one[i] - one[j])
                H[i, j] = H[j, i] = 0.5 * (
                    both - up[i] - up[j] - down[i] - down[j]
                )
        # (H = R R' in units of the steps, and L L' its inverse)
        return self.L @ np.linalg.inv(np.linalg.cholesky(H)).T

    def u(self, z: Array) -> Array:
        return self.u_hat + self.L @ z

    def theta(self, z: Array) -> Array:
        out = self.hat.copy()
        out[self.free] = [
            coord.from_u(v) for coord, v in zip(self.coords, self.u(z))
        ]
        return out

    def F(self, z: Array) -> float:
        """Half the deviance, infinite where there is no likelihood."""
        for (low, high), v in zip(self.box, self.u(z)):
            if (low is not None and v < low) or (
                high is not None and v > high
            ):
                return np.inf
        theta = self.theta(z)
        value = self.s._lr_neg_ll(theta) - self.best
        if np.isfinite(value):
            return float(value)
        if self.s._lr_raw_neg_ll(theta) < self.best:
            raise NotQuick("a likelihood above the fit's was met")
        return np.inf

    def slope(self, z: Array, at: float) -> Array:
        """The slope of ``F``, whose value there is ``at``."""
        if self.exact:
            g = lr_gradient_in(self.s, self.theta(z), self.free, self.coords)
            if g is not None:
                return self.L.T @ g
        return _slope(self.F, z, at)

    def sides(self) -> "list[tuple[Array, float]]":
        """How far the edge is from the estimate along each axis and half way
        between any two, both ways."""
        if self._sides is None:
            k = len(self.free)
            axes = np.eye(k)
            ways = [w for axis in axes for w in (axis, -axis)]
            if k <= _DIAGONALS:
                # (between two axes the edge can bulge where neither tells)
                for i in range(k):
                    for j in range(i):
                        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                            both = a * axes[i] + b * axes[j]
                            ways.append(both / np.sqrt(2.0))
            found = [(way, self._edge(way)) for way in ways]
            self._sides = found
        return self._sides

    def tips(self) -> "list[Array]":
        """The places on the edge where each search coordinate is least and
        greatest, in turn: the region is closed where all are found, and none
        goes beyond another's end."""
        if self._tips is None:
            if self.failed is not None:
                raise NotQuick(self.failed)
            try:
                k = len(self.free)
                places: list[Array] = []
                for j in range(k):
                    for way in (-1.0, 1.0):
                        z = _end_of(self, _Aim(self, j, way), [])
                        # (at once: the others are not looked for)
                        if np.linalg.norm(z) > _SIZE * np.sqrt(2.0 * self.c):
                            raise NotQuick(
                                "the region is not of the covariance's shape"
                            )
                        places.append(z)
                u = np.array([self.u(z) for z in places])
                for j in range(k):
                    least, greatest = u[2 * j, j], u[2 * j + 1, j]
                    much = _FURTHER * (greatest - least)
                    if np.min(u[:, j]) < least - much or (
                        np.max(u[:, j]) > greatest + much
                    ):
                        raise NotQuick("another end is further")
            except NotQuick as why:
                self.failed = str(why)
                raise
            self._tips = places
        return self._tips

    def _edge(self, way: Array) -> float:
        """Where the ray along ``way`` leaves the region, to 1% of ``c``."""
        r0 = np.sqrt(2.0 * self.c)
        low, high, r = 0.0, np.inf, r0
        for _ in range(30):
            f = self.F(r * way)
            if abs(f - self.c) < 0.01 * self.c:
                break
            if f < self.c:
                low = r
            else:
                high = r
            if low > _SIZE * r0 or high < r0 / _SIZE:
                break
            # (``F`` grows about as the square)
            r = r * np.sqrt(self.c / f) if 0 < f < np.inf else 0.5 * r
            if not low < r < high:
                far = np.isfinite(high)
                r = 0.5 * (low + high) if far else 1.5 * low
        if not r0 / _SIZE < r < _SIZE * r0:
            raise NotQuick("the region is not of the covariance's shape")
        return float(r)


def _slope(f: Callable[[Array], float], z: Array, at: float) -> Array:
    out = np.array([f(z + e) for e in np.eye(len(z)) * _STEP])
    return (out - at) / _STEP


def _learnt(B: Array, s: Array, y: Array) -> Array:
    """``B``, a guess of second slopes, with ``B s = y`` (symmetric, of rank
    one)."""
    r = y - B @ s
    d = float(r @ s)
    if abs(d) <= 1e-8 * float(np.linalg.norm(r) * np.linalg.norm(s)):
        return B
    return B + np.outer(r, r) / d


def _across(way: Array) -> Array:
    """Directions at right angles to ``way`` and to each other."""
    q = way / np.linalg.norm(way)
    full = np.linalg.svd(np.eye(len(q)) - np.outer(q, q))[0]
    return full[:, :-1]


class _Aim:
    """``P``, turned so that the end is its greatest value: a function of the
    parameters, or the search coordinate of the free parameter ``k``."""

    def __init__(
        self, region: _Region, psi: "Callable | int", way: float
    ) -> None:
        self.region, self.way = region, way
        self.psi = psi
        self.line = None
        #: The function's own slope in every parameter, where it has one
        self.exact = getattr(psi, "gradient", None)
        if not callable(psi):
            self.line = way * region.L[psi]
            self.start = way * region.u_hat[psi]
        self.kept: dict[bytes, float] = {}

    def __call__(self, z: Array) -> float:
        if self.line is not None:
            return float(self.start + self.line @ z)
        key = z.tobytes()
        if key not in self.kept:
            assert callable(self.psi)
            self.kept[key] = self.way * float(self.psi(self.region.theta(z)))
        return self.kept[key]

    def slope(self, z: Array) -> Array:
        if self.line is not None:
            return self.line
        if self.exact is not None:
            r = self.region
            theta = r.theta(z)
            g = np.asarray(self.exact(theta), dtype=float)[r.free]
            g = g * [c.slope(theta[j]) for c, j in zip(r.coords, r.free)]
            if np.all(np.isfinite(g)):
                return self.way * (r.L.T @ g)
        return _slope(self, z, self(z))


class _End:
    """Where the steps are: the place, ``m``, ``F`` there, both slopes and
    what is known of the second slopes."""

    def __init__(self, region: _Region, z: Array) -> None:
        k = len(z)
        self.z, self.m, self.f = z, np.nan, np.inf
        self.gF = self.gP = np.zeros(k)
        self.BF, self.BP = np.eye(k), np.zeros((k, k))


def _newton(
    region: _Region,
    P: _Aim,
    c: float,
    end: _End,
    steps: int,
    most: float,
    known: "Array | None" = None,
) -> bool:
    """Newton's steps on the equations at the level ``c`` from ``end``, which
    is moved; whether they came to an end, and to another than the one at
    ``known``. A step is held to at most half the
    region's size, and the second slopes across the edge to such as an
    end has."""
    size = max(1.0, 0.5 * np.sqrt(2.0 * c))
    near = _SAME * size
    z, m = end.z, end.m
    f = region.F(z)
    if not np.isfinite(f):
        return False
    gF, gP = region.slope(z, f), P.slope(z)
    for _ in range(steps):
        if not (np.all(np.isfinite(gF)) and np.all(np.isfinite(gP))):
            return False
        if not (gP @ gP > 0 and gF @ gF > 0):
            return False
        if not m > 0:
            m = max(float(gF @ gP) / float(gP @ gP), 1e-12)
        left = gF - m * gP
        off = max(
            float(np.linalg.norm(left) / np.linalg.norm(gF)), abs(f - c) / c
        )
        if off <= most:
            end.z, end.m, end.f, end.gF, end.gP = z, m, f, gF, gP
            return True
        M = end.BF - m * end.BP
        T = _across(gP)
        if T.shape[1]:
            w, V = np.linalg.eigh(T.T @ M @ T)
            if w[0] < 0.1:
                more = np.maximum(np.abs(w), 0.1) - w
                M = M + T @ (V * more) @ V.T @ T.T
        k = len(z)
        A = np.zeros((k + 1, k + 1))
        A[:k, :k], A[:k, k], A[k, :k] = M, -gP, gF
        step = np.linalg.solve(A, -np.append(left, f - c))
        dz, dm = step[:k], float(step[k])
        if known is not None and np.linalg.norm(z + dz - known) < near:
            # (on its way to that one)
            return False
        share = min(1.0, size / max(float(np.linalg.norm(dz)), 1e-300))
        for _ in range(12):
            there = z + share * dz
            after = region.F(there)
            if np.isfinite(after) and abs(after - c) <= max(
                2.0 * abs(f - c), c
            ):
                break
            share *= 0.5
        else:
            return False
        nF, nP = region.slope(there, after), P.slope(there)
        if np.all(np.isfinite(nF)) and np.all(np.isfinite(nP)):
            end.BF = _learnt(end.BF, there - z, nF - gF)
            end.BP = _learnt(end.BP, there - z, nP - gP)
        z, f, gF, gP, m = there, after, nF, nP, m + share * dm
    return False


def _on_the_edge(region: _Region, P: _Aim, end: _End) -> float:
    """``P`` at the end, brought onto the edge along the slope of ``F``."""
    for _ in range(4):
        off = region.F(end.z) - region.c
        if abs(off) <= 1e-10 * max(1.0, region.c):
            return P(end.z)
        end.z = end.z - off * end.gF / float(end.gF @ end.gF)
    raise NotQuick("the edge was not met")


def _ends_there(
    region: _Region, P: _Aim, end: _End, value: float, tips: "list[Array]"
) -> None:
    """Refuse an end that another place goes beyond: a move along the edge, or
    where the same search comes to from the other places on it that are
    known."""
    much = _FURTHER * max(1.0, abs(value))

    def beyond(z: Array, m: float) -> bool:
        # (as far as it goes on the edge itself, to first order)
        f = region.F(z)
        if not np.isfinite(f):
            return False
        return P(z) - (f - region.c) / m > value + much

    for way in _across(end.gP).T:
        for side in (_ASIDE, -_ASIDE):
            if beyond(end.z + side * way, end.m):
                raise NotQuick("a move along the edge goes further")
    at_fit = P(region.zero)
    if len(region.free) == 1:
        return
    places = [*tips, *(r * way for way, r in region.sides())]
    for z in sorted(places, key=P, reverse=True):
        if not P(z) > at_fit or np.linalg.norm(z - end.z) < _SAME:
            continue
        if beyond(z, end.m):
            raise NotQuick("a place on the edge is further")
        if np.linalg.norm(_seen_from(region, P, z) - end.z) < _SAME:
            continue
        other = _End(region, z)
        if _newton(region, P, region.c, other, _OTHER_STEPS, 1e-3, end.z):
            if beyond(other.z, other.m):
                raise NotQuick("another end is further")


def _seen_from(region: _Region, P: _Aim, z: Array) -> Array:
    """Where the end is as the place ``z`` has it: with ``F`` as bent as the
    covariance says and ``P`` straight on from there. That is exact on an
    ellipse."""
    f = region.F(z)
    gF, gP = region.slope(z, f), P.slope(z)
    size = np.sqrt(max(float(gF @ gF) + 2.0 * (region.c - f), 0.0))
    return z - gF + size * gP / float(np.linalg.norm(gP))


def _region(searches: Any, free: list[int], crit: float) -> _Region:
    """The region at ``crit``, kept."""
    kept = searches.__dict__.setdefault("_lr_quick_regions", {})
    key = (tuple(free), crit)
    if key not in kept:
        kept[key] = _Region(searches, free, crit)
    return kept[key]


def extreme(
    searches: Any,
    psi: "Callable[[Array], float] | int",
    free: list[int],
    crit: float,
    way: float,
) -> tuple[float, Array]:
    """The end on the side ``way`` (-1 the lower, 1 the upper) of ``psi``, a
    function of every parameter, or of the search coordinate of the parameter
    ``free[psi]``, over the region of ``searches`` at ``crit``; and the
    parameters there. :class:`NotQuick` where it is not found here.

    A family's own way comes first: ``dist._lr_quick_end(searches, psi, free,
    crit, way)``, or the method of that name of the searches themselves without
    their name, with the same arguments and answer, or ``None`` where it does
    not have the end. What it says is taken as it is."""
    own = getattr(searches, "_lr_quick_end", None)
    theirs = getattr(searches.dist, "_lr_quick_end", None)
    with np.errstate(all="ignore"):
        try:
            found = own(psi, free, crit, way) if own is not None else None
            if found is None and theirs is not None:
                found = theirs(searches, psi, free, crit, way)
            if found is not None:
                return found
            region = _region(searches, free, crit)
            tips = region.tips()
            if callable(psi):
                P = _Aim(region, psi, way)
                z = _end_of(region, P, tips)
                return way * P(z), region.theta(z)
            z = tips[2 * psi + (way > 0)]
            return float(region.u(z)[psi]), region.theta(z)
        except (np.linalg.LinAlgError, ArithmeticError):
            raise NotQuick("the steps could not be solved for") from None


def _end_of(region: _Region, P: _Aim, tips: "list[Array]") -> Array:
    """Where on the edge ``P`` is greatest."""
    region.sides()
    g = P.slope(region.zero)
    long = float(np.linalg.norm(g))
    if not (np.isfinite(long) and long > 1e-10):
        raise NotQuick("the function is level at the estimate")
    end = _End(region, 0.5 * np.sqrt(2.0 * region.c) * g / long)
    if not _newton(region, P, 0.25 * region.c, end, _STEPS, 1e-2):
        raise NotQuick("the steps came to no end")
    end.z, end.m = 2.0 * end.z, 2.0 * end.m
    if not _newton(region, P, region.c, end, _STEPS, _LEFT):
        raise NotQuick("the steps came to no end")
    value = _on_the_edge(region, P, end)
    if not np.isfinite(value):
        raise NotQuick("the function is not a number at the end")
    if is_far(region.theta(end.z), region.hat):
        raise NotQuick("the end is far out")
    _ends_there(region, P, end, value, tips)
    return end.z
