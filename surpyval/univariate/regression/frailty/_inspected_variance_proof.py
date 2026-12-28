r"""Whether a gamma or a lognormal frailty fit with units inspected (left or
interval censored rows beside failures and running units) is the maximum: a
ceiling on the log-likelihood over every variance and all other parameters. For
a Weibull or an Exponential baseline with one cause, asked for by
``maximum_check()``. The proofs are in docs/proofs/frailty.rst.

- *At one variance* the log-likelihood is concave in the other parameters
  (Theorem 15), so tangent planes close to its highest point bound it
  (:meth:`Profile.at`). Each group's integral over its log frailty is a sum
  with the step and the ends of Lemma 5 (:meth:`Data.nodes`).
- *Between two variances* the best log-likelihood is a known concave function
  of ``nu = 1 / theta`` plus a convex one (Theorem 9a): the chords and
  tangents of ``_variance_proof``, by ``_other_variance_proof._intervals``.
- *A variance without end* (Theorem 17): a held group, one with a unit still
  running at some age and one failed by some age, has at most the highest
  density of its log frailty times the integral of its likelihood over all of
  them, the others at most 1. The sum of the logs of those integrals is
  concave, and bounded by planes in its turn (:func:`_end`).
- *Next to a variance of 0* (Theorem 19a and "How it is used"): Taylor's
  formula in the frailty, on a simplex that the best parameters can't leave
  (:func:`_beside_none`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import digamma, gammaln

from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    ceiling,
    inverse_root,
    not_below_rounding,
)

from ._inspected_existence import _own_columns
from ._other_variance_proof import _intervals
from ._variance_proof import Ceiling, Known

FAMILIES = ("gamma", "lognormal")
_EPS = float(np.finfo(float).eps)
_ALLOWED = 0.9 * PROVEN_WITHIN
#: The most values of the integrands worked out at once: past it nothing is
#: proven.
_MOST_VALUES = 3_000_000
#: How far the integrand has fallen, in its log, where the sum is cut off
#: (Lemma 5 asks for 45).
_FALL = 50.0


class Data:
    """The rows of a fit, in the order of their groups, and the atoms of each:
    the log cumulative hazard, at a frailty of 1, is ``Y phi + offset`` at the
    row's own age (``low``) and at the age by which it had failed (``high``),
    ``phi`` the level, the shape of a Weibull and the coefficients."""

    def __init__(
        self,
        low: npt.NDArray,
        high: npt.NDArray,
        n: npt.NDArray,
        Z: npt.NDArray,
        inv: npt.NDArray,
        shaped: bool,
    ) -> None:
        order = np.argsort(inv, kind="stable")
        low, high, n, Z, inv = (a[order] for a in (low, high, n, Z, inv))
        self.n, self.inv, self.shaped, self.Z = n, inv, shaped, Z
        self.ages = low, high
        self.exact = low == high
        self.running = np.isinf(high)
        self.inspected = ~self.exact & ~self.running
        self.floor = low > 0
        self.G = int(inv.max()) + 1
        self.starts = np.searchsorted(inv, np.arange(self.G))
        ages = np.log(np.where(self.floor, low, high))
        self.middle = float(ages.mean())
        self.means = Z.mean(axis=0) if Z.size else np.zeros(Z.shape[1])
        self.low = self._atoms(low, self.floor)
        self.high = self._atoms(high, ~self.running)
        self.d = self.low[0].shape[1]
        died = self.exact * n
        self.events = float(died.sum())
        self.constant = -float(died @ np.where(self.exact, ages, 0.0))
        # The factors of a group that cost its integral's error something
        self.m = self.sum(n * ~self.running)
        held = np.zeros(self.G)
        for which in (self.floor, ~self.running):
            held += self.sum(which.astype(float)) > 0
        self.held = (held == 2) | (self.sum(self.exact.astype(float)) > 0)
        self.rounding = (64.0 + 2.0 * n.size) * _EPS

    def kept(self, keep: npt.NDArray, inv: npt.NDArray) -> "Data":
        """The rows ``keep`` alone, of the groups ``inv``, with the columns
        and the middles of all."""
        low, high = self.ages
        out = Data(
            low[keep], high[keep], self.n[keep], self.Z[keep], inv, self.shaped
        )
        out.low = self.low[0][keep], self.low[1][keep]
        out.high = self.high[0][keep], self.high[1][keep]
        return out

    def to_phi(self, params: npt.NDArray, beta: npt.NDArray) -> npt.NDArray:
        """A fit's parameters as this has them."""
        at_means = float(self.means @ beta)
        if self.shaped:
            alpha, b = params
            level = b * (self.middle - np.log(alpha))
            return np.array([level + at_means, b, *beta], dtype=float)
        return np.array([np.log(params[0]) + at_means, *beta], dtype=float)

    def from_phi(self, phi: npt.NDArray) -> "list[tuple]":
        """And the other way round, as ``_variance_proof.Layout`` does."""
        beta = phi[1 + self.shaped :]
        level = phi[0] - float(self.means @ beta)
        if self.shaped:
            alpha = np.exp(self.middle - level / phi[1])
            return [(np.array([alpha, phi[1]]), beta)]
        return [(np.array([np.exp(level)]), beta)]

    def _atoms(
        self, x: npt.NDArray, there: npt.NDArray
    ) -> "tuple[npt.NDArray, npt.NDArray]":
        ages = np.log(np.where(there, x, 1.0))
        columns = [np.ones(x.size)]
        if self.shaped:
            columns.append(np.where(there, ages - self.middle, 0.0))
            offset = np.zeros(x.size)
        else:
            offset = np.where(there, ages, 0.0)
        return np.column_stack([*columns, self.Z - self.means]), offset

    def sum(self, values: npt.NDArray) -> npt.NDArray:
        """The sums over each group's rows."""
        return np.add.reduceat(values, self.starts, axis=0)

    def hazards(self, phi: npt.NDArray) -> "tuple[npt.NDArray, npt.NDArray]":
        """The cumulative hazards of the rows at their two ages: 0 at none,
        and the one of a failure or a running unit in ``low`` alone."""
        A = np.where(self.floor, np.exp(self.low[0] @ phi + self.low[1]), 0.0)
        B = np.exp(self.high[0] @ phi + self.high[1])
        return A, np.where(self.inspected, B, 0.0)

    def factors(
        self, A: npt.NDArray, B: npt.NDArray, w: npt.NDArray
    ) -> "tuple[npt.NDArray, ...]":
        """The logs of the rows' factors at the log frailties ``w`` (a row of
        them for each group), without ``b`` and the ages; and their first
        and second derivatives in the logs of ``A`` and of ``B``."""
        u = np.exp(np.minimum(w, 600.0))[self.inv]
        a, b = A[:, None] * u, B[:, None] * u
        exact, seen = self.exact[:, None], self.inspected[:, None]
        n = self.n[:, None]
        log_a = np.where(
            exact, np.log(np.where(exact, A[:, None], 1.0)) + w[self.inv], 0.0
        )
        gap = np.where(seen, b - a, 1.0)
        q = np.where(seen, np.exp(-gap), 0.0)
        p = np.where(seen, -1.0 / np.expm1(-gap), 1.0)
        value = log_a - a - np.where(seen, np.log(p), 0.0)
        # (each product with one factor of p, which can be near 1 / 0)
        ap, bp = a * p, np.where(seen, b * p, 0.0)
        by_a = np.where(exact, 1.0 - a, -ap)
        by_b = q * bp
        aa = np.where(exact, -a, -ap - q * ap * ap)
        ab = q * ap * bp
        bb = q * bp * (1.0 - bp)
        return tuple(n * v for v in (value, by_a, by_b, aa, ab, bb))

    def nodes(
        self, A: npt.NDArray, B: npt.NDArray, nu: float, family: str
    ) -> "tuple[npt.NDArray, npt.NDArray]":
        """The log frailties of each group's sum, and its steps: Lemma 5,
        with what it asks of the slopes' integrals too."""
        n, inv, G = self.n, self.inv, self.G

        def log_f(w: npt.NDArray) -> "tuple[npt.NDArray, ...]":
            parts = self.factors(A, B, w[:, None])
            value, one, two = (
                self.sum(v[:, 0])
                for v in (
                    parts[0],
                    parts[1] + parts[2],
                    parts[3] + 2.0 * parts[4] + parts[5],
                )
            )
            e = np.exp(np.minimum(w, 600.0))
            if family == "gamma":
                return (
                    value + nu * (w - e),
                    one + nu * (1.0 - e),
                    two - nu * e,
                )
            return value - 0.5 * nu * w**2, one - nu * w, two - nu

        # The highest point, by Newton's method between two bounds
        below, above = np.full(G, -700.0), np.full(G, 300.0)
        w = np.zeros(G)
        for _ in range(200):
            _, one, two = log_f(w)
            below = np.where(one > 0, w, below)
            above = np.where(one > 0, above, w)
            step = w - one / np.where(two < 0, two, -1.0)
            good = (step > below) & (step < above) & (two < 0)
            step = np.clip(step, w - 5.0, w + 5.0)
            new = np.where(good, step, 0.5 * (below + above))
            if np.all(np.abs(new - w) < 1e-9 * (1.0 + np.abs(w))):
                break
            w = new
        top = log_f(w)[0]
        x0 = np.zeros(G)
        np.maximum.at(
            x0, inv, np.where(self.inspected, (B - A) * np.exp(w)[inv], 0.0)
        )
        K = self.m + 1.0 + nu
        if family == "lognormal":
            K = K + nu * np.maximum(-w, 0.0) + x0 + np.sqrt(nu)
        step = np.minimum(0.33 / np.sqrt(K), 0.12)
        ends = []
        for sign, more, rate in ((-1.0, x0, 0.0), (1.0, 0.0 * x0, 1.0)):
            # As far as the slopes' integrands have fallen that much too
            t = np.full(G, 1.0)
            for _ in range(60):
                fallen = top - log_f(w + sign * t)[0]
                short = ~(fallen >= _FALL + more + rate * t)
                if not short.any():
                    break
                t = np.where(short, 1.3 * t, t)
            else:
                t = np.full(G, np.inf)
            ends.append(t)
        size = float(np.max((ends[0] + ends[1]) / step))
        if not size * n.size < _MOST_VALUES:
            return np.full((G, 1), np.nan), step
        k = np.arange(int(np.ceil(size)) + 2)
        return (w - ends[0])[:, None] + step[:, None] * k, step

    def terms(
        self, phi: npt.NDArray, nu: "float | None", family: str
    ) -> "tuple[float, npt.NDArray, npt.NDArray, float]":
        """The log-likelihood at ``phi`` and the variance ``1 / nu`` (0 for
        ``None``), its slope, minus its second derivative and the size of
        its terms. At ``nu = 0`` the log integrals of the groups' likelihoods
        over all log frailties, for the gamma."""
        nothing = np.full(self.d, np.nan)
        bad = -np.inf, nothing, np.full((self.d, self.d), np.nan), 1.0
        if self.shaped and not phi[1] > 0:
            return bad
        with np.errstate(all="ignore"):
            A, B = self.hazards(phi)
            if nu is None:
                w, step = np.zeros((self.G, 1)), np.ones(self.G)
            else:
                w, step = self.nodes(A, B, nu, family)
                if not np.all(np.isfinite(w)):
                    return bad
            parts = self.factors(A, B, w)
            logs = self.sum(parts[0])
            known = 0.0
            if nu is not None:
                if family == "gamma":
                    logs = logs + nu * (w - np.exp(np.minimum(w, 600.0)))
                    if nu > 0:
                        known = nu * np.log(nu) - float(gammaln(nu))
                else:
                    logs = logs - 0.5 * nu * w**2
                    known = 0.5 * np.log(nu / (2.0 * np.pi))
            top = logs.max(axis=1)
            p = np.exp(logs - top[:, None])
            total = p.sum(axis=1)
            value = top + np.log(total * step)
            p = (p / total[:, None])[self.inv]
            by_a, by_b, aa, ab, bb = (np.sum(p * v, axis=1) for v in parts[1:])
            YA, YB = self.low[0], self.high[0]
            slope = by_a @ YA + by_b @ YB
            info = -(YA * aa[:, None]).T @ YA - (YB * bb[:, None]).T @ YB
            cross = (YA * ab[:, None]).T @ YB
            info = info - cross - cross.T
            if nu is not None:
                T = parts[1][:, :, None] * YA[:, None, :]
                T = T + parts[2][:, :, None] * YB[:, None, :]
                T = self.sum(T)
                P = p[self.starts]
                mean = np.einsum("gq,gqi->gi", P, T)
                info -= np.einsum("gq,gqi,gqj->ij", P, T, T) - mean.T @ mean
            out = float(value.sum()) + self.G * known
            size = float(np.abs(value).sum()) + self.G * abs(known) + 1.0
            size += float(np.abs(phi) @ np.abs(self.low[0]).sum(axis=0))
            if self.shaped:
                out += self.events * float(np.log(phi[1]))
                slope[1] += self.events / phi[1]
                info[1, 1] += self.events / phi[1] ** 2
                size += self.events * abs(float(np.log(phi[1])))
        return out, slope, info, size

    def inside(self, phi: npt.NDArray) -> bool:
        """Whether the shape is above 0."""
        return bool(not self.shaped or phi[1] > 0)

    def solve(
        self,
        phi: npt.NDArray,
        nu: "float | None",
        family: str,
        free: npt.NDArray,
    ) -> npt.NDArray:
        """The best ``phi`` by Newton's method in the columns ``free``."""
        phi = phi.copy()
        value, slope, info, size = self.terms(phi, nu, family)
        for _ in range(60):
            try:
                step = np.linalg.solve(info[np.ix_(free, free)], slope[free])
            except np.linalg.LinAlgError:
                break
            length = float(step @ slope[free])
            if not np.isfinite(length) or abs(length) < 1e-17:
                break
            full = np.zeros(self.d)
            full[free] = step
            t = 1.0 / max(1.0, float(np.abs(self.low[0] @ full).max()) / 3.0)
            for _ in range(40):
                new = self.terms(phi + t * full, nu, family)
                if new[0] >= value - self.rounding * size:
                    break
                t *= 0.5
            else:
                break
            phi = phi + t * full
            value, slope, info, size = new
        return phi

    def top(
        self,
        phi: npt.NDArray,
        nu: "float | None",
        family: str,
        free: npt.NDArray,
    ) -> "tuple[float, float, npt.NDArray | None]":
        """The value at ``phi``, the most that it can be anywhere in the
        columns ``free`` (``inf`` where that is not shown), and a standard
        error in every direction."""
        value, slope, info, size = self.terms(phi, nu, family)
        pick = info[np.ix_(free, free)]
        S = inverse_root(pick) if np.all(np.isfinite(pick)) else None
        if S is None:
            return value, np.inf, None

        def full(part: npt.NDArray) -> npt.NDArray:
            out = phi.copy()
            out[free] = part
            return out

        gap = ceiling(
            lambda v: self.terms(full(v), nu, family)[1][free],
            phi[free],
            S,
            lambda v: self.inside(full(v)),
            slope[free],
        )
        if gap is None:
            return value, np.inf, S
        return value, value + gap + self.rounding * size, S


class _Scale:
    """What ``_other_variance_proof._intervals`` asks of a family."""

    scaled = False


class Profile:
    """The best log-likelihood at each ``nu``, for ``_intervals``."""

    family = _Scale()

    def __init__(self, data: Data, family: str, phi: npt.NDArray) -> None:
        self.atoms, self.phi, self.law = data, phi, family
        self.free = np.arange(data.d)
        self.solved: dict[float, npt.NDArray] = {}
        self.tops: dict[float, float] = {}
        self.values: dict[float, float] = {}
        G = float(data.G)
        self.known = None
        if family == "gamma":
            self.known = Known(
                lambda nu: G * (nu * np.log(nu) - gammaln(nu)),
                lambda nu: G * (np.log(nu) + 1.0 - digamma(nu)),
                lambda nu: 1e-14 * G * (1.0 + nu * (1.0 + np.abs(np.log(nu)))),
            )

    def at(self, nu: float) -> float:
        """The most that the log-likelihood can be at ``nu``."""
        if nu not in self.tops:
            start = self.phi
            if self.solved:
                near = min(self.solved, key=lambda k: abs(np.log(k / nu)))
                start = self.solved[near]
            phi = self.atoms.solve(start, nu, self.law, self.free)
            value, top, _ = self.atoms.top(phi, nu, self.law, self.free)
            self.solved[nu], self.values[nu], self.tops[nu] = phi, value, top
        return self.tops[nu]


def _end(
    data: Data, family: str, phi: npt.NDArray, best: float
) -> "float | None":
    """The ``nu`` up to which the log-likelihood is nowhere above ``best``
    (Theorem 17), or ``None`` where that is not shown."""
    if not data.held.any():
        return None
    keep = data.held[data.inv]
    inv = np.unique(data.inv[keep], return_inverse=True)[1]
    held = data.kept(keep, inv)
    own = _own_columns(held.Z, inv) + 1 + held.shaped
    free = np.r_[np.arange(1, 1 + held.shaped), own].astype(int)
    start = phi.copy()
    start[np.setdiff1d(np.arange(held.d), free)] = 0.0
    if free.size:
        start = held.solve(start, 0.0, "gamma", free)
        most = held.top(start, 0.0, "gamma", free)[1]
    else:
        value, _, _, size = held.terms(start, 0.0, "gamma")
        most = value + held.rounding * size
    if not np.isfinite(most):
        return None
    G = float(held.G)

    def density(nu: float) -> float:
        """The log of the highest density of the log frailty."""
        if family == "gamma":
            return nu * np.log(nu) - nu - float(gammaln(nu))
        return 0.5 * float(np.log(nu / (2.0 * np.pi)))

    # (it rises with nu)
    low, high = 1e-12, 1e8
    if G * density(low) + most > best:
        return None
    for _ in range(80):
        nu = float(np.sqrt(low * high))
        if G * density(nu) + most <= best:
            low = nu
        else:
            high = nu
    return low * (1.0 - 1e-9)


def _logs_near_1(
    data: Data, A0: Any, A1: Any, B0: Any, B1: Any, r: float, family: str
) -> "tuple[npt.NDArray, ...]":
    """The most, for each group, of the size of the first four derivatives of
    the log of its likelihood given its frailty, in the frailty for the gamma
    and in its log for the lognormal, no further than ``r`` from the frailty 1
    (Theorem 19a). ``A0`` to ``A1`` and ``B0`` to ``B1`` hold the cumulative
    hazards."""
    n, exact, seen = data.n, data.exact, data.inspected
    if family == "gamma":
        s0, s1 = 1.0 - r, 1.0 + r
    else:
        s0, s1 = np.exp(-r), np.exp(r)
    # Of tau, between A and B with a density e^(-s t): its mean lies between
    # A and the lower of B and A + 1 / s, and the sizes of its next cumulants
    gap = np.where(seen, B1 - A0, 0.0)
    if family == "gamma":
        far = np.minimum(B1, A1 + 1.0 / s0)
        two = np.minimum(1.0 / s0**2, gap**2 / 4.0)
        three = np.minimum(28.0 / s0**3, gap * two)
        four = np.minimum(72.0 / s0**4, gap**2 * two) + 3.0 * two**2
        by = 1.0 * (exact | seen)
        low = np.where(seen, far, A1)
        ones = by / s1 - low, by / s0 - A0
        seconds = by / s0**2 + np.where(seen, two, 0.0)
        thirds = 2.0 * by / s0**3 + np.where(seen, three, 0.0)
        fourths = 6.0 * by / s0**4 + np.where(seen, four, 0.0)
    else:
        a0, a1, b1, gap = s0 * A0, s1 * A1, s1 * B1, s1 * gap
        far = np.where(seen, np.minimum(b1, a1 + 1.0), a1)
        two = np.minimum(1.0, gap**2 / 4.0)
        three = np.minimum(28.0, gap * two)
        four = np.minimum(72.0, gap**2 * two) + 3.0 * two**2
        ones = 1.0 * (exact | seen) - far, 1.0 * (exact | seen) - a0
        two, three, four = (np.where(seen, v, 0.0) for v in (two, three, four))
        seconds = far + two
        thirds = far + 3.0 * two + three
        fourths = far + 7.0 * two + 6.0 * three + four
    size = np.maximum(
        np.abs(data.sum(n * ones[0])), np.abs(data.sum(n * ones[1]))
    )
    return size, *(data.sum(n * v) for v in (seconds, thirds, fourths))


def _remainder(
    data: Data, hazards: tuple, least: npt.NDArray, family: str, theta: float
) -> npt.NDArray:
    """What Theorem 19a leaves for each group beside the terms of the second
    and the third order, as a share of its likelihood at the frailty 1, whose
    log is ``least`` or more."""
    r = min(0.9, float(np.sqrt(120.0 * theta)))
    A0, A1, B0, B1 = hazards
    logs = _logs_near_1(data, A0, A1, B0, B1, r, family)
    one, two, three, four = logs
    fourth = one**4 + 6.0 * one**2 * two + 3.0 * two**2
    fourth = (fourth + 4.0 * one * three + four) * np.exp(r * one)
    if family == "gamma":
        moment = 3.0 * theta**2 + 6.0 * theta**3
        eighth = 105.0 + 2380.0 * theta + 7308.0 * theta**2 + 5040 * theta**3
        chance = 2.0 * np.exp(-(r**2) / (2.0 * theta * (1.0 + r)))
    else:
        moment, eighth = 3.0 * theta**2, 105.0
        chance = 2.0 * np.exp(-(r**2) / (2.0 * theta))
    out = moment / 24.0 * fourth
    # Past r: a likelihood is at most e^-1 for each failure, and the terms
    # up to the third order are taken off there
    failures = data.sum(data.n * data.exact)
    out = out + chance * np.exp(-failures - least)
    away = np.sqrt(eighth * theta**4 * chance)
    second = one**2 + two
    third = one**3 + 3.0 * one * two + three
    cut = 1.0 / r**4 + one / r**3 + second / (2 * r**2) + third / (6 * r)
    return out + away * cut


def _taylor(
    data: Data, family: str, corners: npt.NDArray, theta: float
) -> "tuple[npt.NDArray, npt.NDArray]":
    """The numbers ``x_g`` and ``y_g`` of "How it is used", which hold at
    every variance up to ``theta`` and all parameters in the simplex of the
    ``corners``."""
    n = data.n
    hazards = [data.hazards(p) for p in corners]
    A = np.array([h[0] for h in hazards])
    B = np.array([h[1] for h in hazards])
    A0, A1, B0, B1 = A.min(axis=0), A.max(axis=0), B.min(axis=0), B.max(axis=0)
    zero = np.zeros((data.G, 1))
    logs = np.array([data.factors(a, b, zero)[0][:, 0] for a, b in hazards])
    least = np.min([data.sum(v) for v in logs], axis=0)
    seen = data.inspected
    narrow = np.where(seen, np.maximum(B0 - A1, 0.0), 0.0)
    wide = np.where(seen, B1 - A0, 0.0)
    mean0 = np.where(seen, A0 + _mean(np.maximum(B0 - A0, 0.0)), A0)
    mean1 = np.where(seen, A1 + _mean(np.maximum(B1 - A1, 0.0)), A1)
    var0 = np.where(seen, _variance(narrow), 0.0)
    var1 = np.where(seen, _variance(wide), 0.0)
    low = data.m - data.sum(n * mean1)
    high = data.m - data.sum(n * mean0)
    square1 = np.maximum(low**2, high**2)
    square0 = np.where(low * high > 0, np.minimum(low**2, high**2), 0.0)
    upper = square1 - data.m + data.sum(n * var1)
    lower = square0 - data.m + data.sum(n * var0)
    rest = _remainder(data, (A0, A1, B0, B1), least, family, theta) / theta
    if family == "gamma":
        size = np.sqrt(square1)
        third = size**3 + 3.0 * size * data.m
        third = third + 2.0 * data.m + data.sum(n * wide)
        rest = rest + theta / 3.0 * third
    else:
        upper, lower = upper + high, lower + low
    lost = 1e-12 * (1.0 + square1 + data.m)
    return 0.5 * upper + rest + lost, 0.5 * lower - rest - lost


def _mean(gap: npt.NDArray) -> npt.NDArray:
    """The mean of an exponential variable known to be below ``gap``."""
    small = gap < 1e-4
    x = np.where(small, 1.0, np.minimum(gap, 600.0))
    return np.where(small, 0.5 * gap - gap**2 / 12.0, 1.0 - x / np.expm1(x))


def _variance(gap: npt.NDArray) -> npt.NDArray:
    """Its variance."""
    small = gap < 1e-2
    x = np.where(small, 1.0, np.minimum(gap, 600.0))
    out = 1.0 - x**2 * np.exp(-x) / np.expm1(-x) ** 2
    return np.where(small, gap**2 / 12.0 * (1.0 - gap**2 / 20.0), out)


def _simplex(
    data: Data, phi: npt.NDArray, S: npt.NDArray, delta: float
) -> "npt.NDArray | None":
    """The corners of the set where ``d + 1`` planes that touch the
    log-likelihood without a frailty are all at least ``delta`` below its
    value at ``phi``; ``None`` where that has no end."""
    d = data.d
    value = data.terms(phi, None, "gamma")[0]
    out = np.vstack([np.eye(d), np.full(d, (1.0 - np.sqrt(d + 1.0)) / d)])
    out = out - out.mean(axis=0)
    out = out / np.linalg.norm(out, axis=1)[:, None]
    points = phi + np.sqrt(2.0 * delta) * out @ S.T
    slopes, offs = [], []
    for p in points:
        if not data.inside(p):
            return None
        v, slope, _, _ = data.terms(p, None, "gamma")
        slopes.append(S.T @ slope)
        # (the plane at phi, less the level: 0 or more)
        offs.append(v - slope @ (p - phi) - value + delta)
    M, off = np.array(slopes), np.array(offs)
    if not np.all(np.isfinite(M)):
        return None
    mix = np.linalg.solve(
        np.vstack([M.T, np.ones(d + 1)]), np.r_[np.zeros(d), 1.0]
    )
    if not np.all(mix > 1e-3 / d):
        return None
    corners = []
    for k in range(d + 1):
        others = np.delete(np.arange(d + 1), k)
        # (a little outside, for the rounding)
        z = np.linalg.solve(M[others], -off[others]) * (1.0 + 1e-9)
        corners.append(phi + S @ z)
    if not all(data.inside(p) for p in corners):
        return None
    return np.array(corners)


def _beside_none(
    data: Data, family: str, phi: npt.NDArray, top: float, S: Any, room: float
) -> "tuple[float, float] | None":
    """A variance up to which the log-likelihood is nowhere more than
    ``room`` above ``top``, the most that it is without a frailty, and the most
    that it is there. ``phi`` is the best fit without one."""
    for theta in 0.1 * 0.5 ** np.arange(30.0):
        first = _taylor(data, family, phi[None, :], theta)
        most = theta * max(float(first[0].sum()) + _q(first[1], theta), 1e-3)
        for more in (1.5, 4.0, 12.0):
            delta = more * most
            if not np.isfinite(delta) or delta > 10.0:
                break
            corners = _simplex(data, phi, S, delta)
            if corners is None:
                continue
            F = float(_taylor(data, family, corners, theta)[0].sum())
            q = _q(_taylor(data, family, phi[None, :], theta)[1], theta)
            if not theta * max(F + q, 0.0) < 0.999 * delta:
                continue
            above = theta * max(F, 0.0)
            if above <= room:
                return float(theta), top + above
            break
    return None


def _q(y: npt.NDArray, theta: float) -> float:
    """``q`` of "How it is used"."""
    if not np.all(theta * y > -1.0):
        return np.inf
    return float(np.sum(np.maximum(-np.log1p(theta * y) / theta, 0.0)))


def cover(data: Data, family: str, phi: npt.NDArray, theta: float) -> Ceiling:
    """The most that the log-likelihood can be above its value at ``phi``
    and ``theta``, over every variance and all parameters."""
    free = np.arange(data.d)
    none = data.solve(phi, None, family, free)
    value, top, S = data.top(none, None, family, free)
    if not np.isfinite(top) or S is None:
        return Ceiling(None, reason="the fit without a frailty is not proven")
    nu = 1.0 / theta if theta > 0 else None
    best = data.terms(phi, nu, family)[0]
    if not np.isfinite(best):
        return Ceiling(None, reason="the integrals take too many values")
    if value > best + PROVEN_WITHIN:
        return Ceiling(None, (0.0, none, value - best), "lower")
    limit = best + _ALLOWED
    near = _beside_none(data, family, none, top, S, limit - top)
    if near is None:
        return Ceiling(None, reason="next to a variance of 0")
    first, beside = near
    low = _end(data, family, phi, best)
    if low is None:
        return Ceiling(None, reason="a variance without end")
    if low >= 1.0 / first:
        return Ceiling(max(beside - best, 0.0), at=best)
    profile = Profile(data, family, none)
    if nu is not None:
        profile.solved[nu] = phi
    return _intervals(profile, best, limit, low, 1.0 / first, theta, beside)


def prove_inspected(
    x: npt.NDArray,
    c: npt.NDArray,
    n: npt.NDArray,
    Z: npt.NDArray,
    inv: npt.NDArray,
    shaped: bool,
    params: npt.NDArray,
    beta: npt.NDArray,
    family: str,
    theta: float,
    neg_ll: float,
) -> Ceiling:
    """Whether the fit with the baseline's ``params``, the coefficients
    ``beta``, the variance ``theta`` and the negative log-likelihood
    ``neg_ll`` is the maximum. The rows are as
    ``_inspected_existence.has_maximum`` takes them."""
    if family not in FAMILIES:
        return Ceiling(
            None, reason="there is no proof for this law and units inspected"
        )
    low = np.where(c == -1, 0.0, x[:, 0])
    high = np.where(c == 1, np.inf, x[:, 1])
    keep = (n > 0) & ((low > 0) | (high < np.inf))
    low, high, n, Z = low[keep], high[keep], n[keep], Z[keep]
    if np.any(high <= 0):
        return Ceiling(None, reason="a failure at age 0")
    inv = np.unique(inv[keep], return_inverse=True)[1]
    data = Data(low, high, n, Z, inv, shaped)
    phi = data.to_phi(params, beta)
    if not np.all(np.isfinite(phi)):
        return Ceiling(None, reason="the fit has a parameter without end")
    with np.errstate(all="ignore"):
        found = cover(data, family, phi, theta)
    if found.better is not None:
        t, point, by = found.better
        return found._replace(better=(t, data.from_phi(point), by))
    if found.gap is None:
        return found
    # (the fit has a rule of its own for the integrals)
    gap = found.gap + abs(found.at + data.constant + neg_ll)
    if gap > PROVEN_WITHIN:
        return Ceiling(None, reason="the fit's own rule for the integral")
    return found._replace(gap=not_below_rounding(gap, neg_ll))
