r"""Proof that a shared lognormal or inverse Gaussian frailty fit is the
maximum over every variance, made on request (it takes a few times as long as
the fit): :mod:`._variance_proof` for the families that have no logarithm of a
sum in them.

The rows are failures and units still running, without late entry, under a
Weibull or an Exponential baseline, so that each cumulative hazard is
:math:`e^{y'\phi}`. A group with ``D`` failures and the cumulative hazard
:math:`H = \sum_m e^{y_m'\phi}` has, with :math:`v` the log-frailty,

.. math::
    \ln I(D, H) = \ln \int e^{D v - H e^v} \, p_\theta(v) \, dv .

**One peak at each variance.** The exponent :math:`D v - \sum_m e^{y_m'\phi +
v}` is concave in :math:`(\phi, v)` together, and so is :math:`\ln p_\theta`
in ``v``: :math:`-v^2 / (2 \theta)` for the lognormal, and :math:`-v / 2 -
(\cosh v - 1) / \theta` for the inverse Gaussian. Integrated over ``v`` it
stays log-concave in :math:`\phi` (Prekopa 1973). (Any factor that is
log-concave in the same way does as well, such as the probability of an
interval; the gamma's density is another. The positive stable's is log-concave
only for :math:`\alpha \le 1/2`.) Planes close to the best point then bound
the log-likelihood (``maximum_proof.ceiling``).

**One number is left.** With :math:`\nu = 1 / \theta` both densities are
:math:`\sqrt{\nu / 2 \pi} \; e^{r(v) - \nu q(v)}`. An integral of
exponentials linear in :math:`\nu` is log-convex in it, whatever
:math:`\phi`, and a maximum of convex functions is convex: the profile is
:math:`\tfrac{G}{2} \ln \nu`, concave and known, plus a convex function, for
``G`` groups. The intervals of ``_variance_proof`` follow.

For the inverse Gaussian there is a second way, which goes on to :math:`\nu =
0`. With :math:`u = \nu y` and :math:`S = \nu H`, which moves only the scale
of the baseline, :math:`I` is

.. math::
    e^\nu \int y^{D - 3/2} e^{-S y - 1 / (2 y) - \nu^2 y / 2} \, dy / \sqrt{2
    \pi}

times what the failures' hazards give back: log-convex in :math:`\mu =
\nu^2`, and :math:`G \nu = G \sqrt \mu` is concave. Each interval takes the
lower of its two ceilings.

**A variance without end.** The lognormal's integral is at most
:math:`\sqrt{\nu / 2 \pi} \; \Gamma(D) H^{-D}` for a group with a failure,
and at most 1 for the others. The maximum of the product over :math:`\phi` is
the one that the gamma frailty has there; where it is finite the
log-likelihood goes to minus infinity as :math:`\tfrac12 \ln \nu` for each
group with a failure. For the inverse Gaussian the integral at :math:`\mu =
0` is the positive stable's with :math:`\alpha = 1/2`: the likelihood has a
finite limit there, and rises from it by ``G`` for each unit of
:math:`\nu`. So *its best variance is always finite*.

**A variance next to 0** (:math:`\theta \le \theta_1`). Let ``F`` be at least
the slope in :math:`\theta` of the log-likelihood in a ball of parameters
around the best without a frailty (:func:`_slope`). On the edge of the ball
the log-likelihood is then at most that without a frailty there, which has
fallen by a known amount, plus :math:`\theta_1 F`. Where that is below its
value at the centre, the best parameters are inside the ball, as it is
concave in them, and it is at most that without a frailty plus
:math:`\theta \max F` at any variance up to :math:`\theta_1`.

- Lognormal: the slope of a group is :math:`\tfrac12 E[(D - H e^v)^2 - H
  e^v]`, given its data (the density of ``v`` obeys the heat equation). The
  data tilt ``v`` by a falling function of it from a normal of mean
  :math:`D \theta`, so :math:`E e^v \le e^{\theta (D + 1/2)}` and :math:`E
  e^{2 v} \le e^{2 \theta (D + 1)}`; and by parts :math:`E v = \theta E[D - H
  e^v]`, with :math:`E e^v \ge e^{E v}`.
- Inverse Gaussian, by its closed form: :math:`D (D - 1) / 2 - D H / (1 + 2
  \theta_1 H) + H^2 / 2`. (Of the sum over ``k`` in ``families.
  inverse_gaussian_log_integral`` with coefficients :math:`C_k` and the
  variable ``x``, the log has a slope in ``x`` of at most :math:`D (D - 1)`,
  as :math:`(k + 1) C_{k + 1} = C_k (D (D - 1) - k (k + 1))`, and ``x`` rises
  by at most 1/2.)

**What is computed.** The lognormal's integral is the trapezoid rule in
``v``. For an integrand analytic in the strip :math:`|\mathrm{Im} \, v| \le
d` its error is at most :math:`2 M / (e^{2 \pi d / h} - 1)` with ``h`` the
step and ``M`` the integral of the absolute value along the edge (Trefethen
and Weideman 2014). Here :math:`M / I \le e^{\nu d^2 / 2 + ...}`, and with
the step of :func:`_nodes` the error is far below rounding.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    ceiling,
    inverse_root,
    not_below_rounding,
)

from ._variance_proof import (
    LINEAR_BASELINES,
    OTHER_BASELINE,
    OTHER_KIND,
    Atoms,
    Cause,
    Ceiling,
    Known,
    Layout,
    _endless,
    _Slope,
    cell_tops,
    without,
)

FAMILIES = ("lognormal", "inverse_gaussian")

#: The most variances that are solved
_MOST_SOLVES = 1500
#: The most of the 1e-6 that the ceilings may use
_ALLOWED = 0.9 * PROVEN_WITHIN


def _log_sums(D: npt.NDArray, rho: npt.NDArray) -> npt.NDArray:
    r"""``log sum_k (D - 1 + k)! / (k! (D - 1 - k)!) (2 rho)^-k``, over ``k <
    D``: the last axis of ``rho`` is that of ``D``."""
    out = np.zeros(rho.shape)
    for d in np.unique(D[D > 1]).astype(int):
        at = D == d
        k = np.arange(d)
        logs = gammaln(d + k) - gammaln(k + 1.0) - gammaln(d - k + 0.0)
        terms = logs - k * np.log(2.0 * rho[..., at])[..., None]
        top = terms.max(axis=-1)
        out[..., at] = top + np.log(
            np.sum(np.exp(terms - top[..., None]), axis=-1)
        )
    return out


class _Family:
    """The groups' integrals at some ``nu``: their logs, and the means of
    the frailty and of its square given the data. For the inverse Gaussian
    ``H`` stands for ``S = nu H``, and ``y`` for the frailty."""

    def __init__(self, name: str, D: npt.NDArray) -> None:
        self.name, self.D = name, D
        self.scaled = name == "inverse_gaussian"

    def groups(
        self, H: npt.NDArray, nu: float
    ) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray]":
        if self.scaled:
            return self._inverse_gaussian(H, nu)
        return self._lognormal(H, nu)

    def _inverse_gaussian(
        self, S: npt.NDArray, nu: float
    ) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray]":
        rho = np.sqrt(nu**2 + 2.0 * S)
        logs = [
            _log_sums(self.D + j, rho) - (self.D + j) * np.log(rho)
            for j in range(3)
        ]
        # nu - rho, without its cancellation
        first = -2.0 * S / (nu + rho)
        return (
            first + logs[0],
            np.exp(logs[1] - logs[0]),
            np.exp(logs[2] - logs[0]),
        )

    def _lognormal(
        self, H: npt.NDArray, nu: float
    ) -> "tuple[npt.NDArray, npt.NDArray, npt.NDArray]":
        v, step = _nodes(self.D, H, nu)
        with np.errstate(over="ignore", under="ignore"):
            # (past 300 the integrand is 0, and its square still finite)
            e = np.exp(np.minimum(v, 300.0))
            logs = self.D[:, None] * v - H[:, None] * e - 0.5 * nu * v**2
            top = logs.max(axis=1)
            p = np.exp(logs - top[:, None])
            total = p.sum(axis=1)
            value = (
                top + np.log(total * step) + 0.5 * np.log(nu / (2.0 * np.pi))
            )
            one = np.sum(p * e, axis=1) / total
            two = np.sum(p * e**2, axis=1) / total
        return value, one, two


def _nodes(
    D: npt.NDArray, H: npt.NDArray, nu: float
) -> "tuple[npt.NDArray, npt.NDArray]":
    r"""The nodes of the trapezoid rule for each group, and its step.

    With ``t`` the distance from the peak of the integrand ``f`` and
    :math:`\omega = H e^v` there, :math:`\ln f` has fallen by :math:`\omega
    (e^t - 1 - t) + \nu t^2 / 2`. The ends are where that is 45 on the left,
    and :math:`45 + 2 t` on the right, so that they do for the means of
    :math:`e^v` and :math:`e^{2 v}` too. The step is a third of the narrowest
    scale at the peak, and at most 0.12 (docs/proofs/frailty, "The lognormal's
    integral")."""
    from .families import lognormal_mode

    mode, omega = lognormal_mode(D, H, 1.0 / nu)
    curve = nu + omega * nu
    left = 9.5 / np.sqrt(nu)
    # Where curve t^2 / 2 >= 45 + 2 t, or omega (e^t - 1 - t) is, if sooner
    right = (2.0 + np.sqrt(4.0 + 90.0 * curve)) / curve
    sooner = np.log1p(100.0 / np.maximum(omega * nu, 1e-300)) + 3.0
    right = np.minimum(right, sooner)
    # (so near to 0 that this end is not shown to be far enough: no answer)
    mode = np.where((omega * nu < 1e-300) & (nu < 0.01), np.nan, mode)
    step = np.minimum(0.33 / np.sqrt(curve), 0.12)
    count = int(np.ceil(np.max((left + right) / step))) + 1
    k = np.arange(count)
    return (mode - left)[:, None] + step[:, None] * k, step


class _Profile:
    """The profile of a fit's log-likelihood over ``nu``."""

    def __init__(self, atoms: Atoms, family: str, phi: npt.NDArray) -> None:
        self.atoms, self.phi = atoms, phi
        self.family = _Family(family, atoms.D)
        self.solved: dict[float, npt.NDArray] = {}
        self.tops: dict[float, float] = {}
        self.values: dict[float, float] = {}

    def terms(
        self, phi: npt.NDArray, nu: float
    ) -> "tuple[float, npt.NDArray, npt.NDArray, float]":
        """The log-likelihood, its slope, minus its second derivative and
        the size of its terms, at ``phi`` (with ``nu`` in the level of the
        inverse Gaussian's)."""
        A = self.atoms
        b = phi[A.shape_at]
        if not np.all(b > 0):
            nothing = np.full(A.d, np.nan)
            return -np.inf, nothing, np.full((A.d, A.d), np.nan), 1.0
        with np.errstate(all="ignore"):
            e = np.exp(A.Y @ phi + A.offset)
            H = np.add.reduceat(e, A.starts)
            logs, one, two = self.family.groups(H, nu)
            Y_e = e[:, None] * A.Y
            m = np.add.reduceat(Y_e, A.starts, axis=0)
            value = float(phi @ A.linear + np.log(b) @ A.shape_n + logs.sum())
            slope = A.linear - one @ m
            slope[A.shape_at] += A.shape_n / b
            info = (Y_e * one[A.group][:, None]).T @ A.Y
            info -= (m * (two - one**2)[:, None]).T @ m
            info[A.shape_at, A.shape_at] += A.shape_n / b**2
            size = float(
                np.abs(phi) @ np.abs(A.linear)
                + np.abs(np.log(b)) @ A.shape_n
                + np.abs(logs).sum()
                + nu * self.family.scaled
                + 1.0
            )
        return value, slope, info, size

    def solve(self, nu: float, start: npt.NDArray) -> npt.NDArray:
        """The best parameters at ``nu`` by Newton's method."""
        A, phi = self.atoms, start.copy()
        value, slope, info, size = self.terms(phi, nu)
        for _ in range(80):
            try:
                step = np.linalg.solve(info, slope)
            except np.linalg.LinAlgError:
                break
            length = float(step @ slope)
            if not np.isfinite(length) or length < 1e-18:
                break
            t = 1.0 / max(1.0, float(np.abs(A.Y @ step).max()) / 3.0)
            for _ in range(40):
                new = self.terms(phi + t * step, nu)
                if new[0] >= value - A.rounding * size:
                    break
                t *= 0.5
            else:
                break
            phi = phi + t * step
            value, slope, info, size = new
        return phi

    def at(self, nu: float) -> float:
        """The most that the log-likelihood can be at ``nu``."""
        if nu in self.tops:
            return self.tops[nu]
        A = self.atoms
        if self.solved:
            near = min(
                self.solved,
                key=lambda k: abs(np.log(max(k, 1e-12) / max(nu, 1e-12))),
            )
            start = self.solved[near]
        else:
            start = self.phi
        phi = self.solve(nu, start)
        value, slope, info, size = self.terms(phi, nu)
        top = np.inf
        S = inverse_root(info) if np.all(np.isfinite(info)) else None
        if S is not None:
            gap = ceiling(
                lambda p: self.terms(p, nu)[1],
                phi,
                S,
                lambda p: bool(np.all(p[A.shape_at] > 0)),
                slope,
            )
            if gap is not None:
                top = value + gap + A.rounding * size
        self.solved[nu], self.values[nu], self.tops[nu] = phi, value, top
        return top


def _slope(
    atoms: Atoms,
    family: str,
    phi: npt.NDArray,
    S: npt.NDArray,
    most: float,
    radius: float,
) -> _Slope:
    """``F`` for the variances up to ``most``, within ``radius`` of
    ``phi``."""
    D = atoms.D
    if family == "inverse_gaussian":
        return _Slope(atoms, phi, S, 2.0 * most)
    e = np.exp(atoms.Y @ phi + atoms.offset)
    reach = np.linalg.norm(atoms.Y @ S, axis=1)
    with np.errstate(over="ignore"):
        H = np.add.reduceat(e * np.exp(reach * radius), atoms.starts)
        least = np.exp(most * np.minimum(D - H * np.exp(most * (D + 0.5)), 0))
    return _Slope(
        atoms,
        phi,
        S,
        0.0,
        0.5 * D**2,
        0.5 * (2.0 * D + 1.0) * least,
        np.exp(2.0 * most * (D + 1.0)),
    )


def _fall(t: float, length: float, R: float) -> float:
    """The least that the log-likelihood without a frailty falls at ``t``
    standard errors from its maximum."""
    if R * t < 1e-4:
        return 0.5 * t**2 * (1.0 - R * t / 3.0) - length * t
    return (np.expm1(-R * t) + R * t) / R**2 - length * t


def _beside_none(
    atoms: Atoms, family: str, none: Any, room: float
) -> "tuple[float, float] | None":
    """A variance up to which the log-likelihood is proven to be nowhere
    more than ``room`` above that of the best fit without a frailty,
    ``none``, and the most that it is proven to be there."""
    phi, S = none.phi[0], none.S[0]
    length, R = float(none.length[0]), float(none.R[0])
    slack = float(none.top[0] - none.value[0])
    e = np.exp(atoms.Y @ phi + atoms.offset)
    H = np.add.reduceat(e, atoms.starts)
    for most in 0.1 * 0.5 ** np.arange(24.0):
        if family == "lognormal":
            # By Jensen's inequality, as E v = 0
            least = float(H.sum() * np.expm1(0.5 * most)) / most
        else:
            least = float(atoms.D @ H)
        for radius in 2.0 ** np.arange(-9.0, 3.0):
            F = _slope(atoms, family, phi, S, most, radius).within(radius)
            if not np.isfinite(F):
                break
            # (at every variance up to this one, 0 among them)
            rise = most * max(F + least, 0.0) + slack + 1e-9
            if _fall(radius, length, R) > rise:
                above = most * max(F, 0.0) + slack
                if above <= room:
                    return float(most), float(none.value[0]) + above
                break
    return None


def _lognormal_end(
    atoms: Atoms, phi: npt.NDArray, best: float
) -> "float | None":
    """The ``nu`` up to which the lognormal's log-likelihood is nowhere above
    ``best`` (Theorem 10 (a) of docs/proofs/frailty); ``None`` where that is
    not bounded."""
    with_failure = atoms.D > 0
    most = _endless(atoms, phi)
    most += float(np.sum(gammaln(atoms.D[with_failure])))
    if not np.isfinite(most):
        return None
    half = 0.5 * float(with_failure.sum())
    low = 2.0 * np.pi * float(np.exp(min((best - most) / half, 700.0)))
    return low * (1.0 - 1e-9)


def cover(
    atoms: Atoms, family: str, phi: npt.NDArray, theta: float
) -> Ceiling:
    """The most that the log-likelihood can be above its value at ``phi``
    and ``theta``, over every variance and all parameters."""
    A, D = atoms, atoms.D
    if not np.all(D == np.round(D)) or not D.any():
        return Ceiling(None, reason="the counts are not whole numbers")
    none = without(A, phi)
    if not np.isfinite(none.top[0]):
        return Ceiling(None, reason="the fit without a frailty is not proven")
    scaled = family == "inverse_gaussian"
    profile = _Profile(A, family, none.phi[0])
    if theta > 0:
        nu0 = 1.0 / theta
        here = phi.copy()
        if scaled:
            here[A.levels] += np.log(nu0)
        best = profile.terms(here, nu0)[0]
        profile.solved[nu0] = here
    else:
        best = float(
            A._terms(phi[None, :], np.zeros((1, A.G)), 1.0, True)[0][0]
        )
    limit = best + _ALLOWED
    if none.value[0] > best + PROVEN_WITHIN:
        return Ceiling(
            None, (0.0, none.phi[0], float(none.value[0]) - best), "lower"
        )
    near = _beside_none(A, family, none, limit - float(none.value[0]))
    if near is None:
        return Ceiling(None, reason="next to a variance of 0")
    first, beside = near
    last = 1.0 / first
    # -- a variance without end
    if scaled:
        low = 0.0
    else:
        found = _lognormal_end(A, phi, best)
        if found is None:
            return Ceiling(None, reason="a variance without end")
        low = found
        if low >= last:
            return Ceiling(max(beside - best, 0.0), at=best)
    return _intervals(profile, best, limit, low, last, theta, beside)


def _intervals(
    profile: Any,
    best: float,
    limit: float,
    low: float,
    last: float,
    theta: float,
    beside: float,
) -> Ceiling:
    """The part of :func:`cover` between two values of ``nu``, where past the
    second nothing is above ``beside``."""
    G, scaled = float(profile.atoms.G), profile.family.scaled
    half_log = Known(
        lambda nu: 0.5 * G * np.log(nu),
        lambda nu: 0.5 * G / nu,
        lambda nu: 1e-14 * G * (1.0 + np.abs(np.log(nu))),
    )
    # (another known part, where the profile has one of its own)
    half_log = getattr(profile, "known", None) or half_log
    root = Known(
        lambda mu: G * np.sqrt(mu),
        lambda mu: 0.5 * G / np.sqrt(mu),
        lambda mu: 1e-14 * G * np.sqrt(mu),
    )
    cells = _ladder(profile, low, last, theta)
    top = beside
    while cells:
        if len(profile.tops) > _MOST_SOLVES:
            return Ceiling(None, reason="too many intervals")
        a = np.array([c[0] for c in cells])
        b = np.array([c[1] for c in cells])
        Pa = np.array([profile.at(nu) for nu in a.tolist()])
        Pb = np.array([profile.at(nu) for nu in b.tolist()])
        higher = max(profile.values, key=lambda k: profile.values[k])
        if profile.values[higher] > best + PROVEN_WITHIN:
            point = profile.solved[higher].copy()
            if scaled:
                point[profile.atoms.levels] -= np.log(max(higher, 1e-300))
            by = profile.values[higher] - best
            t = 1.0 / higher if higher > 0 else np.inf
            return Ceiling(None, (t, point, by), "lower")
        tops = np.full(a.size, np.inf)
        with np.errstate(all="ignore"):
            inside = a > 0
            if inside.any():
                k = [
                    P[inside] - half_log.value(at[inside])
                    for P, at in ((Pa, a), (Pb, b))
                ]
                tops[inside] = cell_tops(
                    half_log, a[inside], b[inside], k[0], k[1]
                )
            if scaled:
                other = cell_tops(root, a**2, b**2, Pa - G * a, Pb - G * b)
                tops = np.fmin(tops, other)
        left = []
        for x, y, t in zip(a.tolist(), b.tolist(), tops.tolist()):
            if t <= limit:
                top = max(top, t)
            elif not np.isfinite(t) or y - x < 1e-9 * y or y < 1e-9:
                return Ceiling(None, reason="a variance that is not solved")
            else:
                middle = float(np.sqrt(x * y)) if x > 0 else 0.2 * y
                left += [(x, middle), (middle, y)]
        cells = left
    return Ceiling(max(top - best, 0.0), at=best)


def _ladder(
    profile: Any, low: float, last: float, theta: float
) -> "list[tuple[float, float]]":
    """The intervals to begin with: widening away from the fit."""
    G = float(profile.atoms.G)
    points = [low, last]
    if theta > 0 and low < 1.0 / theta < last:
        nu = 1.0 / theta
        h = 0.02 * nu
        M = [profile.at(nu + k * h) for k in (-1, 0, 1)]
        net = -(M[0] - 2.0 * M[1] + M[2]) / h**2
        bend = 0.5 * G / nu**2 - net
        if bend > 0 and np.isfinite(net):
            grow = 1.0 + float(
                np.clip(1.5 * np.sqrt(max(net, 0.0) / bend), 0.05, 3.0)
            )
            step = 0.5 * min(np.sqrt(3e-6 / bend), 0.1 * nu)
            for sign in (-1.0, 1.0):
                d = step
                while low < nu + sign * d < last and len(points) < 600:
                    points.append(nu + sign * d)
                    d *= grow
    edges = sorted(points)
    return list(zip(edges[:-1], edges[1:]))


def prove_other(
    x: npt.NDArray,
    failed: npt.NDArray,
    n: npt.NDArray,
    Z: npt.NDArray,
    inv: npt.NDArray,
    cause: Cause,
    family: str,
    theta: float,
    neg_ll: float,
) -> Ceiling:
    """``_variance_proof.prove_gamma`` for a lognormal or an inverse
    Gaussian frailty and one cause of failure."""
    if family not in FAMILIES:
        return Ceiling(None, reason=OTHER_KIND)
    if cause.name not in LINEAR_BASELINES:
        return Ceiling(None, reason=OTHER_BASELINE)
    seen = (n > 0) & ((x > 0) | failed)
    if not np.all(x[seen] > 0):
        return Ceiling(None, reason="a failure at age 0")
    x, failed, n, Z = x[seen], failed[seen], n[seen], Z[seen]
    inv = np.unique(inv[seen], return_inverse=True)[1]
    layout = Layout(x, np.where(failed, 0, -1), n, Z, inv, [cause])
    phi = layout.to_phi()
    if not np.all(np.isfinite(phi)):
        return Ceiling(None, reason="the fit has a parameter without end")
    with np.errstate(all="ignore"):
        found = cover(layout.atoms, family, phi, theta)
    if found.better is not None:
        t, point, by = found.better
        return found._replace(better=(t, layout.from_phi(point), by))
    if found.gap is None:
        return found
    # (the fit's lognormal integral is a rule of its own, with an error of
    # its own at a large variance)
    gap = found.gap + abs(found.at + layout.constant + neg_ll)
    if gap > PROVEN_WITHIN:
        return Ceiling(None, reason="the fit's own rule for the integral")
    return found._replace(gap=not_below_rounding(gap, neg_ll))
