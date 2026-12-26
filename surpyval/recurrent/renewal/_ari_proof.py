r"""Whether an ARI model, with covariates or not, has a maximum on its data,
and whether a fit is it.

This is Theorems 12 and 13 of ``docs/proofs/repair.rst``.

**The likelihood.** The baseline intensity is ``k phi(t)``, with ``phi(t) =
t**(b - 1)`` for a power law (CrowAMSAA, Duane) and ``exp(b t)`` for CoxLewis.
Write ``s = 1 - rho``. After failures at ``T_1 < ... < T_n`` what the repairs
leave of it is ``k I(t)``, with ``j`` up to the memory (``d`` the smaller of it
and ``n``) and

.. math::
    I(t) = [\phi(t) - \phi(T_n)] + \sum_{j < d} s^j
    [\phi(T_{n-j+1}) - \phi(T_{n-j})] + s^d \phi(T_{n-d+1}),

or 0 where that is below 0. ``k`` is best at the failures ``N`` over the
integral ``E`` of ``I``, which leaves ``L(s, b) = sum ln I - N ln E + N ln N -
N``. An item's covariates multiply its ``k`` by ``exp(g'Z)``.

**When there is a maximum.** What a repair takes off is not below 0, so ``I <=
phi``. And ``E`` is at least the integral of ``phi`` over the items' first
gaps, and that of ``phi(t) - phi(v)`` over the row, from ``v``, that ends at
the last age ``M`` anywhere. So, ``S`` being the sum over the failures of
``ln(M / t)``, or of ``M - t`` for CoxLewis:

- as ``b`` grows, ``L`` is at most ``-b S + N ln b`` and what stays bounded:
  minus infinity in the end, whatever ``s``, where some failure is before
  ``M``. If every failure is at ``M``, the Poisson process (``s = 1``) alone
  has a likelihood without an upper limit;
- as ``b`` falls to 0 (power law), ``E`` grows as ``1 / b``, and as it falls to
  minus infinity (CoxLewis) ``L`` is at most ``b`` times the failures' ages,
  and ``N ln(-b)`` and what stays bounded. (If every failure is at age 0
  there is no upper limit there.)

``s`` is in ``[0, 1]``, ends included, and in between ``L`` is continuous where
``I`` is above 0 at the failures and minus infinity elsewhere. So *there is a
maximum, but where every failure is at the last age (CoxLewis: or at 0)*.

*With covariates* each item with a failure can be given a ``k`` of its own,
which makes it no less likely, and the two limits hold for each. As ``b`` runs
off the sum of them falls, unless every item's failures are at its own last
age, where the coefficients may follow (``_no_maximum._at_once``). In between
``ln E`` of each item is bounded, and what is left is a Poisson regression of
the numbers of failures: it has a maximum unless a covariate separates the
items that failed from those that did not.

**Whether a fit is it** (:func:`check_fit`): the search by boxes of
:mod:`surpyval.utils.box_proof` in ``(s, b)``, and in the coefficient of one
covariate that is not a name of groups. (Groups have a ``k`` each.) Outside the
region that is searched, the bounds above. In the coefficient ``L`` is concave,
so where its slope at the two ends of the range points inward, at every ``(s,
b)``, nothing past them is higher (:meth:`ARIBoxes.reach`). It takes about a
second, too long for a fit that takes 20 ms. Two or more covariates that do
more than name groups are not looked at: the search has too many numbers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.recurrent.renewal._repair_proof import Answer, groups_of
from surpyval.recurrent.renewal.renewal_model import event_positions
from surpyval.utils import box_proof
from surpyval.utils import enclosures as en
from surpyval.utils.enclosures import Iv, Jet
from surpyval.utils.maximum_proof import PROVEN_WITHIN

Array = npt.NDArray

#: The baselines with a power of the age, and that with its exponential
_POWER, _TREND = ("CrowAMSAA", "Duane"), "CoxLewis"

#: The boxes a proof may take
_BOXES = 100_000


def _kind(baseline: Any) -> str:
    """The class of one of the package's own processes, or ``""``."""
    if type(baseline).__module__.startswith("surpyval.recurrent.parametric."):
        return type(baseline).__name__
    return ""


def has_maximum(data: Any, baseline: Any) -> Answer:
    """Whether there is a maximum, without covariates (this module's
    docstring)."""
    kind = _kind(baseline)
    if kind == "HPP":
        return Answer(True)
    if kind not in (*_POWER, _TREND):
        return Answer(None)
    x = np.asarray(data.x, dtype=float)
    failed = np.asarray(data.c) == 0
    if np.all(x[failed] == x.max()):
        return Answer(
            False,
            "it has no upper limit as the baseline concentrates on the end of "
            "the watch (every failure is at the last age that was watched)",
            "Give more failures, at different ages",
        )
    if kind == _TREND and not np.any(x[failed] > 0):
        return Answer(
            False,
            "it has no upper limit as the baseline concentrates on age 0, "
            "where every failure is",
            "Give more failures, at different ages",
        )
    if np.any(x[failed] == 0):
        # (CoxLewis alone takes such a failure; nothing is proven with some
        # there and some not)
        return Answer(None)
    return Answer(True)


def within_the_watch(data: Any, baseline: Any) -> bool:
    """Whether some item failed before the last age it was watched to, or the
    rate is constant: then nothing but covariates that separate the items
    takes the maximum away (Theorem 12)."""
    kind = _kind(baseline)
    x, failed = np.asarray(data.x, dtype=float), np.asarray(data.c) == 0
    if kind == "HPP":
        return True
    if kind not in (*_POWER, _TREND) or np.any(x[failed] == 0):
        return False
    _, item = np.unique(np.asarray(data.i), return_inverse=True)
    last = np.zeros(item.max() + 1)
    np.maximum.at(last, item, x)
    return bool(np.any(x[failed] < last[item[failed]]))


class ARIProblem:
    """A plain ARI fit's: what is known of its data at once (nothing is
    proven of the fit itself, which takes too long: :func:`check_fit`)."""

    def __init__(self, data: Any, baseline: Any) -> None:
        self.data, self.baseline = data, baseline

    def has_maximum(self) -> Answer:
        return has_maximum(self.data, self.baseline)

    def settle(self, params: Array, log_likelihood: float) -> tuple:
        return None, None

    def running(self, params: Array) -> bool:
        """Nothing runs off but the baseline, which passes no check."""
        return False


# -- the likelihood on boxes --------------------------------------------------


def _hull(a: Jet, b: Jet) -> Jet:
    """What holds both, and their derivatives."""
    none = Iv(np.zeros(1))

    def both(x: Iv, y: Iv) -> Iv:
        return Iv(np.minimum(x.lo, y.lo), np.maximum(x.hi, y.hi))

    return Jet(
        both(a.v, b.v),
        {i: both(a.g.get(i, none), b.g.get(i, none)) for i in {**a.g, **b.g}},
        {k: both(a.h.get(k, none), b.h.get(k, none)) for k in {**a.h, **b.h}},
        min(a.order, b.order),
    )


def _where(cond: Array, a: Jet, b: Jet) -> Jet:
    """``a`` where ``cond`` holds, and ``b`` elsewhere."""
    none = Iv(np.zeros(1))

    def pick(x: Iv, y: Iv) -> Iv:
        return Iv(np.where(cond, x.lo, y.lo), np.where(cond, x.hi, y.hi))

    return Jet(
        pick(a.v, b.v),
        {i: pick(a.g.get(i, none), b.g.get(i, none)) for i in {**a.g, **b.g}},
        {k: pick(a.h.get(k, none), b.h.get(k, none)) for k in {**a.h, **b.h}},
        min(a.order, b.order),
    )


class ARIBoxes:
    """The log-likelihood of an ARI model, its scale (one for each group) at
    its best, over boxes of ``(s, y)``, with ``y`` the log of the power law's
    ``b``, or CoxLewis's ``b`` in units of the ages; and of the coefficient of
    ``z``, each row's value of one covariate, where it is given."""

    def __init__(
        self,
        data: Any,
        power: bool,
        m: float,
        group: Array | None = None,
        z: Array | None = None,
    ) -> None:
        x = np.asarray(data.x, dtype=float)
        position = event_positions(data.i)
        failed = np.asarray(data.c) == 0
        start = position == 0
        before = np.where(start, 0.0, np.r_[0.0, x[:-1]])
        # (a row that ends as it began was not watched)
        kept = failed | (x > before)
        self.power = power
        self.unit = float(np.exp(np.log(x[x > 0]).mean()))
        self.N = float(failed.sum())
        # Everything a row reads is its own and the ones before it
        end = en.constant(x) / self.unit
        began = en.constant(before) / self.unit
        gap = (en.constant(x) - en.constant(before)) / self.unit
        self.first = np.flatnonzero(start & kept)
        self.later = np.flatnonzero(~start & kept)
        self.rows = np.flatnonzero(~start)
        self.place = np.full(x.size, 0)
        self.place[self.rows] = np.arange(self.rows.size)
        self.degree = np.minimum(position, m).astype(int)
        self.end, self.began, self.gap = end, began, gap
        with np.errstate(divide="ignore"):
            self.log_end = en.log(end)
            self.log_began = en.log(began)
        self.failed = failed
        #: The rows after an item's last failure, over which the intensity can
        #: reach 0
        self.spells = np.flatnonzero(~failed[self.later])
        group = np.zeros(x.size, dtype=int) if group is None else group
        self.group, self.z = group, z
        self.x, self.before = x / self.unit, before / self.unit

    @property
    def shift(self) -> float:
        """What the log-likelihood here is above the model's own."""
        return self.N * float(np.log(self.unit))

    def _phi(self, b: Jet, rows: Array) -> Jet:
        """``phi`` at the ends of the rows."""
        if self.power:
            return en.exp((b - 1.0) * self.log_end[rows])
        return en.exp(b * self.end[rows])

    def _left(self, s: Jet, b: Jet) -> tuple[Jet, Jet, Jet]:
        """For the later rows: ``phi`` at their starts, ``I`` just after it
        (``A``) and at their ends."""
        rows, L = self.rows, self.later
        ends = self._phi(b, np.arange(self.x.size))
        if self.power:
            over = en.log1p(self.gap[rows] / self.began[rows])
            start = en.exp((b - 1.0) * self.log_began[rows])
            rise = start * en.expm1((b - 1.0) * over)
        else:
            start = en.exp(b * self.began[rows])
            rise = start * en.expm1(b * self.gap[rows])
        d = self.degree[L]
        A, power = None, s
        for j in range(1, int(d.max(initial=1)) + 1):
            inner, last = (d > j).astype(float), (d == j).astype(float)
            term = rise[..., self.place[np.where(d > j, L - j, rows[0])]]
            term = term * inner
            term = term + ends[..., np.where(d == j, L - j, 0)] * last
            A = power * term if A is None else A + power * term
            power = power * s
        assert A is not None
        own = self.place[L]
        return start[..., own], A, rise[..., own] + A

    def _grown(self, b: Jet, start: Jet, A: Jet) -> tuple[Jet, Jet]:
        """The integral of ``I`` over the later rows, where it stays above 0,
        and that of ``phi``."""
        L = self.later
        gap = self.gap[L]
        if self.power:
            over = b * en.log1p(gap / self.began[L])
            area = self.began[L] * en.expm1(over) / b
        else:
            area = gap * en.exp_ratio(-(b * gap))
        return start * (area - gap) + gap * A, start * area

    def _until_none(self, b: Jet, start: Jet, A: Jet) -> Jet:
        """The same up to the time at which ``I`` reaches 0, for the rows
        :attr:`spells`."""
        at = self.later[self.spells]
        began = self.began[at]
        # (Wrong where I is below 0 just after a repair. It is then at least s
        # times that just before the failure, which is below 0 as well: the
        # likelihood is 0, and this row's integral does not matter.)
        # (that is before the row's end only where what is taken off is
        # between phi there and phi at the start)
        level, last = start - A, self._phi(b, at)
        low = np.maximum(level.v.lo, last.v.lo)
        high = np.maximum(np.minimum(level.v.hi, start.v.hi), low)
        level = Jet(Iv(low, high), level.g, level.h, level.order)
        if self.power:
            e = b - 1.0
            log_u = en.log(level) / e
            u = en.exp(log_u)
            area = (en.exp(b * log_u) - en.exp(b * self.log_began[at])) / b
        else:
            u = en.log(level) / b
            area = (level - start) / b
        return area - level * (u - began)

    def _integrals(self, s: Jet, b: Jet) -> tuple[Jet, Jet, Jet]:
        """``I`` at the ends of the later rows, and its integrals over the
        first gaps and over those."""
        start, A, I = self._left(s, b)
        grown, most = self._grown(b, start, A)
        if self.spells.size:
            here = I[..., self.spells]
            some = here.v.lo <= 0
            if np.any(some):
                own = grown[..., self.spells]
                cut = self._until_none(
                    b, start[..., self.spells], A[..., self.spells]
                )
                # (never below 0, nor below what is not cut)
                cut = Jet(
                    Iv(
                        np.maximum(np.nan_to_num(cut.v.lo, nan=0.0), 0.0),
                        np.where(np.isnan(cut.v.hi), np.inf, cut.v.hi),
                    ),
                    cut.g,
                    cut.h,
                    cut.order,
                )
                own = _where(
                    here.v.hi <= 0, cut, _where(some, _hull(own, cut), own)
                )
                place = np.full(self.later.size, 0)
                place[self.spells] = np.arange(self.spells.size)
                is_spell = np.zeros(self.later.size, dtype=bool)
                is_spell[self.spells] = True
                grown = _where(is_spell, own[..., place], grown)
        # (never below 0, where the likelihood is not 0, and at most phi's)
        high = np.fmin(np.maximum(grown.v.hi, 0.0), most.v.hi)
        low = np.maximum(np.nan_to_num(grown.v.lo, nan=0.0), 0.0)
        grown = Jet(
            Iv(np.minimum(low, high), high),
            grown.g,
            grown.h,
            grown.order,
        )
        F = self.first
        if self.power:
            new = en.exp(b * self.log_end[F]) / b
        else:
            new = self.end[F] * en.exp_ratio(-(b * self.end[F]))
        return I, new, grown

    def terms(self, p: list[Jet]) -> list[Jet]:
        s, b = p[0], en.exp(p[1]) if self.power else p[1]
        I, new, grown = self._integrals(s, b)
        F, L = self.first, self.later
        if self.z is not None:
            # (the scale takes in a constant)
            new = new * en.exp(p[2] * self.z[F])
            grown = grown * en.exp(p[2] * self.z[L])
        out = []
        f1 = np.flatnonzero(self.failed[F])
        f2 = np.flatnonzero(self.failed[L])
        if f1.size:
            logs = self.log_end if self.power else self.end
            slope = b - 1.0 if self.power else b
            out.append(slope * logs[F[f1]])
        if f2.size:
            out.append(en.log(I[..., f2]))
        if self.z is not None:
            fails = np.r_[F[f1], L[f2]]
            out.append(p[2] * self.z[fails])
        for name in np.unique(self.group):
            in_new = np.flatnonzero(self.group[F] == name)
            in_old = np.flatnonzero(self.group[L] == name)
            n = float(np.sum(self.failed & (self.group == name)))
            if n == 0:
                continue
            total = new[..., in_new].sum()
            if in_old.size:
                total = total + grown[..., in_old].sum()
            out.append(-n * en.log(total) + (n * float(np.log(n)) - n))
        return out

    # -- outside the region ------------------------------------------------

    def reach(self, lo: Array, hi: Array) -> float:
        """A size of the coefficient past which nothing is higher, for ``(s,
        y)`` in the region: the likelihood is concave in it, and falls there.
        Its slope is the sum of the failures' ``z`` less ``N`` times the mean
        of ``z`` with the weights ``exp(g z) E``, ``E`` each item's integral:
        above every mean that these ``E`` allow is enough. Infinite where
        none is found."""
        assert self.z is not None
        cuts = [np.linspace(a, b, n + 1) for a, b, n in zip(lo, hi, (8, 64))]
        first, second = (
            np.meshgrid(*(c[k] for c in cuts), indexing="ij")
            for k in (slice(None, -1), slice(1, None))
        )
        s, y = (
            Jet(Iv(u.reshape(-1, 1), v.reshape(-1, 1)), order=0)
            for u, v in zip(first, second)
        )
        with np.errstate(all="ignore"):
            _, new, grown = self._integrals(s, en.exp(y) if self.power else y)
        values = np.unique(self.z[self.x > 0])
        shape = (first[0].size, values.size)
        least, most = np.zeros(shape), np.zeros(shape)
        for part, rows in ((new, self.first), (grown, self.later)):
            for k, z in enumerate(values):
                own = np.flatnonzero(self.z[rows] == z)
                if own.size:
                    total = part[..., own].sum().v
                    least[:, k] += np.maximum(total.lo[:, 0], 0.0)
                    most[:, k] += total.hi[:, 0]
        mean = float(self.z[self.failed].mean())
        least, most = least * (1 - 1e-9), most * (1 + 1e-9)
        far = 4.0
        while far < 1e4:
            holds = True
            for sign in (1.0, -1.0):
                # the mean of z less the failures', with the weights that
                # make it the nearest to pointing out
                gap = sign * (values - mean)
                weight = np.exp(far * (gap - gap.max()))
                pull = np.where(gap > 0, least, most) @ (weight * gap)
                holds &= bool(np.all(pull > 0))
            if holds:
                return far
            far *= 2.0
        return np.inf

    def _own_groups(self) -> list[Array]:
        """The rows of each group with a failure, a covariate's values taken
        as groups (whose own scales are no less likely)."""
        z = self.group if self.z is None else self.z
        out = [np.flatnonzero(z == v) for v in np.unique(z)]
        return [rows for rows in out if self.failed[rows].any()]

    def highest_shape(self, level: float) -> tuple[float, float]:
        """A ``y`` past which nothing is above the number that comes with it,
        below ``level``; infinite where there is none."""
        lag, parts = 0.0, []
        for rows in self._own_groups():
            t = self.x[rows][self.failed[rows]]
            M = self.x[rows].max()
            lag += float(np.sum(np.log(M / t) if self.power else M - t))
            ends = rows[(self.x[rows] == M) & (self.before[rows] < M)]
            parts.append((t.size, float(M), float(self.before[ends].min())))
        if not lag > 0:
            return np.inf, np.inf
        b = max(1.01, self.N / lag)
        for _ in range(200):
            out = -((b - 1.0) if self.power else b) * lag + self.N * np.log(b)
            for n, M, v in parts:
                if self.power:
                    r = v / M
                    share = 1 - r**b - b * (1 - r) * r ** (b - 1)
                    out -= n * (np.log(M) + np.log(share))
                else:
                    w = b * (M - v)
                    out -= n * np.log(-np.expm1(-w) - w * np.exp(-w))
                out += n * (np.log(n) - 1)
            if out + 1e-9 * (1 + abs(out)) < level:
                y = float(np.log(b)) if self.power else b
                return y, float(out + 1e-9 * (1 + abs(out)))
            b *= 1.2
        return np.inf, np.inf

    def lowest_shape(self, level: float) -> tuple[float, float]:
        """The same below a ``y``."""
        t = self.x[self.failed]
        if not self.power and not t.sum() > 0:
            return -np.inf, np.inf
        b = 0.5 if self.power else max(self.N / float(t.sum()), 1.0)
        for _ in range(200):
            if self.power:
                logs = np.log(t)
                out = float(np.maximum(-logs, -(1 - b) * logs).sum())
                out += self.N * float(np.log(b))
            else:
                out = float(-b * t.sum() + self.N * np.log(b))
            for rows in self._own_groups():
                new = rows[self.before[rows] == 0]
                x = self.x[new][self.x[new] > 0]
                n = float(self.failed[rows].sum())
                own = (
                    np.minimum(1.0, x**b) if self.power else -np.expm1(-b * x)
                )
                out += n * float(np.log(n) - 1 - np.log(own.sum()))
            if out + 1e-9 * (1 + abs(out)) < level:
                y = float(np.log(b)) if self.power else -b
                return y, out + 1e-9 * (1 + abs(out))
            b = b / 1.3 if self.power else b * 1.2
        return -np.inf, np.inf


def check_fit(model: Any) -> tuple[Answer, float | None, Array | None]:
    """What is proven of the fitted ``model`` (``ARI`` or
    ``ProportionalIntensityARI``): whether there is a maximum, the most that
    its log-likelihood can be below it, and, where a higher point was met, its
    ``(rho, y)`` (:class:`ARIBoxes`). ``None`` for each that is not known."""
    data, baseline = model._neg_ll.args[0], model.model.dist
    kind = _kind(baseline)
    unknown = Answer(None), None, None
    if kind not in (*_POWER, _TREND):
        return unknown
    if np.any(np.asarray(data.x)[np.asarray(data.c) == 0] == 0):
        return unknown
    group = z = None
    coefficient = []
    plain = getattr(model, "coeffs", None) is None
    if not plain:
        free = ~np.isnan(model.coeffs)
        Z = np.asarray(data.Z, dtype=float)[:, free]
        groups = groups_of(Z) if Z.shape[1] else None
        if groups is not None:
            group = groups[0]
        elif Z.shape[1] == 1:
            z = Z[:, 0] - Z[:, 0].mean()
            z = z / np.abs(z).max()
            size = np.abs(Z[:, 0] - Z[:, 0].mean()).max()
            coefficient = [float(model.coeffs[free][0]) * size]
        elif Z.shape[1] > 1:
            return unknown
    else:
        answer = has_maximum(data, baseline)
        if answer.exists is not True:
            return answer, None, None
    p = ARIBoxes(data, kind != _TREND, float(model.m), group, z)
    if kind == "Duane":
        y = np.log(model.model.params[0])
    elif kind == "CrowAMSAA":
        y = np.log(model.model.params[1])
    else:
        y = model.model.params[1] * p.unit
    at = np.array([1.0 - model.rho, y, *coefficient], dtype=float)
    value = float(model.log_likelihood) + p.shift
    high, above = p.highest_shape(value - 1.0)
    low, below = p.lowest_shape(value - 1.0)
    if not np.isfinite(high - low):
        return unknown
    lo, hi = np.array([0.0, low]), np.array([1.0, high])
    lower, upper = np.array([0.0, -np.inf]), np.array([1.0, np.inf])
    if z is not None:
        lower, upper = np.r_[lower, -np.inf], np.r_[upper, np.inf]
        reach = p.reach(lo, hi)
        if not np.isfinite(reach):
            return unknown
        lo, hi = np.r_[lo, -reach], np.r_[hi, reach]
    with np.errstate(all="ignore"):
        at = box_proof.climb(p.terms, at, lower, upper)
        found = box_proof.prove_maximum(
            p.terms, at, lo, hi, max(above, below), lower, upper, boxes=_BOXES
        )
    if found.status == "higher" and found.point is not None:
        return Answer(True), None, np.r_[1.0 - found.point[0], found.point[1:]]
    if found.status != "proven" or found.gap is None:
        return Answer(True if plain else None), None, None
    here = box_proof.evaluate(p.terms, at[None], at[None]).value
    gap = float(here.hi[0]) + found.gap - value
    if gap > PROVEN_WITHIN:
        return Answer(True), None, np.r_[1.0 - at[0], at[1:]]
    return Answer(True), max(gap, 0.0), None
