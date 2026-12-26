r"""An accelerated life model whose life, not its log, is a line in one stress,
of a law whose log age has a location and a spread (Weibull, Exponential,
LogNormal, LogLogistic): whether the fit is the maximum, over every parameter
value. Its log-likelihood is not concave, and can have two peaks
(``fitters.concave.life_coordinates`` has an example).

A line that is above 0 at every stress tested is ``c rho_i(t)``, with ``w_i``
the stress measured from the lowest, 0, to the highest, 1, and

.. math::
    \rho_i(t) = (1 - t)(1 - w_i) + t w_i , \qquad 0 < t < 1 , \quad c > 0 .

With ``t`` held, ``r_i = log rho_i`` is a known number, and ``z_i = b (y_i -
r_i) - a``, ``y`` the log age and ``b`` one over the spread, is linear in ``b``
and ``a = b log c``: the log-likelihood is concave in them, and its highest
value ``P(t)`` can be found. That leaves one number, between 0 and 1.

1. *A ceiling at every* ``t``. A row adds ``l(z)``, concave, and ``l(z) <=
   s z + psi(s)`` for any ``s`` (``distributional._spread_lines``, whose laws
   these are). Take the slopes ``s_i`` at the best ``(b, a)`` for some ``t``:
   they are level in ``a``, ``sum n_i s_i = 0``. With ``R`` failures and

   .. math::
       K(t) = -\sum_i n_i s_i (y_i - r_i(t)) > 0

   ``P(t) <= R log(R / K(t)) - R + sum n_i psi(s_i)`` at every ``t``, and with
   ``b`` held at 1 (an Exponential) ``P(t) <= sum n_i psi(s_i) - K(t)``.
2. *Over a range* ``K`` has to be bounded below. Add the ``n_i s_i`` at each
   stress to ``q``. ``r`` is a concave function of ``t``. Where ``q > 0``, so
   is ``q r``; where ``q < 0``, ``q r`` is above its tangent. The sum of the
   two is concave, and least at an end of the range.
3. *At the ends* the life at the lowest or the highest stress goes to 0, and
   its ``r`` to minus infinity, rising with ``t`` or ``1 - t``. Where its
   ``q`` is below 0, ``q r`` is no less than at the inner end of the range.

There is a best answer where ``P`` is below the fit next to both ends: between
them it is bounded by the ceilings, and ``b`` and ``a`` cannot run off at any
``t`` without its falling, as ``K > 0`` and the ``s`` are inside their range.

What is missing: several stresses with a life that is a sum of them, where the
directions of a line that is above 0 at every stress fill a many-sided cone and
not a stretch; and any life model of the user's own, of which nothing is known.
Of those a ceiling is the fit with a life of its own at every stress, which is
proven, and a fit that reaches it is the maximum: at as many stresses as the
model has parameters. With more stresses it is above the fit, and says nothing.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .._no_maximum import LIFE_MODELS_HERE
from ..distributional._spread_lines import FAMILIES

_ROUNDING = 64.0 * float(np.finfo(float).eps)
#: The most ranges looked at before giving up.
_MOST = 1500
#: The laws of a log age: whether ``b`` is searched, and whether it is the
#: law's own parameter (else one over it).
_LAWS = {
    "Weibull_": (True, True),
    "LogLogistic_": (True, True),
    "LogNormal_": (True, False),
    "Exponential_": (False, True),
}


class Verdict(NamedTuple):
    """What is proven of a fit."""

    #: Whether there is a best answer; ``None`` where that is not known.
    exists: "bool | None"
    #: The most that the fit can be below the best, where that is proven to be
    #: within ``PROVEN_WITHIN``.
    gap: "float | None"
    #: What is missing, in words.
    reason: str = ""
    #: ``(b, life at the lowest stress, life at the highest)`` of a higher
    #: point, where one was met with.
    better: "tuple[float, float, float] | None" = None


class Line:
    """The rows of the module's words."""

    def __init__(
        self,
        family: str,
        y: npt.NDArray,
        kind: npt.NDArray,
        n: npt.NDArray,
        stress: npt.NDArray,
    ) -> None:
        self.spread, _ = _LAWS[family]
        law = "Weibull_" if family == "Exponential_" else family
        self.law = FAMILIES[law][0]
        self.n, self.R = n, float(n[kind == 0].sum())
        self.shift = float(n @ y / n.sum())
        self.y = y - self.shift
        self.of = [np.flatnonzero(kind == k) for k in (0, 1, -1)]
        at, self.level = np.unique(stress, return_inverse=True)
        #: The lowest and the highest stress.
        self.stresses = float(at[0]), float(at[-1])
        self.w = (at - at[0]) / (at[-1] - at[0])
        self.named = np.eye(at.size)[self.level]
        #: What ``P`` leaves out of the log-likelihood.
        self.constant = -float(n[kind == 0] @ y[kind == 0])

    def lives(self, side: npt.NDArray, u: npt.NDArray) -> tuple:
        """``r`` at each stress and its slope in ``u``, a row to each ``u``:
        ``t``, or (``side`` 1) ``1 - t``."""
        w = np.where(side[:, None] == 0, self.w, 1.0 - self.w)
        rho = (1.0 - u)[:, None] * (1.0 - w) + u[:, None] * w
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(rho), (2.0 * w - 1.0) / rho

    def terms(self, z: npt.NDArray) -> tuple:
        out = tuple(np.zeros_like(z) for _ in range(3))
        for (ell, *_), at in zip(self.law, self.of):
            if at.size:
                for part, found in zip(out, ell(z[:, at])):
                    part[:, at] = found
        return out

    def best(self, r: npt.NDArray) -> tuple:
        """The best ``(b, a)`` with each row of ``r``, nearly; the rows'
        ``z``, slopes made level, and curvature; and ``P``."""
        n, R, M = self.n, self.R, len(r)
        v = self.y - r[:, self.level]
        middle = v @ n / n.sum()
        size = np.sqrt((v - middle[:, None]) ** 2 @ n / n.sum())
        far = np.max(np.abs(v - middle[:, None]), axis=1)
        b = np.ones(M)
        if self.spread:
            b = 1.0 / np.maximum(np.maximum(size, 0.2 * far), 1e-300)
        a = b * middle

        def height(b: npt.NDArray, a: npt.NDArray, rows: Any) -> tuple:
            z = b[:, None] * v[rows] - a[:, None]
            value, slope, bend = self.terms(z)
            top = value @ n
            if self.spread:
                top = top + R * np.log(np.where(b > 0, b, np.nan))
            return np.where(np.isfinite(top), top, -np.inf), z, slope, bend

        value, z, slope, bend = height(b, a, np.arange(M))
        db, da = np.zeros(M), np.zeros(M)
        for _ in range(80):
            ga, haa = -(slope @ n), -(bend @ n)
            gb, hbb = (slope * v) @ n + R / b, -(bend * v**2) @ n + R / b**2
            hab = (bend * v) @ n
            if self.spread:
                det = haa * hbb - hab**2
                det = np.where(det > 1e-14 * haa * hbb, det, haa * hbb)
                da = (hbb * ga - hab * gb) / det
                db = (haa * gb - hab * ga) / det
            else:
                da, gb = ga / haa, np.zeros(M)
            gain = ga * da + gb * db
            move = gain > 1e-18 * (1.0 + np.abs(value))
            if not move.any():
                break
            rate = np.ones(M)
            for _ in range(40):
                rows = np.flatnonzero(move)
                if not rows.size:
                    break
                there = (
                    b[rows] + rate[rows] * db[rows],
                    a[rows] + rate[rows] * da[rows],
                )
                new = height(*there, rows)
                old = value[rows]
                good = new[0] >= old + 1e-4 * rate[rows] * gain[rows]
                good |= (gain[rows] < 1e-9 * (1.0 + np.abs(old))) & (
                    new[0] >= old - 1e-12 * (1.0 + np.abs(old))
                )
                done = rows[good]
                b[done], a[done] = there[0][good], there[1][good]
                value[done], z[done] = new[0][good], new[1][good]
                slope[done], bend[done] = new[2][good], new[3][good]
                move[done] = False
                rate[rows[~good]] *= 0.4
        s = slope + bend * (db[:, None] * v - da[:, None])
        return b, a, z, s, bend, value

    def over(
        self, side: npt.NDArray, low: npt.NDArray, high: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """A ceiling on ``P`` over each range ``low`` to ``high`` of ``t`` (or
        ``1 - t``, on ``side`` 1), and ``P`` and the ``t`` at a place in it."""
        with np.errstate(all="ignore"):
            at = np.where(low > 0, np.sqrt(low * high), high)
            r, tilt = self.lives(side, at)
            b, _, z, s, bend, value = self.best(r)
            for (_, _, down, up), rows in zip(self.law, self.of):
                if rows.size:
                    s[:, rows] = np.clip(s[:, rows], down, up)
            n, y = self.n, self.y
            left = np.abs(s @ n) + _ROUNDING * (np.abs(s) @ n)
            # (what is left is taken up by the units as far as each can)
            weight = n * np.maximum(-bend, 0.0)
            change = weight * (left / weight.sum(axis=1))[:, None]
            v = np.abs(y - r[:, self.level])
            cost = np.sum(change * (np.abs(z) + b[:, None] * v), axis=1)
            q = (s * n) @ self.named
            K = np.full(len(at), np.inf)
            for end in (low, high):
                there, _ = self.lives(side, end)
                tangent = r + tilt * (end - at)[:, None]
                # (at 0 the life at the stress that goes with it is 0)
                there = np.where(np.isfinite(there), there, -np.inf)
                last = (low == 0)[:, None] & ~np.isfinite(
                    self.lives(side, np.zeros(len(at)))[0]
                )
                inner = self.lives(side, high)[0]
                each = np.where(q > 0, q * there, q * tangent)
                each = np.where(last & (q <= 0), q * inner, each)
                each = np.where(q == 0, 0.0, each)
                K = np.minimum(K, each.sum(axis=1))
            K = K - (s * n) @ y
            K = K - _ROUNDING * (
                (np.abs(s) * n) @ np.abs(y)
                + np.sum(np.abs(q) * np.where(np.isfinite(r), np.abs(r), 0), 1)
            )
            top, size = np.zeros(len(at)), np.zeros(len(at))
            for (_, psi, _, _), rows in zip(self.law, self.of):
                if rows.size:
                    each = psi(s[:, rows])
                    top += each @ n[rows]
                    size += (1.0 + np.abs(each)) @ n[rows]
            if self.spread:
                top += self.R * (np.log(self.R / K) - 1.0)
                top = np.where(K > 0, top, np.inf)
            else:
                top -= K
            top = top + 4.0 * cost + _ROUNDING * size
        t = np.where(side == 0, at, 1.0 - at)
        return np.where(np.isfinite(top), top, np.inf), value, t


def look(f: Line, level: float) -> Verdict:
    """What is proven of a fit of the log-likelihood ``level``."""
    floor = level - f.constant + PROVEN_WITHIN
    under = floor - 2.0 * PROVEN_WITHIN
    todo = [
        (side, low, high)
        for side in (0, 1)
        for low, high in ((0.0, 0.01), (0.01, 0.1), (0.1, 0.25), (0.25, 0.5))
    ]
    seen = 0
    while todo:
        now, todo = todo[-64:], todo[:-64]
        seen += len(now)
        if seen > _MOST:
            return Verdict(None, None, _MORE)
        side, low, high = (np.array(part, dtype=float) for part in zip(*now))
        top, value, t = f.over(side, low, high)
        j = int(np.nanargmax(np.where(np.isfinite(value), value, -np.inf)))
        if value[j] > floor:
            return Verdict(None, None, _MORE, _point(f, float(t[j])))
        most = np.where(low == 0, under, floor)
        for i in np.flatnonzero(~(top <= most)):
            a, c = float(low[i]), float(high[i])
            if a == 0:
                if c < 1e-280:
                    return Verdict(None, None, _END)
                parts = [(0.0, 1e-3 * c), (1e-3 * c, c)]
            elif c > 4.0 * a:
                parts = [(a, (a * c) ** 0.5), ((a * c) ** 0.5, c)]
            else:
                step = 0.25 * (c - a)
                if not step > 1e-13 * c:
                    return Verdict(None, None, _MORE)
                ends = [a, a + step, a + 2 * step, a + 3 * step, c]
                parts = list(zip(ends[:-1], ends[1:]))
            todo += [(int(side[i]), *part) for part in parts]
    return Verdict(True, PROVEN_WITHIN)


def _point(f: Line, t: float) -> tuple[float, float, float]:
    r, _ = f.lives(np.zeros(1), np.array([t]))
    b, a, *_ = f.best(r)
    c = float(np.exp(a[0] / b[0] + f.shift))
    return float(b[0]), c * (1.0 - t), c * t


_MORE = "a higher peak could not be ruled out"
_END = "the life at the lowest or the highest stress may be best at 0"


def line_of(
    dist: Any, life: Any, data: Any, held: bool
) -> "tuple[Line, bool] | None":
    """The rows of a fit, where it is one of those covered, and whether ``b``
    is the law's own parameter; ``held``, whether any of the parameters is held
    at a value."""
    family = family_of(dist)
    form = life._linear_form()
    if (
        held
        # (one of the user's own can have a form that is not its ``phi``'s)
        or not type(life).__module__.startswith(LIFE_MODELS_HERE)
        or family not in _LAWS
        or form is None
        or form.of_log
        or form.power
        or len(form.terms) != 1
    ):
        return None
    n = np.asarray(data._likelihood_counts(), dtype=float)
    kept = n > 0
    kind = np.asarray(data.c)[kept]
    t = np.asarray(data.t, dtype=float)[kept]
    stress = np.asarray(data.Z, dtype=float).reshape(len(n), -1)[kept]
    x = np.asarray(data.x, dtype=float)
    x = (x[:, 0] if x.ndim == 2 else x)[kept]
    if (
        stress.shape[1] != 1
        or np.unique(stress).size < 2
        or not np.all(np.isin(kind, (0, 1, -1)))
        or not np.any(kind == 0)
        or np.any(np.isfinite(t) & (t != dist.support[0]))
        or not np.all((x > 0) & np.isfinite(x))
    ):
        return None
    line = Line(family, np.log(x), kind, n[kept], stress[:, 0])
    return line, _LAWS[family][1]


def maximum_exists(model: Any) -> "tuple[bool | None, str, str] | None":
    """``maximum_exists`` of an accelerated life ``model`` whose life is a line
    in one stress. There is a best answer if

    - at the lowest stress, and at the highest, some unit failed at a known age
      or was still running, and at some other stress one failed or was found
      failed: as ``t`` goes to an end, either the first unit's ``z`` grows
      without end or the other's falls without end, or ``b`` goes to 0, and
      each takes the log-likelihood to minus infinity (the last with ``R log
      b``; an Exponential has the first two alone); and
    - no line goes through all the failures, so that ``b`` cannot grow without
      end: two of one stress have different ages, or no line through the lives
      at two stresses is that at a third. (An Exponential needs neither.)"""
    if not hasattr(model.model, "life_model"):
        return None
    held = any(k != model.model.life_parameter for k in model.fixed)
    found = line_of(model.model.dist, model.model.life_model, model.data, held)
    if found is None:
        return None
    f, _ = found
    failed, running, early = f.of
    long, short = np.r_[failed, running], np.r_[failed, early]
    for end in (0, f.w.size - 1):
        if not np.any(f.level[long] == end) or not np.any(
            f.level[short] != end
        ):
            return None, "a line's life may be best at 0 at one end", ""
    if f.spread and _on_a_line(f):
        return None, "one line may go through every failure", ""
    return (
        True,
        "failures or running units at both ends hold the line, and no line "
        "goes through every failure",
        "proofs/additive_distributional: Theorem L4",
    )


def _on_a_line(f: Line) -> bool:
    """Whether a line may go through the lives of all the failures."""
    at, y = f.level[f.of[0]], f.y[f.of[0]]
    levels = np.unique(at)
    if any(np.ptp(y[at == level]) > 1e-9 for level in levels):
        return False
    if levels.size < 3:
        return True
    life = np.exp([y[at == level][0] for level in levels])
    w = f.w[levels]
    line = life[0] + (life[-1] - life[0]) * (w - w[0]) / (w[-1] - w[0])
    return bool(np.all(np.abs(line - life) <= 1e-9 * np.max(life)))
