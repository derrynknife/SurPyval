r"""Proof that a mixture of a one-parameter family is the most likely of all
its mixtures, of any number of parts: Exponential, Rayleigh, Geometric and
Poisson, with any censoring and without truncation.

Why one function of one number decides
--------------------------------------
Let ``f_i(r)`` be the likelihood of row ``i`` (of ``n_i`` units) under the
member with the parameter ``r``, and ``M_i`` that under the fitted mixture. For
any other mixture, whose rows have the likelihoods ``G_i``, the mean of
``f_i(r)`` over its parts,

    ``sum n_i log(G_i / M_i) <= sum n_i (G_i / M_i - 1)``,

which is the mean over its parts of

    ``D(r) = sum n_i f_i(r) / M_i - sum n_i``.

So its log-likelihood is at most the largest ``D(r)`` above the fit's (Lindsay
1983). Where ``D`` is nowhere above 0 the fit is the maximum: no other mixture,
of two parts or of twenty, is more likely. Where the fit is one law alone, that
says that no mixture is better than it (:func:`mixing_gains`).

Where ``D`` is above 0 somewhere, a further part there makes a more likely
mixture. The fit can still be the best with its number of parts, but nothing is
proven of it, and it need not be: with a given number of parts the likelihood
can have several peaks.

That a most likely mixture exists
---------------------------------
A part can run to an end of the parameter's range, where the limit is no
member: a rate of 0, at which no unit fails, or an infinite one, at which every
unit fails at once. The limit of a mixture is then a law with a limited share,
or one with a share of zeros, and can be above every mixture. That ``D`` is at
most some small ``s`` everywhere at the fit ``M`` does not rule it out, as the
fit can be next to such a limit. This does.

Each ``f_i`` is continuous on the closed range, the two ends included, so some
mixture ``G`` of at most ``m`` members and ends is the most likely of those.
With ``a_i = G_i / M_i`` the bound above says ``sum n_i (a_i - 1) <= s``, and
``sum n_i log a_i >= 0``. So ``sum n_i (a_i - 1 - log a_i) <= s``, of which
every term is at least 0 and at least ``n_i (1 - a_i)^2 / 2`` where ``a_i <
1``. Hence ``1 - a_i <= e = sqrt(2 s / min n_i)`` and, for an end with the
likelihoods ``f_i``, by Cauchy and Schwarz,

    ``D_G(end) <= D(end) + sum n_i (f_i / M_i) (1 / a_i - 1)^+``
    ``         <= D(end) + sqrt(2 s sum n_i (f_i / M_i)^2) / (1 - e)``.

A part of ``G`` with some weight has ``D_G = 0``, as moving weight between the
parts is no gain. So where the right side is below 0 at both ends, ``G`` has no
part at one: it is a mixture of members, and the most likely of them.

Bounds on ``D``
---------------
With ``u = log r``, each ``f_i`` is a sum of one or two terms ``C t^k e^-t``
with ``t = r x``: for an Exponential ``k = 1`` for a failure at ``x`` and 0 for
a unit running at ``x``, one found failed by ``x`` has ``1 - e^-t``, and an
interval the difference of two. A Rayleigh is an Exponential in ``x^2``, a
Geometric's count ``j`` the interval from ``j - 1`` to ``j``, and a Poisson's
``k`` its count, with ``x = 1``. In ``u`` such a term has the slope ``(k - t)``
times itself and the second derivative ``(k - t)^2 - t`` times itself, and one
peak, at ``t = k``. That bounds the second derivative of ``D`` on a cell of
``u``, and with its value and slope at the middle ``D`` itself: by a parabola,
the top of which counts where the second derivative is below 0 all over the
cell, as it is next to a part of the fit. Cells are halved until each is below
the slack.

Towards the two ends every row's likelihood goes one way, from where ``t`` is
below 1 (or above ``k``) for all of its terms on: it is at most its value
there, or its limit. The rounding of ``D`` is allowed for by 1e-12 of the sizes
of its terms.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln, logsumexp

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .fitters.concave import family_of, kinds_of_data

_Array = npt.NDArray

_ROUNDING = 1e-12
#: How far above 0 a cell's bound may be, for the mean weight of a unit
_SLACK = 0.25 * PROVEN_WITHIN
#: The most cells times rows worked through
_WORK = 4_000_000


class _Rows(NamedTuple):
    """The rows as one or two terms each, ``C t^k e^-t``."""

    n: _Array
    #: The ages (or their squares, or 1) and powers of the first term
    x: _Array
    k: _Array
    #: The log of a constant of a failure's density
    log_c: _Array
    #: The age of the second term, which is taken off (infinite: none)
    until: _Array
    #: Its parameter from ``log r``, and back
    to: Any
    back: Any

    def log_parts(self, u: _Array) -> _Array:
        """The log-likelihood of each row (columns) under each member."""
        r = np.exp(u)[:, None]
        t = r * self.x
        # (k log t is 0 for k = 0 at t = 0)
        some = self.k > 0
        power = np.where(some, self.k * np.log(np.where(some, t, 1.0)), 0.0)
        wide = r * (self.until - self.x)
        return self.log_c + power - t + np.log(-np.expm1(-wide))


#: From the log of the rate to the family's parameter, and back.
_RATES: "dict[str, tuple[Callable, Callable]]" = {
    "Exponential_": (np.exp, np.log),
    "Poisson_": (np.exp, np.log),
    "Rayleigh_": (
        lambda u: np.exp(-0.5 * u) / np.sqrt(2.0),
        lambda s: -np.log(2.0 * s**2),
    ),
    "Geometric_": (
        lambda u: -np.expm1(-np.exp(u)),
        lambda p: np.log(-np.log1p(-p)),
    ),
}


def _rows_of(dist: Any, data: Any) -> "_Rows | None":
    family = family_of(dist)
    if family not in ("Exponential_", "Rayleigh_", "Geometric_", "Poisson_"):
        return None
    kinds = kinds_of_data(data, (-np.inf, np.inf))
    if kinds & {"entry", "end"}:
        return None
    n = [data.n_o, data.n_r, data.n_l, data.n_i]
    zero = np.zeros
    if family == "Poisson_":
        if kinds != {"exact"}:
            return None
        k = np.asarray(data.x_o, dtype=float)
        one = np.ones(k.size)
        return _Rows(
            np.asarray(data.n_o, dtype=float),
            one,
            k,
            -gammaln(k + 1.0),
            np.full(k.size, np.inf),
            *_RATES[family],
        )
    failed, running, by = (
        np.asarray(v, dtype=float) for v in (data.x_o, data.x_r, data.x_l)
    )
    low, high = (np.asarray(v, dtype=float) for v in (data.x_il, data.x_ir))
    k_failed, log_c = np.ones(failed.size), zero(failed.size)
    until = np.full(failed.size, np.inf)
    to, back = _RATES[family]
    if family == "Geometric_":
        failed, until, k_failed = failed - 1.0, failed, zero(failed.size)
    elif family == "Rayleigh_":
        log_c = np.log(2.0 / failed)
        failed, running, by, low, high = (
            v**2 for v in (failed, running, by, low, high)
        )
    else:
        log_c = -np.log(failed)
    if np.any(~np.isfinite(log_c)):
        return None
    x = np.concatenate([failed, running, zero(by.size), low])
    rows = _Rows(
        np.concatenate(n).astype(float),
        x,
        np.concatenate([k_failed, zero(x.size - failed.size)]),
        np.concatenate([log_c, zero(x.size - failed.size)]),
        np.concatenate([until, np.full(running.size, np.inf), by, high]),
        to,
        back,
    )
    # (one that says nothing: running at age 0)
    says = (rows.x > 0) | (rows.k > 0) | np.isfinite(rows.until)
    return rows._replace(
        **{
            name: getattr(rows, name)[says]
            for name in ("n", "x", "k", "log_c", "until")
        }
    )


class _Terms(NamedTuple):
    """``D`` and what bounds it: the terms ``c t^k e^-t`` of the rows, each
    over the row's likelihood under the fit, as logs with a sign."""

    rows: _Rows
    #: ``log(n_i / M_i)``
    log_n: _Array
    units: float

    def at(self, u: _Array) -> "tuple[_Array, _Array, _Array]":
        """``D``, its slope in ``u``, and the size of its terms."""
        rows = self.rows
        r = np.exp(u)[:, None]
        t, s = r * rows.x, r * rows.until
        whole = np.exp(rows.log_parts(u) + self.log_n)
        # The slope of the second term, taken off: -s e^-s
        first = self._term(u, rows.x, rows.k, rows.log_c)
        last = self._term(u, rows.until, 0.0 * rows.k, 0.0)
        last = np.where(np.isfinite(rows.until), last, 0.0)
        s = np.where(np.isfinite(rows.until), s, 0.0)
        slope = (rows.k - t) * first + s * last
        return (
            np.sum(whole, axis=1) - self.units,
            np.sum(slope, axis=1),
            np.sum(whole, axis=1) + self.units,
        )

    def _term(self, u: _Array, x: _Array, k: Any, log_c: Any) -> _Array:
        t = np.exp(u)[:, None] * np.where(np.isfinite(x), x, 0.0)
        some = np.asarray(k) > 0
        power = np.where(some, k * np.log(np.where(some, t, 1.0)), 0.0)
        return np.exp(log_c + power - t + self.log_n)

    def bend(self, low: _Array, high: _Array) -> _Array:
        """The most that the second derivative of ``D`` is on each cell."""
        rows = self.rows
        total = np.zeros(len(low))
        for x, k, log_c, sign in (
            (rows.x, rows.k, rows.log_c, 1.0),
            (rows.until, 0.0 * rows.k, 0.0 * rows.k, -1.0),
        ):
            some = np.isfinite(x)
            a, b = (np.exp(u)[:, None] * x[some] for u in (low, high))
            k, log_n = k[some], self.log_n[some] + log_c[some]
            ends = [self._size(t, k, log_n) for t in (a, b)]
            peak = self._size(np.broadcast_to(k, a.shape), k, log_n)
            most = np.maximum(*ends)
            most = np.where((a < k) & (b > k), np.maximum(most, peak), most)
            least = np.minimum(*ends)
            # (k - t)^2 - t is lowest at t = k + 1/2
            q = [(k - t) ** 2 - t for t in (a, b)]
            bottom = np.where((a < k + 0.5) & (b > k + 0.5), -k - 0.25, np.inf)
            q_low = np.minimum(np.minimum(*q), bottom)
            q_high = np.maximum(*q)
            if sign < 0:
                q_low, q_high = -q_high, -q_low
            total += np.sum(q_high * np.where(q_high > 0, most, least), axis=1)
        return total

    @staticmethod
    def _size(t: _Array, k: _Array, log_c: _Array) -> _Array:
        some = k > 0
        power = np.where(some, k * np.log(np.where(some, t, 1.0)), 0.0)
        return np.exp(log_c + power - t)

    def beyond(self, u: float, up: bool) -> float:
        """The most that ``D`` is for every member past ``u``, on its way up
        or down; infinite where some row can still rise."""
        rows, r = self.rows, float(np.exp(u))
        here = np.exp(rows.log_parts(np.array([u]))[0] + self.log_n)
        n = np.exp(self.log_n)
        closed = np.isfinite(rows.until)
        if up:
            from_0 = closed & (rows.x == 0)
            if np.any((r * rows.x < np.maximum(rows.k, 1.0)) & ~from_0):
                return np.inf
            return float(np.sum(np.where(from_0, n, here))) - self.units
        last = np.where(closed, rows.until, rows.x)
        if np.any(r * last > 1.0):
            return np.inf
        # (a unit still running, or a count of 0, is ever more likely)
        to_1 = ~closed & (rows.k == 0)
        return float(np.sum(np.where(to_1, n, here))) - self.units


def _terms_of(rows: _Rows, log_w: _Array, u: _Array) -> _Terms:
    fitted = logsumexp(rows.log_parts(u) + log_w[:, None], axis=0)
    return _Terms(rows, np.log(rows.n) - fitted, float(np.sum(rows.n)))


def _most(terms: _Terms, u: _Array, slack: float) -> "float | None":
    """The most that ``D`` is anywhere, where that is at most ``slack``; else
    ``None``. ``u`` has the parts of the fit."""
    low, high = float(np.min(u)) - 1.0, float(np.max(u)) + 1.0
    most = 0.0
    for up in (False, True):
        for _ in range(60):
            end = terms.beyond(high if up else low, up)
            if end <= slack:
                break
            if up:
                high += 0.5
            else:
                low -= 0.5
        else:
            return None
        most = max(most, end)
    edges = np.linspace(low, high, 65)
    a, b = edges[:-1], edges[1:]
    work = 0
    while a.size:
        work += a.size * terms.log_n.size
        if work > _WORK:
            return None
        middle, half = 0.5 * (a + b), 0.5 * (b - a)
        value, slope, size = terms.at(middle)
        value = value + _ROUNDING * size
        if np.any(value - 2.0 * _ROUNDING * size > slack):
            return None
        slope = np.abs(slope) + _ROUNDING * size * (1.0 + np.exp(high))
        bend = terms.bend(a, b)
        bend = bend + _ROUNDING * np.abs(bend)
        top = value + slope * half + 0.5 * np.maximum(bend, 0.0) * half**2
        # (a parabola that opens downwards has its own top)
        round_ = np.where(bend < 0, value - 0.5 * slope**2 / bend, np.inf)
        top = np.minimum(top, round_)
        ok = top <= slack
        most = max(most, float(np.max(top[ok], initial=0.0)))
        a, b, middle = a[~ok], b[~ok], middle[~ok]
        if a.size and np.min(b - a) < 1e-9:
            return None
        a, b = np.r_[a, middle], np.r_[middle, b]
    return most


def _none_at_an_end(terms: _Terms, short: float) -> bool:
    """Whether the most likely mixture is proven to have no part at an end of
    the parameter's range, for a fit that is ``short`` of it at most."""
    rows, n = terms.rows, terms.rows.n
    share = np.exp(terms.log_n)
    closed = np.isfinite(rows.until)
    e = float(np.sqrt(2.0 * short / np.min(n)))
    if not e < 0.5:
        return False
    # Where nothing fails, and where everything does at once
    for of in (~closed & (rows.k == 0), closed & (rows.x == 0)):
        at = share[of]
        most = float(np.sum(at)) - terms.units
        most += float(np.sqrt(2.0 * short * np.sum(at**2 / n[of]))) / (1 - e)
        if not most < -_ROUNDING * terms.units:
            return False
    return True


def _polished(
    rows: _Rows, w: _Array, u: _Array
) -> "tuple[_Array, _Array] | None":
    """The peak that Newton's method leads to from the weights ``w`` and the
    log parameters ``u``; ``None`` where it does not get there, or two parts
    are one, or one has no weight."""
    m = u.size
    n = rows.n
    eta = np.log(w)

    def value(eta: _Array, u: _Array) -> float:
        log = rows.log_parts(u) + (eta - logsumexp(eta))[:, None]
        return float(logsumexp(log, axis=0) @ n)

    f = value(eta, u)
    for _ in range(50):
        eta = eta - logsumexp(eta)
        parts = rows.log_parts(u)
        log = parts + eta[:, None]
        p = np.exp(log - logsumexp(log, axis=0))
        first, second = _slopes(rows, u)
        w = np.exp(eta)
        # Slopes and second derivatives in (eta, u)
        g = np.r_[(p - w[:, None]) @ n, (p * first) @ n]
        P = np.concatenate([p, p * first])
        H = -(P * n) @ P.T
        H[:m, :m] += np.diag(p @ n) - np.sum(n) * (np.diag(w) - np.outer(w, w))
        across = np.diag((p * first) @ n)
        H[:m, m:] += across
        H[m:, :m] += across
        H[m:, m:] += np.diag((p * (first**2 + second)) @ n)
        # (the weights add to 1: one direction says nothing)
        keep = np.r_[np.arange(1, m), np.arange(m, 2 * m)]
        try:
            np.linalg.cholesky(-H[np.ix_(keep, keep)])
            step = np.linalg.solve(-H[np.ix_(keep, keep)], g[keep])
        except np.linalg.LinAlgError:
            return None
        gain = float(step @ g[keep])
        full = np.zeros(2 * m)
        full[keep] = step
        if gain < 1e-20 * max(1.0, abs(f)):
            break
        for _ in range(30):
            to = value(eta + full[:m], u + full[m:])
            if to >= f - 1e-13 * abs(f):
                break
            full = 0.5 * full
        else:
            break
        eta, u, f = eta + full[:m], u + full[m:], to
        if gain < 1e-14:
            break
    w = np.exp(eta - logsumexp(eta))
    if not (np.all(np.isfinite(u)) and np.all(w > 0)):
        return None
    return w, u


def _slopes(rows: _Rows, u: _Array) -> "tuple[_Array, _Array]":
    """The first two derivatives of ``log_parts`` in ``u``."""
    r = np.exp(u)[:, None]
    t = r * rows.x
    wide = np.where(np.isfinite(rows.until), r * (rows.until - rows.x), np.inf)
    # Of log(1 - e^-c): c / (e^c - 1), and its slope times c
    some = np.isfinite(wide) & (wide < 700.0)
    c = np.where(some, wide, 1.0)
    h = np.where(some, c / np.expm1(c), 0.0)
    bent = np.where(some, h * (1.0 - c - h), 0.0)
    return rows.k - t + h, -t + bent


class MixtureProof(NamedTuple):
    """A mixture proven to be the most likely of all."""

    w: _Array
    params: _Array
    #: The most that any mixture is above it, in log-likelihood
    short_by: float


def prove_mixture(
    dist: Any, data: Any, w: npt.ArrayLike, params: npt.ArrayLike
) -> "MixtureProof | None":
    """The weights and parameters of a mixture of ``dist`` proven to be the
    most likely of all mixtures of ``dist`` on ``data``: those given, or the
    peak next to them. ``None`` where there is no proof: a further part would
    be a gain, or two of the parts are one, or a part can run to an end of the
    parameter's range, where there may be no most likely mixture, or the data
    or the family are not those of the module.

    Examples
    --------
    >>> from surpyval import Exponential, SurpyvalData
    >>> from surpyval.univariate.parametric._mixture_proof import (
    ...     prove_mixture,
    ... )
    >>> data = SurpyvalData([1, 1.2, 1.9, 2.5, 3, 40, 55, 90, 160])
    >>> found = prove_mixture(Exponential, data, [0.5, 0.5], [0.5, 0.01])
    >>> found.w.round(3).tolist(), found.params.round(3).tolist()
    ([0.523, 0.477], [0.525, 0.012])
    >>> found.short_by < 1e-6
    True
    """
    rows = _rows_of(dist, data)
    if rows is None:
        return None
    w = np.asarray(w, dtype=float)
    given = np.asarray(params, dtype=float).ravel()
    with np.errstate(all="ignore"):
        u = np.asarray(rows.back(given), dtype=float)
        if not (np.all(np.isfinite(u)) and np.all(w > 0)):
            return None
        found = _polished(rows, w, u)
        if found is None:
            return None
        w, u = found
        apart = np.diff(np.sort(u))
        if np.any(apart < 1e-6):
            return None
        terms = _terms_of(rows, np.log(w), u)
        short = _most(terms, u, _SLACK)
        if short is None:
            return None
        lost = _ROUNDING * float(np.sum(rows.n))
        if short + lost > PROVEN_WITHIN:
            return None
        if not _none_at_an_end(terms, short + lost):
            return None
    return MixtureProof(w, np.asarray(rows.to(u), dtype=float), short + lost)


def mixing_gains(dist: Any, data: Any, param: float) -> "bool | None":
    """Whether some mixture of ``dist`` is more likely on ``data`` than its one
    member with ``param``, its maximum likelihood estimate: ``False`` where it
    is proven that none is, by more than 1e-6; ``True`` where one is, and
    ``None`` where neither is shown.

    Examples
    --------
    >>> from surpyval import Exponential, SurpyvalData
    >>> from surpyval.univariate.parametric._mixture_proof import (
    ...     mixing_gains,
    ... )
    >>> even = SurpyvalData([8.0, 9, 10, 11, 12])
    >>> mixing_gains(Exponential, even, 0.1)
    False
    >>> spread = SurpyvalData([0.1, 0.2, 10, 40])
    >>> mixing_gains(Exponential, spread, 4 / 50.3)
    True
    """
    rows = _rows_of(dist, data)
    if rows is None:
        return None
    with np.errstate(all="ignore"):
        u = np.atleast_1d(np.asarray(rows.back(float(param)), dtype=float))
        if not np.all(np.isfinite(u)):
            return None
        terms = _terms_of(rows, np.zeros(1), u)
        if _most(terms, u, _SLACK) is not None:
            return False
        # A little of another member is a gain where D is above 0 there
        at = np.linspace(float(u[0]) - 12.0, float(u[0]) + 12.0, 481)
        value, _, size = terms.at(at)
        return True if np.any(value > 1e-9 * size) else None
