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
there, or its limit.

Rounding: all of this is worked out in ranges that hold the exact numbers
(:mod:`surpyval.utils.enclosures`), from the ages and the fitted numbers as
they are stored.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special
from scipy.special import logsumexp

from surpyval.utils.enclosures import (
    Iv,
    gammaln,
    iv_exp,
    iv_log,
    iv_log1p,
    trusted,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .fitters.concave import family_of, kinds_of_data

_Array = npt.NDArray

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
    family: str
    #: The ages as they were given (those of a Rayleigh are squared above)
    age: _Array
    last: _Array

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
            -special.gammaln(k + 1.0),
            np.full(k.size, np.inf),
            *_RATES[family],
            family,
            one,
            one,
        )
    failed, running, by = (
        np.asarray(v, dtype=float) for v in (data.x_o, data.x_r, data.x_l)
    )
    low, high = (np.asarray(v, dtype=float) for v in (data.x_il, data.x_ir))
    k_failed, log_c = np.ones(failed.size), zero(failed.size)
    until = np.full(failed.size, np.inf)
    given = failed, running, by, low, high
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
        family,
        np.concatenate([*given[:2], zero(by.size), given[3]]),
        np.concatenate(
            [until, np.full(running.size, np.inf), *given[2:3], given[4]]
        ),
    )
    # (one that says nothing: running at age 0)
    says = (rows.x > 0) | (rows.k > 0) | np.isfinite(rows.until)
    return rows._replace(
        **{
            name: getattr(rows, name)[says]
            for name in ("n", "x", "k", "log_c", "until", "age", "last")
        }
    )


class _Terms(NamedTuple):
    """``D`` and what bounds it, all as ranges that hold the exact values: the
    terms ``C t^k e^-t`` of the rows, times each row's ``n_i / M_i``."""

    n: _Array
    x: Iv
    k: _Array
    #: The log of ``C n_i / M_i``, and of ``n_i / M_i``
    log_c: Iv
    log_n: Iv
    #: Which rows have a second term, and its age (else 1)
    closed: _Array
    until: Iv
    units: Iv

    def _term(self, r: Iv, x: Iv, k: _Array, log_c: Iv) -> "tuple[Iv, Iv]":
        """``t`` and ``C t^k e^-t`` at single rates (rows by rates)."""
        t = r * x
        some = k > 0
        safe = Iv(np.where(some, t.lo, 1.0), np.where(some, t.hi, 1.0))
        return t, iv_exp(log_c + k * iv_log(safe) - t)

    def _second(self, r: Iv) -> "tuple[Iv, Iv]":
        """The same of what is taken off; 0 for a row without."""
        s, off = self._term(r, self.until, np.zeros(1), self.log_n)
        zero = np.zeros(1)
        return s, Iv(
            np.where(self.closed, off.lo, zero),
            np.where(self.closed, off.hi, zero),
        )

    def at(self, u: _Array) -> "tuple[Iv, Iv]":
        """``D`` and its slope in ``u``."""
        r = iv_exp(Iv(u[:, None]))
        t, first = self._term(r, self.x, self.k, self.log_c)
        s, last = self._second(r)
        return (
            (first - last).sum() - self.units,
            ((self.k - t) * first + s * last).sum(),
        )

    def bend(self, low: _Array, high: _Array) -> _Array:
        """The most that the second derivative of ``D`` is on each cell."""
        r = [iv_exp(Iv(u[:, None])) for u in (low, high)]
        t, size = zip(*(self._term(v, self.x, self.k, self.log_c) for v in r))
        # Each term is highest at t = k
        whole = _hull(*size)
        k = self.k
        peak = self._term(Iv(1.0), Iv(np.maximum(k, 1e-300)), k, self.log_c)
        across = (t[0].lo < k) & (t[1].hi > k)
        most = np.where(across, np.maximum(whole.hi, peak[1].hi), whole.hi)
        # (k - t)^2 - t is lowest at t = k + 1/2
        q = _hull(*((k - v).square() - v for v in t))
        across = (t[0].lo < k + 0.5) & (t[1].hi > k + 0.5)
        q = Iv(np.where(across, -k - 0.25, q.lo), q.hi)
        total = Iv(q.lo, q.hi) * Iv(whole.lo, most)
        s, off = zip(*(self._second(v) for v in r))
        q = _hull(*(v.square() - v for v in s))
        across = (s[0].lo < 0.5) & (s[1].hi > 0.5)
        q = Iv(np.where(across, -0.25, q.lo), q.hi)
        return (total - q * _hull(*off)).sum().hi

    def beyond(self, u: float, up: bool) -> float:
        """The most that ``D`` is for every member past ``u``, on its way up
        or down; infinite where some row can still rise."""
        r = iv_exp(Iv(np.array([[u]])))
        (t, first), (s, last) = (
            self._term(r, self.x, self.k, self.log_c),
            self._second(r),
        )
        here = (first - last).hi[0]
        to_1 = self.at_an_end(up)
        if up:
            if np.any((t.lo[0] < np.maximum(self.k, 1.0)) & ~to_1):
                return np.inf
        elif np.any(np.where(self.closed, s.hi[0], t.hi[0]) > 1.0):
            return np.inf
        # (one that tends to 1 is ever more likely)
        most = np.where(to_1, self.share.hi, here)
        return float((Iv(most).sum() - self.units).hi)

    @property
    def share(self) -> Iv:
        """``n_i / M_i``"""
        return iv_exp(self.log_n)

    def at_an_end(self, up: bool) -> _Array:
        """The rows whose likelihood tends to 1 as the rate rises without end,
        or falls to 0; that of the others tends to 0."""
        if up:
            return self.closed & (self.x.hi == 0)
        return ~self.closed & (self.k == 0)


def _hull(a: Iv, b: Iv) -> Iv:
    return Iv(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def _rates_of(family: str, params: _Array) -> Iv:
    """The rates of the family's parameters."""
    if family == "Rayleigh_":
        return (2.0 * Iv(params).square()).inverse()
    if family == "Geometric_":
        return -iv_log1p(-Iv(params))
    return Iv(params)


def _terms_of(rows: _Rows, w: _Array, params: _Array) -> _Terms:
    """The terms for the fit with the weights ``w`` (over their sum) and the
    family's parameters ``params``."""
    n, k = rows.n, rows.k
    closed = np.isfinite(rows.until)
    until = Iv(np.where(closed, rows.until, 1.0))
    x = Iv(rows.x)
    log_c = Iv(np.zeros(n.size))
    if rows.family == "Rayleigh_":
        # (2 x / x^2, t over the age: the ages here are the squares)
        x, until = (
            Iv(rows.age).square(),
            Iv(np.where(closed, rows.last, 1.0)).square(),
        )
        x = Iv(
            np.where(rows.x == 0, 0.0, x.lo), np.where(rows.x == 0, 0, x.hi)
        )
    elif rows.family == "Poisson_":
        log_c = -gammaln(Iv(k + 1.0))
    if rows.family in ("Exponential_", "Rayleigh_"):
        # A failure's r x e^(-r x) over x, or 2 over the age
        age = Iv(np.where(k > 0, rows.age, 1.0))
        log_c = -iv_log(age)
        if rows.family == "Rayleigh_":
            log_c = log_c + iv_log(Iv(np.where(k > 0, 2.0, 1.0)))
    zero = Iv(np.zeros(n.size))
    alone = _Terms(n, x, k, log_c, zero, closed, until, Iv(0.0))
    r = _rates_of(rows.family, params[:, None])
    first, last = alone._term(r, x, k, log_c)[1], alone._second(r)[1]
    # (a sum over the parts, each row's)
    parts = (Iv(w[:, None]) / Iv(w).sum()) * (first - last)
    fitted = Iv(parts.lo.T, parts.hi.T).sum()
    log_n = iv_log(Iv(n)) - iv_log(fitted)
    return alone._replace(log_c=log_c + log_n, log_n=log_n, units=Iv(n).sum())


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
        work += a.size * terms.n.size
        if work > _WORK:
            return None
        middle = 0.5 * (a + b)
        value, slope = terms.at(middle)
        if not np.all(value.lo <= slack):
            return None
        # (the middle, as it was rounded, to the farther end)
        half = Iv(np.maximum((Iv(b) - middle).hi, (Iv(middle) - a).hi))
        steep = Iv(slope.size)
        bend = terms.bend(a, b)
        some = np.isfinite(bend) & np.isfinite(slope.size)
        curve = Iv(np.where(some, np.maximum(bend, 0.0), 0.0))
        steep = Iv(np.where(some, steep.lo, 0.0))
        top = (Iv(value.hi) + steep * half + 0.5 * curve * half.square()).hi
        # (a parabola that opens downwards has its own top)
        down = some & (bend < 0)
        under = Iv(np.where(down, -bend, 1.0))
        own = (Iv(value.hi) + 0.5 * steep.square() / under).hi
        top = np.where(down, np.minimum(top, own), top)
        ok = some & (top <= slack)
        most = max(most, float(np.max(top[ok], initial=0.0)))
        a, b, middle = a[~ok], b[~ok], middle[~ok]
        if a.size and np.min(b - a) < 1e-9:
            return None
        a, b = np.r_[a, middle], np.r_[middle, b]
    return most


def _none_at_an_end(terms: _Terms, short: float) -> bool:
    """Whether the most likely mixture is proven to have no part at an end of
    the parameter's range, for a fit that is ``short`` of it at most."""
    square = (2.0 * Iv(short) / Iv(float(np.min(terms.n)))).hi
    e = float(np.sqrt(square)) * (1.0 + 1e-15)
    if not e < 0.5:
        return False
    share = terms.share
    for up in (False, True):
        of = terms.at_an_end(up)
        at = share[of]
        size = (2.0 * Iv(short) * (at.square() / Iv(terms.n[of])).sum()).hi
        room = Iv(float(np.sqrt(size)) * (1.0 + 1e-15)) / (1.0 - Iv(e))
        if not float((at.sum() - terms.units + room).hi) < 0:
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
        if not trusted():
            return None
        best = np.asarray(rows.to(u), dtype=float)
        terms = _terms_of(rows, w, best)
        short = _most(terms, u, _SLACK)
        if short is None or not _none_at_an_end(terms, short):
            return None
    return MixtureProof(w, best, short)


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
        if not trusted():
            return None
        terms = _terms_of(rows, np.ones(1), np.array([float(param)]))
        if _most(terms, u, _SLACK) is not None:
            return False
        # A little of another member is a gain where D is above 0 there
        at = np.linspace(float(u[0]) - 12.0, float(u[0]) + 12.0, 481)
        return True if np.any(terms.at(at)[0].lo > 0) else None
