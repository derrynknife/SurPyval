"""The likelihoods of the one-sample families, written for the referee
(``referee.py``) and with nothing of SurPyval in them.

A family works on rows of natural parameters ``th`` (rows by parameters, in
SurPyval's order) and gives ``logs(th, x)``: the logs of the density, of the
survival and of the distribution function at the times ``x``, rows by times.
``place`` puts a target (a parameter, the survival at a time, a quantile) at a
value and leaves the rest to unbounded coordinates, so that a profile is a
search without constraints. ``exact`` is the log-likelihood of one row in 40
digits, by mpmath, from other formulas.
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
from scipy.special import (
    betainc,
    betaincinv,
    betaln,
    erfcx,
    gammainc,
    gammaincc,
    gammainccinv,
    gammaincinv,
    gammaln,
    log_ndtr,
    ndtri,
)

L2PI = math.log(2 * math.pi)
TINY = 1e-280


def log1mexp(a):
    """``log(1 - exp(a))`` for ``a <= 0``."""
    a = np.minimum(a, 0.0)
    return np.where(a > -0.693, np.log(-np.expm1(a)), np.log1p(-np.exp(a)))


def stirling(a):
    """``gammaln(a) - ((a - 1/2) log a - a + log(2 pi) / 2)``."""
    a = np.asarray(a, float)
    b = np.maximum(a, 20.0)
    r = 1 / (b * b)
    far = (1 / 12 - r * (1 / 360 - r * (1 / 1260 - r / 1680))) / b
    near = gammaln(a) - ((a - 0.5) * np.log(a) - a + 0.5 * L2PI)
    return np.where(a > 20, far, near)


def excess(u):
    """``exp(u) - 1 - u``."""
    series = u * u * (0.5 + u * (1 / 6 + u * (1 / 24 + u / 120)))
    return np.where(np.abs(u) < 1e-3, series, np.expm1(u) - u)


def _log_front(a, u):
    """``a log x - x - gammaln(a)`` at ``x = a exp(u)``."""
    return -a * excess(u) + 0.5 * np.log(a) - 0.5 * L2PI - stirling(a)


#: From this shape on the incomplete gamma functions are Temme's.
_LARGE = 3000.0


def _temme(a, u):
    """:func:`log_gamma_tails` for a large ``a`` (Temme 1979, two terms: the
    next is 1e-9 of them)."""
    half = np.sign(u) * np.sqrt(np.maximum(excess(u), 0.0))
    eta = half * math.sqrt(2)
    mu = np.expm1(u)
    with np.errstate(all="ignore"):
        near = np.abs(eta) < 0.05
        c0 = np.where(near, 0.0, 1 / mu - 1 / np.where(near, 1, eta))
        c1 = 1 / eta**3 - 1 / mu**3 - 1 / mu**2 - 1 / (12 * mu)
    e = np.where(near, eta, 0.0)
    s0 = -1 / 3 + e * (
        1 / 12
        + e * (-2 / 135 + e * (1 / 864 + e * (1 / 2835 - e * 139 / 777600)))
    )
    s1 = -1 / 540 + e * (-1 / 288 + e * 25 / 12096)
    rest = np.where(near, s0 + s1 / a, c0 + c1 / a) / np.sqrt(2 * np.pi * a)
    y = half * np.sqrt(a)
    fall = -y * y
    with np.errstate(all="ignore"):
        up = fall + np.log(0.5 * erfcx(np.maximum(y, -5.0)) + rest)
        down = fall + np.log(0.5 * erfcx(np.maximum(-y, -5.0)) - rest)
    lq = np.where(y > 0, up, log1mexp(down))
    lp = np.where(y > 0, log1mexp(up), down)
    return lp, lq


def log_gamma_tails(a, u):
    """The logs of the lower and the upper regularised incomplete gamma
    function at ``x = a exp(u)``."""
    a, u = np.broadcast_arrays(a, u)
    x = a * np.exp(u)
    p, q = gammainc(a, x), gammaincc(a, x)
    front = _log_front(a, u)
    lp = np.log(np.maximum(p, 1e-320))
    lq = np.log(np.maximum(q, 1e-320))
    low = p < TINY
    if low.any():
        # x^a e^-x / Gamma(a + 1) (1 + x / (a + 1) + ...)
        aa, xx = a[low], x[low]
        term = np.ones_like(aa)
        total = term.copy()
        for k in range(1, 400):
            term = term * xx / (aa + k)
            total += term
            if np.all(term <= 1e-17 * total):
                break
        lp[low] = front[low] - np.log(aa) + np.log(total)
    high = (q < TINY) & np.isfinite(x)
    if high.any():
        aa, xx = a[high], x[high]
        # Lentz's continued fraction
        b = xx + 1 - aa
        c = np.full_like(b, 1e300)
        d = 1 / b
        h = d.copy()
        for k in range(1, 400):
            an = -k * (k - aa)
            b = b + 2
            d = an * d + b
            c = b + an / c
            d = 1 / np.where(d == 0, 1e-300, d)
            h = h * d * c
            if np.all(np.abs(d * c - 1) < 1e-15):
                break
        lq[high] = front[high] + np.log(h)
    lq = np.where(np.isinf(x), -np.inf, lq)
    # (a time that is 0 in double precision: one tail from its series alone)
    lq = np.where(low, log1mexp(lp), lq)
    lp = np.where(high & ~low, log1mexp(lq), lp)
    # (the smaller tail is the one with its digits)
    p, q = np.exp(np.minimum(lp, 0)), np.exp(np.minimum(lq, 0))
    lp = np.where(q < 0.4, np.log1p(-q), lp)
    lq = np.where((p < 0.4) & (q >= 0.4), np.log1p(-p), lq)
    large = a > _LARGE
    if large.any():
        lp[large], lq[large] = _temme(a[large], u[large])
    return lp, lq


def log_beta_tails(a, b, z):
    """The logs of ``I_B(a, b)`` and of ``1 - I_B(a, b)`` with ``log(B / (1 -
    B)) = z``."""
    a, b, z = np.broadcast_arrays(a, b, z)
    x, y = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(z))
    lx, ly = -np.logaddexp(0, -z), -np.logaddexp(0, z)
    p, q = betainc(a, b, x), betainc(b, a, y)
    lp, lq = np.log(np.maximum(p, 1e-320)), np.log(np.maximum(q, 1e-320))
    for low, aa, bb, xx, lxx, lyy, out in (
        (p < TINY, a, b, x, lx, ly, lp),
        (q < TINY, b, a, y, ly, lx, lq),
    ):
        if low.any():
            aa, bb, xx = aa[low], bb[low], xx[low]
            term = np.ones_like(aa)
            total = term.copy()
            for k in range(400):
                term = term * xx * (aa + bb + k) / (aa + 1 + k)
                total += term
                if np.all(term <= 1e-17 * total):
                    break
            front = aa * lxx[low] + bb * lyy[low] - betaln(aa, bb)
            out[low] = front - np.log(aa) + np.log(total)
    # (a time that is an end of the range in double precision: from the tail
    # that sees how near it is)
    lp = np.where((z > 30) & (p >= TINY), log1mexp(lq), lp)
    lq = np.where((z < -30) & (q >= TINY), log1mexp(lp), lq)
    none = p < TINY
    lq = np.where(none, log1mexp(lp), lq)
    lp = np.where((q < TINY) & ~none, log1mexp(lq), lp)
    # (the smaller tail is the one with its digits)
    p, q = np.exp(np.minimum(lp, 0)), np.exp(np.minimum(lq, 0))
    lp = np.where(q < 0.4, np.log1p(-q), lp)
    lq = np.where((p < 0.4) & (q >= 0.4), np.log1p(-p), lq)
    return lp, lq


def _exp(v):
    """``math.exp`` that stops at the ends of the range."""
    return math.exp(min(max(v, -740.0), 709.0))


def both(v):
    """``(p, s)`` of a survival put at ``-log(-log(s)) = v``."""
    h = _exp(-v)
    return -math.expm1(-h), math.exp(-h)


def bisect(rises, lo, hi, steps=70):
    """The roots of ``rises``, which goes up along its argument, for all rows
    at once."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        up = rises(mid) > 0
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    return 0.5 * (lo + hi)


class Family:
    """``real``: the parameters that take any sign. ``line``: the times do
    too (a quantile is then not looked at on its log)."""

    names: tuple = ()
    real: tuple = ()
    #: Those above 0 that have no unit
    shapes: tuple = ()
    line = False
    #: Where this law is the limit of another (``limits_of``): where each
    #: parameter of that family goes, a number, or the name of this law's own
    #: parameter that it keeps
    toward: dict = {}

    def told(self, target):
        """The target of this law that ``target`` of the family is, or None
        where every member of this law has the same value of it."""
        if target[0] != "param":
            return None if target[0] in self.toward else target
        there = self.toward[target[1]]
        return ("param", there) if isinstance(there, str) else None

    def logs(self, th, x):
        raise NotImplementedError

    # -- the rows that ``logs`` takes, where they are not the parameters

    def inner(self, th):
        return th

    def outer(self, th):
        return th

    def mp_outer(self, th):
        return th

    # -- targets, on the scale that the referee walks along

    def scaled(self, target, value):
        what, at = target
        if what == "sf":
            with np.errstate(all="ignore"):
                return -np.log(-np.log(value))
        if (what == "param" and at in self.real) or (
            what == "quantile" and self.line
        ):
            return np.asarray(value, float)
        with np.errstate(all="ignore"):
            return np.log(value)

    def natural(self, target, v):
        what, at = target
        if what == "sf":
            return math.exp(-_exp(-v)) if v > -700 else 0.0
        if (what == "param" and at in self.real) or (
            what == "quantile" and self.line
        ):
            return float(v)
        return math.exp(v) if v < 709 else math.inf

    def signed(self, target):
        return (target[0] == "param" and target[1] in self.real) or (
            target[0] == "quantile" and self.line
        )

    def exact(self, th, rows):
        """The log-likelihood in 40 digits of ``rows``, ``(kind, x, xr, tl,
        tr, n)`` each."""
        with mp.workdps(40):
            th = self.mp_outer([mp.mpf(float(t)) for t in th])
            total = mp.mpf(0)
            for kind, x, xr, tl, tr, n in rows:
                x, xr = mp.mpf(float(x)), mp.mpf(float(xr))
                if kind == 0:
                    part = mp.log(self.mp_pdf(th, x))
                elif kind == 1 and np.isfinite(tr):
                    part = mp.log(self._mp_between(th, x, tr))
                elif kind == -1 and np.isfinite(tl):
                    part = mp.log(self._mp_between(th, tl, x))
                elif kind == 1:
                    part = mp.log(self.mp_sf(th, x))
                elif kind == -1:
                    part = mp.log(self.mp_cdf(th, x))
                else:
                    part = mp.log(self._mp_between(th, x, xr))
                if np.isfinite(tl) or np.isfinite(tr):
                    part -= mp.log(self._mp_between(th, tl, tr))
                total += n * part
            return total

    def _mp_between(self, th, a, b):
        sa = mp.mpf(1) if a == -mp.inf or a == -np.inf else None
        if sa is None:
            sa = self.mp_sf(th, mp.mpf(a))
        if b == mp.inf or b == np.inf:
            return sa
        if sa < mp.mpf("0.5"):
            return sa - self.mp_sf(th, mp.mpf(b))
        fa = mp.mpf(0) if a in (-mp.inf, -np.inf) else self.mp_cdf(th, a)
        return self.mp_cdf(th, mp.mpf(b)) - fa

    def mp_sf(self, th, x):
        return 1 - self.mp_cdf(th, x)


class Limit(Family):
    """A law that a family tends to and has no member of. ``toward`` is where
    each parameter of the family goes: a number, or the name of the law's own
    parameter that it keeps."""


class PowerLaw(Limit):
    """``F = (x / b)^k`` up to ``b``. The free coordinate is ``log log(b /
    edge)``, with ``edge`` the last time that a unit is known to have reached;
    the best ``b`` is mostly the edge itself."""

    names = ("b", "k")
    edge = 0.0  # a log time, given with the data
    flip = False

    def begin(self, data):
        # (a unit seen at a time can have failed at the very end of the law,
        # one seen running at a time cannot)
        ends = [data.x[data.kind[0]], data.x[data.kind[1]] * (1 + 1e-15)]
        ends += [data.x[data.kind[2]] * (1 + 1e-15)]
        ends = np.concatenate(ends)
        ends = np.log(ends[ends > 0])
        self.edge = float(ends.max()) if len(ends) else -700.0

    def logs(self, th, x):
        lb, k = np.log(th[:, :1]), th[:, 1:2]
        lx = np.log(np.maximum(x, 0.0))[None, :]
        out = lx > lb + 1e-14 * (1 + np.abs(lb))
        F = np.minimum(k * (lx - lb), 0.0)
        f = np.where(out, -np.inf, np.log(k) + F - lx)
        return f, np.where(out, -np.inf, log1mexp(F)), F

    def place(self, target, v, u):
        what, at = target
        if what == "full":
            lb = self.edge + np.exp(u[:, 0])
            return np.exp(np.column_stack([lb, u[:, 1]]))
        if what == "param":
            return np.exp(np.column_stack([np.full(len(u), v), u[:, 0]]))
        if what == "sf":
            y, (p, s) = math.log(at), both(v)
        else:
            y, p, s = v, at, 1 - at
        lb = max(self.edge, y) + np.exp(u[:, 0])
        lp = math.log(p) if p < 0.5 else math.log1p(-s)
        with np.errstate(all="ignore"):
            k = lp / (y - lb)
        return np.column_stack([np.exp(lb), k])

    def middle(self, target, th, spread):
        k = -math.log(spread)
        if target[0] == "full":
            return np.array([-15.0, k]), np.array([20.0, 6.0])
        if target[0] == "param":
            return np.array([k]), np.array([8.0])
        return np.array([-15.0]), np.array([20.0])

    def mp_cdf(self, th, x):
        return min((x / th[0]) ** th[1], mp.mpf(1))

    def mp_pdf(self, th, x):
        return th[1] / x * self.mp_cdf(th, x)


class Tail(Limit):
    """Where every unit has an entry time, a location and scale family can run
    off below them: only the shape of its far tail counts, and that is an
    exponential law of the time (or of its log), from the entry on. The
    survival is known but for a factor, which every unit's window takes out.
    With ``way = -1``: every unit has an exit time, and the family runs off
    above them."""

    names = ("rate",)
    way = 1
    log_time = False
    tau = 0.0

    def fits(self, data):
        return np.all(np.isfinite(data.tl if self.way > 0 else data.tr))

    def logs(self, th, x):
        y = np.log(np.maximum(x, 0.0)) if self.log_time else x
        y = y[None, :]
        s = -th[:, :1] * self.way * (y - self.tau)
        f = np.log(th[:, :1]) + s - (y if self.log_time else 0.0)
        # (``_between`` takes the tail that is the smaller)
        other = np.full_like(s, np.inf)
        return (f, s, other) if self.way > 0 else (f, other, s)

    def place(self, target, v, u):
        return np.exp(u[:, :1])

    def middle(self, target, th, spread):
        return np.array([-math.log(spread)]), np.array([9.0])

    def exact(self, th, rows):
        with mp.workdps(40):
            k, way = mp.mpf(float(th[0])), self.way
            total = mp.mpf(0)

            def s(x):
                if x in (np.inf, -np.inf):
                    return mp.mpf(0)
                x = mp.mpf(float(x))
                y = mp.log(x) if self.log_time else x
                return mp.exp(-k * way * (y - self.tau))

            for kind, x, xr, tl, tr, n in rows:
                if kind == 0:
                    part = k * s(x) / (x if self.log_time else 1)
                elif kind == 1:
                    part = (s(x) - s(tr)) * way
                elif kind == -1:
                    part = (s(tl) - s(x)) * way
                else:
                    part = (s(x) - s(xr)) * way
                total += n * mp.log(part / ((s(tl) - s(tr)) * way))
            return total


class LocationScale(Family):
    """A location and a scale of the time, or of its log; ``shapes`` further
    coordinates of the standard law."""

    log_time = True

    def std(self, w, shape):
        raise NotImplementedError

    def std_quantile(self, p, s, shape):
        raise NotImplementedError

    def split(self, th):
        """location, scale and the shapes, each a column."""
        return th[:, :1], th[:, 1:2], None

    def logs(self, th, x):
        loc, scale, shape = self.split(th)
        if shape is None:
            # (past here a tail has lost its digits, and is a ``Tail``)
            far = np.abs(self.tau - loc) > 1e5 * scale
            loc = np.where(far, np.nan, loc)
        if self.log_time:
            y = np.log(np.maximum(x, 0.0))[None, :]
        else:
            y = x[None, :]
        f, s, F = self.std((y - loc) / scale, shape)
        f = f - np.log(scale) - (y if self.log_time else 0.0)
        return f, s, F


class TwoLocationScale(LocationScale):
    names = ("mu", "sigma")
    real = ("mu",)

    def join(self, loc, scale):
        return np.column_stack([loc, scale])

    #: A typical time (its log): with the scale free or given, the location
    #: is told by (the asinh of) how many scales it is from there, which has a
    #: straight valley where the scale runs off on truncated data
    tau = 0.0

    def place(self, target, v, u):
        what, at = target
        if target[0] == "full":
            scale = np.exp(u[:, 1])
            return self.join(self.tau - scale * np.sinh(u[:, 0]), scale)
        if what == "param":
            loc, scale = self.fixed(at, v, u[:, 0])
        else:
            scale = np.exp(u[:, 0])
            if what == "sf":
                y = math.log(at) if self.log_time else at
                p, s = both(v)
            else:
                y, p, s = v, at, 1 - at
            loc = y - scale * self.std_quantile(p, s, None)
        return self.join(loc, scale)

    def fixed(self, at, v, u):
        if at == "mu":
            return np.full(len(u), v), np.exp(u)
        scale = np.full(len(u), _exp(v))
        return self.tau - scale * np.sinh(u), scale

    def middle(self, target, th, spread):
        """The coordinates at ``th`` and how wide to look about them."""
        loc, scale, _ = self.split(np.atleast_2d(th))
        loc, scale = loc[0, 0], scale[0, 0]
        ls, z = math.log(scale), math.asinh((self.tau - loc) / scale)
        if target[0] == "full":
            return np.array([z, ls]), np.array([5.0 + abs(z), 6.0])
        if target[0] == "param" and target[1] in self.of_scale:
            return np.array([z]), np.array([6.0 + abs(z)])
        return np.array([ls]), np.array([9.0])

    of_scale: tuple = ("sigma",)


class Normal(TwoLocationScale):
    log_time = False
    line = True

    def std(self, w, shape):
        return -0.5 * w * w - 0.5 * L2PI, log_ndtr(-w), log_ndtr(w)

    def std_quantile(self, p, s, shape):
        return ndtri(p) if p < 0.5 else -ndtri(s)

    def mp_u(self, th, x):
        return (x - th[0]) / th[1]

    def mp_pdf(self, th, x):
        return mp.npdf(self.mp_u(th, x)) / th[1]

    def mp_cdf(self, th, x):
        return mp.ncdf(self.mp_u(th, x))

    def mp_sf(self, th, x):
        return mp.ncdf(-self.mp_u(th, x))


class LogNormal(Normal):
    log_time = True
    line = False

    def mp_u(self, th, x):
        return (mp.log(x) - th[0]) / th[1]

    def mp_pdf(self, th, x):
        return mp.npdf(self.mp_u(th, x)) / th[1] / x


class Logistic(TwoLocationScale):
    log_time = False
    line = True

    def std(self, w, shape):
        s, F = -np.logaddexp(0, w), -np.logaddexp(0, -w)
        return s + F, s, F

    def std_quantile(self, p, s, shape):
        return math.log(p) - math.log(s)

    def mp_cdf(self, th, x):
        return 1 / (1 + mp.exp(-(x - th[0]) / th[1]))

    def mp_sf(self, th, x):
        return 1 / (1 + mp.exp((x - th[0]) / th[1]))

    def mp_pdf(self, th, x):
        return self.mp_cdf(th, x) * self.mp_sf(th, x) / th[1]


class Gumbel(TwoLocationScale):
    log_time = False
    line = True

    def std(self, w, shape):
        h = np.exp(w)
        return w - h, -h, np.where(w < -30, w - h / 2, log1mexp(-h))

    def std_quantile(self, p, s, shape):
        return math.log(-math.log(s) if s < 0.5 else -math.log1p(-p))

    def mp_h(self, th, x):
        return mp.exp((x - th[0]) / th[1])

    def mp_cdf(self, th, x):
        return -mp.expm1(-self.mp_h(th, x))

    def mp_sf(self, th, x):
        return mp.exp(-self.mp_h(th, x))

    def mp_pdf(self, th, x):
        h = self.mp_h(th, x)
        return h * mp.exp(-h) / th[1]


class GumbelLEV(Gumbel):
    def std(self, w, shape):
        f, s, F = Gumbel.std(self, -w, shape)
        return f, F, s

    def std_quantile(self, p, s, shape):
        return -Gumbel.std_quantile(self, s, p, shape)

    def mp_h(self, th, x):
        return mp.exp(-(x - th[0]) / th[1])

    def mp_cdf(self, th, x):
        return mp.exp(-self.mp_h(th, x))

    def mp_sf(self, th, x):
        return -mp.expm1(-self.mp_h(th, x))


class _Rated(TwoLocationScale):
    """The scale ``alpha`` and the shape ``beta``, 1 over that of the log."""

    names = ("alpha", "beta")
    shapes = ("beta",)
    real = ()
    log_time = True
    line = False
    of_scale = ("beta",)

    def split(self, th):
        return np.log(th[:, :1]), 1 / th[:, 1:2], None

    def join(self, loc, scale):
        return np.column_stack([np.exp(loc), 1 / scale])

    def fixed(self, at, v, u):
        if at == "alpha":
            return np.full(len(u), v), np.exp(u)
        scale = np.full(len(u), _exp(-v))
        return self.tau - scale * np.sinh(u), scale


class Weibull(_Rated):
    std = Gumbel.std
    std_quantile = Gumbel.std_quantile
    mp_cdf = Gumbel.mp_cdf
    mp_sf = Gumbel.mp_sf

    def mp_h(self, th, x):
        return (x / th[0]) ** th[1]

    def mp_pdf(self, th, x):
        h = self.mp_h(th, x)
        return th[1] / x * h * mp.exp(-h)


class Frechet(_Rated, Limit):
    """``F = exp(-(x / b)^-k)``."""

    names = ("b", "k")
    of_scale = ("k",)
    std = GumbelLEV.std
    mp_cdf = GumbelLEV.mp_cdf
    mp_sf = GumbelLEV.mp_sf

    def fixed(self, at, v, u):
        return _Rated.fixed(self, "alpha" if at == "b" else "beta", v, u)

    def std_quantile(self, p, s, shape):
        return -Gumbel.std_quantile(self, s, p, shape)

    def middle(self, target, th, spread):
        ls = math.log(spread) - 1.5
        if target[0] == "full":
            return np.array([0.0, ls]), np.array([5.0, 6.0])
        if target == ("param", "k"):
            return np.array([0.0]), np.array([6.0])
        return np.array([ls]), np.array([9.0])

    def mp_h(self, th, x):
        return (x / th[0]) ** -th[1]

    def mp_pdf(self, th, x):
        h = self.mp_h(th, x)
        return th[1] / x * h * mp.exp(-h)


class LogLogistic(_Rated):
    std = Logistic.std
    std_quantile = Logistic.std_quantile

    def mp_cdf(self, th, x):
        return 1 / (1 + (x / th[0]) ** -th[1])

    def mp_sf(self, th, x):
        return 1 / (1 + (x / th[0]) ** th[1])

    def mp_pdf(self, th, x):
        return self.mp_cdf(th, x) * self.mp_sf(th, x) * th[1] / x


class OneShape(Family):
    """A scale and one shape; ``ratio(shape)`` is a quantile over the
    scale."""

    #: The place of the scale among the parameters
    k = 0

    def quantile_ratio(self, p, s, shape):
        raise NotImplementedError

    def join(self, log_scale, log_shape):
        raise NotImplementedError

    def apart(self, th):
        """The logs of the scale and of the shape."""
        raise NotImplementedError

    def place(self, target, v, u):
        what, at = target
        if what == "full":
            return self.join(u[:, 0], u[:, 1])
        if what == "param":
            return self.fixed(at, v, u[:, 0])
        shape = u[:, 0]
        if what == "sf":
            y, (p, s) = math.log(at), both(v)
        else:
            y, p, s = v, at, 1 - at
        return self.join(y - self.quantile_ratio(p, s, shape), shape)

    def fixed(self, at, v, u):
        raise NotImplementedError

    def middle(self, target, th, spread):
        scale, shape = self.apart(th)
        if target[0] == "full":
            return np.array([scale, shape]), np.array([4 * spread + 2, 8.0])
        if target[0] == "param":
            return self.middle_fixed(target[1], scale, shape, spread)
        return np.array([shape]), np.array([14.0])


class Gamma(OneShape):
    names = ("alpha", "beta")
    shapes = ("alpha",)

    def logs(self, th, x):
        a = th[:, :1]
        lx = np.log(np.maximum(x, 0.0))[None, :]
        u = lx + np.log(th[:, 1:2]) - np.log(a)
        f = _log_front(a, u) - lx
        F, s = log_gamma_tails(a, u)
        return f, s, F

    # (the scale here is the mean, a / rate, which the data know best)
    def join(self, log_scale, log_shape):
        return np.column_stack(
            [np.exp(log_shape), np.exp(log_shape - log_scale)]
        )

    def apart(self, th):
        return math.log(th[0] / th[1]), math.log(th[0])

    def quantile_ratio(self, p, s, shape):
        return log_gamma_quantile(p, s, np.exp(shape))

    def fixed(self, at, v, u):
        if at == "alpha":
            return self.join(u, np.full(len(u), v))
        return np.column_stack([np.exp(u), np.full(len(u), _exp(v))])

    def middle_fixed(self, at, scale, shape, spread):
        if at == "alpha":
            return np.array([scale]), np.array([6 * spread + 3])
        return np.array([shape]), np.array([14.0])

    def mp_pdf(self, th, x):
        a, b = th
        return mp.exp(
            a * mp.log(b) + (a - 1) * mp.log(x) - b * x - mp.loggamma(a)
        )

    def mp_cdf(self, th, x):
        return mp_gamma_tails(th[0], th[1] * x)[0]

    def mp_sf(self, th, x):
        return mp_gamma_tails(th[0], th[1] * x)[1]


def mp_gamma_tails(a, y):
    """The lower and upper regularised incomplete gamma functions, by the
    series below ``a`` and by the continued fraction above it."""
    eps = mp.mpf(10) ** (-mp.mp.dps)
    front = mp.exp(a * mp.log(y) - y - mp.loggamma(a))
    if y < a + 1:
        term = total = 1 / a
        k = 0
        while term > eps * total:
            k += 1
            term *= y / (a + k)
            total += term
        return front * total, 1 - front * total
    b = y + 1 - a
    c, d = mp.mpf(10) ** 300, 1 / b
    h, k = d, 0
    while True:
        k += 1
        an = -k * (k - a)
        b += 2
        d = 1 / (an * d + b)
        c = b + an / c
        h *= d * c
        if abs(d * c - 1) < eps:
            return 1 - front * h, front * h


def log_gamma_quantile(p, s, a):
    """``log(x / a)`` where the lower regularised gamma function is ``p`` and
    the upper one ``s = 1 - p``."""
    x = gammaincinv(a, p) if p < 0.5 else gammainccinv(a, s)
    with np.errstate(all="ignore"):
        small = (math.log(p) + gammaln(a + 1)) / a
        return np.where(x > 1e-250, np.log(np.maximum(x, 1e-300)), small) - (
            np.log(a)
        )


class BirnbaumSaunders(OneShape):
    names = ("alpha", "beta")
    shapes = ("alpha",)

    def logs(self, th, x):
        a, b = th[:, :1], th[:, 1:2]
        lx = np.log(np.maximum(x, 0.0))[None, :]
        half = 0.5 * (lx - np.log(b))
        xi = 2 * np.sinh(half) / a
        f = -0.5 * xi * xi - 0.5 * L2PI - np.log(a) - lx
        f = f + np.log(np.cosh(half))
        return f, log_ndtr(-xi), log_ndtr(xi)

    def join(self, log_scale, log_shape):
        return np.column_stack([np.exp(log_shape), np.exp(log_scale)])

    def apart(self, th):
        return math.log(th[1]), math.log(th[0])

    def quantile_ratio(self, p, s, shape):
        q = ndtri(p) if p < 0.5 else -ndtri(s)
        return 2 * np.arcsinh(np.exp(shape) * q / 2)

    def fixed(self, at, v, u):
        if at == "alpha":
            return self.join(u, np.full(len(u), v))
        return self.join(np.full(len(u), v), u)

    def middle_fixed(self, at, scale, shape, spread):
        if at == "alpha":
            return np.array([scale]), np.array([6 * spread + 3])
        return np.array([shape]), np.array([14.0])

    def mp_xi(self, th, x):
        r = mp.sqrt(x / th[1])
        return (r - 1 / r) / th[0]

    def mp_cdf(self, th, x):
        return mp.ncdf(self.mp_xi(th, x))

    def mp_sf(self, th, x):
        return mp.ncdf(-self.mp_xi(th, x))

    def mp_pdf(self, th, x):
        r = mp.sqrt(x / th[1])
        return mp.npdf(self.mp_xi(th, x)) * (r + 1 / r) / (2 * th[0] * x)


class InverseGaussian(OneShape):
    names = ("mu", "lam")

    def _tails(self, lr, phi):
        """At ``log(x / mu) = lr``, for ``lam / mu = phi``."""
        a = 2 * np.sqrt(phi) * np.sinh(lr / 2)
        b = 2 * np.sqrt(phi) * np.cosh(lr / 2)
        F = np.logaddexp(log_ndtr(a), 2 * phi + log_ndtr(-b))
        r2 = math.sqrt(0.5)
        gap = erfcx(np.maximum(a, -5) * r2) - erfcx(b * r2)
        # (next to each other: by the slope half-way)
        apart = 2 * np.sqrt(phi) * np.exp(-lr / 2) * r2
        mid = 0.5 * (a + b) * r2
        slope = 2 / math.sqrt(math.pi) - 2 * mid * erfcx(np.maximum(mid, -5))
        gap = np.where(apart < 1e-5, apart * slope, gap)
        gap = np.where(gap > 1e-250, gap, np.nan)
        far = math.log(0.5) - a * a / 2 + np.log(gap)
        return np.where((F < -0.6) | (a < -5), log1mexp(F), far), F, a

    def logs(self, th, x):
        mu, lam = th[:, :1], th[:, 1:2]
        lx = np.log(np.maximum(x, 0.0))[None, :]
        s, F, a = self._tails(lx - np.log(mu), lam / mu)
        f = 0.5 * (np.log(lam) - L2PI) - 1.5 * lx - 0.5 * a * a
        return f, s, F

    def join(self, log_scale, log_shape):
        return np.column_stack(
            [np.exp(log_scale), np.exp(log_scale + log_shape)]
        )

    def apart(self, th):
        return math.log(th[0]), math.log(th[1] / th[0])

    def quantile_ratio(self, p, s, shape):
        phi = np.exp(shape)

        def rises(lr):
            S, F, _ = self._tails(lr, phi)
            S = np.where(np.isnan(S), -np.inf, S)  # (lost: next to 0)
            return F - math.log(p) if p < 0.5 else math.log(s) - S

        lo = np.minimum(shape, 0) * 2 - 60.0
        return bisect(rises, lo, np.full(len(shape), 80.0) - lo, 90)

    def fixed(self, at, v, u):
        # (the free one is the other, on its log)
        out = np.exp(np.column_stack([u, u]))
        out[:, self.names.index(at)] = _exp(v)
        return out

    def middle_fixed(self, at, scale, shape, spread):
        if at == "mu":
            return np.array([scale + shape]), np.array([10.0])
        return np.array([scale]), np.array([14.0])

    def mp_ab(self, th, x):
        r = mp.sqrt(th[1] / x)
        return r * (x / th[0] - 1), r * (x / th[0] + 1)

    def mp_cdf(self, th, x):
        a, b = self.mp_ab(th, x)
        return mp.ncdf(a) + mp.exp(2 * th[1] / th[0]) * mp.ncdf(-b)

    def mp_sf(self, th, x):
        with mp.workdps(80):
            a, b = self.mp_ab(th, x)
            return mp.ncdf(-a) - mp.exp(2 * th[1] / th[0]) * mp.ncdf(-b)

    def mp_pdf(self, th, x):
        a, _ = self.mp_ab(th, x)
        return mp.sqrt(th[1] / (2 * mp.pi * x**3)) * mp.exp(-a * a / 2)


class Gompertz(Family):
    """``shape`` any real, ``rate`` above 0. The coordinates are the shape
    times a typical time ``tau`` and the log of the hazard summed to it."""

    names = ("shape", "rate")
    real = ("shape",)
    tau = 1.0

    @staticmethod
    def _grown(a, t):
        """``expm1(a t) / a``."""
        u = a * t
        with np.errstate(all="ignore"):
            return np.where(np.abs(u) < 1e-9, t * (1 + u / 2), np.expm1(u) / a)

    def logs(self, th, x):
        a, b = th[:, :1], th[:, 1:2]
        x = x[None, :]
        h = b * self._grown(a, x)
        f = np.log(b) + a * x - h
        return np.where(np.isnan(f), -np.inf, f), -h, log1mexp(-h)

    def place(self, target, v, u):
        what, at = target
        if what == "full":
            a = u[:, 0] / self.tau
            return np.column_stack(
                [a, np.exp(u[:, 1]) / self._grown(a, self.tau)]
            )
        if what == "param" and at == "shape":
            a = np.full(len(u), float(v))
            return np.column_stack(
                [a, np.exp(u[:, 0]) / self._grown(a, self.tau)]
            )
        a = u[:, 0] / self.tau
        if what == "param":
            return np.column_stack([a, np.full(len(u), _exp(v))])
        if what == "sf":
            t, h = at, _exp(-v)
        else:
            t, h = _exp(v), -math.log1p(-at)
        return np.column_stack([a, h / self._grown(a, t)])

    def middle(self, target, th, spread):
        h = math.log(th[1] * float(self._grown(th[0], self.tau)))
        a = th[0] * self.tau
        if target[0] == "full":
            return np.array([a, h]), np.array([20 + 3 * abs(a), 4.0])
        if target == ("param", "shape"):
            return np.array([h]), np.array([20.0 + abs(a)])
        return np.array([a]), np.array([40 + 5 * abs(a)])

    def mp_h(self, th, x):
        return th[1] * (x if th[0] == 0 else mp.expm1(th[0] * x) / th[0])

    def mp_cdf(self, th, x):
        return -mp.expm1(-self.mp_h(th, x))

    def mp_sf(self, th, x):
        return mp.exp(-self.mp_h(th, x))

    def mp_pdf(self, th, x):
        return th[1] * mp.exp(th[0] * x - self.mp_h(th, x))


class Beta(Family):
    names = ("alpha", "beta")
    shapes = ("alpha", "beta")

    def logs(self, th, x):
        a, b = th[:, :1], th[:, 1:2]
        x = np.clip(x, 0.0, 1.0)
        lx, ly = np.log(x)[None, :], np.log1p(-x)[None, :]
        f = (a - 1) * lx + (b - 1) * ly - self._betaln(a, b)
        F, s = log_beta_tails(a, b, lx - ly)
        return f, s, F

    @staticmethod
    def _betaln(a, b):
        return betaln(a, b)

    def place(self, target, v, u):
        what, at = target
        if what == "full":
            t = np.exp(u[:, 1])
            m = 1 / (1 + np.exp(-u[:, 0]))
            return np.column_stack([t * m, t / (1 + np.exp(u[:, 0]))])
        if what == "param":
            out = np.exp(np.column_stack([u[:, 0], u[:, 0]]))
            out[:, self.names.index(at)] = _exp(v)
            return out
        t = np.exp(u[:, 0])
        if what == "sf":
            x, (p, s) = at, both(v)
        else:
            x, p, s = _exp(v), at, 1 - at
        z = math.log(x) - math.log1p(-x) if x < 1 else math.inf

        def rises(m):  # the mean's logit rises, so F falls and S rises
            aa = t / (1 + np.exp(-m))
            bb = t / (1 + np.exp(m))
            F, S = log_beta_tails(aa, bb, z)
            return math.log(p) - F if p < 0.5 else S - math.log(s)

        width = 60.0 + np.abs(u[:, 0])
        m = bisect(rises, -width, width, 70)
        return np.column_stack([t / (1 + np.exp(-m)), t / (1 + np.exp(m))])

    def middle(self, target, th, spread):
        t = math.log(th[0] + th[1])
        if target[0] == "full":
            return np.array([math.log(th[0] / th[1]), t]), np.array([6.0, 8])
        if target[0] == "param":
            other = th[1] if target[1] == "alpha" else th[0]
            return np.array([math.log(other)]), np.array([12.0])
        return np.array([t]), np.array([14.0])

    def mp_pdf(self, th, x):
        a, b = th
        return x ** (a - 1) * (1 - x) ** (b - 1) / mp.beta(a, b)

    def mp_cdf(self, th, x):
        return mp.betainc(th[0], th[1], 0, x, regularized=True)

    def mp_sf(self, th, x):
        F = self.mp_cdf(th, x)
        if F < 0.5:
            return 1 - F
        return mp.betainc(th[1], th[0], 0, 1 - x, regularized=True)


class ExpoWeibull(Family):
    """The coordinates are the logs of ``beta mu``, the slope of the lower
    tail, and of ``beta``, that of the upper one. A row holds the logs of the
    three parameters: ``alpha`` can be 1e-400 on the way to a Frechet. A
    ``beta`` past 1e7 is left to the power law, which it cannot be told
    from in double precision."""

    names = ("alpha", "beta", "mu")
    shapes = ("beta", "mu")

    def inner(self, th):
        return np.log(th)

    def outer(self, th):
        with np.errstate(all="ignore"):
            return np.exp(th)

    def mp_outer(self, th):
        return [mp.exp(t) for t in th]

    def logs(self, th, x):
        la, lm = th[:, :1], th[:, 2:3]
        b = np.exp(np.where(th[:, 1:2] < 16.2, th[:, 1:2], np.nan))
        lx = np.log(np.maximum(x, 0.0))[None, :]
        lw = b * (lx - la)
        w = np.exp(lw)
        # log(1 - exp(-w))
        inner = np.where(lw < -25, lw - w / 2, log1mexp(-w))
        F = -np.exp(lm + np.where(w > 40, -w, np.log(-inner)))
        s = np.where(F < -1e-280, log1mexp(F), lm - w)
        f = lm + np.log(b) + lw - w - lx + F - inner
        return f, s, F

    def _lw(self, p, s, b, lm):
        """``log w`` at the quantile, where ``log(1 - exp(-w))`` is ``log(p) /
        m``."""
        lp = math.log(p) if p < 0.5 else math.log1p(-s)
        li = math.log(-lp) - lm
        inner = -np.exp(li)
        with np.errstate(all="ignore"):
            w = np.where(
                inner < -0.7,
                -np.log1p(-np.exp(inner)),
                -np.log(-np.expm1(inner)),
            )
            # (w is exp(inner) where that is small, and -log(-inner) where
            # inner is next to 0)
            out = np.where(inner < -30, inner, np.log(w))
            out = np.where(li < -36, np.log(-np.minimum(li, -1.0)), out)
        return out

    def place(self, target, v, u):
        what, at = target
        if what == "full":
            b = np.exp(u[:, 2])
            m = u[:, 1] - u[:, 2]
            la = u[:, 0] - self._lw(0.5, 0.5, b, m) / b
            return np.column_stack([la, np.log(b), m])
        if what == "param":
            if at == "alpha":
                b, m = np.exp(u[:, 1]), u[:, 0] - u[:, 1]
                la = np.full(len(u), float(v))
            else:
                if at == "beta":
                    b = np.full(len(u), _exp(v))
                    m = u[:, 1] - v
                else:
                    m = np.full(len(u), float(v))
                    b = np.exp(u[:, 1] - v)
                # (the free scale is the median)
                la = u[:, 0] - self._lw(0.5, 0.5, b, m) / b
            return np.column_stack([la, np.log(b), m])
        b, m = np.exp(u[:, 1]), u[:, 0] - u[:, 1]
        if what == "sf":
            y, (p, s) = math.log(at), both(v)
        else:
            y, p, s = v, at, 1 - at
        la = y - self._lw(p, s, b, m) / b
        return np.column_stack([la, np.log(b), m])

    def middle(self, target, th, spread):
        la, lb, lm = th
        b, m, k = math.exp(lb), lm, lb + lm
        med = la + float(self._lw(0.5, 0.5, b, m)) / b
        if target[0] == "full":
            return np.array([med, k, lb]), np.array([spread, 4.0, 8.0])
        if target[0] == "param" and target[1] != "alpha":
            return np.array([med, k]), np.array([2 * spread, 6.0])
        return np.array([k, lb]), np.array([6.0, 10.0])

    def mp_parts(self, th, x):
        """``w`` and ``log(1 - exp(-w))``."""
        w = (x / th[0]) ** th[1]
        return w, mp.log(-mp.expm1(-w)) if w < 1 else mp.log1p(-mp.exp(-w))

    def mp_cdf(self, th, x):
        return mp.exp(th[2] * self.mp_parts(th, x)[1])

    def mp_sf(self, th, x):
        return -mp.expm1(th[2] * self.mp_parts(th, x)[1])

    def mp_pdf(self, th, x):
        w, log = self.mp_parts(th, x)
        return th[2] * th[1] / x * w * mp.exp((th[2] - 1) * log - w)


class GeneralizedGamma(LocationScale):
    """The coordinates of the shape are ``asinh(Q)``."""

    names = ("mu", "sigma", "Q")
    shapes = ("sigma",)
    real = ("mu", "Q")

    def split(self, th):
        return th[:, :1], th[:, 1:2], th[:, 2:3]

    def std(self, w, Q):
        # (a |Q| past 1e4 is left to the power laws)
        Q = np.where(np.abs(Q) < 1e4, Q, np.nan)
        flat = np.abs(Q) < 1e-6
        Qs = np.where(flat, 1.0, Q)
        a = 1 / Qs**2
        u = Qs * w
        f = -a * excess(u) - 0.5 * L2PI - stirling(a)
        lp, lq = log_gamma_tails(a, u)
        up = Qs > 0
        s, F = np.where(up, lq, lp), np.where(up, lp, lq)
        f = np.where(flat, -0.5 * w * w - 0.5 * L2PI, f)
        s = np.where(flat, log_ndtr(-w), s)
        return f, s, np.where(flat, log_ndtr(w), F)

    def std_quantile(self, p, s, Q):
        flat = np.abs(Q) < 1e-6
        Qs = np.where(flat, 1.0, Q)
        a = 1 / Qs**2
        up = log_gamma_quantile(p, s, a)
        down = log_gamma_quantile(s, p, a)
        w = np.where(Qs > 0, up, down) / Qs
        return np.where(flat, ndtri(p) if p < 0.5 else -ndtri(s), w)

    def place(self, target, v, u):
        what, at = target
        if what == "full":
            sigma, Q = np.exp(u[:, 1]), np.sinh(u[:, 2])
            mu = u[:, 0] - sigma * self.std_quantile(0.5, 0.5, Q)
        elif what == "param":
            if at == "mu":
                mu = np.full(len(u), float(v))
                sigma, Q = np.exp(u[:, 0]), np.sinh(u[:, 1])
            else:
                if at == "sigma":
                    sigma = np.full(len(u), _exp(v))
                    Q = np.sinh(u[:, 1])
                else:
                    sigma, Q = np.exp(u[:, 1]), np.full(len(u), float(v))
                mu = u[:, 0] - sigma * self.std_quantile(0.5, 0.5, Q)
        else:
            sigma, Q = np.exp(u[:, 0]), np.sinh(u[:, 1])
            if what == "sf":
                y, (p, s) = math.log(at), both(v)
            else:
                y, p, s = v, at, 1 - at
            mu = y - sigma * self.std_quantile(p, s, Q)
        return np.column_stack([mu, sigma, Q])

    def middle(self, target, th, spread):
        mu, sigma, Q = th[:3]
        med = mu + sigma * float(self.std_quantile(0.5, 0.5, np.array(Q)))
        ls, aq = math.log(sigma), math.asinh(Q)
        if target[0] == "full":
            return np.array([med, ls, aq]), np.array([spread, 5.0, 6.0])
        if target == ("param", "sigma"):
            return np.array([med, aq]), np.array([2 * spread, 6.0])
        if target == ("param", "Q"):
            return np.array([med, ls]), np.array([2 * spread, 6.0])
        return np.array([ls, aq]), np.array([6.0, 7.0])

    def mp_u(self, th, x):
        mu, sigma, Q = th
        w = (mp.log(x) - mu) / sigma
        if Q == 0:
            return w, None, None
        a = 1 / Q**2
        return w, a, a * mp.exp(Q * w)

    def mp_pdf(self, th, x):
        w, a, y = self.mp_u(th, x)
        if a is None:
            return mp.npdf(w) / th[1] / x
        out = a * mp.log(a) + a * th[2] * w - y - mp.loggamma(a)
        return abs(th[2]) * mp.exp(out) / th[1] / x

    def _mp_tail(self, th, x, below):
        w, a, y = self.mp_u(th, x)
        if a is None:
            return mp.ncdf(w if below else -w)
        return mp_gamma_tails(a, y)[0 if below == (th[2] > 0) else 1]

    def mp_cdf(self, th, x):
        return self._mp_tail(th, x, True)

    def mp_sf(self, th, x):
        return self._mp_tail(th, x, False)


class GeneralizedF(LocationScale):
    """``log x = mu + c z``, with ``exp(z)`` an F variable on ``2 s1`` and ``2
    s2``. The coordinates are the logs of the rates of the two tails of ``log
    x``, ``k1 = s1 / c`` and ``k2 = s2 / c``, and of ``c``. A ``P`` below
    ``FLAT`` is left to the generalised gamma, its limit."""

    names = ("mu", "sigma", "Q", "P")
    shapes = ("sigma", "P")
    FLAT = 1e-7
    real = ("mu", "Q")

    def inner(self, th):
        out = np.array(th, float)
        out[..., 3] = np.maximum(out[..., 3], self.FLAT)
        return out

    def split(self, th):
        mu, sigma, Q, P = (th[:, k : k + 1] for k in range(4))
        P = np.where(P < 0.99 * self.FLAT, np.nan, P)
        d = np.sqrt(Q * Q + 2 * P)
        # (1 / s1 + 1 / s2 = d^2 and 1 / s1 - 1 / s2 = Q d; the smaller of
        # the two from their product, d^2 P / 2)
        big = 0.5 * d * (d + np.abs(Q))
        small = 0.5 * d * d * P / big
        A, B = np.where(Q >= 0, big, small), np.where(Q >= 0, small, big)
        return mu, sigma / d, (1 / A, 1 / B)

    def std(self, z, shape):
        s1, s2 = shape
        huge = np.maximum(s1, s2) > 1e8
        s1, s2 = np.where(huge, np.nan, s1), np.where(huge, np.nan, s2)
        p0 = s1 / (s1 + s2)
        # s1 z - (s1 + s2) log(1 - p0 + p0 e^z), from the side where the two
        # do not cancel
        up = z > 0
        share = np.where(up, 1 - p0, p0)
        share = np.where(up & (s2 < s1), s2 / (s1 + s2), share)
        L = np.log1p(share * np.expm1(-np.abs(z)))
        f = np.where(up, -s2 * z, s1 * z) - (s1 + s2) * L
        f = f + 0.5 * np.log(s1 * (s2 / (s1 + s2))) - 0.5 * L2PI
        f = f - stirling(s1) - stirling(s2) + stirling(s1 + s2)
        F, s = log_beta_tails(s1, s2, z + np.log(s1) - np.log(s2))
        return f, s, F

    def std_quantile(self, p, s, shape):
        s1, s2 = shape
        huge = np.maximum(s1, s2) > 1e8
        s1, s2 = np.where(huge, np.nan, s1), np.where(huge, np.nan, s2)
        low = betaincinv(s1, s2, p)
        high = betaincinv(s2, s1, s)
        with np.errstate(all="ignore"):
            lb = betaln(s1, s2)
            ll = np.where(
                low > 1e-250, np.log(low), (math.log(p) + np.log(s1) + lb) / s1
            )
            lh = np.where(
                high > 1e-250,
                np.log(high),
                (math.log(s) + np.log(s2) + lb) / s2,
            )
            # the one that is small tells the other
            ll = np.where(lh < -0.7, np.log1p(-np.exp(lh)), ll)
            lh = np.where(ll < -0.7, np.log1p(-np.exp(ll)), lh)
        return ll - lh + np.log(s2) - np.log(s1)

    @staticmethod
    def _natural(c, k1, k2):
        """sigma, Q and P."""
        A, B = 1 / (k1 * c), 1 / (k2 * c)
        d = np.sqrt(A + B)
        return c * d, (A - B) / d, 2 * A * (B / (A + B))

    def place(self, target, v, u):
        what, at = target
        if what == "param" and at != "mu":
            if at == "sigma":
                k1, k2 = np.exp(u[:, 1]), np.exp(u[:, 2])
                c = _exp(2 * v) / (1 / k1 + 1 / k2)
                sigma, Q, P = self._natural(c, k1, k2)
                sigma = np.full(len(u), _exp(v))
            elif at == "Q":
                Q, P = np.full(len(u), float(v)), np.exp(u[:, 2])
                sigma = np.exp(u[:, 1])
            else:
                P = np.full(len(u), _exp(v))
                Q = np.sinh(u[:, 2]) * math.sqrt(2 * _exp(v))
                sigma = np.exp(u[:, 1])
            th = np.column_stack([u[:, 0], sigma, Q, P])
            _, c, shape = self.split(th)
            sh = (shape[0][:, 0], shape[1][:, 0])
            th[:, 0] -= c[:, 0] * self.std_quantile(0.5, 0.5, sh)
            return th
        i = 1 if what == "full" else 0
        k1, k2, c = np.exp(u[:, i]), np.exp(u[:, i + 1]), np.exp(u[:, i + 2])
        shape = (k1 * c, k2 * c)
        if what == "param":
            mu = np.full(len(u), float(v))
        else:
            if what == "full":
                y, p, s = u[:, 0], 0.5, 0.5
            elif what == "sf":
                y, (p, s) = math.log(at), both(v)
            else:
                y, p, s = v, at, 1 - at
            mu = y - c * self.std_quantile(p, s, shape)
        return np.column_stack([mu, *self._natural(c, k1, k2)])

    def middle(self, target, th, spread):
        th = np.array(th, float)
        th[3] = min(max(th[3], 1e-4), 1e4)
        mu, c, shape = self.split(np.atleast_2d(th))
        s1, s2, c = shape[0][0], shape[1][0], c[0, 0]
        med = th[0] + c * float(self.std_quantile(0.5, 0.5, (s1, s2))[0])
        k = [math.log(s1[0] / c), math.log(s2[0] / c)]
        sg, Q, P = math.log(th[1]), th[2], th[3]
        if target[0] == "param" and target[1] != "mu":
            last = {
                "sigma": [med, *k],
                "Q": [med, sg, math.log(P)],
                "P": [med, sg, math.asinh(Q / math.sqrt(2 * P))],
            }[target[1]]
            return np.array(last), np.array([2 * spread, 5.0, 6.0])
        at = np.array([*k, math.log(c)])
        wide = np.array([5.0, 5.0, 6.0])
        if target[0] == "full":
            return np.append(med, at), np.append(spread, wide)
        return at, wide

    def mp_shape(self, th):
        mu, sigma, Q, P = th
        d = mp.sqrt(Q * Q + 2 * P)
        s1 = 2 / (d * d + Q * d)
        s2 = 2 / (d * d - Q * d)
        return mu, sigma / d, s1, s2

    def mp_pdf(self, th, x):
        with mp.workdps(60):
            mu, c, s1, s2 = self.mp_shape(th)
            z = (mp.log(x) - mu) / c
            r = s1 / s2 * mp.exp(z)
            out = s1 * mp.log(r) - (s1 + s2) * mp.log1p(r)
            out += mp.loggamma(s1 + s2) - mp.loggamma(s1) - mp.loggamma(s2)
            return mp.exp(out) / c / x

    def _mp_tail(self, th, x, below):
        with mp.workdps(60):
            mu, c, s1, s2 = self.mp_shape(th)
            r = s1 / s2 * mp.exp((mp.log(x) - mu) / c)
            # (each tail by its own series where that is short)
            low = r / (1 + r) < s1 / (s1 + s2)
            if low:
                out = mp.betainc(s1, s2, 0, r / (1 + r), regularized=True)
            else:
                out = mp.betainc(s2, s1, 0, 1 / (1 + r), regularized=True)
            return out if below == low else 1 - out

    def mp_cdf(self, th, x):
        return self._mp_tail(th, x, True)

    def mp_sf(self, th, x):
        return self._mp_tail(th, x, False)


class Pareto(PowerLaw):
    """``S = (x / b)^-k`` from ``b`` on: the power law of ``1 / x``."""

    def begin(self, data):
        ends = [data.x[data.kind[0]], data.x[data.kind[-1]] * (1 - 1e-15)]
        ends += [data.xr[data.kind[2]] * (1 - 1e-15)]
        ends = np.concatenate(ends)
        self.edge = -math.log(ends.min()) if len(ends) else -700.0

    def logs(self, th, x):
        lb, k = np.log(th[:, :1]), th[:, 1:2]
        lx = np.log(np.maximum(x, 1e-320))[None, :]
        out = lx < lb - 1e-14 * (1 + np.abs(lb))
        s = np.minimum(k * (lb - lx), 0.0)
        f = np.where(out, -np.inf, np.log(k) + s - lx)
        return f, s, np.where(out, -np.inf, log1mexp(s))

    def place(self, target, v, u):
        what, at = target
        if what == "full":
            return np.exp(
                np.column_stack([-self.edge - np.exp(u[:, 0]), u[:, 1]])
            )
        if what == "param":
            return np.exp(np.column_stack([np.full(len(u), v), u[:, 0]]))
        if what == "sf":
            y, (p, s) = math.log(at), both(v)
        else:
            y, p, s = v, at, 1 - at
        lb = min(-self.edge, y) - np.exp(u[:, 0])
        ls = math.log(s) if s < 0.5 else math.log1p(-p)
        with np.errstate(all="ignore"):
            k = ls / (lb - y)
        return np.column_stack([np.exp(lb), k])

    def mp_sf(self, th, x):
        return min((x / th[0]) ** -th[1], mp.mpf(1))

    def mp_cdf(self, th, x):
        return 1 - self.mp_sf(th, x)

    def mp_pdf(self, th, x):
        return th[1] / x * self.mp_sf(th, x)


def limits_of(name):
    """The laws that a family tends to so slowly that its members do not show
    it, as new instances."""
    inf = math.inf
    toward = {
        "ExpoWeibull": [
            (PowerLaw, {"alpha": "b", "beta": inf, "mu": 0.0}),
            (Frechet, {"alpha": 0.0, "beta": 0.0, "mu": inf}),
        ],
        # (as Q runs off, mu goes to the end of the law, sigma to 0)
        "GeneralizedGamma": [
            (PowerLaw, {"mu": "b", "sigma": 0.0, "Q": inf}),
            (Pareto, {"mu": "b", "sigma": 0.0, "Q": -inf}),
        ],
        "GeneralizedF": [
            (
                GeneralizedGamma,
                {"mu": "mu", "sigma": "sigma", "Q": "Q", "P": 0.0},
            ),
            (PowerLaw, {"mu": "b", "sigma": 0.0, "Q": inf, "P": None}),
            (Pareto, {"mu": "b", "sigma": 0.0, "Q": -inf, "P": None}),
        ],
    }
    out = []
    family = FAMILIES[name]
    if issubclass(family, TwoLocationScale):
        # The scale grows without end where the tail on that side is not an
        # exponential one already
        light = {
            1: ("Normal", "LogNormal", "Gumbel", "Weibull"),
            -1: ("Normal", "LogNormal", "GumbelLEV"),
        }
        rated = issubclass(family, _Rated)
        for way in (1, -1):
            one = Tail()
            one.way, one.log_time = way, family.log_time
            low = 0.0 if family.log_time else -inf
            grows = name in light[way]
            ends = (low if way > 0 else inf) if rated else -way * inf
            one.toward = {
                family.names[0]: ends,
                family.names[1]: (0.0 if rated else inf) if grows else None,
                "sf": 0.0 if way > 0 else 1.0,
                "quantile": low if way > 0 else inf,
            }
            out.append(one)
    for law, ends in toward.get(name, []):
        one = law()
        one.toward = ends
        out.append(one)
    return out


FAMILIES = {
    c.__name__: c
    for c in (
        Normal,
        LogNormal,
        Logistic,
        LogLogistic,
        Gumbel,
        GumbelLEV,
        Weibull,
        Gamma,
        BirnbaumSaunders,
        InverseGaussian,
        Gompertz,
        Beta,
        ExpoWeibull,
        GeneralizedGamma,
        GeneralizedF,
    )
}
