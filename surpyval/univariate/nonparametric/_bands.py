"""The simultaneous confidence bands and the bootstrap bounds of the
non-parametric estimates.

``BandsMixin``, which
:class:`~surpyval.univariate.nonparametric.nonparametric.NonParametric`
inherits, holds ``band`` (the Hall-Wellner and equal precision bands) and
its critical values, and the percentile bounds of the refitted resamples
(``cb(method='bootstrap')``, and ``bootstrap_cb``, deprecated).
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval._bootstrap import (
    Refits,
    Resample,
    Resampling,
    bootstrap_draws,
    check_n_boot,
    percentile_interval,
)
from surpyval.utils.rng import as_generator
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.validation import (
    BOUNDS,
    alpha_ci_error,
    check_alpha_ci,
    check_bound_method,
    check_option,
)

from ._scales import survival_bound

# The equal precision band's default range of a = N sigma^2 / (1 + N
# sigma^2) (#390): its standardized boundary is unbounded as a nears 0 or
# 1, and there the estimate rests on a few failures or a few at risk.
# Klein and Moeschberger's Table C.3 gives its critical values for a_L
# from 0.02 to a_U at 0.98, and its theory is for a range strictly inside
# (0, 1); this range lies inside theirs. (Over the first to the last event
# it covered 0.87-0.93 for 0.95 in simulation, over this range 0.94-0.96,
# n = 40 to 400.)
_EP_RANGE = (0.1, 0.9)

# The functions a band is on ('R' and 'F' the aliases of 'sf' and 'ff').
_BAND_ON = ("sf", "ff", "Hf", "R", "F")


def _step_value(fit: tuple, x: npt.NDArray) -> npt.NDArray:
    """A refit's survival ``(x_b, R_b)``, a step function, at ``x``: 1
    before its first time."""
    x_b, R_b = fit
    idx = np.searchsorted(x_b, x, side="right") - 1
    return np.where(idx < 0, 1.0, R_b[np.clip(idx, 0, len(x_b) - 1)])


# Keyed on exactly what the value depends on, so a model's repeated
# ``band()`` calls (other bound types, other times, the plots) find it
# once (#590).
@functools.lru_cache(maxsize=256)
def _critical_value(
    a_l: float, a_u: float, alpha_ci: float, standardized: bool
) -> float:
    """``BandsMixin._band_critical_value``, for an ``alpha_ci`` it has
    checked."""
    from scipy.stats import norm

    # t = a / (1 - a); a_u = 1 would put the end at infinity, which
    # the grid below cannot reach in finitely many steps.
    a_u = min(float(a_u), 1.0 - 1e-12)
    a_l = min(max(float(a_l), 0.0), a_u)
    t_l, t_u = a_l / (1 - a_l), a_u / (1 - a_u)
    if standardized and t_l <= 0:
        # The standardized bridge is unbounded near a = 0 (the law of
        # the iterated logarithm), so there is no finite value.
        raise ValueError(
            "The equal precision band needs a range [a_l, a_u] with " "a_l > 0"
        )

    u = np.linspace(-1.0, 1.0, 401)
    w = np.full(u.size, u[1] - u[0])
    w[[0, -1]] *= 0.5
    # The distances to the two boundaries, the same for every kernel
    to_upper = np.outer(1 - u, 1 - u)
    to_lower = np.outer(1 + u, 1 + u)

    def kernel(m: float, s: float, A: float) -> npt.NDArray:
        # Row i: the (quadrature-weighted) density of reaching u[j]
        # from u[i] without touching either boundary. The two one-sided
        # survival factors multiply, which neglects touching both in
        # one step: with a step variance of at most a tenth of b^2
        # that is below e^-80.
        # In place, operation for operation as
        # w_i exp(-((u_j - m u_i) / s)^2 / 2) / (s sqrt(2 pi))
        # (1 - e^(-A to_upper)) (1 - e^(-A to_lower)), so the values are
        # the same to the last bit; the two survival factors are
        # multiplied in as e^(-A d) - 1, whose signs cancel exactly.
        K = np.subtract(u[None, :], m * u[:, None])
        K /= s
        np.square(K, out=K)
        K *= -0.5
        np.exp(K, out=K)
        K /= s * np.sqrt(2 * np.pi)
        for d in (to_upper, to_lower):
            survive = np.multiply(-A, d)
            np.expm1(survive, out=survive)
            K *= survive
        K *= w[:, None]
        return K

    # Each value of ``inside`` found, by c: the root search below
    # starts from the two ends of the bracket the climb has already
    # evaluated.
    found: dict[float, float] = {}

    def inside(c: float) -> float:
        c = float(c)
        if c not in found:
            found[c] = _inside(c)
        return found[c]

    def _inside(c: float) -> float:
        from scipy.stats import norm

        if standardized:
            # The standardized bridge as an Ornstein-Uhlenbeck process in
            # log t, on a grid extrapolated in its spacing and its step
            # (``_equal_precision_stays_below``). The grid in u = W(t) /
            # (c sqrt(t)) used here before carried the chord's error and
            # the grid's, about 3e-5 of c over some ranges.
            return _equal_precision_stays_below(c, t_l, t_u, two_sided=True)
        # Hall-Wellner, u = W(t) / (c (1 + t)) = B(a) / c. Within
        # c^2 / 64 of either end of [0, 1] the bridge's standard
        # deviation is below c / 8, so the chance of it reaching c
        # there is below 4 * Phi(-8) ~ 3e-15. A range reaching into
        # those ends is cut back to them, where the density of u is
        # still wide enough for the grid (the bridge is pinned to 0 at
        # both ends, which no grid resolves); a start moved up to t_s
        # takes W(t_s) ~ N(0, t_s).
        edge = c**2 / 64.0
        t_s = max(t_l, min(edge, t_u))
        t_e = max(t_s, min(t_u, (1.0 - edge) / edge))
        b = c * (1.0 + t_s)
        g = norm.pdf(u * b, scale=np.sqrt(t_s)) * b
        # Steps of equal size in v = 1 / (1 + t) = 1 - a keep each
        # step's variance at about a tenth of b^2.
        v_s, v_u = 1.0 / (1.0 + t_s), 1.0 / (1.0 + t_e)
        n = int(np.ceil((v_s - v_u) / (0.1 * c**2)))
        ts = 1.0 / np.linspace(v_s, v_u, n + 1) - 1.0
        for t0, t1 in zip(ts[:-1], ts[1:]):
            b0, b1 = c * (1.0 + t0), c * (1.0 + t1)
            dt = t1 - t0
            g = g @ kernel(b0 / b1, np.sqrt(dt) / b1, 2 * b0 * b1 / dt)
        return float(g @ w)

    target = 1.0 - alpha_ci
    # The supremum is at least |B(a)| at any single a, so the two-sided
    # normal quantile there bounds c from below.
    z = norm.ppf(1.0 - alpha_ci / 2.0)
    if standardized:
        lo = z
    else:
        a_mid = min(max(0.5, a_l), a_u)
        lo = z * np.sqrt(a_mid * (1.0 - a_mid))
    if not t_u > t_l:
        # A single point (a_l == a_u): the bound is attained.
        return float(lo)
    # The number of grid steps grows as 1 / c^2, so ``inside`` is only
    # evaluated down to about the root. The search used to climb from
    # ``lo``, which is far below the root when alpha_ci is large (z is
    # 1.25e-6 at alpha_ci = 1 - 1e-6): alpha_ci = 0.9 took 13 s, and
    # 1 - 1e-6 asked for a 158 TiB grid (#420). At the root itself the
    # steps are bounded (about 8 log(1 / (1 - alpha_ci)), however narrow
    # the range: a path staying within +-c over a stretch of n steps has
    # a probability of about e^(-n / 8)). So start from an upper value
    # and come down: for Hall-Wellner the Kolmogorov tail bound,
    # P(sup |B| > c) <= 2 exp(-2 c^2) over the whole of [0, 1], and for
    # the equal precision band 1 (or ``lo``), climbing if it is short.
    if standardized:
        c = max(lo, 1.0)
    else:
        c = max(lo, np.sqrt(np.log(2.0 / alpha_ci) / 2.0))
    if inside(c) >= target:
        hi = c
        while True:
            c = max(hi / 1.5, lo)
            if c == lo:
                # Within a factor 1.5 of the root, so the grid is too.
                if inside(lo) >= target:
                    # A range too short for the grid to tell apart from
                    # a single point.
                    return float(lo)
                break
            if inside(c) < target:
                break
            hi = c
        lo = c
    else:
        lo, hi = c, 1.5 * c
        while inside(hi) < target:
            lo, hi = hi, 1.5 * hi
    return float(brentq(lambda c: inside(c) - target, lo, hi, xtol=1e-8))


def _stays_below_line(b: float, slope: float, t_l: float, T: float) -> float:
    r"""P(W(t) <= b + slope (t - t_l) for every t in [t_l, t_l + T]), W a
    Brownian motion from 0.

    From W(t_l) = x, a gap g = b - x below the line, the chance of staying
    below a line of that slope for a time T is the Bachelier-Levy formula,
    Phi((g + slope T) / sqrt(T)) - e^{-2 slope g} Phi((slope T - g) /
    sqrt(T)) (1 - e^{-2 slope g} as T -> infinity, 0 there for a slope
    <= 0); it is integrated over W(t_l) ~ N(0, t_l).
    """
    from scipy.integrate import quad
    from scipy.stats import norm

    def stays(gap: float) -> float:
        if gap <= 0:
            return 0.0
        if np.isinf(T):
            return float(-np.expm1(-2 * slope * gap)) if slope > 0 else 0.0
        if T == 0:
            return 1.0
        rt = np.sqrt(T)
        # The second term in logs: e^{-2 slope g} overflows for slope < 0.
        crossed = np.exp(
            -2 * slope * gap + norm.logcdf((slope * T - gap) / rt)
        )
        return float(norm.cdf((gap + slope * T) / rt) - crossed)

    if t_l == 0:
        # W(0) = 0.
        return stays(b)
    s = np.sqrt(t_l)
    return float(
        quad(
            lambda z: norm.pdf(z) * stays(b - s * z),
            -np.inf,
            b / s,
            epsabs=1e-14,
            epsrel=1e-12,
            limit=200,
        )[0]
    )


def _hall_wellner_stays_below(c: float, t_l: float, t_u: float) -> float:
    """P(B(a) <= c for every a in [a_l, a_u]) for a Brownian bridge B: with
    t = a / (1 - a), B(a) = W(t) / (1 + t), so W stays below the line
    c (1 + t), in closed form up to one integral (``_stays_below_line``).
    Over the whole of [0, 1] it is 1 - e^{-2 c^2}."""
    return _stays_below_line(c * (1 + t_l), c, t_l, t_u - t_l)


# The ratio t_U / t_L up to which the equal precision band's boundary
# c sqrt(t) is taken as its chord, which is within c sqrt(t) (r - 1)^2 / 32
# of it: 1.3e-7 c sqrt(t) at r = 1.002, which moves P by about 3e-8. A
# shorter range would need a grid finer than its steps' spread.
_EP_CHORD = 1.002

# The equal precision grid's largest spacing (the coarser of the two).
_EP_SPACING = 0.01

# The equal precision grid's largest step, as the ratio t' / t (the
# coarser of the two).
_EP_STEP = 1.02
# The grid's spacing as a part of a step's standard deviation, at most.
_EP_PER_SD = 0.25
# The fewest steps (the coarser of the two): with 2 and 4 the term after
# the extrapolated one was about 3e-8 of P, with 8 and 16 below 3e-9.
_EP_MIN_STEPS = 8


def _equal_precision_stays_below(
    c: float, t_l: float, t_u: float, two_sided: bool = False
) -> float:
    r"""P(B(a) / sqrt(a (1 - a)) <= c for every a in [a_l, a_u]), or with
    ``two_sided`` P(\|B(a)\| / sqrt(a (1 - a)) <= c).

    With t = a / (1 - a) the standardized bridge is Y = W(t) / sqrt(t),
    in log time s = log(t / t_l) a stationary Ornstein-Uhlenbeck process
    (Y(s + h) given Y(s) = y is N(y / sqrt(q), (q - 1) / q), q = e^h),
    which has no closed form for staying below a level. Its density on a
    grid [min(c, 0) - 8.5, c] (below which a standard normal has 1e-17) is
    propagated over n equal steps in log t, each weighted by the chance
    that the Brownian motion between two grid points does not touch the
    chord of the boundary c sqrt(t), 1 - exp(-2 sqrt(q) (c - y)(c - y') /
    (q - 1)), as the two-sided band's search does. Its two errors are in
    h^2, the grid spacing, and (q - 1)^2, the chord's, and each is
    removed by Richardson extrapolation: spacings h and h / 2 (h at most a
    quarter of a step's standard deviation, and 0.01), steps n and 2 n
    (q at most 1.02, n at least 8). At c = 0 it reproduces Slepian's
    (1962) arcsin(sqrt(t_l / t_u)) / pi to about 1e-10, and a grid four
    times finer, in h and in q, agrees to about 3e-9. A range shorter than the
    grid can resolve (t_u / t_l at most 1.002) is one chord, in closed
    form (``_stays_below_line``).

    Two-sided, the grid is [-c, c] and each step is weighted by the chance
    of touching neither boundary, the product of the two (which neglects
    touching both in one step: the steps keep q - 1 <= c^2 / 10, a step's
    variance below a tenth of c^2, as the Hall-Wellner search does, and
    the spacing at most c / 25). Over a range of one chord, where a path
    has no time to reach -c from c (2 c at least ten of the range's
    standard deviations), it is 1 - 2 (1 - the one-sided value).
    """
    from scipy.stats import norm

    r = t_u / t_l
    if r <= _EP_CHORD and (not two_sided or 2 * c >= 10 * np.sqrt(1 - 1 / r)):
        slope = c * (np.sqrt(t_u) - np.sqrt(t_l)) / (t_u - t_l)
        one = _stays_below_line(c * np.sqrt(t_l), slope, t_l, t_u - t_l)
        return 2.0 * one - 1.0 if two_sided else one
    q_max = 1.0 + min(_EP_STEP - 1.0, 0.1 * c**2) if two_sided else _EP_STEP
    # At least 8 steps: below that the next term after the extrapolated
    # one is about 1e-7 (3e-8 at 8 and 16).
    n = max(_EP_MIN_STEPS, int(np.ceil(np.log(r) / np.log(q_max))))

    def on_grid(h: float, steps: int) -> float:
        q = r ** (1.0 / steps)
        lo = -c if two_sided else min(c, 0.0) - 8.5
        y = np.linspace(lo, c, int(np.ceil((c - lo) / h)) + 1)
        w = np.full(y.size, y[1] - y[0])
        w[[0, -1]] *= 0.5
        s = np.sqrt((q - 1.0) / q)
        K = norm.pdf((y[None, :] - y[:, None] / np.sqrt(q)) / s) / s
        A = 2.0 * np.sqrt(q) / (q - 1.0)
        K *= -np.expm1(-A * np.outer(c - y, c - y))
        if two_sided:
            K *= -np.expm1(-A * np.outer(c + y, c + y))
        K *= w[:, None]
        g = norm.pdf(y)
        for _ in range(steps):
            g = g @ K
        return float(g @ w)

    # The spacing from the smaller steps' standard deviation.
    q2 = r ** (0.5 / n)
    h = min(_EP_SPACING, _EP_PER_SD * np.sqrt((q2 - 1.0) / q2))
    if two_sided:
        h = min(h, c / 25.0)

    def in_h(steps: int) -> float:
        return (4.0 * on_grid(h / 2, steps) - on_grid(h, steps)) / 3.0

    coarse, fine = in_h(n), in_h(2 * n)
    return (4.0 * fine - coarse) / 3.0


@functools.lru_cache(maxsize=256)
def _one_sided_critical_value(
    a_l: float, a_u: float, alpha_ci: float, standardized: bool
) -> float:
    """The one-sided band's critical value: the ``c`` with
    P(sup B(a) <= c) = 1 - alpha_ci over [a_l, a_u], B a Brownian bridge,
    or B(a) / sqrt(a (1 - a)) for the equal precision band (the sup
    without the absolute value; B and -B have the same law, so it serves
    the lower and the upper band)."""
    from scipy.stats import norm

    a_u = min(float(a_u), 1.0 - 1e-12) if standardized else float(a_u)
    a_l = min(max(float(a_l), 0.0), a_u)
    t_l = a_l / (1 - a_l)
    t_u = np.inf if a_u >= 1 else a_u / (1 - a_u)
    if standardized and t_l <= 0:
        raise ValueError(
            "The equal precision band needs a range [a_l, a_u] with a_l > 0"
        )
    target = 1.0 - alpha_ci
    # The supremum is at least B at any one a, so c is at least that
    # value's quantile; a single point (a_l == a_u) attains it.
    z = norm.ppf(target)
    a_mid = min(max(0.5, a_l), a_u)
    lo = z if standardized else z * np.sqrt(a_mid * (1.0 - a_mid))
    if not t_u > t_l:
        return float(lo)
    stays = (
        _equal_precision_stays_below
        if standardized
        else _hall_wellner_stays_below
    )

    def inside(c: float) -> float:
        return stays(c, t_l, t_u)

    # P(sup B > c) <= P(sup |B| > c) <= 2 P(sup B > c), so c lies between
    # the two-sided values at 2 alpha_ci and at alpha_ci (each found to
    # about 1e-8; widened by 1e-3 so the bracket holds whatever their
    # error).
    hi = _critical_value(a_l, a_u, alpha_ci, standardized) + 1e-3
    if 2 * alpha_ci < 1:
        two = _critical_value(a_l, a_u, 2 * alpha_ci, standardized)
        lo = max(lo, two - 1e-3)
    # A range too short for the probabilities to tell lo from the root.
    if inside(lo) >= target:
        return float(lo)
    return float(brentq(lambda c: inside(c) - target, lo, hi, xtol=1e-10))


class BandsMixin:
    """The confidence bands and bootstrap bounds of a
    :class:`NonParametric` estimate, which inherits this mixin."""

    if TYPE_CHECKING:
        # Supplied by NonParametric, the one class that inherits this
        # mixin. Declared rather than defined so the methods below type
        # check without the mixin pretending to own them.
        x: npt.NDArray
        r: npt.NDArray
        R: npt.NDArray
        model: str
        greenwood: npt.NDArray
        data: dict[str, Any]
        _band_n: float | None
        _band_excluded: tuple[int, int] | None
        weighted: bool

        def _display_name(self) -> str: ...

        def cb(
            self,
            x: npt.ArrayLike,
            on: str = "sf",
            alpha_ci: float = 0.05,
            bound: str = "two-sided",
            interp: str = "step",
            bound_type: str = "log-log",
            dist: str = "z",
            method: str = "wald",
            n_boot: int = 200,
            random_state: Any = None,
        ) -> npt.NDArray: ...

        def _scale_name(self, method: str, bound_type: Any) -> Any: ...

        def _lr_unavailable(self) -> tuple[str, str] | None: ...

        def _bounds_within_support(
            self,
            x: npt.ArrayLike,
            f: Callable[[npt.ArrayLike], npt.ArrayLike],
            start: float,
            interp: str = "step",
            method: str = "cb",
        ) -> npt.NDArray: ...

    def _check_resamplable(self) -> None:
        """A ``ValueError`` unless the model holds the data it was fitted
        with, which a bootstrap resamples."""
        if getattr(self, "data", None) is None or "x" not in self.data:
            raise ValueError(
                "Bootstrap requires the data the model was fitted "
                + "with. Models created with 'from_xrd' or "
                + "'fit_from_ecdf' cannot be bootstrapped, and a model "
                + "restored with 'from_dict' needs the data saved with "
                + "it: to_dict(with_data=True)."
            )

    def _case_resampling(self, weighted: bool) -> Resampling:
        """The case bootstrap of this estimate (:mod:`surpyval._bootstrap`):
        the units drawn with replacement and the estimate refitted, each
        refit the times and survival ``(x, R)`` of its steps."""
        # Imported here as the package imports this module on init.
        from surpyval.univariate import nonparametric as nonp
        from surpyval.utils import xcnt_to_xrd

        x_data = self.data["x"]
        c_data = self.data["c"]
        n_data = self.data["n"]
        t_data = self.data["t"]

        # Refit each resample exactly as the original was fitted. Models
        # saved before ``tol``/``max_iter`` were recorded fall back to the
        # ``fit()`` defaults.
        tb_kwargs: dict[str, Any] = {}
        if self.model == "Turnbull":
            tb_kwargs["estimator"] = self.data["estimator"]
            tb_kwargs["tol"] = self.data.get("tol", 1e-10)
            tb_kwargs["max_iter"] = self.data.get("max_iter", 1000)
            tb_kwargs["algorithm"] = self.data.get("algorithm", "EM")

        if weighted:
            # The weighted case bootstrap: the units (a row with n = k is
            # k units) drawn i.i.d. with replacement by position, each
            # with its weight, so a seed gives the same resamples, and the
            # same bounds, at any scale of the weights.
            w_data = np.asarray(self.data["w"], dtype=float)

        def refit(resample: Resample) -> tuple:
            n_b = resample.counts
            keep = n_b > 0
            if self.model == "Turnbull":
                kwargs = dict(tb_kwargs)
                if weighted:
                    kwargs["w"] = w_data[keep]
                fitted = nonp._turnbull(
                    x_data[keep],
                    c_data[keep],
                    n_b[keep],
                    t_data[keep],
                    **kwargs,
                )
                return fitted["x"], fitted["R"]
            x_b, r_b, d_b = xcnt_to_xrd(
                x_data[keep], c_data[keep], n_b[keep], t_data[keep]
            )
            return x_b, nonp._FIT_FUNCS[self.model](r_b, d_b)

        return Resampling(n_data, refit, multinomial=not weighted)

    def _band_excluded_units(self) -> tuple[int, int] | None:
        """The units of a Turnbull fit its Brownian-bridge bands do not
        apply to: ``(interval- or left-censored, right-truncated)``,
        counted (each row's ``n``) from the data or, restored without
        them, as ``to_dict`` stored them; ``None`` where neither is
        known."""
        data = getattr(self, "data", None) or {}
        if "c" in data:
            c = np.asarray(data["c"])
            n = np.asarray(data.get("n", np.ones(c.size)), dtype=float)
            t = data.get("t")
            right = (
                np.zeros(c.size, bool)
                if t is None
                else np.isfinite(np.asarray(t, dtype=float)[:, 1])
            )
            return int(n[(c == -1) | (c == 2)].sum()), int(n[right].sum())
        stored = getattr(self, "_band_excluded", None)
        return None if stored is None else tuple(stored)

    def _refuse_turnbull_band_on_interval_data(self) -> None:
        """A ``ValueError`` if this Turnbull estimate's data have interval-
        or left-censored units, or right-truncated ones, or cannot tell:
        its Brownian-bridge bands are the Kaplan-Meier process's, and
        there it is not the Kaplan-Meier estimate (#1682)."""
        counts = self._band_excluded_units()
        if counts is None:
            raise ValueError(
                "band() of a Turnbull estimate needs to know whether its "
                "data have interval- or left-censored or right-truncated "
                "units, where the band does not apply, and this model "
                "cannot tell: it was restored without its data from a "
                "dictionary written before those counts were stored. "
                "Refit it and save it again, or restore it from "
                "to_dict(with_data=True), or use cb(x), its pointwise "
                "bounds."
            )
        interval, right = counts
        if interval:
            raise ValueError(
                f"band() is not offered for a Turnbull estimate of data "
                f"with interval- or left-censored units ({interval} "
                f"unit{'s' if interval != 1 else ''}): the Hall-Wellner "
                "and equal precision bands rest on the Kaplan-Meier "
                "process's Brownian-bridge limit (Hall and Wellner, 1980; "
                "Nair, 1984), and with such units the NPMLE converges at "
                "n^(1/3) to a non-Gaussian limit (Groeneboom and Wellner, "
                "1992). Use cb(x), its pointwise bounds."
            )
        if right:
            raise ValueError(
                f"band() is not offered for a Turnbull estimate of "
                f"right-truncated data ({right} unit"
                f"{'s' if right != 1 else ''} with a finite truncation "
                "time 'tr'): the Hall-Wellner and equal precision bands "
                "rest on the Kaplan-Meier process's Brownian-bridge limit "
                "(Hall and Wellner, 1980; Nair, 1984), and with right "
                "truncation the Turnbull estimate is not the Kaplan-Meier "
                "(which refuses such data), and no such band is "
                "established for it. Use cb(x), its pointwise bounds."
            )

    def _bootstrap_band_critical_value(
        self,
        valid: npt.NDArray,
        w: npt.NDArray,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
    ) -> float:
        """The bootstrap critical value of the Hall-Wellner band (Akritas,
        1986): the ``1 - alpha_ci`` quantile, over the case bootstrap's
        refits, of the supremum over the band's steps (``valid``) of
        ``D = (S* - S) / (S w)``, ``|D|`` for the two-sided band, ``D``
        for the lower one and ``-D`` for the upper.

        The resample's times are among the data's, so its estimate is
        constant on each of the estimate's steps, and the supremum is the
        largest value at the steps' starts."""
        at = self.x[valid]
        S = self.R[valid]
        scale = w[valid] * S

        def sups(fit: tuple) -> tuple:
            D = (_step_value(fit, at) - S) / scale
            return np.max(np.abs(D)), np.max(D), np.max(-D)

        fits = bootstrap_draws(
            self._case_resampling(False), sups, n_boot, random_state
        )
        fits.warn(
            likelihood=False,
            advice="treat the band as rough",
            what="band's ends",
        )
        side = ("two-sided", "lower", "upper").index(bound)
        draws = fits.values.reshape(-1, 3)[:, side]
        return float(percentile_interval(draws, alpha_ci, "upper"))

    def _bootstrap_lr_reason(self) -> str:
        """Why the deprecated ``bootstrap_cb`` refuses ``method='lr'``: it
        is the bootstrap, and the likelihood-ratio bound, where there is
        one, is ``cb``'s."""
        why = self._lr_unavailable()
        if why is not None:
            return why[0]
        return (
            "bootstrap_cb is the bootstrap; the likelihood-ratio bound is "
            "cb's, with its method set to 'lr'"
        )

    def _band_sample_size(self) -> float:
        """The sample size N of ``band``: the number of items fitted,
        from the data or, restored without them, as ``to_dict`` stored it.
        A model with neither (``from_xrd``, or a dictionary written before
        it was stored) takes the largest risk set, the same number unless
        the data were left truncated (#451)."""
        if getattr(self, "data", None) is not None and "n" in self.data:
            return float(self.data["n"].sum())
        if self._band_n is not None:
            return self._band_n
        return float(np.max(self.r))

    @staticmethod
    def _band_critical_value(
        a_l: float,
        a_u: float,
        alpha_ci: float,
        standardized: bool,
        two_sided: bool = True,
    ) -> float:
        r"""
        Critical value of the supremum of :math:`|B(a)|`, a Brownian bridge
        (the Hall-Wellner band), or of :math:`|B(a)|/\sqrt{a(1 - a)}` (the
        equal precision band), over :math:`[a_l, a_u]`: the ``c`` with
        :math:`P(\sup |\cdot| \le c) = 1 - \alpha`.

        It used to be simulated from bridge paths on a 1000-point grid,
        which misses the excursions between grid points and never looks
        below :math:`a = 0.001`: the value came out about 1.5% low (1.337
        against the Kolmogorov 1.358 over the whole range), for roughly
        94.4% coverage, and a valid range falling between grid points
        crashed. It is now computed numerically, and deterministically.

        With :math:`t = a/(1 - a)`, :math:`B(a) = W(t)/(1 + t)` for a
        Brownian motion :math:`W`, so the event is that :math:`W` stays
        inside :math:`\pm b(t)`, with :math:`b(t) = c(1 + t)` for
        Hall-Wellner and :math:`c\sqrt{t}` for the equal precision band.
        The density of :math:`W(t)/b(t)` on :math:`[-1, 1]` is propagated
        across a grid of times with the Gaussian transition kernel, each
        step weighted by the probability that the Brownian bridge between
        its two ends does not touch either boundary, which for a boundary
        linear over the step is :math:`1 - e^{-2(b - x)(b' - y)/\Delta t}`
        (exact for Hall-Wellner, whose boundary is linear in :math:`t`).
        The non-crossing probability is increasing in ``c``, which is found
        by root finding. It reproduces the Kolmogorov quantiles over the
        whole range to about 1e-8. For the equal precision band the
        density is that of :math:`W(t)/\sqrt{t}`, an Ornstein-Uhlenbeck
        process in :math:`\log t`, on :math:`[-c, c]`, and the errors of
        the boundary's chord and of the grid's spacing are removed by
        Richardson extrapolation (``_equal_precision_stays_below``), to
        about 1e-8 of :math:`c`.

        With ``two_sided=False`` it is the critical value of the one-sided
        band (Hall and Wellner, 1980): the supremum of :math:`B(a)`, or of
        :math:`B(a)/\sqrt{a(1 - a)}`, without the absolute value, which
        serves the lower and the upper band alike as :math:`B` and
        :math:`-B` have the same law. For Hall-Wellner it is in closed form
        up to one integral (``_hall_wellner_stays_below``), :math:`1 -
        e^{-2c^2}` over the whole range; for the equal precision band the
        density is propagated on a grid as above
        (``_equal_precision_stays_below``).

        The value depends on nothing else, and is kept for the last 256
        ``(a_l, a_u, alpha_ci, standardized, two_sided)`` asked for: a
        model's further bands at the same level reuse it (#590).
        """
        if not 0 < 1 - alpha_ci < 1:
            raise alpha_ci_error(alpha_ci)
        if not two_sided:
            return _one_sided_critical_value(
                float(a_l), float(a_u), float(alpha_ci), bool(standardized)
            )
        return _critical_value(
            float(a_l), float(a_u), float(alpha_ci), bool(standardized)
        )

    @keeps_query_shape
    def band(
        self,
        x: npt.ArrayLike | None = None,
        method: str = "hall-wellner",
        bound_type: str = "arcsine",
        alpha_ci: float = 0.05,
        x_range: tuple[float, float] | None = None,
        on: str = "sf",
        bound: str = "two-sided",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Simultaneous confidence band of the survival function, or of the
        failure probability or the cumulative hazard.

        The pointwise bounds from ``cb()`` cover the true value of the
        survival function at each single time with probability
        1 - alpha_ci, but the probability that the *whole* true curve
        lies between them is lower, since the curve has many
        opportunities to escape. A confidence band is widened so that,
        with probability 1 - alpha_ci, the entire survival function
        lies within the band over the observed range. Use the band, not
        the pointwise bounds, to assess whether a hypothesised curve
        (e.g. a fitted parametric distribution) is consistent with the
        data as a whole.

        Two classical bands are available:

        - "hall-wellner": width proportional to
          :math:`(1 + n\sigma^2(t))/\sqrt{n}`; tends to be relatively
          wider in the middle of the curve.
        - "nair", or "equal-precision" (the same band): width
          proportional to the pointwise standard error, i.e. the band is
          the pointwise interval scaled by a larger critical value, so its
          width follows the pointwise bounds everywhere.

        ``bound='lower'`` or ``'upper'`` gives a one-sided band (Hall and
        Wellner, 1980): with probability 1 - alpha_ci the whole curve lies
        above the lower band (or below the upper one). Its critical value
        is that of the one-sided supremum, smaller than the two-sided
        one's, so it is not an end of the two-sided band.

        ``on='ff'`` or ``'Hf'`` gives the band of the failure probability
        :math:`1 - S` or of the cumulative hazard :math:`-\log S`, the
        band of the survival function mapped through the function, which
        keeps its simultaneous coverage. On a Nelson-Aalen model the
        'log-log' and 'arcsine' bands on 'Hf' are Bie, Borgan and
        Liestøl's (1987) log and arcsine-transformed bands of the
        cumulative hazard (Klein and Moeschberger, Section 4.4, Practical
        Note 1); their untransformed band is not offered.

        Critical values are those of the limiting Brownian bridge
        process over the range the band covers, computed numerically
        rather than read from a table or simulated, so they are accurate
        for any range and results are reproducible.

        ``method='bootstrap'`` is the Hall-Wellner band with its critical
        value from the bootstrap instead (Akritas, 1986): the data are
        resampled with replacement (``n_boot`` times), the estimate is
        refitted to each, and the critical value is the 1 - alpha_ci
        quantile of the resamples' statistic
        :math:`\sup_t |\hat S^*(t) - \hat S(t)| / (\hat S(t) w(t))` over
        the band's range, :math:`w = (1 + N\sigma^2)/\sqrt{N}` the
        Hall-Wellner weight (``sup`` of the signed difference for a lower
        band, of its negative for an upper one). As the Brownian bridge's
        value is, it is found on the survival scale and used on every
        ``bound_type``. It takes the sample's own law in place of the
        bridge's limit, which is meant to help where the limit is poor, as
        in small samples. In SurPyval's calibration study it covered below
        nominal, 0.912 two-sided at 95% for n = 30 and 0.932 for n = 100,
        where the Brownian-bridge band covered 0.952 (see the changelog for
        every cell). Akritas's theory is for
        the Kaplan-Meier estimate; the band is offered on Nelson-Aalen and
        Fleming-Harrington estimates too, which share its limit.
        The bootstrap is not offered with the equal precision band's
        shape; for that shape use ``method='nair'`` (or
        ``'equal-precision'``).

        A band covers a range of times :math:`[t_L, t_U]` (``x_range``),
        and is NaN outside it. Its critical value depends on the range
        through :math:`a = N\sigma^2/(1 + N\sigma^2)` at its two ends,
        :math:`\sigma^2` the Greenwood sum, and the theory behind it holds
        for a range inside the data, :math:`0 < a_L < a_U < 1`. The
        Hall-Wellner band covers the first to the last observed event
        (where the variance estimate is positive and finite, and the
        estimate strictly between 0 and 1). The equal precision band's
        boundary grows without limit as :math:`a` approaches 0 or 1, and
        near either end of the data the estimate rests on a handful of
        failures, or of items at risk, whose error is far from normal; by
        default it covers the times with :math:`0.1 \le a \le 0.9`, inside
        the range of Klein and Moeschberger's Table C.3 of its critical
        values (:math:`a_L` from 0.02, :math:`a_U` to 0.98; their Table
        C.4 is the Hall-Wellner band's). Outside the band's range NaN is
        returned, whether or not the model has bounds (``set_support``).
        The theory of these bands is the Kaplan-Meier process's limit,
        for exact and right-censored data. A Turnbull estimate of data
        with interval- or left-censored units refuses them: there the
        NPMLE converges at :math:`n^{1/3}` to a non-Gaussian limit
        (Groeneboom and Wellner, 1992), and no Brownian-bridge band
        applies; so does one of right-truncated data (``tr``), where it is
        not the Kaplan-Meier estimate. Every ``method`` is refused there,
        with the same message, naming its pointwise ``cb()``. On
        exact and right-censored data, left truncated or not, a Turnbull
        estimate with ``turnbull_estimator='Kaplan-Meier'`` is the
        Kaplan-Meier estimate, and its bands are kept.

        The band is applied on the arcsine-square-root scale by default
        (Klein and Moeschberger's transformed bands; Borgan and Liestøl,
        1990). In simulation (Weibull lifetimes, n = 40 to 400, 30%
        censored, the true curve checked over the band's whole range) the
        equal precision band over the first to the last event covered
        0.87 to 0.89 for a nominal 0.95 on the log(-log) scale, the
        default until v0.22, its misses mostly at the first events, 0.93
        on the arcsine scale, and over its default range 0.94 to 0.96 on
        the arcsine scale. The Hall-Wellner band covers about 0.95 over
        the whole range on either scale (#390).

        Parameters
        ----------

        x : array like or scalar, optional
            The values at which the band will be evaluated. Defaults to
            the observed values.
        method : str, optional
            The type of band: 'hall-wellner', 'nair', 'equal-precision'
            or 'bootstrap'. 'equal-precision' is another name for
            'nair', and 'bootstrap' is the Hall-Wellner band with a
            bootstrap critical value (see above). Defaults to
            'hall-wellner'.
        bound_type : ('arcsine', 'log-log', 'plain'), str, optional
            The scale the band is applied on: 'arcsine' the
            arcsine-square-root of the survival function, 'log-log' its
            log(-log), as the pointwise ``cb()`` default, and 'plain' the
            survival function itself ('exp' and 'normal' until v0.30,
            still accepted with a warning). 'arcsine' and 'log-log' keep
            the band
            within [0, 1]. Defaults to 'arcsine', the one that holds its
            level from the first event on (see above).
        alpha_ci : scalar, optional
            The level of significance of the band. Defaults to 0.05.
        x_range : (t_L, t_U), optional
            The times the band covers. Defaults to the first to the last
            event for the Hall-Wellner band, and to the times with
            :math:`0.1 \le a \le 0.9` (see above) for the equal precision
            band.
        on : ('sf', 'ff', 'Hf'), str, optional
            The function the band is on ('R' and 'F' are aliases of 'sf'
            and 'ff'). 'Hf' does not take ``bound_type='plain'``. Defaults
            to 'sf'.
        bound : ('two-sided', 'lower', 'upper'), str, optional
            The two-sided band, or a one-sided band. Defaults to
            'two-sided'.
        n_boot : int, optional
            With ``method='bootstrap'``, the number of resamples, at least
            2. Defaults to 1000. The other methods refuse it.
        random_state : int or numpy.random.Generator, optional
            With ``method='bootstrap'``, the seed or generator of the
            resampling. ``None`` (the default) seeds from numpy's global
            RNG. The other methods refuse it (they use no random numbers).

        Returns
        -------

        band : numpy array
            Array of shape (len(x), 2) with the ``[lower, upper]`` band
            values for the ``on`` function at each x, or of shape
            (len(x),) for a one-sided band, NaN outside the band's range.

        Raises
        ------

        ValueError
            On a Turnbull estimate whose data have interval- or
            left-censored units, or right-truncated ones (``tr``), or one
            restored without its data from a dictionary written before
            those counts were stored, which cannot tell: whatever the
            ``method``, which is checked after the data.
        ValueError
            If ``on`` is not one of the values above, or is 'Hf' with
            ``bound_type='plain'``, or ``bound`` is not one of the values
            above.
        ValueError
            If no value in the band's range has a positive, finite
            variance with an estimate strictly between 0 and 1 (e.g. no
            failures), or the model has no variance estimate
            (``fit_from_ecdf``), or ``alpha_ci`` is not strictly between 0
            and 1, or ``x_range`` is not two increasing times.

        Examples
        --------
        >>> from surpyval import KaplanMeier
        >>> model = KaplanMeier.fit([1, 2, 3, 4, 5, 6, 7, 8],
        ...                         c=[0, 1, 0, 0, 1, 0, 0, 1])
        >>> model.band([4, 6]).round(4)
        array([[0.1209, 0.9652],
               [0.0051, 0.9151]])
        >>> model.cb([4, 6]).round(4)
        array([[0.1802, 0.8441],
               [0.063 , 0.7242]])
        >>> model.band([4, 6], bound="lower").round(4)
        array([0.156 , 0.0171])
        >>> model.band([4, 6], on="Hf", bound_type="log-log").round(4)
        array([[0.1075, 2.7014],
               [0.1911, 4.6669]])

        References
        ----------

        Bie, O., Borgan, Ø. and Liestøl, K. (1987), "Confidence intervals
        and confidence bands for the cumulative hazard rate function and
        their small sample properties", Scandinavian Journal of Statistics
        14, 221-233.

        Borgan, Ø. and Liestøl, K. (1990), "A note on confidence intervals
        and bands for the survival function based on transformations",
        Scandinavian Journal of Statistics 17, 35-41.

        Hall, W. J. and Wellner, J. A. (1980), "Confidence bands for a
        survival curve from censored data", Biometrika 67, 133-143.

        Nair, V. N. (1984), "Confidence bands for survival functions
        with censored data: a comparative study", Technometrics 26,
        265-275.

        Klein, J. P. and Moeschberger, M. L. (2003), "Survival
        Analysis", 2nd ed., Section 4.4 and Tables C.3 and C.4.

        Groeneboom, P. and Wellner, J. A. (1992), "Information Bounds and
        Nonparametric Maximum Likelihood Estimation", Birkhauser.

        Akritas, M. G. (1986), "Bootstrapping the Kaplan-Meier
        estimator", Journal of the American Statistical Association 81,
        1032-1038.

        Slepian, D. (1962), "The one-sided barrier problem for Gaussian
        noise", Bell System Technical Journal 41, 463-501.
        """
        if getattr(self, "weighted", False):
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                "A simultaneous band",
                "the Hall-Wellner and equal precision bands take their "
                "critical values from the process of a sample of units "
                "counted, which weights do not give",
                "Use the pointwise bounds of cb(), which use the robust "
                "variance of the weighted estimate.",
            )
        check_alpha_ci(alpha_ci)
        if self.model == "Turnbull":
            # The data before the method's name: on data no band applies
            # to, every method gets the refusal that names cb(x), not one
            # naming a band that refuses on the same fit (#1938).
            self._refuse_turnbull_band_on_interval_data()
        _band = "a band holds over the whole curve at once, and its "
        method = check_bound_method(
            self,
            "band",
            method,
            ("hall-wellner", "nair", "equal-precision", "bootstrap"),
            wald=(
                _band + "method is the kind of band ('hall-wellner' or "
                "'nair'), each a normal-approximation band",
                "method='hall-wellner' (the default), or cb(x) for the "
                "pointwise bounds",
            ),
            lr=_band + "empirical-likelihood band (Hollander, McKeague and "
            "Yang 1997) is not built",
        )
        if method == "equal-precision":
            method = "nair"
        if method != "bootstrap" and (
            n_boot is not None or random_state is not None
        ):
            raise ValueError(
                "'n_boot' and 'random_state' are used only by "
                "method='bootstrap'; the {!r} band's critical value is "
                "computed, with no random numbers. Leave them out, or use "
                "method='bootstrap'.".format(method)
            )
        if method == "bootstrap":
            if self.model == "Turnbull":
                raise ValueError(
                    "method='bootstrap' is not offered for a Turnbull "
                    "estimate: the bootstrap band's theory (Akritas, 1986) "
                    "is the Kaplan-Meier's. With interval- or "
                    "left-censored rows the NPMLE converges at n^(1/3) to "
                    "a non-Gaussian limit, where the plain bootstrap is "
                    "not consistent (Groeneboom and Wellner, 1992; "
                    "Kosorok, 2008). Use cb(x), its pointwise bounds, or, "
                    "for exact and right-censored data, the bootstrap band "
                    "of KaplanMeier.fit, the same estimate."
                )
            n_boot = check_n_boot(1000 if n_boot is None else n_boot)
            self._check_resamplable()
        bound_type = self._scale_name("band", bound_type)
        check_option("bound_type", bound_type, ("arcsine", "log-log", "plain"))
        check_option(
            "on",
            on,
            _BAND_ON,
            "A band is not available on the density or the hazard rate "
            "('df', 'hf').",
        )
        check_option("bound", bound, BOUNDS)
        if on == "Hf" and bound_type == "plain":
            raise ValueError(
                "bound_type='plain' is not offered with on='Hf': the band "
                "on Hf is -log of the band on sf, and -log of the plain "
                "band is not the linear band of H (Klein and Moeschberger "
                "(4.3.4)), which is not built (Bie, Borgan and Liestol, "
                "1987, found it poor in small samples). Use "
                "bound_type='arcsine' (the default) or 'log-log', their "
                "arcsine and log-transformed bands of H."
            )
        if getattr(self, "greenwood", None) is None:
            raise ValueError(
                "Model has no variance estimate so confidence bands "
                + "cannot be computed. This occurs for models created "
                + "with 'fit_from_ecdf' since the at risk and death "
                + "counts are unknown."
            )

        N = self._band_sample_size()

        with np.errstate(all="ignore"):

            sigma2 = self.greenwood
            valid = (
                np.isfinite(sigma2)
                & (sigma2 > 0)
                & (self.R > 0)
                & (self.R < 1)
            )

            if not valid.any():
                raise ValueError(
                    "Band is undefined: no observations with a positive, "
                    + "finite variance estimate"
                )

            a = N * sigma2 / (1 + N * sigma2)
            ends = np.append(self.x[1:], np.inf)
            if x_range is not None:
                t_l, t_u = self._band_range(x_range)
                # The steps [x_j, x_j+1) that meet [t_L, t_U].
                valid &= (self.x <= t_u) & (ends > t_l)
                what = "in x_range"
            elif method == "nair":
                valid &= (a >= _EP_RANGE[0]) & (a <= _EP_RANGE[1])
                what = (
                    "with a = N sigma^2 / (1 + N sigma^2) between {} and {}, "
                    "the equal precision band's default range; give one "
                    "with x_range, or use the Hall-Wellner band".format(
                        *_EP_RANGE
                    )
                )
            if not valid.any():
                raise ValueError(
                    "Band is undefined: no observations {} with a "
                    "positive, finite variance estimate".format(what)
                )
            a_l = a[valid].min()
            a_u = a[valid].max()

            if method == "bootstrap":
                # A one-sided band on ff or Hf is the other side's band on
                # sf, mapped (below): its value is that side's, as the
                # bootstrap law, unlike the bridge's, need not be
                # symmetric.
                sf_bound = bound
                if on in ("ff", "F", "Hf"):
                    sf_bound = {"lower": "upper", "upper": "lower"}.get(
                        bound, bound
                    )
                crit = self._bootstrap_band_critical_value(
                    valid,
                    (1 + N * sigma2) / np.sqrt(N),
                    alpha_ci,
                    sf_bound,
                    n_boot,
                    random_state,
                )
            else:
                crit = self._band_critical_value(
                    a_l,
                    a_u,
                    alpha_ci,
                    standardized=(method == "nair"),
                    two_sided=(bound == "two-sided"),
                )

            if method == "nair":
                half_width = crit * np.sqrt(sigma2)
            else:
                half_width = crit * (1 + N * sigma2) / np.sqrt(N)

            if bound_type == "arcsine":
                # Klein and Moeschberger's arcsine-square-root bands
                # (Section 4.4): by the delta method arcsin(sqrt(S)) has
                # the standard error sigma sqrt(S / (1 - S)) / 2, sigma^2
                # the Greenwood sum.
                # Near S = 1 the upper end reaches 1, and the band does not
                # pull the cumulative hazard down by a factor e^-c at the
                # first event, as on the log(-log) scale, where a step of
                # a few failures is far from normal (#390).
                lower = survival_bound("arcsine", self.R, -half_width)
                upper = survival_bound("arcsine", self.R, half_width)
            elif bound_type == "log-log":
                # Band applied on the log(-log) scale, as the pointwise
                # exponential Greenwood bounds are.
                lower = survival_bound("log-log", self.R, -half_width)
                upper = survival_bound("log-log", self.R, half_width)
            else:
                lower = survival_bound("plain", self.R, -half_width)
                upper = survival_bound("plain", self.R, half_width)

            lower = np.where(valid, lower, np.nan)
            upper = np.where(valid, upper, np.nan)

            if x is None:
                x = self.x
            x = np.atleast_1d(x).astype(float)
            idx = np.searchsorted(self.x, x, side="right") - 1
            idx_c = np.clip(idx, 0, len(self.x) - 1)
            out = np.empty((x.size, 2))
            out[:, 0] = np.where(idx < 0, np.nan, lower[idx_c])
            out[:, 1] = np.where(idx < 0, np.nan, upper[idx_c])
            outside = (x < self.x.min()) | (x > self.x.max()) | np.isnan(x)
            if x_range is not None:
                outside |= (x < t_l) | (x > t_u)
            out[outside] = np.nan

            # A band on S is a band on any monotone function of it, with
            # the same coverage: F = 1 - S, and H = -log S (Bie, Borgan
            # and Liestol, 1987: the log(-log) band of S is their
            # log-transformed band of H, the arcsine band their arcsine
            # one). Both decrease in S, so the ends swap.
            if on in ("ff", "F"):
                out = 1.0 - out[:, ::-1]
            elif on == "Hf":
                # 0.0 - log: -log(1) is -0.0 (#746).
                out = 0.0 - np.log(out[:, ::-1])

        if bound == "lower":
            return out[:, 0]
        if bound == "upper":
            return out[:, 1]
        return out

    @staticmethod
    def _band_range(x_range: Any) -> tuple[float, float]:
        """``x_range`` as two increasing times ``(t_L, t_U)``."""
        try:
            t_l, t_u = (float(t) for t in x_range)
        except (TypeError, ValueError):
            raise ValueError(
                "'x_range' must be two times (t_L, t_U); got "
                "{!r}".format(x_range)
            ) from None
        if not t_l <= t_u:
            raise ValueError(
                "'x_range' must be two increasing times (t_L, t_U); got "
                "{!r}".format(x_range)
            )
        return t_l, t_u

    @keeps_query_shape
    def bootstrap_cb(
        self,
        x: npt.ArrayLike,
        bound: str = "two-sided",
        alpha_ci: float = 0.05,
        n_boot: int = 200,
        random_state: int | None = None,
        method: str = "bootstrap",
    ) -> npt.NDArray:
        r"""
        The case bootstrap's percentile bounds of the survival function:
        ``cb(x, bound=bound, alpha_ci=alpha_ci, method='bootstrap',
        n_boot=n_boot, random_state=random_state)``, which gives the same
        bounds (see there).

        .. deprecated:: 0.33
           Use ``cb(x, method='bootstrap')`` (D3 of the bounds plan:
           every bootstrap bound is ``method='bootstrap'``). Removed in
           v0.34.

        Raises
        ------

        ValueError
            If the model does not hold the data it was fitted with: a
            model from ``from_xrd`` or ``fit_from_ecdf``, or one restored
            from a dictionary written without ``with_data=True``; if it is
            a weighted Kaplan-Meier, Nelson-Aalen or Fleming-Harrington
            estimate (use ``cb``, whose variance is the robust one); or
            if ``method`` is not ``'bootstrap'``, ``bound`` is unknown or
            ``n_boot`` is not a positive integer.
        """
        from surpyval.utils.deprecation import REMOVED_IN
        from surpyval.utils.warnings import caller_stacklevel

        warnings.warn(
            f"{self._display_name()}.bootstrap_cb is deprecated and will be "
            f"removed in v{REMOVED_IN}; use cb(x, method='bootstrap', "
            "n_boot=..., random_state=...), the same bounds.",
            FutureWarning,
            stacklevel=caller_stacklevel(),
        )
        if self.weighted and self.model != "Turnbull":
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                "bootstrap_cb",
                "a weighted bootstrap of the estimate is not built yet",
                "Use cb(), whose bounds use the robust variance of the "
                "weighted estimate.",
            )
        check_alpha_ci(alpha_ci)
        self._check_resamplable()
        # (after the checks of the model's state, so that what a refusal
        # names is there: a weighted Turnbull estimate has no Wald cb)
        wald: str | tuple[str, str] = (
            "this method is the bootstrap of the estimate",
            "cb(x), the normal-approximation bounds",
        )
        if getattr(self, "_weighted_without_variance", lambda: False)():
            wald = "a weighted Turnbull estimate has no variance formula"
        check_bound_method(
            self,
            "bootstrap_cb",
            method,
            ("bootstrap",),
            wald=wald,
            lr=self._bootstrap_lr_reason(),
        )
        return self.cb(
            x,
            bound=bound,
            alpha_ci=alpha_ci,
            method="bootstrap",
            n_boot=n_boot,
            random_state=random_state,
        )

    def _bootstrap_refits(
        self,
        g: Callable[[tuple], Any],
        n_boot: int,
        random_state: Any,
    ) -> Refits:
        """``g`` of the estimate refitted to each of ``n_boot`` case
        resamples (:meth:`_case_resampling`), for a bound of a summary of
        the estimate: the engine's :class:`~surpyval._bootstrap.Refits`
        (``values`` one row a refit). A refit where ``g`` raises a
        ``ValueError`` (a summary the resample does not define) is left
        out and counted in ``failed``; the caller says so."""
        rs = self._case_resampling(bool(getattr(self, "weighted", False)))
        return bootstrap_draws(rs, g, n_boot, as_generator(random_state))

    def _bootstrap_survival_cb(
        self,
        x: npt.ArrayLike,
        bound: str,
        interp: str,
        alpha_ci: float,
        n_boot: int,
        random_state: Any,
    ) -> npt.NDArray:
        """The percentile bootstrap bounds of the survival function,
        ``[upper, lower]`` when two-sided (as ``_survival_cb`` gives
        them), within the support: ``cb(method='bootstrap')``.

        The units are drawn with replacement ``n_boot`` times and the
        estimate refitted to each (:meth:`_case_resampling`); the bound at
        each time is the percentile interval of the refits' survival
        there (Efron 1981; Efron and Tibshirani 1993, ch. 13; Davison and
        Hinkley 1997, section 5.2 and 3.5). With ``interp='step'`` the
        refits are read at ``x`` itself; otherwise at the estimate's own
        times, and the bounds interpolated between them as the Wald and
        likelihood-ratio bounds are."""
        weighted = bool(getattr(self, "weighted", False))
        rs = self._case_resampling(weighted)
        rng = as_generator(random_state)

        def resampled(q: npt.ArrayLike) -> npt.NDArray:
            x_eval = np.atleast_1d(q).astype(float)
            at = x_eval if interp == "step" else self.x.astype(float)

            def at_x(fit: tuple) -> npt.NDArray:
                return _step_value(fit, at)

            fits = bootstrap_draws(rs, at_x, n_boot, rng)
            fits.warn(likelihood=False, advice="treat the bounds as rough")
            draws = fits.values.reshape(-1, at.size)
            out = percentile_interval(draws, alpha_ci, bound)
            if interp != "step" and draws.shape[0] < 2:
                # No interval at the estimate's times (fewer than 2
                # refits, said by percentile_interval): none between them.
                out = np.full(
                    x_eval.shape + ((2,) if bound == "two-sided" else ()),
                    np.nan,
                )
            elif interp != "step":
                from ._support import interp_bound

                every = np.ones(len(self.x), dtype=bool)
                R = np.asarray(self.R, dtype=float)
                if bound == "two-sided":
                    out = np.stack(
                        [
                            interp_bound(
                                self.x,
                                R,
                                out[:, k],
                                every,
                                x_eval,
                                interp,
                                True,
                            )
                            for k in (0, 1)
                        ],
                        axis=-1,
                    )
                else:
                    out = interp_bound(
                        self.x, R, out, every, x_eval, interp, True
                    )
            # [lower, upper] to the [upper, lower] of ``_survival_cb``
            return out[:, ::-1] if bound == "two-sided" else out

        return self._bounds_within_support(x, resampled, 1.0, interp, "cb")
