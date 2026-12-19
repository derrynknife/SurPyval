"""The three solved quantiles as they were before #1898 (dev at
52aafc2a, verbatim but for their names and ``self`` passed in): the
InverseGaussian's ``_solve`` and ``_newton``, the GeneralizedGamma's
``_std_quantile`` and the Hypoexponential's ``qf``. Each value computed
alone by these is the value the package must still give, alone or in an
array (``test_isf.py``). Not part of the
package."""

from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.special import gammainccinv, gammaincinv, gammaln

from surpyval.univariate.parametric.distributions import _temme
from surpyval.univariate.parametric.distributions.generalized_gamma import (
    _log_g,
    _log_tails,
)
from surpyval.univariate.parametric.distributions.hypoexponential import (
    _SMALLEST,
    _pieces,
    _validate_rates,
)
from surpyval.utils import normal as norm
from surpyval.utils.warnings import ignoring_warnings

np = onp
Boxable = Any
Numeric = Any


def ig_solve(self: Any, p: Any, s: Any, mu: Any, lam: Any) -> Any:
    """The time with ``F = p`` (``S = s``): scipy's quantile for a
    start, then Newton's method in ``ln x`` on the log of the smaller
    tail."""
    from scipy.stats import invgauss

    p = onp.asarray(p, dtype=float)
    s = onp.asarray(s, dtype=float)
    lower = p <= s
    target = onp.log(onp.where(lower, p, s))
    dist = invgauss(mu / lam, scale=lam)
    with onp.errstate(all="ignore"), ignoring_warnings():
        # Far in a tail, its asymptote: S ~ e^{-lam x / (2 mu^2)}
        # above, F ~ Phi(-sqrt(lam / x)) below; elsewhere scipy's.
        far = onp.where(lower, p, s) < 1e-8
        asymptote = onp.where(
            lower,
            lam / norm.ppf(onp.where(far, p, 0.5)) ** 2,
            -2.0 * mu**2 * onp.log(onp.where(far, s, 0.5)) / lam,
        )
        x = onp.where(
            far,
            asymptote,
            onp.where(
                lower,
                dist.ppf(onp.where(far, 0.5, p)),
                dist.isf(onp.where(far, 0.5, s)),
            ),
        )
        x = onp.where(onp.isfinite(x) & (x > 0), x, mu)
        y = ig_newton(self, onp.log(x), lower, target, mu, lam, 60)
        # Where Newton's method did not reach the target (a start far
        # from it, on a flat stretch of the tail), bisection on ln x,
        # which needs only that the tail is monotone.
        current = onp.where(
            lower,
            self.log_ff(onp.exp(y), mu, lam),
            self.log_sf(onp.exp(y), mu, lam),
        )
        missed = ~(
            onp.abs(current - target)
            <= 1e-12 * onp.maximum(1.0, onp.abs(target))
        )
        if onp.any(missed):
            lo = onp.log(mu) - 700.0 + onp.zeros(y.shape)
            hi = onp.log(mu) + 700.0 + onp.zeros(y.shape)
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                xm = onp.exp(mid)
                # ln F rises with x, ln S falls
                above = onp.where(
                    lower,
                    self.log_ff(xm, mu, lam) > target,
                    self.log_sf(xm, mu, lam) < target,
                )
                hi = onp.where(above, mid, hi)
                lo = onp.where(above, lo, mid)
            y = onp.where(missed, 0.5 * (lo + hi), y)
            y = ig_newton(self, y, lower, target, mu, lam, 4)
        out = onp.exp(y)
    out = onp.where(p <= 0, 0.0, onp.where(s <= 0, onp.inf, out))
    return onp.where(onp.isnan(p) | onp.isnan(s), onp.nan, out)


def ig_newton(
    self: Any,
    y: Any,
    lower: Any,
    target: Any,
    mu: Any,
    lam: Any,
    steps: int,
) -> Any:
    """Newton's method in ``y = ln x`` on the log of the smaller tail
    (``ln F`` where ``lower``, else ``ln S``), to ``target``."""
    for _ in range(steps):
        x = onp.exp(y)
        current = onp.where(
            lower, self.log_ff(x, mu, lam), self.log_sf(x, mu, lam)
        )
        # d ln F / d ln x = x f / F, d ln S / d ln x = -x f / S
        slope = onp.exp(y + self.log_df(x, mu, lam) - current)
        slope = onp.where(lower, slope, -slope)
        step = (current - target) / slope
        step = onp.clip(onp.where(onp.isfinite(step), step, 0.0), -2, 2)
        y = y - step
        if onp.all(onp.abs(step) <= 4e-16 * onp.maximum(1, onp.abs(y))):
            break
    return y


def gg_std_quantile(p: Any, s: Any, Q: Any) -> npt.NDArray:
    r"""The standardised log time :math:`w` at which :math:`F = p` (and
    :math:`S = s = 1 - p`, given separately so that neither rounds):
    the inverse incomplete gamma function for a start, or the normal
    quantile with its first correction in :math:`Q` near the lognormal,
    then Newton's method on the log of the smaller tail, whose accuracy
    is that of :func:`_log_tails`."""
    p, s, Q = (
        onp.array(v)
        for v in onp.broadcast_arrays(
            onp.asarray(p, dtype=float),
            onp.asarray(s, dtype=float),
            onp.asarray(Q, dtype=float),
        )
    )
    lower = p <= s
    target = onp.log(onp.where(lower, p, s))
    with onp.errstate(all="ignore"):
        # Q may vary from point to point (a posterior's quantile at each
        # of its parameter points): both starts, each where it belongs
        near = onp.abs(Q) < _temme.Q_MAX
        z = onp.where(lower, norm.ppf(p), norm.isf(s))
        w_near = z - Q * (z * z + 2.0) / 6.0
        Q_far = onp.where(near, 1.0, Q)
        q = 1.0 / Q_far**2
        small = onp.where(lower, p, s)
        # the gamma variable's lower tail is F for Q > 0, S for Q < 0
        gamma_lower = lower == (Q_far > 0)
        u = onp.where(
            gamma_lower,
            gammaincinv(q, small),
            gammainccinv(q, small),
        )
        # where the gamma variable's lower tail underflows, its
        # asymptote P(q, u) ~ u^q / Gamma(q + 1)
        log_u = onp.where(
            gamma_lower & ~(u > 0),
            (onp.log(small) + gammaln(q + 1.0)) / q,
            onp.log(u),
        )
        w = onp.where(near, w_near, (log_u - onp.log(q)) / Q_far)
        w = onp.where(onp.isfinite(w), w, 0.0)
        for _ in range(60):
            log_s, log_f = _log_tails(w, Q)
            log_s = onp.asarray(log_s, dtype=float)
            log_f = onp.asarray(log_f, dtype=float)
            current = onp.where(lower, log_f, log_s)
            # d(ln F)/dw = g / F, d(ln S)/dw = -g / S
            slope = onp.exp(_log_g(w, Q) - current)
            slope = onp.where(lower, slope, -slope)
            step = (current - target) / slope
            step = onp.where(onp.isfinite(step), step, 0.0)
            # no step longer than 1 in w, or than |w| far out: the log
            # tails are close to linear or quadratic in w
            limit = onp.maximum(1.0, onp.abs(w))
            step = onp.clip(step, -limit, limit)
            w = w - step
            if onp.all(onp.abs(step) <= 4e-16 * onp.maximum(1.0, onp.abs(w))):
                break
    out = onp.where(p <= 0, -onp.inf, onp.where(s <= 0, onp.inf, w))
    return onp.where(onp.isnan(p) | onp.isnan(s), onp.nan, out)


def hypo_qf(u: Any, *rates: Any) -> Any:
    r"""

    Quantile function for the Hypoexponential distribution, the
    inverse of ``ff``. There is no closed form; the failure function
    is inverted by bisection -- on ``log F`` against ``log u`` below
    ``u = 1/2`` and on ``log R`` against ``log(1 - u)`` above it, so a
    tiny probability keeps its digits -- between the bounds

    .. math::
        \frac{-\ln(1 - u)}{\lambda_{\min}} \le q(u) \le
        \frac{m}{\lambda_{\min}} \ln \frac{m}{1 - u},

    the left from the slowest stage alone (the sum exceeds it) and
    the right from a union bound over the stages. ``u = 0`` gives
    ``0`` and ``u = 1`` gives ``inf``.

    Parameters
    ----------

    u : numpy array or scalar
        The percentiles at which the quantile will be calculated
    rates : numpy array or scalars
        The stage rates ``lambda_1, ..., lambda_m``

    Returns
    -------

    q : scalar or numpy array
        The quantiles for the Hypoexponential distribution at each
        value u

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Hypoexponential
    >>> u = np.array([.1, .2, .3, .4, .5])
    >>> Hypoexponential.qf(u, 0.5, 1.5, 3.0)
    array([0.90854377, 1.3054212 , 1.67232635, 2.05027738, 2.46566683])
    """
    r = _validate_rates(rates)
    u_arr = np.asarray(u, dtype=float)
    scalar = u_arr.ndim == 0
    u_flat = np.atleast_1d(u_arr)
    out = np.full(u_flat.shape, np.nan)
    out[u_flat == 0.0] = 0.0
    out[u_flat == 1.0] = np.inf
    inside = (u_flat > 0.0) & (u_flat < 1.0)
    if inside.any():
        u_in = u_flat[inside]
        # u enters as log u below 1/2 and as log(1 - u) above it, and
        # is compared with log F or log R, so a small u keeps its
        # digits: 1 - u rounds to 1 below 1e-16, and the quantile
        # came out at the bisection's floor of about 1e-60 (#447).
        low = u_in <= 0.5
        log_u = np.log(u_in)
        log_1mu = np.log1p(-u_in)
        m, r_min = len(r), float(np.min(r))
        lo = np.maximum(-log_1mu / r_min, _SMALLEST)
        hi = (m / r_min) * (np.log(m) - log_1mu)
        for _ in range(400):
            # a geometric mid-point until the bracket is within a
            # factor of 2, so a quantile of 1e-150 takes a few dozen
            # steps, not a few hundred
            wide = hi > 2.0 * lo
            mid = np.where(
                wide,
                np.exp(0.5 * (np.log(lo) + np.log(hi))),
                lo + 0.5 * (hi - lo),
            )
            p = _pieces(mid, r)
            too_small = np.where(
                low, p["log_ff"] < log_u, p["log_sf"] > log_1mu
            )
            lo = np.where(too_small, mid, lo)
            hi = np.where(too_small, hi, mid)
            if np.all(hi - lo <= 4.0 * np.finfo(float).eps * hi):
                break
        out[inside] = lo + 0.5 * (hi - lo)
    return out[0] if scalar else out
