"""The hazard ratio ``hr`` of a parametric model.

A model with a hazard ratio ``hr`` has ``hr`` times the hazard of the
same model without it at every age, the offset ``gamma``, limited-failure
proportion ``lfp_p`` and zero inflation ``f0`` included: its cumulative
hazard is ``hr * H0`` and its survival ``R0 ** hr``, where ``H0`` and
``R0`` are the model's without ``hr``. So ``R ** (1 - b) * R ** b = R``
for every model and every ``b``. A zero-inflation mass ``f0`` at 0
becomes ``1 - (1 - f0) ** hr``.

``Parametric`` keeps its own functions for ``hr = 1`` and hands every one
to this module otherwise. Each function here takes the model and works
from :func:`base`, the same model with ``hr = 1``, whose functions are
already precise in both tails (``Hf`` from ``ff`` where it is small).
"""

from __future__ import annotations

import numbers
from typing import Any

import numpy as onp

from surpyval.utils.aliases import canonical_name
from surpyval.utils.validation import warn_outside_unit_interval

from ._moments import _WIDE, variance_about

#: The log of the smallest survival probability a float holds with all
#: its digits: below it ``exp(log_r0)`` loses them, then is 0.
_LOG_TINY = float(onp.log(onp.finfo(float).tiny))

#: The distributions whose hazard-scaled form is the same family at
#: other parameters, with the map ``(params, hr) -> params``: a Weibull's
#: scale becomes ``alpha * hr ** (-1 / beta)`` and an exponential's rate
#: ``hr * lambda``.
_SAME_FAMILY = {
    "Weibull": lambda params, hr: [
        params[0] * hr ** (-1.0 / params[1]),
        params[1],
    ],
    "Exponential": lambda params, hr: [params[0] * hr],
}


def checked_hr(hr: Any) -> float:
    """The hazard ratio given to ``from_params`` or ``fit``, as a float,
    refusing anything but a finite number above 0."""
    value = float(hr) if isinstance(hr, numbers.Real) else onp.nan
    if isinstance(hr, bool) or not (onp.isfinite(value) and value > 0):
        raise ValueError(
            "hr, the hazard ratio, must be a finite number above 0 (1 "
            f"leaves the model as it is); got {hr!r}."
        )
    return value


def refuse_unless_one(hr: Any, what: str, alternative: str) -> None:
    """Refuse a hazard ratio other than 1 given to a model that cannot
    carry one (``what``), saying what to use; ``None`` and 1 pass."""
    if hr is None:
        return
    if checked_hr(hr) != 1:
        raise ValueError(
            f"{what} does not take a hazard ratio (hr = {float(hr):g}): "
            f"{alternative}"
        )


def base(model: Any) -> Any:
    """The model without its hazard ratio: the same object's state with
    ``hr = 1`` (no cached mean)."""
    out = object.__new__(type(model))
    state = dict(model.__dict__)
    state.pop("_mean", None)
    state["hr"] = 1.0
    out.__dict__.update(state)
    return out


def at(model: Any, core: Any, p: float = 1.0, f0: float = 0.0) -> Any:
    """The model, its hazard ratio and offset kept, at the distribution
    parameters ``core``, limited-failure proportion ``p`` and zero
    inflation ``f0``: what a delta-method bound differentiates (``mean``,
    ``mrl`` and the restricted mean of a model with ``hr``)."""
    out = object.__new__(type(model))
    state = dict(model.__dict__)
    state.pop("_mean", None)
    state["params"] = onp.array(core, dtype=float)
    state["lfp_p"] = float(p)
    state["f0"] = float(f0)
    out.__dict__.update(state)
    return out


def same_family(model: Any, from_0: bool = False) -> Any:
    """The model as one of its own family with ``hr = 1``, where the
    family is closed under a hazard ratio (Weibull, Exponential) and the
    model has no limited failure population (an offset and zero
    inflation carry across: ``f0`` becomes ``1 - (1 - f0) ** hr``);
    ``None`` otherwise. With a negative offset and zero inflation the two
    agree ``from_0`` on only: before 0 the mass is among the survivors."""
    if model._fails_early() and not from_0:
        return None
    if model.lfp_p != 1 or getattr(model.dist, "custom", False):
        return None
    rule = _SAME_FAMILY.get(canonical_name(model.dist))
    if rule is None:
        return None
    from surpyval.univariate.parametric.parametric import (
        is_custom_distribution,
    )

    if is_custom_distribution(model.dist):
        return None
    hr = float(model.hr)
    kwargs: dict[str, Any] = {}
    if model.offset:
        kwargs["gamma"] = model.gamma
    if model.zi:
        kwargs["f0"] = float(-onp.expm1(hr * onp.log1p(-float(model.f0))))
    params = rule([float(v) for v in onp.asarray(model.params)], hr)
    return model.dist.from_params(params, **kwargs)


def zero_mass(model: Any) -> float:
    """The probability of failing at 0 of a zero-inflated model with its
    hazard ratio, ``1 - (1 - f0) ** hr``, times the survival to 0."""
    alive = 1.0 - float(model._early_share())
    return float(alive**model.hr * _hazard_at_0(model, alive))


def _hazard_at_0(model: Any, alive: float) -> float:
    """The probability of failing at 0 given survival to it (``alive``
    without the hazard ratio) of a zero-inflated model."""
    return float(-onp.expm1(model.hr * onp.log1p(-float(model.f0) / alive)))


def Hf(model: Any, x: Any) -> Any:
    return model.hr * base(model).Hf(x)


def sf(model: Any, x: Any) -> Any:
    return onp.exp(-model.hr * base(model).Hf(x))


def ff(model: Any, x: Any) -> Any:
    return -onp.expm1(-model.hr * base(model).Hf(x))


def hf(model: Any, x: Any) -> Any:
    b = base(model)
    h0 = onp.asarray(b.hf(x), dtype=float)
    if model.dist.discrete:
        # The probability of failing at k given survival to it: one less
        # the chance of getting through k, (1 - h0) ** hr.
        with onp.errstate(divide="ignore"):
            out = -onp.expm1(model.hr * onp.log1p(-h0))
    else:
        out = model.hr * h0
        if model.f0 != 0:
            # The point mass at 0 is a discrete hazard there
            alive = 1.0 - float(model._early_share())
            at_0 = _hazard_at_0(model, alive)
            out = onp.where(onp.asarray(x) == 0, at_0, out)
    return onp.asarray(out)[()]


def df(model: Any, x: Any, continuous: bool = False) -> Any:
    x_arr = onp.asarray(x, dtype=float)
    if model.dist.discrete:
        # P(T = k) = R(k - 1) h(k)
        out = onp.asarray(model.sf(x_arr - 1.0)) * onp.asarray(model.hf(x))
        return onp.asarray(out, dtype=float)[()]
    b = base(model)
    h0 = onp.asarray(b.hf(x), dtype=float)
    if model.f0 != 0:
        # At 0 the continuous part's own hazard, not the mass's
        at0 = x_arr == 0
        if onp.any(at0):
            with onp.errstate(divide="ignore", invalid="ignore"):
                own = onp.asarray(b.df(x, continuous=True)) / onp.asarray(
                    b.sf(x)
                )
            h0 = onp.where(at0, own, h0)
    s = onp.asarray(model.sf(x), dtype=float)
    with onp.errstate(invalid="ignore"):
        out = onp.where(s == 0, 0.0, model.hr * h0 * s)
    if model.f0 != 0 and not continuous:
        out = onp.where(x_arr == 0, zero_mass(model), out)
    return onp.asarray(out, dtype=float)[()]


def isf(model: Any, s: Any) -> Any:
    if isinstance(s, (list, tuple)):
        s = onp.array(s, dtype=float)
    u = onp.asarray(s, dtype=float)
    scalar = u.ndim == 0
    u = onp.atleast_1d(u)
    bad = warn_outside_unit_interval(u)
    with onp.errstate(divide="ignore", invalid="ignore"):
        # log R0 = log(R) / hr
        log_r0 = onp.log(onp.where(bad, 0.5, u)) / model.hr
    q = _at_log_survival(model, log_r0)
    if model.dist.discrete:
        q = _first_point(model, q, onp.where(bad, 0.5, u))
    q = onp.where(bad | onp.isnan(u), onp.nan, q) + 0.0
    return q[0] if scalar else q


def _at_log_survival(model: Any, log_r0: Any) -> Any:
    """The time at which the model without its hazard ratio has the
    survival ``exp(log_r0)``: by its ``isf`` where that is below 1/2, and
    by its ``qf`` of ``-expm1(log_r0)`` above, which keeps the digits of
    a small failure probability (``1 - R0`` rounds to 0 below 1.1e-16,
    where an exponential's ``qf(1e-20)`` is not 0). Where ``exp(log_r0)``
    is too small for a float (a small hazard ratio: ``5e-4 ** 100`` is 0,
    whose life is infinite) it is solved from the cumulative hazard,
    ``H0(t) = -log_r0``."""
    log_r0 = onp.atleast_1d(onp.asarray(log_r0, dtype=float))
    b = base(model)
    deep = (log_r0 < _LOG_TINY) & (log_r0 > -onp.inf)
    upper = (log_r0 < -onp.log(2.0)) & ~deep
    lower = ~upper & ~deep & ~onp.isnan(log_r0)
    q = onp.full(log_r0.shape, onp.nan)
    with onp.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if onp.any(upper):
            q[upper] = b.isf(onp.exp(log_r0[upper]))
        if onp.any(lower):
            q[lower] = b.qf(-onp.expm1(log_r0[lower]))
        if onp.any(deep):
            q[deep] = _at_cumulative_hazard(b, -log_r0[deep])
    return q


def _at_cumulative_hazard(b: Any, target: Any) -> Any:
    """The time at which the cumulative hazard of ``b``, a model with
    ``hr = 1``, reaches each ``target``, all above ``-_LOG_TINY`` (a
    discrete model's first point at or past it); ``inf`` where that is
    past the largest float, or never (a limited failure population).

    The times are bracketed on one grid, which doubles its distance from
    the time where the survival is the smallest float, and solved there on
    ``b.Hf`` to rounding."""
    from surpyval.univariate.regression._tvc_inverse import bracketed_root

    start = float(b.isf(onp.finfo(float).tiny))
    if b.lfp_p < 1 or not onp.isfinite(start):
        return onp.full(target.shape, onp.inf)
    width = start - float(b.qf(0.5))
    if not width > 0:
        width = max(abs(start), 1.0)
    end = float(b.dist._support_edges(*b.params)[1]) + float(b.gamma)
    top = min(end, float(onp.finfo(float).max))
    grid = onp.minimum(start + width * 2.0 ** onp.arange(1024.0), top)
    grid = onp.unique(onp.concatenate([[start], grid, [top]]))
    if b.dist.discrete:
        grid = onp.unique(onp.floor(grid))

    def H(t: Any) -> Any:
        # (nan at an end where the survival is 0)
        return onp.nan_to_num(
            onp.asarray(b.Hf(t), dtype=float), nan=onp.inf, posinf=onp.inf
        )

    H_grid = onp.maximum.accumulate(H(grid))
    j = onp.searchsorted(H_grid, target)
    q = onp.where(j == 0, grid[0], onp.inf)
    inside = (j > 0) & (j < grid.size)
    if not onp.any(inside):
        return q
    j, goal = j[inside], target[inside]
    lo, hi = grid[j - 1], grid[j]
    if b.dist.discrete:
        # Bisection, while there is a whole number (or a float) between
        for _ in range(64):
            mid = onp.floor(lo + 0.5 * (hi - lo))
            if not onp.any((mid > lo) & (mid < hi)):
                break
            reached = H(mid) >= goal
            lo, hi = onp.where(reached, lo, mid), onp.where(reached, mid, hi)
        q[inside] = hi
        return q
    q[inside] = bracketed_root(
        lambda t, rows: H(t) - goal[rows],
        lo,
        hi,
        H_grid[j - 1] - goal,
        H_grid[j] - goal,
    )
    if onp.isfinite(end):
        # Past the last float before the end of the support: its end
        last = float(H(onp.nextafter(end, -onp.inf)))
        q[inside] = onp.where(goal > last, end, q[inside])
    return q


def _first_point(model: Any, k: Any, s: Any) -> Any:
    """The first point ``k`` of a discrete model's support with ``sf(k)
    <= s``, by the model's own ``sf``: ``R0 ** (1 / hr)`` is rounded, so
    the point found from it can be one off where ``s`` is a value of
    ``sf`` itself."""
    with onp.errstate(invalid="ignore"):
        lo = float(model.dist.support[0])
        finite = onp.isfinite(k) & (s > 0) & (s < 1)
        kk = onp.where(finite, k, lo)
        back = finite & (kk - 1 >= lo)
        back &= onp.asarray(model.sf(kk - 1), dtype=float) <= s
        kk = onp.where(back, kk - 1, kk)
        ahead = finite & ~back & (onp.asarray(model.sf(kk), dtype=float) > s)
        kk = onp.where(ahead, kk + 1, kk)
    return onp.where(finite, kk, k)


def qf(model: Any, p: Any) -> Any:
    if isinstance(p, (list, tuple)):
        p = onp.array(p, dtype=float)
    u = onp.asarray(p, dtype=float)
    scalar = u.ndim == 0
    u = onp.atleast_1d(u)
    bad = warn_outside_unit_interval(u)
    with onp.errstate(divide="ignore", invalid="ignore"):
        # log R0 = log(1 - p) / hr, without rounding 1 - p
        log_r0 = onp.log1p(-onp.where(bad, 0.5, u)) / model.hr
    q = _at_log_survival(model, log_r0)
    if model.dist.discrete:
        q = _first_point(model, q, 1.0 - onp.where(bad, 0.5, u))
    q = onp.where(bad | onp.isnan(u), onp.nan, q) + 0.0
    return q[0] if scalar else q


def _refuse(model: Any, what: str, alternative: str) -> ValueError:
    return ValueError(
        f"{what} of a {model.dist.name} model with a hazard ratio "
        f"(hr = {model.hr:g}) is not available: {alternative}"
    )


#: The most points a discrete model's sums run over before refusing.
_MAX_POINTS = 2**24


def discrete_raw_moment(model: Any, n: int) -> float:
    r"""``E[T ** n]`` of a discrete model on the counts ``0, 1, 2, ...``
    with a hazard ratio and no limited failure population, from its
    survival function :math:`R(k) = P(T > k)`: :math:`\sum_{k \ge 0}
    ((k + 1)^n - k^n) R(k)` (the mean is :math:`\sum_k R(k)`), summed in
    blocks until a block adds nothing."""
    total = 0.0
    start, size = 0, 1024
    while start < _MAX_POINTS:
        k = onp.arange(start, start + size, dtype=float)
        s = onp.asarray(model.sf(k), dtype=float)
        part = float(onp.sum(((k + 1.0) ** n - k**n) * s))
        total += part
        if s[-1] == 0 or (s[-1] < 1e-17 and part <= 1e-17 * total):
            return total
        start += size
        size *= 2
    raise _refuse(
        model,
        f"Moment {n}",
        f"its sum over the counts has not settled after {_MAX_POINTS} "
        "points (a tail that falls as a power of k, whose moment may be "
        "infinite); the mean up to a count n is "
        "model.sf(numpy.arange(n)).sum().",
    )


def _to_infinity(func: Any, origin: float, hazard: Any) -> float:
    """``int_origin^inf func(t) dt`` in any unit of time
    (:func:`~surpyval.univariate.regression.tvc_path.integrate_life`)."""
    from surpyval.univariate.regression.tvc_path import integrate_life

    return integrate_life(func, origin, hazard)


def _from(func: Any, start: float, model: Any) -> float:
    """``int_start^inf func(t) dt`` of a ``func`` of the model's survival,
    in two parts where that falls at 0 past ``start`` (a zero-inflated
    model with a negative offset)."""
    if not (model._fails_early() and start < 0):
        return _to_infinity(func, start, model.Hf)
    from scipy.integrate import quad

    from surpyval.utils.warnings import ignoring_warnings

    with ignoring_warnings():
        before, _ = quad(
            lambda t: float(func(t)),
            start,
            0.0,
            epsabs=0.0,
            epsrel=1e-11,
            limit=200,
        )
    return float(before) + _to_infinity(func, 0.0, model.Hf)


def raw_moment(model: Any, n: int) -> float:
    r"""``E[T ** n]`` of a model with a hazard ratio and no limited
    failure population, by quadrature over its survival function about a
    time :math:`c`: :math:`c^n + \int_c^\infty n t^{n-1} R(t)\,dt -
    \int_{-\infty}^c n t^{n-1} F(t)\,dt`; infinite where ``R`` falls no
    faster than ``t ** -n``. ``c`` is the start of the support, before
    which ``F`` is 0, or the median on the whole line."""
    if model.dist.discrete:
        return discrete_raw_moment(model, n)
    lo = float(getattr(model, "support", (-onp.inf, onp.inf))[0])
    c = lo if onp.isfinite(lo) else float(model.qf(0.5))
    above = _from(lambda t: n * t ** (n - 1) * model.sf(t), c, model)
    if onp.isfinite(lo) or not onp.isfinite(above):
        # (of a zero-inflated model, some failed at 0, before its offset)
        alive = float(model.sf(c)) if model.f0 > 0 else 1.0
        return float(alive * c**n + above)
    # (as an integral to infinity of what is below, seen from c)
    below = _to_infinity(
        lambda u: n * (c - u) ** (n - 1) * model.ff(c - u),
        0.0,
        lambda u: -onp.log(model.ff(c - u)),
    )
    return float(c**n + above - below)


def mean(model: Any, defective: bool) -> float:
    if model.lfp_p < 1 and not defective:
        # (1 - lfp_p) ** hr never fails
        return onp.inf
    same = same_family(model)
    if same is not None:
        return same.mean(defective=defective)
    if model.lfp_p < 1:
        raise _refuse(
            model,
            "The defective mean",
            "it has no closed form with a limited failure population; "
            "model.mean(tau=...) gives the restricted mean.",
        )
    return raw_moment(model, 1)


def moment(model: Any, n: int, defective: bool) -> float:
    if model.lfp_p < 1 and n >= 1 and not defective:
        return onp.inf
    same = same_family(model)
    if same is not None:
        return same.moment(n, defective=defective)
    if n == 0:
        return 1.0
    if model.lfp_p < 1:
        raise _refuse(
            model,
            "A defective moment",
            "it has no closed form with a limited failure population.",
        )
    return raw_moment(model, n)


def var(model: Any, defective: bool) -> float:
    if model.lfp_p < 1 and not defective:
        return onp.inf
    same = same_family(model)
    if same is not None:
        return same.var(defective=defective)
    m1, m2 = mean(model, defective), moment(model, 2, defective)
    if not onp.isfinite(m2) or m2 - m1**2 >= _WIDE * m2:
        return float(m2 - m1**2)
    # (a life so narrow beside its mean that the difference loses its digits)
    return variance_about(
        model.sf,
        model.ff,
        model.qf,
        model.isf,
        model.df if model.dist.discrete else None,
    )


def entropy(model: Any) -> float:
    r"""The differential entropy :math:`-\int f \log f\,dt`: the
    family's closed form for a Weibull or Exponential, and otherwise by
    quadrature, with :math:`\log f = \log hr + \log h_0 - hr\,H_0` from
    the model without its hazard ratio (finite far into the upper tail,
    where ``f`` underflows)."""
    same = same_family(model)
    if same is not None and not model.zi:
        return same.entropy()
    if model.lfp_p != 1 or model.f0 != 0:
        # The atoms at 0 or at infinity: the model's own refusal
        return base(model).entropy()
    if model.dist.discrete:
        raise _refuse(
            model,
            "The entropy",
            "SurPyval has no entropy for a discrete distribution; sum "
            "-p * log(p) over p = model.df(numpy.arange(k)).",
        )
    return _entropy_by_quadrature(model)


def _entropy_by_quadrature(model: Any) -> float:
    from scipy.integrate import quad

    from surpyval.utils.warnings import ignoring_warnings

    b = base(model)
    # Split at the quartiles, so each piece has the mass to find
    q1, q2, q3 = (float(v) for v in model.qf([0.25, 0.5, 0.75]))
    # (with the density per interquartile range, below 1 in either tail
    # in any unit of time)
    log_unit = float(onp.log(model.hr) + onp.log(q3 - q1))

    def integrand(t: Any) -> Any:
        with onp.errstate(all="ignore"):
            h0 = onp.asarray(b.hf(t), dtype=float)
            H0 = onp.asarray(b.Hf(t), dtype=float)
            log_f = onp.log(h0) - model.hr * H0
            value = -model.hr * onp.exp(log_f) * (log_unit + log_f)
        # f = 0 (or the edge of the support): no contribution
        return onp.where(onp.isfinite(log_f), value, 0.0)

    lo, hi = (float(v) for v in model.support)
    pieces = [(q1, q2), (q2, q3)]
    total = float(onp.log(q3 - q1))
    if onp.isfinite(lo):
        pieces.insert(0, (lo, q1))
    else:
        total += _to_infinity(
            lambda u: integrand(q1 - u),
            0.0,
            lambda u: -onp.log(model.ff(q1 - u)),
        )
    if onp.isfinite(hi):
        pieces.append((q3, hi))
    else:
        total += _to_infinity(integrand, q3, model.Hf)
    with ignoring_warnings():
        for a, c in pieces:
            if c > a:
                value, _ = quad(
                    lambda t: float(integrand(t)),
                    a,
                    c,
                    epsabs=0.0,
                    epsrel=1e-11,
                    limit=200,
                )
                total += value
    return float(total)


def mrl(model: Any, x: Any) -> Any:
    t = onp.atleast_1d(onp.asarray(x, dtype=float))
    if model.lfp_p < 1:
        return onp.where(onp.isnan(t), onp.nan, onp.inf)
    same = same_family(model, from_0=not onp.any(t < 0))
    if same is not None:
        return onp.atleast_1d(onp.asarray(same.mrl(t), dtype=float))
    if model.dist.discrete:
        raise _refuse(
            model,
            "The mean residual life",
            "for a discrete distribution sum the survival beyond the age, "
            "as model.sf(numpy.arange(k, n)).sum() / model.sf(k) at age k.",
        )
    lo = float(getattr(model, "support", (-onp.inf, onp.inf))[0])
    out = onp.full(t.shape, onp.nan)
    for i, ti in enumerate(t.ravel()):
        h_at = float(model.Hf(ti)) if not onp.isnan(ti) else onp.nan
        if not onp.isfinite(h_at):
            continue
        # Nothing fails before the support starts, but the units dead on
        # arrival of a zero-inflated model: those fail at 0
        start = max(float(ti), lo)
        wait = start - ti
        if model.f0 > 0 and ti < 0 < start:
            wait = start * float(model.sf(0.0)) - ti
        # int R(s) / R(ti) ds, from the cumulative hazards
        out.flat[i] = wait + _from(
            lambda s, h_at=h_at: onp.exp(h_at - model.Hf(s)), start, model
        )
    return out


def rmst(model: Any, taus: Any) -> Any:
    """``int_0^tau R(t) dt`` at each ``tau``."""
    same = same_family(model, from_0=True)
    if same is not None:
        return same._rmst_values(taus)
    from scipy.integrate import quad

    from surpyval.utils.warnings import ignoring_warnings

    out = onp.full(len(taus), onp.nan)
    for i, tau in enumerate(onp.asarray(taus, dtype=float)):
        if onp.isnan(tau):
            continue
        with ignoring_warnings():
            value, _ = quad(
                lambda u: float(model.sf(u)),
                0.0,
                tau,
                epsabs=0.0,
                epsrel=1e-11,
                limit=200,
            )
        out[i] = value
    return out
