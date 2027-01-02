from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from autograd import elementwise_grad
from autograd.extend import defvjp, primitive
from autograd.tracer import getval, isbox
from numpy.typing import ArrayLike

import surpyval.utils.boxed_numpy as anp
from surpyval.recurrent.parametric.crow_amsaa import CrowAMSAA
from surpyval.recurrent.parametric.nhpp_fitter import start_from_baseline
from surpyval.recurrent.renewal.renewal_model import (
    discount_weight_derivatives,
)
from surpyval.utils.deprecation import ambiguous_item_ids
from surpyval.utils.removed_names import RemovedName

if TYPE_CHECKING:
    from surpyval.recurrent.renewal.renewal_model import RenewalModel

from surpyval.recurrent.renewal._ari_proof import ARIProblem
from surpyval.recurrent.renewal._bayes_fit import RenewalBayesMixin
from surpyval.recurrent.renewal._derivatives import (
    intensity_derivatives,
    negated,
)
from surpyval.recurrent.renewal.fit_mixin import RenewalFitMixin
from surpyval.utils.dataframe import column_arguments
from surpyval.utils.event_history_data import (
    accepts_event_history_data,
    refuses_unmodelled_data,
)
from surpyval.utils.fitter import singleton_fitter
from surpyval.utils.no_maximum import quiet_maximum_warnings
from surpyval.utils.pickling import Rebuilt
from surpyval.utils.recurrent_data import (
    accepts_recurrent_surpyval_data,
    takes_terminal_column,
)
from surpyval.utils.recurrent_utils import (
    handle_xicn,
    measure_from_entry,
    reject_gapped_observation,
    validate_ari_baseline,
    validate_intensity_model,
    validate_memory,
    validate_nhpp_data,
    validate_renewal_censoring,
    validate_restoration,
)
from surpyval.utils.units import takes_unit


def ari_reduction(
    failure_intensities: np.ndarray, rho: float, m: int | float
) -> np.ndarray | float:
    """
    Intensity reduction ``R_n`` in force just after the most recent failure for
    the Arithmetic Reduction of Intensity model with memory ``m`` (Doyen &
    Gaudoin, 2004).

    ``failure_intensities`` are the baseline intensities ``lambda_0(T_k)``
    evaluated at the failures so far, ordered oldest to newest. The reduction
    uses the most recent ``min(m, n)`` of them::

        R_n = rho * sum_{j=0}^{min(m, n) - 1} (1 - rho)^j lambda_0(T_{n-j})

    ``m = 1`` keeps only the last failure (ARI1) and ``m = inf`` keeps the full
    history (ARI-infinity); ``rho = 0`` gives ``R_n = 0``, i.e. a plain NHPP.
    """
    n = len(failure_intensities)
    if n == 0:
        return 0.0
    upper = n if np.isinf(m) else min(int(m), n)
    recent = np.asarray(failure_intensities[-upper:])[::-1]
    weights = (1.0 - rho) ** np.arange(upper)
    return rho * np.sum(weights * recent)


#: The repair efficiencies every search starts from.
_STARTS = np.array([0.1, 0.5, 0.9])

#: Farther ahead than any failure is looked for.
_FAR = 1e300


def _brackets(
    g: Callable, rate: Callable, reduction: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(hi, never)`` for :func:`ari_gaps`: a time ahead of each unit past
    the root of ``g``, and whether there is no root. ``g(x, rows)`` is
    what is left to find 0 of and ``rate(x, rows)`` the baseline
    intensity, for the units ``rows`` at the times ``x`` ahead."""
    n = reduction.size
    hi, never = np.ones(n), np.zeros(n, dtype=bool)
    growing = np.arange(n)
    for _ in range(60):
        growing = growing[g(hi[growing], growing) < 0]
        if not growing.size:
            break
        hi[growing] *= 2.0
    with np.errstate(all="ignore"):
        # An intensity that is all removed, and stays so (a constant
        # baseline, rho = 1): what g finds is its own rounding. (Not a new
        # unit, with nothing removed, whose baseline starts and ends at 0.)
        now = rate(np.zeros(n), np.arange(n))
        flat = np.flatnonzero(
            (reduction > 0) & (now <= reduction * (1.0 + 1e-12))
        )
        if flat.size:
            later = rate(np.full(flat.size, 2.0**60), flat)
            level = reduction[flat]
            never[flat] = np.abs(later - level) <= 1e-12 * level
        growing = growing[~never[growing]]
        if not growing.size:
            return hi, never
        # Not found by doubling. Where the intensity is below the reduction
        # by then, the failure can only come before it got there, where g
        # is highest: the last time it was not, by bisection on log x.
        for farthest in (False, True):
            # (of those still looked for: the first pass settles some)
            far = np.full(growing.size, _FAR) if farthest else hi[growing]
            past = rate(far, growing) < reduction[growing]
            rows = growing[past]
            low, high = np.full(rows.size, -700.0), np.log(far[past])
            for _ in range(80):
                middle = 0.5 * (low + high)
                above = rate(np.exp(middle), rows) >= reduction[rows]
                low = np.where(above, middle, low)
                high = np.where(above, high, middle)
            peak = np.exp(low)
            comes = g(peak, rows) > 0
            hi[rows[comes]] = peak[comes]
            never[rows[~comes]] = True
            growing = growing[~past]
            if not growing.size:
                return hi, never
        # What is left grows for ever, slowly, or levels off (a baseline
        # with a finite total) short of the energy.
        short = g(np.full(growing.size, _FAR), growing) < 0
        never[growing[short]] = True
        growing = growing[~short]
        while growing.size:
            growing = growing[g(hi[growing], growing) < 0]
            hi[growing] *= 2.0
    return hi, never


def ari_gaps(
    dist: Any,
    dp: Any,
    t0: np.ndarray,
    reduction: np.ndarray,
    energy: np.ndarray,
    polish: bool = False,
) -> np.ndarray:
    """
    The time ``x`` to the next failure of units at times ``t0`` with the
    intensity reductions ``reduction`` in force, for the Exp(1) amounts
    ``energy``: the root of ``Lambda_0(t0 + x) - Lambda_0(t0) - R x =
    energy`` for the baseline intensity ``dist`` with parameters ``dp``.

    It is ``inf`` where no failure ever comes. Under a falling baseline the
    intensity ``lambda_0 - R`` reaches 0 and the unit fails no more (the
    left side is then at its peak; a baseline that could rise again is
    refused by ``validate_ari_baseline``), so a draw whose energy is above that
    peak has no root; nor has one above what is left of a baseline with a
    finite total.

    The root is bracketed by doubling from 1, or by the peak where the
    doubling steps over the stretch that is past the energy
    (:func:`_brackets`), and found by ``solve_bracketed`` to an absolute
    2e-12. The ARI sampler draws with
    it (``energy = -log u``) and :meth:`RenewalModel.next_failure_qf`
    inverts with it (``energy = -log1p(-p)``), with ``polish``: two
    Newton steps on the root, each kept only where it brings the
    equation closer to 0, take a small gap from 2e-12 to the double's
    rounding.
    """
    from surpyval.utils.numeric import solve_bracketed

    t0 = np.asarray(t0, dtype=float)
    reduction = np.asarray(reduction, dtype=float)
    energy = np.asarray(energy, dtype=float)
    cif0 = np.asarray(dist.cif(t0, *dp), dtype=float)

    def g(x: np.ndarray, sel: np.ndarray) -> np.ndarray:
        cif = np.asarray(dist.cif(t0[sel] + x, *dp), dtype=float)
        return cif - cif0[sel] - reduction[sel] * x - energy[sel]

    def rate(x: np.ndarray, sel: np.ndarray) -> np.ndarray:
        value = np.asarray(dist.iif(t0[sel] + x, *dp), dtype=float)
        return np.broadcast_to(value, x.shape)

    hi, never = _brackets(g, rate, reduction)
    gap = np.where(never, np.inf, hi)
    comes = np.flatnonzero(~never)
    g_hi = g(hi[comes], comes)
    # (at the root itself: hi is the gap)
    rest, g_hi = comes[g_hi > 0], g_hi[g_hi > 0]
    if rest.size:
        gap[rest] = solve_bracketed(
            lambda x, sel: g(x, rest[sel]),
            np.zeros(rest.size),
            hi[rest],
            -energy[rest],
            g_hi,
            xtol=2e-12,
        )
    if polish and comes.size:
        found = gap[comes]
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for _ in range(2):
                miss = g(found, comes)
                slope = rate(found, comes) - reduction[comes]
                step = np.maximum(found - miss / slope, 0.0)
                better = np.isfinite(step) & (
                    np.abs(g(step, comes)) < np.abs(miss)
                )
                found = np.where(better, step, found)
        gap[comes] = found
    return gap


def _reduction_sequence(
    failure_intensities: np.ndarray,
    position: int,
    rho: float,
    m: int | float,
) -> np.ndarray:
    """``R_n`` after every failure at once, for failures from many items.

    ``failure_intensities`` holds ``lambda_0`` at each *observed* failure
    with the items laid end to end, and ``position`` gives each failure's
    index within its own item, which is what keeps one item's history
    from leaking into the next.

    This is ``ari_reduction`` evaluated at every prefix, but summed over
    the *window offset* rather than over the failures. The offset only
    ever runs to ``min(m, longest item)``, so the loop is a handful of
    whole-array passes -- for ARI1 exactly one -- in place of one Python
    step per failure. The offset ``i`` contributes only where the item
    actually has ``i`` earlier failures, which is the ``position >= i``
    mask and reproduces ``upper = min(m, n)`` above.

    Differentiable by autograd in ``rho`` and the intensities (#710):
    the sequence is linear in the intensities, with the weights ``rho (1
    - rho)**i`` on the offsets, so its derivatives are the same sums
    over the weights' derivatives (``_Reductions``).
    """
    return _Reductions(position, m)(failure_intensities, rho)


class _Reductions:
    """The offsets of ``_reduction_sequence`` for failures at the
    positions ``position`` within their items, with memory ``m``.
    ``apply(lam, rho, order)`` is the ``order``-th derivative in ``rho``
    of the sequence (the sequence at 0), and ``transpose`` the transpose
    of that linear map of ``lam``: what autograd's derivatives in ``lam``
    and ``rho`` are made of."""

    def __init__(self, position: Any, m: int | float) -> None:
        self.pos = np.asarray(position)
        longest = int(self.pos.max()) + 1 if self.pos.size else 0
        self.span = longest if np.isinf(m) else min(int(m), longest)

    def __call__(self, lam: Any, rho: Any) -> Any:
        """The sequence: ``_reduction_sequence``."""
        if isbox(lam) or isbox(rho):
            return _reduce(lam, rho, self, 0)
        lam = np.asarray(lam, dtype=float)
        if lam.size == 0:
            return lam
        return self.apply(lam, rho, 0)

    def apply(self, lam: np.ndarray, rho: float, order: int) -> np.ndarray:
        lam = np.asarray(lam, dtype=float)
        pos = self.pos
        if order == 0:
            q = 1.0 - rho
            total = np.array(lam, copy=True)
            for i in range(1, self.span):
                shifted = np.concatenate([np.zeros(i), lam[:-i]])
                total += (q**i) * np.where(pos >= i, shifted, 0.0)
            return rho * total
        if self.span == 0:
            return np.zeros_like(lam)
        w = discount_weight_derivatives(float(rho), self.span, order)
        total = w[0] * lam
        for i in range(1, self.span):
            shifted = np.concatenate([np.zeros(i), lam[:-i]])
            total = total + w[i] * np.where(pos >= i, shifted, 0.0)
        return total

    def transpose(self, g: np.ndarray, rho: float, order: int) -> np.ndarray:
        g = np.asarray(g, dtype=float)
        pos = self.pos
        if self.span == 0:
            return np.zeros_like(g)
        w = discount_weight_derivatives(float(rho), self.span, order)
        total = w[0] * g
        for i in range(1, self.span):
            ahead = np.where(pos[i:] >= i, g[i:], 0.0)
            total = total + w[i] * np.concatenate([ahead, np.zeros(i)])
        return total


@primitive
def _reduce(lam: Any, rho: Any, layout: _Reductions, order: int) -> Any:
    return layout.apply(lam, rho, order)


@primitive
def _reduce_transpose(
    g: Any, rho: Any, layout: _Reductions, order: int
) -> Any:
    return layout.transpose(g, rho, order)


defvjp(
    _reduce,
    lambda ans, lam, rho, layout, order: lambda g: _reduce_transpose(
        g, rho, layout, order
    ),
    lambda ans, lam, rho, layout, order: lambda g: anp.sum(
        g * _reduce(lam, rho, layout, order + 1)
    ),
)
defvjp(
    _reduce_transpose,
    lambda ans, h, rho, layout, order: lambda g: _reduce(
        g, rho, layout, order
    ),
    lambda ans, h, rho, layout, order: lambda g: anp.sum(
        g * _reduce_transpose(h, rho, layout, order + 1)
    ),
)


def _event_layout(data: Any) -> tuple:
    """Per-row bookkeeping shared by the likelihood and the residuals.

    ``prev`` is the previous event time, restarting at 0 for each item.
    ``observed`` marks the failures. ``failure_pos`` gives each failure's
    ordinal within its own item, which bounds the reduction window.
    ``in_force`` indexes the reduction sequence at the reduction acting
    over each row's interval, or ``-1`` where the item has not failed
    yet and the intensity is still the unreduced baseline.

    Rows are assumed grouped by item, as ``handle_xicn`` leaves them.
    """
    x = np.asarray(data.x, dtype=float)
    item = np.asarray(data.i)
    observed = np.asarray(data.c) == 0

    starts = np.empty(x.size, dtype=bool)
    starts[0] = True
    starts[1:] = item[1:] != item[:-1]

    prev = np.empty_like(x)
    prev[0] = 0.0
    prev[1:] = x[:-1]
    prev[starts] = 0.0

    # Failures strictly before each row, globally then per item.
    before = np.cumsum(observed) - observed
    first_rows = np.flatnonzero(starts)
    lengths = np.diff(np.append(first_rows, x.size))
    before_item = before - np.repeat(before[first_rows], lengths)

    # Within an item the most recent earlier failure is also the most
    # recent one globally, so the global running count indexes it -- the
    # per-item count only decides whether one exists at all.
    in_force = np.where(before_item > 0, before - 1, -1)
    failure_pos = before_item[observed]
    return prev, observed, failure_pos, in_force


def _active_until(
    rate: Callable,
    start: np.ndarray,
    end: np.ndarray,
    reduction: np.ndarray,
) -> np.ndarray:
    """``end``, or the time in ``(start, end)`` at which the baseline
    intensity ``rate`` falls to the ``reduction`` in force (``start`` if it
    is below it throughout), for each spell without a failure.

    The intensity is ``max(lambda_0(t) - R, 0)``: under a falling baseline
    all of it can be taken off, and the unit then fails no more. Past that
    time the compensator does not grow. Counting on would take the area
    below 0 off it, and make a long spell without a failure more likely the
    longer it lasted. Only a spell that ends without a failure can pass that
    time: a failure needs an intensity above 0, and ARI takes no baseline
    that rises again after it fell."""
    from surpyval.recurrent.renewal._repair_counts import last_active

    with np.errstate(all="ignore"):
        past = np.asarray(rate(end), dtype=float) < reduction
        if not np.any(past):
            return end
        return np.where(past, last_active(rate, start, end, reduction), end)


def _plain(value: Any) -> Any:
    """``value`` with every level of autograd's tracing taken off."""
    while isbox(value):
        value = getval(value)
    return value


@singleton_fitter
class ARI(RenewalBayesMixin, RenewalFitMixin):
    """
    Arithmetic Reduction of Intensity (ARI) imperfect-repair model of Doyen and
    Gaudoin (2004).

    Where the ARA/Kijima models reduce the *virtual age*, ARI reduces the
    failure *intensity* directly. For a baseline (first-failure) intensity
    ``lambda_0`` the process intensity on the interval following the n-th
    failure is::

        lambda(t) = lambda_0(t) - rho * sum_{j=0}^{min(m,n)-1}
                    (1 - rho)^j lambda_0(T_{n-j})

    so each repair subtracts a fraction ``rho`` of (a memory-weighted sum of)
    the past failure intensities. Where the baseline falls with time this can
    reach 0; the intensity is then 0 from there on, and the unit fails no
    more. ``rho = 0`` recovers the plain NHPP defined
    by the baseline intensity (minimal repair) and ``rho = 1`` removes the
    most intensity a repair can; it is not a renewal process (ARI has no
    repair as good as new). The fitted model prints ``rho`` with its
    standard error and Wald interval, and the conclusion of
    ``repair_test()``, the likelihood-ratio tests of the fit against this
    maximal repair (``rho = 1``) and minimal repair (``rho = 0``). The
    baseline, ``baseline=``, is any of the recurrent intensity models
    (``CrowAMSAA``, ``Duane``, ``CoxLewis``); ``CrowAMSAA`` (power law) is
    the default. One on a clock (``EffortClock``, ``ChangePoint``) is
    refused, as its intensity can fall and rise again. It is named
    ``baseline`` rather than ``dist`` because it is not a lifetime
    distribution, as ARA's and GeneralizedRenewal's
    ``dist`` is (#507).

    There is no closed-form marginal intensity. The mean cumulative function
    (``mcf`` and ``plot``) is calculated numerically for ``m = 1`` and ``m =
    inf``, and simulated for the other memories.

    Examples
    --------
    >>> from surpyval.recurrent import ARI, CrowAMSAA
    >>> import numpy as np
    >>>
    >>> x = np.array([3, 9, 20, 35, 56, 4, 11, 25, 44, 70])
    >>> i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    >>>
    >>> model = ARI.fit(x, i, m=1, baseline=CrowAMSAA)
    """

    @staticmethod
    def _build_sampler(model: Any, n: int, state: Any = None) -> Callable:
        from surpyval.recurrent.renewal.renewal_model import DiscountedMemory

        dist = model.model.dist
        dp = model.model.params
        rho = model.rho
        # The baseline intensities at the failures so far, discounted over
        # the last m of them: the intensity reduction is rho times this.
        if state is None:
            memory = DiscountedMemory(n, rho, model.m)
            running = np.zeros(n)
        else:
            # Sequences from units' current states (``UnitStates``): each
            # from its time now, with its own failures' intensities.
            memory = DiscountedMemory.from_history(
                [
                    np.asarray(dist.iif(f, *dp), dtype=float)
                    for f in state.failures
                ],
                rho,
                model.m,
            )
            running = np.array(state.now, dtype=float)

        def step(idx: np.ndarray, u: np.ndarray) -> np.ndarray:
            t0 = running[idx]
            reduction = rho * memory.value(idx)
            gap = ari_gaps(dist, dp, t0, reduction, -np.log(u))
            arrival = t0 + gap
            running[idx] = arrival
            # (a sequence whose next failure never comes is over)
            with np.errstate(all="ignore"):
                at_failure = np.asarray(dist.iif(arrival, *dp), dtype=float)
            memory.record(idx, at_failure)
            return gap

        return step

    def _make_model(
        self,
        baseline: Any,
        baseline_params: ArrayLike,
        rho: float,
        m: int | float,
    ) -> RenewalModel:
        from surpyval.recurrent.renewal.renewal_model import RenewalModel

        # (a saved model comes this way too)
        validate_ari_baseline(baseline)
        model = baseline.from_params(np.asarray(baseline_params).tolist())
        out = RenewalModel(
            model,
            rho,
            "rho",
            "Repair Efficiency",
            "ARI Recurrence",
            self._build_sampler,
            dist_label="Baseline Intensity",
            restoration_bounds=(0, 1),
        )
        out.m = m
        return out

    def _rescaled_increments(self, model: Any, data: Any) -> np.ndarray:
        """
        Per-interval compensator increments (time-rescaling residuals) for a
        fitted ARI model: the integral of the reduced intensity over each
        interval, ``[Lambda_0(t) - Lambda_0(prev)] - R * (t - prev)``, where
        ``R`` is the intensity reduction in force after the previous event
        (up to the time the intensity reaches 0, where it does).
        Aligned with ``data`` rows; iid Exp(1) over the observed intervals
        under the fitted model.
        """
        rho, m = model.rho, model.m
        dist = model.model
        x = np.asarray(data.x, dtype=float)
        prev, observed, failure_pos, in_force = _event_layout(data)

        lam = np.asarray(dist.iif(x[observed]), dtype=float)
        reductions = _reduction_sequence(lam, failure_pos, rho, m)
        active = np.where(in_force >= 0, reductions[in_force], 0.0)

        until = x.copy()
        spell = np.flatnonzero(~observed & (in_force >= 0))
        until[spell] = _active_until(
            dist.iif, prev[spell], x[spell], active[spell]
        )
        delta_cif = np.asarray(dist.cif(until) - dist.cif(prev), dtype=float)
        return delta_cif - active * (until - prev)

    def _refit(self, model: Any, data: Any) -> Any:
        """Refit this model family on ``data`` with the same baseline
        intensity and memory; used by the Cramer-von Mises bootstrap."""
        return self._fit_from_recurrent_data(
            data, baseline=model.model.dist, m=model.m
        )

    def create_negll_func(
        self, data: Any, baseline: Any, m: int | float
    ) -> Callable:
        """The negative log-likelihood of ``[rho, *baseline_params]`` on
        ``data``, for the baseline intensity model ``baseline`` and memory
        ``m``."""
        x = np.asarray(data.x, dtype=float)
        prev, observed, failure_pos, in_force = _event_layout(data)
        x_failures = x[observed]
        reductions_at = _Reductions(failure_pos, m)
        # The cumulative intensity at the item starts is 0: left out of
        # a traced evaluation, as autograd's second derivative of a power
        # law there is nan (0 * inf).
        started = np.flatnonzero(prev != 0)
        from_zero = np.flatnonzero(prev == 0)
        restore = np.argsort(np.concatenate([from_zero, started]))
        # The rows after a unit's last failure, over which the intensity can
        # reach 0
        spells = np.flatnonzero(~observed & (in_force >= 0))

        def active_ends(baseline_params: Any, active: Any) -> np.ndarray:
            ends = x.copy()
            ends[spells] = _active_until(
                lambda t: baseline.iif(t, *baseline_params),
                prev[spells],
                x[spells],
                active[spells],
            )
            return ends

        def traced_ends(baseline_params: Any, active: Any) -> Any:
            # An end at which the intensity reaches 0 moves with the
            # parameters. The gradient does not see that (the intensity is 0
            # there), but the second derivatives do. A Newton step from the
            # time found, its slope held, is the same time with its own
            # derivative. (An intensity that steps down past 0, at a change
            # point, does so at a time that is given: it does not move.)
            values = [_plain(p) for p in baseline_params]
            reduced = _plain(active)
            ends = active_ends(values, reduced)
            moving = np.flatnonzero((ends < x) & (ends > prev))
            left = baseline.iif(ends[moving], *values) - reduced[moving]
            moving = moving[left <= 1e-6 * reduced[moving]]
            if not moving.size:
                return ends
            at = ends[moving]
            slope = elementwise_grad(lambda t: baseline.iif(t, *values))(at)
            step = (baseline.iif(at, *baseline_params) - active[moving]) / (
                slope
            )
            place = np.full(x.size, moving.size)
            place[moving] = np.arange(moving.size)
            return ends - anp.concatenate([step, np.zeros(1)])[place]

        def negll_func(params: np.ndarray) -> float:
            rho = params[0]
            baseline_params = params[1:]

            # lambda_0 at the failures drives the reductions; every row
            # then picks up whichever reduction was in force over its own
            # interval (`in_force` is -1 before the item's first failure,
            # where the baseline is unreduced).
            # autograd's numpy where the parameters are traced
            xp = anp if isbox(params) else np
            lam = baseline.iif(x_failures, *baseline_params)
            reductions = reductions_at(lam, rho)
            active = xp.where(in_force >= 0, reductions[in_force], 0.0)

            # A non-positive intensity is outside the model's support.
            # Checked before the log so it returns inf rather than
            # warning its way to a nan, as the scalar loop did by
            # returning early.
            intensity = lam - active[observed]
            if not np.all(intensity > 0):
                return np.inf

            if xp is anp:
                ends = traced_ends(baseline_params, active)
                cif_prev = anp.concatenate(
                    [
                        np.zeros(from_zero.size),
                        baseline.cif(prev[started], *baseline_params),
                    ]
                )[restore]
            else:
                ends = active_ends(baseline_params, active)
                cif_prev = baseline.cif(prev, *baseline_params)
            delta_cif = baseline.cif(ends, *baseline_params) - cif_prev
            exposure = delta_cif - active * (ends - prev)
            ll = -xp.sum(exposure) + xp.sum(xp.log(intensity))
            return -ll

        terms = intensity_derivatives(baseline)
        if terms is None:
            return negll_func
        has_reduction = in_force >= 0
        acting = in_force[has_reduction]
        n_failures = x_failures.size
        prev_started = prev[started]

        def value_and_grad(params: np.ndarray) -> tuple:
            """``negll_func`` with its gradient, by hand (#728). The
            reductions are linear in the intensities at the failures,
            ``R = A(rho) lam``: the gradient in ``rho`` takes ``A'(rho)
            lam`` and the one in ``lam`` ``A(rho)^T``."""
            rho = float(params[0])
            baseline_params = params[1:]
            with np.errstate(all="ignore"):
                lam, lam_dp = terms.iif(x_failures, baseline_params)
                reductions = reductions_at.apply(lam, rho, 0)
                active = np.where(has_reduction, reductions[in_force], 0.0)
                intensity = lam - active[observed]
                if not np.all(intensity > 0):
                    return np.inf, np.zeros(len(params))
                # (where the intensity reaches 0 before the end, its
                # change with the parameters does not count: it is 0 there)
                ends = active_ends(baseline_params, active)
                gap = ends - prev
                cif_x, cif_x_dp = terms.cif(ends, baseline_params)
                cif_prev, cif_prev_dp = terms.cif(
                    prev_started, baseline_params
                )
                ll = (
                    -(np.sum(cif_x) - np.sum(cif_prev))
                    + np.dot(active, gap)
                    + np.sum(np.log(intensity))
                )
                # d ll / d active, then d ll / d R
                d_active = np.array(gap)
                d_active[observed] -= 1.0 / intensity
                d_reductions = np.bincount(
                    acting,
                    weights=d_active[has_reduction],
                    minlength=n_failures,
                )
                d_rho = np.dot(d_reductions, reductions_at.apply(lam, rho, 1))
                d_lam = 1.0 / intensity + reductions_at.transpose(
                    d_reductions, rho, 0
                )
                d_p = np.array(
                    [
                        np.dot(d_lam, dl) - np.sum(dx) + np.sum(dprev)
                        for dl, dx, dprev in zip(lam_dp, cif_x_dp, cif_prev_dp)
                    ]
                )
            finite = bool(
                np.isfinite(ll)
                and np.isfinite(d_rho)
                and np.all(np.isfinite(d_p))
            )
            found = (float(ll), float(d_rho), d_p) if finite else None
            return negated(found, negll_func, params)

        negll_func.value_and_grad = value_and_grad  # type: ignore
        floor = getattr(terms, "search_floor", None)
        if floor is not None:
            negll_func.search_floor = np.array(  # type: ignore
                [1.0, *floor(x)]
            )
        return negll_func

    #: Removed in v0.30: ``fit`` takes the data object itself.
    fit_from_recurrent_data = RemovedName("call fit(data)", "0.30")

    @refuses_unmodelled_data
    def _fit_from_recurrent_data(
        self,
        data: Any,
        baseline: Any = CrowAMSAA,
        m: int | float = 1,
        init: ArrayLike | None = None,
    ) -> RenewalModel:
        """
        Fit the ARI model from recurrent data.

        Parameters
        ----------

        data : EventHistoryData
            Data containing the recurrence details.
            An item with delayed entry (a ``tl``) is taken to be as
            new at entry, with its times counted from there (see
            :meth:`fit`). A finite right truncation ``tr`` ends an
            item's observation there, as a ``c=1`` row at ``tr``
            would (#624).
        baseline : object, optional
            A recurrent baseline intensity model (``CrowAMSAA``, ``Duane``,
            ``CoxLewis``). Default is ``CrowAMSAA``.
        m : int or float, optional
            Memory of the ARI model; a positive integer or ``numpy.inf``.
            Default is 1.
        init : list, optional
            Initial parameters ``[rho, *baseline_params]`` for the
            optimizer.

        Returns
        -------

        RenewalModel
            A fitted renewal model.
        """
        validate_intensity_model(baseline, type(self).__name__)
        validate_ari_baseline(baseline)
        validate_memory(m)
        validate_renewal_censoring(data.c, type(self).__name__)
        reject_gapped_observation(data, type(self).__name__)
        # Delayed entry: as new at entry (#615).
        data = measure_from_entry(data, type(self).__name__)
        # The baseline is an NHPP intensity, with the same needs: some
        # events, times inside its support (no event at t = 0 for a power
        # law) and more than one failure-truncated event.
        validate_nhpp_data(data, baseline)
        self._refuse_unseen_repair(data, type(self).__name__, "rho")

        neg_ll = self.create_negll_func(data, baseline, m)
        self._known_maximum(
            neg_ll, lambda: ARIProblem(data, baseline), type(self).__name__
        )
        base_params0 = self._default_start(
            lambda: self._initial_baseline_params(data, baseline), init
        )
        res, params = self._fit_restoration_ml(
            data,
            neg_ll,
            (0, 1),
            "rho",
            baseline,
            tuple(_STARTS),
            base_params0,
            init,
            more_starts=lambda missing: self._more_starts(
                data, baseline, neg_ll, base_params0, missing
            ),
        )
        rho, *baseline_params = params
        out = self._make_model(baseline, baseline_params, rho, m)
        # The likelihood kept as what it is built from, so the model
        # pickles (#573), with its parameters' units for the check that
        # this is a maximum (``_in_units``)
        built = neg_ll
        neg_ll = Rebuilt(
            self.create_negll_func, (data, baseline, m), built=neg_ll
        )
        if hasattr(built, "search_floor"):
            neg_ll.search_floor = built.search_floor  # type: ignore
        self._attach_inference(out, neg_ll, [rho, *baseline_params], res, data)
        return out

    def _more_starts(
        self,
        data: Any,
        baseline: Any,
        neg_ll: Callable,
        base_params: Any,
        missing: list,
    ) -> list:
        """Further starts for the search, for the repair efficiencies
        ``missing`` at which the plain fit of the baseline leaves some
        failure no intensity.

        The plain fit takes the repairs' effect for a fall of the baseline,
        so under a strong repair it can fall where the baseline rises, and
        rule out the very efficiencies the data come from: the search then
        settles on a maximum next to no repair. Each missing efficiency is
        started from two other baselines that leave it one: that fitted to
        the units' first failures (until its first repair a unit follows
        the baseline alone), and one of a nearly constant intensity, of
        which a repair never takes all.

        Where every efficiency is missing (a baseline that falls, with a
        long memory above all), 0.1 is halved as well until it leaves one,
        as a small enough efficiency always does."""
        first = self._first_failure_params(data, baseline)
        level = self._level_params(data, baseline)
        starts = [
            [rho, *params]
            for rho in missing
            for params in (first, level)
            if params is not None and self._finite_at(neg_ll, [rho, *params])
        ]
        if len(missing) < _STARTS.size:
            return starts
        for params in (base_params, first):
            if params is None:
                continue
            rho = _STARTS[0]
            for _ in range(40):
                rho *= 0.5
                if self._finite_at(neg_ll, [rho, *params]):
                    starts += [[rho, *params], [0.1 * rho, *params]]
                    break
        return starts

    @staticmethod
    def _level_params(data: Any, baseline: Any) -> "np.ndarray | None":
        """The baseline fitted to the units' failures spread evenly over
        the time each was watched, so with an intensity as near to constant
        as it has, or ``None`` where it cannot be fitted."""
        x, item = np.asarray(data.x, dtype=float), np.asarray(data.i)
        seen = np.asarray(data.c) == 0
        prev = _event_layout(data)[0]
        even = x.copy()
        for unit in np.unique(item):
            rows = np.flatnonzero(item == unit)
            begin, end, k = prev[rows[0]], x[rows[-1]], seen[rows].sum()
            even[rows[seen[rows]]] = begin + (end - begin) * (
                (np.arange(k) + 0.5) / max(k, 1)
            )
        try:
            with quiet_maximum_warnings(), np.errstate(all="ignore"):
                spread = handle_xicn(
                    even, item, np.asarray(data.c), as_recurrent_data=True
                )
                params = np.asarray(
                    baseline._fit_from_recurrent_data(spread).params,
                    dtype=float,
                )
        except Exception:
            return None
        return params if np.all(np.isfinite(params)) else None

    @staticmethod
    def _first_failure_params(data: Any, baseline: Any) -> "np.ndarray | None":
        """The baseline fitted to each unit's time to its first failure, or
        ``None`` where it cannot be."""
        x, item = np.asarray(data.x, dtype=float), np.asarray(data.i)
        first = np.append(True, item[1:] != item[:-1])
        try:
            with quiet_maximum_warnings(), np.errstate(all="ignore"):
                rows = handle_xicn(
                    x[first],
                    item[first],
                    np.asarray(data.c)[first],
                    as_recurrent_data=True,
                )
                params = np.asarray(
                    baseline._fit_from_recurrent_data(rows).params, dtype=float
                )
        except Exception:
            return None
        return params if np.all(np.isfinite(params)) else None

    @staticmethod
    def _initial_baseline_params(data: Any, baseline: Any) -> np.ndarray:
        """
        Initial parameters for the baseline intensity model: the plain NHPP fit
        of that baseline if it succeeds, otherwise its own parameter
        initialiser. (ARI's baseline is an intensity model, not a lifetime
        distribution, so this differs from the other repair fitters.)
        """
        try:
            base_params = start_from_baseline(data, baseline)
            if not np.all(np.isfinite(base_params)):
                raise ValueError
        except Exception:
            base_params = np.asarray(baseline.parameter_initialiser(data.x))
        return base_params

    @ambiguous_item_ids("fit(x, c, n, t)")
    @takes_unit
    @accepts_recurrent_surpyval_data
    @accepts_event_history_data
    def fit(
        self,
        x: ArrayLike,
        i: ArrayLike | None = None,
        c: ArrayLike | None = None,
        n: ArrayLike | None = None,
        baseline: Any = CrowAMSAA,
        m: int | float = 1,
        init: ArrayLike | None = None,
        tl: ArrayLike | None = None,
    ) -> RenewalModel:
        """
        Fit the ARI model.

        Parameters
        ----------

        x : array_like
            The event times, pooled over items (each row belongs to the item
            named in ``i``), measured from the start of each item's life.
            Or a ``SurpyvalData`` with each row's unit ``i``, which
            holds the data: ``fit(data)``, with the other data
            arguments left out. Its rows are read as each unit's
            history (gaps as ``windows``, covariates that change
            within a unit by ``fit_tvc`` where the model has one),
            and the model's ``notes`` say what was made of the
            terminal flags ``a``.
        i : array_like, optional
            Identity of the item each row belongs to. Defaults to all rows
            belonging to one item.
        c : array_like, optional
            Censoring indicators: 0 an observed failure, 1 the
            right-censored end of an item's observation. Other codes raise
            a ``ValueError``. Defaults to all observed.
        n : array_like, optional
            The number of events each row stands for. This model takes exact
            events (``c=0``) and end-of-observation rows (``c=1``), each of
            which stands for one, so every ``n`` is 1 (``n > 1`` is refused:
            repeat the row for simultaneous events). Defaults to 1.
        baseline : object, optional
            A recurrent baseline intensity model (``CrowAMSAA``, ``Duane``,
            ``CoxLewis``). Default is ``CrowAMSAA``. Unlike ARA's and
            GeneralizedRenewal's ``dist``, it is not a lifetime
            distribution: passing one (e.g. ``Weibull``) raises a
            ``ValueError`` that names the alternatives (#507).
        m : int or float, optional
            Memory of the ARI model; a positive integer or ``numpy.inf``.
            Default is 1.
        init : list, optional
            Initial parameters ``[rho, *baseline_params]`` for the
            optimizer.
        tl : array_like or scalar, optional
            Delayed entry: the time each item's observation began, when
            its failures before then were not recorded (a scalar for every
            item; one value per row, the same on every row of an item; or
            one value per item, in the sorted order of the item ids,
            ``np.unique(i)``, read per row when there are as many rows as
            items).
            The item is taken to be **as new at entry**, as after an
            overhaul: the baseline intensity's clock restarts at ``tl``,
            with no reduction from earlier repairs, so its times count
            from there and its history before entry plays no part. That
            is exact for an item renewed at entry and an assumption
            otherwise; the fitted model's ``data`` hold the times from
            entry.
            A negative ``tl`` (an entry age below 0, almost always a
            data error on an age scale) is used as given, with a
            ``UserWarning``.

        Returns
        -------

        RenewalModel
            A fitted renewal model.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import ARI, CrowAMSAA
        >>> x = np.array([3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60])
        >>> i = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
        >>> c = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
        >>> model = ARI.fit(x, i, c=c, m=1, baseline=CrowAMSAA)
        >>> model.model.params.round(3)
        array([3.508, 1.3  ])
        >>> round(float(model.rho), 3)
        1.0
        """
        # Before the data: a lifetime distribution here (as ARA takes)
        # failed deep inside the fit (#495).
        validate_intensity_model(baseline, type(self).__name__)
        validate_ari_baseline(baseline)
        data = handle_xicn(x, i, c, n, tl=tl)
        return self._fit_from_recurrent_data(data, baseline, m, init=init)

    @ambiguous_item_ids("fit_from_df(df, x_col, c_col, n_col)", column=True)
    @column_arguments("x", "i", "c", "n", "tl", "tr")
    @takes_unit
    @takes_terminal_column
    def fit_from_df(
        self,
        df: Any,
        x_col: str,
        i_col: str | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        **fit_options: Any,
    ) -> RenewalModel:
        """
        Fit to an event log held in the columns of a
        :class:`pandas.DataFrame`.

        As every recurrent ``fit_from_df``: the column names are passed in
        place of the arrays :meth:`fit` takes, and every other :meth:`fit`
        option (``baseline``, ``m``, ``init``) is passed to it unchanged.

        Parameters
        ----------
        df : pandas.DataFrame
            The event log.
        x_col : str
            Column of event (and end-of-observation) times.
        i_col : str, optional
            Column of item / unit ids. Defaults to a single item.
        c_col : str, optional
            Column of censoring flags (0 an event, 1 the end of a unit's
            observation).
        n_col : str, optional
            Column of event counts per row.
        tl_col : str, optional
            Column of entry times: each item as new at its entry (see
            :meth:`fit`).
        tr_col : str, optional
            Refused: ARI takes no right truncation.
        **fit_options
            Every other option of :meth:`fit`.

        Returns
        -------
        RenewalModel
            The model :meth:`fit` returns.

        Examples
        --------
        >>> import pandas as pd
        >>> from surpyval.recurrent import ARI, CrowAMSAA
        >>> log = pd.DataFrame({
        ...     "hours": [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60],
        ...     "unit": [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        ...     "c": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        ... })
        >>> model = ARI.fit_from_df(
        ...     log, x_col="hours", i_col="unit", c_col="c",
        ...     baseline=CrowAMSAA, m=1,
        ... )
        >>> model.model.params.round(3)
        array([3.508, 1.3  ])
        """
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        df = _as_pandas(df)
        return super().fit_from_df(
            df,
            x_col,
            i_col=i_col,
            c_col=c_col,
            n_col=n_col,
            tl_col=tl_col,
            tr_col=tr_col,
            **fit_options,
        )

    #: The old name of :meth:`from_params` (removed in v0.30).
    fit_from_parameters = RemovedName("use 'from_params'", "0.30")

    def from_params(
        self,
        baseline_params: ArrayLike,
        rho: float,
        m: int | float = 1,
        baseline: Any = CrowAMSAA,
    ) -> RenewalModel:
        """
        Build an ARI model from given parameters.

        Parameters
        ----------

        baseline_params : list
            Parameters for the baseline intensity model.
        rho : float
            Repair efficiency in ``[0, 1]``.
        m : int or float, optional
            Memory of the ARI model; a positive integer or ``numpy.inf``.
            Default is 1.
        baseline : object, optional
            A recurrent baseline intensity model. Default is ``CrowAMSAA``.

        Returns
        -------

        RenewalModel
            A model built from the supplied parameters, for simulation.

        Examples
        --------
        >>> from surpyval.recurrent import ARI, Duane
        >>> model = ARI.from_params([1.0, 1.5], 0.6, baseline=Duane)
        >>> model.parameter_names
        ['rho', 'alpha', 'b']
        """
        validate_intensity_model(baseline, type(self).__name__)
        validate_ari_baseline(baseline)
        validate_memory(m)
        validate_restoration(rho, "rho", (0, 1))
        return self._make_model(baseline, baseline_params, rho, m)
