from __future__ import annotations

from typing import Any, Callable

import numpy as onp
import numpy.typing as npt
from autograd.extend import defvjp, primitive
from autograd.tracer import getval, isbox
from scipy.optimize import minimize_scalar
from scipy.special import exp1

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric._since_entry import (
    ALIVE,
    AS_IT_WAS,
    counts_of,
    without,
)
from surpyval.univariate.parametric.fitters._one_curve import higher_limit
from surpyval.univariate.parametric.fitters.ordinary_peak import (
    is_ordinary_peak,
)
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.aliases import is_own
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    estimates_only_active,
    warn_local_maximum,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import ignoring_warnings

from ._quantile import broadcast_values
from ._stable import log1mexp, on_support, positive_or_one

#: Below this ``|a x|`` the cumulative hazard ``(b / a)(e^{a x} - 1)`` is
#: ``b x`` times the series of ``expm1(y) / y``, so it and its derivative
#: in the shape are exact through ``a = 0`` (the difference
#: ``-(b/a^2) expm1(a x) + (b x / a) e^{a x}`` cancels there).
_SERIES_FROM = 1e-3
#: :math:`1 / (n + 1)!`, the series of ``expm1(y) / y``.
_E1_SERIES = (1.0, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 720)

#: Below this ``r = a / b`` the mean ``(1 / b) z e^z E1(z)``, ``z = 1 / r``,
#: is the asymptotic series ``sum (-1)^n n! r^n`` (twenty terms: the
#: smallest is below 3e-16 there).
_MEAN_SERIES_BELOW = 0.02
_MEAN_SERIES = tuple(
    (-1.0) ** n * float(onp.prod(onp.arange(1, n + 1))) for n in range(20)
)


@primitive
def _z_exp_e1(z: Boxable) -> Boxable:
    r""":math:`z e^{z} E_1(z)` for :math:`z > 0`, which tends to 1 as
    :math:`z \to \infty`; :math:`E_1` the exponential integral."""
    z = onp.asarray(z, dtype=float)
    with onp.errstate(over="ignore", invalid="ignore"):
        direct = z * onp.exp(z) * exp1(z)
    # e^z overflows from z = 709; there the asymptotic series
    big = z > 600
    if onp.any(big):
        r = 1.0 / onp.where(big, z, 1.0)
        series = onp.zeros_like(r)
        for c in reversed(_MEAN_SERIES):
            series = series * r + c
        direct = onp.where(big, series, direct)
    return direct[()] if direct.ndim == 0 else direct


# d/dz [z e^z E1(z)] = (1 + 1/z) z e^z E1(z) - 1
defvjp(_z_exp_e1, lambda ans, z: lambda g: g * ((1.0 + 1.0 / z) * ans - 1.0))


#: The share that the search for a peak at a share of 1 starts from
_NEXT_TO_1 = 0.999
#: The shape times the first age at which the hazard is taken to be gone by
#: then, and the likelihood to be level (``_from_a_hazard_soon_gone``).
_GONE = -5.0
#: How much higher, in nats, a peak has to be than where the first search went:
#: on its way to a limit, where the likelihood is level, a search that goes
#: farther gains up to a millionth.
_HIGHER = 1e-5


class Gompertz_(OptimisedFitMixin, ParametricFitter):
    r"""
    The Gompertz distribution: a hazard that grows (or shrinks)
    exponentially with age, :math:`h(x) = b e^{a x}`. It is the classic
    model of human and animal adult mortality, and of wear-out where the
    risk compounds at a constant rate.

    The parameters are those of R's ``flexsurv`` (``gompertz``) and
    ``eha``: the ``shape`` :math:`a`, any real number, and the ``rate``
    :math:`b`, positive. On the support :math:`(0, \infty)`,

    .. math::
        R(x) = \exp\left\{-\frac{b}{a}\left(e^{a x} - 1\right)\right\},

    with :math:`R(x) = e^{-b x}` at ``shape = 0``: the exponential.

    **A negative shape is allowed, and means a plateau.** With
    :math:`a < 0` the hazard falls towards 0 and the cumulative hazard
    levels off at :math:`-b/a`, so a fraction :math:`e^{b/a}` of units
    never fails: the survival function has a floor, as in a cure model.
    Then ``mean`` is infinite, ``qf`` is infinite above the fraction that
    fails, and ``random`` draws ``inf`` for a unit that never fails.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import Gompertz
    >>> model = Gompertz.from_params([0.1, 0.01])
    >>> model.sf([10, 20, 40]).round(4)
    array([0.8421, 0.5279, 0.0047])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        shape : numpy array or scalar
            shape parameter (the hazard's growth rate) for the Gompertz
            distribution
        rate : numpy array or scalar
            rate parameter (the hazard at time 0) for the Gompertz
            distribution
        """

    # How the parameters move with the time (rescale_time): both are rates
    # (per unit of time).
    _time_roles = ("rate", "rate")

    #: Whether a fit to right-truncated data looks for the higher of two
    #: peaks (#2385). One that a regression starts from does not
    #: (``baseline_start``): with covariates the other can be the higher.
    #: Nor does it use the ages' unit (``search_floor``).
    _looks_for_both = True

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=2,
            bounds=((None, None), (0, None)),
            support=(0, np.inf),
            parameter_names=["shape", "rate"],
            param_map={"shape": 0, "rate": 1},
            plot_x_scale="linear",
        )
        # No linearising probability plot without the answer: the
        # straight-line axis ln(1 - (a/b) ln(1 - F)) needs a / b.
        # ``plot()`` draws on the fitted parameters.
        self.supports_mpp = False

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if offset:
            return self._offset_seed(data)
        # The probability plot: log H(x) = log(b / a) + log(e^{a x} - 1)
        # is not linear, so seed from the exponential (a = 0) of the data
        # and a growth rate of one over the mean time.
        x = onp.asarray(data.x, dtype=float)
        n = onp.asarray(data.n, dtype=float)
        c = onp.asarray(data.c)
        events = float(n[c == 0].sum()) or 1.0
        total = float(onp.sum(onp.where(onp.isfinite(x), x, 0.0) * n))
        rate = events / total if total > 0 else 1.0
        scale = total / float(n.sum()) if total > 0 else 1.0
        return onp.array([1.0 / scale, rate / 2.0])

    @staticmethod
    def _has_limit_at_0(data: SurpyvalData) -> bool:
        """Whether the likelihood has a finite limit as the rate falls to 0:
        every unit that failed is in a window that ends. (A failure in one
        that does not has no chance there.)"""
        ends = onp.isfinite(data.tr)
        return bool(onp.any(ends) and onp.all(ends | (data.c == 1)))

    def _alternative_base_starts(
        self, data: SurpyvalData, offset: bool
    ) -> list[npt.NDArray]:
        r"""The exponential member (``shape = 0``), fitted to the data, as a
        second start on right-truncated data.

        Where every failure is in a window that ends, the likelihood has a
        finite limit as the rate falls to 0: the density inside a window
        tends to one of :math:`e^{a x}`, and a search from a growing hazard
        can cross to that edge and stop. With the best :math:`a` negative,
        and every window ending, the limit is an exponential of rate
        :math:`|a|` in the windows, which is a member too: there is a
        maximum, and from that member the search only rises above the limit.
        Of 200 random samples 20 were said to have none, and two stopped at
        a lower peak near the edge. With the best :math:`a` positive no
        exponential fits the data best, and there is no such start.

        Where only some of the windows end there is no such limit, but there
        can still be two peaks, the higher with a hazard that falls: of 200
        random samples with a few such windows the search from a growing
        hazard stopped at the lower in two, and this start finds the higher
        in one of them, by 0.44."""
        if offset or not onp.isfinite(data.tr).any():
            return []
        from surpyval.univariate.parametric import Exponential

        try:
            with ignoring_warnings(), onp.errstate(all="ignore"):
                fit = Exponential._fit_from_surpyval_data(data, how="MLE")
        except (ValueError, ArithmeticError):
            return []
        if fit.maximum not in PASSED_CHECKS:
            return []
        return [onp.array([0.0, float(fit.params[0])])]

    def _starts_without_a_share(
        self, surv_data: SurpyvalData
    ) -> list[npt.NDArray]:
        """The peaks of the likelihood at its best rate, over 60 shapes, the
        three highest: a steep falling hazard leaves a share that never fails,
        as a limited share does, and there can be a peak there and another at
        a rising one."""
        ages = onp.asarray(surv_data.x, dtype=float)
        last = float(onp.max(ages[onp.isfinite(ages)]))
        falling = -onp.geomspace(0.25, 100.0, 30)[::-1]
        shapes = onp.append(falling, onp.geomspace(0.25, 100.0, 30)) / last

        def at(shape: float) -> tuple[float, float]:
            # (the cumulative hazard at the last age is that of ``u``)
            unit = shape / onp.expm1(shape * last)
            found = minimize_scalar(
                lambda u: float(
                    self._neg_ll_func(
                        surv_data, shape, unit * onp.exp(u), 0.0, 0.0, 1.0
                    )
                ),
                bounds=(-7.0, 7.0),
                method="bounded",
                options={"xatol": 1e-3},
            )
            return float(found.fun), float(unit * onp.exp(found.x))

        with ignoring_warnings(), onp.errstate(all="ignore"):
            values, rates = onp.array([at(shape) for shape in shapes]).T
        inner = values[1:-1]
        peaks = 1 + onp.flatnonzero(
            (inner < values[:-2]) & (inner < values[2:])
        )
        best = peaks[onp.argsort(values[peaks])][:3]
        return [onp.array([shapes[i], rates[i]]) for i in best]

    def _lfp_whole_start(self, surv_data: SurpyvalData) -> npt.NDArray | None:
        """The highest of :meth:`_starts_without_a_share`, with a share next
        to 1: the fit without one can crawl for seconds, towards a law."""
        if onp.any(onp.asarray(surv_data.c) == 0):
            return None
        starts = self._starts_without_a_share(surv_data)
        return onp.append(starts[0], _NEXT_TO_1) if starts else None

    def _from_each_start(
        self,
        model: Any,
        results: dict,
        starts: list,
        from_start: Callable[[Any], tuple[dict, dict]],
    ) -> dict:
        """The best of ``results`` and of the searches from ``starts``. The
        one from a share next to 1 is left out where it has nothing to find
        (:meth:`_leads_back`), and what it finds where that is no more likely
        than the limit as the rate falls to 0: it is on its way there, and
        next to the limit nothing would show that ``results`` are below it."""
        data = model.surv_data
        for start in starts:
            next_to_1 = onp.size(start) == 3 and start[-1] == _NEXT_TO_1
            if next_to_1 and self._leads_back(data, start, results):
                continue
            found = from_start(start)
            if (
                next_to_1
                and results.get("_verified")
                and not results.get("_runaway")
                and self._has_limit_at_0(data)
                and self._at_no_rate(data, found[0])[0]
                <= found[0]["_neg_ll"]
                + 1e-9 * max(1.0, abs(found[0]["_neg_ll"]))
            ):
                continue
            results = self._better_fit(model, results, *found)
        return results

    def _leads_back(
        self, surv_data: SurpyvalData, start: Any, results: dict
    ) -> bool:
        """Of the start with a share next to 1 (:meth:`_lfp_whole_start`),
        which is for a peak there: whether there is none, as the likelihood
        rises when the share comes down from 1, and ``results`` are at an
        ordinary peak, or at the end where the share is 0. The search from it
        went for 23 seconds to where they are."""
        if onp.size(start) != 3 or onp.ravel(start)[-1] != _NEXT_TO_1:
            return False
        if results.get("_runaway") or not results.get("_verified"):
            return False
        with onp.errstate(all="ignore"):
            whole, less = (
                float(self._neg_ll_func(surv_data, *start[:2], 0.0, 0.0, p))
                for p in (1.0, _NEXT_TO_1)
            )
        params, share = results["params"], float(results["lfp_p"])
        return less < whole and (
            share < 1e-6
            or is_ordinary_peak(self, surv_data, params, 0.0, share, 1.0)
        )

    def _at_no_rate(
        self, surv_data: SurpyvalData, results: dict
    ) -> tuple[float, float]:
        """The least negative log-likelihood next to a rate of 0 with the
        share (and the zeros) of ``results``, and the shape there."""
        extra = (0.0, results.get("f0", 0.0), results.get("lfp_p", 1.0))
        # The shapes, and a rate of nothing, in units of the last window
        far = float(onp.max(surv_data.tr[onp.isfinite(surv_data.tr)]))
        rate = 1e-9 / far

        def next_to_it(shape: float) -> float:
            value = float(
                self._neg_ll_func(
                    surv_data, shape, rate, *extra, hr=results.get("hr", 1.0)
                )
            )
            return value if onp.isfinite(value) else onp.inf

        with ignoring_warnings(), onp.errstate(all="ignore"):
            shapes = onp.linspace(-40.0, 40.0, 81) / far
            values = [next_to_it(shape) for shape in shapes]
            k = int(onp.argmin(values))
            if not onp.isfinite(values[k]):
                return onp.inf, onp.nan
            best = minimize_scalar(
                next_to_it,
                bounds=(shapes[max(k - 1, 0)], shapes[min(k + 1, 80)]),
                method="bounded",
                options={"xatol": 1e-9 / far},
            )
        return min(
            (float(best.fun), float(best.x)),
            (float(values[k]), float(shapes[k])),
        )

    def _window_limit_above(
        self, surv_data: SurpyvalData, results: dict
    ) -> Any:
        """The best of the laws that a Gompertz tends to in windows
        (``windowed_gompertz.limit_to_beat``), where a plain fit to truncated
        data is below it, and whether there is proven to be no maximum;
        ``None`` where it is not."""
        plain = (
            (results.get("gamma") or 0.0) == 0.0
            and (results.get("f0") or 0.0) == 0.0
            and results.get("lfp_p", 1.0) == 1.0
            and results.get("hr", 1.0) == 1.0
        )
        if not plain or estimates_only_active() or not is_own(self):
            return None
        # (imported here: the fitters import the distributions' package)
        from surpyval.univariate.parametric.fitters.windowed_gompertz import (
            gompertz_has_maximum,
            limit_to_beat,
        )

        limit = limit_to_beat(self, surv_data)
        value = -float(results.get("_neg_ll", onp.nan))
        if limit is None or not onp.isfinite(value):
            return None
        level = 1e-6 * max(1.0, abs(limit.log_likelihood))
        if not limit.log_likelihood > value + level:
            return None
        return limit, gompertz_has_maximum(surv_data)[0] is False

    def _warn_of_a_window_limit(
        self, results: dict, limit: Any, none: bool
    ) -> bool:
        """Say that a fit is below ``limit``, and with ``none`` that there is
        no maximum (:meth:`_window_limit_above`)."""
        value = -float(results["_neg_ll"])
        # (what the sums round by is counted in the limit's favour)
        top = limit.log_likelihood
        top = 0.0 if abs(top) < 1e-9 else top
        known = "the likelihood has no maximum on this data: it"
        warn_local_maximum(
            f"{known if none else 'the likelihood'} is higher towards "
            f"{limit.what} (log-likelihood {top:.7g} against "
            f"{value:.7g} here), which no {self.name} reaches",
            "The standard errors and the bounds describe the likelihood "
            "around the reported parameters only",
            limit.advice,
        )
        return True

    def _searched_again(
        self,
        model: Any,
        results: dict,
        fixed: "dict | None",
        from_start: Any,
    ) -> dict:
        """As every family's, and on right-truncated data from a falling
        hazard too, a shape of minus one over the mean age.

        The likelihood of such data can have two peaks, one with a shape near
        0 and one with a clearly negative shape, either the higher (#2385),
        and the other starts can all lead to the one near 0. Only an ordinary
        peak found so is taken, never a search that ran off."""
        results = super()._searched_again(model, results, fixed, from_start)
        data = model.surv_data
        if (
            not self._looks_for_both
            or model.method != "MLE"
            or model.offset
            or results.get("_proven", False)
        ):
            return results
        if not self._has_limit_at_0(data):
            # (with a share that never fails the family has that law itself,
            # and with one of zeros the search has a start for each)
            plain = not (model.lfp or model.zi)
            if plain and onp.isneginf(data.tl).all():
                results = self._from_a_hazard_soon_gone(
                    model, results, fixed, from_start
                )
            return results
        with ignoring_warnings(), onp.errstate(all="ignore"):
            start = onp.array(
                self._initial_guess(
                    data, False, model.zi, model.lfp, "Nelson-Aalen"
                ),
                dtype=float,
            )
            start[1] = start[0]
            start[0] = -start[0]
            return self._from_starts(model, results, fixed, from_start, start)

    def _from_starts(
        self,
        model: Any,
        results: dict,
        fixed: "dict | None",
        from_start: Any,
        *starts: npt.NDArray,
    ) -> dict:
        """The best of ``results`` and of the ordinary peaks found from
        ``starts``."""
        off = ("_runaway", "_falling_to_0", "_placed")
        for start in self._with_fixed(list(starts), model, fixed):
            found, how = from_start(start)
            if found.get("_verified", False) and not any(
                found.get(name) for name in off
            ):
                results = self._better_fit(model, results, found, how)
        return results

    def _from_a_hazard_soon_gone(
        self,
        model: Any,
        results: dict,
        fixed: "dict | None",
        from_start: Any,
    ) -> dict:
        """``results``, or, of a search that ran off or that ended with the
        hazard gone before the first age, the higher peak found from hazards
        that are all but gone at an early one.

        Where some units are never seen to fail the search can run to a share
        that fails at once and others that never do, where the likelihood is
        level, and there can be a higher peak, with a hazard that falls over
        the first few ages. (Of 150 units inspected once, at ages of 0.2 to
        250, it has a shape of -11, and the search, in units of 1 over the
        greatest age, had gone to -11,000.)"""
        data = model.surv_data
        ages = onp.asarray(data.x, dtype=float).ravel()
        ages = ages[onp.isfinite(ages) & (ages > 0)]
        if not ages.size:
            return results
        gone = float(results["params"][0]) * float(ages.min()) < _GONE
        if not (results.get("_runaway") or gone):
            return results
        n = onp.asarray(data.n, dtype=float)
        alive = float(n[data.c == 1].sum() / n.sum())
        if not 0.0 < alive < 1.0:
            return results
        info = model.fitting_info
        try:
            with ignoring_warnings(), onp.errstate(all="ignore"):
                starts = [
                    onp.array([-1.0, -onp.log(alive)]) / early
                    for early in onp.quantile(ages, [0.0, 0.1, 0.5])
                ]
                found = self._from_starts(
                    model, results, fixed, from_start, *starts
                )
        except (TypeError, ValueError, ArithmeticError):
            # (a second search that fails does not take the first with it)
            found = results
        if float(found["_neg_ll"]) < float(results["_neg_ll"]) - _HIGHER:
            return found
        # (a lower peak is not taken for a limit, nor a place farther out on
        # the way to it for a peak)
        model.fitting_info = info
        return results

    @staticmethod
    def _better_fit(
        model: Any, results: dict, alt: dict, alt_info: dict
    ) -> dict:
        """As every family's, but that an ordinary peak is kept over a search
        whose rate fell to 0, though that is higher, whichever of the two came
        first: the search ran to the limit, and a fit below that is told so
        (``_warn_if_below_the_limit_at_0``; not with an offset, of which it
        says nothing)."""
        off = ("_runaway", "_falling_to_0", "_placed")

        def at_a_peak(found: dict) -> bool:
            return found.get("_verified", False) and not any(
                found.get(name) for name in off
            )

        data = getattr(model, "surv_data", None)
        if (
            data is not None
            and not model.offset
            and Gompertz_._has_limit_at_0(data)
        ):
            if at_a_peak(results) and alt.get("_falling_to_0"):
                return results
            if at_a_peak(alt) and results.get("_falling_to_0"):
                model.fitting_info = alt_info
                return alt
        return OptimisedFitMixin._better_fit(model, results, alt, alt_info)

    def _warn_if_below_a_limit(
        self, surv_data: SurpyvalData, results: dict
    ) -> bool:
        """One warning: of the best law that the family tends to in the
        windows, where there is proven to be no maximum or no other limit is
        as high; of the limit as the rate falls to 0 in words of its own,
        where that is it; and where neither speaks, of members with ever
        steeper hazards that were met."""
        found = self._window_limit_above(surv_data, results)
        if found is not None and found[1]:
            return self._warn_of_a_window_limit(results, *found)
        above = -onp.inf if found is None else found[0].log_likelihood
        if self._warn_if_below_the_limit_at_0(surv_data, results, above):
            return True
        if found is not None:
            return self._warn_of_a_window_limit(results, *found)
        return self._warn_of_steeper(surv_data, results)

    def _warn_if_below_the_limit_at_0(
        self,
        surv_data: SurpyvalData,
        results: dict,
        above: float = -onp.inf,
    ) -> bool:
        """Warn when the fit is a local maximum, and members next to the
        limit as the rate falls to 0 (``_alternative_base_starts``) are more
        likely: one in 1,500 of the fits to random right-truncated samples.
        The estimates stay as they are. Not where a limit ``above`` is
        higher still: this one is looked for at shapes up to 40 over the last
        window only."""
        params = onp.asarray(results.get("params", []), dtype=float)
        neg_ll = results.get("_neg_ll", onp.nan)
        if (
            # (a bootstrap's refit does not use what the check changes)
            estimates_only_active()
            or not self._has_limit_at_0(surv_data)
            or not onp.isfinite(neg_ll)
            or not onp.all(onp.isfinite(params))
            or (results.get("gamma") or 0.0) != 0.0
        ):
            return False
        limit, shape = self._at_no_rate(surv_data, results)
        if not limit < neg_ll - 1e-9 * max(1.0, abs(neg_ll)):
            return False
        if above > -limit + 1e-6 * max(1.0, abs(above)):
            return False
        warn_local_maximum(
            "the Gompertz likelihood is higher in its limit as the rate "
            "falls to 0"
            + self._limit_at_0(["rate"])
            + f" (shape = {shape:.4g}; log-likelihood {-limit:.10g} against "
            f"{-neg_ll:.10g}), a limit that no Gompertz reaches",
            "The reported parameters are of a lower peak, and so are their "
            "standard errors and bounds",
            "the units say little of the level of the hazard, as each was "
            "seen because it failed in time: add units that were not "
            "truncated, which show it",
        )
        return True

    def _warn_of_steeper(self, surv_data: SurpyvalData, results: dict) -> bool:
        """Warn when the likelihood is higher than at the fit all the way to
        a shape without end, where no member is the best: a share of the units
        that failed at once and others that never do, say."""
        neg_ll = float(results.get("_neg_ll", onp.nan))
        plain = (
            (results.get("gamma") or 0.0) == 0.0
            and results.get("f0", 0.0) == 0.0
            and results.get("lfp_p", 1.0) == 1.0
            and results.get("hr", 1.0) == 1.0
        )
        if estimates_only_active() or not plain or not onp.isfinite(neg_ll):
            return False
        with ignoring_warnings(), onp.errstate(all="ignore"):
            limit = higher_limit(self, surv_data, -neg_ll)
        if limit is None or limit.side == 0:
            return False
        way = "grows" if limit.side > 0 else "falls to -inf"
        warn_local_maximum(
            f"the Gompertz likelihood is higher in its limit as the shape "
            f"{way}, which no Gompertz reaches (log-likelihood "
            f"{limit.log_likelihood:.7g} from a shape of {limit.slope:.4g} "
            f"on, against {-neg_ll:.7g})",
            "The reported parameters are of a lower peak, and so are their "
            "standard errors and bounds",
            "compare another family, such as surpyval.Weibull, and add "
            "failures at known ages, which tell how steep the hazard is",
        )
        return True

    def _starts_by_data(self, surv_data: SurpyvalData) -> list[npt.NDArray]:
        """Shapes that change the hazard by a little or a lot over the mean
        age, each with rates by which a tenth to nine tenths of the units
        have failed by it."""
        x = onp.asarray(surv_data.x, dtype=float)
        ages = onp.abs(x[onp.isfinite(x)])
        age = float(ages.mean()) or 1.0
        return [
            onp.array([k / age, -onp.log1p(-share) * k / age / onp.expm1(k)])
            for k in (-20.0, -5.0, -2.0, -0.5, 0.5, 2.0, 5.0, 20.0)
            for share in (0.1, 0.3, 0.5, 0.7, 0.9)
        ]

    def _limit_at_0(self, falling: list[str]) -> str:
        if falling != ["rate"]:
            return super()._limit_at_0(falling)
        return (
            ", where the density inside each unit's window is proportional "
            "to exp(shape x)"
        )

    @staticmethod
    def _Hf(x: Boxable, shape: Boxable, rate: Boxable) -> Boxable:
        r""":math:`H = (b/a)(e^{a x} - 1)`, as :math:`b x (1 + y/2 + y^2/6
        + \cdots)` for :math:`|y| = |a x| < 10^{-3}`; at :math:`x = \infty`
        its limit, :math:`\infty`, or :math:`-b/a` for a negative shape."""
        at_inf = onp.isposinf(onp.asarray(getval(x), dtype=float))
        if onp.any(at_inf):
            finite = Gompertz_._Hf(np.where(at_inf, 1.0, x), shape, rate)
            negative = shape < 0
            plateau = -rate / np.where(negative, shape, -1.0)
            limit = np.where(negative, plateau, np.inf)
            return np.where(at_inf, limit, finite)
        y = shape * x
        small = np.abs(y) < _SERIES_FROM
        series: Any = _E1_SERIES[-1]
        if np.all(small):
            for c in reversed(_E1_SERIES[:-1]):
                series = series * y + c
            return rate * x * series
        ys = np.where(small, y, 0.0)
        for c in reversed(_E1_SERIES[:-1]):
            series = series * ys + c
        a_l = np.where(small, 1.0, shape + np.zeros_like(y))
        x_l = np.where(small, 0.0, x + np.zeros_like(y))
        with onp.errstate(over="ignore"):
            direct = rate / a_l * np.expm1(a_l * x_l)
        over = onp.isposinf(onp.asarray(getval(direct), dtype=float))
        if onp.any(over):
            # H is inf there; its gradient, inf - inf, would be nan and
            # leak through every mask downstream, so the inf is put in
            # with a zero gradient and H formed at x = 0 beneath it.
            x_l = np.where(over, 0.0, x_l)
            direct = np.where(over, np.inf, rate / a_l * np.expm1(a_l * x_l))
        return np.where(small, rate * x * series, direct)

    def _log_likelihood(
        self, data: SurpyvalData, *params: Any, hr: float = 1.0
    ) -> Any:
        """The log-likelihood (``ParametricFitter._log_likelihood``), with
        the units that entered late read from their entry on
        (:meth:`_since_entry`). A row and its window each have a term
        ``-n H(entry)``, and their difference loses what is smaller than its
        last place: at a steep shape all of it (at 5e17 two neighbouring
        doubles are 64 apart, #2361), and digits where a falling hazard has
        flattened out. With a limited share a unit is alive at its entry with
        at least the share that never fails, and nothing is lost."""
        shape, rate, gamma, f0, p = params
        late = data.t[:, 0] - getval(gamma) > 0
        if getval(f0) != 0:
            # (the zeros are still ahead of a unit that entered before 0)
            late = late & (data.t[:, 0] > 0)
        if isbox(p) or p != 1 or not onp.any(late):
            return super()._log_likelihood(data, *params, hr=hr)
        ll = self._since_entry(data, late, shape, rate * hr, gamma)
        if onp.all(late):
            return ll
        ways = onp.where(late[data.truncated_mask], ALIVE, AS_IT_WAS)
        rest: Any = without(data, ways)
        return ll + super()._log_likelihood(rest, *params, hr=hr)

    def _since_entry(
        self,
        data: SurpyvalData,
        late: npt.NDArray,
        shape: Any,
        rate: Any,
        gamma: Any,
    ) -> Any:
        r"""The log-likelihood of the rows ``late``, which entered at ages
        :math:`l > 0`. A unit alive at :math:`l` has a Gompertz life from
        there on, of the same shape and the rate :math:`b e^{a l}`, as
        :math:`H(x) - H(l) = b e^{a l} (e^{a (x - l)} - 1) / a`. (A mass of
        zeros is behind it.)"""
        x, c = data.x[late], data.c[late]
        n = counts_of(data)[late]
        entry, closes = data.t[late].T
        low, high = (x, x) if x.ndim == 1 else x.T
        exact, ends = c == 0, onp.isfinite(closes)
        running = (c == 1) & ~ends
        # A unit found failed did so since its entry; one in a range lived to
        # where that opens, and has a Gompertz life from there on again. (One
        # still running in a window that ends is to fail by that end)
        opens = onp.where(c > 0, onp.maximum(low, entry), entry)
        high = onp.where(c == 1, closes, high)
        ranges = ~exact & ~running
        later = ranges & (opens > entry)

        def of(rows: npt.NDArray, ages: Any, since: Any = entry) -> tuple:
            log_rate = np.log(rate) + shape * (since[rows] - gamma)
            # (beyond e^700 the log-likelihood is some -1e304, not nan)
            own = np.exp(np.minimum(log_rate, 700.0))
            return (ages - since)[rows], shape, own

        ll: Any = 0.0
        for rows, term in (
            (exact, lambda: self.log_df(*of(exact, low))),
            (running, lambda: self.log_sf(*of(running, low))),
            (later, lambda: self.log_sf(*of(later, opens))),
            (ranges, lambda: self.log_ff(*of(ranges, high, opens))),
            (ends, lambda: -self.log_ff(*of(ends, closes))),
        ):
            if onp.any(rows):
                ll = ll + np.sum(n[rows] * term())
        return ll

    def Hf(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the Gompertz distribution:

        .. math::
            H(x) = \frac{b}{a}\left(e^{a x} - 1\right)

        (:math:`b x` at :math:`a = 0`).

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        shape : numpy array or scalar
            shape parameter (the hazard's growth rate) for the Gompertz
            distribution
        rate : numpy array or scalar
            rate parameter (the hazard at time 0) for the Gompertz
            distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gompertz
        >>> x = np.array([1, 5, 10, 20])
        >>> Gompertz.Hf(x, 0.1, 0.01)
        array([0.01051709, 0.06487213, 0.17182818, 0.63890561])
        """
        x_pos = positive_or_one(x)
        return on_support(x, self._Hf(x_pos, shape, rate), 0.0)

    def hf(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Gompertz distribution:

        .. math::
            h(x) = b e^{a x}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        shape : numpy array or scalar
            shape parameter (the hazard's growth rate) for the Gompertz
            distribution
        rate : numpy array or scalar
            rate parameter (the hazard at time 0) for the Gompertz
            distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gompertz
        >>> x = np.array([1, 5, 10, 20])
        >>> Gompertz.hf(x, 0.1, 0.01)
        array([0.01105171, 0.01648721, 0.02718282, 0.07389056])
        """
        with onp.errstate(over="ignore"):
            return rate * np.exp(shape * x)

    def _ceiling_above_fit(
        self, surv_data: SurpyvalData, params: npt.NDArray, memo: dict | None
    ) -> float | None:
        """How far below the maximum the fit ``params`` is at most, on any
        rows without windows that end, where a ceiling over the shape shows
        it to be within ``PROVEN_WITHIN`` of it for little work
        (``fitters.gompertz_proof``). Another peak that is higher, if the
        ceiling meets it, is left in ``memo`` for the fit to go on from."""
        from surpyval.univariate.parametric.fitters.gompertz_proof import (
            AT_A_FIT,
            gap,
        )

        return gap(surv_data, params, AT_A_FIT, memo)

    def _ceiling_with_held(
        self, surv_data: SurpyvalData, params: npt.NDArray, held: list[int]
    ) -> float | None:
        """The same with the rate held (``fitters.gompertz_proof``)."""
        from surpyval.univariate.parametric.fitters.gompertz_proof import (
            AT_A_FIT,
            gap,
        )

        if held != [1]:
            return None
        return gap(surv_data, params, AT_A_FIT, rate_held=True)

    def sf(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        r"""

        Survival (or reliability) function for the Gompertz distribution:

        .. math::
            R(x) = \exp\left\{-\frac{b}{a}\left(e^{a x} - 1\right)\right\}

        which levels off at :math:`e^{b/a}` for a negative shape.

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        shape : numpy array or scalar
            shape parameter (the hazard's growth rate) for the Gompertz
            distribution
        rate : numpy array or scalar
            rate parameter (the hazard at time 0) for the Gompertz
            distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gompertz
        >>> x = np.array([1, 5, 10, 20])
        >>> Gompertz.sf(x, 0.1, 0.01)
        array([0.98953802, 0.93718709, 0.84213437, 0.52786622])
        """
        return np.exp(-self.Hf(x, shape, rate))

    def ff(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the Gompertz
        distribution, :math:`F(x) = 1 - e^{-H(x)}`, from ``expm1`` so that
        it keeps its digits where it is small.

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        shape : numpy array or scalar
            shape parameter (the hazard's growth rate) for the Gompertz
            distribution
        rate : numpy array or scalar
            rate parameter (the hazard at time 0) for the Gompertz
            distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gompertz
        >>> x = np.array([1, 5, 10, 20])
        >>> Gompertz.ff(x, 0.1, 0.01)
        array([0.01046198, 0.06281291, 0.15786563, 0.47213378])
        """
        return -np.expm1(-self.Hf(x, shape, rate))

    def df(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        r"""

        Density function for the Gompertz distribution:

        .. math::
            f(x) = b e^{a x} \exp\left\{-\frac{b}{a}\left(e^{a x} - 1
            \right)\right\}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        shape : numpy array or scalar
            shape parameter (the hazard's growth rate) for the Gompertz
            distribution
        rate : numpy array or scalar
            rate parameter (the hazard at time 0) for the Gompertz
            distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gompertz
        >>> x = np.array([1, 5, 10, 20])
        >>> Gompertz.df(x, 0.1, 0.01)
        array([0.01093609, 0.01545172, 0.02289167, 0.03900567])
        """
        return np.exp(self.log_df(x, shape, rate))

    def log_df(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        # ln b + a x - H. Far out, where H is infinite, -inf (not the
        # inf - inf of the formula); at x = inf, -inf for any shape.
        x_pos = positive_or_one(x)
        at_inf = onp.isposinf(onp.asarray(getval(x_pos), dtype=float))
        if onp.any(at_inf):
            x_pos = np.where(at_inf, 1.0, x_pos)
        H = self._Hf(x_pos, shape, rate)
        gone = onp.isposinf(onp.asarray(getval(H), dtype=float)) | at_inf
        if onp.any(gone):
            x_in = np.where(gone, 1.0, x_pos)
            H_in = np.where(gone, 0.0, H)
            inside = np.where(
                gone, -np.inf, np.log(rate) + shape * x_in - H_in
            )
        else:
            inside = np.log(rate) + shape * x_pos - H
        return on_support(x, inside, lambda: np.log(rate))

    def log_sf(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        return -self.Hf(x, shape, rate)

    def log_ff(self, x: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        x_pos = positive_or_one(x)
        H = self._Hf(x_pos, shape, rate)
        inside, _ = log1mexp(H, np.log(H))
        return on_support(x, inside, -np.inf)

    def _time_at_H(self, H: npt.NDArray, shape: Any, rate: Any) -> Any:
        r"""The time at which the cumulative hazard is ``H``:
        :math:`\ln(1 + a H / b) / a`, as :math:`(H/b) \ln(1+y)/y` with
        :math:`y = a H / b`; infinite past the plateau :math:`-b/a` of a
        negative shape."""
        y = shape * H / rate
        with onp.errstate(divide="ignore", invalid="ignore"):
            ratio = onp.where(
                onp.abs(y) < 1e-8,
                1.0 - y / 2.0 + y * y / 3.0,
                onp.log1p(y) / onp.where(y == 0, 1.0, y),
            )
            t = H / rate * ratio
        # at H = inf (u = 1, s = 0) the ratio is inf / inf or 0 * inf
        return onp.where((y <= -1.0) | onp.isposinf(H), onp.inf, t)

    def qf(self, u: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        r"""

        Quantile function for the Gompertz distribution:

        .. math::
            q(u) = \frac{1}{a} \ln\left(1 - \frac{a}{b}\ln(1 - u)\right)

        infinite for :math:`u \geq 1 - e^{b/a}` when :math:`a < 0` (past
        the fraction that ever fails).

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        shape : numpy array or scalar
            shape parameter (the hazard's growth rate) for the Gompertz
            distribution
        rate : numpy array or scalar
            rate parameter (the hazard at time 0) for the Gompertz
            distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Gompertz distribution at each value u

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gompertz
        >>> u = np.array([.1, .5, .9])
        >>> Gompertz.qf(u, 0.1, 0.01)
        array([ 7.19596862, 20.70838618, 31.79130373])
        """
        u, a, b = broadcast_values(u, shape, rate)
        H = -onp.log1p(-u)
        return self._time_at_H(H, a, b)

    def isf(self, s: Numeric, shape: Boxable, rate: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``, :math:`\ln(1 - (a/b) \ln s) / a`.

        Examples
        --------
        >>> from surpyval import Gompertz
        >>> Gompertz.isf([0.5, 1e-300], 0.1, 0.01)
        array([20.70838618, 88.40544767])
        """
        s, a, b = broadcast_values(s, shape, rate)
        with onp.errstate(divide="ignore"):
            H = -onp.log(s)
        return self._time_at_H(H, a, b)

    def mean(self, shape: Boxable, rate: Boxable) -> Boxable:
        r"""

        The mean of the Gompertz distribution:

        .. math::
            E = \frac{1}{a} e^{b/a} E_1\!\left(\frac{b}{a}\right)

        for :math:`a > 0`, with :math:`E_1` the exponential integral;
        :math:`1/b` at :math:`a = 0`, and infinite for :math:`a < 0`, when
        a fraction never fails.

        Examples
        --------
        >>> from surpyval import Gompertz
        >>> round(float(Gompertz.mean(0.1, 0.01)), 6)
        20.146425
        """
        if getval(shape) < 0:
            return np.inf
        r = shape / rate
        if getval(r) < _MEAN_SERIES_BELOW:
            series: Any = _MEAN_SERIES[-1]
            for c in reversed(_MEAN_SERIES[:-1]):
                series = series * r + c
            return series / rate
        return _z_exp_e1(1.0 / r) / rate

    def moment(self, m: int, shape: Boxable, rate: Boxable) -> Boxable:
        r"""
        The ``m``-th raw moment :math:`E[X^m] = m \int_0^\infty x^{m-1}
        R(x)\,dx`, by quadrature; infinite for a negative shape (a
        fraction never fails).

        Examples
        --------
        >>> from surpyval import Gompertz
        >>> round(float(Gompertz.moment(2, 0.1, 0.01)), 4)
        488.9605
        """
        from scipy.integrate import quad

        a, b = float(getval(shape)), float(getval(rate))
        if a < 0:
            return np.inf
        if m == 0:
            return 1.0
        if a == 0:
            # the exponential's m! / b^m
            from .exponential import Exponential

            return float(Exponential.moment(m, b))
        # on a log axis around the median, where the integrand is smooth
        med = float(self.qf(0.5, a, b))

        def integrand(y: float) -> float:
            # m t^m R(t) on the log axis, in logs: t^m overflows where
            # R(t) has long underflowed
            log_t = onp.log(med) + y
            with onp.errstate(over="ignore"):
                H = float(self._Hf(onp.exp(log_t), a, b))
            return float(onp.exp(onp.log(m) + m * log_t - H))

        lo = quad(integrand, -onp.inf, 0.0, epsabs=0, epsrel=1e-13)[0]
        hi = quad(integrand, 0.0, onp.inf, epsabs=0, epsrel=1e-13)[0]
        return lo + hi

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        # ln(1 - (a/b) ln(1 - F)) is a times x: a straight line through
        # the origin of slope a, on the fitted a / b
        a, b = (float(getval(p)) for p in params[-2:])
        y = onp.asarray(y, dtype=float)
        out = onp.full_like(y, onp.nan)
        inside = (y > 0) & (y < 1)
        H = -onp.log1p(-y[inside])
        out[inside] = self._time_at_H(H, a, b)
        return out

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        a, b = (float(getval(p)) for p in params[-2:])
        return -onp.expm1(-onp.asarray(self._Hf(onp.asarray(y), a, b)))


Gompertz: Gompertz_ = Gompertz_("Gompertz")
