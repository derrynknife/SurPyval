"""The likelihood-ratio bound on a function at a one-sided level of one
half (``alpha_ci=0.5``).

The critical value there is 0, so the likelihood region is the fit itself
and the bound on a function is the function at the fit (#1998), as a
parameter's bound is its estimate (#1698). The shared search is not asked:
it moves in the box of the parameters' own intervals, each a single point
at this level, and a search with every variable held returns no answer.

A fit that is not the maximum (a simpler model the family tends to fits
better, ``_lr_reference_deviance`` above 0) is outside the region, here and
at every level whose critical value is below that deviance. The search took
the value at the fit in all the same, so that an end, or both, could be that
value with no warning. The bound is searched for from a member inside the
region there, where the family knows one (``_lr_inside``). Where it does
not, the value at the fit is left out (``_past_the_fit``): an end is what
the searches found elsewhere in the region, or the simpler model's own
(``_lr_widen``), or ``nan``. A warning says so.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from surpyval._likelihood_ratio.check import (
    found_so_far,
    note,
    reports,
    side_text,
    warn_unsettled,
)
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval._likelihood_ratio.precision import is_far
from surpyval._likelihood_ratio.search import (
    LimitFit,
    critical_value,
    signed_side,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._lr_edge_start import EdgeStartSearch
from ._lr_outline import RegionOutline, RegionValleys

#: The mark, among what a call's sides found (``note``), that its warning of
#: a second range was given.
_SECOND_RANGE = "second range"

#: The sides of a bound, in the order of its columns: -1 lower, 1 upper.
_SIDES = {"two-sided": (-1.0, 1.0), "lower": (-1.0,), "upper": (1.0,)}

#: A bound on a time (a quantile, the mean) this many times the largest time
#: in the data is as far as the search went, not an end, where the region
#: itself has none (``EstimateAtOneHalf._lr_without_end``).
_FAR_TIME = 1e100
#: ... and one this large is where the doubles end: the search was still
#: inside the region there.
_LAST_TIME = 1e300

#: Of a profile that a family works out by itself
#: (``EstimateAtOneHalf._lr_end_by_itself``): how near the critical value it
#: is where the walk's end stands, as a share of it; the first step from the
#: estimate, in the log of the parameter; and how far the steps go.
_ITSELF_NEAR = 1e-4
_ITSELF_STEP = 0.05
_ITSELF_MOST = 12.0


class _OutOfLooks(BaseException):
    """A side has had all its looks at the likelihood
    (``EstimateAtOneHalf._lr_walked_side``). Not an ``Exception``, which a
    search may take for a point without a likelihood."""


def _past_the_fit(
    found: Any,
    at_fit: list[float],
    bound: str,
    unsettled: list[tuple[int, float]] | None,
) -> npt.NDArray:
    """The bounds ``found`` at a level that leaves the fit out, without the
    ends that are the function's value at the fit (``at_fit``): each becomes
    an empty range's (infinity for a lower end, minus infinity for an
    upper), which a limit's own replaces (``_lr_widen``), or ``nan``
    (``EstimateAtOneHalf._told``)."""
    out = np.array(found, dtype=float)
    ends = out.reshape(len(out), -1)
    for k, side in enumerate(_SIDES[bound]):
        there = np.isclose(ends[:, k], at_fit, rtol=1e-6, atol=0.0)
        ends[there, k] = -side * np.inf
        if unsettled:
            unsettled[:] = [
                (i, s) for i, s in unsettled if s != side or not there[i]
            ]
    return out


class EstimateAtOneHalf(LikelihoodRatioSearches):
    """``LikelihoodRatioSearches`` whose bound on a function is the
    function at the fit where the critical value is 0, and whose search
    starts elsewhere in the region where the function is at an edge of its
    range at the fit (``EdgeStartSearch``). The base of every family's
    searches."""

    _psi_search_class = EdgeStartSearch

    def _lr_truncated(self) -> bool:
        """Whether the likelihood is of truncated data, whose region is
        looked at a second time (``_lr_outline``)."""
        return False

    def _lr_windows_lost(self, theta: npt.NDArray) -> bool:
        """Whether the probabilities of the windows the data are truncated
        or censored to have lost their digits at ``theta``
        (``subtraction_lost``)."""
        return False

    def _lr_outline(self, crit: float) -> RegionOutline | RegionValleys | None:
        """The outline a bound at ``crit`` is compared with
        (``RegionOutline``), kept for the fit, or ``None``: for data
        without truncation, for more or fewer than two free parameters,
        and for a fit that is not the maximum."""
        if crit == 0 or not self._lr_truncated():
            return None
        held = self._user_fixed_idx()
        free = [j for j in range(len(self.params)) if j not in held]
        if len(free) < 2 or self._lr_reference_deviance() > 0:
            return None
        key = (
            np.asarray(self.params, dtype=float).tobytes(),
            id(self.surv_data),
        )
        kept = self.__dict__.get("_lr_outline_kept")
        if kept is None or kept[0] != key:
            kept = (
                key,
                (
                    RegionOutline(self, free)
                    if len(free) == 2
                    else RegionValleys(self, free)
                ),
            )
            self.__dict__["_lr_outline_kept"] = kept
        return kept[1]

    @contextmanager
    def _lr_reporting(self) -> Iterator[None]:
        """Within it, a side of a parameter's interval is the one reported
        to the user (``_lr_param_side``), not the one that the searches
        for a function's bounds start from."""
        self.__dict__["_lr_reported"] = True
        try:
            yield
        finally:
            self.__dict__.pop("_lr_reported", None)

    def _lr_param_side(self, idx: int, crit: float, direction: Any) -> float:
        """``LikelihoodRatioSearches._lr_param_side``, and where it is
        reported (``_lr_reporting``) the end of a profile worked out by
        itself (``_lr_end_by_itself``), or taken out to the region's outline
        where that goes further (``_lr_outline``)."""
        value = self._lr_walked_side(idx, crit, direction)
        if not self.__dict__.get("_lr_reported"):
            return value
        key = self._lr_key(idx, crit, direction)
        kept = self.__dict__.setdefault("_lr_outlined", {})
        coord = self._lr_coords()[0][idx]
        if key not in kept:
            end = self._lr_end_by_itself(idx, crit, direction, value)
            if end is not None:
                kept[key] = float(coord.to_u(end)), True, False
        if key not in kept:
            outline = self._lr_outline(crit)
            if outline is None:
                return value
            at, side = coord.to_u(value), 1 if direction > 0 else 0
            with np.errstate(all="ignore"):
                kept[key] = self._lr_other_side(
                    outline, outline.free.index(idx), side, at, crit
                )
        found = kept[key]
        return value if found is None else float(coord.from_u(found[0]))

    def _lr_end_by_itself(
        self, idx: int, crit: float, direction: Any, value: float
    ) -> float | None:
        """The end of the interval on parameter ``idx`` where the family works
        its profile out by itself (``family._lr_profile_by_itself``) and it
        does not cross ``crit`` at the walk's end, ``value``: the first
        crossing out from the estimate. ``None`` where the walk's stands, or
        no crossing is found."""
        known = getattr(self.dist, "_lr_profile_by_itself", None)
        if known is None or crit == 0 or self._user_fixed_idx():
            return None
        if len(self.params) != len(self.dist.parameter_names):
            return None
        found = known(self.surv_data)
        if found is None or found[0] != idx:
            return None
        profile, best = found[1], self._lr_reference_nll()

        def excess(log_value: float) -> float:
            least = profile(float(np.exp(log_value)))[0]
            return 2.0 * (least - best) - crit

        near = _ITSELF_NEAR * max(crit, 1.0)
        with np.errstate(all="ignore"):
            if 0 < value < np.inf and abs(excess(np.log(value))) <= near:
                return None
            start = last = float(np.log(self.params[idx]))
            if not excess(start) < 0:
                return None
            way = 1.0 if direction > 0 else -1.0
            step = _ITSELF_STEP
            while abs(last - start) < _ITSELF_MOST:
                at = last + way * step
                over = excess(at)
                if np.isnan(over):
                    return None
                if over >= 0:
                    # (one that has not settled is told by ``there``)
                    log_end = brentq(excess, last, at, xtol=1e-12, disp=False)
                    end = float(np.exp(log_end))
                    there = abs(excess(log_end)) <= near
                    same = there and self._lr_same(profile(end))
                    return end if same else None
                last, step = at, 1.25 * step
        return None

    def _lr_same(self, found: tuple[float, npt.NDArray]) -> bool:
        """Whether a profile worked out by itself has the likelihood that
        the searches have, at the parameters it found (where they are
        numbers)."""
        least, params = found
        if not np.all(np.isfinite(params)) or is_far(params, self.params):
            return True
        return abs(self._lr_neg_ll(params) - least) <= 1e-6 * (1 + abs(least))

    def _lr_walked_side(self, idx: int, crit: float, direction: Any) -> float:
        """The engine's ``_lr_param_side``, in no more looks at the likelihood
        than the family allows a side (``family._LR_FAR_LOOKS``). Without a
        likelihood at 50 digits a walk stops at a point far from the estimate
        (``precision.is_far``). With one it goes on, and where the likelihood
        is level it can do so for minutes, to no end. A family says how many
        looks at far points it may take for that, and how many at 50 digits;
        a side that needs more is found again as without the 50 digits."""
        most = getattr(self.dist, "_LR_FAR_LOOKS", None)
        found = self.__dict__.get("_lr_sides", {})
        if (
            most is None
            or self._lr_key(idx, crit, direction) in found
            or self._lr_mp_neg_ll()[0] is None
        ):
            return super()._lr_param_side(idx, crit, direction)
        before = {
            name: (kept, copy.copy(kept))
            for name, kept in self.__dict__.items()
            if isinstance(kept, (dict, set)) and name.startswith("_lr_")
        }
        there = dict(self.__dict__)
        self.__dict__["_lr_looks_left"] = list(most)
        # (points solved at another level are not counted: none is taken)
        shared = self.__dict__.pop("_lr_profiles", None)
        try:
            return super()._lr_param_side(idx, crit, direction)
        except _OutOfLooks:
            # What the walk kept goes (in place: the callers hold some)
            self.__dict__.clear()
            self.__dict__.update(there)
            for now, then in before.values():
                now.clear()
                now.update(then)
        finally:
            self.__dict__.pop("_lr_looks_left", None)
            self.__dict__.pop("_lr_profiles", None)
            if shared is not None:
                self.__dict__["_lr_profiles"] = shared
        self.__dict__["_lr_in_doubles"] = True
        try:
            return super()._lr_param_side(idx, crit, direction)
        finally:
            del self.__dict__["_lr_in_doubles"]

    def _lr_look(self, kind: int) -> None:
        """Count a look at the likelihood, far in doubles (0) or at 50 digits
        (1), against what the side has left (``_lr_walked_side``)."""
        left = self.__dict__.get("_lr_looks_left")
        if left is not None:
            left[kind] -= 1
            if left[kind] < 0:
                raise _OutOfLooks

    def _lr_one_by_one(self) -> bool:
        """Where each look is counted (``_lr_look``)."""
        return "_lr_looks_left" in self.__dict__ or super()._lr_one_by_one()

    def _lr_raw_neg_ll(self, theta: npt.NDArray) -> float:
        if "_lr_looks_left" in self.__dict__ and is_far(theta, self.params):
            self._lr_look(0)
        return super()._lr_raw_neg_ll(theta)

    def _lr_mp_neg_ll(self) -> tuple[Any, bool]:
        """The engine's, each look counted (``_lr_look``), and none where the
        side is found without it (``_lr_walked_side``)."""
        if "_lr_in_doubles" in self.__dict__:
            return None, False
        neg_ll, missing = super()._lr_mp_neg_ll()
        if neg_ll is None or "_lr_looks_left" not in self.__dict__:
            return neg_ll, missing

        def counted(*args: Any) -> Any:
            self._lr_look(1)
            return neg_ll(*args)

        return counted, missing

    @staticmethod
    def _lr_other_side(
        outline: RegionOutline | RegionValleys,
        k: int,
        side: int,
        at: float,
        crit: float,
    ) -> tuple[float, bool, bool] | None:
        """The end of the interval on the ``k``-th free parameter on
        ``side`` (0 lower, 1 upper) where the ``outline`` shows another than
        the walk's, ``at`` (both in the search coordinate), whether it is
        confirmed, and whether the walk had stepped over a gap; else
        ``None``."""
        if np.isnan(at):
            return None
        if isinstance(outline, RegionOutline):
            end = outline.before_a_gap(k, side, at, crit)
            if end is not None:
                return end, True, True
        if np.isinf(at):
            return None
        sign = 1.0 if side else -1.0
        if outline.open_side(k, sign, crit):
            return sign * np.inf, True, False
        j, coord = outline.free[k], outline.coords[k]
        bounds = (np.nan, at) if side else (at, np.nan)
        found = outline.beyond(
            lambda theta: coord.to_u(theta[j]), crit, bounds
        )[side]
        return None if found is None else (*found, False)

    def _lr_side_warnings(
        self, name: str, idx: int, crit: float, direction: Any, value: float
    ) -> None:
        """``LikelihoodRatioSearches._lr_side_warnings``, but for a side
        taken out to the region's outline, which is said to be unconfirmed
        only where the outline did not close."""
        key = self._lr_key(idx, crit, direction)
        found = self.__dict__.get("_lr_outlined", {}).get(key)
        if found is None:
            super()._lr_side_warnings(name, idx, crit, direction, value)
        elif found[2]:
            self._warn_second_range()
        elif not found[1]:
            warn_unsettled(
                f"on '{name}'",
                bound="upper" if direction > 0 else "lower",
                instead=self._lr_instead(),
                found=["search"],
            )

    @contextmanager
    def _lr_asked_for(
        self, where: str, alpha_ci: float, bound: str
    ) -> Iterator[None]:
        """Within it, what ``_warn_second_range`` says a bound is on."""
        self.__dict__["_lr_where"] = (where, alpha_ci, bound)
        try:
            yield
        finally:
            self.__dict__.pop("_lr_where", None)

    def _warn_second_range(self) -> None:
        """Warn, once a call, that a bound ends before values that are
        rejected, with others past them that the level allows: only where
        the search had stepped over them and was brought back, so that the
        others are known to be there."""
        if _SECOND_RANGE in found_so_far():
            return
        note(_SECOND_RANGE)
        where, *asked = self.__dict__.get("_lr_where", ("", None, None))
        warnings.warn(
            f"The likelihood-ratio bound{where}{side_text(*asked)} is "
            "the end of the range of values around the estimate, and this "
            "level also allows a separate range further out, past values "
            "that are rejected; bound_check(..., values=) shows which "
            "values are allowed.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    def _cb_lr_time(
        self,
        psi: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        ends: tuple[float, float],
        keys: tuple[tuple, tuple],
        needs: tuple[bool, bool],
    ) -> None:
        """``LikelihoodRatioSearches._cb_lr_time``, keeping which of the
        bounds had stepped over a gap, for each call that asks for them."""
        super()._cb_lr_time(psi, free, crit, ends, keys, needs)
        over = self.__dict__.get("_lr_over_a_gap", set())
        kept = self.__dict__.setdefault("_lr_gap_keys", set())
        for key, need, side in zip(keys, needs, (-1.0, 1.0)):
            if need and side in over:
                kept.add(key)

    def _lr_band(
        self,
        queries: Any,
        order: Any,
        psi_of: Callable[[Any, npt.NDArray], float],
        key_of: Callable[[Any], tuple],
        kind: str,
        free: list[int],
        crit: float,
        ends: tuple[float, float],
        value: Callable[[Any], Any],
        want: tuple[bool, bool],
    ) -> tuple[npt.NDArray, npt.NDArray, list[int], list[tuple[int, float]]]:
        """``LikelihoodRatioSearches._lr_band``, with a warning where a
        bound of it had stepped over a gap (``_warn_second_range``)."""
        out = super()._lr_band(
            queries, order, psi_of, key_of, kind, free, crit, ends, value, want
        )
        kept = self.__dict__.get("_lr_gap_keys")
        if kept and any(
            wanted and (kind, *key_of(q), *self._lr_key(-1, crit, way)) in kept
            for q in queries
            for wanted, way in zip(want, (-1, 1))
        ):
            self._warn_second_range()
        return out

    @reports
    def _param_cb_lr(
        self, name: str, alpha_ci: float, bound: str
    ) -> npt.NDArray:
        """``LikelihoodRatioSearches._param_cb_lr``, each side as it is
        reported (``_lr_reporting``)."""
        asked = self._lr_asked_for(f" on '{name}'", alpha_ci, bound)
        with self._lr_reporting(), asked:
            return super()._param_cb_lr(name, alpha_ci, bound)

    #: Whether a bound on a function from these searches, asked of them
    #: from inside the region (``_lr_inside``), can still be short.
    _lr_inside_can_be_short = False

    def _lr_leaves_fit_out(self, crit: float) -> bool:
        """Whether the fit itself is outside the region at ``crit``: a
        simpler model the family tends to fits better, by more than the
        level allows."""
        return self._lr_reference_deviance() > crit

    def _lr_inside(self, crit: float) -> EstimateAtOneHalf | None:
        """These searches as they are from a member inside the region at
        ``crit``, for a fit outside it, or ``None`` where the family knows
        no such member (``ParametricSearches``)."""
        return None

    def _lr_asked(self, alpha_ci: float, bound: str) -> EstimateAtOneHalf:
        """The searches that a bound on a function is asked of: these, or
        at a level that leaves the fit out those from a member inside the
        region (``_lr_inside``)."""
        if self._lr_extended() is not None:
            return self
        crit = critical_value(*signed_side(alpha_ci, bound))
        if not self._lr_leaves_fit_out(crit):
            return self
        return self._lr_inside(crit) or self

    def _lr_limit_deviance(self, fit: LimitFit, crit: float) -> float | None:
        """``LikelihoodRatioSearches._lr_limit_deviance``, but at a level
        that leaves the fit out for every limit whose deviance is below
        ``crit``: no piece of the region holds the estimate there, so none
        has to run from it to the limit."""
        if not self._lr_leaves_fit_out(crit):
            return super()._lr_limit_deviance(fit, crit)
        theirs = fit.model._lr_searches()._lr_reference_nll()
        deviance = 2.0 * (theirs - self._lr_reference_nll())
        return max(float(deviance), 0.0) if deviance < crit else None

    def _cb_lr_at(
        self,
        t: Any,
        on: str,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> Any:
        """``LikelihoodRatioSearches._cb_lr_at``, but at a level that
        leaves the fit out, without the value there (``_past_the_fit``)."""
        if not self._lr_leaves_fit_out(crit):
            return super()._cb_lr_at(t, on, crit, bound, unsettled)
        with ignoring_warnings():  # (``_told`` says what was not found)
            found = super()._cb_lr_at(t, on, crit, bound, unsettled)
        g = self._cb_lr_on_func(on)
        theta = np.array(self.params, dtype=float)
        at_fit = [float(g(time, theta)) for time in np.atleast_1d(t)]
        return _past_the_fit(found, at_fit, bound, unsettled)

    def _summary_cb_lr_at(
        self,
        fns: list,
        crit: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        unsettled: list[tuple[int, float]] | None = None,
    ) -> npt.NDArray:
        """``LikelihoodRatioSearches._summary_cb_lr_at``, but at a level
        that leaves the fit out, without the value there
        (``_past_the_fit``)."""
        ask = (fns, crit, bound, what, scale, unsettled)
        if not self._lr_leaves_fit_out(crit):
            before = self.__dict__.get("_lr_gaps", 0)
            found = super()._summary_cb_lr_at(*ask)
            if self.__dict__.get("_lr_gaps", 0) > before:
                self._warn_second_range()
            return self._lr_without_end(found, crit, bound, unsettled)
        with ignoring_warnings():  # (``_told`` says what was not found)
            found = super()._summary_cb_lr_at(*ask)
        theta = np.array(self.params, dtype=float)
        at_fit = [float(f(theta)) for f in fns]
        return _past_the_fit(found, at_fit, bound, unsettled)

    def _lr_without_end(
        self,
        found: npt.NDArray,
        crit: float,
        bound: str,
        unsettled: list[tuple[int, float]] | None,
    ) -> npt.NDArray:
        """The bounds ``found`` on a time, on truncated data, without the
        far ones (``_FAR_TIME``) that are no end: infinite where the search
        ran to the end of the doubles (``_LAST_TIME``) or a side of the
        region is seen to have none (``open_side``), and else added to
        ``unsettled``. The likelihood can level off inside the region as
        the times grow, and the search then stopped where the doubles did:
        the mean of an InverseGaussian on 15 right-truncated lives had an
        upper bound of 2e162, and no warning."""
        x = np.abs(np.asarray(self.surv_data.x, dtype=float))
        largest = np.max(x[np.isfinite(x)], initial=0.0)
        out = np.array(found, dtype=float)
        ends = out.reshape(len(out), -1)
        sides = np.array(_SIDES[bound])
        far = np.isfinite(ends) & (sides * ends / _FAR_TIME > largest)
        if not far.any() or not self._lr_truncated():
            return found
        last = far & (np.abs(ends) >= _LAST_TIME)
        ends[last] = np.copysign(np.inf, ends[last])
        far &= ~last
        # (none with one free parameter, or for a fit that is no maximum)
        outline = self._lr_outline(crit) if far.any() else None
        if outline is not None and any(
            outline.open_side(k, side, crit)
            for k in range(len(outline.free))
            for side in (1.0, -1.0)
        ):
            ends[far] = np.copysign(np.inf, ends[far])
            return out
        if unsettled is not None:
            new = [(int(i), float(sides[k])) for i, k in np.argwhere(far)]
            unsettled += [at for at in new if at not in unsettled]
        return out

    def _cb_lr(self, t: Any, on: str, alpha_ci: float, bound: str) -> Any:
        """``LikelihoodRatioSearches._cb_lr``, at a level that leaves the
        fit out from inside the region (``_lr_asked``) and with a warning
        (``_told``)."""
        self._ensure_surv_data()
        asked = self._lr_asked(alpha_ci, bound)
        if asked is self:
            with self._lr_asked_for(f" on {on}", alpha_ci, bound):
                out = super()._cb_lr(t, on, alpha_ci, bound)
        else:
            out = asked._cb_lr(t, on, alpha_ci, bound)
        return self._told(out, f"on {on}", alpha_ci, bound, asked)

    def _summary_cb_lr(
        self,
        fns: list,
        alpha_ci: float,
        bound: str,
        what: str,
        scale: tuple | None = None,
        limit_fns: Callable[[Any], list] | None = None,
    ) -> npt.NDArray:
        """``LikelihoodRatioSearches._summary_cb_lr``, at a level that
        leaves the fit out from inside the region (``_lr_asked``) and with
        a warning (``_told``)."""
        ask = (fns, alpha_ci, bound, what, scale, limit_fns)
        self._ensure_surv_data()
        asked = self._lr_asked(alpha_ci, bound)
        if asked is self:
            with self._lr_asked_for(f" on {what}", alpha_ci, bound):
                out = super()._summary_cb_lr(*ask)
        else:
            out = asked._summary_cb_lr(*ask)
        return self._told(out, f"on {what}", alpha_ci, bound, asked)

    @staticmethod
    def _lr_none_found(found: Any, bound: str) -> npt.NDArray:
        """The bounds ``found``, an end that is an empty range's
        (``_past_the_fit``) made ``nan``."""
        out = np.array(found, dtype=float)
        ends = out.reshape(len(out), -1)
        for k, side in enumerate(_SIDES[bound]):
            ends[ends[:, k] == -side * np.inf, k] = np.nan
        return out

    def _told(
        self,
        out: Any,
        what: str,
        alpha_ci: float,
        bound: str,
        asked: EstimateAtOneHalf,
    ) -> Any:
        """The bounds ``out`` on a function, with a warning where the level
        leaves the fit out. Those that these searches gave themselves
        (``asked``) have ``nan`` for an end that neither they nor a limit
        of the family gave (``_past_the_fit``)."""
        if self._lr_extended() is not None:
            return out  # those searches have told
        alpha_ci, bound = signed_side(alpha_ci, bound)
        crit = critical_value(alpha_ci, bound)
        if not self._lr_leaves_fit_out(crit):
            return out
        if asked is self:
            out = self._lr_none_found(out, bound)
        over = (
            "over the parameters the level allows, near that model, and "
            "need not hold the value at the fit"
        )
        if asked is self:
            over += (
                ". The search for it starts at the fit, outside them, so it "
                "can be short, and it is nan where nothing was found"
            )
        elif asked._lr_inside_can_be_short:
            over += (
                ". The search for it starts at one of them, so it can be "
                "short, and it is nan where nothing was found"
            )
        warnings.warn(
            f"The likelihood-ratio bound {what} is at a level that rejects "
            "the fit itself: a simpler model the family tends to fits the "
            "data better (see the fit's warning), and the fit's deviance "
            f"from it, {self._lr_reference_deviance():.4g}, is above the "
            f"critical value {crit:.4g}. The bound is {over}. Fit the "
            "simpler model instead.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
        return out

    @staticmethod
    def _lr_crossing(
        excess: Callable[[npt.NDArray], float],
        u_hat: npt.NDArray,
        d: npt.NDArray,
        crit: float,
    ) -> float | None:
        """``LikelihoodRatioSearches._lr_crossing``, but ``None`` at a
        critical value of 0: the region is a point, so a ray from the fit
        has no boundary to meet. (The boundary is traced before
        ``_cb_lr_psi_bounds`` is asked, and looking for it raised "xtol
        too small (0 <= 0)" where rounding put the deviance at the fit,
        taken to the search's coordinates and back, a hair above 0.)"""
        if crit == 0:
            return None
        return LikelihoodRatioSearches._lr_crossing(excess, u_hat, d, crit)

    def _cb_lr_psi_bounds(
        self,
        psi_of: Callable[[npt.NDArray], float],
        free: list[int],
        crit: float,
        want_lower: bool,
        want_upper: bool,
        ends: tuple[float, float],
        box: list[tuple[Any, Any]],
        seeds: list[list[npt.NDArray]],
        trace: list[npt.NDArray] | None = None,
        unsettled: set[float] | None = None,
    ) -> tuple[float, float]:
        """``LikelihoodRatioSearches._cb_lr_psi_bounds``, but at a
        critical value of 0 ``psi_of`` at the fit, on each side asked for
        (``nan`` on a side that is not, and on both where the fit is not
        the maximum)."""
        if crit == 0:
            if self._lr_reference_deviance() > 0:
                return np.nan, np.nan
            at_fit = float(psi_of(np.array(self.params, dtype=float)))
            return (
                at_fit if want_lower else np.nan,
                at_fit if want_upper else np.nan,
            )
        sides: set[float] = set()
        self.__dict__["_lr_over_a_gap"] = set()
        found = super()._cb_lr_psi_bounds(
            psi_of,
            free,
            crit,
            want_lower,
            want_upper,
            ends,
            box,
            seeds,
            trace,
            unsettled=sides,
        )
        outline = self._lr_outline(crit)
        if outline is not None:
            found = self._taken_out(outline, psi_of, crit, ends, found, sides)
        if unsettled is not None:
            unsettled.update(sides)
        return found

    def _taken_out(
        self,
        outline: RegionOutline | RegionValleys,
        psi_of: Callable[[npt.NDArray], float],
        crit: float,
        ends: tuple[float, float],
        found: tuple[float, float],
        sides: set[float],
    ) -> tuple[float, float]:
        """The bounds ``found`` on ``psi_of``, each brought back to before a
        gap that the search stepped over
        (``RegionOutline.function_before_a_gap``), or taken out to the
        region's ``outline`` where that goes further. Such a side is
        settled, unless the outline did not close there (``sides``, the
        unsettled ones)."""

        def psi(theta: npt.NDArray) -> float:
            # (held to its scale's ends, as the searches hold it)
            return min(max(float(psi_of(theta)), ends[0]), ends[1])

        with np.errstate(all="ignore"):
            if isinstance(outline, RegionOutline):
                back = outline.function_before_a_gap(psi, crit, found)
                for side, end in zip((-1.0, 1.0), back):
                    if end is not None:
                        sides.discard(side)
                        # (for ``_warn_second_range``)
                        self.__dict__["_lr_over_a_gap"].add(side)
                        gaps = self.__dict__.get("_lr_gaps", 0)
                        self.__dict__["_lr_gaps"] = gaps + 1
                found = (
                    found[0] if back[0] is None else back[0],
                    found[1] if back[1] is None else back[1],
                )
            further = outline.beyond(psi, crit, found)
        out = list(found)
        for k, side in enumerate((-1.0, 1.0)):
            at = further[k]
            if at is None:
                continue
            out[k] = at[0]
            sides.discard(side)
            if not at[1] and at[0] != ends[k]:
                sides.add(side)
        if ends[0] <= -np.finfo(float).max and isinstance(
            outline, RegionValleys
        ):
            # (a function on a scale with no lower edge, a location's: a
            # finite end can be any number on the way to none)
            for k, side in enumerate((-1.0, 1.0)):
                if np.isfinite(out[k]) and outline.goes_on(psi, crit, side):
                    sides.add(side)
        return out[0], out[1]
