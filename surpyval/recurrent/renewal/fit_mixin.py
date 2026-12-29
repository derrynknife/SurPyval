import re
from collections.abc import Callable
from typing import Any

import numpy as np
from autograd.tracer import getval
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeResult, minimize

from surpyval.recurrent._bounded import unconstraining_maps
from surpyval.recurrent.inference import bic_sample_size
from surpyval.recurrent.renewal._search import renewal_search
from surpyval.recurrent.renewal.renewal_model import (
    REPAIR_VALUES,
    event_positions,
)
from surpyval.univariate.parametric.fitters import (
    bounds_convert,
    verified_maximum,
    verify_or_polish,
)
from surpyval.univariate.parametric.fitters.direct_shape import by_a_search
from surpyval.univariate.regression._no_maximum import refusal_wanted
from surpyval.utils.aliases import own_name
from surpyval.utils.dataframe import RecurrentDataFrameMixin
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.no_maximum import (
    NOT_KNOWN,
    NoFiniteMaximumError,
    fit_anyway,
    fitted_anyway,
    maximum_warnings_quiet,
    no_maximum_refusal,
    none_only_if,
    quiet_maximum_warnings,
    reached,
    said_of_none,
    warn_local_maximum,
    warn_no_maximum,
    warn_unverified,
)
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import collecting_warnings, ignoring_warnings


def shows_repair(data: Any) -> bool:
    """Whether anything in ``data`` depends on what a repair does.

    The repair parameter enters the likelihood through the age, or the
    intensity, that a repair leaves an item at, and that is read only over
    what is watched of it afterwards: the time to the next row, or a
    failure at the same instant (a density at the age the repair left).
    Where no item has either, the likelihood is that of the times to first
    failure, whatever the parameter."""
    gap = np.asarray(data.get_interarrival_times(), dtype=float)
    failed = np.asarray(data.c) == 0
    return bool(np.any((event_positions(data.i) > 0) & (failed | (gap > 0))))


#: The Nelder-Mead runs up a life's run-off ridge (``_climb_run_off``)
_RUN_OFF_RESTARTS = 5


def _is_memoryless(dist: Any) -> bool:
    """Whether ``dist`` has a hazard that does not depend on age: SurPyval's
    Exponential, or one of the user's own that is built on it, by its hazard
    at a few ages (its law is any that the user wrote, #2360)."""
    if own_name(dist) == "Exponential":
        return True
    from surpyval import Exponential

    if not isinstance(dist, type(Exponential)):
        return False
    ages = np.array([0.1, 0.5, 1.0, 2.0, 5.0])
    params = [1.0] * len(dist.parameter_names)
    try:
        with np.errstate(all="ignore"):
            hazard = np.asarray(dist.hf(ages, *params), dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(np.all(np.isfinite(hazard)) and np.ptp(hazard) <= 1e-9)


class RenewalFitMixin(FitterRepr, RecurrentDataFrameMixin):
    """
    Shared maximum-likelihood scaffolding for the imperfect-repair fitters
    (``GeneralizedRenewal``, ``GeneralizedOneRenewal``, ``ARA``, ``ARI``).

    Each of those fits a leading restoration parameter (``q``/``rho``) together
    with the parameters of an underlying lifetime or intensity model by a
    multi-start search on the negative log-likelihood (BFGS on its
    hand-written gradient where it has one, Nelder-Mead otherwise: see
    ``_search``), then attaches the attributes that
    :class:`LikelihoodInferenceMixin` reads (``_neg_ll``, ``_mle``,
    ``_n_obs``). The genuinely model-specific pieces -- how the
    negative log-likelihood is built, whether the search runs in an
    unconstrained transform space, the multi-start values to try, and what
    counts as an observation -- are supplied by the caller. The parts that
    were copy-pasted across all four fitters live here: the multi-start loop,
    the two convergence-failure errors, picking the best start, the bounded-to-
    unbounded parameter transform, and storing the inference attributes.
    """

    #: The ``repr`` (#614)
    fitter_kind = "imperfect repair fitter"

    @staticmethod
    def _warn_if_memoryless(
        dist: Any, restoration_name: str, process: str = "HPP"
    ) -> None:
        """Warn that the restoration parameter cannot be estimated with a
        memoryless (Exponential) life (#665). A virtual-age model's repair
        acts through the age it leaves, and an Exponential's hazard does
        not depend on age, so the likelihood is the same for every value:
        that of a homogeneous Poisson process. The fit reported q = 17
        with an interval from 6e-86 to 5e87, in silence. ``process`` is
        the model of that Poisson process to fit instead."""
        if not _is_memoryless(dist):
            return
        import warnings

        from surpyval.utils.warnings import caller_stacklevel

        warnings.warn(
            "{name} cannot be estimated with an Exponential life: its "
            "hazard does not depend on age, so the age a repair leaves "
            "makes no difference, and the likelihood is the same for "
            "every {name} (that of a homogeneous Poisson process). The "
            "reported {name}, its standard error and its bounds are "
            "meaningless; fit the {process} (surpyval.recurrent.{process}) "
            "instead, or use a life whose hazard changes with age (such "
            "as Weibull).".format(name=restoration_name, process=process),
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    @staticmethod
    def _refuse_unseen_repair(data: Any, name: str, label: str) -> None:
        """Refuse data in which no item was watched after a failure
        (:func:`shows_repair`): every value of the repair parameter
        ``label`` is as good, and the fit reported the one its search
        started from.

        Not where the caller holds the warnings of a maximum back and reads
        what the fit reached (``fit_bayes``, which starts from it: a prior
        can say what the data do not). It is then ``"unverified"``
        (``_attach_inference``). A bootstrap's resample is refused, and
        counted."""
        if shows_repair(data) or maximum_warnings_quiet():
            return
        raise NoFiniteMaximumError(
            f"The {name} likelihood has no single best answer on this data: "
            "no item was watched after a failure, so nothing shows what a "
            f"repair does, and every {label} fits equally well. Give each "
            "item's rows on from its first failure (and a c=1 row for the "
            "end of its observation), or fit the times to first failure "
            "with a lifetime distribution such as Weibull."
        )

    @staticmethod
    def _known_maximum(neg_ll: Any, problem: Any, name: str) -> None:
        """Refuse data that are proven to have no maximum and no peak, and
        keep what is known of them for :meth:`_judge_maximum`, on
        ``neg_ll``. ``problem()``
        is what is known of the model on the data (``_repair_proof``,
        ``_g1_proof``), or ``None``. Nothing is asked for a caller that needs
        the estimates alone (a bootstrap)."""
        if not (refusal_wanted() or fitted_anyway()):
            return
        found = problem()
        if found is None:
            return
        answer = found.has_maximum()
        neg_ll.known = found, answer
        if answer.no_peak and refusal_wanted():
            raise NoFiniteMaximumError(
                no_maximum_refusal(name, answer.why, answer.advice)
            )

    def _prove_maximum(
        self, neg_ll: Callable, params: np.ndarray, bounds: list, n_obs: float
    ) -> tuple[np.ndarray, "float | None"]:
        """``params`` with the most that their log-likelihood can be below
        the maximum, where that is proven, or a better point where the
        search missed the higher of two peaks (and ``None``)."""
        known = getattr(neg_ll, "known", None)
        if known is not None and hasattr(known[0], "higher"):
            better = known[0].higher(params, neg_ll)
            if better is not None:
                # (Whether there is a maximum is not known here: from a higher
                # point the way can lead out along a run-off, and only a peak
                # is worth moving to.)
                peak = self._polish_unverified(neg_ll, better, bounds, n_obs)
                if peak[0] <= 1e6 and self._verified_maximum(
                    neg_ll, peak, bounds, n_obs
                ):
                    params = peak
            return params, None
        if known is None or known[1].exists is not True:
            return params, None
        for _ in range(3):
            value = -float(neg_ll(params))
            gap, better = known[0].settle(params, value)
            if gap is not None or better is None:
                return params, gap
            with np.errstate(all="ignore"):
                if not -float(neg_ll(better)) > value:
                    break
                params = self._polish_unverified(neg_ll, better, bounds, n_obs)
        return params, None

    @staticmethod
    def _inside_bounds(init: np.ndarray, bounds: list) -> np.ndarray:
        """A user ``init`` with any value on a finite bound of its range
        moved just inside it: the searches run in a space where the bound
        is at infinity, so a start on it (a Kijima ``q`` of 0, which
        perfect repair suggests) failed as "did not converge" (#665)."""
        out = np.array(init, dtype=float)
        for k, (lo, hi) in enumerate(bounds):
            if lo is not None and hi is not None:
                margin = 1e-4 * (hi - lo)
            else:
                margin = 1e-4 * max(1.0, abs(out[k]))
            if lo is not None and out[k] <= lo:
                out[k] = lo + margin
            elif hi is not None and out[k] >= hi:
                out[k] = hi - margin
        return out

    @staticmethod
    def _in_units(neg_ll: Callable, bounds: list) -> "tuple | None":
        """``(neg_ll in units, units)``: the likelihood of the parameters
        divided by their ``units`` (``neg_ll.search_floor``'s, for the
        parameters searched as themselves), where some unit is not 1, for
        the checks and the polish, whose units are 1 (``verified_maximum``
        differences them in steps of 1e-7 of that). A Cox-Lewis ``beta``,
        a rate per unit time, is 1e-4 on data in thousands of hours,
        where such a step is 0.1% of it and its slope was read to 0.3,
        and whether a fit was a verified maximum was a matter of luck
        (#746). ``None`` where every unit is 1."""
        floor = getattr(neg_ll, "search_floor", None)
        if floor is None:
            return None
        units = np.array(
            [
                unit if low is None and high is None else 1.0
                for unit, (low, high) in zip(floor, bounds)
            ],
            dtype=float,
        )
        if np.all(units == 1.0):
            return None

        def in_units(params: Any) -> Any:
            return neg_ll(params * units)

        return in_units, units

    @staticmethod
    def _verified_maximum(
        neg_ll: Callable, params: np.ndarray, bounds: list, n_obs: float
    ) -> bool:
        """``verified_maximum``, in the parameters' units
        (``_in_units``)."""
        scaled = RenewalFitMixin._in_units(neg_ll, bounds)
        if scaled is not None:
            neg_ll, units = scaled
            params = np.asarray(params, dtype=float) / units
        return verified_maximum(neg_ll, params, bounds, n_obs)

    @staticmethod
    def _polish_unverified(
        neg_ll: Callable, params: np.ndarray, bounds: list, n_obs: float
    ) -> np.ndarray:
        """``params``, the natural parameters a search reached, polished
        where they are not a verified maximum (``verified_maximum``, which
        holds a restoration parameter on its bound out): Nelder-Mead's
        tolerances are absolute, and a G1 renewal fit on twelve failures
        stopped with a scaled gradient of 3e-4. The polish is BFGS in the
        space the searches run in (``unconstraining_maps``), kept only
        where it improves the likelihood; ``_attach_inference`` then says
        whether the answer is a verified maximum.

        The likelihoods are written for autograd (#710), so the polish
        has their exact gradient; central differences, which can stop
        short where the likelihood is flat, are the fallback for one that
        autograd cannot differentiate (a baseline intensity written in
        plain numpy)."""
        x = np.asarray(params, dtype=float)
        if not np.all(np.isfinite(x)):
            return x
        with ignoring_warnings():
            # (autograd's own, of a likelihood that is flat there)
            return RenewalFitMixin._polished(neg_ll, x, bounds, n_obs)

    @staticmethod
    def _polished(
        neg_ll: Callable, x: np.ndarray, bounds: list, n_obs: float
    ) -> np.ndarray:
        """:meth:`_polish_unverified`, for finite parameters ``x``."""
        scaled = RenewalFitMixin._in_units(neg_ll, bounds)
        if scaled is not None:
            in_units, units = scaled
            return units * RenewalFitMixin._polish_unverified(
                in_units, x / units, bounds, n_obs
            )
        if verified_maximum(neg_ll, x, bounds, n_obs):
            return x
        to_natural, to_search = unconstraining_maps(list(bounds))

        def fun(u: np.ndarray) -> Any:
            with np.errstate(all="ignore"):
                value = neg_ll(to_natural(u))
            return value if np.isfinite(getval(value)) else 1e300

        def plain(u: np.ndarray) -> float:
            return float(fun(u))

        u0 = to_search(x)
        start = OptimizeResult(x=u0, fun=plain(u0))
        with np.errstate(all="ignore"):
            try:
                polished, _ = verify_or_polish(fun, start, n_obs)
            except (TypeError, ValueError, AttributeError):
                polished, _ = verify_or_polish(
                    plain, start, n_obs, numerical=True
                )
        if polished.fun < float(neg_ll(x)):
            return np.asarray(to_natural(polished.x), dtype=float)
        return x

    @staticmethod
    def _initial_dist_params(data: Any, dist: Any) -> np.ndarray:
        """
        Initial parameters for the underlying lifetime distribution, fitted to
        the times-to-first-event when there are enough of them (these are
        genuine renewal cycles) and otherwise to the raw interarrival times.

        The fit is a start, and its warnings that it is not a maximum
        are held back: the renewal fit says what its own search reached
        (#777).
        """
        first_events = data._first_event_times()
        dist_params = None
        if len(first_events.x) >= 2:
            try:
                with quiet_maximum_warnings(), by_a_search():
                    dist_params = dist.fit(
                        first_events.x, first_events.c, first_events.n
                    ).params
                if np.isnan(dist_params).any():
                    dist_params = None
            except Exception:
                dist_params = None
        if dist_params is None:
            with quiet_maximum_warnings(), by_a_search():
                dist_params = dist.fit(
                    *RenewalFitMixin._gaps_with_a_length(data)
                ).params
        return dist_params

    @staticmethod
    def _default_start(
        start: Callable[[], np.ndarray],
        init: "ArrayLike | None",
        neg_ll: Any = None,
        seed: "Callable[[], ArrayLike] | None" = None,
    ) -> "np.ndarray | None":
        """``start()``, the default initial distribution parameters. With
        a user ``init`` they are only the fallback starts (see
        ``_multistart``), so a failure to find them is ``None``, not an
        error.

        A plain fit that is refused says nothing of the renewal model: the
        search starts from ``seed()`` instead, and what it reaches is judged
        in the model's own terms."""
        if init is None:
            try:
                return start()
            except NoFiniteMaximumError:
                known = getattr(neg_ll, "known", None)
                none = known is None or known[1].exists is False
                if seed is None or (none and not refusal_wanted()):
                    # (a resample with no fit is left out, and counted)
                    raise
                return np.asarray(seed(), dtype=float)
        try:
            with np.errstate(all="ignore"):
                params = np.asarray(start(), dtype=float)
        except Exception:
            return None
        return params if np.all(np.isfinite(params)) else None

    @staticmethod
    def _gaps_with_a_length(data: Any) -> tuple:
        """``(x, c, n)`` of the times between failures for a start, less those
        of 0 (two failures at one instant), at which many a life has no
        density."""
        gap = np.asarray(data.interarrival_times, dtype=float)
        keep = gap > 0
        return gap[keep], np.asarray(data.c)[keep], np.asarray(data.n)[keep]

    @staticmethod
    def _seed(data: Any, dist: Any) -> np.ndarray:
        """The lifetime's own initial guess for the interarrival times."""
        given = SurpyvalData(*RenewalFitMixin._gaps_with_a_length(data))
        return np.asarray(dist._parameter_initialiser(given), dtype=float)

    @staticmethod
    def _renewal_dist_params(data: Any, dist: Any) -> "np.ndarray | None":
        """
        The distribution fitted to the interarrival times, the MLE of an
        ordinary renewal process (perfect repair), or ``None`` if that fit
        fails. A start, quietly (``_initial_dist_params``).
        """
        try:
            with quiet_maximum_warnings(), by_a_search():
                fitted = dist.fit(data.interarrival_times, data.c, data.n)
            params = np.asarray(fitted.params, dtype=float)
        except Exception:
            return None
        return params if np.all(np.isfinite(params)) else None

    @staticmethod
    def _aged_starts(
        data: Any, dist: Any, neg_ll: Callable, restorations: tuple
    ) -> list:
        """Starts ``[r, *lifetime]``, one for each restoration ``r``, with
        the lifetime fitted to the gaps from the virtual ages that ``r``
        leaves (each gap's end age, left truncated at its start age):
        the lifetime that is best for ``r``. ``neg_ll.virtual_ages(r)``
        gives the ages; without it there are none.

        The fallback where no default start has a finite likelihood
        (#777). The default starts share one lifetime, fitted to the gaps
        as from age 0, and a lifetime whose own fit runs off can put all
        its mass below the longest gap: an ExpoWeibull fitted to one
        item's gaps ran off to a power law ending at the longest of them,
        so a gap from any later age had zero likelihood, at every ARA
        start. A start's own fit can run off too; it is a start, and the
        renewal fit says what its own search reached, so its warnings
        are held back."""
        if getattr(neg_ll, "virtual_ages", None) is None:
            return []
        starts = []
        for r in restorations:
            try:
                with quiet_maximum_warnings(), np.errstate(all="ignore"):
                    given = RenewalFitMixin._life_data(data, neg_ll, r)
                    assert given is not None
                    x, c, n, tl = given
                    if tl is not None and np.any(x <= tl):
                        # (a life cannot be fitted to a failure at the very
                        # instant of the one before)
                        on = np.asarray(x > tl)
                        x, c, n, tl = (np.asarray(v)[on] for v in given)
                    params = RenewalFitMixin._aged_life(
                        dist, neg_ll, r, x, c, n, tl
                    )
            except Exception:
                continue
            if np.all(np.isfinite(params)):
                starts.append([r, *params])
        return starts

    @staticmethod
    def _aged_life(
        dist: Any, neg_ll: Callable, r: float, x: Any, c: Any, n: Any, tl: Any
    ) -> np.ndarray:
        """The lifetime of the aged start at restoration ``r``: the
        family's own initial guess for ``(x, c, n, tl)`` where the renewal
        likelihood is finite there, else ``dist`` fitted to them.

        It is a start: the renewal search goes on from it. The fits were
        run-off ExpoWeibull fits, at about 0.5 s each (#796), while the
        initial guess (a Weibull's, for the ExpoWeibull) has the whole
        positive axis for its support, where the run-off a fit reaches
        put all its mass below the longest gap -- the zero likelihood
        these starts are for (#777)."""
        seed = np.asarray(
            dist._parameter_initialiser(SurpyvalData(x, c, n, tl=tl)),
            dtype=float,
        )
        if np.all(np.isfinite(seed)) and RenewalFitMixin._finite_at(
            neg_ll, [r, *seed]
        ):
            return seed
        with fit_anyway(), by_a_search():
            return np.asarray(dist.fit(x, c, n, tl=tl).params, dtype=float)

    @staticmethod
    def _life_data(data: Any, neg_ll: Callable, r: float) -> "tuple | None":
        """``(x, c, n, tl)``: the times whose likelihood, with the
        restoration held at ``r``, is the fit's (up to a constant) as a
        plain fit of the life to them: each gap's end age left truncated
        at the virtual age it starts from (``neg_ll.virtual_ages``, the
        ARA and Kijima models), or each gap rescaled
        (``neg_ll.scaled_times``, G1). ``None`` for a likelihood with
        neither."""
        ages_at = getattr(neg_ll, "virtual_ages", None)
        if ages_at is not None:
            ages = np.asarray(ages_at(r), dtype=float)
            gap = np.asarray(data.get_interarrival_times(), dtype=float)
            return gap + ages, data.c, data.n, ages
        scaled = getattr(neg_ll, "scaled_times", None)
        if scaled is not None:
            return np.asarray(scaled(r), dtype=float), data.c, data.n, None
        return None

    def _judge_maximum(
        self,
        data: Any,
        dist: Any,
        neg_ll: Callable,
        params: np.ndarray,
        bounds: list,
        n_obs: float,
    ) -> tuple:
        """``(params, maximum, said)``: what the search's answer
        ``params`` is, ``"not proven"``, ``"unverified"`` or ``"no finite
        maximum"`` (``MAXIMUM_STATES``), for ``_attach_inference``, with
        what the life's own fit said of a run-off (``said``).

        An answer that is not a verified maximum is on a run-off of the
        life where, with the restoration held at its value, the life
        fitted to the times that leaves (``_life_data``), whose
        likelihood is then the fit's, has no finite maximum (#777): an
        ExpoWeibull life running to its power-law limit, its ``beta`` to
        1e11 and ``mu`` to 1e-11, had the search stop somewhere on the
        ridge, called unverified. The life's own fit has the family's
        no-maximum check, and the answer takes its parameters where they
        are further up the ridge (the restoration as it is).

        A place so far out on a run-off that the likelihood is flat to the
        last digit passes for a verified maximum. So where nothing is proven
        of the data such an answer is held against what lies further out
        (``_far_out``)."""
        params = np.asarray(params, dtype=float)
        known = getattr(neg_ll, "known", None)
        answer = None if known is None else known[1]
        none = answer is not None and answer.exists is False
        if known and answer is not None and none and not answer.spike:
            # An ordinary peak is kept, though a limit fits better. The
            # search can have gone past it, so it is looked for as well.
            def peak(at: np.ndarray) -> bool:
                return not known[0].running(at) and self._verified_maximum(
                    neg_ll, at, bounds, n_obs
                )

            if not answer.no_peak:
                if peak(params):
                    return params, "local maximum", answer
                find = getattr(known[0], "ordinary_peak", None)
                near = None if find is None else find()
                if near is not None:
                    near = self._polish_unverified(neg_ll, near, bounds, n_obs)
                    if peak(near):
                        return near, "local maximum", answer
            if refusal_wanted() or not self._finite_at(neg_ll, params):
                raise NoFiniteMaximumError(
                    no_maximum_refusal(
                        type(self).__name__, answer.why, answer.advice
                    )
                )
            return params, "no finite maximum", answer
        if (
            known
            and answer
            and none
            and (
                known[0].running(params)
                or not self._verified_maximum(neg_ll, params, bounds, n_obs)
            )
        ):
            # No upper limit, and the search went after it: an ordinary peak
            # by a repair of the usual size is the estimate, if there is one
            # (a peak at a q of 0.02 or 0.09 is reached from near it only. The
            # starts are a search: that none finds one proves nothing.)
            most = np.inf if bounds[0][1] is None else bounds[0][1]
            sizes = (1e-4, 0.01, 0.1, 0.5, 0.9, 1.0, 2.0)
            usual = tuple(r for r in sizes if r <= most)
            near = [
                self._polish_unverified(neg_ll, np.array(at), bounds, n_obs)
                for at in self._aged_starts(data, dist, neg_ll, usual)
            ]
            near = [
                at
                for at in near
                if not known[0].running(at)
                and self._verified_maximum(neg_ll, at, bounds, n_obs)
            ]
            if near:
                return min(near, key=neg_ll), "local maximum", answer
            if refusal_wanted() or not self._finite_at(neg_ll, params):
                raise NoFiniteMaximumError(
                    no_maximum_refusal(
                        type(self).__name__, answer.why, answer.advice
                    )
                )
            return params, "no finite maximum", answer
        params, gap = self._prove_maximum(neg_ll, params, bounds, n_obs)
        if gap is not None:
            neg_ll.maximum_gap = gap  # type: ignore[attr-defined]
            return params, reached(True, proven=True), None
        if self._verified_maximum(neg_ll, params, bounds, n_obs):
            if none:
                return params, "local maximum", answer
            out = self._far_out(data, dist, neg_ll, params, bounds)
            if out is not None:
                if answer is not None and answer.exists:
                    # (there is a highest point, and this is not it)
                    return params, "unverified", None
                return params, "no finite maximum", out
            return params, reached(True), None
        try:
            given = self._life_data(data, neg_ll, float(params[0]))
        except Exception:
            given = None
        if given is None:
            return self._unverified(data, dist, neg_ll, params, bounds)
        x, c, n, tl = given
        with collecting_warnings() as caught:
            try:
                with np.errstate(all="ignore"), fit_anyway():
                    life = dist.fit(x, c, n, tl=tl)
            except Exception:
                life = None
        if getattr(life, "maximum", None) != "no finite maximum":
            return self._unverified(data, dist, neg_ll, params, bounds)
        said = next(
            (
                str(w.message)
                for w in caught
                if said_of_none(str(w.message)) is not None
            ),
            "",
        )
        further = np.array([params[0], *life.params], dtype=float)
        with np.errstate(all="ignore"):
            if np.all(np.isfinite(further)) and neg_ll(further) < neg_ll(
                params
            ):
                params = further
        params = self._climb_run_off(neg_ll, params, bounds)
        # (whether the search ended at a flat place that passes for a peak or
        # just short of one is a matter of rounding: the same is asked, and
        # said, of both)
        from surpyval.recurrent.renewal._far_out import life_forgets

        forgets = life_forgets(data, dist, neg_ll, params, bounds)
        return params, "no finite maximum", forgets or said

    @staticmethod
    def _far_out(
        data: Any, dist: Any, neg_ll: Callable, params: Any, bounds: list
    ) -> Any:
        """Why the search's answer is a flat place on a run-off and no peak
        (:mod:`~surpyval.recurrent.renewal._far_out`), or ``None``; not asked
        for a caller that needs the estimates alone. The refits of a
        bootstrap (``fit_anyway``), which counts those that ran off, are
        spared the searches."""
        if not (refusal_wanted() or fitted_anyway()):
            return None
        from surpyval.recurrent.renewal._far_out import far_out

        return far_out(
            data, dist, neg_ll, params, bounds, search=refusal_wanted()
        )

    def _unverified(
        self,
        data: Any,
        dist: Any,
        neg_ll: Callable,
        params: Any,
        bounds: list,
    ) -> tuple:
        """What :meth:`_judge_maximum` gives where the search ended at no
        peak and the life alone does not run off."""
        known = getattr(neg_ll, "known", None)
        out = None
        if known is None or known[1].exists is not True:
            out = self._far_out(data, dist, neg_ll, params, bounds)
        if out is None:
            return params, "unverified", None
        return params, "no finite maximum", out

    @staticmethod
    def _climb_run_off(
        neg_ll: Callable, params: np.ndarray, bounds: list
    ) -> np.ndarray:
        """``params``, on a run-off of the life, moved up the ridge with
        the restoration and the life together (Nelder-Mead in the
        unconstrained space the searches run in), where that raises the
        likelihood.

        The supremum is not attained, but the restoration is not where the
        search stalled: with the life held to its run-off at the stalled
        restoration, a Kijima-II fit on one item's ExpoWeibull run-off
        stayed at q = 0.061 and -43.93, while ARA-inf, the same model,
        reached -43.81 at q = 1 - rho = 0.078 (#795). Climbing both
        together takes Kijima-II there too, in about 1.5 s."""
        x = np.asarray(params, dtype=float)
        if not np.all(np.isfinite(x)):
            return x
        to_natural, to_search = unconstraining_maps(list(bounds))

        def fun(u: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                value = float(neg_ll(np.asarray(to_natural(u), dtype=float)))
            return value if np.isfinite(value) else 1e300

        u = np.asarray(to_search(x), dtype=float)
        if not np.all(np.isfinite(u)):
            return x
        best = fun(u)
        # Restarted while it gains: Nelder-Mead's simplex collapses along
        # a ridge, and a fresh one goes on from where it stopped.
        for _ in range(_RUN_OFF_RESTARTS):
            res = minimize(
                fun,
                u,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 2000},
            )
            if not res.fun < best - 1e-7:
                break
            u, best = np.asarray(res.x, dtype=float), float(res.fun)
        with np.errstate(all="ignore"):
            climbed = np.asarray(to_natural(u), dtype=float)
            if np.all(np.isfinite(climbed)) and best < float(neg_ll(x)):
                return climbed
        return x

    @staticmethod
    def _warn_below(model: Any, answer: Any) -> None:
        """Say that ``model`` is at an ordinary peak, and that a limit of the
        family fits better (``answer``, a ``_repair_proof.Answer``)."""
        what = (
            f"the {model.kind} likelihood has no highest point: {answer.why}"
        )
        if answer.limit is not None:
            more = answer.limit - float(model.log_likelihood)
            what = (
                f"a limit that no {model.kind} model reaches fits better, by "
                f"{more:.3g} in log-likelihood: {answer.law}"
            )
        warn_local_maximum(
            what,
            "The reported parameters are the best near them"
            + RenewalFitMixin._likelier_repairs(model),
            answer.advice[0].lower() + answer.advice[1:],
        )

    @staticmethod
    def _likelier_repairs(model: Any) -> str:
        """Which of perfect and minimal repair is likelier than the ordinary
        peak that ``model`` is at, in words (``""`` where neither is)."""
        values = REPAIR_VALUES.get(model.kind, {})
        reached, said = float(model.log_likelihood), []
        for which in ("perfect", "minimal"):
            value = values.get(which)
            if value is None:
                continue
            name = values["label"] if which == "perfect" else "minimal"
            starts = [np.asarray(model._mle[1:], dtype=float)]
            with ignoring_warnings(), np.errstate(all="ignore"):
                lowest, _ = model._restricted_maximum(value, starts)
            if -lowest > reached + 1e-6:
                said.append(
                    f"{name} repair ({model._restoration_param_name} = "
                    f"{value:g}) is likelier, by {-lowest - reached:.3g}"
                )
        return ", though " + " and ".join(said) if said else ""

    @staticmethod
    def _warn_run_off(model: Any, said: Any) -> None:
        """Say that ``model``'s fit has no finite maximum: as proven before
        the search (``_known_maximum``), or with its life running off
        (``_judge_maximum``), in the life's own words ``said`` where it gave
        them; or that none was found, where the life's fit does not know
        whether there is one."""
        consequence = (
            "The reported parameters are where the search stopped, and "
            "their standard errors and bounds are meaningless"
        )
        if not isinstance(said, str):
            advice = said.advice[0].lower() + said.advice[1:]
            warn_no_maximum(
                f"of the {model.kind} likelihood, {said.why}",
                consequence,
                advice,
            )
            return
        life = model.model.dist.name
        detail = (said_of_none(said) or ("", ""))[1]
        shown = NOT_KNOWN not in detail
        detail = detail.replace(NOT_KNOWN, "").rstrip(".")
        what, _, advice = detail.partition(". " + consequence + "; ")
        if not advice:
            what = f"the {life} fitted to them has no finite maximum"
            advice = "compare a fit with another life"
        # The life's values, where its own search stopped, as reported
        for p, v in zip(model.model.dist.parameter_names, model.model.params):
            what = re.sub(
                rf"\b{re.escape(p)} \([^)]*\)",
                f"{p} ({float(v):.4g})",
                what,
            )
        name = model._restoration_param_name
        with none_only_if(lambda: shown):
            warn_no_maximum(
                "the {} likelihood keeps increasing as its {} life runs off: "
                "with {} held at the fitted {:.4g}, it is the {} likelihood "
                "of the times that {} gives, and there {}".format(
                    model.kind,
                    life,
                    name,
                    float(model.restoration),
                    getattr(model, "_life_kind", life),
                    name,
                    what,
                ),
                consequence,
                advice,
            )

    @staticmethod
    def _bounds_transform(
        data_x: np.ndarray, bounds: list, parameter_names: list
    ) -> tuple[Callable, Callable]:
        """
        Build the (bounded -> unbounded) parameter transforms used by the
        fitters that optimise in an unconstrained space. ``bounds`` are the
        natural-space bounds ``[(restoration bounds), *dist.bounds]`` and
        ``parameter_names`` are the names of those parameters, restoration
        first.
        """
        param_map = {name: k for k, name in enumerate(parameter_names)}
        transform, inv_trans, _, _, _ = bounds_convert(
            data_x, bounds, {}, param_map
        )
        return transform, inv_trans

    @staticmethod
    def _finite_at(neg_ll: Callable, x0: Any) -> bool:
        """Whether the likelihood is finite at the start ``x0``."""
        # (A start can overflow: a Kijima-II q of 2 doubles the ages
        # at every failure, and inf - inf warned from here, #630.)
        with np.errstate(all="ignore"):
            value = neg_ll(np.asarray(x0, dtype=float))
        return bool(np.isfinite(value))

    @staticmethod
    def _multistart(
        fit_once: Callable,
        inits: "list | None",
        user_init: "ArrayLike | None",
        neg_ll: "Callable | None" = None,
        polish: "Callable | None" = None,
    ) -> Any:
        """
        Drive the multi-start fit. ``fit_once(x0) -> OptimizeResult`` runs the
        optimiser from a single natural-space start ``x0``. Every start in
        ``inits`` is tried and the result with the lowest (finite)
        objective is returned. A user ``init`` is tried first, and the
        default ``inits`` after it where given: from a start far from the
        maximum the search can stay where it began -- an ARI baseline
        scale of 4e6, 227 below the maximum -- and that used to be
        returned in silence (#429).

        A start that stops at Nelder-Mead's evaluation cap still counts.
        When the maximum is on the boundary of the parameter space (an ARA
        repair efficiency ``rho -> 1``, a Kijima ``q -> 0``) the search runs
        off towards an infinite transformed parameter and never meets the
        convergence test, so the start that found the best likelihood was
        the one discarded, and a worse local optimum was returned as the
        MLE. ``polish(res) -> OptimizeResult`` restarts the search from
        such a result, and the better of the two is kept.

        With ``neg_ll`` (the natural-space negative log-likelihood) the
        starts at which it is not finite are skipped: they lie outside the
        model's support (e.g. an ARI repair efficiency that drives the
        intensity negative), where every vertex of Nelder-Mead's initial
        simplex is typically infinite too. The simplex can then neither
        move nor converge -- it only runs out its iterations, with scipy
        warning about ``inf - inf`` in its convergence test -- and the
        start was going to be discarded as unconverged anyway.

        Raises ``ValueError`` with the shared messages when no start reaches
        a finite likelihood.
        """

        def feasible(x0: Any) -> bool:
            if neg_ll is None:
                return True
            return RenewalFitMixin._finite_at(neg_ll, x0)

        def usable(res: Any) -> bool:
            return bool(np.isfinite(res.fun))

        def polished(res: Any) -> Any:
            if res.success or polish is None:
                return res
            again = polish(res)
            if usable(again) and again.fun <= res.fun:
                return again
            return res

        def best_of(starts: list) -> "Any | None":
            # A start far from the maximum takes the search where the
            # likelihood overflows; that is the searches' business, and
            # their floating-point warnings are not the user's (#429).
            with np.errstate(all="ignore"):
                results = [r for r in map(fit_once, starts) if usable(r)]
                if not results:
                    return None
                best = results[int(np.argmin([r.fun for r in results]))]
                return polished(best)

        if user_init is None:
            assert inits is not None
            starts = [x0 for x0 in inits if feasible(x0)]
            known = getattr(neg_ll, "known", None)
            if known is not None and known[1].exists is False:
                with np.errstate(all="ignore"):
                    raw = list(map(fit_once, starts))
                results = [r for r in raw if usable(r)]
                if results:
                    best = results[int(np.argmin([r.fun for r in results]))]
                    with np.errstate(all="ignore"):
                        return polished(best)
                unbounded = [r for r in raw if r.fun == -np.inf]
                if unbounded:
                    return unbounded[0]
                raise ValueError(
                    "Could not find a good solution. "
                    + "Try using `init` for better initial guess."
                )
            found = best_of(starts)
            if found is None:
                raise ValueError(
                    "Could not find a good solution. "
                    + "Try using `init` for better initial guess."
                )
            return found

        if not feasible(user_init):
            raise ValueError(
                "The provided `init` has zero likelihood (it is outside "
                "the model's support for this data). Try a different "
                "initial guess."
            )
        res = best_of([user_init])
        if res is None:
            raise ValueError(
                "Optimization with the provided `init` did not "
                "converge. Try a different initial guess."
            )
        default = best_of([x0 for x0 in inits or [] if feasible(x0)])
        if default is not None and default.fun < res.fun:
            return default
        return res

    def _fit_restoration_ml(
        self,
        data: Any,
        neg_ll: Callable,
        restoration_bounds: tuple,
        restoration_name: str,
        dist: Any,
        restoration_inits: tuple,
        dist_init_params: "np.ndarray | None",
        init: "ArrayLike | None",
        renewal_restoration: "float | None" = None,
        more_starts: "Callable[[list], list] | None" = None,
    ) -> tuple[Any, np.ndarray]:
        """
        The transform-space fitting spine shared by ``ARA``, ``ARI`` and
        ``GeneralizedRenewal``: a multi-start search on the negative
        log-likelihood over ``[restoration, *dist params]``, run in the
        unconstrained (bounded-to-unbounded) transform space
        (``renewal_search``: BFGS on the likelihood's hand-written
        gradient, #728, or Nelder-Mead where it has none), with the best
        start's answer carried onto the restoration parameter's bound where
        it stopped next to it. Each family
        supplies its restoration parameter's name, bounds and start grid,
        and the initial distribution parameters (``None`` where they could
        not be found; a user ``init`` is then tried alone). Returns
        ``(res, natural_params)``.

        ``renewal_restoration`` is a restoration value next to the one at
        which the family is an ordinary renewal process (perfect repair:
        ARA ``rho = 1``, Kijima ``q = 0``). One more start is made there,
        with the distribution fitted to the interarrival times -- that
        boundary's own MLE. From the grid's starts, which share the
        first-event fit, the search can settle on a local maximum at the
        other end and miss a perfect-repair maximum altogether.

        ``more_starts`` gives further starts, ``[restoration, *dist
        params]``, for data at which some of the grid's are not feasible:
        it is given their restoration values. Left out, the search would
        not have looked at that end of the range at all.

        ``GeneralizedOneRenewal`` does not use this: its ``q`` has no
        repair bound to settle on, and it runs the same search itself
        (under box bounds, where its likelihood has no hand-written
        gradient).
        """
        bounds = [restoration_bounds, *dist.bounds]
        transform, inv_trans = self._bounds_transform(
            data.x, bounds, [restoration_name, *dist.parameter_names]
        )
        n_obs = max(float(bic_sample_size(data)), 1.0)
        search = renewal_search(neg_ll, bounds, n_obs, inv_trans)

        def fit_once(x0: np.ndarray) -> Any:
            return search.minimize(transform(np.asarray(x0, dtype=float)))

        def polish(res: Any) -> Any:
            # Restart from where a capped search stopped (``res.x`` is
            # already in the transformed space).
            return search.simplex(res.x)

        inits = None
        if dist_init_params is not None:
            inits = [[r0, *dist_init_params] for r0 in restoration_inits]
            # (With fewer than two items the start's lifetime is already
            # this one, fitted to the gaps: not fitted again.)
            if (
                renewal_restoration is not None
                and len(data._first_event_times().x) >= 2
            ):
                renewal = self._renewal_dist_params(data, dist)
                if renewal is not None and not np.allclose(
                    renewal, dist_init_params
                ):
                    inits.append([renewal_restoration, *renewal])
            missing = [
                x0[0] for x0 in inits if not self._finite_at(neg_ll, x0)
            ]
            if more_starts is not None and missing:
                inits += more_starts(missing)
            if not any(self._finite_at(neg_ll, x0) for x0 in inits):
                # None is feasible: each restoration start with its own
                # lifetime (#777).
                restorations = tuple(restoration_inits)
                if renewal_restoration is not None:
                    restorations += (renewal_restoration,)
                inits += self._aged_starts(data, dist, neg_ll, restorations)
        if init is not None:
            init = np.atleast_1d(np.asarray(init, dtype=float))
            expected = 1 + len(dist.parameter_names)
            if init.shape != (expected,):
                raise ValueError(
                    "init must have {} values ([{}, {}]); got {}.".format(
                        expected,
                        restoration_name,
                        ", ".join(dist.parameter_names),
                        init.size,
                    )
                )
            init = self._inside_bounds(
                init, [restoration_bounds, *dist.bounds]
            )
        res = self._multistart(fit_once, inits, init, neg_ll, polish)
        with np.errstate(all="ignore"):
            res = search.settle(res, restoration_bounds)
        params = self._polish_unverified(
            neg_ll, inv_trans(res.x), bounds, n_obs
        )
        # What the answer is, for ``_attach_inference`` (#777)
        params, res.maximum, res.run_off = self._judge_maximum(
            data, dist, neg_ll, params, bounds, n_obs
        )
        res.maximum_gap = getattr(neg_ll, "maximum_gap", None)
        return res, params

    def _attach_inference(
        self,
        model: Any,
        neg_ll: Callable,
        mle: ArrayLike,
        res: Any,
        data: Any,
    ) -> Any:
        """
        Store the fit artefacts and the attributes
        :class:`LikelihoodInferenceMixin` needs: ``_neg_ll`` (the negative
        log-likelihood in natural parameter space), ``_mle`` (the fitted
        parameters in that space) and ``_n_obs`` (BIC's sample size, the
        observed events, counted the same way for every model).
        Also keeps a reference to
        the fitter (``_fitter``) so the fitted model can reuse its
        family-specific rescaled-increment (time-rescaling residual) logic.
        """
        model.res = res
        model.data = data
        model.how = "MLE"
        model._fitter = self
        model._neg_ll = neg_ll
        model._mle = np.asarray(mle, dtype=float)
        model._n_obs = bic_sample_size(data)
        # The multi-start search's answer is accepted only as a
        # verified maximum (principle 13): a restoration parameter on its
        # bound held out where the likelihood is highest there. The
        # fitter may have judged it already (``_judge_maximum``), and
        # found the life running off.
        maximum = res.get("maximum") if isinstance(res, dict) else None
        if maximum is None:
            verified = self._verified_maximum(
                neg_ll,
                model._mle,
                model._parameter_bounds(),
                max(float(model._n_obs), 1.0),
            )
            maximum = reached(verified)
        if not shows_repair(data):
            maximum = "unverified"
        model.maximum = maximum
        if maximum == "verified":
            model.maximum_gap = res.get("maximum_gap")
        below = res.get("run_off") if isinstance(res, dict) else None
        model._no_highest_point = maximum == "local maximum" and bool(
            getattr(below, "tied", False)
        )
        if maximum == "local maximum" and below is not None:
            self._warn_below(model, below)
        if maximum == "unverified":
            warn_unverified(f"The {model.kind} fit")
        elif maximum == "no finite maximum":
            self._warn_run_off(model, res.get("run_off") or "")
        return model
